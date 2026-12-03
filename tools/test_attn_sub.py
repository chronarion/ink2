"""Unit test of the prompt attention in pieces (ink2/attnsub.py) on one GPU: the image's attention step
(Inkling2Attention._attention: the prologue, the decode kernel, FA4, the gate and sink) and the step with its prompt
rows in pieces give the same bits: the gated output, the KV cache and the conv state, for window and full layers, 16-bit
and 8-bit caches, several requests, decode rows in front, CUDA-graph padding rows, requests cut inside, and the 8-bit
cache's request-by-request path. Also: the relative-logit rows of a piece == the prologue's rows.
   In the serving image, with this repository mounted, on one GPU:
     python3 -I tools/test_attn_sub.py"""
import os
import sys
import types

os.environ["INK2_KV_BITS"] = "8"
os.environ.setdefault("INK2_ATTN_SUB", "1024")                  # small pieces: more cuts
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import numpy as np  # noqa: E402
import torch  # noqa: E402

from vllm.models.inkling2 import attention as A  # noqa: E402
from vllm.models.inkling2 import sconv as S2  # noqa: E402
from vllm.models.inkling2.ops import sconv as SC  # noqa: E402
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata  # noqa: E402

RAW = A.Inkling2Attention._attention.__wrapped__                # the image's step
from ink2 import attnsub, kv8, kv8prompt  # noqa: E402

attnsub.install()
kv8.install()
attnsub._S["off"] = ""                  # (no vLLM config here: the server decides this while it builds the model)
dev = "cuda"
torch.manual_seed(3)
H, HKV, D, DREL, W, EXT, N = 48, 8, 128, 16, 4, 1024, 64
NC, DC = 4, 2 * D                                               # conv state: block size, width per head
kv8prompt.reserve(HKV, 2 * D, dev)
SUB = attnsub.SUB
_, _, PAGE = kv8.page_bytes(N, HKV, D)
CTX = types.SimpleNamespace(attn_metadata=None)
A.get_forward_context = lambda: CTX
S2.get_forward_context = lambda: CTX
ok = True
calls = {"split": 0}
_orig_split = attnsub._split


def _counting_split(*a, **k):
    r = _orig_split(*a, **k)
    calls["split"] += bool(r)
    return r


attnsub._split = _counting_split


def make_layer(is_local, kv, conv_cache, w):
    m = object.__new__(A.Inkling2Attention)
    torch.nn.Module.__init__(m)
    m.is_local, m.head_dim, m.num_heads, m.num_kv_heads, m.d_rel = is_local, D, H, HKV, DREL
    m.rel_extent = m.sliding_window = EXT
    m.window_size = (EXT - 1, 0) if is_local else (-1, -1)
    m.scaling = D ** -0.5
    m.kv_cache = kv
    m.prefix, m.max_decode_query_len = "attn", 8
    m.q_scale, m.r_scale, m.rel_proj_shifted, kw, vw = w
    m.k_sconv = types.SimpleNamespace(conv_weight=kw)
    m.v_sconv = types.SimpleNamespace(conv_weight=vw)
    m.qk_clip, m.rel_clip, m.eps = 22.627416997969522, 8.0, 1e-6
    m.conv_state = types.SimpleNamespace(kv_cache=conv_cache, prefix="conv")
    return m


def run_case(name, is_local, reqs, ndec=0, pad=0, bits=8, cap=None, whole=False):
    """reqs: (query rows, sequence length) per request, the first ndec of them decode / verify requests"""
    global ok
    R = len(reqs)
    qlens = [q for q, _ in reqs]
    seqs = [s for _, s in reqs]
    T0 = sum(qlens)
    T = T0 + pad
    nblk = [-(-s // N) for s in seqs]
    NB = sum(nblk) + 4
    perm = (torch.randperm(NB - 1, device=dev) + 1).to(torch.int32)
    bt = torch.zeros(R, max(nblk) + 2, dtype=torch.int32, device=dev)
    o = 0
    for i in range(R):
        bt[i, :nblk[i]] = perm[o:o + nblk[i]]
        o += nblk[i]
    # the KV cache with the requests' earlier tokens
    if bits == 8:
        raw = torch.zeros(NB, PAGE, dtype=torch.uint8, device=dev)
        kvc = torch.as_strided(raw, (NB, HKV, N, 2 * D), (PAGE, 2 * D, HKV * 2 * D, 1))
        store = raw
    else:
        buf = torch.zeros(NB, N, HKV, 2 * D, dtype=torch.bfloat16, device=dev)
        kvc = buf.permute(0, 2, 1, 3)
        store = buf
    past_slots = []
    for i in range(R):
        for p in range(seqs[i] - qlens[i]):
            past_slots.append(int(bt[i, p // N]) * N + p % N)
    if past_slots:
        ps = torch.tensor(past_slots, device=dev)
        kk = torch.randn(len(past_slots), HKV, D, device=dev)
        kk = (kk / kk.norm(dim=-1, keepdim=True) * 20).to(torch.bfloat16)
        vv = torch.randn(len(past_slots), HKV, D, device=dev).to(torch.bfloat16)
        if bits == 8:
            kv8.store_rows(kk, vv, kvc, ps)
        else:
            store.view(NB * N, HKV, 2 * D)[ps] = torch.cat([kk, vv], -1)
    # conv state, conv and attention metadata
    nbc = -(-max(seqs) // NC) + 1
    NBC = R * nbc + 2
    conv_cache = (torch.randn(NBC, HKV, NC, 2 * DC, device=dev) * 0.5).to(torch.bfloat16)
    cbt = (torch.randperm(NBC - 1, device=dev)[:R * nbc] + 1).to(torch.int32).view(R, nbc)
    positions, cslot, seq_idx, qstart, kvslot = [], [], [], [], []
    t = 0
    for i in range(R):
        for j in range(qlens[i]):
            p = seqs[i] - qlens[i] + j
            positions.append(p)
            cslot.append(int(cbt[i, p // NC]) * NC + p % NC)
            seq_idx.append(i)
            qstart.append(t)
            kvslot.append(int(bt[i, p // N]) * N + p % N)
        t += qlens[i]
    positions += [0] * pad
    cslot += [-1] * pad
    seq_idx += [0] * pad
    qstart += [0] * pad
    kvslot += [-1] * pad
    i64 = lambda x: torch.tensor(x, dtype=torch.int64, device=dev)
    i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
    conv_md = InklingSconvMetadata(block_table=cbt, slot_mapping=i64(cslot), seq_idx=i32(seq_idx),
                                   query_start=i32(qstart))
    cu = i32([0] + list(np.cumsum(qlens)))
    md = A.Inkling2AttentionMetadata(
        num_actual_tokens=T0, max_query_len=max(qlens), query_start_loc=cu, max_seq_len=max(seqs),
        seq_lens=i32(seqs), block_table=bt, slot_mapping=i64(kvslot),
        query_lens_cpu=np.array(qlens, dtype=np.int64), seq_lens_cpu=np.array(seqs, dtype=np.int64),
        num_decode_reqs=ndec, num_prefill_reqs=R - ndec, num_decode_tokens=sum(qlens[:ndec]),
        num_prefill_tokens=T0 - sum(qlens[:ndec]))
    CTX.attn_metadata = {"attn": md, "conv": conv_md}
    # the projections (one row-strided tensor, sliced as the image's _project does) and the layer's weights
    sizes = (H * D, H * DREL, H * D, H, HKV * D, HKV * D)
    proj = torch.randn(T, sum(sizes), device=dev).to(torch.bfloat16)
    q, r, gate, sinks, k, v = proj.split(sizes, dim=-1)
    q = q * 2
    q_scale = torch.rand(H, D, device=dev).to(torch.bfloat16) + 0.5
    r_scale = torch.rand(H, DREL, device=dev).to(torch.bfloat16) + 0.5
    rel_proj = SC.shift_rel_proj(torch.randn(DREL, EXT, device=dev).to(torch.bfloat16), is_local)
    if is_local:
        kw = (torch.randn(HKV * D, W, device=dev) * 0.3).to(torch.bfloat16)
        vw = (torch.randn(HKV * D, W, device=dev) * 0.3).to(torch.bfloat16)
        kd = vd = tau = None
    else:
        kw = (torch.randn(W, HKV * D, device=dev) * 0.3).to(torch.bfloat16)
        vw = (torch.randn(W, HKV * D, device=dev) * 0.3).to(torch.bfloat16)
        kd = (torch.randn(T, HKV * W, device=dev) * 0.1).to(torch.bfloat16)
        vd = (torch.randn(T, HKV * W, device=dev) * 0.1).to(torch.bfloat16)
        tau = (1.0 + 0.1 * torch.rand(T, device=dev)).float()
    wts = (q_scale, r_scale, rel_proj, kw, vw)
    pos = i64(positions)
    saved_cap = kv8prompt.CAP_TOKENS
    if cap is not None:
        kv8prompt.CAP_TOKENS = cap
    res = []
    before = calls["split"]
    try:
        for split in (False, True):
            st = store.clone()
            if bits == 8:
                kvx = torch.as_strided(st, (NB, HKV, N, 2 * D), (PAGE, 2 * D, HKV * 2 * D, 1))
            else:
                kvx = st.permute(0, 2, 1, 3)
            cc = conv_cache.clone()
            layer = make_layer(is_local, kvx, cc, wts)
            out = torch.full((T, H * D), 7.0, dtype=torch.bfloat16, device=dev)
            args = (pos, q, r, gate, sinks, k, v, kd, vd, tau, out)
            if split:
                A.Inkling2Attention._attention(layer, *args)
            else:
                RAW(layer, *args)
            torch.cuda.synchronize()
            res.append((out, st, cc))
    finally:
        kv8prompt.CAP_TOKENS = saved_cap
    took = calls["split"] - before
    (o0, s0, c0), (o1, s1, c1) = res
    same = torch.equal(o0.view(torch.int16), o1.view(torch.int16))
    same_kv = torch.equal(s0, s1)
    same_conv = torch.equal(c0.view(torch.int16), c1.view(torch.int16))
    good = same and same_kv and same_conv and took == (0 if whole else 1)
    diff = (o0.float() - o1.float()).abs().max().item()
    print(f"{name}: split path taken {took}, output identical {same} (max |d| {diff:.3g}), KV cache identical "
          f"{same_kv}, conv state identical {same_conv} -> {'ok' if good else 'FAIL'}", flush=True)
    ok &= good


def rel_rows_case(is_local):
    """the relative-logit rows of a piece == the prologue's rows (the whole table)"""
    global ok
    reqs = [(1500, 1500), (2600, 9000), (900, 900)]
    R, T = len(reqs), sum(q for q, _ in reqs)
    qlens = [q for q, _ in reqs]
    seqs = [s for _, s in reqs]
    seq_idx = torch.tensor(sum([[i] * q for i, q in enumerate(qlens)], []), dtype=torch.int32, device=dev)
    cu = torch.tensor([0] + list(np.cumsum(qlens)), dtype=torch.int32, device=dev)
    md = types.SimpleNamespace(query_start_loc=cu, seq_lens=torch.tensor(seqs, dtype=torch.int32, device=dev))
    q = (torch.randn(T, H, D, device=dev) * 2).to(torch.bfloat16)
    r = torch.randn(T, H * DREL, device=dev).to(torch.bfloat16)
    tau = None if is_local else (1.0 + 0.1 * torch.rand(T, device=dev)).float()
    layer = types.SimpleNamespace(
        num_heads=H, head_dim=D, d_rel=DREL, q_scale=torch.rand(H, D, device=dev).to(torch.bfloat16) + 0.5,
        r_scale=torch.rand(H, DREL, device=dev).to(torch.bfloat16) + 0.5,
        rel_proj_shifted=SC.shift_rel_proj(torch.randn(DREL, EXT, device=dev).to(torch.bfloat16), is_local),
        qk_clip=22.627416997969522, rel_clip=8.0)
    # the prologue's whole table: its relative-logit programs only (z >= 3 needs the K / V arguments: run the whole
    # prologue on throwaway caches)
    full = torch.full((T + 128, H, EXT + 256), 3.0, dtype=torch.bfloat16, device=dev)
    q_out = torch.empty_like(q)
    kc = torch.zeros(64, N, HKV, 2 * D, dtype=torch.bfloat16, device=dev)
    conv = torch.zeros(64, HKV, NC, 2 * DC, dtype=torch.bfloat16, device=dev)
    k = torch.randn(T, HKV * D, device=dev).to(torch.bfloat16)
    sl = torch.full((T,), -1, dtype=torch.int64, device=dev)
    if is_local:
        kw = torch.zeros(HKV * D, W, dtype=torch.bfloat16, device=dev)
        kd = None
    else:
        kw = torch.zeros(W, HKV * D, dtype=torch.bfloat16, device=dev)
        kd = torch.zeros(T, HKV * W, dtype=torch.bfloat16, device=dev)
    SC.attention_prologue(q, r.view(T, H, DREL), k, k, layer.q_scale, layer.r_scale, tau, layer.rel_proj_shifted, kw,
                          kw, kd, kd, conv, torch.zeros(T, dtype=torch.int64, device=dev),
                          torch.zeros(R, -(-max(seqs) // NC) + 1, dtype=torch.int32, device=dev), seq_idx, sl,
                          torch.zeros(T, dtype=torch.int32, device=dev), kc[..., :D], kc[..., D:], sl, q_out, full, cu,
                          md.seq_lens, clip_threshold=layer.qk_clip, rel_threshold=layer.rel_clip, norm_eps=1e-6)
    good = True
    for a, n in ((0, 1500), (1500, 1024), (2524, 1576), (4100, 900), (128, 5)):
        rel = torch.full((n + 128, H, EXT + 256), 5.0, dtype=torch.bfloat16, device=dev)
        attnsub._rel_rows(layer, q, r, tau, md, seq_idx, rel, a, n)
        torch.cuda.synchronize()
        x, y = full[a:a + n].nan_to_num(9.0), rel[:n].nan_to_num(9.0)
        same = torch.equal(x.view(torch.int16), y.view(torch.int16))
        good &= same
    print(f"relative-logit rows ({'window' if is_local else 'full'}): identical to the prologue's {good}", flush=True)
    ok &= good


rel_rows_case(True)
rel_rows_case(False)
S = SUB
run_case("window, one prompt of 3.5 pieces (fresh)", True, [(3 * S + S // 2, 3 * S + S // 2)])
run_case("full, one chunk of 6,000 rows at 9,000", False, [(6000, 15000)])
run_case("full, 16-bit cache, chunk of 6,000 rows at 9,000", False, [(6000, 15000)], bits=16)
run_case("full, 2,348 rows at 9,000: the plan splits the keys, the call runs whole", False, [(2348, 11348)], whole=True)
run_case("window, 16-bit cache, three requests", True, [(S + 77, S + 77), (S // 2, 5000), (S + 200, 3000 + S + 200)],
         bits=16)
run_case("full, three requests (cut inside)", False, [(S + 77, 2 * S), (S - 100, 7000), (4 * S + 1, 4 * S + 1)])
run_case("full, 4 decode requests (1 and 3 rows) and two prompts", False,
         [(1, 3000), (3, 4100), (1, 700), (3, 5000), (3 * S + 500, 9000), (3 * S, 3 * S)], ndec=4)
run_case("window, 2 decode rows and a prompt, 192 padding rows", True, [(1, 2000), (1, 3000), (2 * S, 2 * S + 1000)],
         ndec=2, pad=192)
run_case("full, 8-bit request by request (scratch of 16,384 tokens)", False, [(5600, 11000), (5700, 10000)],
         cap=16384)
run_case("full, 8-bit request by request, one request whose plan splits its keys (whole)", False,
         [(1200, 12000), (5700, 10000)], cap=16384)
run_case("window, 8-bit request by request (scratch of 16,384 tokens)", True,
         [(6000, 9000), (6000, 7000), (6000, 6000)], cap=16384)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
