"""Unit test of the prompt attention's own prologue kernels (INK2_ATTN_PRO=own: ink2/kvtile.py, ink2/relrows.py) on
one GPU, each against the image's attention prologue, bit for bit:
  - the K / V store: the KV cache's bytes (8-bit and 16-bit caches) and the conv state, window and full layers,
    several requests with cached taps, padding rows;
  - the q clip: every clipped q;
  - the relative-logit rows: every value of pieces at several offsets, r below and above the clip threshold;
  - q and r clipped in place in row-strided tensors (as they lie in the projection's output): the same values, the
    neighbouring columns untouched;
  - the attention step (Inkling2Attention._attention: the image's whole step against the step with the own kernels,
    in pieces and as one piece, q and r clipped in place and FA4 reading the row-strided q): the gated output, the
    KV cache, the conv state.
   In the serving image, with this repository mounted, on one GPU:
     python3 -I tools/test_attn_pro.py [quick]"""
import os
import sys
import types

os.environ["INK2_KV_BITS"] = "8"
os.environ.setdefault("INK2_ATTN_SUB", "1024")                  # small pieces: more cuts
os.environ["INK2_ATTN_PRO"] = "own"
os.environ.setdefault("INK2_ATTN_PRO_MIN", "512")                # one-piece calls below the piece size too
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import numpy as np  # noqa: E402
import torch  # noqa: E402

from vllm.models.inkling2 import attention as A  # noqa: E402
from vllm.models.inkling2 import sconv as S2  # noqa: E402
from vllm.models.inkling2.ops import sconv as SC  # noqa: E402
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata  # noqa: E402

RAW = A.Inkling2Attention._attention.__wrapped__                # the image's step
from ink2 import attn, attnsub, kv8, kv8prompt, kvtile, relrows  # noqa: E402

attn.install()                                                  # the sheared FA4 kernel, as the server runs it
attnsub.install()
kv8.install()
attnsub._S["off"] = ""                  # (no vLLM config here: the server decides this while it builds the model)
QUICK = "quick" in sys.argv[1:]
dev = "cuda"
H, HKV, D, DREL, W, EXT, N = 48, 8, 128, 16, 4, 1024, 64
NC, DC = 8, 2048                                                # conv state: tokens per page, width per head
kv8prompt.reserve(HKV, 2 * D, dev)
_, _, PAGE = kv8.page_bytes(N, HKV, D)
CTX = types.SimpleNamespace(attn_metadata=None)
A.get_forward_context = lambda: CTX
S2.get_forward_context = lambda: CTX
ok = True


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


def build(is_local, reqs, bits=8, seed=3, ndec=0, pad=0, q_mul=2.0, r_mul=1.0, kv_mul=1.0):
    """one call: reqs = (query rows, sequence length) per request, the first ndec of them decode / verify requests;
    q_mul, r_mul, kv_mul scale the projections (norms below and above the clip thresholds)"""
    torch.manual_seed(seed)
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
    if bits == 8:
        store = torch.zeros(NB, PAGE, dtype=torch.uint8, device=dev)
        kvc = torch.as_strided(store, (NB, HKV, N, 2 * D), (PAGE, 2 * D, HKV * 2 * D, 1))
    else:
        store = torch.zeros(NB, N, HKV, 2 * D, dtype=torch.bfloat16, device=dev)
        kvc = store.permute(0, 2, 1, 3)
    for i in range(R):                                  # the requests' earlier tokens
        past = seqs[i] - qlens[i]
        for a in range(0, past, 8192):
            b = min(past, a + 8192)
            p = torch.arange(a, b, device=dev)
            ps = bt[i, (p // N).long()].long() * N + p % N
            kk = torch.randn(b - a, HKV, D, device=dev)
            kk = (kk / kk.norm(dim=-1, keepdim=True) * 20).to(torch.bfloat16)
            vv = torch.randn(b - a, HKV, D, device=dev).to(torch.bfloat16)
            if bits == 8:
                kv8.store_rows(kk, vv, kvc, ps)
            else:
                store.view(NB * N, HKV, 2 * D)[ps] = torch.cat([kk, vv], -1)
    nbc = -(-max(seqs) // NC) + 1
    NBC = R * nbc + 2
    conv = torch.zeros(NBC, HKV, NC, DC, dtype=torch.bfloat16, device=dev)
    conv[:, :, :, :2 * D] = (torch.randn(NBC, HKV, NC, 2 * D, device=dev) * 0.5).to(torch.bfloat16)
    cbt = (torch.randperm(NBC - 1, device=dev)[:R * nbc] + 1).to(torch.int32).view(R, nbc)
    pos_l, cslot_l, seq_l, qs_l, kvs_l = [], [], [], [], []
    t = 0
    for i in range(R):
        p = torch.arange(seqs[i] - qlens[i], seqs[i], device=dev)
        pos_l.append(p)
        cslot_l.append(cbt[i, (p // NC).long()].long() * NC + p % NC)
        seq_l.append(torch.full((qlens[i],), i, dtype=torch.int32, device=dev))
        qs_l.append(torch.full((qlens[i],), t, dtype=torch.int32, device=dev))
        kvs_l.append(bt[i, (p // N).long()].long() * N + p % N)
        t += qlens[i]
    z64 = torch.zeros(pad, dtype=torch.int64, device=dev)
    z32 = torch.zeros(pad, dtype=torch.int32, device=dev)
    i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)  # noqa: E731
    conv_md = InklingSconvMetadata(block_table=cbt, slot_mapping=torch.cat(cslot_l + [z64 - 1]),
                                   seq_idx=torch.cat(seq_l + [z32]), query_start=torch.cat(qs_l + [z32]))
    md = A.Inkling2AttentionMetadata(
        num_actual_tokens=T0, max_query_len=max(qlens), query_start_loc=i32([0] + list(np.cumsum(qlens))),
        max_seq_len=max(seqs), seq_lens=i32(seqs), block_table=bt, slot_mapping=torch.cat(kvs_l + [z64 - 1]),
        query_lens_cpu=np.array(qlens, dtype=np.int64), seq_lens_cpu=np.array(seqs, dtype=np.int64),
        num_decode_reqs=ndec, num_prefill_reqs=R - ndec, num_decode_tokens=sum(qlens[:ndec]),
        num_prefill_tokens=T0 - sum(qlens[:ndec]))
    sizes = (H * D, H * DREL, H * D, H, HKV * D, HKV * D)
    proj = torch.randn(T, sum(sizes), device=dev)
    # rows whose norms lie far below, around and far above the thresholds; a zero row and a huge one
    row_mul = torch.exp(torch.randn(T, 1, device=dev))
    row_mul[::97] = 0.0
    row_mul[5::211] = 300.0
    proj = (proj * row_mul).to(torch.bfloat16)
    q, r, gate, sinks, k, v = proj.split(sizes, dim=-1)
    q, r, k, v = q * q_mul, r * r_mul, k * kv_mul, v * kv_mul
    q_scale = torch.rand(H, D, device=dev).to(torch.bfloat16) + 0.5
    r_scale = torch.rand(H, DREL, device=dev).to(torch.bfloat16) + 0.5
    rel_proj = SC.shift_rel_proj((torch.randn(DREL, EXT, device=dev) * 0.5).to(torch.bfloat16), is_local)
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
    pos = torch.cat(pos_l + [z64])
    return types.SimpleNamespace(
        T=T, NB=NB, bits=bits, store=store, conv=conv, md=md, conv_md=conv_md, is_local=is_local, positions=pos,
        wts=(q_scale, r_scale, rel_proj, kw, vw), q=q, r=r, gate=gate, sinks=sinks, k=k, v=v, kd=kd, vd=vd, tau=tau)


def layer_of(ns, store, conv):
    if ns.bits == 8:
        kvx = torch.as_strided(store, (ns.NB, HKV, N, 2 * D), (PAGE, 2 * D, HKV * 2 * D, 1))
    else:
        kvx = store.permute(0, 2, 1, 3)
    return make_layer(ns.is_local, kvx, conv, ns.wts)


class _GridZ:
    def __init__(self, kernel, z):
        self.kernel, self.z = kernel, z

    def __getitem__(self, grid):
        return self.kernel[(grid[0], grid[1], self.z)]


def image_prologue(ns, layer, clipped_q, rel, z):
    """the image's attention_prologue on z of its program kinds (2: K / V, 3: + q, None: all)"""
    T = ns.T
    key_cache, value_cache = layer._split_kv_cache()
    real = SC._attn_prologue_kernel
    if z is not None:
        SC._attn_prologue_kernel = _GridZ(real, z)
    try:
        SC.attention_prologue(
            ns.q.reshape(T, H, D), ns.r.reshape(T, H, DREL), ns.k, ns.v, layer.q_scale, layer.r_scale, ns.tau,
            layer.rel_proj_shifted, layer.k_sconv.conv_weight, layer.v_sconv.conv_weight, ns.kd, ns.vd,
            layer.conv_state.kv_cache, ns.positions, ns.conv_md.block_table, ns.conv_md.seq_idx,
            ns.conv_md.slot_mapping, ns.conv_md.query_start, key_cache, value_cache, ns.md.slot_mapping, clipped_q, rel,
            ns.md.query_start_loc, ns.md.seq_lens, clip_threshold=layer.qk_clip, rel_threshold=layer.rel_clip,
            norm_eps=layer.eps)
    finally:
        SC._attn_prologue_kernel = real


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)


def kernels_case(name, is_local, reqs, bits, **kw):
    """the image's whole prologue against the own kernels: KV cache, conv state, clipped q, relative logits"""
    ns = build(is_local, reqs, bits=bits, **kw)
    T = ns.T
    st0, cc0 = ns.store.clone(), ns.conv.clone()
    l0 = layer_of(ns, st0, cc0)
    q0 = torch.zeros((T, H, D), dtype=torch.bfloat16, device=dev)
    rel0 = torch.full((T + 128, H, EXT + 256), 7.0, dtype=torch.bfloat16, device=dev)
    image_prologue(ns, l0, q0, rel0, None)
    st1, cc1 = ns.store.clone(), ns.conv.clone()
    l1 = layer_of(ns, st1, cc1)
    q1 = torch.zeros((T, H, D), dtype=torch.bfloat16, device=dev)
    rc = torch.zeros((T + 2, H, DREL), dtype=torch.bfloat16, device=dev)
    kc, vc = l1._split_kv_cache()
    cm, md = ns.conv_md, ns.md
    kvtile.kv_store(ns.k, ns.v, l1.k_sconv.conv_weight, l1.v_sconv.conv_weight, ns.kd, ns.vd, cc1, ns.positions,
                    cm.block_table, cm.seq_idx, cm.slot_mapping, cm.query_start, kc, vc, md.slot_mapping,
                    clip_threshold=l1.qk_clip, norm_eps=l1.eps)
    relrows.clip_qr(ns.q.reshape(T, H, D), ns.r.reshape(T, H, DREL), l1.q_scale, l1.r_scale, ns.tau, l1.qk_clip,
                    l1.rel_clip, q1, rc)
    tab = relrows.table(l1.rel_proj_shifted)
    nd_rel, n_rel = 0, 0
    for row0, n in ((0, T), (0, min(T, 1000)), (T // 3, T - T // 3), (max(0, T - 5), min(T, 5))):
        rel1 = torch.full((n + 128, H, EXT + 256), 5.0, dtype=torch.bfloat16, device=dev)
        relrows.rel_rows(rc, tab, cm.seq_idx, md.query_start_loc, md.seq_lens, rel1, row0, n, is_local)
        torch.cuda.synchronize()
        nd_rel += int((rel1[:n].view(torch.int16) != rel0[row0:row0 + n].view(torch.int16)).sum())
        n_rel += rel1[:n].numel()
        del rel1
    # r clipped in place where it lies in a row-strided tensor (as in the projection's output: other columns follow
    # each row's r; they must stay as they are), and the rows computed from there
    wide = torch.cat([ns.r, ns.gate[:, :384]], dim=1).contiguous()
    r_in = wide[:, :H * DREL].view(T, H, DREL)
    fits = relrows.reads_inside(r_in, T) and not relrows.reads_inside(ns.r.contiguous().view(T, H, DREL), T)
    relrows.clip_qr(ns.q.reshape(T, H, D), r_in, l1.q_scale, l1.r_scale, ns.tau, l1.qk_clip, l1.rel_clip, None, r_in)
    rel2 = torch.full((T + 128, H, EXT + 256), 5.0, dtype=torch.bfloat16, device=dev)
    relrows.rel_rows(r_in, tab, cm.seq_idx, md.query_start_loc, md.seq_lens, rel2, 0, T, is_local)
    torch.cuda.synchronize()
    nd_in = int((rel2[:T].view(torch.int16) != rel0[:T].view(torch.int16)).sum())
    nd_in += int((r_in.reshape(T, -1).view(torch.int16) != rc[:T].reshape(T, -1).view(torch.int16)).sum())
    nd_in += int((wide[:, H * DREL:].view(torch.int16) != ns.gate[:, :384].view(torch.int16)).sum())
    del rel2, wide
    # q clipped in place in a row-strided tensor (rows at multiples of 16 bytes, as FA4 reads them)
    wide = torch.cat([ns.q, ns.gate[:, :1040]], dim=1).contiguous()
    q_in = wide[:, :H * D].view(T, H, D)
    relrows.clip_qr(q_in, ns.r.reshape(T, H, DREL), l1.q_scale, l1.r_scale, ns.tau, l1.qk_clip, l1.rel_clip, q_in, None)
    torch.cuda.synchronize()
    nd_in += int((q_in.reshape(T, -1).view(torch.int16) != q0.reshape(T, -1).view(torch.int16)).sum())
    nd_in += int((wide[:, H * D:].view(torch.int16) != ns.gate[:, :1040].view(torch.int16)).sum())
    del wide
    nd_kv = int((st0 != st1).sum()) if bits == 8 else int((st0.view(torch.int16) != st1.view(torch.int16)).sum())
    nd_cc = int((cc0.view(torch.int16) != cc1.view(torch.int16)).sum())
    nd_q = int((q0.view(torch.int16) != q1.view(torch.int16)).sum())
    clipped = float((q1.float().norm(dim=-1) > 22.0).float().mean())
    check(name, nd_kv == 0 and nd_cc == 0 and nd_q == 0 and nd_rel == 0 and nd_in == 0 and fits,
          f"differing: KV cache {nd_kv} of {st0.numel()}, conv state {nd_cc}, clipped q {nd_q} of {q0.numel()} "
          f"({100 * clipped:.0f}% of the q rows at the clip), relative logits {nd_rel} of {n_rel}, with q and r "
          f"clipped in place {nd_in}")


def step_case(name, is_local, reqs, ndec=0, pad=0, bits=8, cap=None, whole=False, **kw):
    """the image's attention step against the step with the own kernels (cut in pieces or one piece)"""
    ns = build(is_local, reqs, bits=bits, ndec=ndec, pad=pad, **kw)
    CTX.attn_metadata = {"attn": ns.md, "conv": ns.conv_md}
    saved = kv8prompt.CAP_TOKENS
    if cap is not None:
        kv8prompt.CAP_TOKENS = cap
    res, took = [], 0
    orig = attnsub._split

    def counting(*a, **k):
        nonlocal took
        r = orig(*a, **k)
        took += bool(r)
        return r
    attnsub._split = counting
    try:
        for own in (False, True):
            st, cc = ns.store.clone(), ns.conv.clone()
            layer = layer_of(ns, st, cc)
            out = torch.full((ns.T, H * D), 7.0, dtype=torch.bfloat16, device=dev)
            args = (ns.positions, ns.q, ns.r, ns.gate, ns.sinks, ns.k, ns.v, ns.kd, ns.vd, ns.tau, out)
            if own:
                A.Inkling2Attention._attention(layer, *args)
            else:
                RAW(layer, *args)
            torch.cuda.synchronize()
            res.append((out, st, cc))
    finally:
        kv8prompt.CAP_TOKENS = saved
        attnsub._split = orig
    (o0, s0, c0), (o1, s1, c1) = res
    nd_o = int((o0.view(torch.int16) != o1.view(torch.int16)).sum())
    nd_kv = int((s0 != s1).sum()) if bits == 8 else int((s0.view(torch.int16) != s1.view(torch.int16)).sum())
    nd_cc = int((c0.view(torch.int16) != c1.view(torch.int16)).sum())
    check(name, nd_o == 0 and nd_kv == 0 and nd_cc == 0 and took == (0 if whole else 1),
          f"own path taken {took}; differing: output {nd_o} of {o0.numel()}, KV cache {nd_kv}, conv state {nd_cc}")


S = attnsub.SUB
BIG = 3000 if QUICK else 16384
for bits in (8, 16):
    for is_local in (True, False):
        kind = f"{'window' if is_local else 'full'} layer, {bits}-bit cache"
        kernels_case(f"kernels, {kind}, one fresh prompt of {BIG} rows", is_local, [(BIG, BIG)], bits)
        kernels_case(f"kernels, {kind}, three requests with history, 77 padding rows", is_local,
                     [(BIG // 3, BIG // 3 + 5000), (BIG // 2, 9000 + BIG // 2), (131, 131)], bits, pad=77, seed=11)
        kernels_case(f"kernels, {kind}, large q / r / k / v (clips active)", is_local, [(BIG // 2, BIG // 2 + 300)], bits,
                     q_mul=8.0, r_mul=6.0, kv_mul=6.0, seed=5)
        kernels_case(f"kernels, {kind}, small values (no clip), odd row count", is_local, [(1237, 4000)], bits,
                     q_mul=0.1, r_mul=0.05, kv_mul=0.05, seed=7)
        if QUICK:
            break
step_case("step, window, one prompt of 3.5 pieces (fresh)", True, [(3 * S + S // 2, 3 * S + S // 2)])
step_case("step, window, one piece (a prompt call below the piece size)", True, [(S - 24, 3000 + S)])
step_case("step, full, one chunk of 6,000 rows at 9,000", False, [(6000, 15000)])
step_case("step, full, 16-bit cache, chunk of 6,000 rows at 9,000", False, [(6000, 15000)], bits=16)
step_case("step, full, 2,348 rows at 9,000: the plan splits the keys, the image's step runs", False, [(2348, 11348)],
          whole=True)
step_case("step, window, 16-bit cache, three requests", True, [(S + 77, S + 77), (S // 2, 5000), (S + 200, 3000 + S + 200)],
          bits=16)
step_case("step, full, three requests (cut inside)", False, [(S + 77, 2 * S), (S - 100, 7000), (4 * S + 1, 4 * S + 1)])
step_case("step, full, 4 decode requests (1 and 3 rows) and two prompts", False,
          [(1, 3000), (3, 4100), (1, 700), (3, 5000), (3 * S + 500, 9000), (3 * S, 3 * S)], ndec=4)
step_case("step, window, 2 decode rows and a prompt, 192 padding rows", True, [(1, 2000), (1, 3000), (2 * S, 2 * S + 1000)],
          ndec=2, pad=192)
step_case("step, window, 2 decode rows and a small prompt (one piece), 64 padding rows", True,
          [(1, 2000), (1, 3000), (S, 5 * S)], ndec=2, pad=64)
step_case("step, full, 8-bit request by request (scratch of 16,384 tokens)", False, [(5600, 11000), (5700, 10000)],
          cap=16384)
step_case("step, window, 8-bit request by request (scratch of 16,384 tokens)", True,
          [(6000, 9000), (6000, 7000), (6000, 6000)], cap=16384)
if not QUICK:
    step_case("step, window, a 16,384-row chunk at 32,768", True, [(16384, 32768)], seed=21)
    step_case("step, full, a 16,384-row chunk at 32,768", False, [(16384, 32768)], seed=22)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
