"""Unit test of the 8-bit prompt path (ink2/kv8prompt.py) on one GPU: the image's FA4 call (`_fa4_attention`) through
the widening scratch on an 8-bit cache == the same call on the dequantized bf16 cache, bit for bit (window and full
layers, several requests, chunks at offsets); and a full-attention request larger than the scratch (pieces + merge)
close to it (relative error, not bits).
   In the serving image, with this repository mounted, on one GPU:
     python3 -I tools/test_kv8_prompt.py [int8_32|int8_row]"""
import os
import sys

os.environ["INK2_KV_BITS"] = "8"
os.environ["INK2_KV8_SCHEME"] = sys.argv[1] if len(sys.argv) > 1 else "int8_32"
os.environ["INK2_KV8_PROMPT_TOKENS"] = "16384"                      # small scratch: the long case runs in pieces
os.environ["INK2_KV8_PROMPT_QSUB"] = "1024"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ink2 import kv8, kv8prompt  # noqa: E402
from vllm.models.inkling2 import attention as A  # noqa: E402

dev = "cuda"
torch.manual_seed(2)
H, HKV, D, N, EXT = 48, 8, 128, 64, 1024
_, _, PAGE = kv8.page_bytes(N, HKV, D)
ok = True


class Layer:
    pass


def make_layer(is_local, kv):
    m = object.__new__(A.Inkling2Attention)
    torch.nn.Module.__init__(m)
    m.is_local = is_local
    m.head_dim = D
    m.num_heads = H
    m.num_kv_heads = HKV
    m.sliding_window = EXT
    m.window_size = (EXT - 1, 0) if is_local else (-1, -1)
    m.scaling = D ** -0.5
    m.kv_cache = kv
    return m


def make_md(qlens, seqs, bt):
    T = sum(qlens)
    cu = torch.tensor([0] + list(np.cumsum(qlens)), dtype=torch.int32, device=dev)
    return A.Inkling2AttentionMetadata(
        num_actual_tokens=T, max_query_len=max(qlens), query_start_loc=cu, max_seq_len=max(seqs),
        seq_lens=torch.tensor(seqs, dtype=torch.int32, device=dev), block_table=bt,
        slot_mapping=torch.zeros(T, dtype=torch.int64, device=dev),
        query_lens_cpu=np.array(qlens, dtype=np.int64), seq_lens_cpu=np.array(seqs, dtype=np.int64),
        num_decode_reqs=0, num_prefill_reqs=len(qlens), num_decode_tokens=0, num_prefill_tokens=T)


def run_case(name, is_local, qlens, seqs, exact=True):
    global ok
    R = len(qlens)
    nblk = [-(-s // N) for s in seqs]
    NB = sum(nblk) + 4
    raw = torch.zeros(NB, PAGE, dtype=torch.uint8, device=dev)
    layer8 = torch.as_strided(raw, (NB, HKV, N, 2 * D), (PAGE, 2 * D, HKV * 2 * D, 1))
    k = torch.randn(NB * N, HKV, D, device=dev)
    k = k / k.norm(dim=-1, keepdim=True) * (22.6 * torch.rand(NB * N, HKV, 1, device=dev))
    v = torch.randn(NB * N, HKV, D, device=dev)
    v = v / v.pow(2).mean(-1, keepdim=True).sqrt()
    kv8.store_rows(k.to(torch.bfloat16), v.to(torch.bfloat16), layer8, torch.arange(NB * N, device=dev))
    deq = kv8.dequant_pages(layer8, torch.arange(NB, device=dev))                 # [B, N, H, C] bf16
    layer16 = deq.permute(0, 2, 1, 3)                                              # [B, H, N, C] view
    perm = torch.randperm(NB - 1, device=dev) + 1
    bt = torch.zeros(R, max(nblk) + 3, dtype=torch.int32, device=dev)
    o = 0
    for i in range(R):
        bt[i, :nblk[i]] = perm[o:o + nblk[i]].to(torch.int32)
        o += nblk[i]
    T = sum(qlens)
    q = (torch.randn(T, H, D, device=dev) * 2).to(torch.bfloat16)
    rel = torch.randn(T + 128, H, EXT + 256, device=dev).to(torch.bfloat16)
    md = make_md(qlens, seqs, bt)
    splits, sched = A.plan_attention(is_local, md.query_lens_cpu, md.seq_lens_cpu, H, HKV)
    outs = []
    for kvc in (layer16, layer8):
        m = make_layer(is_local, kvc)
        out = torch.full((T, H, D), 7.0, dtype=torch.float32, device=dev)
        lse = torch.full((H, T), 7.0, dtype=torch.float32, device=dev)
        if kvc.dtype == torch.uint8:
            kv8prompt.fa4_attention(m, A.Inkling2Attention._fa4_attention, md, q, rel, out, lse, splits, sched, 0)
        else:
            A.Inkling2Attention._fa4_attention(m, md, q, rel, out, lse, splits, sched, 0)
        torch.cuda.synchronize()
        outs.append((out, lse))
    (o16, l16), (o8, l8) = outs
    same = torch.equal(o16, o8) and torch.equal(l16, l8)
    rel_err = float(((o8 - o16) ** 2).sum().sqrt() / (o16 ** 2).sum().sqrt())
    lse_err = float((l8 - l16).abs().max())
    good = same if exact else (rel_err < 5e-3 and lse_err < 1e-3)     # pieces: upstream FA4's bf16 output
    print(f"{name}: {'identical' if same else 'differs'}; rel error {rel_err:.2e}, max |d lse| {lse_err:.2e} "
          f"-> {'ok' if good else 'FAIL'}", flush=True)
    ok &= good


run_case("window, one fresh prompt of 3000", True, [3000], [3000])
run_case("window, chunk of 2000 at 5000", True, [2000], [7000])
run_case("window, three requests", True, [500, 1500, 64], [500, 9000, 2000])
run_case("full, one fresh prompt of 4000", False, [4000], [4000])
run_case("full, chunk of 3000 at 9000", False, [3000], [12000])
run_case("full, two requests", False, [1000, 2000], [6000, 2000])
run_case("full, pieces: chunk of 3000 at 40000 (scratch 16384)", False, [3000], [43000], exact=False)
run_case("full, pieces: two requests over the scratch", False, [700, 900], [30000, 26000], exact=False)
run_case("full, request by request: two requests that fit the scratch alone, not together", False, [700, 900],
         [10000, 9000], exact=False)
run_case("window, request by request: 20 requests whose windows exceed the scratch together", True, [64] * 20,
         [5000 + 37 * i for i in range(20)], exact=False)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
