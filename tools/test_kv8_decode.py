"""Unit test of the 8-bit decode / verify / draft attention kernel (ink2/kv8attn.py) on one GPU: for random requests
(context lengths across page and tile boundaries, 1-10 query tokens, window and full layers, 1 and many splits,
DSpark draft blocks), the kernel on an 8-bit cache == the image's bf16 kernel (`_decode_attention`) on the dequantized
cache, bit for bit (outputs, incl. the fused-gate single-split path and the split combine).
   In the serving image, with this repository mounted, on one GPU:
     python3 -I tools/test_kv8_decode.py [rounds] [int8_32|int8_row]"""
import os
import sys
import time

os.environ["INK2_KV_BITS"] = "8"
os.environ["INK2_KV8_SCHEME"] = sys.argv[2] if len(sys.argv) > 2 else "int8_32"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import torch  # noqa: E402

from ink2 import kv8, kv8attn  # noqa: E402
from vllm.models.inkling2.ops import attention as OA  # noqa: E402

rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
dev = "cuda"
torch.manual_seed(1)
H, HKV, D, N = 48, 8, 128, 64
EXT = 1024
ok = True
_, _, PAGE_BYTES = kv8.page_bytes(N, HKV, D)


def make_cache(NB):
    raw = torch.zeros(NB, PAGE_BYTES, dtype=torch.uint8, device=dev)
    layer = torch.as_strided(raw, (NB, HKV, N, 2 * D), (PAGE_BYTES, 2 * D, HKV * 2 * D, 1))   # [B, H, N, C]
    return raw, layer


def fill(layer, NB):
    """every slot: random K (clip-norm-like and multi-scale) and V (RMS 1) rows, through the 8-bit store"""
    T = NB * N
    k = torch.randn(T, HKV, D, device=dev)
    k = k / k.norm(dim=-1, keepdim=True) * (22.6 * torch.rand(T, HKV, 1, device=dev))
    v = torch.randn(T, HKV, D, device=dev)
    v = v / v.pow(2).mean(-1, keepdim=True).sqrt()
    slots = torch.arange(T, device=dev)
    kv8.store_rows(k.to(torch.bfloat16), v.to(torch.bfloat16), layer, slots)


def views8(layer):
    kv = layer.transpose(1, 2)                         # [B, N, H, C]
    return kv[..., :D], kv[..., D:]


def views16(layer, NB):
    deq = kv8.dequant_pages(layer, torch.arange(NB, device=dev))      # [B, N, H, C] bf16
    return deq[..., :D], deq[..., D:], deq


n_cases = 0
t0 = time.time()
for rnd in range(rounds):
    for is_local in (False, True):
        for draft in (False, True):
            R = int(torch.randint(1, 9, (1,)))
            if draft:
                qlens = [8] * R
                window = (EXT + 8) if is_local else 0
            else:
                qmax = 10
                qlens = [int(torch.randint(1, qmax + 1, (1,))) for _ in range(R)]
                window = EXT if is_local else 0
            seqs = [int(torch.randint(ql, 6000, (1,))) for ql in qlens]
            nblk = [-(-s // N) for s in seqs]
            NB = sum(nblk) + 3
            raw, layer = make_cache(NB)
            fill(layer, NB)
            perm = torch.randperm(NB - 1, device=dev) + 1
            maxb = max(nblk) + 2
            bt = torch.zeros(R, maxb, dtype=torch.int32, device=dev)
            o = 0
            for i in range(R):
                bt[i, :nblk[i]] = perm[o:o + nblk[i]].to(torch.int32)
                o += nblk[i]
            T = sum(qlens)
            cu = torch.tensor([0] + list(torch.tensor(qlens).cumsum(0)), dtype=torch.int32, device=dev)
            sl = torch.tensor(seqs, dtype=torch.int32, device=dev)
            q = (torch.randn(T, H, D, device=dev) * 2).to(torch.bfloat16)
            if draft:
                rgs = None
                scale = D ** -0.5
                max_q = 8
            else:
                rel = (torch.randn(T + 128, H, EXT + 256, device=dev)).to(torch.bfloat16)
                gate = torch.randn(T, H * D, device=dev).to(torch.bfloat16)
                sinks = torch.randn(T, H, device=dev).to(torch.bfloat16)
                rgs = (rel, gate, sinks)
                scale = D ** -0.5
                max_q = max(qlens)
            plan = OA.plan_decode_attention(is_local, R, max_q, H, HKV, EXT)
            for splits in sorted({1, max(plan, 1), 3}):
                k8, v8 = views8(layer)
                k16, v16, deq = views16(layer, NB)
                out8 = torch.full((T, H * D), 7.0, dtype=torch.bfloat16, device=dev)
                out16 = torch.full((T, H * D), 7.0, dtype=torch.bfloat16, device=dev)
                kv8attn.decode_attention8(q, k8, v8, out8, rgs, bt, sl, cu, max_q, T, scale, window, splits)
                OA._decode_attention(q, k16, v16, out16, rgs, bt, sl, cu, max_q, T, scale, window, splits)
                torch.cuda.synchronize()
                same = torch.equal(out8.view(torch.int16), out16.view(torch.int16))
                nd = int((out8.view(torch.int16) != out16.view(torch.int16)).sum())
                n_cases += 1
                if not same or n_cases <= 6:
                    print(f"{'window' if is_local else 'full'} {'draft' if draft else 'verify'} R={R} qlens={qlens[:4]} "
                          f"seqs={seqs[:4]} splits={splits}: identical {same} ({nd} values differ, "
                          f"max |d| {float((out8.float() - out16.float()).abs().max()):.3e})", flush=True)
                ok &= same
print(f"{n_cases} cases in {time.time() - t0:.1f} s: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
