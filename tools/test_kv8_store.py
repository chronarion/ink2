"""Unit test of the 8-bit KV store (ink2/kv8.py), in the image on one GPU:
  - the attention prologue with the store patch writing into an 8-bit cache == the 16-bit prologue's rows encoded by
    the torch reference (codes and exponent bytes, bit for bit), for a window layer (static conv) and a full layer
    (dynamic conv, log-scaled q); the prologue's other outputs (clipped q, relative logits) are unchanged;
  - the drafter's store (store_rows) == the reference;
  - dequant_pages(store) == decode_ref(encode_ref(rows)), and decode(encode(x)) is idempotent.
   In the serving image, with this repository mounted, on one GPU:
     python3 -I tools/test_kv8_store.py [int8_32|int8_row|mxfp8]"""
import os
import sys

scheme = sys.argv[1] if len(sys.argv) > 1 else "int8_32"
os.environ["INK2_KV_BITS"] = "8"
os.environ["INK2_KV8_SCHEME"] = scheme
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import torch  # noqa: E402

from ink2 import kv8  # noqa: E402
from vllm.models.inkling2.ops import sconv  # noqa: E402

kv8._patch_prologue_store()
dev = "cuda"
torch.manual_seed(0)
H, HQ, D, DREL, W, EXT = 8, 48, 128, 16, 4, 1024
N, NB = 64, 40                                   # KV block size, KV blocks
DC, NBC, NC = 2048, 200, 4                       # conv state per head width, blocks, block size
ok = True


def page_views(dtype):
    if dtype == torch.bfloat16:
        buf = torch.zeros(NB, N, H, 2 * D, dtype=torch.bfloat16, device=dev)
        return buf, buf[..., :D], buf[..., D:]
    _, _, page = kv8.page_bytes(N, H, D)
    raw = torch.zeros(NB, page, dtype=torch.uint8, device=dev)
    view = torch.as_strided(raw, (NB, N, H, 2 * D), (page, H * 2 * D, 2 * D, 1))
    return raw, view[..., :D], view[..., D:]


def run(dynamic, kc, vc, inputs):
    (q, r, k, v, q_scale, r_scale, tau, rel_proj, kw, vw, kd, vd, positions, bt, seq_idx, cslot, qstart, kvslot,
     cu, seqlens) = inputs
    cache = torch.zeros(NBC, H, NC, DC, dtype=torch.bfloat16, device=dev)
    T = q.shape[0]
    q_out = torch.zeros_like(q)
    rel_out = torch.zeros(T + 128, HQ, EXT + 256, dtype=torch.bfloat16, device=dev)
    sconv.attention_prologue(q, r, k, v, q_scale, r_scale, tau, rel_proj, kw, vw, kd, vd, cache, positions, bt,
                             seq_idx, cslot, qstart, kc, vc, kvslot, q_out, rel_out, cu, seqlens,
                             clip_threshold=22.627416997969522, rel_threshold=8.0, norm_eps=1e-6)
    torch.cuda.synchronize()
    return q_out, rel_out


for dynamic in (False, True):
    T = 300
    q = torch.randn(T, HQ, D, device=dev).to(torch.bfloat16)
    r = torch.randn(T, HQ, DREL, device=dev).to(torch.bfloat16)
    k = (torch.randn(T, H * D, device=dev) * torch.exp(torch.randn(T, 1, device=dev))).to(torch.bfloat16)
    v = torch.randn(T, H * D, device=dev).to(torch.bfloat16)
    k[7] = 0                                                        # a zero row
    k[8, 5] = 300.0                                                 # one huge value
    q_scale = torch.rand(HQ, D, device=dev).to(torch.bfloat16)
    r_scale = torch.rand(HQ, DREL, device=dev).to(torch.bfloat16)
    rel_proj = sconv.shift_rel_proj(torch.randn(DREL, EXT, device=dev).to(torch.bfloat16), not dynamic)
    if dynamic:
        kw = torch.randn(W, H * D, device=dev).to(torch.bfloat16) * 0.3
        vw = torch.randn(W, H * D, device=dev).to(torch.bfloat16) * 0.3
        kd = torch.randn(T, H * W, device=dev).to(torch.bfloat16) * 0.1
        vd = torch.randn(T, H * W, device=dev).to(torch.bfloat16) * 0.1
        tau = (1.0 + 0.1 * torch.rand(T, device=dev)).float()
    else:
        kw = torch.randn(H * D, W, device=dev).to(torch.bfloat16) * 0.3
        vw = torch.randn(H * D, W, device=dev).to(torch.bfloat16) * 0.3
        kd = vd = None
        tau = None
    positions = torch.arange(T, device=dev, dtype=torch.int64)
    nbc = -(-T // NC)
    bt = torch.randperm(NBC - 1, device=dev)[:nbc].to(torch.int32)[None, :] + 1
    seq_idx = torch.zeros(T, dtype=torch.int32, device=dev)
    cslot = (bt[0, positions // NC].long() * NC + positions % NC)
    qstart = torch.zeros(T, dtype=torch.int32, device=dev)
    kblocks = torch.randperm(NB - 1, device=dev)[:-(-T // N)] + 1
    kvslot = kblocks[positions // N] * N + positions % N
    kvslot[11] = -1                                                 # a padding row
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    seqlens = torch.tensor([T], dtype=torch.int32, device=dev)
    inputs = (q, r, k, v, q_scale, r_scale, tau, rel_proj, kw, vw, kd, vd, positions, bt, seq_idx, cslot, qstart,
              kvslot, cu, seqlens)
    buf16, kc16, vc16 = page_views(torch.bfloat16)
    qo16, ro16 = run(dynamic, kc16, vc16, inputs)
    raw8, kc8, vc8 = page_views(torch.uint8)
    qo8, ro8 = run(dynamic, kc8, vc8, inputs)
    same_other = torch.equal(qo16, qo8) and torch.equal(ro16.nan_to_num(7.0), ro8.nan_to_num(7.0))
    # expected 8-bit pages: the bf16 rows encoded
    sel = kvslot >= 0
    slots = kvslot[sel]
    blk, pos = slots // N, slots % N
    rows16 = buf16[blk, pos]                                         # [S, H, 2D]
    codes, eb = kv8.encode_ref(rows16.reshape(-1, H, 2, D))          # [S, H, 2, D], [S, H, 2, G]
    data, scales, page = kv8.page_bytes(N, H, D)
    got_codes = raw8[:, :data].reshape(NB, N, H, 2, D)[blk, pos]
    got_eb = raw8[:, data:data + N * H * 2 * kv8.G].reshape(NB, H, 2, N, kv8.G).permute(0, 3, 1, 2, 4)[blk, pos]
    same_codes = torch.equal(got_codes, codes)
    same_eb = torch.equal(got_eb, eb)
    # nothing else written: rows of other slots still zero
    mask = torch.ones(NB, N, dtype=torch.bool, device=dev)
    mask[blk, pos] = False
    untouched = int(raw8[:, :data].reshape(NB, N, -1)[mask].count_nonzero()) == 0
    # dequant round trip
    deq = kv8.dequant_pages(torch.as_strided(raw8, (NB, H, N, 2 * D), (page, 2 * D, H * 2 * D, 1)),
                            torch.arange(NB, device=dev))[blk, pos]
    same_deq = torch.equal(deq.view(torch.int16), kv8.decode_ref(codes, eb).reshape(-1, H, 2 * D).view(torch.int16))
    rel = ((deq.float() - rows16.float()) ** 2).sum() / (rows16.float() ** 2).sum()
    print(f"{scheme} {'full (dynamic)' if dynamic else 'window (static)'}: codes == reference {same_codes}, exponents "
          f"== reference {same_eb}, other rows untouched {untouched}, q / relative logits unchanged {same_other}, "
          f"dequant == reference {same_deq}; rel RMS error {rel.sqrt():.5f}")
    ok &= same_codes and same_eb and untouched and same_other and same_deq

# the drafter's store
T = 257
kk = (torch.randn(T, H, D, device=dev) * torch.exp(torch.randn(T, H, 1, device=dev))).to(torch.bfloat16)
vv = torch.randn(T, H, D, device=dev).to(torch.bfloat16)
raw8, kc8, vc8 = page_views(torch.uint8)
data, scales, page = kv8.page_bytes(N, H, D)
layer = torch.as_strided(raw8, (NB, H, N, 2 * D), (page, 2 * D, H * 2 * D, 1))
slots = torch.randperm(NB * N, device=dev)[:T]
slots[3] = -1
kv8.store_rows(kk, vv, layer, slots)
torch.cuda.synchronize()
sel = slots >= 0
blk, pos = slots[sel] // N, slots[sel] % N
codes, eb = kv8.encode_ref(torch.stack([kk[sel], vv[sel]], 2))      # [S, H, 2, D]
got_codes = raw8[:, :data].reshape(NB, N, H, 2, D)[blk, pos]
got_eb = raw8[:, data:data + N * H * 2 * kv8.G].reshape(NB, H, 2, N, kv8.G).permute(0, 3, 1, 2, 4)[blk, pos]
same = torch.equal(got_codes, codes) and torch.equal(got_eb, eb)
print(f"{scheme} drafter store_rows == reference: {same}")
ok &= same
# idempotence of decode(encode(x))
x = (torch.randn(4096, D, device=dev) * torch.exp(torch.randn(4096, 1, device=dev) * 2)).to(torch.bfloat16)
a = kv8.decode_ref(*kv8.encode_ref(x))
b = kv8.decode_ref(*kv8.encode_ref(a))
idem = torch.equal(a.view(torch.int16), b.view(torch.int16))
print(f"{scheme} decode(encode(x)) idempotent: {idem}")
ok &= idem
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
