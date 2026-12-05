"""Unit test of the fused draft-step kernels (ink2/draftfuse.py, INK2_DRAFT_FUSE=1).
Kernels against the image's kernels (run in Triton's interpreter, whose conversion to bf16 is made to round to nearest
even here, as the GPU does) or torch references of the same arithmetic:
  - mix: the context step's mixes (5 layers) and the recurrent head's anchor mix (its row from the query starts and
    rejected counts) == the image's _mix_rmsnorm_kernel on those rows;
  - qkv: the per-layer kernel: q heads == the image's _qk_norm_rope_kernel (in place), the 8-bit cache rows ==
    ink2/kv8.py's encoding of the image's normed / rotated keys and the values, padding slots untouched, the
    attention output's rows past the real tokens zero;
  - ctxkv: the context keys / values of 5 layers (their own caches and slot rows) == RMSNorm + the image's RoPE +
    the encoding;
  - embed: residual and layer 0's normed input == the torch reference (embedding row, its RMSNorm, mask rows);
  - markov: the Markov step (zero state + anchors at step 0, ping-pong states after; 1-5 sampled positions) against
    the torch reference of the image's step (cat, product + context, the gate's bf16 roundings): on the CPU at most a
    few values one bf16 step apart (the product's sums in another order), on the GPU within a small absolute error;
    the sampling positions / slots written position-major; the previous draft written into draft_tokens;
  - mctx: the recurrent head's context of the sampled positions (one kernel) == the image's
    Inkling2MarkovHead.context (fp32 sums in another order);
  - fold: the int8 fold with the soft-cap epilogue == the int8 fold, then the image's add_softcap arithmetic;
  - integ: one draft step of a small drafter built from the image's own classes (dspark.py, speculator.py, draftw's
    sampling loop): the image's methods against the fused ones on the same inputs: f_rnn, every layer's 8-bit cache
    (context and block rows), the attention's inputs, the drafter's output, the draft logits cache and the drafts;
    also with the drafter's cache not 8-bit (KV_BITS=16: the context step and the attention fall back to the image's
    code, the embedding and the sampling stay fused).
   CPU (Triton's interpreter), in the serving image, this repository mounted, one core:
     CUDA_VISIBLE_DEVICES= TRITON_INTERPRET=1 python3 -I tools/test_draftfuse.py [sections]
   GPU: python3 -I tools/test_draftfuse.py --gpu [sections]"""
import os
import sys
import time

GPU = "--gpu" in sys.argv
if not GPU:
    os.environ.setdefault("TRITON_INTERPRET", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["INK2_KV_BITS"] = "8"
os.environ["INK2_DRAFT_FUSE"] = "1"
os.environ["INK2_DRAFT_W8"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import numpy as np  # noqa: E402
import torch  # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ALL = ["mix", "qkv", "ctxkv", "embed", "markov", "mctx", "fold", "integ"]
SECTIONS = ARGS or ALL
DEV = torch.device("cuda" if GPU else "cpu")
if not GPU:
    torch.set_num_threads(1)
    # the interpreter converts fp32 to bf16 by truncation; the GPU rounds to nearest even. Round here too, so that the
    # image's kernels run in the interpreter give the GPU's bits (references for the fused kernels)
    import triton.language as tl
    from triton.runtime import interpreter as _I
    _cast = _I.InterpreterBuilder.cast_impl

    def _cast_rne(self, src, dst_type):
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            b = src.data.astype(np.float32).view(np.uint32).astype(np.uint64)
            r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
            return _I.TensorHandle(r, dst_type.scalar)
        return _cast(self, src, dst_type)
    _I.InterpreterBuilder.cast_impl = _cast_rne
    _addmm = torch.addmm

    def _addmm_cpu(c, a, b, *args, out_dtype=None, **kw):      # CPU torch has no addmm(..., out_dtype)
        if out_dtype is None:
            return _addmm(c, a, b, *args, **kw)
        return _addmm(c.to(out_dtype), a.to(out_dtype), b.to(out_dtype), *args, **kw)
    torch.addmm = _addmm_cpu
    torch.cuda.is_current_stream_capturing = lambda: False   # (no CUDA here: it would raise)

from ink2 import draftfuse as F  # noqa: E402
from ink2 import draftw8 as W  # noqa: E402
from ink2 import kv8  # noqa: E402
from vllm.models.inkling2.ops import dspark as OD  # noqa: E402

torch.manual_seed(0)
FAIL = []
T0 = time.time()


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail} [{time.time() - T0:.0f} s]", flush=True)
    if not ok:
        FAIL.append(name)


def bits(x):
    return x.view(torch.int16) if x.dtype == torch.bfloat16 else x


def ulps(a, b):
    """bf16 tensors -> (number of elements that differ, largest difference in bf16 steps)"""
    ia, ib = a.view(torch.int16).int(), b.view(torch.int16).int()
    ia = torch.where(ia < 0, -32768 - ia, ia)            # sign-magnitude to a monotone integer
    ib = torch.where(ib < 0, -32768 - ib, ib)
    d = (ia - ib).abs()
    return int((d > 0).sum()), int(d.max()) if d.numel() else 0


def bf(*shape, scale=1.0):
    return (torch.randn(*shape, device=DEV) * scale).to(torch.bfloat16)


def close(n, m, total):
    """the interpreter computes the image's arithmetic exactly: no difference; on the GPU the fused kernels sum in
    other orders (and the flashinfer norms differ in formula): at most one bf16 step, in at most 0.1% of the values"""
    return n == 0 if not GPU else (m <= 1 and n <= max(2, total // 1000))


def kv_bytes_diff(a, b, n, h, d):
    """(differing key bytes, differing value bytes, key bytes) of two 8-bit layer caches (raw pages)"""
    data = n * h * 2 * d
    ca, cb = a[:, :data].view(-1, n, h, 2, d), b[:, :data].view(-1, n, h, 2, d)
    ea = a[:, data:data + n * h * 2 * kv8.G].view(-1, h, 2, n, kv8.G)
    eb = b[:, data:data + n * h * 2 * kv8.G].view(-1, h, 2, n, kv8.G)
    nk = int((ca[..., 0, :] != cb[..., 0, :]).sum()) + int((ea[:, :, 0] != eb[:, :, 0]).sum())
    nv = int((ca[..., 1, :] != cb[..., 1, :]).sum()) + int((ea[:, :, 1] != eb[:, :, 1]).sum())
    return nk, nv, int((ca[..., 0, :] != 0).sum())


def cache_close(nk, nv, kbytes):
    """values are stored as they come (bytes equal); keys carry a norm and a rotation: on the GPU a key a step apart
    can change its code (at most 1% of the key bytes)"""
    return (nk == 0 and nv == 0) if not GPU else (nv == 0 and nk <= max(4, kbytes // 100))


# ---- an 8-bit layer cache as ink2/kv8.py lays it out ------------------------------------------------------------------
def cache8(nb, n, h, d):
    """(raw pages [nb, page] uint8, the layer's [nb, h, n, 2d] view)"""
    _, _, page = kv8.page_bytes(n, h, d)
    raw = torch.zeros(nb, page, dtype=torch.uint8, device=DEV)
    return raw, torch.as_strided(raw, (nb, h, n, 2 * d), (page, 2 * d, h * 2 * d, 1))


def store_ref(raw, k, v, slots, n, h, d):
    """kv8.store_rows' bytes from the torch encoder: k, v [T, h, d] bf16 at slots (< 0 skipped)"""
    data, _, page = kv8.page_bytes(n, h, d)
    sel = slots >= 0
    if not bool(sel.any()):
        return
    blk, pos = slots[sel] // n, slots[sel] % n
    codes, eb = kv8.encode_ref(torch.stack([k[sel], v[sel]], 2))          # [S, h, 2, d], [S, h, 2, G]
    c = raw[:, :data].view(raw.shape[0], n, h, 2, d)
    c[blk, pos] = codes
    e = raw[:, data:data + n * h * 2 * kv8.G].view(raw.shape[0], h, 2, n, kv8.G)
    e.permute(0, 3, 1, 2, 4)[blk, pos] = eb


def rope_ref(x, pos, cs):
    """the image's rope_ on bf16 [T, H, D] (fp32 math, bf16 out) via its kernel"""
    y = x.clone()
    OD.rope_(y, pos, cs)
    return y


def rms_ref(x, w, eps):
    """the fused kernels' RMSNorm formula: bf16(x / sqrt(mean(x^2) + eps) * w) over the last dim, fp32 math"""
    xf = x.float()
    inv = 1.0 / torch.sqrt((xf * xf).sum(-1, keepdim=True) / x.shape[-1] + eps)
    return (xf * inv * w.float()).to(torch.bfloat16)


def cos_sin(max_pos, d, theta=1e6):
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    f = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv[None, :]
    return torch.cat([f.cos(), f.sin()], -1).float().to(DEV)


# ---------------------------------------------------------------------------------------------------------- mix
if "mix" in SECTIONS:
    H, TAPS, NL = 4608, 8, 5
    for R in (1, 3, 16):
        MC = 8 * R
        feats = bf(MC + 40, TAPS * H, scale=2.0)
        alpha = torch.softmax(torch.randn(NL + 1, TAPS, device=DEV), -1)
        wts = bf(NL + 1, H) + 1
        out = torch.empty(NL, MC, H, dtype=torch.bfloat16, device=DEV)
        f_rnn = torch.zeros(R + 2, H, dtype=torch.bfloat16, device=DEV)
        qsl = torch.cat([torch.zeros(1, dtype=torch.int32), torch.randint(0, 9, (R,), dtype=torch.int32).cumsum(0)])
        qsl = qsl.to(DEV)
        nrej = torch.minimum(torch.randint(0, 4, (R,), dtype=torch.int32, device=DEV), qsl[1:] - qsl[:-1])
        F.ctx_mix(feats, alpha, wts, out, f_rnn, qsl, nrej, R, 1e-6)
        dl = [ulps(out[i], OD.mix_rmsnorm(feats[:MC].view(MC, TAPS, H), alpha[i].contiguous(), wts[i].contiguous(),
                                          1e-6)) for i in range(NL)]
        nl_, ml_ = sum(d[0] for d in dl), max(d[1] for d in dl)
        rows = (qsl[1:R + 1] - nrej[:R] - 1).clamp_min(0).long()
        ref = OD.mix_rmsnorm(feats[rows].view(R, TAPS, H), alpha[NL].contiguous(), wts[NL].contiguous(), 1e-6)
        nf, mf = ulps(f_rnn[:R], ref)
        check(f"mix R={R}: the 5 layers' mixes == the image's kernel ({nl_} differ, largest {ml_} steps)",
              close(nl_, ml_, NL * MC * H))
        check(f"mix R={R}: f_rnn (rows {rows.tolist()[:6]}) == the image's anchor mix ({nf} differ, largest {mf}); "
              f"other rows untouched", close(nf, mf, R * H) and int(f_rnn[R:].count_nonzero()) == 0)

# ---------------------------------------------------------------------------------------------------------- qkv
if "qkv" in SECTIONS:
    HQ, HK, D, N, NB = 48, 8, 128, 64, 12
    cs = cos_sin(4096, D)
    for T in (8, 24, 32):
        qkv = bf(T, (HQ + 2 * HK) * D, scale=3.0)
        qkv[1, HQ * D:(HQ + 1) * D] = 0                          # a zero key row
        qw, kw = bf(D) + 1, bf(D) + 1
        pos = torch.randint(0, 4000, (T,), device=DEV)
        slots = torch.randperm(NB * N, device=DEV)[:T]
        slots[T // 2] = -1                                       # a padding row
        raw, layer = cache8(NB, N, HK, D)
        out = torch.full((T, HQ * D), 7.0, dtype=torch.bfloat16, device=DEV)
        mine = qkv.clone()
        F.qkv_post(mine, pos, qw, kw, cs, layer, slots, out, HQ, HK, D, 1e-6)
        ref = qkv.clone()
        OD.qk_norm_rope_(ref, pos, qw, kw, cs, HQ, HK, 1e-6)
        nq, mq = ulps(mine[:, :HQ * D], ref[:, :HQ * D])
        raw_ref = torch.zeros_like(raw)
        store_ref(raw_ref, ref[:, HQ * D:(HQ + HK) * D].view(T, HK, D), ref[:, (HQ + HK) * D:].view(T, HK, D), slots,
                  N, HK, D)
        nk, nv, kb = kv_bytes_diff(raw, raw_ref, N, HK, D)
        zero_ok = bool((out == 0).all())
        v_ok = torch.equal(mine[:, (HQ + HK) * D:], qkv[:, (HQ + HK) * D:])
        check(f"qkv T={T}: q == the image's qk_norm_rope (elements differing: {nq}, largest {mq} steps)",
              close(nq, mq, T * HQ * D))
        check(f"qkv T={T}: 8-bit cache == kv8 encoding of the image's keys / values (key bytes differing {nk} of {kb}, "
              f"value bytes {nv}), padding slot untouched", cache_close(nk, nv, kb))
        check(f"qkv T={T}: the attention output zero-filled; values in qkv untouched", zero_ok and v_ok)

# ---------------------------------------------------------------------------------------------------------- ctxkv
if "ctxkv" in SECTIONS:
    HK, D, N, NB, NL = 8, 128, 64, 16, 5
    cs = cos_sin(4096, D)
    for MC, odd in ((8, False), (40, False), (16, True)):
        if odd:         # views 1 element into a buffer: not 16-byte aligned (the kernel's unaligned path)
            big = bf(NL, MC * 2 * HK * D + 8, scale=2.0)
            kvs = [big[i, 1:1 + MC * 2 * HK * D].view(MC, 2 * HK * D) for i in range(NL)]
        else:
            kvs = [bf(MC, 2 * HK * D, scale=2.0) for _ in range(NL)]
        caches = [cache8(NB, N, HK, D) for _ in range(NL)]
        kw = bf(NL, D) + 1
        pos = torch.randint(0, 4000, (MC,), device=DEV)
        slot_buf = torch.full((3, 512), -1, dtype=torch.int64, device=DEV)
        rows = [0, 2, 1, 2, 0]
        for g in range(3):
            slot_buf[g, :MC] = torch.randperm(NB * N, device=DEV)[:MC]
        slot_buf[1, 3] = -1
        F.ctx_kv(kvs, [c[1] for c in caches], slot_buf, rows, kw, cs, pos, 1e-6, HK, D)
        nk = nv = kb = 0
        for i in range(NL):
            k = rms_ref(kvs[i][:, :HK * D].reshape(MC * HK, D), kw[i], 1e-6).view(MC, HK, D)
            k = rope_ref(k, pos, cs)
            raw_ref = torch.zeros_like(caches[i][0])
            store_ref(raw_ref, k, kvs[i][:, HK * D:].reshape(MC, HK, D), slot_buf[rows[i], :MC], N, HK, D)
            d = kv_bytes_diff(caches[i][0], raw_ref, N, HK, D)
            nk, nv, kb = nk + d[0], nv + d[1], kb + d[2]
        check(f"ctxkv MC={MC}{' (unaligned inputs)' if odd else ''}: 5 layers' caches (slot rows {rows}) == RMSNorm + "
              f"the image's RoPE + kv8 encoding (key bytes differing {nk} of {kb}, value bytes {nv})",
              cache_close(nk, nv, kb))

# ---------------------------------------------------------------------------------------------------------- embed
if "embed" in SECTIONS:
    H, V, BQ = 4608, 3000, 8
    for R in (1, 5):
        T = R * BQ
        table = bf(V, H, scale=0.05)
        ids = torch.randint(0, V, (T,), dtype=torch.int32, device=DEV)
        ew, mask, w0 = bf(H) + 1, bf(H), bf(H) + 1
        res, xn = F.embed(ids, table, ew, 1e-6, mask, w0, 1e-5, BQ)
        e = table[ids[::BQ].long()].float()
        rstd = torch.rsqrt((e * e).sum(-1, keepdim=True) / H + 1e-6)
        anchor = (e * rstd * ew.float()).to(torch.bfloat16)
        ref = mask.expand(T, H).clone()
        ref[::BQ] = anchor
        n1, m1 = ulps(res, ref)
        n2, m2 = ulps(xn, rms_ref(ref, w0, 1e-5))
        check(f"embed R={R}: residual == embedding row RMSNorm / mask rows ({n1} differ, largest {m1} steps)",
              n1 <= T * H // 2000 and m1 <= 1)
        check(f"embed R={R}: layer 0's normed input == RMSNorm(residual) ({n2} differ, largest {m2} steps)",
              n2 <= T * H // 2000 and m2 <= 1)
        if GPU:         # the table in registered host memory, read in place (INK2_EMBED_HOST): the same bits
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
            host = torch.empty(table.shape, dtype=table.dtype)
            assert int(torch.cuda.cudart().cudaHostRegister(host.data_ptr(), host.numel() * 2, 0)) == 0
            host.copy_(table.cpu())
            view = get_accelerator_view_from_cpu_tensor(host)
            res_h, xn_h = F.embed(ids, view, ew, 1e-6, mask, w0, 1e-5, BQ)
            torch.cuda.synchronize()
            check(f"embed R={R}: the table in host memory (device view) gives the same bits",
                  torch.equal(bits(res_h), bits(res)) and torch.equal(bits(xn_h), bits(xn)))
            del view
            torch.cuda.cudart().cudaHostUnregister(host.data_ptr())

# ---------------------------------------------------------------------------------------------------------- markov
def tanh_i(x):
    """the interpreter path's tanh (exp form), fp32"""
    e = torch.exp(-2.0 * x.abs())
    t = (1.0 - e) / (1.0 + e)
    return torch.where(x < 0, -t, t)


def markov_ref(state, prev, w1, wr, ctx, rank):
    """the image's Inkling2MarkovHead.step without the fold: (state, latent); the interpreter's exp / tanh forms"""
    inputs = torch.cat([state, w1[prev]], -1)
    raw = ctx.double() + inputs.double() @ wr[:, :2 * rank].double().T
    r = lambda x: x.float().to(torch.bfloat16).float()  # noqa: E731
    gate, cand, out = r(raw[:, :rank]), r(raw[:, rank:2 * rank]), r(raw[:, 2 * rank:])
    th = tanh_i if not GPU else torch.tanh
    gate = r(1.0 / (1.0 + torch.exp(-gate)))
    cand = r(th(cand))
    keep = r(gate * state.float())
    update = r(r(1.0 - gate) * cand)
    return (keep + update).to(torch.bfloat16), th(out).to(torch.bfloat16)


if "markov" in SECTIONS:
  HID, V, NSPEC = 4608, 5000, 7
  for RANK in (256, 64):
    w1 = bf(V, RANK, scale=0.5)
    wr = bf(3 * RANK, 2 * RANK + 2 * HID, scale=0.05)
    # (1, 5): INK2_DRAFT_CUT=1's widest step (up to 5 drafts at one request)
    for R, NUSE in (((1, 3), (1, 5), (4, 1), (16, 1), (16, 2)) if RANK == 256 else ((3, 2),)):
        ids = torch.randint(0, V, (8 * 64,), dtype=torch.int32, device=DEV)
        anchor = torch.arange(64, device=DEV) * 8
        ctx = torch.randn(NSPEC, R, 3 * RANK, device=DEV)
        dt = torch.full((64, NSPEC), -5, dtype=torch.int64, device=DEV)
        pos_in = torch.randint(5, 9999, (64 * NSPEC,), device=DEV)
        idx_in = torch.randint(0, 64, (64 * NSPEC,), device=DEV)
        pos_t = torch.empty(NUSE, R, dtype=torch.int64, device=DEV)
        idx_t = torch.empty(NUSE, R, dtype=torch.int64, device=DEV)
        st = [torch.empty(R, RANK, dtype=torch.bfloat16, device=DEV) for _ in range(2)]
        lat = torch.empty(R, RANK, dtype=torch.bfloat16, device=DEV)
        ref_state = torch.zeros(R, RANK, dtype=torch.bfloat16, device=DEV)
        prev_ref = ids[anchor[:R]].long()
        prev = ids
        worst, ndiff, ok_pos, ok_dt, big, err, where, again = 0, 0, True, True, 0, 0.0, [], True
        for i in range(NUSE):
            args = (st[(i + 1) % 2], st[i % 2], lat, prev, ids, anchor, w1, wr, ctx[i].contiguous(), R, dt, pos_in,
                    idx_in, pos_t, idx_t, NSPEC, i, NUSE, RANK)
            F.markov_step(*args)
            ref_state, ref_lat = markov_ref(ref_state, prev_ref, w1, wr, ctx[i], RANK)
            for tag, a, b in (("state", st[i % 2], ref_state), ("latent", lat, ref_lat)):
                n, m = ulps(a, b)
                ndiff, worst = ndiff + n, max(worst, m)
                dif = (a.float() - b.float()).abs()          # (values in [-1, 1]: absolute error; ulps explode near 0)
                err = max(err, float(dif.max()))
                bad = dif > 2.0 ** -6
                big += int(bad.sum())
                if bool(bad.any()):
                    blocks = (bad.nonzero()[:, 1] // 16).unique().tolist()
                    where.append(f"step {i} {tag}: {int(bad.sum())} bad in column blocks {blocks[:8]}")
            if GPU:                                          # the same call again: the same bits
                keep = (st[i % 2].clone(), lat.clone())
                F.markov_step(*args)
                again &= torch.equal(keep[0], st[i % 2]) and torch.equal(keep[1], lat)
            ref_state = st[i % 2].clone()                   # (each step from the kernel's own state)
            nxt = torch.randint(0, V, (R,), device=DEV)
            if i:
                ok_dt &= torch.equal(dt[:R, i - 1], prev_ref)
            prev, prev_ref = nxt, nxt
            if i == 0:
                src = torch.arange(R, device=DEV)[None, :] * NSPEC + torch.arange(NUSE, device=DEV)[:, None]
                ok_pos = torch.equal(pos_t, pos_in[src] - 1) and torch.equal(idx_t, idx_in[src])
        ok_dt &= bool((dt[R:] == -5).all()) and (NUSE == 1 or bool((dt[:R, NUSE - 1:] == -5).all()))
        tot = 2 * NUSE * R * RANK
        # the kernel sums the product in fp32 in its own order, the reference in float64: a value at a bf16 rounding
        # boundary can round one step apart (rare: 0 or 1 in these cases, depending on the random inputs)
        ok = (ndiff <= max(2, tot // 2000) and worst <= 1) if not GPU else (
            err <= 2.0 ** -5 and big <= max(2, tot // 200) and again)
        check(f"markov rank {RANK} R={R} n_use={NUSE}: state / latent as the image's step ({ndiff} of {tot} differ, "
              f"largest {worst} bf16 steps, largest absolute error {err:.2e}, {big} above 2^-6; repeat identical "
              f"{again})" + (f" [{'; '.join(where)[:400]}]" if where else ""), ok)
        check(f"markov R={R}: positions - 1 / request slots position-major; previous drafts into draft_tokens",
              ok_pos and ok_dt)

# ---------------------------------------------------------------------------------------------------------- mctx
if "mctx" in SECTIONS:
    import types
    from vllm.models.inkling2 import dspark as DS
    RANK, HID, NSPEC = 256, 4608, 7
    head = types.SimpleNamespace(markov_rank=RANK, rnn_proj=types.SimpleNamespace(
        weight=bf(3 * RANK, 2 * RANK + 2 * HID, scale=0.02)), rnn_bias=torch.randn(3 * RANK, device=DEV))
    for R, NUSE in ((1, 3), (4, 1), (16, 1), (8, 2)):
        hidden = bf(R * NSPEC, HID)
        f_rnn = bf(64, HID)
        got = F.markov_context(hidden, f_rnn, head.rnn_proj.weight[:, 2 * RANK:], head.rnn_bias, R, NSPEC, NUSE)
        ref = DS.Inkling2MarkovHead.context(head, hidden, f_rnn[:R])[:NUSE]
        err = float((got - ref).abs().max() / ref.abs().max())
        # an fp32 product over 9,216 columns summed in another order than cuBLAS's: differences of order 1e-5 of the
        # largest value are rounding (one GPU run measured 1.1e-5); a wrong product is off by far more than 1e-4
        check(f"mctx R={R} n_use={NUSE}: the recurrent head's context of the used positions == the image's "
              f"Inkling2MarkovHead.context (largest difference {err:.1e} of the largest value)",
              got.shape == ref.shape and err < 1e-4)

# ---------------------------------------------------------------------------------------------------------- fold
if "fold" in SECTIONS:
    V, RANK, SC = 201024 if GPU else 20000, 256, 30.0
    fw = bf(V, RANK, scale=0.05)
    f8 = W.W8.of(fw)
    fb = bf(V, scale=0.5)
    W.reserve(DEV, [(V, RANK)])
    for R, NU in ((1, 3), (4, 1), (16, 1)):
        lat = bf(R, RANK)
        base = bf(R, NU, V, scale=8.0)
        n, m = 0, 0
        for i in range(NU):
            got = W.w8_linear(lat, f8, bias=fb, softcap=SC, base=base[:, i])
            bias = W.w8_linear(lat, f8, bias=fb)
            x = (bias.float() + base[:, i].float()).to(torch.bfloat16).float() / SC
            ref = ((tanh_i(x) if not GPU else torch.tanh(x)) * SC).to(torch.bfloat16)
            n1, m1 = ulps(got, ref)
            n, m = n + n1, max(m, m1)
        check(f"fold R={R}: int8 fold with the soft-cap epilogue == fold, then add_softcap's arithmetic "
              f"({n} of {R * V * NU} differ, largest {m} steps)", m <= 1 and n <= R * V * NU // 1000)

# ---------------------------------------------------------------------------------------------------------- integ
if "integ" in SECTIONS:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import integ_draftfuse  # noqa: E402  (tools/integ_draftfuse.py: a small drafter from the image's classes)
    for name, ok, detail in integ_draftfuse.run(DEV, GPU):
        check(name, ok, detail)

print(("ALL PASS" if not FAIL else f"FAILED: {FAIL}") + f" ({time.time() - T0:.0f} s)")
sys.exit(1 if FAIL else 0)
