"""INK2_DRAFT_FUSE=1 (ink2.sh's default whenever the profile drafts): the DSpark draft step in fewer kernels.

A draft step (one CUDA graph per captured request count) runs about 110 small kernels at one request besides its
products: per layer the image launches a norm, the q / k norm and rotation, a zero fill, the 8-bit K / V store, the
attention and its merge, a second norm and the activation; the context step mixes the target's features once per
layer and stores each layer's context keys in four more kernels; the embedding of the block and the recurrent head's
steps are chains of torch indexing, concatenation and copy kernels. Each costs 1 to 8 us, most of it the launch and
the ramp of a kernel that does little. Here the chains become single kernels (Triton; each waits for its predecessor
and lets its successor launch at once, PDL):

  context step   one launch for the five layers' feature mixes and the recurrent head's anchor mix (its row found
                 from the step's query starts and rejected counts, no gather), the five context projections (the
                 image's products), one launch for the five layers' key norm, rotation and 8-bit K / V stores
  embedding      the anchor's row of the input embedding (read in place, host memory included), its norm, the mask
                 rows and layer 0's input norm in one launch (residual and normed input)
  each layer     after the qkv product one launch: q / k norm and rotation (q in place), the 8-bit K / V store and the
                 attention output's zero fill
  sampling       one launch for the recurrent head's context of the sampled positions only (the image computes all
                 seven: concatenation, a copy of the bias, a split product and its sum), then per sampled position one
                 launch for the head's step (the previous token's embedding row, the [state | embedding] product, the
                 context, the gate); the first one also reads the anchor tokens and writes the step's sampling
                 positions and request slots contiguous for the Gumbel kernel, the later ones the previous draft
                 token; the fold's int8 product adds the base logits and soft-caps in its epilogue (ink2/draftw8.py),
                 so its output is the logits the Gumbel kernel samples and caches

The draft model's arithmetic is kept where that is free (the same roundings to bf16 as the image's kernels, the same
order of products), but sums run in other orders and the norms of the flashinfer kernels are computed here with one
formula, so a draft can differ in the last bit of a value from the image's. That can change how many drafts are
accepted, never what the model outputs: speculative sampling verifies every draft against the target's distribution,
and the distribution a draft was sampled from is the one cached for its verification (the same tensor).

Taken only where it applies: one GPU (no tensor parallelism), the drafter's 8-bit KV cache (INK2_KV_BITS=8 with the
int8_32 scheme; the context step and the per-layer kernel), the draft step's CUDA graphs (the context step) and the
trimmed sampling loop (INK2_DRAFT_TRIM) with drafts sampled from cached logits (the server's mode); the fold epilogue
with INK2_DRAFT_W8's int8 fold. Every other case runs the image's code.

Measured 12-05 on rtx-fast (INK2_DRAFT_W8 with 1.15's set, adjacent boots, against INK2_DRAFT_FUSE=0): the draft
step's CUDA graph 866 -> 739 / 895 -> 775 / 974 -> 848 / 1,066 -> 915 us per step at 1 / 4 / 8 / 16 requests (144 ->
74 kernels at one request), unrelated conversations +3.0 / +1.1 / +1.5 / -0.6% decode steps per second, drafts
accepted per step by kind of text (code, chat, Chinese, math, prose) within noise."""
import os
import sys

import torch

import triton
import triton.language as tl
from triton.language.extra import libdevice as tldevice

from ink2 import draftw8 as _w8
from ink2.draftw8 import _rn

ENABLE = os.environ.get("INK2_DRAFT_FUSE", "0") == "1"
PDL = os.environ.get("INK2_DRAFT_FUSE_PDL", "1") == "1"
# INK2_DRAFT_FUSE_MARKOV=0: the sampling loop keeps the image's Markov step (concatenation, product, gate kernel);
# the context kernel and the fold's soft-cap epilogue stay
MARKOV = os.environ.get("INK2_DRAFT_FUSE_MARKOV", "1") == "1"
INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_DRAFT_FUSE {m}\n")
_SEEN = set()
MAX_REQS = 64                   # the Markov step kernel's rows (requests) at most
HB = 16                         # q heads per program of the per-layer kernel


def _note(key, msg):
    if key not in _SEEN:
        _SEEN.add(key)
        _LOG(msg)


# ------------------------------------------------------------------------------------------------------- helpers
# Under TRITON_INTERPRET (IDOT): libdevice is not available, so exp / tanh / division / rint use the language's own
# operations there (the GPU path is the image's libdevice calls); _rn rounds to the nearest bf16 in both.

@triton.jit
def _exp(x, IDOT: tl.constexpr):
    if IDOT:
        y = tl.exp(x)
    else:
        y = tldevice.exp(x)
    return y


@triton.jit
def _tanh(x, IDOT: tl.constexpr):
    if IDOT:
        e = tl.exp(-2.0 * tl.abs(x))
        t = (1.0 - e) / (1.0 + e)
        y = tl.where(x < 0, -t, t)
    else:
        y = tldevice.tanh(x)
    return y


@triton.jit
def _div_rn(a, b, IDOT: tl.constexpr):
    if IDOT:
        y = a / b
    else:
        y = tl.div_rn(a, b)
    return y


@triton.jit
def _rint(x, IDOT: tl.constexpr):
    """to the nearest integer, ties to even (|x| < 2^22)"""
    if IDOT:
        y = (x + 12582912.0) - 12582912.0
    else:
        y = tldevice.rint(x)
    return y


@triton.jit
def _rbf(x, IDOT: tl.constexpr):
    """x rounded to the nearest bf16, as fp32 (x.to(bf16).to(fp32): the GPU compiler may fold the pair away, as it
    does in the image's _qk_norm_rope_kernel, whose arithmetic this follows)"""
    return _rn(x, IDOT).to(tl.float32)


@triton.jit
def _rbits(x):
    """x rounded to the nearest bf16 (ties to even), as fp32, on the bits: a rounding the compiler cannot fold away
    (and then fuse the product into the next sum); the image's _round_bf16 of its Markov gate kernel"""
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p2(k):
    """2^k as fp32 for integer k in [-126, 127]"""
    return ((k + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _scale_exp(amax):
    """the smallest e with amax <= 127 x 2^e; -100 below 2^-100; in [-126, 126] (ink2/kv8.py's int8 rule)"""
    bits = amax.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127 - 6
    e = tl.where(amax > 127.0 * _p2(tl.maximum(e, -126)), e + 1, e)
    e = tl.where(amax >= 7.888609052210118e-31, e, -100)
    return tl.minimum(tl.maximum(e, -126), 126)


@triton.jit
def _put8(Cache, slot, head, kv, y, BLOCK_N, stride_blk, stride_n, stride_h, D: tl.constexpr, IDOT: tl.constexpr):
    """rows y [R, D] (fp32 of bf16 values; row r is KV head head[r], keys (kv 0) or values (kv 1)) of one token into
    the layer's 8-bit pages at `slot` (< 0: nothing written): int8 codes with one power-of-two scale per 32 values and
    the exponent bytes in the page tail, ink2/kv8.py's int8_32 store"""
    R: tl.constexpr = y.shape[0]
    yg = tl.reshape(y, (R, 4, D // 4))
    e = _scale_exp(tl.max(tl.abs(yg), 2))
    q = _rint(yg * _p2(-e)[:, :, None], IDOT)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    codes = tl.reshape(q.to(tl.int8).to(tl.uint8, bitcast=True), (R, D))
    ok = slot >= 0
    safe = tl.maximum(slot, 0).to(tl.int64)
    page = Cache + (safe // BLOCK_N) * stride_blk
    d = tl.arange(0, D)
    tl.store(page + (safe % BLOCK_N) * stride_n + head[:, None] * stride_h + kv[:, None] * D + d[None, :], codes,
             mask=ok)
    sp = page + BLOCK_N * stride_n + head * (8 * BLOCK_N) + kv * (4 * BLOCK_N) + (safe % BLOCK_N) * 4
    gi = tl.arange(0, 4)
    tl.store(sp[:, None] + gi[None, :], (e + 127).to(tl.uint8), mask=ok)


@triton.jit
def _norm_rope(x, xr, w, wr, cs, sn, lo, eps, D: tl.constexpr, IDOT: tl.constexpr):
    """rows x [R, D] (fp32), xr the same rows with their halves swapped, w / wr the norm weight (fp32) and swapped:
    RMSNorm rounded to bf16, then neox RoPE (cs / sn: cos / sin of each column's frequency), rounded to bf16; the
    arithmetic of the image's _qk_norm_rope_kernel"""
    ms = tl.sum(x * x, 1) / D
    inv = 1.0 / tl.sqrt(ms + eps)
    xn = _rbf(x * inv[:, None] * w[None, :], IDOT)
    xrn = _rbf(xr * inv[:, None] * wr[None, :], IDOT)
    first = xn * cs[None, :] - xrn * sn[None, :]
    second = xn * cs[None, :] + xrn * sn[None, :]
    return _rn(tl.where(lo[None, :], first, second), IDOT)


@triton.jit
def _rope_tables(COS_SIN, pos, D: tl.constexpr):
    """column index, the swapped-halves index, cos / sin per column and the first-half mask at position pos"""
    HALF: tl.constexpr = D // 2
    d = tl.arange(0, D)
    lo = d < HALF
    rot = tl.where(lo, d + HALF, d - HALF)
    f = tl.where(lo, d, d - HALF)
    cs = tl.load(COS_SIN + pos * D + f).to(tl.float32)
    sn = tl.load(COS_SIN + pos * D + HALF + f).to(tl.float32)
    return d, rot, cs, sn, lo


@triton.jit
def _kv_rows(Src, KW, COS_SIN, pos, Cache, slot, BLOCK_N, stride_blk, stride_n, stride_h, eps,
             NHK: tl.constexpr, D: tl.constexpr, IDOT: tl.constexpr):
    """one token's NHK key and NHK value rows at Src (keys then values, D each): keys RMSNorm (KW) + RoPE, then both
    into the 8-bit pages at slot"""
    rr = tl.arange(0, 2 * NHK)
    is_k = rr < NHK
    head = tl.where(is_k, rr, rr - NHK)
    kv = tl.where(is_k, 0, 1)
    d, rot, cs, sn, lo = _rope_tables(COS_SIN, pos, D)
    x = tl.load(Src + rr[:, None] * D + d[None, :]).to(tl.float32)
    xr = tl.load(Src + rr[:, None] * D + rot[None, :]).to(tl.float32)
    w = tl.load(KW + d).to(tl.float32)
    wr = tl.load(KW + rot).to(tl.float32)
    k = _norm_rope(x, xr, w, wr, cs, sn, lo, eps, D, IDOT).to(tl.float32)
    y = tl.where(is_k[:, None], k, x)
    _put8(Cache, slot, head, kv, y, BLOCK_N, stride_blk, stride_n, stride_h, D, IDOT)


@triton.jit
def _pick(i, a0, a1, a2, a3, a4):
    """the i-th of five int64 values"""
    return tl.where(i == 0, a0, tl.where(i == 1, a1, tl.where(i == 2, a2, tl.where(i == 3, a3, a4))))


# ------------------------------------------------------------------------------------------------------- kernels

@triton.jit(do_not_specialize=["R", "MC"])
def _ctx_mix_kernel(X, ALPHA, WEIGHT, OUT, FRNN, QSL, NREJ, R, MC, stride_x, TAPS: tl.constexpr,
                    HIDDEN: tl.constexpr, NL: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
                    IDOT: tl.constexpr, USE_PDL: tl.constexpr):
    """grid (MC, NL + 1): program (row, l < NL) writes layer l's mixed context row OUT[l, row]; program (r, NL), r < R,
    the recurrent head's mix of request r's last accepted row into FRNN[r]. The image's _mix_rmsnorm_kernel per row"""
    row = tl.program_id(0)
    layer = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    if layer == NL:
        if row >= R:
            return
        end = tl.load(QSL + row + 1) - tl.load(NREJ + row)
        src = tl.maximum(end - 1, 0).to(tl.int64)
        dst = FRNN + row.to(tl.int64) * HIDDEN
    else:
        src = row.to(tl.int64)
        dst = OUT + (layer * MC + row).to(tl.int64) * HIDDEN
    h = tl.arange(0, BLOCK)
    m = h < HIDDEN
    mixed = tl.zeros((BLOCK,), tl.float32)
    for tap in tl.static_range(TAPS):
        x = tl.load(X + src * stride_x + tap * HIDDEN + h, m, 0).to(tl.float32)
        alpha = tl.load(ALPHA + layer * TAPS + tap).to(tl.float32)
        mixed += x * alpha
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    weight = tl.load(WEIGHT + layer * HIDDEN + h, m, 0).to(tl.float32)
    tl.store(dst + h, _rn(mixed * inv_rms * weight, IDOT), m)


@triton.jit(do_not_specialize=["KO1", "KO2", "KO3", "KO4", "CO1", "CO2", "CO3", "CO4", "S0", "S1", "S2", "S3",
                               "S4"])
def _ctx_kv_kernel(K0, KO1, KO2, KO3, KO4, C0, CO1, CO2, CO3, CO4, S0, S1, S2, S3, S4, SLOT, KW, COS_SIN, POS,
                   BLOCK_N, stride_blk, stride_n, stride_h, eps, stride_kv,
                   NHK: tl.constexpr, D: tl.constexpr, ALIGNED: tl.constexpr, IDOT: tl.constexpr,
                   USE_PDL: tl.constexpr):
    """grid (rows, layers): context row t of layer l: its keys (RMSNorm k_norm_ctx, RoPE) and values from layer l's
    context projection (at K0 + KO_l elements) into layer l's 8-bit pages (at C0 + CO_l bytes) at SLOT[S_l + t].
    ALIGNED: the offsets come in units of 16 bytes (then the accesses are vectorized)"""
    t = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    ko = _pick(layer, 0, KO1, KO2, KO3, KO4).to(tl.int64)
    co = _pick(layer, 0, CO1, CO2, CO3, CO4).to(tl.int64)
    if ALIGNED:
        ko = ko * 8
        co = co * 16
    slot = tl.load(SLOT + _pick(layer, S0, S1, S2, S3, S4).to(tl.int64) + t)
    pos = tl.load(POS + t).to(tl.int64)
    _kv_rows(K0 + ko + t * stride_kv, KW + layer * D, COS_SIN, pos, C0 + co, slot, BLOCK_N, stride_blk, stride_n,
             stride_h, eps, NHK, D, IDOT)


@triton.jit
def _qkv_kernel(QKV, POS, QW, KW, COS_SIN, Cache, SLOT, OUT, stride_qkv, stride_out,
                BLOCK_N, stride_blk, stride_n, stride_h, eps,
                NHQ: tl.constexpr, NHK: tl.constexpr, D: tl.constexpr, HB: tl.constexpr, IDOT: tl.constexpr,
                USE_PDL: tl.constexpr):
    """grid (tokens, NHQ / HB + 1): programs 0 .. NHQ / HB - 1 of a token RMSNorm + RoPE HB of its q heads in place
    and zero their columns of the attention output (the image allocates it zeroed); the last one its keys (RMSNorm +
    RoPE) and values into the 8-bit pages at SLOT[t]"""
    t = tl.program_id(0).to(tl.int64)
    pb = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pos = tl.load(POS + t).to(tl.int64)
    row = QKV + t * stride_qkv
    if pb < NHQ // HB:
        r = pb * HB + tl.arange(0, HB)
        d, rot, cs, sn, lo = _rope_tables(COS_SIN, pos, D)
        ptr = row + r[:, None] * D
        x = tl.load(ptr + d[None, :]).to(tl.float32)
        xr = tl.load(ptr + rot[None, :]).to(tl.float32)
        w = tl.load(QW + d).to(tl.float32)
        wr = tl.load(QW + rot).to(tl.float32)
        tl.store(ptr + d[None, :], _norm_rope(x, xr, w, wr, cs, sn, lo, eps, D, IDOT))
        tl.store(OUT + t * stride_out + r[:, None] * D + d[None, :], tl.zeros((HB, D), tl.bfloat16))
    else:
        slot = tl.load(SLOT + t)
        _kv_rows(row + NHQ * D, KW, COS_SIN, pos, Cache, slot, BLOCK_N, stride_blk, stride_n, stride_h, eps, NHK, D,
                 IDOT)


@triton.jit
def _embed_kernel(IDS, TABLE, EW, MASK, W0, RES, XN, eps_e, eps0, BLOCKQ: tl.constexpr, HIDDEN: tl.constexpr,
                  BLOCK: tl.constexpr, IDOT: tl.constexpr, USE_PDL: tl.constexpr):
    """grid (tokens,): token t of the draft block: the anchor (t % BLOCKQ == 0) is the RMSNorm (EW, eps_e; the
    target's embed_norm) of its row of the embedding TABLE, the others the mask embedding; RES[t] = that row, XN[t] =
    its RMSNorm with layer 0's input norm W0"""
    t = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    h = tl.arange(0, BLOCK)
    m = h < HIDDEN
    if t % BLOCKQ == 0:
        tok = tl.load(IDS + t).to(tl.int64)
        e = tl.load(TABLE + tok * HIDDEN + h, m, 0).to(tl.float32)
        rstd = tl.rsqrt(_div_rn(tl.sum(e * e), HIDDEN, IDOT) + eps_e)
        y = e * rstd
        y = y * tl.load(EW + h, m, 0).to(tl.float32)
        x = _rbf(y, IDOT)
    else:
        x = tl.load(MASK + h, m, 0).to(tl.float32)
    tl.store(RES + t * HIDDEN + h, x.to(tl.bfloat16), m)
    inv = 1.0 / tl.sqrt(tl.sum(x * x) / HIDDEN + eps0)
    tl.store(XN + t * HIDDEN + h, _rn(x * inv * tl.load(W0 + h, m, 0).to(tl.float32), IDOT), m)


@triton.jit
def _dot1(x, w, acc, IDOT: tl.constexpr):
    """acc += x @ w^T"""
    if IDOT:            # (the interpreter's bf16 dot is wrong; these fp32 products are exact)
        acc = tl.dot(x.to(tl.float32), tl.trans(w.to(tl.float32)), acc, input_precision="ieee")
    else:
        acc = tl.dot(x, tl.trans(w), acc)
    return acc


@triton.jit(do_not_specialize=["R"])
def _markov_kernel(State, StateOut, Lat, Prev, Ids, Anchor, W1, Wr, stride_wr, Ctx, R, Dt, stride_dt, PosIn, IdxIn,
                   PosOut, IdxOut, n_spec, RANK: tl.constexpr, RP: tl.constexpr, BC: tl.constexpr,
                   BK: tl.constexpr, FIRST: tl.constexpr, STEP: tl.constexpr, NUSE: tl.constexpr,
                   IDOT: tl.constexpr, USE_PDL: tl.constexpr):
    """grid (RANK / BC,): one step of the recurrent (rnn_hidden) head for the R requests, state columns of this
    program: raw = Ctx + [State | W1[prev]] @ Wr[:, :2 RANK]^T (fp32), then the image's gate (each of its torch ops
    rounded to bf16) -> StateOut, Lat = tanh(out). FIRST: the state is zero and prev the anchor tokens
    Ids[Anchor[r]]; program 0 also writes the step's sampling positions minus one and request slots, position-major
    (PosOut / IdxOut [NUSE, R]). Later steps: prev = Prev (the previous step's draft), which program 0 writes into
    draft_tokens[:, STEP - 1]. One product per K step: the program's gate, candidate and output rows of Wr (and BC
    unused rows) as one 4 BC-row tile, the three column blocks of the result taken apart afterwards"""
    pid = tl.program_id(0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.arange(0, RP)
    rmask = rows < R
    cols = pid * BC + tl.arange(0, BC)
    if FIRST:
        a = tl.load(Anchor + rows, mask=rmask, other=0)
        tok = tl.load(Ids + a, mask=rmask, other=0).to(tl.int64)
    else:
        tok = tl.load(Prev + rows, mask=rmask, other=0).to(tl.int64)
    j = tl.arange(0, 4 * BC)
    part = j // BC                                      # 0 gate, 1 candidate, 2 output, 3 unused
    wvalid = (part < 3)[:, None]
    wrow = Wr + tl.where(part < 3, part * RANK + pid * BC + j % BC, 0).to(tl.int64)[:, None] * stride_wr
    acc = tl.zeros((RP, 4 * BC), tl.float32)
    for k0 in tl.static_range(0, 2 * RANK, BK):
        kk = k0 + tl.arange(0, BK)
        if k0 < RANK:
            if not FIRST:
                x = tl.load(State + rows[:, None] * RANK + kk[None, :], mask=rmask[:, None], other=0.0)
                acc = _dot1(x, tl.load(wrow + kk[None, :], mask=wvalid, other=0.0), acc, IDOT)
        else:
            x = tl.load(W1 + tok[:, None] * RANK + (kk - RANK)[None, :], mask=rmask[:, None], other=0.0)
            acc = _dot1(x, tl.load(wrow + kk[None, :], mask=wvalid, other=0.0), acc, IDOT)
    acc3 = tl.reshape(acc, (RP, 4, BC))
    sel = tl.arange(0, 4)[None, :, None]
    acc_g = tl.sum(tl.where(sel == 0, acc3, 0.0), 1)
    acc_c = tl.sum(tl.where(sel == 1, acc3, 0.0), 1)
    acc_o = tl.sum(tl.where(sel == 2, acc3, 0.0), 1)
    cm = rmask[:, None]
    ctx = Ctx + rows[:, None] * (3 * RANK) + cols[None, :]
    gate = _rbits(tl.load(ctx, mask=cm, other=0.0) + acc_g)
    cand = _rbits(tl.load(ctx + RANK, mask=cm, other=0.0) + acc_c)
    out = _rbits(tl.load(ctx + 2 * RANK, mask=cm, other=0.0) + acc_o)
    sp = rows[:, None] * RANK + cols[None, :]
    if FIRST:
        state = tl.zeros((RP, BC), tl.float32)
    else:
        state = tl.load(State + sp, mask=cm, other=0.0).to(tl.float32)
    gate = _rbits(_div_rn(1.0, 1.0 + _exp(-gate, IDOT), IDOT))     # (the image's gate: each torch op rounded)
    cand = _rbits(_tanh(cand, IDOT))
    keep = _rbits(gate * state)
    update = _rbits(_rbits(1.0 - gate) * cand)
    tl.store(StateOut + sp, _rn(keep + update, IDOT), mask=cm)
    tl.store(Lat + sp, _rn(_tanh(out, IDOT), IDOT), mask=cm)
    if pid == 0:
        if FIRST:
            for i in tl.static_range(NUSE):
                src = rows.to(tl.int64) * n_spec + i
                tl.store(PosOut + i * R + rows, tl.load(PosIn + src, mask=rmask, other=1) - 1, mask=rmask)
                tl.store(IdxOut + i * R + rows, tl.load(IdxIn + src, mask=rmask, other=-1), mask=rmask)
        else:
            tl.store(Dt + rows.to(tl.int64) * stride_dt + (STEP - 1), tok, mask=rmask)


@triton.jit(do_not_specialize=["R", "M"])
def _mctx_kernel(HID, FRNN, Wc, stride_wc, BIAS, OUT, R, M, n_spec, HIDDEN: tl.constexpr, NOUT: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, RP: tl.constexpr, IDOT: tl.constexpr, USE_PDL: tl.constexpr):
    """grid (NOUT / BN,): the recurrent head's context (NOUT = 3 rank) of the first M / R sampled positions,
    position-major:
    OUT[i R + r, n] = BIAS[n] + [HID[r n_spec + i] | FRNN[r]] @ Wc[n]^T (fp32; Wc = rnn_proj's [hidden | f_rnn] columns,
    BIAS fp32), the image's Inkling2MarkovHead.context for those rows"""
    pid = tl.program_id(0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    m = tl.arange(0, RP)
    mmask = m < M
    hrow = (m % R).to(tl.int64) * n_spec + m // R              # (r, i) -> the gathered hidden row r n_spec + i
    frow = (m % R).to(tl.int64)
    cols = pid * BN + tl.arange(0, BN)
    wrow = Wc + cols.to(tl.int64)[:, None] * stride_wc
    acc = tl.zeros((RP, BN), tl.float32)
    kk = tl.arange(0, BK)
    for k0 in range(0, HIDDEN, BK):         # the sample rows' hidden columns
        x = tl.load(HID + hrow[:, None] * HIDDEN + (k0 + kk)[None, :], mask=mmask[:, None], other=0.0)
        acc = _dot1(x, tl.load(wrow + (k0 + kk)[None, :]), acc, IDOT)
    for k0 in range(0, HIDDEN, BK):         # the request's f_rnn columns
        x = tl.load(FRNN + frow[:, None] * HIDDEN + (k0 + kk)[None, :], mask=mmask[:, None], other=0.0)
        acc = _dot1(x, tl.load(wrow + (HIDDEN + k0 + kk)[None, :]), acc, IDOT)
    out = acc + tl.load(BIAS + cols)[None, :]
    tl.store(OUT + m.to(tl.int64)[:, None] * NOUT + cols[None, :], out, mask=mmask[:, None])


# --------------------------------------------------------------------------------------------------- launchers

def _pdl():
    return PDL and not INTERPRET


def _cache_layout(cache):
    """(page tokens, page stride, token stride, head stride) of a drafter layer's 8-bit cache ([B, H, N, C] view)"""
    B, H, N, C = cache.shape
    assert cache.dtype == torch.uint8 and cache.stride(1) == C and cache.stride(2) == H * C, \
        (tuple(cache.shape), cache.stride())
    return N, cache.stride(0), cache.stride(2), cache.stride(1)


def ctx_mix(feats, alpha, weights, out, f_rnn, qsl, nrej, R, eps):
    """the layers' mixed context rows (out [NL, MC, H]) and the recurrent head's f_rnn[:R]; feats [>= MC, TAPS x H]
    (row-major), alpha [NL + 1, TAPS] fp32, weights [NL + 1, H]"""
    NL, MC, H = out.shape
    taps = alpha.shape[1]
    assert feats.shape[1] == taps * H and feats.stride(1) == 1 and weights.shape == (NL + 1, H)
    assert alpha.is_contiguous() and weights.is_contiguous() and out.is_contiguous() and f_rnn.stride(1) == 1
    pdl = _pdl()
    _ctx_mix_kernel[(MC, NL + 1)](feats, alpha, weights, out, f_rnn, qsl, nrej, R, MC, feats.stride(0), TAPS=taps,
                                  HIDDEN=H, NL=NL, EPS=eps, BLOCK=triton.next_power_of_2(H), IDOT=INTERPRET,
                                  USE_PDL=pdl, num_warps=8, launch_pdl=pdl)


def ctx_kv(kvs, caches, slot_buf, slot_rows, kw, cos_sin, positions, eps, num_kv_heads, head_dim):
    """layers' context keys and values: kvs[l] [MC, 2 x num_kv_heads x head_dim] (layer l's context projection),
    into caches[l] at slot_buf[slot_rows[l], :MC]; kw [NL, head_dim] (k_norm_ctx weights)"""
    NL = len(kvs)
    assert 1 <= NL <= 5 and len(caches) == NL and len(slot_rows) == NL and kw.shape == (NL, head_dim)
    MC = kvs[0].shape[0]
    lay = _cache_layout(caches[0])
    for k, c in zip(kvs, caches):
        assert k.shape == (MC, 2 * num_kv_heads * head_dim) and k.stride(1) == 1 and k.stride(0) == kvs[0].stride(0)
        assert _cache_layout(c) == lay
    pad = lambda xs: list(xs) + [xs[-1]] * (5 - NL)  # noqa: E731
    es = kvs[0].element_size()
    kb, cb = [k.data_ptr() - kvs[0].data_ptr() for k in kvs], [c.data_ptr() - caches[0].data_ptr() for c in caches]
    assert all(b % es == 0 for b in kb)
    S = pad([int(r) * slot_buf.stride(0) for r in slot_rows])
    aligned = (kvs[0].data_ptr() % 16 == 0 and caches[0].data_ptr() % 16 == 0 and all(b % 16 == 0 for b in kb + cb)
               and kvs[0].stride(0) % 8 == 0 and es == 2)
    u = 16 if aligned else 1
    KO, CO = pad([b // (u if aligned else es) for b in kb])[1:], pad([b // u for b in cb])[1:]
    pdl = _pdl()
    _ctx_kv_kernel[(MC, NL)](kvs[0], *KO, caches[0], *CO, *S, slot_buf, kw, cos_sin, positions, *lay, eps,
                             kvs[0].stride(0), NHK=num_kv_heads, D=head_dim, ALIGNED=aligned,
                             IDOT=INTERPRET, USE_PDL=pdl, num_warps=4, launch_pdl=pdl)


def qkv_post(qkv, positions, q_w, k_w, cos_sin, cache, slots, out, num_heads, num_kv_heads, head_dim, eps):
    """after the qkv product: q heads RMSNorm + RoPE in place, keys (RMSNorm + RoPE) and values into the 8-bit cache
    at slots[t], out (the attention's output, [tokens, q heads x head_dim]) zero"""
    T = qkv.shape[0]
    assert qkv.stride(1) == 1 and qkv.shape[1] >= (num_heads + 2 * num_kv_heads) * head_dim
    assert num_heads % HB == 0 and out.shape == (T, num_heads * head_dim) and out.stride(1) == 1
    pdl = _pdl()
    _qkv_kernel[(T, num_heads // HB + 1)](qkv, positions, q_w, k_w, cos_sin, cache, slots, out,
                                          qkv.stride(0), out.stride(0), *_cache_layout(cache), eps, NHQ=num_heads,
                                          NHK=num_kv_heads, D=head_dim, HB=HB, IDOT=INTERPRET, USE_PDL=pdl,
                                          num_warps=4, launch_pdl=pdl)


def embed(ids, table, ew, eps_e, mask, w0, eps0, block):
    """-> (residual, normed): the draft block's input rows and layer 0's normed input"""
    T = ids.shape[0]
    H = mask.shape[0]
    assert T % block == 0 and table.shape[1] == H and table.stride(1) == 1 and table.stride(0) == H
    res = torch.empty((T, H), dtype=mask.dtype, device=mask.device)
    xn = torch.empty_like(res)
    pdl = _pdl()
    _embed_kernel[(T,)](ids, table, ew, mask, w0, res, xn, eps_e, eps0, BLOCKQ=block, HIDDEN=H,
                        BLOCK=triton.next_power_of_2(H), IDOT=INTERPRET, USE_PDL=pdl, num_warps=8, launch_pdl=pdl)
    return res, xn


def markov_step(state, state_out, lat, prev, ids, anchor, w1, wr, ctx, R, draft_tokens, pos_in, idx_in, pos_out,
                idx_out, n_spec, step, n_use, rank):
    """one step of the recurrent head (see _markov_kernel); step 0: state / prev unused (zero / the anchors)"""
    assert ctx.shape == (R, 3 * rank) and ctx.is_contiguous() and ctx.dtype == torch.float32
    assert wr.shape[0] == 3 * rank and wr.shape[1] >= 2 * rank and wr.stride(1) == 1 and w1.shape[1] == rank
    bk = min(128, rank)                 # (a K block lies within the state or the embedding columns)
    assert R <= MAX_REQS and rank >= 16 and rank & (rank - 1) == 0
    rp = max(16, triton.next_power_of_2(R))
    pdl = _pdl()
    _markov_kernel[(rank // 16,)](state, state_out, lat, prev, ids, anchor, w1, wr, wr.stride(0), ctx, R,
                                  draft_tokens, draft_tokens.stride(0), pos_in, idx_in, pos_out, idx_out, n_spec,
                                  RANK=rank, RP=rp, BC=16, BK=bk, FIRST=step == 0, STEP=step, NUSE=n_use,
                                  IDOT=INTERPRET, USE_PDL=pdl, num_warps=4, launch_pdl=pdl)


def markov_context(hidden, f_rnn, wc, bias, R, n_spec, n_use):
    """[n_use, R, 3 rank] fp32: the recurrent head's context of the first n_use of each request's n_spec sampled rows
    (hidden [R n_spec, H], gathered; f_rnn [>= R, H]; wc [3 rank, 2 H] with unit inner stride; bias fp32)"""
    N, K2 = wc.shape
    H = K2 // 2
    M = R * n_use
    assert hidden.shape == (R * n_spec, H) and hidden.is_contiguous() and f_rnn.stride(1) == 1 and wc.stride(1) == 1
    assert f_rnn.stride(0) == H and bias.dtype == torch.float32 and N % 16 == 0 and H % 128 == 0 and M <= MAX_REQS
    out = torch.empty((n_use, R, N), dtype=torch.float32, device=hidden.device)
    pdl = _pdl()
    _mctx_kernel[(N // 16,)](hidden, f_rnn, wc, wc.stride(0), bias, out, R, M, n_spec, HIDDEN=H, NOUT=N, BN=16,
                             BK=128,
                             RP=max(16, triton.next_power_of_2(M)), IDOT=INTERPRET, USE_PDL=pdl, num_warps=4,
                             num_stages=4, launch_pdl=pdl)
    return out


# ------------------------------------------------------------------------------------------------- integration

def _tp1():
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size
        return get_tensor_model_parallel_world_size() == 1
    except Exception:  # noqa: BLE001
        return True


def _kv8_ok():
    from ink2 import kv8
    return kv8.ENABLE and kv8.SCHEME == "int8_32" and kv8.DRAFT and kv8.READ != "shim"


class _State:
    """the drafter's stacked norm weights (built once, after its weights are loaded and before any graph)"""

    def __init__(self, model):
        dec = model.model
        layers = list(dec.layers)
        mh = dec.markov_head
        self.nl = len(layers)
        self.mix_w = torch.stack([ly.dflare_norm.weight for ly in layers] + [mh.dflare_norm.weight]).contiguous()
        self.kctx_w = torch.stack([ly.self_attn.k_norm_ctx.weight for ly in layers]).contiguous()
        eps = {ly.dflare_norm.eps for ly in layers} | {mh.dflare_norm.eps}
        keps = {ly.self_attn.k_norm_ctx.eps for ly in layers}
        self.eps = float(next(iter(eps)))
        self.keps = float(next(iter(keps)))
        sa = layers[0].self_attn
        self.ok = (len(eps) == 1 and len(keps) == 1 and 1 <= self.nl <= 5 and dec.fuse_alpha.shape[0] == self.nl + 1
                   and sa.head_dim == 128 and sa.num_heads % HB == 0 and _tp1())


def _state(model):
    st = getattr(model, "_ink2_fuse", None)
    if st is None:
        st = _State(model)
        object.__setattr__(model, "_ink2_fuse", st)
    return st


def context_step(spec, num_reqs, num_context):
    """the draft graph's context step (the image's prepare_context_anchor + _precompute_context_kv(0, num_context)):
    False (nothing done) where it does not apply"""
    model = spec.model
    st = getattr(model, "_ink2_fuse", None)
    if st is None or not st.ok or not _kv8_ok() or getattr(spec, "_aux_staging", None) is not None:
        return False
    from vllm.models.inkling2 import dspark as D
    dec = model.model
    layers = list(dec.layers)
    caches = [ly.self_attn.attn.kv_cache for ly in layers]
    if any(c.dtype != torch.uint8 or c.numel() == 0 for c in caches):
        return False
    H = dec.config.hidden_size
    feats = spec.hidden_states
    dev = feats.device
    ctx = torch.empty((st.nl, num_context, H), dtype=feats.dtype, device=dev)
    ctx_mix(feats, dec.fuse_alpha, st.mix_w, ctx, spec.f_rnn, spec.target_input_buffers.query_start_loc,
            spec._num_rejected, num_reqs, st.eps)
    kvs = [D.linear(ctx[i], ly.self_attn.kv_proj_ctx.weight) for i, ly in enumerate(layers)]
    gidx = spec._layer_group_idx
    rows = [gidx[i] if gidx is not None else 0 for i in range(st.nl)]
    sa = layers[0].self_attn
    ctx_kv(kvs, caches, spec._context_slot_mappings, rows, st.kctx_w, dec.cos_sin_cache, spec.context_positions,
           st.keps, sa.num_kv_heads, sa.head_dim)
    _note("ctx", f"the draft graphs' context step in 3 kernels + {st.nl} products (was {7 + 6 * st.nl})")
    return True


def sample_ok(spec, num_reqs, n_use):
    """the fused Markov loop applies to this call of _sample_sequential"""
    mh = spec.model.model.markov_head
    st = getattr(spec.model, "_ink2_fuse", None)
    return (st is not None and st.ok and num_reqs * n_use <= MAX_REQS and n_use >= 1 and spec.draft_logits is not None
            and mh.rnn_bias is not None and mh.rnn_bias.dtype == torch.float32
            and spec._d2t_scatter_index is None and spec.draft_watermarker is None
            and getattr(spec, "acceptance_estimator", None) is None and mh.markov_rank >= 16
            and mh.markov_rank & (mh.markov_rank - 1) == 0)


def sample_loop(spec, num_reqs, n_spec, n_use, base_logits, hidden, idx_map, sample_pos):
    """the trimmed sampling loop of ink2/draftw.py (n_use of n_spec positions; drafts sampled from cached logits, the
    server's mode) with the recurrent head's context of the n_use positions in one kernel, its step in one kernel per
    position and, with the int8 fold, the fold + soft-cap epilogue: the same drafts into spec.draft_tokens[:, :n_use]
    and their logits into the draft logits cache. hidden: the gathered sample rows [num_reqs x n_spec, hidden];
    idx_map / sample_pos: the image's [num_reqs, n_spec] views (used with INK2_DRAFT_FUSE_MARKOV=0)"""
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    model = spec.model
    mh = model.model.markov_head
    R, rank, dev = num_reqs, mh.markov_rank, base_logits.device
    states = [torch.empty((R, rank), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    lat = torch.empty((R, rank), dtype=torch.bfloat16, device=dev)
    pos_t = torch.empty((n_use, R), dtype=torch.int64, device=dev)
    idx_t = torch.empty((n_use, R), dtype=torch.int64, device=dev)
    context = markov_context(hidden, spec.f_rnn, mh.rnn_proj.weight[:, 2 * rank:], mh.rnn_bias, R, n_spec, n_use)
    f8 = getattr(mh, "_ink2_w8_fold", None)
    sc = model.config.final_logit_softcapping
    vocab = model.config.vocab_size
    ids = spec.input_buffers.input_ids
    prev = ids                                         # (unused at step 0)
    if not MARKOV:
        from vllm.models.inkling2 import dspark as D
        state = hidden.new_zeros(R, rank)
        prev = ids[spec._anchor_idx[:R]]
    for i in range(n_use):
        if MARKOV:
            s_in, s_out = states[(i + 1) % 2], states[i % 2]
            markov_step(s_in, s_out, lat, prev, ids, spec._anchor_idx, mh.markov_w1.weight, mh.rnn_proj.weight,
                        context[i], R, spec.draft_tokens, spec.sample_pos, spec.sample_idx_mapping, pos_t, idx_t,
                        n_spec, i, n_use, rank)
        else:                                          # the image's Inkling2MarkovHead.step without its fold
            inputs = torch.cat([state, mh.markov_w1(prev)], dim=-1)
            raw = torch.addmm(context[i], inputs, mh.rnn_proj.weight[:, :2 * rank].T, out_dtype=torch.float32)
            state, lat = D.markov_gate(raw, state)
        if f8 is not None and sc:
            logits = _w8.w8_linear(lat, f8, bias=mh.fold_bias, softcap=sc, base=base_logits[:, i])[:, :vocab]
        else:
            bias = (_w8.w8_linear(lat, f8, bias=mh.fold_bias) if f8 is not None
                    else torch.addmm(mh.fold_bias, lat, mh.fold_weight.T))
            logits = model.markov_logits(base_logits[:, i], bias)
        if MARKOV:
            prev = gumbel_sample(logits, idx_t[i], spec.temperature, spec.seeds, pos_t[i], apply_temperature=True,
                                 is_drafting=True, logits_cache=spec.draft_logits.values,
                                 logits_cache_col=spec._step_cols[i], use_fp64=spec.use_fp64_gumbel,
                                 logits_cache_row_mapping=spec.draft_logits.row_mapping)
        else:
            prev = spec._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            if i < n_use - 1:
                spec.draft_tokens[:num_reqs, i] = prev
    spec.draft_tokens[:num_reqs, n_use - 1] = prev
    _note(f"sample{n_use}", f"a draft step samples {n_use} position(s) with the fused context"
          + (", the fused Markov step" if MARKOV else " (the image's Markov step)")
          + (" and the fold's soft-cap epilogue" if f8 is not None and sc else ""))


def install():
    if not ENABLE:
        return
    from vllm.models.inkling2 import dspark as D
    from vllm.models.inkling2 import speculator as S
    cls = S.Inkling2DSparkSpeculator
    orig_load, orig_prep = cls.load_draft_model, cls._prepare_graph_forward

    def load_draft_model(self, *args, **kwargs):
        model = orig_load(self, *args, **kwargs)
        st = _state(model)
        _LOG(("on: " if st.ok else "off (the drafter is not the expected kind): ")
             + "fused draft-step kernels (context step, embedding, per-layer q / k / KV, Markov step, fold soft-cap)")
        return model

    def _prepare_graph_forward(self, num_reqs, attn_metadata):
        if not context_step(self, num_reqs, self._num_graph_context_tokens(num_reqs)):
            return orig_prep(self, num_reqs, attn_metadata)
        if attn_metadata is not None and self.supports_decode_metadata_update:
            self._update_draft_decode_metadata(attn_metadata, num_reqs)

    cls.load_draft_model = load_draft_model
    cls._prepare_graph_forward = _prepare_graph_forward

    dec_cls, attn_cls = D.Inkling2DSparkDecoder, D.Inkling2DraftSelfAttention
    orig_fwd, orig_attn = dec_cls.forward, attn_cls.forward

    def forward(self, input_ids, positions):
        model_st = getattr(self, "_ink2_fuse_owner", None)
        st = getattr(model_st, "_ink2_fuse", None) if model_st is not None else None
        e = self.embed_tokens
        if (st is None or not st.ok or e is None or self.embed_norm is None
                or e.weight.dim() != 2 or e.weight.shape[1] != self.config.hidden_size):
            return orig_fwd(self, input_ids, positions)
        layer0 = self.layers[0]
        res, x = embed(input_ids, e.weight, self.embed_norm.weight[0], self.embed_norm.eps, self.mask_embed,
                       layer0.input_layernorm.weight, layer0.input_layernorm.eps, self.config.draft_block_size)
        x = layer0.self_attn(positions, x, self.cos_sin_cache)
        x = D.all_reduce_add_rmsnorm(x, res, layer0.post_attention_layernorm)
        x = layer0.mlp(x)
        residual = res
        for layer in self.layers[1:]:
            x, residual = layer(positions, x, residual, self.cos_sin_cache)
        _note("embed", "the draft block's embedding and layer 0's input norm in one kernel")
        return D.all_reduce_add_rmsnorm(x, residual, self.norm)

    def attn_forward(self, positions, x, cos_sin_cache):
        md = self._metadata()
        if (md is None or not _kv8_ok() or self.attn.kv_cache.dtype != torch.uint8 or self.head_dim != 128
                or self.num_heads % HB or not _tp1()):
            return orig_attn(self, positions, x, cos_sin_cache)
        qkv = D.linear(x, self.qkv_proj.weight)
        T = qkv.shape[0]
        out = qkv.new_empty((T, self.q_size))
        num_reqs = min(T // self.block, md.seq_lens.shape[0])
        num_tokens = num_reqs * self.block
        qkv_post(qkv, positions, self.q_norm.weight, self.k_norm.weight, cos_sin_cache, self.attn.kv_cache,
                 md.slot_mapping[:T], out, self.num_heads, self.num_kv_heads, self.head_dim, self.eps)
        q = qkv[:, :self.q_size]
        key_cache, value_cache = self.attn.kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
        num_splits = max(1, D.plan_decode_attention(self.is_local, num_reqs, self.block, self.num_heads,
                                                    self.num_kv_heads, self.window))
        D.block_decode_attention(
            q[:num_tokens].view(num_tokens, self.num_heads, self.head_dim),
            D.canonicalize_singleton_dim_strides(key_cache), D.canonicalize_singleton_dim_strides(value_cache),
            out[:num_tokens], block_table=md.block_table[:num_reqs], cache_seqlens=md.seq_lens[:num_reqs],
            cu_seqlens_q=self.cu_seqlens_q[: num_reqs + 1], block=self.block, window=self.window,
            num_splits=num_splits)
        _note("attn", "each draft layer's q / k norm, RoPE and K / V store in one kernel")
        return D.linear(out, self.o_proj.weight)

    dec_cls.forward = forward
    attn_cls.forward = attn_forward

    orig_attach = D.Inkling2DSparkModel.attach_target

    def attach_target(self, target_model, *a, **kw):
        out = orig_attach(self, target_model, *a, **kw)
        object.__setattr__(self.model, "_ink2_fuse_owner", self)   # (the decoder finds the stacked weights here)
        return out
    D.Inkling2DSparkModel.attach_target = attach_target
    _LOG("installed: the draft step's small kernels fused (INK2_DRAFT_FUSE=1)")
