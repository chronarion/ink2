"""INK2_FUSE5=1 (prototype): ONE decode launch per layer for the MoE output chain that takes two or three today:

    combine2 (ink2/combine2.py)  ->  the image's conv_mix (compiled, no source)  ->  quant8 (ink2/qkvr8.py)

on both MoE paths of ink2/split.py: the RTX band (fast profile: hot + Grace tail rows + the band's fp32 partial, FP8
copy for qkvr8) and the two-tier path (standard profile: hot + Grace cold rows, no partial, bf16 qkvr: no FP8 copy).

Per token row t and column c (D = 4608), with the rounding points of the unfused Triton kernels (README.md has the
derivation and the lines it comes from):

  1 combine   a = 0f;  a += down[slot s]  for s = 0..7 (the part that holds the expert; fp32, slot order);
              a += band_partial[t, c] (fp32, RTX: fast profile only);   x = bf16(a)            [round 1]
  2 state     cache[slot(t)][c] = x                           (slot >= 0, or slot >= N: "not into the null block")
  3 conv      v_k = x[t - 3 + k] from this forward's rows, or from the conv-state cache for rows before the request's
              first row of this forward, or 0;   s = fma(v_3, w_3, fma(v_2, w_2, fma(v_1, w_1, fma(v_0, w_0, 0))));
              y = bf16((s + f32(x)) * f32(5 ** -0.5))                                           [round 2]
  4 residual  out = bf16((f32(res) + f32(addend)) + f32(y))   (first layer of a block: f32(addend) + f32(y))   [round 3]
              -> stack[num_blocks]
  5 AttnRes   sources x_n = f32(stack[n][t]) for n < N_STACK, x_N = f32(out) (the rounded row);
              rstd_n = rsqrt(fma(SUM_c x_n^2, 1 / D, eps));  logit_n = (SUM_c q[c] x_n[c]) * rstd_n;
              p = exp(logit - max logit);  inv = 1 / SUM_n p_n;  p_n *= rstd_n;
              m[c] = fma(p_N, x_N, ... fma(p_0, x_0, 0)) * inv;
              mix = bf16((m * rsqrt(SUM_c m^2 / D + norm_eps)) * f32(norm_w[c]))               [round 4]
  6 FP8       mix8 = e4m3(clamp(f32(mix) * inv_scale, -448, 448))                               [round 5]

Everything except the three row-wide sums of step 5 is a per-column computation: it is done here with the same fp32
operations in the same order, so x, the conv state and stack[num_blocks] are bit-identical to the unfused kernels. The
row-wide sums (SUM_c) are split over the row's NB = 9 column blocks: each block program sums its 512 columns and the
9 partials are added in block order from 0f (the image's compiled conv_mix groups them the same way: nine 512-column
partials added in order, SASS 0xb2a0-0xb3b0 of convMixKernel<1,1,false>). mix / mix8 therefore equal the unfused
kernels' up to the association order of those sums: fixed, deterministic, one bf16 step in about 7 elements of 100,000.

Launch: grid (T, NB), one program per (token row, 512-column block), cooperative (every program resident) + PDL.
Phases of a program, joined by counters in global memory (the image's own pattern: ops/moe.py _fused_route_kernel):

    pre-wait   reads only: row metadata, cached taps, conv and norm weights, queries, addend / residual, this block's
               partial sums of the N_STACK finished blocks (kept in registers). Nothing is stored before the wait:
               memory allocated for this call may still be read by the kernels in flight.
    wait       griddepcontrol.wait
    A          combine -> x (stored: later rows of the request take it as a tap), state store      [counter A]
    B          taps, conv, residual update -> out; this block's partial sums of every source        [counter B]
    C          softmax over the sources, mix, this block's partial of SUM m^2                       [counter C]
    D          RMSNorm, bf16 mix + FP8 copy; the routing counter; the last program out resets A-C   [counter E]

What other programs of the launch wrote (x rows, partials) is loaded past L1 (.cg), after an acquire on the counter
its writers released behind a barrier - as ops/moe.py does for its routing partials and masks.

Runtime, not compile-time, per layer: N_STACK, first-of-block, store mode, FP8 on/off, hot + warm count, layout tile, T.
One compiled variant serves every layer and decode size of a server; the switches are Q (1 or 3 queries), the band
partial (EXTRA), the routing counter and the warps per program.
"""
import os
import sys

import torch

from vllm.models.inkling2.ops.norm import rsqrt
from vllm.triton_utils import tl, tldevice, triton

ENABLE = os.environ.get("INK2_FUSE5", "0") == "1"
MAX_TOKENS = int(os.environ.get("INK2_FUSE5_MAX", "32"))
BLOCK_C = int(os.environ.get("INK2_FUSE5_BC", "512"))
# warps per program (see warps_for): 512 columns over 8 warps = 2 columns per thread
_WARPS = int(os.environ.get("INK2_FUSE5_WARPS", "0"))
_PDL = os.environ.get("INK2_PDL", "1") == "1"
# watchdog of the three waits: polls before a program gives up (it then finishes with what it has and sets the status
# word). 0 = no watchdog (the image's plain spin).
SPIN_LIMIT = int(os.environ.get("INK2_FUSE5_SPIN", str(1 << 22)))
_LOG = lambda m: sys.stderr.write(f"INK2_FUSE5 {m}\n")

NSRC = 16                         # sources per softmax vector (N_STACK + 1 <= 9 for 48 layers in blocks of 6)
# counters, one 128-byte line apart (as ops/moe.py), and a status word
_A, _B, _C, _E, _STATUS = (tl.constexpr(v) for v in (0, 32, 64, 96, 127))
STATUS_WORD = 127
NUM_COUNTERS = 128


@triton.jit
def _spin(Counter, value, Status, LIMIT: tl.constexpr):
    """wait until Counter >= value (the image's _spin_until); with LIMIT, give up after LIMIT polls and flag it"""
    if LIMIT:
        seen = tl.atomic_add(Counter, 0, sem="acquire")
        polls = seen * 0
        while (seen < value) & (polls < LIMIT):
            seen = tl.atomic_add(Counter, 0, sem="acquire")
            polls += 1
        if seen < value:
            tl.store(Status, 1)
    else:
        while tl.atomic_add(Counter, 0, sem="acquire") < value:
            pass


@triton.jit
def _cached_tap(Cache, ccol, BlockTable, stride_c_blk, stride_c_n, stride_bt, max_blocks, req, pos, t, qstart, valid,
                N: tl.constexpr, lag: tl.constexpr):
    """ops/sconv.py _cached_tap: the tap `lag` positions back, if it is a row of an earlier forward (else 0)"""
    src = pos - lag
    cached = valid & (src >= 0) & (t - lag < qstart)
    safe = tl.maximum(src, 0)
    lblk = tl.minimum(safe // N, max_blocks - 1)
    blk = tl.load(BlockTable + req * stride_bt + lblk, mask=cached, other=0)
    return tl.load(Cache + blk.to(tl.int64) * stride_c_blk + (safe % N) * stride_c_n + ccol,
                   mask=tl.full(ccol.shape, cached, tl.int1), other=0.0).to(tl.float32)


@triton.jit
def _tap(X, cols, cached, pos, t, qstart, valid, D: tl.constexpr, lag: tl.constexpr):
    """ops/sconv.py _tap_sum's operand for one lag: the row of this forward (masked) + the preloaded cache tap"""
    r = t - lag
    intra = valid & (pos - lag >= 0) & (r >= qstart)
    xt = tl.load(X + tl.maximum(r, 0).to(tl.int64) * D + cols, mask=tl.full(cols.shape, intra, tl.int1),
                 other=0.0, cache_modifier=".cg").to(tl.float32)
    return xt + cached


@triton.jit
def _block_sums(Scr, base, n_idx, live, NB: tl.constexpr, NS: tl.constexpr):
    """every source's row-wide sum: its NB block partials added in block order from 0f"""
    s = tl.zeros((NS,), tl.float32)
    for kk in tl.static_range(NB):
        s += tl.load(Scr + base + kk * NS + n_idx, live, other=0.0, cache_modifier=".cg")
    return s


@triton.jit
def _probs(Scr, pp, dots, rstd, n_idx, live, NORMALIZE: tl.constexpr):
    """ops/attn_res.py: softmax over the sources (dead entries -inf); the weights to this program's scratch row"""
    logits = tl.where(live, dots * rstd, float("-inf"))
    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    if NORMALIZE:
        probs = probs * rstd
    tl.store(Scr + pp + n_idx, probs)
    return inv_sum


@triton.jit
def _row_sum(Scr, base, NB: tl.constexpr):
    """a scalar's NB block partials added in block order from 0f"""
    s = 0.0
    for kk in tl.static_range(NB):
        s += tl.load(Scr + base + kk, cache_modifier=".cg")
    return s


@triton.jit
def _emit(Mix, Mix8, w, acc, out_rstd, off, cols, inv_scale, fp8_on, Dbg, dbg_off, DEBUG: tl.constexpr):
    """RMSNorm weight, the bf16 mix and (fp8_on) its FP8 copy with qkvr8's fixed scale (ink2/qkvr8.py _quant8_kernel)"""
    of = acc * out_rstd * w
    if DEBUG:
        tl.store(Dbg + dbg_off + off + cols, of)
    o = of.to(tl.bfloat16)
    tl.store(Mix + off + cols, o)
    y = tl.clamp(o.to(tl.float32) * inv_scale, -448.0, 448.0)
    tl.store(Mix8 + off + cols, y.to(tl.float8e4nv), mask=tl.full(cols.shape, fp8_on != 0, tl.int1))


@triton.jit(do_not_specialize=["T", "n_stack", "has_res", "store_min", "fp8_on", "tile_shift", "n_a", "stride_c_blk",
                               "stride_c_h", "stride_c_n", "stride_bt", "max_blocks", "stride_s"],
            do_not_specialize_on_alignment=["DownA", "SrcA", "TilesA", "DownB", "SrcB", "TilesB", "Acc", "Extra", "X",
                                            "Cache", "Weight", "Res", "Addend", "Out", "Pos", "SeqIdx", "Slot",
                                            "BlockTable", "QStart", "Stack", "Queries", "NormW", "Mix", "Mix8", "Scr",
                                            "Cnt", "Dbg"])
def _fuse5_kernel(
        # combine (ink2/combine2.py): the two GPU parts' down rows + layouts, the routing counter, the RTX partial
        DownA, SrcA, TilesA, DownB, SrcB, TilesB, Acc, Extra,
        # short conv (ops/sconv.py): x (written here), cache, taps' weights, residual base, addend, stack[num_blocks]
        X, Cache, Weight, Res, Addend, Out, Pos, SeqIdx, Slot, BlockTable, QStart,
        # AttnRes + RMSNorm (ops/attn_res.py), the FP8 copy (ink2/qkvr8.py)
        Stack, Queries, NormW, Mix, Mix8,
        # scratch (fp32) and this layer's counters (int32, zero between launches); Dbg: tests only (DEBUG)
        Scr, Cnt, Dbg,
        T, n_stack, has_res, store_min, fp8_on, tile_shift, n_a,
        stride_c_blk, stride_c_h, stride_c_n, stride_bt, max_blocks, stride_s,
        scale, eps, norm_eps, inv0, inv1, inv2,
        D: tl.constexpr, BC: tl.constexpr, NB: tl.constexpr, TOPK: tl.constexpr, N: tl.constexpr, OFF: tl.constexpr,
        WS: tl.constexpr, HEADS: tl.constexpr, Q: tl.constexpr, NS: tl.constexpr, COUNT: tl.constexpr,
        NORMALIZE: tl.constexpr, TRIGGER: tl.constexpr, LIMIT: tl.constexpr, DEBUG: tl.constexpr,
        EXTRA: tl.constexpr):
    if TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0)
    k = tl.program_id(1)
    G = T * NB
    cols = k * BC + tl.arange(0, BC)
    row = t.to(tl.int64) * D
    s64 = stride_s.to(tl.int64)
    n_idx = tl.arange(0, NS)
    live = n_idx <= n_stack
    # scratch: block partials [1 + Q stats, T, NB, NS], partials of SUM m^2 [Q, T, NB], softmax weights [T, NB, Q, NS]
    ps = (t * NB + k) * NS
    ps_stat = T * NB * NS
    pr = (1 + Q) * ps_stat + t * NB
    pp = (1 + Q) * ps_stat + Q * T * NB + (t * NB + k) * Q * NS

    # ---- before the wait: nothing here is written by the kernels still running -------------------------------------
    slot = tl.load(Slot + t)
    valid = slot >= 0
    pos = tl.load(Pos + t)
    req = tl.load(SeqIdx + t)
    qstart = tl.load(QStart + t)
    ccol = tl.minimum(cols // WS, HEADS - 1) * stride_c_h + OFF + cols % WS
    c3 = _cached_tap(Cache, ccol, BlockTable, stride_c_blk, stride_c_n, stride_bt, max_blocks, req, pos, t, qstart,
                     valid, N, 3)
    c2 = _cached_tap(Cache, ccol, BlockTable, stride_c_blk, stride_c_n, stride_bt, max_blocks, req, pos, t, qstart,
                     valid, N, 2)
    c1 = _cached_tap(Cache, ccol, BlockTable, stride_c_blk, stride_c_n, stride_bt, max_blocks, req, pos, t, qstart,
                     valid, N, 1)
    w0 = tl.load(Weight + cols * 4).to(tl.bfloat16).to(tl.float32)        # (C, 4) taps, oldest first; as the
    w1 = tl.load(Weight + cols * 4 + 1).to(tl.bfloat16).to(tl.float32)    # image: in the state's dtype
    w2 = tl.load(Weight + cols * 4 + 2).to(tl.bfloat16).to(tl.float32)
    w3 = tl.load(Weight + cols * 4 + 3).to(tl.bfloat16).to(tl.float32)
    base = tl.load(Addend + row + cols).to(tl.float32)
    hr = tl.full((BC,), has_res != 0, tl.int1)
    base = tl.where(hr, tl.load(Res + row + cols, mask=hr, other=0.0).to(tl.float32) + base, base)
    q0 = tl.load(Queries + cols)
    nw0 = tl.load(NormW + cols).to(tl.float32)
    if Q == 3:
        q1 = tl.load(Queries + D + cols)
        q2 = tl.load(Queries + 2 * D + cols)
        nw1 = tl.load(NormW + D + cols).to(tl.float32)
        nw2 = tl.load(NormW + 2 * D + cols).to(tl.float32)
    # the finished blocks: this column block's partial sums of each source, kept in registers (nothing is stored
    # before the wait: memory allocated for this call may still be read by the kernels in flight); the rows are in L1
    # for the mix afterwards
    sq = tl.zeros((NS,), tl.float32)
    d0 = tl.zeros((NS,), tl.float32)
    d1 = tl.zeros((NS,), tl.float32)
    d2 = tl.zeros((NS,), tl.float32)
    for n in tl.range(0, n_stack):
        xs = tl.load(Stack + n * s64 + row + cols).to(tl.float32)
        sq = tl.where(n_idx == n, tl.sum(xs * xs), sq)
        d0 = tl.where(n_idx == n, tl.sum(q0 * xs), d0)
        if Q == 3:
            d1 = tl.where(n_idx == n, tl.sum(q1 * xs), d1)
            d2 = tl.where(n_idx == n, tl.sum(q2 * xs), d2)

    tl.extra.cuda.gdc_wait()

    # ---- A: combine (ink2/combine2.py: slot order, one rounding) ---------------------------------------------------
    if EXTRA:   # the RTX band's partial (fast profile; the two-tier path has none): combine2's EXTRA
        band = tl.load(Extra + row + cols)      # pinned host memory (C2C): issued first, added last
    acc = tl.zeros((BC,), tl.float32)
    for s in tl.static_range(TOPK):
        ra = tl.load(SrcA + t * TOPK + s).to(tl.int64)
        rb = tl.load(SrcB + t * TOPK + s).to(tl.int64)
        in_a = ra >= 0
        in_b = (ra < 0) & (rb >= 0)
        a = tl.load(DownA + ra * D + cols, tl.full((BC,), in_a, tl.int1), other=0).to(tl.float32)
        b = tl.load(DownB + rb * D + cols, tl.full((BC,), in_b, tl.int1), other=0).to(tl.float32)
        acc += a + b
    if EXTRA:
        acc += band
    if DEBUG:   # the fp32 value before each rounding, for the CPU tests: [x, y, out] x [T, D], then [m, mix] x [Q, T, D]
        tl.store(Dbg + row + cols, acc)
    x = acc.to(tl.bfloat16)
    tl.store(X + row + cols, x)
    xf = x.to(tl.float32)
    # conv state (ops/sconv.py _conv): the current input to its slot; store_min 0 = the image, N = not the null block
    safe_slot = tl.maximum(slot, 0)
    tl.store(Cache + (safe_slot // N) * stride_c_blk + (safe_slot % N) * stride_c_n + ccol, x,
             mask=tl.full((BC,), slot >= store_min, tl.int1))
    tl.debug_barrier()
    tl.atomic_add(Cnt + _A, 1, sem="release")

    # ---- B: taps, conv, residual update (ops/sconv.py _tap_sum / _conv / _sconv_kernel) ----------------------------
    if valid & (t - 1 >= qstart):          # a tap of this row is a row of this forward: every x must be stored
        _spin(Cnt + _A, G, Cnt + _STATUS, LIMIT)
    sv = tl.fma(_tap(X, cols, c3, pos, t, qstart, valid, D, 3), w0, tl.zeros((BC,), tl.float32))
    sv = tl.fma(_tap(X, cols, c2, pos, t, qstart, valid, D, 2), w1, sv)
    sv = tl.fma(_tap(X, cols, c1, pos, t, qstart, valid, D, 1), w2, sv)
    # lag 0: the row itself (a tap only for real rows) + its (never cached) preloaded tap
    sv = tl.fma(tl.where(tl.full((BC,), valid & (pos >= 0) & (t >= qstart), tl.int1), xf, 0.0) + 0.0, w3, sv)
    yf = (sv + xf) * scale
    y = yf.to(tl.bfloat16)
    of = base + y.to(tl.float32)
    o = of.to(tl.bfloat16)
    if DEBUG:
        tl.store(Dbg + (T + t).to(tl.int64) * D + cols, yf)
        tl.store(Dbg + (2 * T + t).to(tl.int64) * D + cols, of)
    tl.store(Out + row + cols, o)
    xn = o.to(tl.float32)
    last = n_idx == n_stack
    tl.store(Scr + ps + n_idx, tl.where(last, tl.sum(xn * xn), sq), live)
    tl.store(Scr + ps_stat + ps + n_idx, tl.where(last, tl.sum(q0 * xn), d0), live)
    if Q == 3:
        tl.store(Scr + 2 * ps_stat + ps + n_idx, tl.where(last, tl.sum(q1 * xn), d1), live)
        tl.store(Scr + 3 * ps_stat + ps + n_idx, tl.where(last, tl.sum(q2 * xn), d2), live)
    tl.debug_barrier()
    tl.atomic_add(Cnt + _B, 1, sem="release")
    _spin(Cnt + _B, G, Cnt + _STATUS, LIMIT)

    # ---- C: softmax over the sources, the mix (ops/attn_res.py _attn_res_row_kernel) -------------------------------
    rbase = t * NB * NS
    rstd = rsqrt(tl.fma(_block_sums(Scr, rbase, n_idx, live, NB, NS), 1.0 / D, eps))
    inv_sum0 = _probs(Scr, pp, _block_sums(Scr, ps_stat + rbase, n_idx, live, NB, NS), rstd, n_idx, live, NORMALIZE)
    if Q == 3:
        inv_sum1 = _probs(Scr, pp + NS, _block_sums(Scr, 2 * ps_stat + rbase, n_idx, live, NB, NS), rstd, n_idx,
                          live, NORMALIZE)
        inv_sum2 = _probs(Scr, pp + 2 * NS, _block_sums(Scr, 3 * ps_stat + rbase, n_idx, live, NB, NS), rstd, n_idx,
                          live, NORMALIZE)
    tl.debug_barrier()
    m0 = tl.zeros((BC,), tl.float32)
    m1 = tl.zeros((BC,), tl.float32)
    m2 = tl.zeros((BC,), tl.float32)
    for n in tl.range(0, n_stack):
        xs = tl.load(Stack + n * s64 + row + cols).to(tl.float32)
        m0 = tl.fma(tl.load(Scr + pp + n), xs, m0)
        if Q == 3:
            m1 = tl.fma(tl.load(Scr + pp + NS + n), xs, m1)
            m2 = tl.fma(tl.load(Scr + pp + 2 * NS + n), xs, m2)
    m0 = tl.fma(tl.load(Scr + pp + n_stack), xn, m0) * inv_sum0
    tl.store(Scr + pr + k, tl.sum(m0 * m0))
    dbg_m = (3 * T).to(tl.int64) * D
    dbg_o = ((3 + Q) * T).to(tl.int64) * D
    if DEBUG:
        tl.store(Dbg + dbg_m + row + cols, m0)
    if Q == 3:
        m1 = tl.fma(tl.load(Scr + pp + NS + n_stack), xn, m1) * inv_sum1
        m2 = tl.fma(tl.load(Scr + pp + 2 * NS + n_stack), xn, m2) * inv_sum2
        tl.store(Scr + pr + T * NB + k, tl.sum(m1 * m1))
        tl.store(Scr + pr + 2 * T * NB + k, tl.sum(m2 * m2))
        if DEBUG:
            tl.store(Dbg + dbg_m + (T + t).to(tl.int64) * D + cols, m1)
            tl.store(Dbg + dbg_m + (2 * T + t).to(tl.int64) * D + cols, m2)
    tl.debug_barrier()
    tl.atomic_add(Cnt + _C, 1, sem="release")
    _spin(Cnt + _C, G, Cnt + _STATUS, LIMIT)

    # ---- D: RMSNorm of the mix with the next sublayer's weight, bf16 + FP8 -----------------------------------------
    _emit(Mix, Mix8, nw0, m0, rsqrt(tl.div_rn(_row_sum(Scr, pr, NB), D) + norm_eps), row, cols, inv0, fp8_on, Dbg,
          dbg_o, DEBUG)
    if Q == 3:
        _emit(Mix, Mix8, nw1, m1, rsqrt(tl.div_rn(_row_sum(Scr, pr + T * NB, NB), D) + norm_eps),
              (T + t).to(tl.int64) * D, cols, inv1, fp8_on, Dbg, dbg_o, DEBUG)
        _emit(Mix, Mix8, nw2, m2, rsqrt(tl.div_rn(_row_sum(Scr, pr + 2 * T * NB, NB), D) + norm_eps),
              (2 * T + t).to(tl.int64) * D, cols, inv2, fp8_on, Dbg, dbg_o, DEBUG)
    if COUNT:
        if k == 0:      # combine2's COUNT: one program per token counts the rows routed to each expert (by position)
            sl = tl.arange(0, TOPK)
            la = tl.load(SrcA + t * TOPK + sl)
            lb = tl.load(SrcB + t * TOPK + sl)
            ca = la >= 0
            cb = (la < 0) & (lb >= 0)
            ea = tl.load(TilesA + (la >> tile_shift), ca, other=0).to(tl.int64)
            eb = tl.load(TilesB + (lb >> tile_shift), cb, other=0).to(tl.int64)
            tl.atomic_add(Acc + tl.where(ca, ea, n_a + eb), 1, mask=ca | cb, sem="relaxed")
    # every program is past its last wait once it gets here: the last one resets the counters for the next launch
    if tl.atomic_add(Cnt + _E, 1, sem="relaxed") == G - 1:
        tl.store(Cnt + _A, 0)
        tl.store(Cnt + _B, 0)
        tl.store(Cnt + _C, 0)
        tl.store(Cnt + _E, 0)


def warps_for(tokens):
    """warps per program. 8 (2 columns per thread, 256 threads, 4 programs per SM by registers) for every size, so a
    server compiles two variants (1 and 3 queries). INK2_FUSE5_WARPS=16 halves the code per thread (1 column) at twice
    the warps and barriers' width; 4 doubles it. To be settled on the GPU."""
    return _WARPS or 8


def new_counters(device):
    """one layer's counters (zero; the kernel leaves them zero)"""
    return torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=device)


def scratch_size(tokens, num_q, hidden, block_c=None):
    nb = hidden // (block_c or BLOCK_C)
    return ((1 + num_q) * NSRC + num_q + num_q * NSRC) * tokens * nb


def fuse5(down_a, src_a, tiles_a, down_b, src_b, tiles_b, topk, tile, n_a, acc, extra,
          conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start, stream_offset, stream_width,
          out, residual, addend, stack, queries, norm_weight, norm_eps, counters,
          inv_scales=None, skip_null_store=False, eps=1e-6, normalize=True, x=None, scratch=None, debug=None,
          block_c=None, num_warps=None, trigger=None, spin_limit=None):
    """The fused launch. Arguments are combine2's (ink2/combine2.py: down_a / down_b = the two parts' down rows - hot
    and Grace tail with the RTX band, hot and Grace cold on the two-tier path; acc = the layer's int64 routing counter
    or None; extra = the RTX band's fp32 partial [T, D], or None on the two-tier path) followed by ops/conv_mix.py
    conv_mix's (x is produced here; `last` is None on this path). counters: new_counters() of this layer. inv_scales:
    qkvr8's 1 / scale per query (None: no FP8 copy - bf16 qkvr, or the last layer's output mix). skip_null_store:
    ink2/convstate.py's store mask (slot >= N).

    debug (tests): an fp32 tensor of (3 + 2 Q) * T * D elements that receives the value before every rounding.

    Returns (x [T, D] bf16 - the MoE output, mix [Q, T, D] bf16, mix8 [Q, T, D] float8_e4m3fn or None)."""
    tokens, hidden = out.shape
    num_q = queries.shape[0]
    num_stack = stack.shape[0]
    block_c = block_c or BLOCK_C
    assert src_a.numel() == tokens * topk == src_b.numel() and down_a.shape[1] == hidden == down_b.shape[1]
    assert down_a.dtype == down_b.dtype == torch.bfloat16 and down_a.is_contiguous() and down_b.is_contiguous()
    assert extra is None or (extra.dtype == torch.float32 and extra.shape == (tokens, hidden)
                             and extra.is_contiguous())
    assert acc is None or (acc.dtype == torch.int64 and acc.is_contiguous())
    assert tile & (tile - 1) == 0, "the layout tile is a power of two"
    assert out.is_contiguous() and out.dtype == torch.bfloat16 and addend is not None
    for ten in (residual, addend):
        assert ten is None or (ten.is_contiguous() and ten.shape == out.shape and ten.dtype == torch.bfloat16)
    assert stack.dtype == torch.bfloat16 and stack.stride(1) == hidden and stack.stride(2) == 1
    assert 0 < num_stack < NSRC and num_q in (1, 3)
    assert queries.dtype == torch.float32 and queries.is_contiguous()
    assert norm_weight.shape == queries.shape and norm_weight.is_contiguous()
    assert conv_weight.shape == (hidden, 4) and conv_weight.is_contiguous()
    assert cache.dtype == torch.bfloat16 and cache.stride(3) == 1 and hidden == cache.shape[1] * stream_width
    assert positions.dtype == slot_mapping.dtype == torch.int64
    assert hidden % block_c == 0 and block_c & (block_c - 1) == 0
    assert counters.dtype == torch.int32 and counters.numel() >= NUM_COUNTERS
    assert inv_scales is None or len(inv_scales) >= num_q
    nb = hidden // block_c
    dev = out.device
    if x is None:
        x = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)
    assert x.shape == (tokens, hidden) and x.dtype == torch.bfloat16 and x.is_contiguous()
    mix = torch.empty((num_q, tokens, hidden), dtype=torch.bfloat16, device=dev)
    fp8 = inv_scales is not None
    mix8 = torch.empty((num_q, tokens, hidden) if fp8 else (1,), dtype=torch.float8_e4m3fn, device=dev)
    scr = scratch
    if scr is None:
        scr = torch.empty(scratch_size(tokens, num_q, hidden, block_c), dtype=torch.float32, device=dev)
    assert scr.dtype == torch.float32 and scr.numel() >= scratch_size(tokens, num_q, hidden, block_c)
    assert debug is None or (debug.dtype == torch.float32 and debug.numel() >= (3 + 2 * num_q) * tokens * hidden)
    inv = [float(s) for s in inv_scales[:num_q]] if fp8 else []
    inv += [1.0] * (3 - len(inv))
    _fuse5_kernel[(tokens, nb)](
        down_a, src_a, tiles_a, down_b, src_b, tiles_b, acc, extra if extra is not None else scr,
        x, cache, conv_weight, residual if residual is not None else out, addend, out, positions, seq_idx,
        slot_mapping, block_table, query_start,
        stack, queries, norm_weight, mix, mix8, scr, counters, scr if debug is None else debug,
        tokens, num_stack, int(residual is not None), cache.shape[2] if skip_null_store else 0, int(fp8),
        tile.bit_length() - 1, n_a,
        cache.stride(0), cache.stride(1), cache.stride(2), block_table.stride(0), block_table.shape[1],
        stack.stride(0),
        5 ** -0.5, eps, norm_eps, inv[0], inv[1], inv[2],
        D=hidden, BC=block_c, NB=nb, TOPK=topk, N=cache.shape[2], OFF=stream_offset, WS=stream_width,
        HEADS=cache.shape[1], Q=num_q, NS=NSRC, COUNT=acc is not None, NORMALIZE=bool(normalize),
        TRIGGER=_PDL if trigger is None else trigger, LIMIT=SPIN_LIMIT if spin_limit is None else spin_limit,
        DEBUG=debug is not None, EXTRA=extra is not None, num_warps=num_warps or warps_for(tokens), enable_fp_fusion=False, launch_cooperative_grid=True,
        launch_pdl=True)
    return x, mix, (mix8 if fp8 else None)


# ---- wiring (README.md "Wiring"; tests/test_wiring.py drives exactly this code on the CPU) ---------------------------
# The model forward (vllm/models/inkling2/model.py; INK2_CONVMIX=1 sends one GPU through its conv_mix branch) runs, per
# layer:
#     mlp_in  = layer.attn_sconv.conv_mix(attn_reduced, positions, attn_out, ...)        attention side (unchanged)
#     moe     = layer.mlp(mlp_in[0])                   SplitMoE: _forward_band -> combine2(..., extra=y_g[:T]), or the
#                                                      two-tier path -> combine2(dh, sh, th, dc, sc, tc, ..., acc)
#     inputs  = layer.mlp_sconv.conv_mix(moe, positions, stack[nb], stack[:nb], None, query, norm, addend=attn_out,
#                                        residual=residual)
#     next layer: attn._project(inputs[0], ...) -> qkvr8._quant8(inputs[i], inv[i]) -> mm_fp8
# install() changes three calls and nothing else:
#     combine2      when the attention-side conv_mix of this layer just armed it for the same number of rows: no launch;
#                   it returns the (still unwritten) x and remembers its arguments
#     conv_mix      on the MLP stream, handed that x: the fused launch (writes x, the state, stack[nb], mix, mix8);
#                   returns the list [mix[0], ..] whose rows carry their FP8 copy
#     _quant8       returns the FP8 copy when its input carries one made with the same scale
# The deferred launch is still issued on the main stream after split.py's main.wait_stream(side) / wait_event(band):
# deferring only moves it later in the same stream, so it runs after the side stream's part as combine2 does.
# Every other case takes today's kernels: more than INK2_FUSE5_MAX rows, no conv state (profile run), sequence-parallel
# shards, the Grace-core tail (extra2), one-part layers (the image's combine), debug hooks. A deferred combine that the
# next conv_mix does not take is run as combine2 before anything can read x.

class _Pending:
    """a deferred combine2: its placeholder output and its arguments"""
    __slots__ = ("x", "args")

    def __init__(self, x, args):
        self.x, self.args = x, args


STATE = {"armed": 0, "pending": None, "launches": 0, "fallbacks": 0, "convs": []}


def _materialize(combine2_kernel_call):
    """the deferred combine as today's kernel, into the placeholder"""
    p, STATE["pending"] = STATE["pending"], None
    if p is not None:
        combine2_kernel_call(p)
        STATE["fallbacks"] += 1


def status():
    """host-side check, outside CUDA graphs (e.g. from the 30 s counter thread): True if a watchdog fired since the
    last call (a program gave up waiting; that step's rows are wrong)"""
    fired = False
    for conv in STATE["convs"]:
        cnt = conv._ink2_fuse5_cnt
        if int(cnt[STATUS_WORD]) != 0:
            cnt[STATUS_WORD] = 0
            fired = True
    return fired


def hooks(split, sconv_model, qkvr8, conv_store_skips_null, debug_on=False):
    """the three replacement functions, built over the originals found in the given modules (ink2.split, the image's
    vllm.models.inkling2.sconv, ink2.qkvr8): (combine2, conv_mix, forward, _quant8). install() puts them in place."""
    S = sconv_model
    orig_combine2 = split.combine2
    orig_conv_mix = S.Inkling2ShortConv.conv_mix
    orig_forward = S.Inkling2ShortConv.forward
    orig_quant8 = qkvr8._quant8

    def run_combine2(p):
        (da, sa, ta, db, sb, tb, topk, dtype, tile, n_a, acc, extra) = p.args
        y = orig_combine2(da, sa, ta, db, sb, tb, topk, dtype, tile, n_a, acc, extra)
        p.x.copy_(y)        # (a second small kernel: this path is the safety net, not the plan)

    def combine2(down_a, src_a, tiles_a, down_b, src_b, tiles_b, topk, out_dtype, tile, n_a, acc=None, extra=None,
                 extra2=None, runtime_na=False):
        # (runtime_na: combine2's own choice of how n_a reaches its kernel; the fused launch compiles it in)
        _materialize(run_combine2)
        tokens = src_a.numel() // topk
        armed, STATE["armed"] = STATE["armed"], 0
        # both callers defer: _forward_band (extra = the RTX partial) and the two-tier path (hot + Grace cold parts,
        # no extra); the Grace-core tail (extra2) keeps combine2
        if (armed != tokens or extra2 is not None or out_dtype != torch.bfloat16
                or down_a.dtype != torch.bfloat16 or down_b.dtype != torch.bfloat16 or tile & (tile - 1)
                or down_a.shape[1] % BLOCK_C):
            return orig_combine2(down_a, src_a, tiles_a, down_b, src_b, tiles_b, topk, out_dtype, tile, n_a, acc,
                                 extra, extra2, runtime_na)
        x = torch.empty((tokens, down_a.shape[1]), dtype=out_dtype, device=down_a.device)
        STATE["pending"] = _Pending(x, (down_a, src_a, tiles_a, down_b, src_b, tiles_b, topk, out_dtype, tile, n_a,
                                        acc, extra))
        return x

    def conv_mix(self, x, positions, out, stack, last, queries, norm, addend=None, residual=None, sp=None, halo=0,
                 prefix_align=0):
        p = STATE["pending"]
        m = S.conv_metadata(self.owner)
        cnt = getattr(self, "_ink2_fuse5_cnt", None)
        take = (p is not None and p.x is x and self.stream == S.MLP_STREAM and sp is None and last is None
                and addend is not None and m is not None and cnt is not None and 0 < stack.shape[0] < NSRC
                and queries.shape[0] in (1, 3) and out.shape == x.shape)
        if not take:
            _materialize(run_combine2)
            # the attention-side call arms the MoE side of the same layer (decode-sized forwards with conv state)
            STATE["armed"] = (out.shape[0] if (self.stream == S.ATTN_STREAM and sp is None and m is not None
                                               and not debug_on and out.shape[0] <= MAX_TOKENS) else 0)
            return orig_conv_mix(self, x, positions, out, stack, last, queries, norm, addend, residual, sp, halo,
                                 prefix_align)
        STATE["pending"] = None
        (da, sa, ta, db, sb, tb, topk, _, tile, n_a, acc, extra) = p.args
        attn = getattr(norm, "_ink2_attn", None)                # the next layer's attention (None: the final norm)
        fp8 = getattr(attn, "_ink2_fp8", None)                  # qkvr8: (weight copy, alphas, 1 / input scales)
        offset, width = self.owner.stream_ranges[self.stream]
        _, mix, mix8 = fuse5(da, sa, ta, db, sb, tb, topk, tile, n_a, acc, extra,
                             self.conv_weight, self.owner.kv_cache, positions, m.block_table, m.seq_idx,
                             m.slot_mapping, m.query_start, offset, width, out, residual, addend, stack, queries,
                             norm.weight, norm.eps, cnt, inv_scales=None if fp8 is None else fp8[2],
                             skip_null_store=conv_store_skips_null(), x=p.x)
        STATE["launches"] += 1
        rows = [mix[j] for j in range(mix.shape[0])]            # the forward only indexes it: inputs[0..2]
        if mix8 is not None:
            for j, r in enumerate(rows):
                r._ink2_fp8 = (mix8[j], float(fp8[2][j]))
        return rows

    def forward(self, x, positions, addend=None, residual=None, out=None):
        _materialize(run_combine2)          # (the forward's other branch: x must be real before the conv reads it)
        STATE["armed"] = 0
        return orig_forward(self, x, positions, addend, residual, out)

    def _quant8(x, inv_scale):
        made = getattr(x, "_ink2_fp8", None)
        if made is not None and made[1] == float(inv_scale):
            return made[0]
        return orig_quant8(x, inv_scale)

    return combine2, conv_mix, forward, _quant8


def install():
    """call from ink2/split.py install(), after convmix / convstate / pdl / qkvr8 (INK2_FUSE5=1)"""
    if not ENABLE:
        return
    from ink2 import convmix, debug, qkvr8, split
    from vllm.models.inkling2 import model as M
    from vllm.models.inkling2 import sconv as S
    from vllm.models.inkling2.ops import sconv as ops_sconv
    if not convmix.ENABLE:
        _LOG("needs INK2_CONVMIX=1 (the model forward's conv_mix branch): off")
        return
    # the state store follows the Triton _conv this server would otherwise run: ink2/convstate.py's patched one skips
    # the null block (slot >= N), the image's stores every slot >= 0 (with INK2_CONVSTATE_SINK=1 into the sink page)
    skips_null = lambda: bool(getattr(ops_sconv._conv, "_ink2_convstate", False))

    orig_layer_init = M.Inkling2DecoderLayer.__init__

    def layer_init(self, *a, **kw):
        orig_layer_init(self, *a, **kw)
        object.__setattr__(self.attn_norm, "_ink2_attn", self.attn)   # qkvr8 keeps the input scales on the attention
        cnt = new_counters(torch.device("cuda", torch.cuda.current_device()))
        self.mlp_sconv.register_buffer("_ink2_fuse5_cnt", cnt, persistent=False)
        STATE["convs"].append(self.mlp_sconv)
    M.Inkling2DecoderLayer.__init__ = layer_init

    combine2, conv_mix, forward, quant8 = hooks(split, S, qkvr8, skips_null, debug_on=debug.ENABLE)
    split.combine2 = combine2
    S.Inkling2ShortConv.conv_mix = conv_mix
    S.Inkling2ShortConv.forward = forward
    qkvr8._quant8 = quant8
    _LOG(f"MoE combine + short conv + AttnRes mix + FP8 copy in one launch for calls of up to {MAX_TOKENS} rows")
