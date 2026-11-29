"""route3's outputs (ink2/route3.py: both GPU parts' layouts, gammas and quantized rows, the RTX band's slot) from three
small launches chained by programmatic dependent launch: no cooperative launch, no spin wait, no atomic, no state kept
between calls.  Drop-in: route4(x, gate, hot, tail, band, is_padding, write_x=True) returns what route3 returns.

Why.  In the server route3's token program is one ~3,900-instruction path that every layer runs cold (stamps of
2026-11-14 at 4 rows: quantize 5.2 us, top-k 3.0, weights + masks 6.6, place 2.6 per part, rows 2.5 per part, while
the routers were done 2.8 us after the wait): its time is the length of that path, 4-6 ns per instruction, not its
waits.  Here a new program runs 96 to 377 instructions once after its wait (at 4 rows; the routers keep their 503),
the long pieces run side by side, and what repeats is a loop with a runtime trip count (one copy of its body).

  gemv    (4 warps)   60 router programs: the image's K-group tile exactly as route3 instantiates it (the same
                      TritonGPU IR for the K loop: tools/router_diff.py), so the logits are route3's; one program zeroes
                      this call's presence bytes; with write_x one program per token copies its bf16 row to the slot.
  select  (16 warps)  three programs per token, one element per thread:
                      pick   the logits (5 K-group partials in order), the image's selection keys, the top 8 (below),
                             the token's ids as selected (RawIds) and as they count (EIds: -1 for a padding token and
                             for a pick DROP drops), the band's local ids into the slot, a presence byte for each
                             local expert of the two GPU parts;
                      logp   the log-sigmoid of all 384 logits (the weights need 8 of them: here they are off the
                             chain, the weight programs load them);
                      quant  the row quantized once (NVFP4 or MXFP8, one 16-column block per thread, the image's
                             _quantize_block / _mxfp8_block) into a staging row.
  place   (16 warps)  per token and GPU part, side by side:
                      weights      the routing weights (the image's _routing_weights on the 8 gathered log-sigmoids,
                                   DROP's renormalization), the band's gammas (hot program), the part's gammas;
                      rows (x 2)   the part's src2dst, rows and tiles (token 0: the totals), the row scales, and the
                                   staged row into the layout rows of half of the slots each.
                      Every program places the token itself: one all-pairs compare of its 8 local experts with every
                      (token, slot) of the call and with the presence bytes gives, in one sum, the rank (earlier
                      tokens with the expert), the expert's row count, the routed rows before it and the tiles before
                      it - what route3 reads from its token masks.

The top 8.  The image's keys are distinct 48-bit numbers (the selection's order-preserving bits above the reversed
expert index), so their 8 largest in order are the same whatever finds them.  tl.topk sorts 64-bit words through
shuffles and shared memory (~1,000 instructions).  Here the two halves of a key are 32-bit, where a warp reduces with
one instruction (redux.sync), and no pass crosses warps: each warp (32 experts) takes its own 8 largest in 8 passes
(the largest high half and, among equals, the largest low half), the 128 candidates go through this call's scratch to
every warp (4 per lane), and every warp takes the 8 largest of them in 8 more passes.

Order between the launches.  gemv and select trigger their successor at their first instruction, so the next launch
is resident, with its per-layer state loaded, when its predecessor ends; place does not: the expert GEMM reads the
tile count before it waits (ops/moe.py).  Before its griddepcontrol.wait a program only loads state no predecessor
writes (bias, bounds, padding, the weights' scale denominator) and stores nothing.  Everything a launch reads from an
earlier one or from its own programs' stores bypasses L1 (.cg).  Within a launch the programs share only stores of
identical values (the two row programs of a token, the presence bytes).

Bit-identity with route3 is by construction and checked (README.md; tests/test_route4.py on the CPU,
bench/gpu_check.py on the GB300): every fp32 value comes from the image's helper route3 uses, on the same operands,
in the same order (the selected logits are summed again in group order, as the image's non-sorting path does; DROP's
sum of the kept weights is written out in the order route3's compiled code adds its 8 lanes).

INK2_TOPK_TAU / INK2_TOPK_MIN  as route3 (drop a token's weakest picks and renormalize; lossy, default off)
INK2_ROUTE4_ROWSPLIT (2)       row programs per token and part (1, 2, 4, 8): each stores its share of the slots
INK2_ROUTE4_ROWLOOP (1)        0: the staged row goes out in the image's one-shot broadcast store (_store_x)
INK2_ROUTE4_KLOOP (0)          1: the router's K loop with a runtime trip count (one copy of the tile's code instead of
                               the image's eight unrolled; the same tl.dot sequence)
The outputs are the same bytes under every setting."""
import os

import torch

from vllm.models.inkling2.ops.linear import _k_group_tile, _prefetch_k_group_tile
from vllm.models.inkling2.ops.moe import (FUSED_ROUTING_MAX_TOKENS, _group_sum, _load_bias, _log_sigmoid,
                                          _routing_weights, _selection_keys, _store_x)
from vllm.models.inkling2.ops.mxfp8 import _mxfp8_block, _store_mxfp8_block
from vllm.models.inkling2.ops.nvfp4 import FP32_MAX, _quantize_block, _store_block
from vllm.models.inkling2.ops.trtllm_bmm import expert_plan
from vllm.triton_utils import tl, tldevice, triton

MAX_TOKENS = 2 * FUSED_ROUTING_MAX_TOKENS     # 32, as route3 (router row tiles of 32 above 16 tokens)
TOPK_TAU = float(os.environ.get("INK2_TOPK_TAU", "0") or 0)
TOPK_MIN = int(os.environ.get("INK2_TOPK_MIN", "4") or 4)
ROWLOOP = os.environ.get("INK2_ROUTE4_ROWLOOP", "1") == "1"
ROWSPLIT = int(os.environ.get("INK2_ROUTE4_ROWSPLIT", "2"))     # row programs per token and part (1, 2, 4 or 8)
KLOOP = os.environ.get("INK2_ROUTE4_KLOOP", "0") == "1"         # the router's K loop kept as a loop (not unrolled)
SELECT_WARPS = 16                             # 512 threads: one expert / one 16-column block per thread
PLACE_WARPS = 16                              # 512 threads: 1 to 4 pairs per thread in the placement's all-pairs compare


@triton.jit
def _sum8_lanes(x):
    """((x0 + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7)) of x [8] as [1]: the order in which route3's compiled kernel
    adds the kept weights (tl.sum over 8 lanes: xor-shuffles by 4, 2, 1), written out so no layout can change it"""
    low, high = tl.split(tl.permute(tl.reshape(x, (1, 2, 2, 2)), (0, 2, 3, 1)))      # i with i + 4
    low, high = tl.split(tl.permute(low + high, (0, 2, 1)))                          # i with i + 2
    low, high = tl.split(low + high)                                                 # i with i + 1
    return low + high


@triton.jit
def _local(ids, lo, hi):
    """local index of the experts ``ids`` among [lo, hi) (-1: not local; ids of -1 are nobody's)"""
    return tl.where((ids >= lo) & (ids < hi), ids - lo, -1)


@triton.jit
def _prefetch_floats(P, n, N: tl.constexpr):
    """pulls the n <= N fp32 at P into L2, one 128-byte line per element (as ops/linear.py does for router weights)"""
    k = tl.arange(0, N // 32) * 32
    tl.inline_asm_elementwise("{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
                              "=r,l,r", [P + k, (k < n).to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _k_group_tile_loop(X, W, Y, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, pid_n, pid_k,
                       ntile):
    """ops/linear.py _k_group_tile (SPLIT, row tile 0) with the trip count of its K loop a runtime value: the same
    loads, the same tl.dot on the same operands in the same order (so the same partials), but the compiler keeps one
    copy of the loop body where it unrolls the image's eight"""
    cols = pid_n * BN + tl.arange(0, BN)
    rows = tl.arange(0, BM)
    ks = tl.arange(0, 128)
    partial = tl.zeros((BM, BN), tl.float32)
    for tile in range(ntile):
        k = pid_k * 1024 + tile * 128 + ks
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0)
        partial = tl.dot(x, w, partial)
    tl.store(Y + (pid_k * M + rows[:, None]) * N + cols[None, :], partial.to(Y.dtype.element_ty),
             (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit(do_not_specialize=["ntile"])
def _gemv_kernel(X, GateWeight, Partials, XB, Present, T, ntile,
                 H: tl.constexpr, E: tl.constexpr, GROUPS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 XBLOCK: tl.constexpr, NPRESENT: tl.constexpr, KLOOP: tl.constexpr = False):
    tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    N_TILES: tl.constexpr = (E + BN - 1) // BN
    ROUTERS: tl.constexpr = N_TILES * GROUPS
    if pid < ROUTERS:
        # route3's router program without its counter
        _prefetch_k_group_tile(GateWeight, E, H, BN, pid % N_TILES, pid // N_TILES)
        tl.extra.cuda.gdc_wait()
        if KLOOP:
            _k_group_tile_loop(X, GateWeight, Partials, T, E, H, BM, BN, pid % N_TILES, pid // N_TILES, ntile)
        else:
            _k_group_tile(X, GateWeight, Partials, T, E, H, BM, BN, True, pid % N_TILES, 0, pid // N_TILES)
    else:
        tl.extra.cuda.gdc_wait()
        if pid == ROUTERS:
            # this call's presence bytes start at zero (select's pick programs set them)
            tl.store(Present + tl.arange(0, NPRESENT), tl.zeros((NPRESENT,), tl.uint8))
        else:
            # a token's bf16 row into the band slot (pinned host memory): issued first, so the host has it long
            # before the last launch ends
            row = (pid - ROUTERS - 1).to(tl.int64) * H
            for c0 in tl.range(0, H, XBLOCK):
                cols = c0 + tl.arange(0, XBLOCK)
                m = cols < H
                tl.store(XB + row + cols, tl.load(X + row + cols, m), m)


@triton.jit(do_not_specialize=["npass"])
def _select_kernel(X, Partials, Bias, Padding, BoundsA, BoundsC, EIds, RawIds, Cand, LpAll, Present, SVal, SSca, SAmax,
                   IdsB,
                   band_lo, band_hi, T, npass,
                   H: tl.constexpr, E: tl.constexpr, E_POW2: tl.constexpr, GROUPS: tl.constexpr, TOPK: tl.constexpr,
                   LP2: tl.constexpr, NV: tl.constexpr, XPAD: tl.constexpr,
                   DROP: tl.constexpr = False, TAU: tl.constexpr = 0.0, KMIN: tl.constexpr = 4):
    tl.extra.cuda.gdc_launch_dependents()
    token = tl.program_id(0)
    role = tl.program_id(1)               # 0: pick, 1: logp, 2: quant
    tokens = tl.full((1,), token, tl.int64)
    offs = tl.arange(0, E_POW2)[None, :]
    if role == 0:
        # pick: the token's top-k experts
        bias = _load_bias(Bias, E, E_POW2)
        lo_a = tl.load(BoundsA)
        hi_a = tl.load(BoundsA + 1)
        lo_c = tl.load(BoundsC)
        hi_c = tl.load(BoundsC + 1)
        padded = tl.full((1,), 0, tl.int1)
        if Padding is not None:
            padded = tl.load(Padding + tokens)
        tl.extra.cuda.gdc_wait()
        logits = _group_sum(Partials, tokens[:, None], offs, offs < E, T, E, GROUPS)
        keys = _selection_keys(logits, bias, offs, E)
        # The image's keys are distinct 48-bit numbers (the selection's order-preserving bits above the reversed expert
        # index), so their top-k is the same whatever finds it.  tl.topk sorts 64-bit words through shuffles and shared
        # memory.  Here the two halves are 32-bit, where a warp reduces with one instruction (redux.sync), and no pass
        # crosses warps: each warp (32 experts) takes its own k largest in k passes (the largest high half and, among
        # equals, the largest low half), the G * k candidates go through this call's scratch to every warp (R per
        # lane), and every warp picks the k largest of them in k more passes (the same in every warp; warp 0 stores).
        # Runtime trip counts keep one copy of each pass.
        G: tl.constexpr = E_POW2 // 32
        R: tl.constexpr = G * TOPK // 32
        g = tl.arange(0, G)
        lane = tl.arange(0, 32)
        hi = tl.reshape((keys >> 16).to(tl.uint32), (G, 32))
        lo = tl.reshape((keys & 0xFFFF).to(tl.int32), (G, 32))
        CandHi = Cand + token * (2 * G * TOPK)
        CandLo = CandHi + G * TOPK
        for k in range(npass):
            m = tl.max(hi, 1, keep_dims=True)
            l = tl.max(tl.where(hi == m, lo, -1), 1, keep_dims=True)
            mine = g[:, None] * TOPK + k + 0 * lane[None, :]                 # (stored by the warp's lane 0)
            tl.store(CandHi + mine, tl.broadcast_to(m.to(tl.int32, bitcast=True), (G, 32)), lane[None, :] == 0)
            tl.store(CandLo + mine, tl.broadcast_to(l, (G, 32)), lane[None, :] == 0)
            hit = (hi == m) & (lo == l)
            hi = tl.where(hit, 0, hi)
            lo = tl.where(hit, 0, lo)
        tl.debug_barrier()
        c = lane[None, None, :] * R + tl.arange(0, R)[:, None, None] + 0 * g[None, :, None]
        hi = tl.load(CandHi + c, cache_modifier=".cg").to(tl.uint32, bitcast=True)
        lo = tl.load(CandLo + c, cache_modifier=".cg")
        first = (c == 0) & (g[None, :, None] == 0)
        slots = token * TOPK + tl.arange(0, TOPK)
        for k in range(npass):
            m = tl.max(tl.max(hi, 0, keep_dims=True), 2, keep_dims=True)
            l = tl.max(tl.max(tl.where(hi == m, lo, -1), 0, keep_dims=True), 2, keep_dims=True)
            tl.store(RawIds + token * TOPK + k + 0 * c, tl.broadcast_to(E - l, (R, G, 32)), first)
            hit = (hi == m) & (lo == l)
            hi = tl.where(hit, 0, hi)
            lo = tl.where(hit, 0, lo)
        tl.debug_barrier()
        eids = tl.load(RawIds + slots, cache_modifier=".cg")      # the token's ids in selection order
        if DROP:
            # route3's rule on the same values: the selected logits summed again in group order
            ids = tl.reshape(eids, (1, TOPK))
            lp = tl.reshape(_log_sigmoid(_group_sum(Partials, tokens[:, None], ids, ids >= 0, T, E, GROUPS)), (TOPK,))
            rel = tldevice.exp(lp - tl.max(lp, 0))                       # probability / the token's largest
            better = (lp[None, :] > lp[:, None]) | ((lp[None, :] == lp[:, None]) &
                                                     (tl.arange(0, TOPK)[None, :] < tl.arange(0, TOPK)[:, None]))
            rank = tl.sum(better.to(tl.int32), 1)
            eids = tl.where((rel >= TAU) | (rank < KMIN), eids, -1)
        eids = tl.where(padded, -1, eids)
        tl.store(EIds + slots, eids)
        tl.store(IdsB + slots, _local(eids, band_lo, band_hi))
        la = _local(eids, lo_a, hi_a)
        lc = _local(eids, lo_c, hi_c)
        one = tl.full((TOPK,), 1, tl.uint8)
        tl.store(Present + la, one, la >= 0)
        tl.store(Present + LP2 + lc, one, lc >= 0)
    elif role == 1:
        # logp: the log-sigmoid of every logit of the token
        tl.extra.cuda.gdc_wait()
        logits = _group_sum(Partials, tokens[:, None], offs, offs < E, T, E, GROUPS)
        tl.store(LpAll + token * E_POW2 + offs, _log_sigmoid(logits), offs < E)
    else:
        # quant: the row once, one 16-column block per thread (ops/moe.py _quantize_x, per block the same arithmetic)
        i = tl.arange(0, 2)[:, None, None]
        b = tl.arange(0, XPAD // 16)[None, :, None]
        j = tl.arange(0, 8)[None, None, :]
        cols = 16 * b + 8 * i + j
        row = token.to(tl.int64)
        tl.extra.cuda.gdc_wait()
        x = tl.load(X + row * H + cols, cols < H, other=0.0)
        x = tl.reshape(tl.permute(x, (1, 0, 2)), (XPAD,)).to(tl.float32)
        if NV:
            amax = tl.max(tl.abs(x), 0)
            encoder_scale = tl.minimum(tl.div_rn(1536.0, amax), FP32_MAX)
            decoder_scale = tl.div_rn(1.0, encoder_scale)
            outer_scale = amax * (1.0 / 1536.0)
            values, scales = _quantize_block(x, encoder_scale, decoder_scale, outer_scale, XPAD)
            v = tl.arange(0, XPAD // 2)
            s = tl.arange(0, XPAD // 16)
            tl.store(SVal + row * (H // 2) + v, values, v < H // 2)
            tl.store(SSca + row * (H // 16) + s, scales, s < H // 16)
            tl.store(SAmax + token, amax)
        else:
            values, exponent = _mxfp8_block(tl.reshape(x, (XPAD // 32, 32)))
            v = tl.arange(0, XPAD)
            s = tl.arange(0, XPAD // 32)
            tl.store(SVal + row * H + v, tl.reshape(values, (XPAD,)), v < H)
            tl.store(SSca + row * (H // 32) + s, exponent, s < H // 32)


@triton.jit(do_not_specialize=["nrows"])
def _place_kernel(EIds, RawIds, LpAll, Present, SVal, SSca, SAmax,
                  BoundsA, Src2DstA, GammasA, RowsA, TilesA, QValA, QScaA, QRowA, WAmaxA, WDenA, MC_A, NL_A,
                  BoundsC, Src2DstC, GammasC, RowsC, TilesC, QValC, QScaC, QRowC, WAmaxC, WDenC, MC_C, NL_C,
                  GamB, band_lo, band_hi, T, route_scale, nrows,
                  H: tl.constexpr, E_POW2: tl.constexpr, TOPK: tl.constexpr, LP2: tl.constexpr, TILE: tl.constexpr,
                  NV: tl.constexpr, HEAD: tl.constexpr, TAIL: tl.constexpr, DROP: tl.constexpr = False,
                  ROWLOOP: tl.constexpr = True):
    token = tl.program_id(0)
    part = tl.program_id(1)               # 0: the hot part, 1: the tail part
    kind = tl.program_id(2)               # 0: weights; 1 + i: rows, slots [i * nrows, (i + 1) * nrows)
    tail = part == 1
    Bounds = tl.where(tail, BoundsC, BoundsA)
    lo = tl.load(Bounds)
    hi = tl.load(Bounds + 1)
    slots = token * TOPK + tl.arange(0, TOPK)
    den = 1.0
    if NV:
        # per-layer state the row programs need after the wait: the denominator now, the weights' amax into L2
        den = tl.load(tl.where(tail, WDenC, WDenA))
        _prefetch_floats(tl.where(tail, WAmaxC, WAmaxA), tl.where(tail, NL_C, NL_A), LP2)
    tl.extra.cuda.gdc_wait()
    mine = tl.load(EIds + slots, cache_modifier=".cg")
    weights = tl.zeros((TOPK,), tl.float32)
    if kind == 0:
        lp = tl.load(LpAll + token * E_POW2 + tl.load(RawIds + slots, cache_modifier=".cg"), cache_modifier=".cg")
        weights = tl.reshape(_routing_weights(tl.reshape(lp, (1, TOPK)), route_scale, TOPK), (TOPK,))
        if DROP:
            kept = tl.where(mine >= 0, weights, 0.0)        # (a padding token keeps nothing; none of it is stored)
            weights = kept * (route_scale / _sum8_lanes(kept))
        if part == 0:
            tl.store(GamB + slots, tl.where(_local(mine, band_lo, band_hi) >= 0, weights, 0.0))
    # The token's place in the part, worked out by every program itself: one row of N columns per slot, summed once.
    # Column j holds the j-th (token, slot) of the call (which other picks are this expert's, which are of experts
    # below it) and the j-th word of the part's presence bytes (4 experts per word, a byte 1 where the expert has
    # rows: the popcount below the slot's expert counts the tiles before its tile).  The four counts share one sum
    # (5, 6, 9 and 9 bits: at most 31 earlier tokens, 32 tokens, 256 rows, 256 tiles).
    e = _local(mine, lo, hi)
    N: tl.constexpr = max(TILE * TOPK, LP2 // 4)
    j = tl.arange(0, N)[None, :]
    others = _local(tl.load(EIds + j, j < T * TOPK, other=-1, cache_modifier=".cg"), lo, hi)
    words = tl.load((Present + part * LP2).to(tl.pointer_type(tl.int32), bitcast=True) + j, j < LP2 // 4, other=0,
                    cache_modifier=".cg")
    ee = e[:, None]
    same = (others == ee) & (ee >= 0)
    tiles_before = tldevice.popc(tl.where(j < (ee >> 2), words,
                                          tl.where(j == (ee >> 2), words & ((1 << ((ee & 3) * 8)) - 1), 0)))
    counts = tl.sum(same.to(tl.int32) * tl.where(j // TOPK < token, 33, 32) +
                    ((others >= 0) & (others < ee)).to(tl.int32) * 2048 + tiles_before * 1048576, 1)
    rank = counts & 31                                      # earlier tokens with this expert
    count = (counts >> 5) & 63                              # all tokens with it
    before = (counts >> 11) & 511                           # routed rows of the experts below it
    tile = counts >> 20                                     # non-empty experts below it
    dst = tl.where(e >= 0, tile * TILE + rank, -1)
    if kind == 0:
        tl.store(tl.where(tail, GammasC, GammasA) + dst, weights, dst >= 0)
    else:
        Src2Dst = tl.where(tail, Src2DstC, Src2DstA)
        Tiles = tl.where(tail, TilesC, TilesA)
        MC = tl.where(tail, MC_C, MC_A)
        QVal = tl.where(tail, QValC, QValA)
        QSca = tl.where(tail, QScaC, QScaA)
        tl.store(Src2Dst + slots, dst)
        tl.store(tl.where(tail, RowsC, RowsA) + before + rank, dst, dst >= 0)
        first = (rank == 0) & (e >= 0)
        tl.store(Tiles + tile, e, first)
        tl.store(Tiles + MC + tile, tile * TILE + count, first)
        if token == 0:
            # the part's totals: tiles, padded rows, routed rows (loaded again: these few programs alone need them)
            k = tl.arange(0, N)
            num_tiles = tl.sum(tldevice.popc(tl.load((Present + part * LP2).to(tl.pointer_type(tl.int32), bitcast=True) + k,
                                                     k < LP2 // 4, other=0, cache_modifier=".cg")), 0)
            routed = tl.sum((_local(tl.load(EIds + k, k < T * TOPK, other=-1, cache_modifier=".cg"), lo, hi) >= 0)
                            .to(tl.int32), 0)
            tl.store(Tiles + 2 * MC, num_tiles)
            tl.store(Tiles + 2 * MC + 1, num_tiles * TILE)
            tl.store(Tiles + 2 * MC + 2, routed)
        # the staged row (select's quant program) into the token's layout rows
        PACK: tl.constexpr = 2 if NV else 1
        GROUP: tl.constexpr = 16 if NV else 32
        base = token.to(tl.int64)
        hv = tl.load(SVal + base * (H // PACK) + tl.arange(0, HEAD // PACK), cache_modifier=".cg")
        hs = tl.load(SSca + base * (H // GROUP) + tl.arange(0, HEAD // GROUP), cache_modifier=".cg")
        tv = hv
        ts = hs
        if TAIL > 0:
            tv = tl.load(SVal + base * (H // PACK) + HEAD // PACK + tl.arange(0, TAIL // PACK), cache_modifier=".cg")
            ts = tl.load(SSca + base * (H // GROUP) + HEAD // GROUP + tl.arange(0, TAIL // GROUP), cache_modifier=".cg")
        amax = 0.0
        scale = tl.zeros((TOPK,), tl.float32)
        if NV:
            # ops/moe.py _row_scales with the denominator loaded before the wait
            amax = tl.load(SAmax + token, cache_modifier=".cg")
            w_amax = tl.load(tl.where(tail, WAmaxC, WAmaxA) + e, e >= 0, other=0.0)
            scale = (amax * w_amax) * tldevice.rcp_rn(1536.0 * den)
        QRow = None
        if NV:
            QRow = tl.where(tail, QRowC, QRowA)
        if ROWLOOP:
            if NV:
                tl.store(QRow + dst, scale, dst >= 0)
            ar = tl.arange(0, TOPK)
            for r in range((kind - 1) * nrows, kind * nrows):
                row = tl.max(tl.where(ar == r, dst, -1), 0).to(tl.int64)       # this pass's slot
                if row >= 0:
                    if NV:
                        _store_block(QVal, QSca, row, 0, hv, hs, H, HEAD, TILE)
                        if TAIL > 0:
                            _store_block(QVal, QSca, row, HEAD, tv, ts, H, TAIL, TILE)
                    else:
                        _store_mxfp8_block(QVal, QSca, row, 0, hv, hs, H, HEAD, TILE)
                        if TAIL > 0:
                            _store_mxfp8_block(QVal, QSca, row, HEAD, tv, ts, H, TAIL, TILE)
        else:
            _store_x(QVal, QSca, QRow, (hv, hs, tv, ts, amax), dst, scale, H, NV, HEAD, TAIL, TILE, True)


def _empty(shape, dtype, device):
    """every output and scratch tensor comes from here (the tests substitute zero- or poison-filled ones)"""
    return torch.empty(shape, dtype=dtype, device=device)


def _outputs(tokens, topk, plan, nvfp4, hidden, device):
    """route()'s outputs for one part: (src2dst, gammas, routed, tiles), (quantized rows, block scales, row scales)"""
    n, rows = tokens * topk, plan.rows
    routing = (_empty(n, torch.int32, device), _empty(rows, torch.float32, device), _empty(n, torch.int32, device),
               _empty(2 * plan.max_ctas + 3, torch.int32, device))
    if nvfp4:
        quantized = (_empty((rows, hidden // 2), torch.uint8, device),
                     _empty((rows, hidden // 16), torch.float8_e4m3fn, device), _empty(rows, torch.float32, device))
    else:
        quantized = (_empty((rows, hidden), torch.float8_e4m3fn, device),
                     _empty((rows, hidden // 32), torch.uint8, device), None)
    return routing, quantized


def route4(x, gate, hot, tail, band, is_padding, write_x=True):
    """x [T, H] bf16, T <= MAX_TOKENS; hot / tail: split.py parts; band: band.py LayerBand (positions [band.H, band.H +
    band.W)).  Writes the band slot (the rows only with write_x) and returns each GPU part's (routing, quantized, plan)
    for its compute(), as route3."""
    tokens, hidden = x.shape
    assert tokens <= MAX_TOKENS and x.is_contiguous() and gate.weight.is_contiguous()
    assert is_padding is None or (is_padding.shape == (tokens,) and is_padding.dtype == torch.bool)
    experts, topk = gate.weight.shape[0], gate.topk
    plan_a, plan_c = hot.plan(tokens), tail.plan(tokens)
    if plan_a.tile < tokens:      # one tile per expert: the token tile must hold every token
        plan_a = expert_plan(tokens, topk, hot.n_pad, hot.nvfp4, hot.shapes, 32)
    if plan_c.tile < tokens:
        plan_c = expert_plan(tokens, topk, tail.n_pad, tail.nvfp4, tail.shapes, 32)
    assert plan_a.tile == plan_c.tile >= tokens and hot.nvfp4 == tail.nvfp4
    assert topk == 8 and experts <= 65535, "the two-level top-k and the DROP sum are written for 8 picks"
    dev, nv = x.device, hot.nvfp4
    ra, qa = _outputs(tokens, topk, plan_a, nv, hidden, dev)
    rc, qc = _outputs(tokens, topk, plan_c, nv, hidden, dev)
    head = 1 << (hidden.bit_length() - 1)
    groups, block_n = triton.cdiv(hidden, 1024), 32
    e_pow2 = triton.next_power_of_2(experts)
    lp2 = triton.next_power_of_2(max(hot.counts.numel(), tail.counts.numel(), 64))
    xpad = max(triton.next_power_of_2(hidden), 16 * 32 * SELECT_WARPS)
    # scratch of this call (nothing outlives it): the K-group partials, the tokens' ids (effective / as selected), the
    # log-sigmoids, one presence byte per local expert of each part, the staged quantized rows
    partials = _empty((groups, tokens, experts), torch.float32, dev)
    ids = _empty((2, tokens * topk), torch.int32, dev)
    cand = _empty((tokens, 2 * (e_pow2 // 32) * topk), torch.int32, dev)
    lp_all = _empty((tokens, e_pow2), torch.float32, dev)
    present = _empty(2 * lp2, torch.uint8, dev)
    s_val = _empty((tokens, qa[0].shape[1]), qa[0].dtype, dev)
    s_sca = _empty((tokens, qa[1].shape[1]), qa[1].dtype, dev)
    s_amax = _empty(tokens, torch.float32, dev) if nv else None
    routers = triton.cdiv(experts, block_n) * groups
    drop = TOPK_TAU > 0
    _gemv_kernel[(routers + 1 + (tokens if write_x else 0),)](
        x, gate.weight, partials, band.x_g, present, tokens, 8,
        H=hidden, E=experts, GROUPS=groups, BM=16 if tokens <= 16 else 32, BN=block_n, XBLOCK=512, NPRESENT=2 * lp2,
        KLOOP=KLOOP, num_warps=4, num_stages=4, enable_fp_fusion=False, launch_pdl=True)
    _select_kernel[(tokens, 3)](
        x, partials, gate.bias, is_padding, hot.expert_bounds, tail.expert_bounds, ids[0], ids[1], cand, lp_all,
        present, s_val, s_sca, s_amax, band.ids_g, band.H, band.H + band.W, tokens, topk,
        H=hidden, E=experts, E_POW2=e_pow2, GROUPS=groups, TOPK=topk, LP2=lp2, NV=nv, XPAD=xpad,
        DROP=drop, TAU=TOPK_TAU, KMIN=TOPK_MIN,
        num_warps=SELECT_WARPS, enable_fp_fusion=False, launch_pdl=True)
    split = ROWSPLIT if ROWLOOP else 1
    assert topk % split == 0
    _place_kernel[(tokens, 2, 1 + split)](
        ids[0], ids[1], lp_all, present, s_val, s_sca, s_amax,
        hot.expert_bounds, *ra, *qa, *hot.scales("w13"), plan_a.max_ctas, hot.counts.numel(),
        tail.expert_bounds, *rc, *qc, *tail.scales("w13"), plan_c.max_ctas, tail.counts.numel(),
        band.gam_g, band.H, band.H + band.W, tokens, gate.route_scale, topk // split,
        H=hidden, E_POW2=e_pow2, TOPK=topk, LP2=lp2, TILE=plan_a.tile, NV=nv, HEAD=head, TAIL=hidden - head,
        DROP=drop, ROWLOOP=ROWLOOP,
        num_warps=PLACE_WARPS, enable_fp_fusion=False, launch_pdl=True)
    return (ra, qa, plan_a), (rc, qc, plan_c)
