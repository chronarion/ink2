"""One routing launch for an RTX-band call of up to 32 tokens (decode): vLLM's fused route kernel (ops/moe.py,
_fused_route_kernel) extended to place every token into BOTH GPU parts (the hot part in GPU memory and the tail in Grace
memory) and to write the RTX band's hand-off slot (the bf16 row, local band ids and routing weights). The router GEMV and
the top-k run once per layer instead of three times (three cooperative route launches cost ~15 + 40 + 17 us at one row,
torch-profiler trace 2026-11-14). The layouts, gammas and quantized rows are those of separate route() calls (the same
helpers, the same top-k), so the experts' outputs are unchanged.

Programs [0, ROUTERS) compute the router K-group partials in row tiles of 16 tokens, 32 above 16 (vLLM's fused kernel
covers one 16-row tile; row tiles up to 64 keep tl.dot's mma.sync sequence, so the logits are the same; checked against
route() at 17-32 tokens). Then three programs per token run side by side on ONE code path, their part's pointers selected
at run time: the hot part, the tail part (each: quantize the row, wait for the routers, top-k, place, store the rows) and
the band slot (the bf16 row, then the band picks and weights). In the server every launch finds its code cold (about a
hundred other kernels run between two layers' routing): code reached late in a long kernel ran 3-4x slower than the same
code near its start (bench with 256 MB of other reads between launches), so one shared path for the three roles beats
three inlined copies, and none of the roles waits for another. Each part keeps its own token masks and counter; the
routers report to the hot part's counters and the last token program past their wait resets that counter (the tail
part's router slot counts them). Per-layer state that does not come from the previous kernel (bias, bounds, the
weights' amax, padding) loads before griddepcontrol.wait. Above 16 tokens both parts use a token tile of 32 (one tile per
expert must hold every token).

BAND4 (the exact band of the standard profile, ink2/band4.py): the band role stores the row's QUANTIZED form into the
slot, through the _store_x call the two GPU parts use (every role quantizes the row anyway), in place of the bf16 row:
one slot row per token, block scales in the parts' R8c4 layout over the tokens, and for NVFP4 the row amax where a part
stores a row's output scale. The parts may be MXFP8 (layers 40-47 of the official checkpoint)."""
import torch

from vllm.models.inkling2.ops.linear import _k_group_tile, _prefetch_k_group_tile
from vllm.models.inkling2.ops.moe import (FUSED_ROUTING_MAX_TOKENS, _ROUTERS_DONE, _TOKENS_DONE, _key_values,
                                          _load_bias, _local_experts, _log_sigmoid, _quantize_x,
                                          _routing_weights, _spin_until, _store_x, _top_keys)
from vllm.models.inkling2.ops.trtllm_bmm import expert_plan
from vllm.triton_utils import tl, tldevice, triton

MAX_TOKENS = 2 * FUSED_ROUTING_MAX_TOKENS     # 32: router row tiles of 32 (BM), token masks of 32 bits
# vLLM's fused route covers 16 rows: its router programs compute one 16-row tile (BM 16). Up to 32 tokens here, with
# BM 32 (row tiles up to 64 keep tl.dot's mma.sync sequence, so the logits are the same) and a token tile of at least T.
_EXIT = tl.constexpr(0)        # in the tail part's counters: token programs past the routers' wait


@triton.jit
def _row_scales_pre(amax, wam, den, local, lanes, NVFP4: tl.constexpr):
    """_row_scales with the weight amax vector ``wam`` [LP2] and denominator ``den`` loaded beforehand"""
    if NVFP4:
        w_amax = tl.sum(tl.where(lanes[None, :] == local[:, None], wam[None, :], 0.0), 1)
        rcp_denominator = tldevice.rcp_rn(1536.0 * den)
        return (amax * w_amax) * rcp_denominator
    return tl.zeros(local.shape, tl.float32)


@triton.jit
def _passed(Counters, ExitCounter, n):
    """one more token program is past the routers' wait; the last one resets the routers' counter and this one"""
    if tl.atomic_add(ExitCounter, 1, sem="relaxed") == n - 1:
        tl.store(Counters + _ROUTERS_DONE, 0)
        tl.store(ExitCounter, 0)


@triton.jit
def _place_token_rt(masks, mine, local, weights, Src2Dst, Gammas, Rows, Tiles, token, TOPK: tl.constexpr,
                    TILE: tl.constexpr, MAX_CTAS):
    """vLLM's _place_token (ops/moe.py) with the number of launched tiles a runtime value"""
    experts = tl.arange(0, masks.shape[0])
    sizes = tldevice.popc(masks)
    below = experts[None, :] < local[:, None]
    tile = tl.sum((below & (masks[None, :] != 0)).to(tl.int32), 1)
    rank = tldevice.popc(mine & ((1 << token) - 1))
    count = tldevice.popc(mine)
    dst = tl.where(local >= 0, tile * TILE + rank, -1)
    slots = token * TOPK + tl.arange(0, TOPK)
    tl.store(Src2Dst + slots, dst)
    tl.store(Gammas + dst, weights, dst >= 0)
    tl.store(Rows + tl.sum(tl.where(below, sizes[None, :], 0), 1) + rank, dst, dst >= 0)
    expert_first = (rank == 0) & (local >= 0)
    tl.store(Tiles + tile, local, expert_first)
    tl.store(Tiles + MAX_CTAS + tile, tile * TILE + count, expert_first)
    if token == 0:
        num_tiles = tl.sum((masks != 0).to(tl.int32), 0)
        tl.store(Tiles + 2 * MAX_CTAS, num_tiles)
        tl.store(Tiles + 2 * MAX_CTAS + 1, num_tiles * TILE)
        tl.store(Tiles + 2 * MAX_CTAS + 2, tl.sum(sizes, 0))
    return dst

@triton.jit
def _route3_kernel(X, GateWeight, Bias, Partials, Padding,
                   BoundsA, MasksA, Src2DstA, GammasA, RowsA, TilesA, QValA, QScaA, QRowA, WAmaxA, WDenA, CountersA, NL_A,
                   MC_A,
                   BoundsC, MasksC, Src2DstC, GammasC, RowsC, TilesC, QValC, QScaC, QRowC, WAmaxC, WDenC, CountersC, NL_C,
                   MC_C,
                   XB, IdsB, GamB, QValB, QScaB, QRowB, AccB, band_lo, band_hi, T, route_scale,
                   H: tl.constexpr, E: tl.constexpr, E_POW2: tl.constexpr, GROUPS: tl.constexpr, TOPK: tl.constexpr,
                   LP2: tl.constexpr, TILE: tl.constexpr, NV: tl.constexpr, HEAD: tl.constexpr, TAIL: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, XBLOCK: tl.constexpr,
                   WRITE_X: tl.constexpr = True, BAND4: tl.constexpr = False):
    pid = tl.program_id(0)
    N_TILES: tl.constexpr = (E + BN - 1) // BN
    ROUTERS: tl.constexpr = N_TILES * GROUPS
    if pid < ROUTERS:
        _prefetch_k_group_tile(GateWeight, E, H, BN, pid % N_TILES, pid // N_TILES)
        tl.extra.cuda.gdc_wait()
        _k_group_tile(X, GateWeight, Partials, T, E, H, BM, BN, True, pid % N_TILES, 0, pid // N_TILES)
        tl.debug_barrier()
        tl.atomic_add(CountersA + _ROUTERS_DONE, 1, sem="release")
    else:
        # three programs per token, one code path: role 0 the hot part, 1 the tail part, 2 the band slot (it takes the
        # hot part's pointers and writes none of them)
        q = pid - ROUTERS
        role = q // T
        token = q - role * T
        tokens = tl.full((1,), token, tl.int64)
        tail = role == 1
        band = role == 2
        Bounds = tl.where(tail, BoundsC, BoundsA)
        Masks = tl.where(tail, MasksC, MasksA)
        Src2Dst = tl.where(tail, Src2DstC, Src2DstA)
        Gammas = tl.where(tail, GammasC, GammasA)
        Rows = tl.where(tail, RowsC, RowsA)
        Tiles = tl.where(tail, TilesC, TilesA)
        QVal = tl.where(tail, QValC, QValA)
        QSca = tl.where(tail, QScaC, QScaA)
        QRow = None                              # (MXFP8 rows have no output scale)
        if NV:
            QRow = tl.where(tail, QRowC, QRowA)
        if BAND4:                                # the band role stores its row like a part: into the slot
            QVal = tl.where(band, QValB, QVal)
            QSca = tl.where(band, QScaB, QSca)
            if NV:
                QRow = tl.where(band, QRowB, QRow)
        CountersP = tl.where(tail, CountersC, CountersA)
        NL = tl.where(tail, NL_C, NL_A)
        MC = tl.where(tail, MC_C, MC_A)
        lanes = tl.arange(0, LP2)
        bias = _load_bias(Bias, E, E_POW2)
        padding = None
        if Padding is not None:
            padding = tl.load(Padding + tokens)
        part_lo = tl.load(Bounds)                 # the part's own positions (the band role: the hot part's)
        part_hi = tl.load(Bounds + 1)
        lo = tl.where(band, band_lo, part_lo)
        hi = tl.where(band, band_hi, part_hi)
        wam = tl.zeros((LP2,), tl.float32)
        den = 1.0
        if NV:
            WAmax = tl.where(tail, WAmaxC, WAmaxA)
            # one entry per expert of the part, not per padded lane: the tail's amax is a view that ends where the
            # Grace part's tensor ends, and loading NL entries read up to 63 floats past it (harmless while something
            # is mapped behind that tensor, an illegal access when it is the last thing in its block of GPU memory)
            wam = tl.load(WAmax + lanes, lanes < part_hi - part_lo, other=0.0)
            den = tl.load(tl.where(tail, WDenC, WDenA))
        tl.extra.cuda.gdc_wait()
        if band and WRITE_X:                    # (the early band copied the rows to the slot already)
            row = token.to(tl.int64) * H
            for c0 in tl.range(0, H, XBLOCK):
                cols = c0 + tl.arange(0, XBLOCK)
                m = cols < H
                tl.store(XB + row + cols, tl.load(X + row + cols, m), m)
        qx = _quantize_x(X, token.to(tl.int64), H, NV, HEAD, TAIL)
        _spin_until(CountersA + _ROUTERS_DONE, ROUTERS)
        _passed(CountersA, CountersC + _EXIT, 3 * T)
        logits, keys, top = _top_keys(Partials, bias, tokens, T, E, E_POW2, GROUPS, TOPK)
        ids = E - (top & 0xFFFF).to(tl.int32)
        local = tl.reshape(_local_experts(ids, lo, hi, padding), (TOPK,))
        log_probs = _log_sigmoid(_key_values(logits, keys, top))
        weights = tl.reshape(_routing_weights(log_probs, route_scale, TOPK), (TOPK,))
        if T > 1:
            if role < 2:
                tl.atomic_or(Masks + local, 1 << token, local >= 0, sem="relaxed")
                tl.debug_barrier()
                tl.atomic_add(CountersP + _TOKENS_DONE, 1, sem="release")
        if BAND4:
            # the same steps with one _store_x for the three roles (one copy of its code, as the two parts share one)
            if band:
                slots = token * TOPK + tl.arange(0, TOPK)
                tl.store(IdsB + slots, local)
                tl.store(GamB + slots, tl.where(local >= 0, weights, 0.0))
                if AccB is not None:      # rows the band serves, by position (the promotion's evidence, follow.py)
                    tl.atomic_add(AccB + band_lo + local, 1, mask=local >= 0, sem="relaxed")
                # one destination row, the token's own row of the slot; its "output scale" is the row amax (the RTX
                # multiplies it with each pick's weight amax)
                dst = tl.where(tl.arange(0, TOPK) == 0, token, -1)
                scales = tl.zeros((TOPK,), tl.float32) + qx[4]
                last = T < 0
            else:
                if T > 1:
                    _spin_until(CountersP + _TOKENS_DONE, T)
                    masks = tl.load(Masks + lanes, lanes < NL, other=0, cache_modifier=".cg")
                    mine = tl.load(Masks + local, local >= 0, other=0, cache_modifier=".cg")
                else:
                    masks = tl.max((lanes[:, None] == local[None, :]).to(tl.int32), 1)
                    mine = (local >= 0).to(tl.int32)
                dst = _place_token_rt(masks, mine, local, weights, Src2Dst, Gammas, Rows, Tiles, token, TOPK, TILE, MC)
                last = T == 1
                if T > 1:
                    tl.debug_barrier()
                    last = tl.atomic_add(CountersP + _TOKENS_DONE, 1, sem="relaxed") == 2 * T - 1
                scales = _row_scales_pre(qx[4], wam, den, local, lanes, NV)
            _store_x(QVal, QSca, QRow, qx, dst, scales, H, NV, HEAD, TAIL, TILE, True)
            if last:
                if T > 1:
                    tl.store(Masks + lanes, 0, lanes < NL)
                tl.store(CountersP + _TOKENS_DONE, 0)
        elif band:
            slots = token * TOPK + tl.arange(0, TOPK)
            tl.store(IdsB + slots, local)
            tl.store(GamB + slots, tl.where(local >= 0, weights, 0.0))
        else:
            if T > 1:
                _spin_until(CountersP + _TOKENS_DONE, T)
                masks = tl.load(Masks + lanes, lanes < NL, other=0, cache_modifier=".cg")
                mine = tl.load(Masks + local, local >= 0, other=0, cache_modifier=".cg")
            else:
                masks = tl.max((lanes[:, None] == local[None, :]).to(tl.int32), 1)
                mine = (local >= 0).to(tl.int32)
            dst = _place_token_rt(masks, mine, local, weights, Src2Dst, Gammas, Rows, Tiles, token, TOPK, TILE, MC)
            last = T == 1
            if T > 1:
                tl.debug_barrier()
                last = tl.atomic_add(CountersP + _TOKENS_DONE, 1, sem="relaxed") == 2 * T - 1
            _store_x(QVal, QSca, QRow, qx, dst, _row_scales_pre(qx[4], wam, den, local, lanes, NV), H, NV, HEAD, TAIL,
                     TILE, True)
            if last:
                if T > 1:
                    tl.store(Masks + lanes, 0, lanes < NL)
                tl.store(CountersP + _TOKENS_DONE, 0)


# The exact band's instance of the kernel: the same code, compiled once per graph size class instead of once per layer
# shape. Triton specializes a kernel on integer arguments that are 1 or multiples of 16; the expert counts, tile counts
# and band bounds differ from layer to layer in exactly that, which gave 35 compiled variants for one placement where
# the token count and the tile sizes need about 10. Every variant is code loaded into GPU memory, beside the KV cache.
_route3_exact = triton.jit(do_not_specialize=["NL_A", "MC_A", "NL_C", "MC_C", "band_lo", "band_hi"])(
    getattr(_route3_kernel, "fn", _route3_kernel))


def _outputs(tokens, topk, plan, nvfp4, hidden, device):
    """route()'s outputs for one part: (src2dst, gammas, routed, tiles), (quantized rows, block scales, row scales)"""
    n, rows = tokens * topk, plan.rows
    routing = (torch.empty(n, dtype=torch.int32, device=device), torch.empty(rows, dtype=torch.float32, device=device),
               torch.empty(n, dtype=torch.int32, device=device),
               torch.empty(2 * plan.max_ctas + 3, dtype=torch.int32, device=device))
    if nvfp4:
        quantized = (torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device),
                     torch.empty((rows, hidden // 16), dtype=torch.float8_e4m3fn, device=device),
                     torch.empty(rows, dtype=torch.float32, device=device))
    else:
        quantized = (torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device),
                     torch.empty((rows, hidden // 32), dtype=torch.uint8, device=device), None)
    return routing, quantized


def route3(x, gate, hot, tail, band, is_padding, write_x=True, count=None):
    """x [T, H] bf16, T <= MAX_TOKENS; hot / tail: split.py parts; band: band.py LayerBand or band4.py LayerBand4
    (positions [band.H, band.H + band.W)). Writes the band slot and returns each GPU part's (routing, quantized, plan)
    for its compute(). count: int64 [E] by position, or None: the exact band's rows are counted there."""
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
    ra, qa = _outputs(tokens, topk, plan_a, hot.nvfp4, hidden, x.device)
    rc, qc = _outputs(tokens, topk, plan_c, tail.nvfp4, hidden, x.device)
    head = 1 << (hidden.bit_length() - 1)
    groups, block_n = triton.cdiv(hidden, 1024), 32
    partials = torch.empty((groups, tokens, experts), dtype=torch.float32, device=x.device)
    routers = triton.cdiv(experts, block_n) * groups
    nl_a, nl_c = hot.counts.numel(), tail.counts.numel()
    # the exact band's slot takes the quantized row (values, block scales, row amax) instead of the bf16 row
    b4 = getattr(band, "q_g", None) is not None
    assert not b4 or (band.nvfp4 == hot.nvfp4 and plan_a.tile < 128 and tokens <= band.max_tokens)
    assert count is None or (b4 and count.dtype == torch.int64 and count.is_contiguous())
    (_route3_exact if b4 else _route3_kernel)[(routers + 3 * tokens,)](
        x, gate.weight, gate.bias, partials, is_padding,
        hot.expert_bounds, hot.counts, *ra, *qa, *hot.scales("w13"), hot.counters, nl_a, plan_a.max_ctas,
        tail.expert_bounds, tail.counts, *rc, *qc, *tail.scales("w13"), tail.counters, nl_c, plan_c.max_ctas,
        None if b4 else band.x_g, band.ids_g, band.gam_g,
        band.q_g if b4 else None, band.s_g if b4 else None, band.a_g if b4 and hot.nvfp4 else None, count,
        band.H, band.H + band.W, tokens, gate.route_scale,
        H=hidden, E=experts, E_POW2=triton.next_power_of_2(experts), GROUPS=groups, TOPK=topk,
        LP2=triton.next_power_of_2(max(nl_a, nl_c)), TILE=plan_a.tile, NV=hot.nvfp4, HEAD=head, TAIL=hidden - head,
        BM=16 if tokens <= 16 else 32, BN=block_n, XBLOCK=512,
        WRITE_X=write_x and not b4, BAND4=b4,
        num_warps=4, num_stages=4, enable_fp_fusion=False, launch_cooperative_grid=True, launch_pdl=True)
    return (ra, qa, plan_a), (rc, qc, plan_c)
