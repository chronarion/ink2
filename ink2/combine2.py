"""One combine over two parts' expert rows (GPU memory + Grace): the image's _combine_kernel with a second source.
Each token's TOPK slots are summed in fp32 in slot (selection) order, taking a slot's row from whichever part holds that
expert, and rounded once, so the output is independent of the placement. With a counter (Acc, int64 [E] by position)
the kernel also counts the rows routed to each expert: the expert of a layout row is the expert of its tile
(tiles[row // TILE]); part A holds positions [0, NA), part B [NA, E). One program per token counts (column block 0)."""
import os

import torch

from vllm.triton_utils import tl, triton

# INK2_PDL (default 1, ink2/pdl.py): the next kernel may launch as soon as this one starts (it still waits for its completion)
_PDL = os.environ.get("INK2_PDL", "1") == "1"


@triton.jit(do_not_specialize=["na"])
def _combine2_kernel(DownA, SrcA, TilesA, DownB, SrcB, TilesB, Out, Acc, Extra, Extra2,
                     H: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr,
                     TILE: tl.constexpr, NA: tl.constexpr, COUNT: tl.constexpr, EXTRA: tl.constexpr,
                     EXTRA2: tl.constexpr, TRIGGER: tl.constexpr, na=None):
    if TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for slot in tl.static_range(TOPK):
        ra = tl.load(SrcA + token * TOPK + slot).to(tl.int64)
        rb = tl.load(SrcB + token * TOPK + slot).to(tl.int64)
        in_a = ra >= 0
        in_b = (ra < 0) & (rb >= 0)
        a = tl.load(DownA + ra * H + cols, in_a, other=0).to(tl.float32)
        b = tl.load(DownB + rb * H + cols, in_b, other=0).to(tl.float32)
        acc += a + b
        if COUNT:
            # one program per token counts (column block 0); positions: part A holds [0, NA), part B [NA, E)
            first = block == 0
            ea = tl.load(TilesA + ra // TILE, in_a, other=0).to(tl.int64)
            eb = tl.load(TilesB + rb // TILE, in_b, other=0).to(tl.int64)
            tl.atomic_add(Acc + ea, 1, mask=first & in_a, sem="relaxed")
            if na is None:
                tl.atomic_add(Acc + NA + eb, 1, mask=first & in_b, sem="relaxed")
            else:       # part B's first position at run time: one compiled kernel for every layer (the exact band)
                tl.atomic_add(Acc + na + eb, 1, mask=first & in_b, sem="relaxed")
    if EXTRA:   # another tier's fp32 partial of this token (the RTX band), before the single rounding
        acc += tl.load(Extra + token * H + cols)
    if EXTRA2:  # a third tier's (the Grace cores' tail)
        acc += tl.load(Extra2 + token * H + cols)
    tl.store(Out + token * H + cols, acc)


def combine2(down_a, src_a, tiles_a, down_b, src_b, tiles_b, topk, out_dtype, tile, n_a, acc=None, extra=None,
             extra2=None, runtime_na=False):
    """acc: int64 [E] counter row of this layer (positions), or None; extra: fp32 [T, H] partial to add, or None;
    runtime_na: part B's first position n_a is passed at run time instead of compiled in (n_a differs in every layer
    with a band: compiled in, each layer is another kernel variant loaded into GPU memory)"""
    tokens = src_a.numel() // topk
    hidden = down_a.shape[1]
    out = torch.empty((tokens, hidden), dtype=out_dtype, device=down_a.device)
    block = 512
    assert hidden % block == 0 and down_b.shape[1] == hidden
    assert acc is None or (acc.dtype == torch.int64 and acc.is_contiguous())
    _combine2_kernel[(tokens, hidden // block)](
        down_a, src_a, tiles_a, down_b, src_b, tiles_b, out, acc, extra, extra2, hidden, topk, block, tile,
        0 if runtime_na else n_a, acc is not None, extra is not None, extra2 is not None, _PDL,
        n_a if (runtime_na and acc is not None) else None, num_warps=2, launch_pdl=True)
    return out
