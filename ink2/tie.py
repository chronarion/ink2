"""INK2_TIE=ckpt (default): equal selection keys go to the lower checkpoint expert id, as in the image without ink2.

The router picks a row's 8 experts by fl32(sigmoid(logit) + bias); the image's kernels break exact ties by the lower
expert index. ink2 orders each layer's experts by its placement (and the promotion keeps moving them), so that index
is a position, and a tie's winner (between the 8th and the 9th key: which expert computes; among the 8: the order
in which their rows are summed) depended on where the experts lay. Measured (12-01, gb300, torch's keys of a cold
513K-token prompt, 24.6 M rows x layers): about 10 ties between the 8th and the 9th key and 135 among the 8; an
8,500-token prompt has 0.2 and 2. Rows without a tie are not touched: the key's value bits are the same and still
decide first.

The checkpoint ids of a layer's positions lie behind its gate bias (one buffer: [E] fp32 bias, [E] int32 ids), so
every kernel that gets the bias pointer finds them, and a swap moves bias and id together (ink2/follow.py). The
image's two key functions are replaced before any kernel is compiled:
  key = (bits of sigmoid + bias) << 32 | (E - checkpoint id) << 16 | (E - position)
(the image: bits << 16 | (E - position)); the kernels still take the position from the low 16 bits. mega/route5.cu
builds the same key. INK2_TIE=position: 1.5's rule."""
import os
import sys

import torch

ENABLE = os.environ.get("INK2_TIE", "ckpt") == "ckpt"
_LOG = lambda m: sys.stderr.write(f"INK2_TIE {m}\n")


def attach(moe, perm):
    """moe.gate.bias becomes the first half of a buffer whose second half holds the positions' checkpoint ids"""
    bias = moe.gate.bias
    E = bias.numel()
    buf = torch.zeros(2 * E, dtype=torch.float32, device=bias.device)
    buf[E:].view(torch.int32).copy_(perm.to(torch.int32))
    bias.data = buf[:E]
    moe.register_buffer("_tie_buf", buf, persistent=False)
    moe.register_buffer("_tie_ids", buf[E:].view(torch.int32), persistent=False)


def check(moe, perm):
    """first forward: the bias still lies in front of its ids, and they are the placement's"""
    if not ENABLE:
        return
    b, buf = moe.gate.bias, moe._tie_buf
    E = b.numel()
    if b.data_ptr() != buf.data_ptr() or b.device != buf.device:
        raise RuntimeError("INK2_TIE=ckpt: the gate bias was moved away from its checkpoint ids")
    if not torch.equal(moe._tie_ids.cpu(), perm.to(torch.int32)):
        raise RuntimeError("INK2_TIE=ckpt: the checkpoint ids behind the gate bias are not the placement's")


def install():
    if not ENABLE:
        return
    from vllm.models.inkling2.ops import moe as M
    from vllm.triton_utils import tl, tldevice, triton

    @triton.jit
    def _load_bias(Bias, E: tl.constexpr, E_POW2: tl.constexpr):
        """[1, E_POW2] uint64: the selection bias's bits in the high word, the position's checkpoint id (stored
        behind the bias) in the low word; padding 0"""
        offs = tl.arange(0, E_POW2)[None, :]
        b = tl.load(Bias + offs, offs < E, other=0.0).to(tl.uint32, bitcast=True)
        c = tl.load(Bias + E + offs, offs < E, other=0.0).to(tl.uint32, bitcast=True)
        return (b.to(tl.uint64) << 32) | c.to(tl.uint64)

    @triton.jit
    def _selection_keys(logits, bias, experts, E: tl.constexpr):
        """The image's keys with the checkpoint id between the value and the position: equal values prefer the
        lower checkpoint id; `bias` is this module's _load_bias"""
        sigmoid = tl.div_rn(1.0, 1.0 + tldevice.exp(-logits))
        selection = sigmoid + (bias >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
        bits = selection.to(tl.uint32, bitcast=True)
        bits = bits ^ tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
        ckpt = E - (bias & 0xFFFF)
        keys = (bits.to(tl.uint64) << 32) | (ckpt << 16) | (E - experts).to(tl.uint64)
        return tl.where(experts < E, keys, 0)

    M._load_bias, M._selection_keys = _load_bias, _selection_keys
    from ink2 import route3
    route3._load_bias = _load_bias
    _LOG("equal selection keys go to the lower checkpoint id (INK2_TIE=position: to the lower position, as 1.5)")
