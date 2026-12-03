"""The q clip, the r clip and the relative-logit rows of a prompt call in kernels of their own (ink2/attnsub.py
calls them; INK2_ATTN_PRO).

The image computes a token's sheared relative logits as tensor-core products [64 heads, 16] x [16, 256 columns], five
per token, each in a program of its own that clips the token's r again; the products go through tensor memory, which
every program of that kernel reserves, so a processor (SM) runs one of them at a time (ink2/kvtile.py has the same
story for the K / V programs). Here:

  - clip_qr: one small Triton kernel clips q and r for all rows of the call, once: the image's own _l2_clip (ops/norm.py)
    on the tensors of its qr_clip_rel_tokens ([64, 128] and [64, 16], the same layouts, hence the same sums). r is
    clipped in place, in the projection's output (nothing reads the projected r again), so the call allocates
    nothing for it;
  - rel_rows: one Gluon kernel per piece of rows. A program takes one token: its clipped r and the five 256-column
    windows of the projection table go straight into tensor-core operand registers, the products [64, 16] x [16, 256]
    come out in registers (mma.sync, no tensor memory: an SM runs many programs side by side), get the table's
    padding (-inf at negative distances and, in window layers, from the extent on), are rounded to bf16 and stored
    16 bytes at a time.

The products are 16-term sums in fp32 on the tensor cores; mma.sync and the image's tcgen05 instruction give the same
bits for them (the accumulator starts at zero here and the padding is added after, where the image starts the
accumulator at the padding: 0 or -inf, the same sum), so the rows are the image's bit for bit: tools/test_attn_pro.py
compares every value for window and full layers, clipped and unclipped r."""
import os

import torch

from vllm.models.inkling2.ops.norm import _l2_clip
from vllm.triton_utils import gl, gluon, tl, triton

_amp = gl.nvidia.ampere
# INK2_REL_WARPS (2): warps of a relative-logit program. INK2_REL_STORE (wide): the rows' store, `wide`: the rounded
# block moved into a row layout in registers, 16 bytes per store; `reg`: straight from the product's registers, 4
# bytes per store (the same bytes; wide stores pass through the memory system faster)
WARPS = int(os.environ.get("INK2_REL_WARPS", "2"))
STORE = os.environ.get("INK2_REL_STORE", "wide")
if STORE not in ("wide", "reg"):
    raise ValueError(f"INK2_REL_STORE is wide or reg, not {STORE!r}")


@triton.jit(do_not_specialize=["T", "stride_qo", "stride_ro"])
def _qr_clip_kernel(Q, R, QScale, RScale, Tau, QOut, ROut, T, stride_q, stride_r, stride_qo, stride_ro, q_threshold,
                    r_threshold, eps, H: tl.constexpr, D: tl.constexpr, D_REL: tl.constexpr, HAS_TAU: tl.constexpr,
                    BLOCK_H: tl.constexpr, DO_Q: tl.constexpr, DO_R: tl.constexpr):
    """one token per program: QOut[t] <- the image's clipped q ([H, D] bf16), ROut[t] <- its clipped r ([H, D_REL]).
    QOut may be Q itself and ROut R itself: a program reads its token's q and r before it writes them"""
    t = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, BLOCK_H)[:, None]
    h_mask = heads < H
    tau = tl.load(Tau + t) if HAS_TAU else 1.0
    if DO_Q:
        q_cols = tl.arange(0, D)[None, :]
        q = _l2_clip(Q + t * stride_q, QScale, heads, q_cols, h_mask, q_threshold, eps, tau, HAS_TAU)
        tl.store(QOut + t * stride_qo + heads * D + q_cols, q, h_mask)
    if DO_R:
        r_cols = tl.arange(0, D_REL)[None, :]
        r = _l2_clip(R + t * stride_r, RScale, heads, r_cols, h_mask, r_threshold, eps, tau, HAS_TAU)
        tl.store(ROut + t * stride_ro + heads * D_REL + r_cols, r, h_mask)


def reads_inside(r3, tokens):
    """a relative-logit program reads 64 head rows of D_REL values from its token's first (the 16 rows behind the
    token's H heads are never used): True if that stays inside r3's memory for its first `tokens` tokens, as it does
    for a slice of the projection's output (r lies before the gate's columns) and for a tensor with two spare rows"""
    if tokens <= 0:
        return True
    last = r3.storage_offset() + (tokens - 1) * r3.stride(0) + 64 * r3.shape[2]
    return last <= r3.untyped_storage().nbytes() // r3.element_size()


def clip_qr(q3, r3, q_scale, r_scale, tau, q_clip, rel_clip, q_out, r_out, eps=1e-6):
    """q3 [T, H, D] and r3 [T, H, D_REL] (row-strided projections) -> the image's clipped q in q_out ([T, H, D], any
    row stride; q3 itself clips q in place) and its clipped r in r_out ([T or more, H, D_REL], any row stride; r3
    itself clips r in place; a relative-logit program must be able to read it, see reads_inside; q_out or r_out None
    leaves that one out)"""
    T, H, D = q3.shape
    D_REL = r3.shape[2]
    assert q3.stride(2) == 1 and q3.stride(1) == D and r3.stride(2) == 1 and r3.stride(1) == D_REL
    assert q_scale.is_contiguous() and r_scale.is_contiguous()
    assert q_out is None or (q_out.shape == q3.shape and q_out.stride(1) == D and q_out.stride(2) == 1)
    assert r_out is None or (r_out.shape[0] >= T and r_out.shape[1:] == (H, D_REL) and r_out.stride(1) == D_REL
                             and r_out.stride(2) == 1)
    if T == 0 or (q_out is None and r_out is None):
        return
    _qr_clip_kernel[(T,)](
        q3, r3, q_scale, r_scale, tau if tau is not None else q_scale, q_out if q_out is not None else q3,
        r_out if r_out is not None else r3, T, q3.stride(0), r3.stride(0),
        q_out.stride(0) if q_out is not None else 0, r_out.stride(0) if r_out is not None else 0, q_clip, rel_clip, eps,
        H=H, D=D, D_REL=D_REL, HAS_TAU=tau is not None,
        BLOCK_H=max(triton.next_power_of_2(H), 16), DO_Q=q_out is not None, DO_R=r_out is not None, num_warps=4,
        enable_fp_fusion=False)


@gluon.jit
def _diag(SeqIdx, CuSeqlensQ, SeqLens, t, E: gl.constexpr):
    """the sheared column of token t's distance 0 (ops/norm.py qr_clip_rel_tokens)"""
    E_PAD: gl.constexpr = E + 256
    seq = gl.load(SeqIdx + t)
    q_start = gl.load(CuSeqlensQ + seq)
    q_len = gl.load(CuSeqlensQ + seq + 1) - q_start
    q_idx = t - q_start
    pos = gl.load(SeqLens + seq) - q_len + q_idx
    tile_end = gl.minimum((q_idx // 128 + 1) * 128, q_len)
    diag = pos + E_PAD - gl.cdiv(pos - q_idx + tile_end, 128) * 128
    return gl.minimum(gl.maximum(diag, E + 1), E_PAD - 1)


@gluon.jit(do_not_specialize=["row0", "stride_r"])
def _rel_rows_kernel(RClip, Tab, RelOut, SeqIdx, CuSeqlensQ, SeqLens, row0, stride_r, H: gl.constexpr,
                     D_REL: gl.constexpr, E: gl.constexpr, IS_LOCAL: gl.constexpr, WIDE: gl.constexpr):
    """program j: the sheared relative logits of token row0 + j -> RelOut[j] ([H, E + 256] bf16). RClip: the call's
    clipped r (stride_r values from token to token); Tab: the projection table transposed, [E + 512, D_REL]: row y
    holds the projection at distance
    E + 256 - y (zero out of range), so a token whose distance 0 lies in column `diag` takes its column c from row
    E + 256 - diag + c"""
    E_PAD: gl.constexpr = E + 256
    NB: gl.constexpr = 256
    NCH: gl.constexpr = E_PAD // NB
    NW: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[NW, 1], instr_shape=[16, 8])
    la: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    lb: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    bl: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [NW, 1], [1, 0])
    a_rows = gl.arange(0, 64, gl.SliceLayout(1, la))
    a_k = gl.arange(0, D_REL, gl.SliceLayout(0, la))
    b_k = gl.arange(0, D_REL, gl.SliceLayout(1, lb))
    b_n = gl.arange(0, NB, gl.SliceLayout(0, lb))
    rows = gl.arange(0, 64, gl.SliceLayout(1, mma))
    cols = gl.arange(0, NB, gl.SliceLayout(0, mma))
    row_ok = rows < H
    rows_b = gl.arange(0, 64, gl.SliceLayout(1, bl))
    cols_b = gl.arange(0, NB, gl.SliceLayout(0, bl))
    j = gl.program_id(0)
    t = row0 + j
    diag = _diag(SeqIdx, CuSeqlensQ, SeqLens, t, E)
    y0 = E_PAD - diag
    # r of the token's H heads and the 16 rows of values behind them (whatever lies there: their products are not
    # stored)
    a = gl.load(RClip + t.to(gl.int64) * stride_r + a_rows[:, None] * D_REL + a_k[None, :])
    base = RelOut + j.to(gl.int64) * (H * E_PAD)
    for c in gl.static_range(NCH):
        b = gl.load(Tab + (y0 + c * NB + b_n)[None, :] * D_REL + b_k[:, None])
        acc = _amp.mma_v2(a, b, gl.zeros([64, NB], gl.float32, mma))
        # the table's padding row from its definition; x + 0 as the image adds it where it is zero
        dist = diag - (c * NB + cols)
        bad = dist < 0
        if IS_LOCAL:
            bad = bad | (dist >= E)
        x = gl.where(bad[None, :], float("-inf"), acc + 0.0).to(gl.bfloat16)
        if WIDE:
            xb = gl.convert_layout(x, bl)
            gl.store(base + rows_b[:, None] * E_PAD + (c * NB + cols_b)[None, :], xb, mask=(rows_b < H)[:, None])
        else:
            gl.store(base + rows[:, None] * E_PAD + (c * NB + cols)[None, :], x, mask=row_ok[:, None])


def table(rel_proj_shifted):
    """the image's shifted projection table [8, d_rel + 1, W] (ops/sconv.py shift_rel_proj) -> its shift 0 without
    the padding row, transposed: [W, d_rel] bf16, row y = the projection at distance E + 256 - y (zero out of range)"""
    d_rel = rel_proj_shifted.shape[1] - 1
    return rel_proj_shifted[0, :d_rel].t().contiguous()


def rel_rows(r_clip, tab, seq_idx, cu_seqlens_q, seq_lens, rel, row0, n, is_local):
    """rel[:n] <- the sheared relative logits of token rows [row0, row0 + n) of the call, from its clipped r (clip_qr:
    [tokens, H, D_REL] with any row stride, readable as reads_inside says) and the layer's table (table()); seq_idx,
    cu_seqlens_q, seq_lens: the call's metadata, as the image's prologue takes them"""
    if n <= 0:
        return
    Tp, H, D_REL = r_clip.shape
    extent = tab.shape[0] - 512
    assert tab.shape[1] == D_REL == 16 and extent % 256 == 0 and tab.is_contiguous()
    assert r_clip.stride(1) == D_REL and r_clip.stride(2) == 1
    assert rel.shape[0] >= n and rel.shape[1:] == (H, extent + 256) and rel.is_contiguous()
    assert row0 >= 0 and row0 + n <= Tp and reads_inside(r_clip, row0 + n)
    _rel_rows_kernel[(n,)](r_clip, tab, rel, seq_idx, cu_seqlens_q, seq_lens, row0, r_clip.stride(0), H=H, D_REL=D_REL,
                           E=extent, IS_LOCAL=bool(is_local), WIDE=STORE == "wide", num_warps=WARPS)
