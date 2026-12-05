"""INK2_DRAFT_W8=1 (ink2.sh's default whenever the profile drafts): the DSpark drafter reads int8 weights.

The drafter (vllm/models/inkling2/dspark.py) streams per drafting step its five layers' bf16 weights (qkv 8192 x
4608, o 4608 x 6144, gate_up 36864 x 4608, down 4608 x 18432, the context projection 2048 x 4608: 3.3 GB), the
shared bf16 LM head for the base logits (201024 x 4608, 1.85 GB) and the Markov head's folded projection (201024 x
256, 103 MB) once per sampled position. Here each of them is read as int8 with one scale per output row:

    y[m, n] = bf16( scale[n] * sum_k x[m, k] * q[n, k]  (+ bias[n]) ),   scale = amax(row) / 127, |q| <= 127

The activations stay bf16 and the sums fp32 (the MMA multiplies x by the exact quantized weight: int8 -> bf16 is
exact for every code); the only change against the bf16 drafter is the rounding of each weight to its row's grid
(at most scale / 2). Speculative decoding keeps the target's distribution exact whatever the drafter computes, so
this can change how many drafts are accepted, never what the model samples.

- the layers: after the drafter's load_weights each of the five projections of every layer gets an int8 copy and its
  bf16 storage is freed (1.54 GiB); dspark's `linear` is wrapped (as ink2/draft8.py does) so that a weight with an
  int8 copy takes the kernel below and every other weight the image's path;
- the base logits: attach_target builds an int8 copy of the LM head (+0.86 GiB; the target keeps its bf16 head and
  its own logits do not change) and compute_base_logits uses it. With INK2_DRAFT_TRIM the head multiplies only the
  rows of the positions a step samples (3 of 7 per request at 1 request, 1 of 7 at 2-16, see base_logits_used): the
  image computed all 7 and read the first few;
- the fold: the image folds the head into the Markov head's (vocab, 256) projection in fp64 from the bf16 head; that
  result gets an int8 copy (its bf16 copy freed) and the step's addmm(fold_bias, latent, fold_weight.T) becomes the
  kernel with the bias in its epilogue.
INK2_DRAFT_W8_HEAD=0 / INK2_DRAFT_W8_FOLD=0 keep the head's / the fold's bf16 products; INK2_DRAFT_W8_ONLY=<list>
converts only the listed weights (below). ink2.sh's defaults are the weights whose int8 product (the faster of the
two kernels below, as the tables pick it) beats the bf16 one at every row count the profile drafts at (GB300 sweep
12-05, second window): qkv, gate_up, down, the head copy and the fold for the profiles that draft at 1-16 requests
(8-128 rows), and o too for gb300 (1-4 requests, 8-32 rows; o loses only at 128 rows); kv_proj_ctx (a 9.4 MB weight)
keeps bf16 everywhere. Measured 12-05 against INK2_DRAFT_W8=0 on v1.13 (1.14's set: gate_up, head, fold, gb300 also
down, Triton kernel): rtx-fast decode steps +3.7 / +3.4 / +0.7 / +0.6% per second at 1 / 4 / 8 / 16 requests, gb300
+3.3 / +2.2% at 1 / 4. Against 1.14's set (rtx-fast, adjacent boots): qkv, gate_up, down, head, fold with the Gluon
kernel of the first sweep, KV cache 3,150,429 -> 3,180,117 tokens, decode steps +1.0 / +0.4 / +0.7 / +0.6% per
second at 1 / 4 / 8 / 16 requests; the table below is the second sweep's (the kernel's split-K fix), whose products
add up to 73 / 73 / 112 / 152 / 155 us less per draft step than 1.14's at 1 / 2 / 4 / 8 / 16 requests. Drafts
accepted per step by kind of text within noise in both pairs.

The kernel (_w8_kernel, Triton): one program per BN output rows, K share and BM rows (BM 8 to 128 by the call's
rows; masked loads of the rows past the call read nothing); the int8 tile is widened to bf16 in registers (the packed
fixed-point unpack `cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2`, one instruction per two codes, where the assembler
knows it; else 2^23 + 128 + code through byte permutes and one subtraction per code; under TRITON_INTERPRET a plain
conversion) and multiplied by the activations' tile with tl.dot in fp32, as x W^T or (SWAP) as W x^T, the weight's
rows as the MMA's rows. Narrow shapes split K over SPLIT programs: each writes its partial sums to a workspace, the
last program of a tile to arrive (an acq_rel counter) adds the SPLIT partials in the order 0 .. SPLIT-1, applies the
scale and puts the counter back to 0: the sums are the same whatever the order of arrival, one launch, no host sync;
the workspace and the counters exist before any CUDA graph is captured. The kernel waits for its predecessor (PDL)
only before it reads activations, and lets its successor launch after its main loop. Calls of more than
INK2_DRAFT_W8_ROWS (256) rows (only the context projection of prompt chunks, outside the graphs) dequantize the weight
into a bf16 temporary and take the image's linear; larger weights would be multiplied in 256-row pieces.

Tile configurations per (N, K, row class) come from _CFG (filled from the GPU sweep, tools/bench_draftw8.py) or the
heuristic _default_cfg.

On Blackwell GPUs (sm_100 / sm_103) a second kernel can take a (N, K, row class): ink2/draftw8g.py (Gluon; the
weight's rows as tcgen05's M, the widened weight in tensor memory, see its docstring), where _GCFG has an entry (the
classes where it beat the Triton kernel by 2% or more in the GB300 sweep); calls it cannot take (more than 128 rows,
activations that are not one TMA tensor) keep the Triton kernel. INK2_DRAFT_W8_GLUON=0 never uses it.
INK2_DRAFT_W8_CFG=<json> overrides both tables per class: {"N,K,BM": [BN, BK, SPLIT, warps, stages, SWAP, WSPEC]}
(the Triton kernel with that configuration) and {"g:N,K,BM": [BN, BK, SPLIT, weight stages, activation stages]} (the
Gluon kernel); a class the file names takes the file's kernel (with both entries, the Gluon one).
INK2_DRAFT_W8_CVT=auto | unpack | fp32 | plain picks the widening sequence (auto: the unpack where possible)."""
import contextlib
import functools
import json
import os
import sys

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _libdevice

try:
    from ink2 import draftw8g as _G
except ImportError:             # (a Triton without Gluon's Blackwell API: the Triton kernel only)
    _G = None

ENABLE = os.environ.get("INK2_DRAFT_W8", "0") == "1"
HEAD = os.environ.get("INK2_DRAFT_W8_HEAD", "1") == "1"
FOLD = os.environ.get("INK2_DRAFT_W8_FOLD", "1") == "1"
MAX_ROWS = int(os.environ.get("INK2_DRAFT_W8_ROWS", "256"))
CVT_MODE = os.environ.get("INK2_DRAFT_W8_CVT", "auto")         # auto | unpack | fp32 | plain
CFG_FILE = os.environ.get("INK2_DRAFT_W8_CFG", "")
PDL = os.environ.get("INK2_DRAFT_W8_PDL", "1") == "1"
# the Triton kernel keeps to 32-row (mma.sync) tiles; 0 lets the table's 64- / 128-row tiles run (tests, benches)
TC_SAFE = os.environ.get("INK2_DRAFT_W8_TC_SAFE", "1") == "1"
# INK2_DRAFT_W8_ONLY: the weights converted, a comma list of qkv_proj, kv_proj_ctx, o_proj, gate_up_proj, down_proj,
# head, fold (empty: all). The GPU sweep (12-05, second window, the faster of the two kernels) has int8 ahead of bf16
# for qkv, gate_up, down, the head and the fold at every row class, o up to 64 rows, kv_proj_ctx at none: the others
# keep the image's path.
ONLY = [w for w in os.environ.get("INK2_DRAFT_W8_ONLY", "").replace(" ", "").split(",") if w]
INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
# INK2_DRAFT_W8_GLUON=0: never the Gluon kernel (ink2/draftw8g.py), whatever the tables say
GLUON = os.environ.get("INK2_DRAFT_W8_GLUON", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"INK2_DRAFT_W8 {m}\n")
_NAMES = ("qkv_proj", "kv_proj_ctx", "o_proj", "gate_up_proj", "down_proj")
WS_ROWS = 128                   # the workspace's rows: split-K only for calls of up to this many rows
G_ROWS = 128                    # the Gluon kernel's rows at most (one MMA of N <= 128 per weight tile)

# ---------------------------------------------------------------------------------------------------- quantization


@torch.no_grad()
def quantize_rows(w, rows_per_slice=2048):
    """[N, K] weight -> (int8 [N, K], fp32 scale [N]): scale = amax of the row / 127, q = round-half-even(w / scale)
    (a zero row: scale 0, codes 0). Converted in slices of rows: no fp32 copy of the whole matrix"""
    N, K = w.shape
    q = torch.empty((N, K), dtype=torch.int8, device=w.device)
    s = torch.empty((N,), dtype=torch.float32, device=w.device)
    for r0 in range(0, N, rows_per_slice):
        blk = w[r0:r0 + rows_per_slice].float()
        sc = blk.abs().amax(1) / 127.0
        div = torch.where(sc > 0, sc, torch.ones_like(sc))
        q[r0:r0 + rows_per_slice] = torch.round(blk / div[:, None]).clamp_(-127, 127).to(torch.int8)
        s[r0:r0 + rows_per_slice] = sc
    return q, s


class W8:
    """an int8 weight: q [N, K] (row-major), scale [N] fp32"""
    __slots__ = ("q", "scale", "n", "k")

    def __init__(self, q, scale):
        self.q, self.scale = q, scale
        self.n, self.k = q.shape

    @staticmethod
    def of(w):
        return W8(*quantize_rows(w))

    def dequant(self, dtype=torch.bfloat16):
        """the weight the kernel multiplies by, rounded to dtype (fp32: exact)"""
        return (self.q.float() * self.scale[:, None]).to(dtype)

    def nbytes(self):
        return self.q.numel() + 4 * self.scale.numel()


# ------------------------------------------------------------------------------------------------------- the kernel

# int8 -> bf16, 4 codes (one 32-bit register) per instance. _UNPACK_ASM: the packed fixed-point unpack (PTX ISA 9.1,
# sm_100a and later `a` targets; SASS F2FP.BF16.S2_6.UNPACK_B): each 16-bit half's two codes as s2.6 fixed point
# (code x 2^-6) times 2^(133 - 127) = code, exactly (ink2/kv8attn.py uses the same instruction with the page's
# exponent). _FP32_ASM: the codes' bytes (offset by 128) under 2^23 give 2^23 + 128 + code as fp32 (byte permutes),
# one subtraction gives the code, the pairs round to bf16 exactly (at most 8 significant bits).
_UNPACK_ASM = tl.constexpr("""{
.reg .b16 lo, hi, s;
mov.b32 {lo, hi}, $2;
mov.b16 s, 0x8585;
cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 $0, lo, s;
cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 $1, hi, s;
}""")
_FP32_ASM = tl.constexpr("""{
.reg .b32 t, b0, b1, b2, b3;
.reg .f32 f0, f1, f2, f3;
xor.b32 t, $2, 0x80808080;
prmt.b32 b0, t, 0x4B000000, 0x7650;
prmt.b32 b1, t, 0x4B000000, 0x7651;
prmt.b32 b2, t, 0x4B000000, 0x7652;
prmt.b32 b3, t, 0x4B000000, 0x7653;
mov.b32 f0, b0;
mov.b32 f1, b1;
mov.b32 f2, b2;
mov.b32 f3, b3;
sub.rn.f32 f0, f0, 0f4B000080;
sub.rn.f32 f1, f1, 0f4B000080;
sub.rn.f32 f2, f2, 0f4B000080;
sub.rn.f32 f3, f3, 0f4B000080;
cvt.rn.bf16x2.f32 $0, f1, f0;
cvt.rn.bf16x2.f32 $1, f3, f2;
}""")


@triton.jit
def _widen(w, CVT: tl.constexpr):
    """int8 tile -> bf16 (every code exactly)"""
    if CVT == 2:
        return tl.inline_asm_elementwise(_UNPACK_ASM, "=r,=r,r", [w], dtype=tl.bfloat16, is_pure=True, pack=4)
    elif CVT == 1:
        return tl.inline_asm_elementwise(_FP32_ASM, "=r,=r,r", [w], dtype=tl.bfloat16, is_pure=True, pack=4)
    else:
        return w.to(tl.float32).to(tl.bfloat16)


@triton.jit
def _fence_gpu():
    """this thread's earlier writes before its later ones, for every thread of the GPU (fence.acq_rel.gpu)"""
    tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _rn(y, IDOT: tl.constexpr):
    """y (fp32) to the nearest bf16, ties to even: the GPU's conversion does it; Triton's interpreter truncates, so
    there the bits are rounded first (exact afterwards)"""
    if IDOT:
        bits = y.to(tl.uint32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        y = bits.to(tl.float32, bitcast=True)
    return y.to(tl.bfloat16)


@triton.jit
def _tanh(x, IDOT: tl.constexpr):
    """libdevice's tanh (the interpreter has no libdevice: there from exp)"""
    if IDOT:
        e = tl.exp(-2.0 * tl.abs(x))
        t = (1.0 - e) / (1.0 + e)
        y = tl.where(x < 0, -t, t)
    else:
        y = _libdevice.tanh(x)
    return y


@triton.jit
def _epilogue(acc, S, B, Y, rows, cols, M, N: tl.constexpr, EVEN_N: tl.constexpr, HAS_BIAS: tl.constexpr,
              IDOT: tl.constexpr, SC: tl.constexpr = False, BASE=None, stride_base=0, softcap=0.0):
    """y = bf16(acc * scale (+ bias)) for the tile's rows < M. SC: y = bf16(softcap tanh(bf16(y + BASE[row]) /
    softcap)), the image's add_softcap(BASE, y) (the Markov fold's logits: ink2/draftfuse.py)"""
    if EVEN_N:
        sc = tl.load(S + cols)
    else:
        sc = tl.load(S + cols, mask=cols < N, other=0.0)
    y = acc * sc[None, :]
    if HAS_BIAS:
        if EVEN_N:
            y = y + tl.load(B + cols).to(tl.float32)[None, :]
        else:
            y = y + tl.load(B + cols, mask=cols < N, other=0.0).to(tl.float32)[None, :]
    mask = rows[:, None] < M
    if not EVEN_N:
        mask = mask & (cols[None, :] < N)
    if SC:
        base = tl.load(BASE + rows.to(tl.int64)[:, None] * stride_base + cols[None, :], mask=mask, other=0.0)
        x = _rn(_rn(y, IDOT).to(tl.float32) + base.to(tl.float32), IDOT)
        x = x / softcap
        x = _tanh(x, IDOT)
        y = x * softcap
    tl.store(Y + rows.to(tl.int64)[:, None] * N + cols[None, :], _rn(y, IDOT), mask=mask)


@triton.jit(do_not_specialize=["M", "RG", "WS"])
def _w8_kernel(X, W, S, B, Y, P, C, M, RG, stride_xa, stride_xb, WS,
               N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               SPLIT: tl.constexpr, EVEN_N: tl.constexpr, HAS_BIAS: tl.constexpr, CVT: tl.constexpr,
               SWAP: tl.constexpr, WSPEC: tl.constexpr, USE_PDL: tl.constexpr, FENCE: tl.constexpr,
               IDOT: tl.constexpr, ROT: tl.constexpr, BASE=None, stride_base=0, softcap=0.0,
               SC: tl.constexpr = False):
    """Y[M, N] = bf16(X[M, K] @ (W[N, K] int8 x S[N])^T (+ B[N])) (SC: soft-capped with BASE added, see _epilogue). Row m of X is at X + (m // RG) * stride_xa +
    (m % RG) * stride_xb (a 2D X: RG 1). Grid (N / BN, SPLIT, M / BM). SWAP: the product as W X^T (the weight's
    rows are the MMA's rows, the activations' rows its columns), transposed once at the end. WSPEC: Triton's warp
    specialization of the K loop (loads, widening and tcgen05 MMAs in warps of their own). SPLIT > 1: P is the
    fp32 workspace [SPLIT, WS, N] (M <= WS), C the tiles' arrival counters (0 between calls). ROT (tests only)
    rotates the K shares over the programs, so that another share's program arrives last"""
    KS: tl.constexpr = K // SPLIT
    pid_n = tl.program_id(0)
    pid_s = (tl.program_id(1) + ROT) % SPLIT
    pid_m = tl.program_id(2)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    rmask = rows < M
    xrow = (rows // RG).to(tl.int64) * stride_xa + (rows % RG).to(tl.int64) * stride_xb
    ks = pid_s * KS + tl.arange(0, BK)
    w_ptrs = W + cols.to(tl.int64)[:, None] * K + ks[None, :]
    x_ptrs = X + xrow[:, None] + ks[None, :]
    if USE_PDL:
        tl.extra.cuda.gdc_wait()            # the activations come from the previous kernel; the weights do not
    if SWAP:
        acc_t = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, KS, BK, warp_specialize=WSPEC):
        if EVEN_N:
            w = tl.load(w_ptrs + k, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs + k, mask=cols[:, None] < N, other=0, eviction_policy="evict_first")
        x = tl.load(x_ptrs + k, mask=rmask[:, None], other=0.0)
        if IDOT:        # TRITON_INTERPRET: its bf16 dot is wrong; these fp32 products are exact, the sums fp32
            if SWAP:
                acc_t = tl.dot(w.to(tl.float32), tl.trans(x.to(tl.float32)), acc_t, input_precision="ieee")
            else:
                acc = tl.dot(x.to(tl.float32), tl.trans(w.to(tl.float32)), acc, input_precision="ieee")
        else:
            if SWAP:
                acc_t = tl.dot(_widen(w, CVT), tl.trans(x), acc_t)
            else:
                acc = tl.dot(x, tl.trans(_widen(w, CVT)), acc)
    if SWAP:
        acc = tl.trans(acc_t)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()   # (the next kernel still waits for this one's end to read its output)
    if SPLIT == 1:
        _epilogue(acc, S, B, Y, rows, cols, M, N, EVEN_N, HAS_BIAS, IDOT, SC, BASE, stride_base, softcap)
    else:
        pmask = rmask[:, None]
        if not EVEN_N:
            pmask = pmask & (cols[None, :] < N)
        tl.store(P + (pid_s * WS + rows).to(tl.int64)[:, None] * N + cols[None, :], acc, mask=pmask)
        if FENCE:
            _fence_gpu()
        tl.debug_barrier()
        tile = pid_m * tl.num_programs(0) + pid_n
        arrived = tl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT - 1:            # the last share of this tile: the sum in share order, then the counter
            tot = tl.zeros((BM, BN), dtype=tl.float32)
            for s in tl.static_range(SPLIT):
                tot += tl.load(P + (s * WS + rows).to(tl.int64)[:, None] * N + cols[None, :], mask=pmask, other=0.0,
                               cache_modifier=".cg")
            _epilogue(tot, S, B, Y, rows, cols, M, N, EVEN_N, HAS_BIAS, IDOT, SC, BASE, stride_base, softcap)
            tl.store(C + tile, 0)


@triton.jit
def _dequant_kernel(W, S, Y, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, IDOT: tl.constexpr):
    """Y[n, :] = bf16(W[n, :] x S[n]) (one program per row and BK columns)"""
    n = tl.program_id(0).to(tl.int64)
    ks = tl.program_id(1) * BK + tl.arange(0, BK)
    m = ks < K
    w = tl.load(W + n * K + ks, mask=m, other=0).to(tl.float32)
    tl.store(Y + n * K + ks, _rn(w * tl.load(S + n), IDOT), mask=m)


# --------------------------------------------------------------------------------------------------- configurations

# (N, K, BM) -> (BN, BK, SPLIT, num_warps, num_stages, SWAP, WSPEC): the fastest of tools/bench_draftw8.py's sweep on
# a GB300 (12-05: 152 SMs, cold L2, in CUDA graphs, widening by the unpack)
_CFG = {
    (2048, 4608, 8): (64, 128, 6, 4, 4, 0, 0),
    (2048, 4608, 16): (64, 128, 6, 4, 4, 0, 0),
    (2048, 4608, 32): (64, 256, 9, 4, 4, 0, 0),
    (2048, 4608, 64): (32, 128, 3, 4, 4, 0, 0),
    (2048, 4608, 128): (64, 64, 6, 8, 3, 1, 0),
    (4608, 6144, 8): (64, 256, 6, 4, 4, 0, 0),
    (4608, 6144, 16): (64, 256, 6, 4, 4, 0, 0),
    (4608, 6144, 32): (64, 128, 6, 4, 4, 0, 0),
    (4608, 6144, 64): (64, 128, 3, 4, 4, 0, 0),
    (4608, 6144, 128): (64, 64, 3, 8, 3, 1, 0),
    (4608, 18432, 8): (64, 256, 6, 4, 4, 0, 0),
    (4608, 18432, 16): (64, 256, 6, 4, 4, 0, 0),
    (4608, 18432, 32): (64, 128, 6, 4, 4, 0, 0),
    (4608, 18432, 64): (64, 128, 6, 8, 3, 1, 0),
    (4608, 18432, 128): (64, 128, 6, 8, 3, 1, 0),
    (8192, 4608, 8): (32, 256, 1, 4, 4, 0, 0),
    (8192, 4608, 16): (32, 256, 1, 4, 4, 1, 0),
    (8192, 4608, 32): (32, 256, 1, 4, 4, 0, 0),
    (8192, 4608, 64): (64, 64, 2, 8, 3, 1, 0),
    (8192, 4608, 128): (64, 128, 2, 8, 3, 1, 0),
    (36864, 4608, 8): (64, 128, 1, 4, 4, 0, 0),
    (36864, 4608, 16): (128, 128, 1, 4, 4, 0, 0),
    (36864, 4608, 32): (128, 128, 1, 4, 4, 0, 0),
    # the swapped orientation of this tile at 64 rows gave wrong values in about 0.1% of outputs at full size (and
    # replays that differ): the plain orientation of the same tile instead; the Gluon table serves the class anyway
    (36864, 4608, 64): (128, 64, 1, 8, 3, 0, 0),
    (36864, 4608, 128): (128, 64, 1, 8, 3, 1, 0),
    (201024, 256, 8): (64, 128, 1, 4, 4, 0, 0),
    (201024, 256, 16): (64, 128, 1, 4, 4, 0, 0),
    (201024, 4608, 8): (32, 256, 1, 4, 4, 0, 0),
    (201024, 4608, 16): (64, 256, 1, 4, 4, 0, 0),
    (201024, 4608, 32): (64, 128, 1, 4, 4, 0, 0),
    (201024, 4608, 64): (64, 64, 1, 8, 3, 1, 0),
    (201024, 4608, 128): (64, 64, 1, 8, 3, 0, 0)
}
_CFG_OVERRIDE = {}
# (N, K, BM) -> (BN, BK, SPLIT, WST, XST): the Gluon kernel (ink2/draftw8g.py: tcgen05 with the widened weight in
# tensor memory) where its best candidate beat the Triton kernel's best by 2% or more in tools/bench_draftw8.py's sweep
# on a GB300 (12-05: 152 SMs, cold L2, in CUDA graphs; each candidate checked against the reference first); calls it
# cannot take (more than 128 rows, activations that are not one TMA tensor, GPUs before sm_100) keep the Triton entry.
# Classes without an entry (gate_up at 8-16 rows, down at 8, kv_proj_ctx at 8 and 128, the head at 8-16, the fold)
# keep the Triton kernel: faster there, or within 2%.
_GCFG = {
    (2048, 4608, 16): (128, 128, 6, 6, 4),
    (2048, 4608, 32): (128, 128, 6, 6, 4),
    (2048, 4608, 64): (128, 128, 6, 6, 4),
    (4608, 6144, 8): (128, 128, 4, 7, 4),
    (4608, 6144, 16): (128, 128, 4, 7, 4),
    (4608, 6144, 32): (128, 128, 3, 7, 4),
    (4608, 6144, 64): (128, 128, 3, 7, 4),
    (4608, 6144, 128): (128, 128, 3, 7, 3),
    (4608, 18432, 16): (128, 128, 4, 7, 4),
    (4608, 18432, 32): (128, 128, 4, 7, 4),
    (4608, 18432, 64): (128, 128, 3, 7, 4),
    (4608, 18432, 128): (128, 128, 3, 7, 3),
    (8192, 4608, 8): (256, 128, 4, 3, 4),
    (8192, 4608, 16): (128, 128, 2, 7, 4),
    (8192, 4608, 32): (128, 128, 2, 7, 4),
    (8192, 4608, 64): (128, 128, 2, 7, 4),
    (8192, 4608, 128): (128, 128, 1, 7, 3),
    (36864, 4608, 32): (256, 128, 1, 3, 4),
    (36864, 4608, 64): (256, 128, 1, 3, 4),
    (36864, 4608, 128): (256, 128, 1, 3, 3),
    (201024, 4608, 32): (256, 128, 1, 3, 4),
    (201024, 4608, 64): (256, 128, 1, 3, 4),
    (201024, 4608, 128): (256, 128, 1, 3, 3)
}
_GCFG_OVERRIDE = {}


def _load_cfg_file():
    """INK2_DRAFT_W8_CFG: {"N,K,BM": [Triton configuration], "g:N,K,BM": [Gluon configuration]}"""
    if not CFG_FILE:
        return
    with open(CFG_FILE) as f:
        for key, val in json.load(f).items():
            gluon = key.startswith("g:")
            n, k, bm = (int(v) for v in key[2 if gluon else 0:].split(","))
            if gluon:
                _GCFG_OVERRIDE[(n, k, bm)] = tuple(int(v) for v in val)
            else:
                _CFG_OVERRIDE[(n, k, bm)] = _cfg7(val)


def _cfg7(c):
    """(BN, BK, SPLIT, num_warps, num_stages[, SWAP[, WSPEC]]) -> all seven"""
    c = tuple(int(v) for v in c)
    return c + (0,) * (7 - len(c))


def row_class(m):
    """the rows of a call's tile: 8, 16, 32, 64 or 128 (more rows: tiles of 128)"""
    return 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128


@functools.cache
def _sms():
    if INTERPRET or not torch.cuda.is_available():
        return 160
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _splits(k, bk):
    """the K shares possible with tiles of bk: K / SPLIT a multiple of bk"""
    return [s for s in range(1, k // bk + 1) if k % (s * bk) == 0]


def _default_cfg(n, k, bm):
    """a starting point until the sweep's table: rows of weights per program 64 (128 with 64+ MMA rows when N
    allows it), K tiles of 256 (128 from 64 rows), then the fewest K shares that give two programs per SM"""
    bn = 128 if bm >= 64 and n % 128 == 0 else 64 if n % 64 == 0 else 32 if n % 32 == 0 else 16
    bk = 256 if bm <= 32 else 128
    while k % bk:
        bk //= 2
    tiles = -(-n // bn)
    split = 1
    if bm <= WS_ROWS:
        for s in _splits(k, bk):
            split = s
            if tiles * s >= 2 * _sms():
                break
        split = min(split, 16)
        while k % (split * bk):
            split -= 1
    warps = 4 if bm <= 32 else 8
    stages = 4 if bm <= 32 else 3
    return bn, bk, split, warps, stages, 0, 0


def config(n, k, m):
    """(BM, BN, BK, SPLIT, num_warps, num_stages, SWAP, WSPEC) of a call of m rows (the Triton kernel)"""
    bm = row_class(m)
    cfg = _CFG_OVERRIDE.get((n, k, bm)) or _CFG.get((n, k, bm)) or _default_cfg(n, k, bm)
    bn, bk, split, warps, stages, swap, wspec = _cfg7(cfg)
    if m > WS_ROWS:
        split = 1
    assert k % (split * bk) == 0, (n, k, m, cfg)
    return bm, bn, bk, split, warps, stages, swap, wspec


def gconfig(n, k, m):
    """the Gluon kernel's (BN, BK, SPLIT, WST, XST) for a call of m rows, or None (the Triton kernel). The overrides
    (INK2_DRAFT_W8_CFG, the bench, the tests) come first: a class with a Gluon override takes it, a class with only a
    Triton override takes the Triton kernel, whatever _GCFG says"""
    if not GLUON or INTERPRET or _G is None or m > G_ROWS:
        return None
    key = (n, k, row_class(m))
    if key in _GCFG_OVERRIDE:
        return _GCFG_OVERRIDE[key]
    if key in _CFG_OVERRIDE:
        return None
    return _GCFG.get(key)


# ------------------------------------------------------------------------------------------------- the assembler


_UNPACK_PTXAS = (13, 1)        # the first ptxas release with PTX ISA 9.1


@contextlib.contextmanager
def _ptxas(path):
    """inside, Triton assembles Blackwell kernels with `path` (None: no change); as ink2/kv8attn.py does"""
    if path is None:
        yield
        return
    d = triton.knobs.nvidia.__dict__
    old = d.get("ptxas_blackwell", d)
    d["ptxas_blackwell"] = path
    try:
        yield
    finally:
        if old is d:
            del d["ptxas_blackwell"]
        else:
            d["ptxas_blackwell"] = old


@functools.cache
def _assembler(arch):
    """-> (CVT, ptxas path or None): 2 (the unpack) with the process's ptxas or Triton's own if one of them knows the
    instruction, else 1 (the fp32 sequence); 0 under the interpreter or with INK2_DRAFT_W8_CVT=plain"""
    if INTERPRET or CVT_MODE == "plain":
        return 0, None
    if CVT_MODE == "fp32":
        return 1, None
    from triton.backends.nvidia.compiler import get_ptxas, get_ptxas_version
    get_ptxas_version(arch)
    cur = get_ptxas(arch)
    own = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell")
    for tool in (cur, triton.knobs.NvidiaTool.from_path(own) if os.path.exists(own) else None):
        if tool is not None and tuple(int(x) for x in tool.version.split(".")[:2]) >= _UNPACK_PTXAS:
            with _ptxas(tool.path):
                scoped = get_ptxas(arch).path == tool.path
            if scoped:          # (the path even when it is the process's: a later knob change must not reach us)
                return 2, tool.path
    if CVT_MODE == "unpack":
        raise RuntimeError("INK2_DRAFT_W8_CVT=unpack: no ptxas 13.1 or later")
    return 1, None


_CVT_FORCE = []         # (tools/bench_draftw8.py) [mode]: every call widens with that sequence


def _cvt(device):
    if _CVT_FORCE and not INTERPRET:
        mode = _CVT_FORCE[0]
        major, minor = torch.cuda.get_device_capability(device)
        best, path = _assembler(10 * major + minor)
        assert mode <= best, f"this assembler cannot do widening sequence {mode}"
        return mode, path if mode == 2 else None
    if INTERPRET or device.type != "cuda":
        return _assembler(0)
    major, minor = torch.cuda.get_device_capability(device)
    return _assembler(10 * major + minor)


# ------------------------------------------------------------------------------------------------- the workspace

_WS = {}            # device -> (partials fp32 [SPLIT_max * WS_ROWS * N_max], counters int32)


def reserve(device, shapes):
    """the split-K workspace and counters for these (N, K) shapes on `device`: call before any CUDA graph capture"""
    need_p, need_c = 0, 0
    for n, k in shapes:
        for bm in (8, 16, 32, 64, 128):
            _, bn, _, split, _, _, _, _ = config(n, k, bm)
            if split > 1:
                need_p = max(need_p, split * WS_ROWS * n)
            need_c = max(need_c, -(-n // bn) * -(-max(MAX_ROWS, bm) // bm))
            g = gconfig(n, k, bm)
            if g is not None:
                if g[2] > 1:
                    need_p = max(need_p, g[2] * WS_ROWS * n)
                need_c = max(need_c, -(-n // g[0]) * _G.CPAD)       # (a counter per tile, a line each)
    have = _WS.get(device)
    if have is not None and have[0].numel() >= need_p and have[1].numel() >= need_c:
        return
    assert not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()), \
        "INK2_DRAFT_W8: workspace first reserved inside a CUDA graph capture"
    if have is not None:                # (never smaller than before: other shapes' calls use it too)
        need_p, need_c = max(need_p, have[0].numel()), max(need_c, have[1].numel())
    p = torch.empty(max(need_p, 1), dtype=torch.float32, device=device)
    c = torch.zeros(max(need_c, 1), dtype=torch.int32, device=device)
    _WS[device] = (p, c)


# --------------------------------------------------------------------------------------------------------- calls


@functools.cache
def _gluon_arch(device):
    """the Gluon kernel runs on this GPU (tcgen05: sm_100 / sm_103)"""
    return torch.cuda.get_device_capability(device)[0] == 10


def _ws(device, n, k, split, tiles):
    """the workspace and counters for a split call of `tiles` counters (reserved before any graph capture; here
    only outside one)"""
    ws = _WS.get(device)
    if ws is None or ws[0].numel() < split * WS_ROWS * n or ws[1].numel() < tiles:
        reserve(device, [(n, k)])
        ws = _WS[device]
    return ws


def w8_linear(x, w8, bias=None, rows_per_group=0, out=None, _rot=0, _orig_linear=None, _kind=None, softcap=None,
              base=None):
    """bf16 x @ (w8 dequantized)^T (+ bias) -> bf16 [M, N]. x: [M, K] with unit inner stride, or [R, P, K] (any
    strides of the first two dims) for M = R x P rows; rows_per_group (P) is then taken from x. _kind (tests, warm-up):
    "triton" / "gluon" forces that kernel (gluon: with the table's or the override's configuration). softcap (with
    base [M, N], unit inner stride): the output is the image's add_softcap(base, product), in the Triton kernel's
    epilogue (ink2/draftfuse.py: the Markov fold's logits)"""
    if x.dim() == 3:
        r, p, k = x.shape
        m, rg, sa, sb = r * p, p, x.stride(0), x.stride(1)
    else:
        m, k = x.shape
        rg, sa, sb = 1, x.stride(0), 0
    assert k == w8.k and x.stride(-1) == 1 and x.dtype == torch.bfloat16, (tuple(x.shape), w8.k, x.dtype)
    n = w8.n
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    sc = softcap is not None
    if sc:
        assert base is not None and base.shape == (m, n) and base.stride(1) == 1 and m <= MAX_ROWS, \
            (None if base is None else tuple(base.shape), m, n)
    if m > MAX_ROWS:
        return _big(x, w8, bias, out, _orig_linear)
    cvt, ptxas = _cvt(x.device)
    g = gconfig(n, k, m) if _kind != "triton" and x.is_cuda and not sc else None
    if g is not None and _gluon_arch(x.device) and _G.usable(x):
        split = g[2]
        if split > 1:
            p, c = _ws(x.device, n, k, split, -(-n // g[0]) * _G.CPAD)
            assert p.numel() >= split * WS_ROWS * n and c.numel() >= -(-n // g[0]) * _G.CPAD
        else:
            p = c = out                 # (unused)
        with _ptxas(ptxas):
            return _G.launch(x, w8, bias, out, g, p, c, cvt, PDL, WS_ROWS, rot=_rot)
    assert _kind != "gluon", "INK2_DRAFT_W8: this call cannot take the Gluon kernel"
    # More than 32 rows: the 32-row class's tile over several row blocks. Triton's tensor-memory MMA path (64- and
    # 128-row tiles, or swapped tiles of 64+ weight rows) gave wrong values in a few outputs of the gate_up product
    # now and then (the MLP's widest weight, 64 and 128 rows), with or without PDL; its 32-row tiles never did. The
    # Gluon kernel takes these calls by default; this path is the fallback (INK2_DRAFT_W8_GLUON=0 or a GPU without it).
    bm, bn, bk, split, warps, stages, swap, wspec = config(n, k, min(m, 32) if TC_SAFE else m)
    if TC_SAFE and ((swap and bn >= 64) or bm > 32):
        bm, swap = min(bm, 32), 0
    if split > 1:
        p, c = _ws(x.device, n, k, split, -(-n // bn) * -(-m // bm))
        assert c.numel() >= -(-n // bn) * -(-m // bm)
    else:
        p = c = out                     # (unused)
    grid = (triton.cdiv(n, bn), split, triton.cdiv(m, bm))
    pdl = PDL and not INTERPRET
    with _ptxas(ptxas):
        _w8_kernel[grid](x, w8.q, w8.scale, bias if bias is not None else w8.scale, out, p, c, m, rg, sa, sb,
                         WS_ROWS, N=n, K=k, BM=bm, BN=bn, BK=bk, SPLIT=split, EVEN_N=n % bn == 0,
                         HAS_BIAS=bias is not None, CVT=cvt, SWAP=bool(swap), WSPEC=bool(wspec) and not INTERPRET,
                         USE_PDL=pdl, FENCE=not INTERPRET, IDOT=INTERPRET,
                         ROT=_rot, BASE=base if sc else None, stride_base=base.stride(0) if sc else 0,
                         softcap=float(softcap) if sc else 0.0, SC=sc,
                         num_warps=warps, num_stages=stages, launch_pdl=pdl)
    return out


def _big(x, w8, bias, out, orig_linear):
    """calls of more than MAX_ROWS rows (outside the CUDA graphs: the context projection of prompt chunks)"""
    x2 = x.reshape(-1, w8.k) if x.dim() == 3 else x
    if orig_linear is not None and w8.n * w8.k <= (32 << 20):
        wb = dequant_bf16(w8)
        y = orig_linear(x2, wb)
        if bias is not None:
            y = y + bias
        return out.copy_(y)
    for r0 in range(0, x2.shape[0], MAX_ROWS):
        w8_linear(x2[r0:r0 + MAX_ROWS], w8, bias, out=out[r0:r0 + MAX_ROWS])
    return out


def dequant_bf16(w8):
    y = torch.empty((w8.n, w8.k), dtype=torch.bfloat16, device=w8.q.device)
    _dequant_kernel[(w8.n, triton.cdiv(w8.k, 1024))](w8.q, w8.scale, y, N=w8.n, K=w8.k, BK=1024, IDOT=INTERPRET,
                                                      num_warps=4)
    return y


# ----------------------------------------------------------------------------------------------- the drafter's use

_STATE = {"linear": None, "base_logits": None, "step": None, "gate": None, "shapes": {}, "freed": 0, "added": 0}


def _wanted(name):
    return not ONLY or name in ONLY


def _attach(param, w8):
    object.__setattr__(param, "_ink2_w8", w8)
    param.data = torch.empty(0, dtype=param.dtype, device=param.device)


def _register(w8, bias=None):
    """one weight of each shape (and its bias, if its calls pass one) for warm()"""
    _STATE["shapes"].setdefault((w8.n, w8.k), (w8, bias))


def convert_layers(model):
    """int8 copies of the five projections of every drafter layer (their bf16 storage freed)"""
    n, freed, added = 0, 0, 0
    for _, mod in model.named_modules():
        for attr in _NAMES:
            if not _wanted(attr):
                continue
            lin = getattr(mod, attr, None)
            p = getattr(lin, "weight", None) if lin is not None else None
            if not isinstance(p, torch.nn.Parameter) or hasattr(p, "_ink2_w8"):
                continue
            w = p.data
            if w.dtype != torch.bfloat16 or w.dim() != 2 or w.numel() == 0:
                continue
            w8 = W8.of(w)
            freed += w.numel() * w.element_size()
            added += w8.nbytes()
            _attach(p, w8)
            _register(w8)
            n += 1
    _STATE["freed"] += freed
    _STATE["added"] += added
    return n, freed, added


def convert_head(model):
    """the int8 LM head copy (for the base logits) and the int8 fold (the Markov head's projection)"""
    added, freed = 0, 0
    if HEAD and _wanted("head") and getattr(model, "lm_head", None) is not None \
            and getattr(model, "_ink2_w8_head", None) is None:
        w = model.lm_head.weight
        if w.dtype == torch.bfloat16 and w.dim() == 2:
            h8 = W8.of(w.data)
            object.__setattr__(model, "_ink2_w8_head", h8)
            _register(h8)
            added += h8.nbytes()
    head = model.model.markov_head
    if FOLD and _wanted("fold") and getattr(head, "_ink2_w8_fold", None) is None and head.fold_weight is not None \
            and head.fold_weight.numel():
        fw = head.fold_weight
        f8 = W8.of(fw)
        object.__setattr__(head, "_ink2_w8_fold", f8)
        _register(f8, head.fold_bias)
        freed += fw.numel() * fw.element_size()
        added += f8.nbytes()
        head.fold_weight = fw.new_empty((0, fw.shape[1]))
    _STATE["freed"] += freed
    _STATE["added"] += added
    return added, freed


def base_logits_used(model, hidden, num_reqs, n_spec, n_use):
    """[num_reqs, n_use, vocab] base logits of the first n_use of each request's n_spec sample rows (INK2_DRAFT_TRIM:
    the others are never read): the int8 head on a strided view of `hidden`, no copy; None without the int8 head"""
    h8 = getattr(model, "_ink2_w8_head", None)
    if h8 is None or n_use >= n_spec:
        return None
    x = hidden.view(num_reqs, n_spec, -1)[:, :n_use]
    return w8_linear(x, h8).view(num_reqs, n_use, -1)


def _make_linear(orig):
    def linear(x, weight, out=None):
        w8 = getattr(weight, "_ink2_w8", None)
        if w8 is None:
            return orig(x, weight, out=out) if out is not None else orig(x, weight)
        y = w8_linear(x if x.stride(-1) == 1 else x.contiguous(), w8, _orig_linear=orig)
        return out.copy_(y) if out is not None else y
    linear._ink2_w8_orig = orig
    return linear


def _compute_base_logits(self, hidden_states):
    h8 = getattr(self, "_ink2_w8_head", None)
    if h8 is None:
        return _STATE["base_logits"](self, hidden_states)
    return w8_linear(hidden_states, h8)


def _markov_step(self, state, prev_tokens, context):
    """the image's Inkling2MarkovHead.step with the fold's product in int8 (bias in the kernel's epilogue)"""
    f8 = getattr(self, "_ink2_w8_fold", None)
    if f8 is None:
        return _STATE["step"](self, state, prev_tokens, context)
    inputs = torch.cat([state, self.markov_w1(prev_tokens)], dim=-1)
    weight = self.rnn_proj.weight[:, : 2 * self.markov_rank]
    raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)
    state, latent = _STATE["gate"](raw, state)
    return state, w8_linear(latent, f8, bias=self.fold_bias)


def warm(device):
    """compile (and run once, on zero activations, outputs dropped) every kernel variant the drafter's calls can
    pick, so that none compiles in the middle of a request: each shape at each row class, and the dequantization of
    weights small enough for it (prompt chunks of the context projection)"""
    import time
    t0 = time.perf_counter()
    shapes = sorted(_STATE["shapes"])
    reserve(device, shapes)
    n = 0
    for nk in shapes:
        w8, bias = _STATE["shapes"][nk]
        for m in (8, 16, 32, 64, 128) + ((MAX_ROWS,) if MAX_ROWS > WS_ROWS else ()):   # (the last: no split)
            x0 = torch.zeros((m, w8.k), dtype=torch.bfloat16, device=device)
            w8_linear(x0, w8, bias)
            n += 1
            if gconfig(w8.n, w8.k, m) is not None:      # (and the Triton kernel for the calls Gluon cannot take)
                w8_linear(x0, w8, bias, _kind="triton")
                n += 1
        if w8.n * w8.k <= (32 << 20):
            dequant_bf16(w8)
            n += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return n, time.perf_counter() - t0


def install(D=None):
    """INK2_DRAFT_W8=1: wrap dspark's linear, convert the drafter after its load and the heads after attach_target.
    D: the dspark module (tests pass a stand-in)"""
    if not ENABLE:
        return
    if os.environ.get("INK2_DRAFT_FP8", "0") == "1":
        _LOG("INK2_DRAFT_FP8=1 is on: the int8 drafter stays off")
        return
    _load_cfg_file()
    if D is None:
        from vllm.models.inkling2 import dspark as D
    if _STATE["linear"] is not None:
        return
    _STATE["linear"] = D.linear
    D.linear = _make_linear(D.linear)
    _STATE["base_logits"] = D.Inkling2DSparkModel.compute_base_logits
    _STATE["step"] = D.Inkling2MarkovHead.step
    _STATE["gate"] = D.markov_gate
    D.Inkling2DSparkModel.compute_base_logits = _compute_base_logits
    D.Inkling2MarkovHead.step = _markov_step
    orig_load = D.Inkling2DSparkModel.load_weights
    orig_attach = D.Inkling2DSparkModel.attach_target

    def load_weights(self, weights, *a, **kw):
        out = orig_load(self, weights, *a, **kw)
        n, freed, added = convert_layers(self)
        if n:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _LOG(f"{n} drafter weights in int8 (one scale per row): {freed / 2**30:.2f} GiB of bf16 freed, "
                 f"{added / 2**30:.2f} GiB of int8")
        return out

    def attach_target(self, target_model, *a, **kw):
        out = orig_attach(self, target_model, *a, **kw)
        added, freed = convert_head(self)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev = next(iter(_devices(self)), None)
        cvt = _cvt(dev)[0] if dev is not None else 0
        _LOG(f"base logits from an int8 copy of the LM head: {'on' if HEAD else 'off'}, the fold in int8: "
             f"{'on' if FOLD else 'off'} (+{added / 2**30:.2f} GiB, -{freed / 2**30:.2f} GiB); drafter in all "
             f"{(_STATE['freed'] - _STATE['added']) / 2**30:+.2f} GiB free; int8 -> bf16 by "
             f"{['a plain conversion', 'the fp32 sequence', 'the packed unpack'][cvt]}")
        if dev is not None:
            n, dt = warm(dev)
            _LOG(f"{n} kernel variants compiled and run once in {dt:.1f} s")
        return out
    D.Inkling2DSparkModel.load_weights = load_weights
    D.Inkling2DSparkModel.attach_target = attach_target
    _LOG("the drafter's projections, base logits and fold read int8 weights")


def _devices(model):
    for p in model.parameters():
        if p.device.type == "cuda" or INTERPRET:
            yield p.device
