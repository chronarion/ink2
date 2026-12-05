"""INK2_DRAFT_W8's product as a Gluon kernel for Blackwell (sm_100a, sm_103a): y = bf16(scale x (x @ q^T) (+ bias)),
q int8 [N, K] with one fp32 scale per row, x bf16 [M, K] with M <= 128 rows (ink2/draftw8.py: the kernel's caller,
its tile table picks this kernel or the Triton one per weight shape and row count).

The Triton kernel loses to the image's bf16 kernels at 64-128 rows: every tile of 64-128 weight rows reads the
activation tile of all rows again (from L2: 2-4 times the int8 bytes), and the widened weight tile goes through shared
memory before the MMA. Here the product is W x^T on tcgen05:
  - the weight's rows are the MMA's M (128 per tile, MT tiles per CTA), the call's rows its N (padded to NP = 16, 32,
    64 or 128); the accumulator [128, NP] fp32 lives in tensor memory;
  - a TMA warp streams the int8 weight tiles [128, BK] into a ring of shared memory stages (the first stages before
    the PDL wait: the weights never depend on the previous kernel), another TMA warp the activation tiles [NP, BK]
    (after the wait), one tile shared by the CTA's MT weight tiles;
  - converter warps (4 per weight tile, one weight row per thread) widen the codes to bf16 with the packed fixed-point
    unpack `cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2` (one instruction per two codes, exact; ink2/kv8attn.py uses the
    same instruction) straight into tensor memory, where the MMA reads its A operand: the widened weights never go
    through shared memory;
  - an MMA warp issues tcgen05.mma (A from tensor memory, B the activation tile in shared memory) and releases the
    stages through mbarriers;
  - the default partition waits for the last MMA, lets the next kernel launch (PDL) and writes the result: y[m, n]
    for the call's rows (each thread a weight row: a warp writes 32 consecutive outputs of a row), or with SPLIT > 1
    its K share's fp32 partial sums; the call's rows are cut into SPLIT slices with an acq_rel counter each, and the
    share that arrives last on a slice adds that slice's SPLIT partials in the fixed order 0 .. SPLIT-1
    (deterministic whatever the order of arrival), applies the scale and puts the counter back to 0. The shares
    count their arrivals starting at different slices, so the sums spread over the shares that end last, and no CTA
    ever waits for another (one launch, no host sync; workspace and counters exist before any graph capture).

Shared memory per CTA: WST x MT x 128 x BK int8 + XST x NP x BK bf16; tensor memory MT x NP + AST x MT x BK / 2
columns. The unpack needs PTX ISA 9.1 (ptxas 13.1; draftw8._assembler picks the assembler); without it the fp32
sequence (draftw8._FP32_ASM) widens the codes."""
import functools

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as _bw
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# int8 -> bf16, 4 codes (one 32-bit register) per instance: the same sequences as ink2/draftw8.py
_UNPACK_ASM = gl.constexpr("""{
.reg .b16 lo, hi, s;
mov.b32 {lo, hi}, $2;
mov.b16 s, 0x8585;
cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 $0, lo, s;
cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 $1, hi, s;
}""")
_FP32_ASM = gl.constexpr("""{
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

TM = 128                    # weight rows per MMA tile (tcgen05's M, the tensor memory's lanes)
AST = 2                     # tensor memory buffers of widened weights per weight tile
CONV_REGS = 128             # registers per thread of the converter partitions
SMEM_MAX = 220 * 1024       # shared memory of a CTA (227 KB on sm_100 / sm_103, less the barriers and Triton's own)


@gluon.jit
def _g8_wload(w_desc, w_smem, w_ready, w_empty, n0, k0, NUM_K: gl.constexpr, BK: gl.constexpr, MT: gl.constexpr,
              WST: gl.constexpr):
    """the weight loader (1 warp): stage i % WST gets the MT int8 tiles [128, BK] of K step i; the first WST stages
    go out before anything waits (the weights do not depend on the previous kernel)"""
    NBYTES: gl.constexpr = MT * 128 * BK
    for i in gl.static_range(WST):
        if i < NUM_K:
            _bw.mbarrier.expect(w_ready.index(i), NBYTES)
            for t in gl.static_range(MT):
                _bw.tma.async_load(w_desc, [n0 + t * 128, k0 + i * BK], w_ready.index(i), w_smem.index(i * MT + t))
    for i in range(WST, NUM_K):
        s = i % WST
        _bw.mbarrier.wait(w_empty.index(s), ((i // WST) & 1) ^ 1)
        _bw.mbarrier.expect(w_ready.index(s), NBYTES)
        for t in gl.static_range(MT):
            _bw.tma.async_load(w_desc, [n0 + t * 128, k0 + i * BK], w_ready.index(s), w_smem.index(s * MT + t))


@gluon.jit
def _g8_xload(x_desc, x_smem, x_ready, x_empty, k0, NUM_K: gl.constexpr, BK: gl.constexpr, NP: gl.constexpr,
              XST: gl.constexpr, USE_PDL: gl.constexpr):
    """the activation loader (1 warp): after the PDL wait (the previous kernel wrote x), tile [NP, BK] of K step i
    into stage i % XST (rows past the call's are zero: outside the descriptor)"""
    if USE_PDL:
        gl.inline_asm_elementwise("griddepcontrol.wait; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
    for i in range(NUM_K):
        s = i % XST
        _bw.mbarrier.wait(x_empty.index(s), ((i // XST) & 1) ^ 1)
        _bw.mbarrier.expect(x_ready.index(s), NP * BK * 2)
        _bw.tma.async_load(x_desc, [0, k0 + i * BK], x_ready.index(s), x_smem.index(s))


@gluon.jit
def _g8_widen(codes, CVT: gl.constexpr):
    """int8 codes -> bf16, every code exactly"""
    if CVT == 2:
        return gl.inline_asm_elementwise(_UNPACK_ASM, "=r,=r,r", [codes], dtype=gl.bfloat16, is_pure=True, pack=4)
    else:
        return gl.inline_asm_elementwise(_FP32_ASM, "=r,=r,r", [codes], dtype=gl.bfloat16, is_pure=True, pack=4)


@gluon.jit
def _g8_convert(w_smem, a_tmem, w_ready, w_empty, a_ready, a_empty, T: gl.constexpr, NUM_K: gl.constexpr,
                MT: gl.constexpr, WST: gl.constexpr, AST: gl.constexpr, CVT: gl.constexpr):
    """a converter partition (4 warps, a weight row per thread) for weight tile T: each K step's int8 tile from
    shared memory, widened, into tensor memory buffer (i % AST, T), the MMA's A operand"""
    a_layout: gl.constexpr = a_tmem.index(0).get_reg_layout()
    for i in range(NUM_K):
        s = i % WST
        _bw.mbarrier.wait(w_ready.index(s), (i // WST) & 1)
        codes = w_smem.index(s * MT + T).load(a_layout)
        _bw.mbarrier.arrive(w_empty.index(s), count=1)      # (the codes are in registers: the stage may refill)
        vals = _g8_widen(codes, CVT)
        b = (i % AST) * MT + T
        _bw.mbarrier.wait(a_empty.index(b), ((i // AST) & 1) ^ 1)
        a_tmem.index(b).store(vals)
        _bw.mbarrier.arrive(a_ready.index(b), count=1)


@gluon.jit
def _g8_mma(x_smem, a_tmem, acc_tmem, x_ready, x_empty, a_ready, a_empty, acc_ready, NUM_K: gl.constexpr,
            MT: gl.constexpr, XST: gl.constexpr, AST: gl.constexpr):
    """the MMA warp: per K step, acc[t] (+)= A(i, t) [128, BK] @ x tile^T [BK, NP] for each weight tile t; the A
    buffers and the x stage are released by the MMAs' completion"""
    for i in range(NUM_K):
        sx = i % XST
        _bw.mbarrier.wait(x_ready.index(sx), (i // XST) & 1)
        for t in gl.static_range(MT):
            b = (i % AST) * MT + t
            _bw.mbarrier.wait(a_ready.index(b), (i // AST) & 1)
            if t == MT - 1:
                _bw.tcgen05_mma(a_tmem.index(b), x_smem.index(sx).permute((1, 0)), acc_tmem.index(t), use_acc=i > 0,
                                mbarriers=[a_empty.index(b), x_empty.index(sx)])
            else:
                _bw.tcgen05_mma(a_tmem.index(b), x_smem.index(sx).permute((1, 0)), acc_tmem.index(t), use_acc=i > 0,
                                mbarriers=[a_empty.index(b)])
    _bw.tcgen05_commit(acc_ready)


@gluon.jit
def _g8_fence_gpu():
    """this thread's earlier writes before its later ones, for every thread of the GPU"""
    gl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, 0;", "=r", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _g8_epilogue(acc_tmem, acc_ready, S, B, Y, P, C, M, pid_n, pid_s, n0, N: gl.constexpr, NP: gl.constexpr,
                 MT: gl.constexpr, SPLIT: gl.constexpr, WS: gl.constexpr, HAS_BIAS: gl.constexpr,
                 USE_PDL: gl.constexpr):
    """the default partition (4 warps): after the last MMA, y = bf16(acc x scale (+ bias)) for the call's rows, or
    (SPLIT > 1) the K share's partial sums, and the last share of the tile adds them in share order"""
    EPN: gl.constexpr = 32 if NP > 32 else NP           # accumulator columns read at a time (registers)
    reg: gl.constexpr = acc_tmem.index(0).slice(0, EPN).get_reg_layout()
    rows = gl.arange(0, 128, layout=gl.SliceLayout(1, reg))
    cols = gl.arange(0, EPN, layout=gl.SliceLayout(0, reg))
    _bw.mbarrier.wait(acc_ready, 0)
    if USE_PDL:
        gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // $0", "=r", [], dtype=gl.int32,
                                  is_pure=False, pack=1)
    for t in gl.static_range(MT):
        n = n0 + t * 128 + rows
        nmask = n < N
        if SPLIT == 1:
            sc = gl.load(S + n, mask=nmask, other=0.0)
            if HAS_BIAS:
                bias = gl.load(B + n, mask=nmask, other=0.0).to(gl.float32)
        for c in gl.static_range(NP // EPN):
            acc = acc_tmem.index(t).slice(c * EPN, EPN).load(reg)
            m = c * EPN + cols
            mask = nmask[:, None] & (m < M)[None, :]
            offs = m.to(gl.int64)[None, :] * N + n[:, None]
            if SPLIT == 1:
                y = acc * sc[:, None]
                if HAS_BIAS:
                    y = y + bias[:, None]
                gl.store(Y + offs, y.to(gl.bfloat16), mask=mask)
            else:
                gl.store(P + pid_s * (WS * N) + offs, acc, mask=mask)
    if SPLIT > 1:
        # The partial sums are in the workspace. The call's rows are cut into SPLIT slices; each share counts its
        # arrival on every slice (one counter per slice, starting with slice pid_s), and the share that arrives last
        # on a slice adds that slice's SPLIT partials in share order 0 .. SPLIT-1 (the same bits whichever share it
        # is), writes it and puts the counter back to 0. When the shares end together, the slices' sums spread over
        # them; no CTA waits for another.
        _g8_fence_gpu()
        gl.barrier()
        MS = gl.cdiv(M, SPLIT)
        for j in range(SPLIT):
            jj = (pid_s + j) % SPLIT
            arrived = gl.atomic_add(C + pid_n * SPLIT + jj, 1, sem="acq_rel", scope="gpu")
            if arrived == SPLIT - 1:
                m_lo = jj * MS
                m_hi = gl.minimum(m_lo + MS, M)
                for t in gl.static_range(MT):
                    n = n0 + t * 128 + rows
                    nmask = n < N
                    sc = gl.load(S + n, mask=nmask, other=0.0)
                    if HAS_BIAS:
                        bias = gl.load(B + n, mask=nmask, other=0.0).to(gl.float32)
                    for c in gl.static_range(NP // EPN):
                        if (c * EPN < m_hi) & (c * EPN + EPN > m_lo):
                            m = c * EPN + cols
                            mask = nmask[:, None] & ((m >= m_lo) & (m < m_hi))[None, :]
                            offs = m.to(gl.int64)[None, :] * N + n[:, None]
                            # share 0, then 1 .. SPLIT-1 in order (a loop: the shares' addresses differ by a
                            # constant, the offsets stay in registers)
                            tot = gl.load(P + offs, mask=mask, other=0.0, cache_modifier=".cg")
                            for s in range(1, SPLIT):
                                tot += gl.load(P + s * (WS * N) + offs, mask=mask, other=0.0, cache_modifier=".cg")
                            y = tot * sc[:, None]
                            if HAS_BIAS:
                                y = y + bias[:, None]
                            gl.store(Y + offs, y.to(gl.bfloat16), mask=mask)
                gl.store(C + pid_n * SPLIT + jj, 0)


@gluon.jit(do_not_specialize=["M"])
def _g8_kernel(x_desc, w_desc, S, B, Y, P, C, M,
               N: gl.constexpr, K: gl.constexpr, NP: gl.constexpr, BK: gl.constexpr, MT: gl.constexpr,
               SPLIT: gl.constexpr, WST: gl.constexpr, XST: gl.constexpr, AST: gl.constexpr, WS: gl.constexpr,
               CVT: gl.constexpr, HAS_BIAS: gl.constexpr, USE_PDL: gl.constexpr, CONV_REGS: gl.constexpr,
               ROT: gl.constexpr):
    """Y[M, N] = bf16(X[M, K] @ (W[N, K] int8 x S[N])^T (+ B[N])), M <= NP <= 128. Grid (cdiv(N, 128 MT), SPLIT): a
    CTA computes weight rows n0 .. n0 + 128 MT - 1 over K share pid_s. SPLIT > 1: P the fp32 workspace [SPLIT, WS, N],
    C the arrival counters, SPLIT per tile (0 between calls). ROT (tests only) rotates the K shares over the CTAs,
    so that other shares arrive last"""
    KS: gl.constexpr = K // SPLIT
    NUM_K: gl.constexpr = KS // BK
    gl.static_assert(KS * SPLIT == K)
    gl.static_assert(NUM_K * BK == KS)
    pid_n = gl.program_id(0)
    pid_s = (gl.program_id(1) + ROT) % SPLIT
    n0 = pid_n * (128 * MT)
    k0 = pid_s * KS
    w_smem = gl.allocate_shared_memory(gl.int8, [WST * MT, 128, BK], w_desc.layout)
    x_smem = gl.allocate_shared_memory(gl.bfloat16, [XST, NP, BK], x_desc.layout)
    acc_tmem = _bw.allocate_tensor_memory(gl.float32, [MT, 128, NP], _bw.TensorMemoryLayout((128, NP), col_stride=1))
    a_tmem = _bw.allocate_tensor_memory(gl.bfloat16, [AST * MT, 128, BK],
                                        _bw.TensorMemoryLayout((128, BK), col_stride=1))
    bar: gl.constexpr = _bw.mbarrier.MBarrierLayout()
    w_ready = gl.allocate_shared_memory(gl.int64, [WST, 1], bar)
    w_empty = gl.allocate_shared_memory(gl.int64, [WST, 1], bar)
    x_ready = gl.allocate_shared_memory(gl.int64, [XST, 1], bar)
    x_empty = gl.allocate_shared_memory(gl.int64, [XST, 1], bar)
    a_ready = gl.allocate_shared_memory(gl.int64, [AST * MT, 1], bar)
    a_empty = gl.allocate_shared_memory(gl.int64, [AST * MT, 1], bar)
    acc_ready = gl.allocate_shared_memory(gl.int64, [1], bar)
    for i in gl.static_range(WST):
        _bw.mbarrier.init(w_ready.index(i), count=1)
        _bw.mbarrier.init(w_empty.index(i), count=MT)            # one arrival per converter partition
    for i in gl.static_range(XST):
        _bw.mbarrier.init(x_ready.index(i), count=1)
        _bw.mbarrier.init(x_empty.index(i), count=1)
    for i in gl.static_range(AST * MT):
        _bw.mbarrier.init(a_ready.index(i), count=1)
        _bw.mbarrier.init(a_empty.index(i), count=1)
    _bw.mbarrier.init(acc_ready, count=1)
    _bw.fence_async_shared()
    gl.barrier()
    if MT == 1:
        gl.warp_specialize(
            [
                (_g8_epilogue, (acc_tmem, acc_ready, S, B, Y, P, C, M, pid_n, pid_s, n0, N, NP, MT, SPLIT, WS,
                                HAS_BIAS, USE_PDL)),
                (_g8_convert, (w_smem, a_tmem, w_ready, w_empty, a_ready, a_empty, 0, NUM_K, MT, WST, AST, CVT)),
                (_g8_wload, (w_desc, w_smem, w_ready, w_empty, n0, k0, NUM_K, BK, MT, WST)),
                (_g8_xload, (x_desc, x_smem, x_ready, x_empty, k0, NUM_K, BK, NP, XST, USE_PDL)),
                (_g8_mma, (x_smem, a_tmem, acc_tmem, x_ready, x_empty, a_ready, a_empty, acc_ready, NUM_K, MT, XST,
                           AST)),
            ],
            [4, 1, 1, 1],
            [CONV_REGS, 24, 24, 24],
        )
    else:
        gl.warp_specialize(
            [
                (_g8_epilogue, (acc_tmem, acc_ready, S, B, Y, P, C, M, pid_n, pid_s, n0, N, NP, MT, SPLIT, WS,
                                HAS_BIAS, USE_PDL)),
                (_g8_convert, (w_smem, a_tmem, w_ready, w_empty, a_ready, a_empty, 0, NUM_K, MT, WST, AST, CVT)),
                (_g8_convert, (w_smem, a_tmem, w_ready, w_empty, a_ready, a_empty, 1, NUM_K, MT, WST, AST, CVT)),
                (_g8_wload, (w_desc, w_smem, w_ready, w_empty, n0, k0, NUM_K, BK, MT, WST)),
                (_g8_xload, (x_desc, x_smem, x_ready, x_empty, k0, NUM_K, BK, NP, XST, USE_PDL)),
                (_g8_mma, (x_smem, a_tmem, acc_tmem, x_ready, x_empty, a_ready, a_empty, acc_ready, NUM_K, MT, XST,
                           AST)),
            ],
            [4, 4, 1, 1, 1],
            [CONV_REGS, CONV_REGS, 24, 24, 24],
        )


# ------------------------------------------------------------------------------------------------------- the host


def rows_padded(m):
    """the MMA's N for a call of m rows (tcgen05 with M = 128 takes N = 16 .. 256 in steps of 16)"""
    return 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128


def x_rows(x):
    """(row stride, rows) of the activations as one 2D TMA tensor, or None: x [M, K], or [R, P, K] whose rows are
    evenly spaced (P = 1, R = 1, or the groups back to back)"""
    if x.dim() == 2:
        return x.stride(0), x.shape[0]
    r, p, _ = x.shape
    if p == 1:
        return x.stride(0), r
    if r == 1 or x.stride(0) == p * x.stride(1):
        return x.stride(1), r * p
    return None


def usable(x):
    """this kernel can take these activations: at most 128 rows, one TMA tensor, 16-byte aligned"""
    xr = x_rows(x)
    return (xr is not None and xr[1] <= 128 and x.data_ptr() % 16 == 0 and (2 * xr[0]) % 16 == 0
            and x.shape[-1] % 8 == 0)


_WDESC = {}         # (weight data pointer, N, K, BK) -> the weight's TMA descriptor (weights do not move)


def _wdesc(w8, bk):
    key = (w8.q.data_ptr(), w8.n, w8.k, bk)
    d = _WDESC.get(key)
    if d is None:
        layout = gl.NVMMASharedLayout.get_default_for([TM, bk], gl.int8)
        d = _WDESC[key] = TensorDescriptor.from_tensor(w8.q, [TM, bk], layout)
    return d


@functools.cache
def _xlayout(np_, bk):
    return gl.NVMMASharedLayout.get_default_for([np_, bk], gl.bfloat16)


def launch(x, w8, bias, out, cfg, p, c, cvt, pdl, ws_rows, rot=0, warmup=False):
    """out[M, N] = the product, M <= 128 (usable(x)). cfg: (BN = 128 MT, BK, SPLIT, WST, XST); p, c: the
    workspace and counters (SPLIT > 1). warmup: compile only (no launch)"""
    bn, bk, split, wst, xst = cfg[:5]
    stride, m = x_rows(x)
    np_ = rows_padded(m)
    k = w8.k
    x_desc = TensorDescriptor(x, [m, k], [stride, 1], [np_, bk], _xlayout(np_, bk))
    mt = bn // TM
    grid = (triton.cdiv(w8.n, bn), split)
    args = (x_desc, _wdesc(w8, bk), w8.scale, bias if bias is not None else w8.scale, out, p, c, m)
    const = dict(N=w8.n, K=k, NP=np_, BK=bk, MT=mt, SPLIT=split, WST=wst, XST=xst, AST=AST, WS=ws_rows, CVT=cvt,
                 HAS_BIAS=bias is not None, USE_PDL=pdl, CONV_REGS=CONV_REGS, ROT=rot, num_warps=4, launch_pdl=pdl)
    if warmup:
        _g8_kernel.warmup(*args, grid=grid, **const)
    else:
        _g8_kernel[grid](*args, **const)
    return out


def check_cfg(n, k, cfg, np_=128):
    """the reasons a configuration (BN, BK, SPLIT, WST, XST) cannot run this shape with up to np_ rows ('' if it
    can)"""
    bn, bk, split, wst, xst = cfg[:5]
    if bn not in (128, 256):
        return "BN must be 128 or 256"
    if bk not in (64, 128):
        return "BK must be 64 or 128"
    if k % (split * bk):
        return f"K {k} is not a multiple of SPLIT x BK"
    if wst < 2 or xst < 2:
        return "at least 2 stages"
    tmem = (bn // TM) * (np_ + AST * bk // 2)
    if tmem > 512:
        return f"tensor memory {tmem} columns"
    smem = wst * bn * bk + xst * np_ * bk * 2
    if smem > SMEM_MAX:
        return f"shared memory {smem} bytes at {np_} rows"
    return ""


def _fits(n, k, cfg, np_):
    return not check_cfg(n, k, cfg, np_)


def _xstages(np_, bk):
    """the activation stages: about 64 KB in flight (the tiles come from L2, a K step of 128 rows is 16-32 KB), 2 to 4"""
    return max(2, min(4, -(-(64 * 1024) // (np_ * bk * 2)) + 1))


def _stages(n, k, bn, bk, split, np_, xst, depth=112 * 1024):
    """the weight stages: about `depth` bytes of weights in flight, no more stages than K steps, the activation
    stages of np_ rows next to them in shared memory (2 at least)"""
    wst = max(2, min(depth // (bn * bk), k // (split * bk)))
    while wst > 2 and wst * bn * bk + xst * np_ * bk * 2 > SMEM_MAX:
        wst -= 1
    return wst


def _split_for(n, k, bn, bk, sms, per_sm=1):
    """the K shares that fill the GPU in one wave: the largest SPLIT with tiles x SPLIT <= SMs x per_sm (1 for wide
    shapes)"""
    tiles = -(-n // bn)
    best = 1
    for s in range(1, k // bk + 1):
        if k % (s * bk) == 0 and tiles * s <= sms * per_sm:
            best = s
    return best


def default_cfg(n, k, bm, sms):
    """a starting point: one weight tile per CTA up to 32 rows, two from 64 (the activation tile serves both) when
    there are enough of them; K tiles of 128 (64 with two weight tiles); the K shares that fill the SMs in one wave;
    about 112 KB of weights in flight"""
    np_ = rows_padded(bm)
    mt = 2 if bm >= 64 and -(-n // 256) * 2 >= sms // 2 else 1
    bk = 64 if mt == 2 else 128
    while k % bk:
        bk //= 2
    split = _split_for(n, k, mt * TM, bk, sms)
    xst = _xstages(np_, bk)
    return (mt * TM, bk, split, _stages(n, k, mt * TM, bk, split, np_, xst), xst)


def candidates(n, k, bm, sms):
    """the configurations tools/bench_draftw8.py times for a row class (the default first): one or two weight tiles
    per CTA, K tiles of 64 or 128, the K shares that fill the GPU in one wave and the next fewer"""
    np_ = rows_padded(bm)
    out = [default_cfg(n, k, bm, sms)]
    for mt, bk in ((1, 128), (2, 64), (1, 64), (2, 128)):
        bn = mt * TM
        if k % bk:
            continue
        xst = _xstages(np_, bk)
        s1 = _split_for(n, k, bn, bk, sms)
        lower = [s for s in range(1, s1) if k % (s * bk) == 0]
        for split in [s1] + lower[-1:]:
            cfg = (bn, bk, split, _stages(n, k, bn, bk, split, np_, xst), xst)
            if _fits(n, k, cfg, np_) and cfg not in out:
                out.append(cfg)
        # narrow shapes: twice the CTAs, small enough for two per SM (shared memory <= 110 KB, tensor memory <= 256
        # columns): every SM streams where one CTA per SM leaves some idle (qkv: 64 tiles x 2 shares on 152 SMs)
        s2 = _split_for(n, k, bn, bk, sms, 2)
        if mt == 1 and s2 > s1 and np_ + AST * bk // 2 <= 256:
            xst2 = 2
            wst2 = _stages(n, k, bn, bk, s2, np_, xst2, depth=110 * 1024 - xst2 * np_ * bk * 2)
            cfg = (bn, bk, s2, wst2, xst2)
            if wst2 * bn * bk + xst2 * np_ * bk * 2 <= 110 * 1024 and _fits(n, k, cfg, np_) and cfg not in out:
                out.append(cfg)
    return out
