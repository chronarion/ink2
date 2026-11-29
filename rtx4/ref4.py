"""band4 CPU reference (numpy, no GPU): the official NVFP4 / MXFP8 expert math of Inkling 2 Small as the vLLM image
computes it on the GB300, and the math of the moe4i kernel chain, operation for operation.

Sources (image vllm/vllm-openai:inkling-2-small-arm64, vllm/models/inkling2):
    ops/moe.py        _quantize_x (row amax, encoder / decoder / outer scale), _row_scales, _combine_kernel
    ops/nvfp4.py      _block_scales, _quantize_block, _pack_roundtrip, _block_error   ("fouroversix_mae")
    ops/mxfp8.py      _mxfp8_block
    ops/activation.py _sigmoid_approx, _div_rn, _softcap, _situ, _situ_quantize_kernel
    ops/trtllm_bmm.cu out[r] = bf16((act[r] @ weight[e(r)]^T) * row_scale[r])   (TRT-LLM cubin, fp32 accumulation)

One routed NVFP4 expert e, token row x (bf16), routing weight gamma (fp32):
    x_amax = max |x|;  enc = min(1536 / x_amax, FLT_MAX);  dec = 1 / enc;  outer = x_amax * fl(1/1536)        [fp32 RN]
    per 16-block b:  s6 = e4m3(min(bmax * (enc * fl(1/6)), 448)),  s4 = e4m3(min(bmax * (enc * 0.25), 448))
                     i6 = min(1 / (s6 * dec), FLT_MAX), i4 likewise;  q6 = e2m1(x * i6), q4 = e2m1(x * i4)
                     err = pairwise-summed |(q * s) * outer - x|;  the 4-based candidate wins iff err4 < err6
                     (the product and the subtraction are FUSED, one rounding, where the GB300's binary fuses them:
                     every column of a token row, the first 2,048 columns of an activation row; see nvfp4_quantize)
    acc1[j] = sum_k (qx[k] sx[k/16]) (qw13[j,k] sw13[j,k/16])                    fp32 accumulation (hardware order)
    rs1     = (x_amax * w13_amax[e]) * rcp(1536 * den13)                         [fp32 RN; rcp correctly rounded]
    gu[j]   = bf16(acc1[j] * rs1)                 j = 2i gate_i, 2i + 1 up_i
    a[i]    = bf16(((softcap(g_i, 4) * sigmoid(g_i)) * softcap(u_i, 25)) * gamma)   [PTX tanh / ex2 / rcp .approx]
    a row -> NVFP4 exactly as x (row amax of a) -> qa, sa, a_amax
    acc2[c] = sum_i (qa[i] sa[i/16]) (qw2[c,i] sw2[c,i/16]);  rs2 = (a_amax * w2_amax[e]) * rcp(1536 * den2)
    d[c]    = bf16(acc2[c] * rs2)
    out     = bf16(sum over the token's 8 slots, in slot order, of d_slot)   (fp32 adds, one rounding)

Every product is exact: e2m1 values are multiples of 1/2 (|.| <= 6), e4m3 values multiples of 2^-9 (<= 448), so a term
is an integer multiple of 2^-20 below 2^23 and a whole dot product fits an int64 in units of 2^-20. Only the fp32
ACCUMULATION is hardware-defined. This module therefore computes every dot product exactly (int64) and derives
    exact      the correctly rounded sum                       = moe4i's exact mode, bit for bit
    k64_rn     72 (36) sequential fp32 accumulations of exact 64-k partial sums, round to nearest
    k64_rtz    the same with truncation                         } emulations of what a tensor-core accumulation may do
    k16_rn     sequential over 16-k blocks                      } (the real tcgen05 order is not documented)
The PTX approximations of the activation are replaced by correctly rounded tanh / 2^x / reciprocal (the same functions
for every variant; the GPU test dumps the real tables of both GPUs, see situ_tables()).
"""
import numpy as np

H, I, N13, TOPK = 4608, 2304, 4608, 8
F32 = np.float32
FP32_MAX = F32(3.4028234663852886e38)
C_1536 = F32(1.0 / 1536.0)
C_6 = F32(1.0 / 6.0)
GATE_CAP, UP_CAP = 4.0, 25.0
FX = 20                                     # fixed-point unit of a dot product: 2^-20 (exact, see above)
E2M1_MAG = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
# columns below which the quantizers' error term is fused on the GB300 (nvfp4_quantize): token rows (4,608 wide: every
# row quantizer of the image and the engine), activation rows (2,304 wide, calls of up to 2,048 tokens)
X_FMA_COLS, ACT_FMA_COLS = 4608, 2048


# ---- number formats ---------------------------------------------------------------------------------------------------
def _e4m3_table():
    """value (fp64) of every e4m3 byte (0x7F / 0xFF: NaN in float8_e4m3fn)"""
    t = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        v = m * 2.0 ** -9 if e == 0 else (8 + m) * 2.0 ** (e - 10)
        t[b] = -v if s else v
    t[0x7F] = t[0xFF] = np.nan
    return t


E4M3 = _e4m3_table()
E4M3_POS = E4M3[:0x7F].copy()                         # ascending: byte order = value order for non-negative values
E4M3_INT = np.round(np.nan_to_num(E4M3) * 512).astype(np.int64)      # value * 2^9, exact (the NaN encodings: 0)


def e4m3_rn(v):
    """fp32 >= 0 (already clamped to <= 448) -> (byte uint8, value fp32): round to nearest e4m3, ties to the even
    mantissa (cvt.rn.satfinite.e4m3x2.f32)"""
    v = np.asarray(v, dtype=np.float64)
    i = np.clip(np.searchsorted(E4M3_POS, v, side="right") - 1, 0, 0x7E)
    j = np.minimum(i + 1, 0x7E)
    d0, d1 = v - E4M3_POS[i], E4M3_POS[j] - v
    up = (j > i) & ((d1 < d0) | ((d1 == d0) & (i % 2 == 1)))
    b = np.where(up, j, i).astype(np.uint8)
    return b, E4M3_POS[b].astype(np.float32)


def e4m3_rn_signed(v):
    """fp32 in [-448, 448] -> byte (sign-magnitude RN-even), for MXFP8 values"""
    b, _ = e4m3_rn(np.abs(v))
    return (b | (np.signbit(v).astype(np.uint8) << 7)).astype(np.uint8)


def e2m1_rn(v):
    """fp32 -> (nibble uint8, value fp32): round to nearest e2m1, ties to even, saturating at +-6, sign bit kept
    (cvt.rn.satfinite.e2m1x2.f32). Grid 0 .5 1 1.5 2 3 4 6: nibble = sign << 3 | index"""
    a = np.minimum(np.abs(np.asarray(v, dtype=np.float64)), 6.0)
    i = np.clip(np.searchsorted(E2M1_MAG.astype(np.float64), a, side="right") - 1, 0, 7)
    j = np.minimum(i + 1, 7)
    g = E2M1_MAG.astype(np.float64)
    d0, d1 = a - g[i], g[j] - a
    up = (j > i) & ((d1 < d0) | ((d1 == d0) & (i % 2 == 1)))
    idx = np.where(up, j, i)
    nib = (idx | (np.signbit(v).astype(np.int64) << 3)).astype(np.uint8)
    val = np.where(np.signbit(v), -E2M1_MAG[idx], E2M1_MAG[idx]).astype(np.float32)
    return nib, val


def bf16_rn(v):
    """fp32 -> the fp32 value of its bf16 rounding (round to nearest even on the bit pattern; finite inputs)"""
    b = np.ascontiguousarray(v, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(v))


def bf16_bits(v):
    """fp32 values that are exact bf16 -> their 16-bit patterns"""
    return (np.ascontiguousarray(v, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).reshape(np.shape(v))


def unpack_nibbles(q):
    """packed uint8 [..., K/2] -> nibbles uint8 [..., K] (low nibble = even column)"""
    return np.stack([q & 15, q >> 4], -1).reshape(*q.shape[:-1], -1)


def pack_nibbles(n):
    return (n[..., 0::2] | (n[..., 1::2] << 4)).astype(np.uint8)


_C2 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)   # 2 * e2m1 value


def codes2(q):
    """packed e2m1 [..., K/2] -> int8 [..., K]: twice the value (exact)"""
    return _C2[unpack_nibbles(q)]


# ---- activation quantizers (the image's Triton code, same fp32 operations in the same order) ---------------------------
def nvfp4_quantize(x, fma_cols=0):
    """x fp32 [M, K] (bf16 values) -> packed e2m1 uint8 [M, K/2], e4m3 scale bytes uint8 [M, K/16] (row-major),
    amax fp32 [M].   ops/moe.py _quantize_x + ops/nvfp4.py _quantize_block

    fma_cols: the error term |(q * s) * outer - x| of the columns below it is computed with ONE rounding (a fused
    multiply-subtract), of the others with two (the product rounded first), which is what the image's source says for
    every column (fma_cols = 0). The image compiles its kernels without FMA contraction (mul.rn / sub.rn in the PTX,
    ptxas --fmad=false), but the server's ptxas (the CUDA 13.0 toolkit's: FlashInfer points Triton at it) fuses the
    PACKED pairs (mul.rn.f32x2 + sub.rn.f32x2 -> FFMA2). Whether a kernel's error terms are packed follows from how many
    elements a thread holds: all of them in every token-row quantizer (the fused route, the scatter kernels, the
    stand-alone quantizer at K = 4608, the engine's route3), and in the fused activation kernel the 2,048-column head
    part but not the 256-column tail (decode-sized calls). The two forms agree except in near-tied blocks (about
    6 in 10,000 activation blocks), where the choice then differs. Use X_FMA_COLS / ACT_FMA_COLS for the GB300's
    quantization of token rows / activation rows."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    M, K = x.shape
    fused = (np.arange(K // 16) * 16 < fma_cols)[None, :, None]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        amax = np.abs(x).max(1)
        enc = np.minimum(F32(1536.0) / amax, FP32_MAX).astype(np.float32)
        dec = (F32(1.0) / enc).astype(np.float32)
        outer = (amax * C_1536).astype(np.float32)
        xb = x.reshape(M, K // 16, 16)
        bmax = np.abs(xb).max(2)
        cand = []
        for f in (C_6, F32(0.25)):
            ef = (enc * f).astype(np.float32)
            sb, s = e4m3_rn(np.minimum((bmax * ef[:, None]).astype(np.float32), F32(448.0)))
            inv = np.minimum(F32(1.0) / (s * dec[:, None]).astype(np.float32), FP32_MAX).astype(np.float32)
            nib, val = e2m1_rn((xb * inv[..., None]).astype(np.float32))
            rec = ((val * s[..., None]).astype(np.float32) * outer[:, None, None]).astype(np.float32)
            err = np.abs((rec - xb).astype(np.float32))
            if fma_cols > 0:
                # one rounding: q * s is exact, its product with outer and the difference are exact in fp64
                p = (val.astype(np.float64) * s[..., None].astype(np.float64)) * outer[:, None, None].astype(np.float64)
                err = np.where(fused, np.abs((p - xb.astype(np.float64)).astype(np.float32)), err)
            for _ in range(4):                                   # pairwise tree: (0+1), (2+3), ... (ops/nvfp4.py)
                err = (err[..., 0::2] + err[..., 1::2]).astype(np.float32)
            cand.append((sb, nib, err[..., 0]))
    (b6, n6, e6), (b4, n4, e4) = cand
    ch4 = e4 < e6
    nib = np.where(ch4[..., None], n4, n6)
    return pack_nibbles(nib).reshape(M, K // 2), np.where(ch4, b4, b6).astype(np.uint8), amax.astype(np.float32)


def mxfp8_quantize(x):
    """x fp32 [M, K] -> e4m3 bytes [M, K], ue8m0 exponents uint8 [M, K/32]   (ops/mxfp8.py _mxfp8_block)"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    M, K = x.shape
    xb = x.reshape(M, K // 32, 32)
    raw = (np.abs(xb).max(2) * F32(1.0 / 448.0)).astype(np.float32)
    bits = raw.view(np.int32).astype(np.int64)
    ex = ((bits + 0x007FFFFF) & 0x7F800000) >> 23
    ex = np.where(raw <= F32(2.0 ** -127), 0, np.minimum(ex, 254))
    scale = np.maximum((ex.astype(np.int32) << 23).view(np.float32), F32(2.0 ** -127))
    with np.errstate(over="ignore"):
        inv = np.where(ex == 0, F32(2.0 ** 127), (F32(1.0) / scale).astype(np.float32)).astype(np.float32)
        v = np.clip((xb * inv[..., None]).astype(np.float32), F32(-448.0), F32(448.0))
    return e4m3_rn_signed(v).reshape(M, K), ex.astype(np.uint8)


def rcp_den(den):
    """rcp_rn(1536 * den) in fp32 (ops/moe.py _row_scales, ops/activation.py)"""
    return F32(1.0) / (F32(1536.0) * F32(den))


def row_scale(amax, w_amax, rcp):
    """(amax * w_amax) * rcp, two fp32 multiplications"""
    return ((np.asarray(amax, np.float32) * F32(w_amax)).astype(np.float32) * F32(rcp)).astype(np.float32)


# ---- the activation ------------------------------------------------------------------------------------------------------
_TABLES = {}


def situ_tables(kind="exact"):
    """(GS, U): fp32 tables over all 65,536 bf16 patterns: GS[g] = fl(softcap(g, 4) * sigmoid(g)), U[u] = softcap(u, 25).
    kind "exact": tanh, 2^x and the reciprocal correctly rounded to fp32 in place of tanh.approx / ex2.approx /
    rcp.approx (the kernel structure of ops/activation.py otherwise: mul.rn by -log2(e), add 1, _div_rn)."""
    if kind in _TABLES:
        return _TABLES[kind]
    v = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    with np.errstate(all="ignore"):
        nl2e = np.array([0xBFB8AA3B], dtype=np.uint32).view(np.float32)[0]
        t = (v * nl2e).astype(np.float32)
        e = np.exp2(t.astype(np.float64)).astype(np.float32)
        sig = (F32(1.0) / (e + F32(1.0)).astype(np.float32)).astype(np.float32)
        g = (F32(GATE_CAP) * np.tanh((v * F32(0.25)).astype(np.float32).astype(np.float64)).astype(np.float32)).astype(np.float32)
        q = (v / F32(UP_CAP)).astype(np.float32)                 # _div_rn(x, 25) == the correctly rounded quotient
        u = (F32(UP_CAP) * np.tanh(q.astype(np.float64)).astype(np.float32)).astype(np.float32)
        gs = (g * sig).astype(np.float32)
    _TABLES[kind] = (gs, u)
    return _TABLES[kind]


def situ(gu, gamma, tables=None):
    """gu fp32 [P, 2 I] (bf16 values, columns (gate_i, up_i) interleaved), gamma fp32 [P] -> a fp32 [P, I] (bf16 values):
    bf16(((softcap(g, 4) * sigmoid(g)) * softcap(u, 25)) * gamma)"""
    GS, U = tables if tables is not None else situ_tables()
    gb, ub = bf16_bits(gu[:, 0::2]), bf16_bits(gu[:, 1::2])
    with np.errstate(all="ignore"):
        p = (GS[gb] * U[ub]).astype(np.float32)
        return bf16_rn((p * np.asarray(gamma, np.float32)[:, None]).astype(np.float32))


# ---- exact dot products and accumulation models ----------------------------------------------------------------------------
def rn32(a):
    """int64 (units 2^-FX) -> the int64 of its fp32 rounding (round to nearest even)"""
    return a.astype(np.float32).astype(np.int64)


def rtz32(a):
    """int64 -> truncated to 24 significant bits (round toward zero)"""
    m = np.abs(a)
    bl = np.zeros(m.shape, dtype=np.int64)
    t = m.copy()
    for s in (32, 16, 8, 4, 2, 1):
        big = t >= (np.int64(1) << s)
        bl += np.where(big, s, 0)
        t = np.where(big, t >> s, t)
    bl += (t > 0)
    sh = np.maximum(bl - 24, 0)
    return np.sign(a) * ((m >> sh) << sh)


def fx_to_f32(a):
    """int64 units of 2^-FX -> fp32 (one rounding)"""
    return (a.astype(np.float32) * F32(2.0 ** -FX)).astype(np.float32)


class Nvfp4Matrix:
    """one NVFP4 matrix of an expert in checkpoint layout: q uint8 [N, K/2], s uint8 (e4m3 bytes) [N, K/16]"""

    def __init__(self, q, s):
        self.N, self.K = q.shape[0], q.shape[1] * 2
        assert s.shape == (self.N, self.K // 16) and q.dtype == np.uint8 and s.dtype == np.uint8
        assert int(s.max()) <= 0x7E, "negative or NaN block scale"
        self.c2 = codes2(q).astype(np.float32).reshape(self.N, self.K // 16, 16)      # 2 * code (block sums exact in fp32)
        self.si = E4M3_INT[s]                                                          # scale * 2^9

    def gemm(self, xq, xs, variants=("exact",), segments=None):
        """rows xq uint8 [R, K/2] (packed e2m1), xs uint8 [R, K/16] -> {variant: int64 [N, R]} in units of 2^-20.
        variants: exact | k64_rn | k64_rtz | k16_rn | fast (moe4i -DMOE4I_FAST: k64_rn inside each stream-K segment, the
        segments' fp32 partials summed exactly) | k64i_rn, k64i_rtz (moe4i -DMOE4I_FASTI: every 64-k MMA from a zero
        accumulator, its fp32 result (rounded to nearest / truncated) added as an integer). segments: list of 64-k block indices where a new segment starts in
        every row group, or bool [N / 64, K / 64] (per 64-row group, as the kernel's split produces: seg_starts())"""
        R = xq.shape[0]
        x2 = codes2(xq).astype(np.float32).reshape(R, self.K // 16, 16)
        xi = E4M3_INT[xs]
        acc = {v: np.zeros((self.N, R), dtype=np.int64) for v in variants}
        seg_acc = np.zeros((self.N, R), dtype=np.int64) if "fast" in variants else None
        starts = None
        if "fast" in variants:
            if isinstance(segments, np.ndarray):
                starts = segments.astype(bool)
            else:
                starts = np.zeros((self.N // 64, self.K // 64), dtype=bool)
                starts[:, [c for c in (segments or [0]) if c < self.K // 64]] = True
        for c in range(self.K // 64):
            chunk = np.zeros((self.N, R), dtype=np.int64)
            for b in range(4 * c, 4 * c + 4):
                n4 = np.rint(self.c2[:, b, :] @ x2[:, b, :].T).astype(np.int64)        # 4 * sum(code_w * code_x)
                term = n4 * self.si[:, b][:, None] * xi[:, b][None, :]
                chunk += term
                if "k16_rn" in acc:
                    acc["k16_rn"] = rn32(acc["k16_rn"] + term)
            if "exact" in acc:
                acc["exact"] += chunk
            if "k64_rn" in acc:
                acc["k64_rn"] = rn32(acc["k64_rn"] + chunk)
            if "k64_rtz" in acc:
                acc["k64_rtz"] = rtz32(acc["k64_rtz"] + chunk)
            if "k64i_rn" in acc:
                acc["k64i_rn"] += rn32(chunk)
            if "k64i_rtz" in acc:
                acc["k64i_rtz"] += rtz32(chunk)
            if "fast" in acc:
                m = np.repeat(starts[:, c], 64)
                if c and m.any():
                    acc["fast"][m] += seg_acc[m]
                    seg_acc[m] = 0
                seg_acc = rn32(seg_acc + chunk)
        if "fast" in acc:
            acc["fast"] += seg_acc
        return acc

    def bound(self, xq, xs):
        """(A, gran, M) int64 [N, R], all in units of 2^-20:
        gran  the finest unit of any term of the row (every partial sum of any subset is a multiple of it)
        A     sum of |term| over the whole row: A / gran < 2^24 => EVERY fp32 summation order is exact
        M     max over the 64-k chunks of |exact sum of the chunks before| + sum of |term| inside the chunk:
              M / gran < 2^24 => exact for any accumulation that walks the 64-k MMAs in k order, whatever the order
              (or the alignment window >= 24 bits) INSIDE one MMA: the structure of the GB300's K loop (TRT-LLM kernels
              m128xNx64 / m256xNx64) and of moe4i's fast build"""
        R = xq.shape[0]
        c2 = codes2(xq).astype(np.float32).reshape(R, self.K // 16, 16)
        x2 = np.abs(c2)
        xi = E4M3_INT[xs]
        A = np.zeros((self.N, R), dtype=np.int64)
        M = np.zeros((self.N, R), dtype=np.int64)
        prefix = np.zeros((self.N, R), dtype=np.int64)
        gran = np.full((self.N, R), np.int64(1) << 62, dtype=np.int64)
        for c in range(self.K // 64):
            chunk_abs = np.zeros((self.N, R), dtype=np.int64)
            chunk = np.zeros((self.N, R), dtype=np.int64)
            for b in range(4 * c, 4 * c + 4):
                sw, sx = self.si[:, b][:, None], xi[:, b][None, :]
                n4a = np.rint(np.abs(self.c2[:, b, :]) @ x2[:, b, :].T).astype(np.int64)
                chunk_abs += n4a * sw * sx
                chunk += np.rint(self.c2[:, b, :] @ c2[:, b, :].T).astype(np.int64) * sw * sx
                u = (sw & -sw) * (sx & -sx)                    # lowest set bits: the unit of this block's terms
                gran = np.where((n4a > 0) & (u > 0), np.minimum(gran, u), gran)
            M = np.maximum(M, np.abs(prefix) + chunk_abs)
            A += chunk_abs
            prefix += chunk
        return A, gran, M


class Mxfp8Matrix:
    """one MXFP8 matrix: q uint8 (e4m3 bytes) [N, K], s uint8 (ue8m0 exponents) [N, K/32]"""

    def __init__(self, q, s):
        self.N, self.K = q.shape
        assert s.shape == (self.N, self.K // 32)
        self.v = E4M3[q].reshape(self.N, self.K // 32, 32)             # fp64, exact
        self.e = s.astype(np.int64) - 127

    def gemm(self, xq, xs, variants=("f64",), segments=None):
        """rows xq uint8 [R, K] (e4m3), xs uint8 [R, K/32] -> {variant: [N, R]}:
        f64     fp64 reference (every 32-block partial exact in fp64, summed in fp64)
        k32_rn  fp32: sequential accumulation of exact 32-k partials, one rounding each (an MMA accumulation model;
                MXFP8 block sums are NOT exact in fp32, so the hardware order matters for this format)
        seg     int64 in units of 2^-40: moe4i's MXFP8 path under that model: k32_rn inside each stream-K segment
                (segments: bool [N / 64, K / 64], see seg_starts()), each segment's fp32 partial converted with
                llrint(p * 2^40) and the integers added
        int     int64 in units of 2^-40: moe4i -DMOE4I_FASTI under that model: every 32-k MMA from a zero accumulator,
                its fp32 result converted with llrint(p * 2^40) and the integers added"""
        R = xq.shape[0]
        xv = E4M3[xq].reshape(R, self.K // 32, 32)
        xe = xs.astype(np.int64) - 127
        out = {}
        if "f64" in variants:
            out["f64"] = np.zeros((self.N, R), dtype=np.float64)
        if "k32_rn" in variants:
            out["k32_rn"] = np.zeros((self.N, R), dtype=np.float32)
        if "int" in variants:
            out["int"] = np.zeros((self.N, R), dtype=np.int64)
        if "seg" in variants:
            out["seg"] = np.zeros((self.N, R), dtype=np.int64)
            seg = np.zeros((self.N, R), dtype=np.float32)
            starts = segments.astype(bool) if segments is not None else None
            if starts is None:
                starts = np.zeros((self.N // 64, self.K // 64), dtype=bool)
                starts[:, 0] = True
        fx = lambda p: np.rint((p * F32(2.0 ** 40)).astype(np.float64)).astype(np.int64)
        for b in range(self.K // 32):
            part = (self.v[:, b, :] @ xv[:, b, :].T) * np.exp2((self.e[:, b][:, None] + xe[:, b][None, :]).astype(np.float64))
            if "f64" in out:
                out["f64"] += part
            if "k32_rn" in out:
                out["k32_rn"] = (out["k32_rn"].astype(np.float64) + part).astype(np.float32)
            if "int" in out:
                out["int"] += fx(part.astype(np.float32))
            if "seg" in out:
                if b % 2 == 0 and b:
                    m = np.repeat(starts[:, b // 2], 64)
                    if m.any():
                        out["seg"][m] += fx(seg[m])
                        seg[m] = 0
                seg = (seg.astype(np.float64) + part).astype(np.float32)
        if "seg" in out:
            out["seg"] += fx(seg)
        return out


def mx_fx_to_f32(a):
    """int64 units of 2^-40 -> fp32"""
    return (a.astype(np.float32) * F32(2.0 ** -40)).astype(np.float32)


# ---- the kernel's plan and stream-K split (to reproduce its segment boundaries) -------------------------------------------
def kernel_plan(ids, nb, fpp=16):
    """moe4i's plan: [(local expert, [picks])] per virtual expert: experts ascending, an expert's picks (row * 8 +
    slot) in row order, in groups of fpp"""
    ids = np.asarray(ids).reshape(-1, TOPK)
    plan = []
    for e in range(nb):
        pk = [r * TOPK + int(np.nonzero(ids[r] == e)[0][0]) for r in range(ids.shape[0]) if (ids[r] == e).any()]
        for f in range(0, len(pk), fpp):
            plan.append((e, pk[f:f + fpp]))
    return plan


def seg_starts(v, kbn, nvirt, nw, minu=1, groups=72):
    """bool [groups, kbn]: the 64-k blocks of virtual expert v at which a warp's contiguous range starts (a new fp32
    partial): the first block of every row group and every unit index that is a multiple of the warps' quota"""
    upe = groups * kbn
    q = max(-(-(nvirt * upe) // nw), minu)
    u = (v * upe + np.arange(upe)).reshape(groups, kbn)
    st = (u % q) == 0
    st[:, 0] = True
    return st


# ---- one expert, end to end ---------------------------------------------------------------------------------------------------
class Nvfp4Expert:
    """official checkpoint tensors of one NVFP4 expert (checkpoint layout, numpy)"""

    def __init__(self, w13, s13, a13, w2, s2, a2, den13, den2):
        self.W13, self.W2 = Nvfp4Matrix(w13, s13), Nvfp4Matrix(w2, s2)
        assert (self.W13.N, self.W13.K, self.W2.N, self.W2.K) == (N13, H, H, I)
        self.a13, self.a2 = F32(a13), F32(a2)
        self.rcp13, self.rcp2 = rcp_den(den13), rcp_den(den2)

    def forward(self, x, gamma, variant="exact", tables=None, xquant=None, segments=None, keep=False):
        """x fp32 [R, H] (bf16 values), gamma fp32 [R] -> d fp32 [R, H]: the expert's bf16 down output per row
        (what the GEMM hands to the combine). variant: the accumulation model of both GEMMs.
        xquant: (xq, xs, xamax) to reuse a quantization of x. keep: also return the intermediate stages."""
        xq, xs, xa = xquant if xquant is not None else nvfp4_quantize(x, X_FMA_COLS)
        acc1 = self.W13.gemm(xq, xs, (variant,), segments)[variant]                    # [N13, R]
        rs1 = row_scale(xa, self.a13, self.rcp13)
        gu = bf16_rn((fx_to_f32(acc1).T * rs1[:, None]).astype(np.float32))            # [R, N13]
        a = situ(gu, gamma, tables)
        aq, as_, aa = nvfp4_quantize(a, ACT_FMA_COLS)
        acc2 = self.W2.gemm(aq, as_, (variant,), segments)[variant]
        rs2 = row_scale(aa, self.a2, self.rcp2)
        d = bf16_rn((fx_to_f32(acc2).T * rs2[:, None]).astype(np.float32))
        if keep:
            return d, dict(xq=xq, xs=xs, xa=xa, acc1=acc1.T.copy(), rs1=rs1, gu=gu, a=a, aq=aq, as_=as_, aa=aa,
                           acc2=acc2.T.copy(), rs2=rs2)
        return d

    def down_from(self, aq, as_, aa, variant="exact", segments=None):
        """the down projection alone from a given quantized activation (stage-local comparisons)"""
        acc2 = self.W2.gemm(aq, as_, (variant,), segments)[variant]
        rs2 = row_scale(aa, self.a2, self.rcp2)
        return bf16_rn((fx_to_f32(acc2).T * rs2[:, None]).astype(np.float32)), acc2.T.copy()


class Mxfp8Expert:
    """official checkpoint tensors of one MXFP8 expert (layers 40-47). MXFP8 block sums are not exactly representable
    in fp32, so the accumulation order is part of the result on any hardware. variant: f64 (the fp64 sum rounded once:
    the ideal), k32_rn (sequential fp32 accumulation over 32-k blocks: one tensor-core order), seg (the same inside
    stream-K segments of `segments` 64-k blocks, partials merged exactly: another order, moe4i's)"""

    def __init__(self, w13, s13, w2, s2):
        self.W13, self.W2 = Mxfp8Matrix(w13, s13), Mxfp8Matrix(w2, s2)

    def _sum(self, M, q, s, variant, segments):
        if variant == "f64":
            return M.gemm(q, s, ("f64",))["f64"].astype(np.float32)
        if variant == "k32_rn":
            return M.gemm(q, s, ("k32_rn",))["k32_rn"]
        st = np.zeros((M.N // 64, M.K // 64), dtype=bool)
        st[:, list(range(0, M.K // 64, segments))] = True
        return mx_fx_to_f32(M.gemm(q, s, ("seg",), st)["seg"])

    def forward(self, x, gamma, variant="k32_rn", tables=None, segments=9, keep=False):
        xq, xs = mxfp8_quantize(x)
        gu = bf16_rn(self._sum(self.W13, xq, xs, variant, segments).T)
        a = situ(gu, gamma, tables)
        aq, as_ = mxfp8_quantize(a)
        d = bf16_rn(self._sum(self.W2, aq, as_, variant, segments).T)
        if keep:
            return d, dict(gu=gu, a=a, aq=aq, as_=as_)
        return d


def combine_official(d_slots):
    """d_slots: list (slot order) of fp32 [H] bf16-valued rows (None: the slot is not local) -> bf16 row as fp32:
    the image's _combine_kernel / ink2 combine2: fp32 adds in slot order, one rounding"""
    acc = np.zeros(H, dtype=np.float32)
    for d in d_slots:
        if d is not None:
            acc = (acc + d).astype(np.float32)
    return bf16_rn(acc)


def combine_band(d_gb, d_band):
    """combine2 with the band's partial as `extra`: the GB300 slots in slot order, then the band partial (itself the
    fp32 sum of the band's slots in slot order, moe4i fin)"""
    acc = np.zeros(H, dtype=np.float32)
    for d in d_gb:
        if d is not None:
            acc = (acc + d).astype(np.float32)
    part = np.zeros(H, dtype=np.float32)
    for d in d_band:
        if d is not None:
            part = (part + d).astype(np.float32)
    return bf16_rn((acc + part).astype(np.float32)), part


# ---- the moe4i chain, stage by stage (what the kernels' scratch must hold) ---------------------------------------------------
MAXP = 512


class RefBand:
    """reference matrices of a layer's band experts (ckpt.Ckpt.expert dicts, one format)"""

    def __init__(self, raws):
        self.fmt = 0 if raws[0]["fmt"] == "nvfp4" else 1
        self.nb = len(raws)
        if self.fmt == 0:
            self.M = [(Nvfp4Matrix(r["w13"], r["s13"]), Nvfp4Matrix(r["w2"], r["s2"])) for r in raws]
            self.a13 = np.array([r["a13"] for r in raws], dtype=np.float32)
            self.a2 = np.array([r["a2"] for r in raws], dtype=np.float32)
            self.rcp13, self.rcp2 = rcp_den(raws[0]["den13"]), rcp_den(raws[0]["den2"])
        else:
            self.M = [(Mxfp8Matrix(r["w13"], r["s13"]), Mxfp8Matrix(r["w2"], r["s2"])) for r in raws]
            self.a13 = self.a2 = None
            self.rcp13 = self.rcp2 = F32(0.0)


def kernel_call(band, x, ids, gam, exact=True, nw=48, minu=1, fpp=16, tables=None, round_bf16=True, R=None, xquant=None,
                x_fma=None, act_fma=None, fasti=False):
    """moe4i's chain in numpy. band: RefBand; x fp32 [Rmax, H] (bf16 values); ids int [Rmax, 8] local band ids (-1: not in
    the band); gam fp32 [Rmax, 8]; exact: the default build (False: -DMOE4I_FAST under the emulator's MMA model, needs
    the stream warps nw = grid * 8 and minu to reproduce the split; MXFP8 always uses that model); R: live rows (rows
    word); fasti: the -DMOE4I_FASTI build under the emulator's MMA model (one rounding per MMA; no split to
    reproduce: its sums do not depend on it); x_fma / act_fma: the kernel's MOE4I_X_FMA_COLS / MOE4I_ACT_FMA_COLS (default: X_FMA_COLS / ACT_FMA_COLS, the
    GB300's forms; 0: the unfused error term everywhere). Returns per stage: xq (values, scales[, amax]), gu int64 [512, 4608] (fixed point), gub [512, 4608] the bf16
    gate/up outputs, a [512, 2304] the bf16 activations, aq / as_ / rs2, ds int64, d [512, 4608] the bf16 down outputs,
    out fp32 [Rmax, 4608], picks (sorted), plan."""
    fmt = band.fmt
    ids = np.asarray(ids)
    R = ids.shape[0] if R is None else R
    ids = np.where(np.arange(ids.shape[0])[:, None] < R, ids, -1)
    plan = kernel_plan(ids, band.nb, fpp)
    nv = len(plan)
    x_fma = X_FMA_COLS if x_fma is None else x_fma
    act_fma = ACT_FMA_COLS if act_fma is None else act_fma
    xq = xquant if xquant is not None else (nvfp4_quantize(x, x_fma) if fmt == 0 else mxfp8_quantize(x))

    def gemm(M, q, s, v, kbn):
        if fmt == 0:
            if exact:
                return M.gemm(q, s, ("exact",))["exact"]
            if fasti:
                return M.gemm(q, s, ("k64i_rn",))["k64i_rn"]
            return M.gemm(q, s, ("fast",), seg_starts(v, kbn, nv, nw, minu))["fast"]
        if fasti:
            return M.gemm(q, s, ("int",))["int"]
        return M.gemm(q, s, ("seg",), seg_starts(v, kbn, nv, nw, minu))["seg"]

    tofl = fx_to_f32 if fmt == 0 else mx_fx_to_f32
    gu = np.zeros((MAXP, H), np.int64)
    for v, (e, picks) in enumerate(plan):
        rows = [p // TOPK for p in picks]
        gu[picks] = gemm(band.M[e][0], xq[0][rows], xq[1][rows], v, H // 64).T
    picks_all = sorted(p for _, pk in plan for p in pk)
    gub = np.zeros((MAXP, H), np.float32)
    a_all = np.zeros((MAXP, I), np.float32)
    aq = np.zeros((MAXP, I // 2 if fmt == 0 else I), np.uint8)
    as_ = np.zeros((MAXP, I // 16 if fmt == 0 else I // 32), np.uint8)
    rs2 = np.zeros(MAXP, np.float32)
    if picks_all:
        pk = np.array(picks_all)
        ee = ids.reshape(-1)[pk]
        g = tofl(gu[pk])
        if fmt == 0:
            rs1 = (xq[2][pk // TOPK] * band.a13[ee]).astype(np.float32) * band.rcp13
            g = (g * rs1.astype(np.float32)[:, None]).astype(np.float32)
        gub[pk] = bf16_rn(g)
        a_all[pk] = situ(gub[pk], np.asarray(gam, np.float32).reshape(-1)[pk], tables)
        if fmt == 0:
            q, s, aa = nvfp4_quantize(a_all[pk], act_fma)
            rs2[pk] = ((aa * band.a2[ee]).astype(np.float32) * band.rcp2).astype(np.float32)
        else:
            q, s = mxfp8_quantize(a_all[pk])
        aq[pk], as_[pk] = q, s
    ds = np.zeros((MAXP, H), np.int64)
    for v, (e, picks) in enumerate(plan):
        ds[picks] = gemm(band.M[e][1], aq[picks], as_[picks], v, I // 64).T
    d = np.zeros((MAXP, H), np.float32)
    if picks_all:
        dd = tofl(ds[pk])
        if fmt == 0:
            dd = (dd * rs2[pk][:, None]).astype(np.float32)
        d[pk] = bf16_rn(dd) if round_bf16 else dd
    out = np.zeros((ids.shape[0], H), np.float32)
    for r in range(R):
        acc = np.zeros(H, np.float32)
        for k in range(TOPK):
            if 0 <= ids[r, k] < band.nb:
                acc = (acc + d[r * TOPK + k]).astype(np.float32)
        out[r] = acc
    return dict(xq=xq, gu=gu, gub=gub, a=a_all, aq=aq, as_=as_, rs2=rs2, ds=ds, d=d, out=out, picks=picks_all, plan=plan)
