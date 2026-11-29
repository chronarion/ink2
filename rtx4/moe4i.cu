// moe4i: the RTX PRO 6000 (sm_120a) band of OFFICIAL Inkling 2 Small experts ("band4"), decode shape.
//
// The experts keep the published checkpoint's weights bit for bit: NVFP4 on layers 0-39 (e2m1 values, e4m3 scale per 16
// inputs, per-expert fp32 amax and a per-layer outer-scale denominator) and MXFP8 on layers 40-47 (e4m3 values, ue8m0
// scale per 32). Only the byte order changes at load (moe4i.py pack_*): units of 64 output rows x 64 inputs in the
// register order of the sm_120 block-scaled MMA, each unit's scales after its values (same byte count as the checkpoint:
// 17,915,904 B per NVFP4 expert, 32,845,824 B per MXFP8 expert).
//
// Numerics = the GB300 path of the vLLM image (ops/moe.py, ops/nvfp4.py, ops/mxfp8.py, ops/activation.py, the TRT-LLM
// batched GEMM); ref4.py states the formulas operation for operation:
//   x row -> NVFP4 ("fouroversix_mae", row amax / 1536 outer scale) | MXFP8          (prep; or done by route3 on the GB300)
//   gate/up = bf16( S1 * ((x_amax * w13_amax) * rcp_rn(1536 * den13)) )     S1 = sum (qx sx)(qw sw)        (MXFP8: bf16(S1))
//   a       = bf16(((softcap(g, 4) * sigmoid(g)) * softcap(u, 25)) * gamma)                     (vLLM _situ, same PTX)
//   a row  -> NVFP4 (row amax of a) | MXFP8, as vLLM's swiglu_quantize
//   down    = bf16( S2 * ((a_amax * w2_amax) * rcp_rn(1536 * den2)) )                                    (MXFP8: bf16(S2))
//   out[r]  = sum over the row's band slots, in slot order, of down (fp32)             -> combine2's `extra`
// The quantizers' 4-vs-6 choice compares sums of |(q * s) * outer - x|. The image writes a multiply and a subtract and
// compiles without FMA contraction, but the server's assembler (the CUDA 13.0 ptxas FlashInfer points Triton at) fuses
// them wherever the compiler packed two floats into one instruction: in every row quantizer (all 4,608 input columns)
// and, for decode-sized calls, in the first 2,048 of an activation row's 2,304 columns; the last 256 stay unfused. In
// near-tied blocks (about 6 in 10,000 activation blocks) the two forms can choose differently, so this file follows
// the GB300's binary: MOE4I_X_FMA_COLS (4608) and MOE4I_ACT_FMA_COLS (2048) are the columns below which the error
// term is fused; 0 gives the unfused IEEE form of the image's source everywhere.
// Every PRODUCT is the official one. The sums:
//   * NVFP4, default build ("exact"): the block-scaled FP4 MMA (mma.sync kind::mxf4nvf4, 4 scales per 64 k) is run once
//     per 16-k scale block with the other three scales of the activation zeroed and a zero accumulator, so one MMA result
//     is (sum of <= 16 code products, a multiple of 1/4 below 2^10) x (two e4m3 scales): at most 20 significant bits,
//     exact in fp32 whatever the tensor core's internal order. The results are added as 64-bit integers (units of
//     2^-20: every term is an integer multiple of it and a whole dot product stays below 2^56). S1 / S2 are therefore
//     the EXACT dot products, rounded once to fp32: the same value on any hardware, independent of the stream-K split,
//     of the batch and of the call (bit-reproducible on a CPU: ref4.py).
//   * -DMOE4I_FAST: one MMA per 64 k with all four scales, fp32 accumulation inside the tensor core along a warp's
//     contiguous k range; the warps' partials meet as 64-bit integers (moe3i's deterministic stream-K sums). Same
//     products, hardware summation order; a quarter of the MMAs.
//   * -DMOE4I_FASTI: one MMA per 64 k as the fast build, but every MMA starts from a zero accumulator and its result
//     joins a 64-bit integer sum (MXFP8: every 32-k MMA likewise). A sum is then a fixed function of the row and the
//     expert: independent of the stream-K split and so of the other rows of the call, by construction (the fast build
//     is independent of them only where its partial sums are exactly representable, which is every sum seen on
//     ordinary rows). Costs a float-to-integer conversion per MMA result.
//   * MXFP8 (layers 40-47): e4m3 x e4m3 products with power-of-two block scales are not exactly summable in fp32, so
//     this format always accumulates in the tensor core (mma.sync kind::mxf8f6f4), partials merged as 64-bit integers.
//
// Structure (moe3i's): per-block plan of the call's picks grouped by band expert, stream-K over units with cp.async
// rings, an expert's picks as the n side of the MMA (<= 16 per weight pass), PDL chain
//     prep -> A (gate + up) -> act (bf16, SiTU, requant) -> B (down) -> fin
// Scratch self-cleans (gu by act, ds by fin). One CUDA graph serves every row count (device word `rows`).
// Build: -DMOE4I_FAST / -DMOE4I_FASTI (above); -DMOE4I_FPP=8 (one n8 fragment per weight pass); -DMOE4I_S4 / C4 / S8 / C8 (ring stages
// and stream blocks per SM for NVFP4 / MXFP8); -DMOE4I_L2_EVICT (L2 evict-first hint on the weight stream);
// -DMOE4I_HOST (CPU emulation of this file: host/cuda_host.h).
#ifdef MOE4I_HOST
#include "host/cuda_host.h"
#else
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <vector>
#define B4_SHARED __shared__
#endif
#include <type_traits>

namespace {

constexpr int H = 4608, I = 2304, N13 = 2 * I, TOPK = 8, MAXR = 64, MAXP = MAXR * TOPK, NBMAX = 256;
constexpr int WPB = 8, NT = WPB * 32;
#ifndef MOE4I_FPP
#define MOE4I_FPP 16
#endif
constexpr int FPP = MOE4I_FPP, FR = FPP / 8;           // picks per weight pass, n8 fragments
static_assert(FPP == 8 || FPP == 16, "MOE4I_FPP");
constexpr int MAXV = NBMAX + MAXP / FPP;               // virtual experts (expert, FPP-pick group) per call
constexpr int G = H / 64;                              // 64-row groups of both matrices (gate/up 4608 rows, down 4608)
constexpr int KB13 = H / 64, KB2 = I / 64;             // 64-input blocks: gate/up 72, down 36
constexpr int HC = H / 128;
constexpr int QT = 288;                                // prep block: 288 threads x 16 values = one 4608 row
constexpr int AT = 160;                                // act block: 144 threads x 16 values = one 2304 row
constexpr float FP32_MAX = 3.4028234663852886e38f;
constexpr float GATE_CAP = 4.0f, UP_CAP = 25.0f;       // config mlp_gate_softcap / mlp_up_softcap
#ifndef MOE4I_X_FMA_COLS
#define MOE4I_X_FMA_COLS 4608
#endif
#ifndef MOE4I_ACT_FMA_COLS
#define MOE4I_ACT_FMA_COLS 2048
#endif
constexpr int X_FMA_COLS = MOE4I_X_FMA_COLS, ACT_FMA_COLS = MOE4I_ACT_FMA_COLS;   // fused error terms below (see the header)
static_assert(NT == NBMAX, "one plan thread per band expert");
static_assert(N13 == H, "both matrices have 4608 output rows");
#if defined(MOE4I_FASTI)
constexpr bool EXACT = false, FASTI = true;
#elif defined(MOE4I_FAST)
constexpr bool EXACT = false, FASTI = false;
#else
constexpr bool EXACT = true, FASTI = false;
#endif

enum { NVFP4 = 0, MXFP8 = 1 };
template <int F> struct Fm;
// NVFP4 unit: 4 tiles (16 rows x 64 k) x 512 B, then 4 x 16 rows x 4 e4m3. Sums in units of 2^-20 (exact).
template <> struct Fm<NVFP4>
{
    static constexpr int UB = 2304, DB = 2048;
    __host__ __device__ static constexpr int qs(int K) { return K / 2; }   // activation row: bytes of values, of scales
    __host__ __device__ static constexpr int ss(int K) { return K / 16; }
    static constexpr float FXS = 1048576.0f, FXI = 9.5367431640625e-07f;           // 2^20, 2^-20
};
// MXFP8 unit: 2 k-halves x 4 tiles (16 rows x 32 k) x 512 B, then 8 x 16 ue8m0. Sums in units of 2^-40 (partials
// below 2^-16 lose bits that are far below the fp32 result's last place; range +-2^23).
template <> struct Fm<MXFP8>
{
    static constexpr int UB = 4224, DB = 4096;
    __host__ __device__ static constexpr int qs(int K) { return K; }
    __host__ __device__ static constexpr int ss(int K) { return K / 32; }
    static constexpr float FXS = 1099511627776.0f, FXI = 9.094947017729282e-13f;   // 2^40, 2^-40
};

#ifndef MOE4I_S4
#define MOE4I_S4 2             // NVFP4 ring stages per warp
#endif
#ifndef MOE4I_C4
#define MOE4I_C4 2             // NVFP4 stream blocks per SM
#endif
#ifndef MOE4I_S8
#define MOE4I_S8 2
#endif
#ifndef MOE4I_C8
#define MOE4I_C8 1
#endif
template <int F> struct Cfg;
template <> struct Cfg<NVFP4> { static constexpr int S = MOE4I_S4, C = MOE4I_C4; };
template <> struct Cfg<MXFP8> { static constexpr int S = MOE4I_S8, C = MOE4I_C8; };
#ifdef MOE4I_HOST
constexpr int RING_BYTES_MAX = WPB * (Fm<NVFP4>::UB * MOE4I_S4 > Fm<MXFP8>::UB * MOE4I_S8 ? Fm<NVFP4>::UB * MOE4I_S4 : Fm<MXFP8>::UB * MOE4I_S8);
#endif

typedef unsigned long long acc_t;                      // a sum: 64-bit fixed point (two's complement)

#ifndef MOE4I_HOST
#define B4_DYN_SMEM(name) extern __shared__ __align__(16) uint32_t name[]
// ---- PTX helpers ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
// weights are streamed once per call: -DMOE4I_L2_EVICT marks their L2 lines evict-first (to be measured; the default
// is moe3i's plain cp.async, which is what runs in production today)
__device__ __forceinline__ uint64_t evict_first()
{
#ifdef MOE4I_L2_EVICT
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0;
#endif
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint64_t pol)
{
#ifdef MOE4I_L2_EVICT
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
#else
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
#endif
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t ldg32(const uint8_t* p) { return __ldg((const uint32_t*) p); }

// D[16 x 8] = (A * SFA)[16 x 64] (e2m1 weights, ue4m3 per 16) x (B * SFB)[64 x 8] (e2m1 activations, ue4m3 per 16) + C.
// Fragments (cute/atom/mma_traits_sm120.hpp, SM120_16x8x64_TN_VS): lane (g = lane / 4, t = lane % 4) holds
// a0 = row g, k 8t..8t+7; a1 = row g + 8; a2 = row g, k 32 + 8t..; a3 = row g + 8, k 32 + 8t.. (nibble j = k + j);
// b0 = column g, k 8t..8t+7; b1 = column g, k 32 + 8t..; sfa = the 4 scales (byte b = k block b) of row g + 8 (lane & 1);
// sfb = the 4 scales of column g; d0, d1 = (row g, columns 2t, 2t + 1), d2, d3 = row g + 8. Byte / thread selectors 0.
__device__ __forceinline__ void mma_nvf4(float* d, const uint4& a, uint32_t b0, uint32_t b1, const float* c, uint32_t sfa,
                                         uint32_t sfb)
{
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}
// D[16 x 8] = (A * SFA)[16 x 32] (e4m3, ue8m0 per 32) x (B * SFB)[32 x 8] + C. a0 = row g, k 4t..4t+3; a1 = row g + 8;
// a2 = row g, k 16 + 4t..; a3 = row g + 8, k 16 + 4t..; b0 = column g, k 4t..; b1 = column g, k 16 + 4t..; scales in
// byte 0 (row g + 8 (lane & 1) / column g).
__device__ __forceinline__ void mma_mxf8(float* d, const uint4& a, uint32_t b0, uint32_t b1, const float* c, uint32_t sfa,
                                         uint32_t sfb)
{
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ uint32_t e4m3_byte(float v) { return (uint32_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float e4m3_val(uint32_t b)
{
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) b, __NV_E4M3);
    return __half2float(__half(h));
}
// e2m1x2 byte of (lo, hi): lo in the low nibble (cvt.rn.satfinite.e2m1x2.f32 d, hi, lo), as vLLM's _pack_roundtrip
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi)
{
    uint32_t r;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}
// Inkling's activation (vllm/models/inkling2/ops/activation.py _sigmoid_approx / _softcap): the same PTX
__device__ __forceinline__ float sigmoid_approx(float x)
{
    float r;
    asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
        "rcp.approx.ftz.f32 %0, t; }" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float tanh_approx(float x)
{
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
#else
#define B4_DYN_SMEM(name) static uint32_t name[RING_BYTES_MAX / 4]; b4host::S().smem_base = (char*) name
#endif

// ---- fixed-point sums ------------------------------------------------------------------------------------------------------
template <int F> __device__ __forceinline__ long long f2fx(float v) { return __float2ll_rn(__fmul_rn(v, Fm<F>::FXS)); }
template <int F> __device__ __forceinline__ float fx2f(acc_t a) { return __fmul_rn(__ll2float_rn((long long) a), Fm<F>::FXI); }

// ---- vLLM's quantizers (ops/nvfp4.py _quantize_block, ops/mxfp8.py _mxfp8_block), same IEEE operations ------------------
// value of an e2m1 nibble (exact): magnitudes x 2 = 0 1 2 3 4 6 8 12
__device__ __forceinline__ float e2m1_val(uint32_t nib)
{
    const float m = (float) ((0xC8643210u >> (4 * (nib & 7))) & 15u) * 0.5f;
    return (nib & 8) ? -m : m;
}
// reconstruction error of one value: q * s is exact; fused: one rounding of (q * s) * outer - x, as the GB300's packed
// FFMA2 computes it; else the product is rounded before the subtraction
__device__ __forceinline__ float rec_err(uint32_t nib, float scale, float outer, float x, bool fused)
{
    const float r = __fmul_rn(e2m1_val(nib), scale);
    return fabsf(fused ? __fmaf_rn(r, outer, -x) : __fsub_rn(__fmul_rn(r, outer), x));
}
// one 16-block of NVFP4 with the fouroversix_mae rule: 8 packed bytes (w0, w1) and the e4m3 scale byte
__device__ __forceinline__ void nv4_block(const float (&x)[16], float enc, float dec, float outer, bool fused,
                                          uint32_t& w0, uint32_t& w1, uint32_t& sbyte)
{
    float bm = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) bm = fmaxf(bm, fabsf(x[j]));
    const float s6 = e4m3_val(e4m3_byte(fminf(__fmul_rn(bm, __fmul_rn(enc, (float) (1.0 / 6.0))), 448.f)));
    const float s4 = e4m3_val(e4m3_byte(fminf(__fmul_rn(bm, __fmul_rn(enc, 0.25f)), 448.f)));
    const float i6 = fminf(__fdiv_rn(1.f, __fmul_rn(s6, dec)), FP32_MAX);
    const float i4 = fminf(__fdiv_rn(1.f, __fmul_rn(s4, dec)), FP32_MAX);
    uint32_t p6[8], p4[8];
    float e6[8], e4[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        p6[k] = e2m1x2(__fmul_rn(x[2 * k], i6), __fmul_rn(x[2 * k + 1], i6));
        p4[k] = e2m1x2(__fmul_rn(x[2 * k], i4), __fmul_rn(x[2 * k + 1], i4));
        e6[k] = __fadd_rn(rec_err(p6[k] & 15u, s6, outer, x[2 * k], fused), rec_err(p6[k] >> 4, s6, outer, x[2 * k + 1], fused));
        e4[k] = __fadd_rn(rec_err(p4[k] & 15u, s4, outer, x[2 * k], fused), rec_err(p4[k] >> 4, s4, outer, x[2 * k + 1], fused));
    }
    // pairwise sums of adjacent pairs (vLLM's _block_error / _candidate tree)
    const float E6 = __fadd_rn(__fadd_rn(__fadd_rn(e6[0], e6[1]), __fadd_rn(e6[2], e6[3])),
                               __fadd_rn(__fadd_rn(e6[4], e6[5]), __fadd_rn(e6[6], e6[7])));
    const float E4 = __fadd_rn(__fadd_rn(__fadd_rn(e4[0], e4[1]), __fadd_rn(e4[2], e4[3])),
                               __fadd_rn(__fadd_rn(e4[4], e4[5]), __fadd_rn(e4[6], e4[7])));
    const bool c4 = E4 < E6;
    uint32_t p[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = c4 ? p4[k] : p6[k];
    w0 = p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24);
    w1 = p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24);
    sbyte = e4m3_byte(c4 ? s4 : s6);
}
// the per-row NVFP4 scales of a row with amax `amax` (vLLM: encoder, decoder, outer)
__device__ __forceinline__ void nv4_row_scales(float amax, float& enc, float& dec, float& outer)
{
    enc = fminf(__fdiv_rn(1536.f, amax), FP32_MAX);
    dec = __fdiv_rn(1.f, enc);
    outer = __fmul_rn(amax, (float) (1.0 / 1536.0));
}
// half (16 values) of an MXFP8 32-block; the partner lane (lane ^ 1) holds the other half and must call too (every lane
// of the warp calls: shuffle). 16 e4m3 bytes and the ue8m0 exponent.
__device__ __forceinline__ void mx8_half(const float (&x)[16], uint4& out, uint32_t& expo)
{
    float m = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(x[j]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    const float raw = __fmul_rn(m, (float) (1.0 / 448.0));
    const float min_scale = 0x1p-127f;
    int ex = ((__float_as_int(raw) + 0x007FFFFF) & 0x7F800000) >> 23;
    ex = raw <= min_scale ? 0 : min(ex, 254);
    if (raw != raw) ex = 255;
    float scale = fmaxf(__int_as_float(ex << 23), min_scale);
    float inv = ex == 0 ? 0x1p127f : __frcp_rn(scale);
    if (ex == 255) inv = 0.f;
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const float v = fminf(fmaxf(__fmul_rn(x[j], inv), -448.f), 448.f);
        w[j >> 2] |= e4m3_byte(v) << (8 * (j & 3));
    }
    out = make_uint4(w[0], w[1], w[2], w[3]);
    expo = (uint32_t) ex;
}

// ---- Inkling's activation (vllm/models/inkling2/ops/activation.py _situ) ---------------------------------------------
__device__ __forceinline__ float softcap4(float x) { return __fmul_rn(GATE_CAP, tanh_approx(__fmul_rn(x, 0.25f))); }
__device__ __forceinline__ float softcap25(float x)
{
    float q = __fmul_rn(x, (float) (1.0 / 25.0));                          // _div_rn(x, 25): exact for every fp32 x
    const float res = fmaxf(__fmaf_rn(q, 25.0f, -x), -FP32_MAX);
    q = __fmaf_rn(-res, (float) (1.0 / 25.0), q);
    return __fmul_rn(UP_CAP, tanh_approx(q));
}
// g, u: the bf16 gate / up GEMM outputs (as fp32); returns the fp32 value of the bf16 activation. lut: optional tables
// over the 65,536 bf16 patterns (GS[g] = fl(softcap4(g) * sigmoid(g)), then U[u] = softcap25(u)), e.g. dumped from the
// GB300 if the two GPUs' .approx instructions ever differ (moe4i.py situ_lut).
__device__ __forceinline__ float situ(float g, float u, float gamma, const float* lut)
{
    float gs, uu;
    if (lut)
    {
        gs = __ldg(lut + (__float_as_uint(g) >> 16));
        uu = __ldg(lut + 65536 + (__float_as_uint(u) >> 16));
    }
    else
    {
        const float s = sigmoid_approx(g);
        gs = __fmul_rn(softcap4(g), s);
        uu = softcap25(u);
    }
    return bf16r(__fmul_rn(__fmul_rn(gs, uu), gamma));
}

__device__ __forceinline__ int nrows(const int* rows_dev, int rmax)
{
    if (!rows_dev) return rmax;
    const int r = *(volatile const int*) rows_dev;
    return r < 0 ? 0 : (r > rmax ? rmax : r);
}
__device__ __forceinline__ float warp_max(float v)
{
    #pragma unroll
    for (int i = 16; i; i >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, i));
    return v;
}

struct Tabs
{
    const int64_t* w13;     // [nb] device pointers: packed gate/up matrix (5184 units)
    const int64_t* w2;      // [nb] packed down matrix (2592 units)
    const float* a13;       // [nb] NVFP4 w13_weight_amax
    const float* a2;        // [nb] w2_weight_amax
    float rcp13, rcp2;      // rcp_rn(1536 * w13 / w2 outer-scale denominator), NVFP4
    const float* lut;       // SiTU tables [2][65536] or null (PTX .approx)
};
struct Scr
{
    uint8_t* xq;    // [MAXR][H]     quantized x rows (NVFP4: H / 2 bytes used, stride H / 2)
    uint8_t* xs;    // [MAXR][H/16]  their scales, row-major (MXFP8: H / 32)
    float* xa;      // [MAXR]        row amax (NVFP4)
    acc_t* gu;      // [MAXP][N13]   gate/up sums (zero between calls)
    uint8_t* aq;    // [MAXP][I]     quantized activations per pick (NVFP4: I / 2)
    uint8_t* as;    // [MAXP][I/16]  their scales (MXFP8: I / 32)
    float* rs2;     // [MAXP]        down row scale (NVFP4)
    acc_t* ds;      // [MAXP][H]     down sums (zero between calls)
};

// ---- the plan: picks of the call grouped by band expert (moe3i's) ----------------------------------------------------
// pick i = row * 8 + slot, valid when 0 <= ids[i] < nb. Experts in increasing local id, the picks of one expert in row
// order (deterministic: every block builds the same plan); an expert with c picks is ceil(c / FPP) virtual experts.
struct Plan
{
    int nv, np;
    unsigned long long rows[NBMAX];
    short offs[NBMAX];
    short ve[MAXV], voff[MAXV];
    unsigned char vcnt[MAXV];
    short plist[MAXP];
    int wsum[WPB];
};
__device__ void make_plan(const int* __restrict__ ids, int R, int nb, Plan& pl)
{
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, P = R * TOPK;
    pl.rows[t] = 0ull;
    __syncthreads();
    for (int i = t; i < P; i += NT)
    {
        const int e = ids[i];
        if ((unsigned) e < (unsigned) nb) atomicOr(&pl.rows[e], 1ull << (i / TOPK));
    }
    __syncthreads();
    const int c = __popcll(pl.rows[t]), nvt = (c + FPP - 1) / FPP, pk = c | (nvt << 16);
    int inc = pk;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1)
    {
        const int y = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += y;
    }
    if (lane == 31) pl.wsum[w] = inc;
    __syncthreads();
    int pre = 0;
    for (int q = 0; q < w; ++q) pre += pl.wsum[q];
    const int ex = pre + inc - pk, off = ex & 0xffff, vb = ex >> 16;
    pl.offs[t] = (short) off;
    for (int f = 0; f < nvt; ++f)
    {
        pl.ve[vb + f] = (short) t;
        pl.voff[vb + f] = (short) (off + f * FPP);
        pl.vcnt[vb + f] = (unsigned char) min(FPP, c - f * FPP);
    }
    if (t == NT - 1) { const int tot = pre + inc; pl.np = tot & 0xffff; pl.nv = tot >> 16; }
    __syncthreads();
    for (int i = t; i < P; i += NT)
    {
        const int e = ids[i];
        if ((unsigned) e < (unsigned) nb)
        {
            const int r = i / TOPK;
            pl.plist[pl.offs[e] + __popcll(pl.rows[e] & ((1ull << r) - 1ull))] = (short) i;
        }
    }
    __syncthreads();
}

// ---- one unit (64 rows x 64 k) against NF n8 fragments of activations -------------------------------------------------
// st: the unit in shared memory; q[f] / s[f]: the lane's activation row (values already offset by the lane's k quad,
// scales at the row start); kb: the unit's 64-k block. c: the lane's sums (rows g, g + 8 of each tile x picks 2t, 2t + 1).
// a lane's sums are 64-bit integers (fixed point) where every MMA result is converted, else the MMA's own fp32 chain
template <int F> constexpr bool ISUM = FASTI || (F == NVFP4 && EXACT);
template <int F> using sum_t = std::conditional_t<ISUM<F>, long long, float>;

template <int F, int NF>
__device__ __forceinline__ void unit_mma(const uint32_t* st, const uint8_t* const* q, const uint8_t* const* s,
                                         const bool* live, int kb, int lane, int srow, sum_t<F> (*c)[4][4])
{
    if constexpr (F == NVFP4)
    {
        uint32_t b0[NF], b1[NF], sb[NF];
        #pragma unroll
        for (int f = 0; f < NF; ++f)
        {
            b0[f] = live[f] ? ldg32(q[f] + kb * 32) : 0u;
            b1[f] = live[f] ? ldg32(q[f] + kb * 32 + 16) : 0u;
            sb[f] = live[f] ? ldg32(s[f] + kb * 4) : 0u;
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t)
        {
            const uint4 a = *(const uint4*) (st + t * 128 + lane * 4);
            const uint32_t sa = st[512 + t * 16 + srow];
            #pragma unroll
            for (int f = 0; f < NF; ++f)
            {
                if constexpr (EXACT)
                {
                    // one MMA per 16-k scale block: the activation's other three scales are zero, the accumulator is
                    // zero, so the result is exact (see the header) and joins a 64-bit integer sum
                    const float z[4] = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        float d[4];
                        mma_nvf4(d, a, b0[f], b1[f], z, sa, sb[f] & (0xffu << (8 * b)));
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) c[f][t][v] += f2fx<NVFP4>(d[v]);
                    }
                }
                else if constexpr (FASTI)
                {
                    // one MMA per 64 k from a zero accumulator; its four results join the integer sums
                    const float z[4] = {0.f, 0.f, 0.f, 0.f};
                    float d[4];
                    mma_nvf4(d, a, b0[f], b1[f], z, sa, sb[f]);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) c[f][t][v] += f2fx<NVFP4>(d[v]);
                }
                else
                {
                    float d[4];
                    mma_nvf4(d, a, b0[f], b1[f], c[f][t], sa, sb[f]);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) c[f][t][v] = d[v];
                }
            }
        }
    }
    else
    {
        const uint8_t* sbytes = (const uint8_t*) st + 4096;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            uint32_t b0[NF], b1[NF], sb[NF];
            #pragma unroll
            for (int f = 0; f < NF; ++f)
            {
                b0[f] = live[f] ? ldg32(q[f] + kb * 64 + h * 32) : 0u;
                b1[f] = live[f] ? ldg32(q[f] + kb * 64 + h * 32 + 16) : 0u;
                sb[f] = live[f] ? (uint32_t) __ldg(s[f] + kb * 2 + h) : 0u;
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t)
            {
                const uint4 a = *(const uint4*) (st + (h * 4 + t) * 128 + lane * 4);
                const uint32_t sa = sbytes[(h * 4 + t) * 16 + srow];
                #pragma unroll
                for (int f = 0; f < NF; ++f)
                {
                    float d[4];
                    if constexpr (FASTI)
                    {
                        const float z[4] = {0.f, 0.f, 0.f, 0.f};
                        mma_mxf8(d, a, b0[f], b1[f], z, sa, sb[f]);
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) c[f][t][v] += f2fx<MXFP8>(d[v]);
                    }
                    else
                    {
                        mma_mxf8(d, a, b0[f], b1[f], c[f][t], sa, sb[f]);
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) c[f][t][v] = d[v];
                    }
                }
            }
        }
    }
}

template <int F> __device__ __forceinline__ void acc_add(acc_t* p, sum_t<F> v)
{
    if constexpr (ISUM<F>) atomicAdd(p, (acc_t) v);
    else atomicAdd(p, (acc_t) f2fx<F>(v));
}

// ---- stream-K over units (virtual expert v, row group gr, k block kb); weights = MMA A, picks = n side --------------
// wtab: per local id the packed matrix (units [gr][kb]); act rows: pick >> rshift (A: x rows, B: per-pick activations).
// The sums of a (pick, row) meet in 64-bit integers, so the split between warps never changes a result bit in the
// exact build, and in the fast / MXFP8 builds the result is the exact sum of the warps' fp32 partials.
template <int F, int KBN, int STAGES>
__device__ __forceinline__ void stream(const Plan& pl, const int64_t* __restrict__ wtab, const uint8_t* __restrict__ aq,
                                       const uint8_t* __restrict__ as, int rshift, acc_t* __restrict__ acc, uint32_t* ring,
                                       int minu)
{
    constexpr int UB = Fm<F>::UB, UW = UB / 4, DB = Fm<F>::DB, UPE = G * KBN, K = KBN * 64;
    constexpr int QS = Fm<F>::qs(K), SS = Fm<F>::ss(K);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // virtual warp: consecutive work goes to different blocks (SMs) first
    const int vw = warp * gridDim.x + blockIdx.x, nw = gridDim.x * WPB;
    const int U = pl.nv * UPE;
    const int q = max((U + nw - 1) / nw, minu);
    const int u0 = (int) min((long long) U, (long long) vw * q), n = min(U, u0 + q) - u0;
    const uint64_t pol = evict_first();
    auto issue = [&](int i)
    {
        if (i < n)
        {
            const int u = u0 + i, v = u / UPE, w = u - v * UPE;
            const uint8_t* src = (const uint8_t*) wtab[pl.ve[v]] + (size_t) w * UB;
            const uint32_t dst = su32(ring + (i % STAGES) * UW);
            #pragma unroll
            for (int c = 0; c < DB / 512; ++c) cp16(dst + c * 512 + lane * 16, src + c * 512 + lane * 16, pol);
            if (lane < (UB - DB) / 16) cp16(dst + DB + lane * 16, src + DB + lane * 16, pol);
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) issue(i);
    pdl_wait();                                   // the activations of this phase are written
    pdl_launch();
    if (n <= 0) { cp_wait<0>(); return; }
    int v = u0 / UPE, w = u0 - v * UPE, gr = w / KBN, kb = w - gr * KBN;
    const int g = lane >> 2, tq = lane & 3, srow = g + 8 * (lane & 1);
    const uint8_t* xq[FR];
    const uint8_t* xs[FR];
    bool live[FR];
    int cnt = 0;
    auto bind = [&]()
    {
        cnt = pl.vcnt[v];
        #pragma unroll
        for (int f = 0; f < FR; ++f)
        {
            const int s = f * 8 + g;
            live[f] = s < cnt;
            const int row = (int) pl.plist[pl.voff[v] + (live[f] ? s : 0)] >> rshift;
            xq[f] = aq + (size_t) row * QS + tq * 4;
            xs[f] = as + (size_t) row * SS;
        }
    };
    bind();
    sum_t<F> c[FR][4][4];
    #pragma unroll
    for (int f = 0; f < FR; ++f)
        #pragma unroll
        for (int t = 0; t < 4; ++t) c[f][t][0] = c[f][t][1] = c[f][t][2] = c[f][t][3] = 0;
    for (int i = 0; i < n; ++i)
    {
        issue(i + STAGES - 1);
        cp_wait<STAGES - 1>();
        __syncwarp();
        const uint32_t* st = ring + (i % STAGES) * UW;
        if (FR > 1 && cnt > 8) unit_mma<F, FR>(st, xq, xs, live, kb, lane, srow, c);
        else unit_mma<F, 1>(st, xq, xs, live, kb, lane, srow, c);
        __syncwarp();                             // ring slot consumed before the next issue overwrites it
        ++kb;
        if (kb == KBN || i == n - 1)
        {
            // lane holds rows gr * 64 + 16 t + g (+ 8) for picks 2 tq, 2 tq + 1 of each fragment
            const int vo = pl.voff[v];
            #pragma unroll
            for (int f = 0; f < FR; ++f)
            {
                if (f * 8 < cnt)
                {
                    const int pa = f * 8 + 2 * tq, pb = pa + 1;
                    acc_t* da = pa < cnt ? acc + (size_t) pl.plist[vo + pa] * H + gr * 64 + g : nullptr;
                    acc_t* db = pb < cnt ? acc + (size_t) pl.plist[vo + pb] * H + gr * 64 + g : nullptr;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                    {
                        if (da) { acc_add<F>(da + t * 16, c[f][t][0]); acc_add<F>(da + t * 16 + 8, c[f][t][2]); }
                        if (db) { acc_add<F>(db + t * 16, c[f][t][1]); acc_add<F>(db + t * 16 + 8, c[f][t][3]); }
                    }
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) c[f][t][0] = c[f][t][1] = c[f][t][2] = c[f][t][3] = 0;
            }
            if (kb == KBN)
            {
                kb = 0;
                if (++gr == G) { gr = 0; ++v; if (i < n - 1) bind(); }
            }
        }
    }
    cp_wait<0>();
}

// ---- kernels -----------------------------------------------------------------------------------------------------------
// prep: x rows with a band pick -> NVFP4 (fouroversix, row amax) / MXFP8. Block = one row, 288 threads x 16 values.
// Launched without the PDL attribute (it orders the chain after whatever precedes it); lets A start its prologue.
// Not launched when the caller staged quantized rows (route3's band role on the GB300, stages without bit 1).
template <int F>
__global__ void __launch_bounds__(QT) moe4i_prep_kernel(const uint16_t* __restrict__ x, const int* __restrict__ ids,
    const int* rows_dev, int rmax, int nb, Scr sc)
{
    B4_SHARED float red[QT / 32];
    pdl_wait();
    pdl_launch();
    const int R = nrows(rows_dev, rmax), t = threadIdx.x, lane = t & 31, w = t >> 5;
    for (int r = blockIdx.x; r < R; r += gridDim.x)
    {
        if (ids)
        {
            bool any = false;
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) any |= (unsigned) ids[r * TOPK + k] < (unsigned) nb;
            if (!any) continue;
        }
        float v[16];
        {
            const uint4* src = (const uint4*) (x + (size_t) r * H + 16 * t);
            const uint4 p0 = src[0], p1 = src[1];
            const uint32_t pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                v[2 * j] = __uint_as_float(pw[j] << 16);
                v[2 * j + 1] = __uint_as_float(pw[j] & 0xffff0000u);
            }
        }
        if constexpr (F == NVFP4)
        {
            float m = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
            m = warp_max(m);
            if (lane == 0) red[w] = m;
            __syncthreads();
            float amax = red[0];
            #pragma unroll
            for (int q = 1; q < QT / 32; ++q) amax = fmaxf(amax, red[q]);
            float enc, dec, outer;
            nv4_row_scales(amax, enc, dec, outer);
            uint32_t w0, w1, sb;
            nv4_block(v, enc, dec, outer, 16 * t < X_FMA_COLS, w0, w1, sb);
            *(uint2*) (sc.xq + (size_t) r * (H / 2) + 8 * t) = make_uint2(w0, w1);
            sc.xs[(size_t) r * (H / 16) + t] = (uint8_t) sb;
            if (t == 0) sc.xa[r] = amax;
            __syncthreads();
        }
        else
        {
            uint4 o;
            uint32_t ex;
            mx8_half(v, o, ex);
            *(uint4*) (sc.xq + (size_t) r * H + 16 * t) = o;
            if (!(t & 1)) sc.xs[(size_t) r * (H / 32) + (t >> 1)] = (uint8_t) ex;
        }
    }
}

template <int F>
__global__ void __launch_bounds__(NT, Cfg<F>::C) moe4i_a_kernel(const int* __restrict__ ids, const int* rows_dev, int rmax,
    int nb, Tabs tb, Scr sc, int minu)
{
    B4_SHARED Plan pl;
    B4_DYN_SMEM(ring_dyn);
    constexpr int S = Cfg<F>::S;
    make_plan(ids, nrows(rows_dev, rmax), nb, pl);
    stream<F, KB13, S>(pl, tb.w13, sc.xq, sc.xs, 3, sc.gu, ring_dyn + (threadIdx.x >> 5) * S * (Fm<F>::UB / 4), minu);
}

// act: block job = pick: gate / up sums -> bf16 GEMM output -> SiTU (gamma inside) -> bf16 -> NVFP4 (row amax of the
// pick, fouroversix) or MXFP8; the NVFP4 down row scale. Clears the pick's gate/up sums. 144 threads x 16 activations.
template <int F>
__global__ void __launch_bounds__(AT) moe4i_act_kernel(const int* __restrict__ ids, const float* __restrict__ gam,
    const int* rows_dev, int rmax, int nb, Tabs tb, Scr sc)
{
    B4_SHARED float red[AT / 32];
    pdl_wait();
    pdl_launch();
    const int R = nrows(rows_dev, rmax), t = threadIdx.x, lane = t & 31, w = t >> 5;
    const bool on = t < I / 16;
    for (int i = blockIdx.x; i < R * TOPK; i += gridDim.x)
    {
        const int e = ids[i];
        if ((unsigned) e >= (unsigned) nb) continue;
        const float gamma = gam[i];
        float rs1 = 1.f;
        if constexpr (F == NVFP4) rs1 = __fmul_rn(__fmul_rn(sc.xa[i / TOPK], tb.a13[e]), tb.rcp13);
        float a[16];
        float m = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) a[j] = 0.f;
        if (on)
        {
            acc_t* src = sc.gu + (size_t) i * N13 + 32 * t;            // (gate, up) of activations 16 t .. 16 t + 15
            #pragma unroll
            for (int q = 0; q < 16; ++q)
            {
                float g0 = fx2f<F>(__ldcg(src + 2 * q)), u0 = fx2f<F>(__ldcg(src + 2 * q + 1));
                __stcg(src + 2 * q, (acc_t) 0); __stcg(src + 2 * q + 1, (acc_t) 0);
                if constexpr (F == NVFP4) { g0 = __fmul_rn(g0, rs1); u0 = __fmul_rn(u0, rs1); }
                a[q] = situ(bf16r(g0), bf16r(u0), gamma, tb.lut);
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(a[j]));
        }
        if constexpr (F == NVFP4)
        {
            m = warp_max(m);
            if (lane == 0) red[w] = m;
            __syncthreads();
            float amax = red[0];
            #pragma unroll
            for (int q = 1; q < AT / 32; ++q) amax = fmaxf(amax, red[q]);
            if (t == 0) sc.rs2[i] = __fmul_rn(__fmul_rn(amax, tb.a2[e]), tb.rcp2);
            if (on)
            {
                float enc, dec, outer;
                nv4_row_scales(amax, enc, dec, outer);
                uint32_t w0, w1, sb;
                nv4_block(a, enc, dec, outer, 16 * t < ACT_FMA_COLS, w0, w1, sb);
                *(uint2*) (sc.aq + (size_t) i * (I / 2) + 8 * t) = make_uint2(w0, w1);
                sc.as[(size_t) i * (I / 16) + t] = (uint8_t) sb;
            }
            __syncthreads();
        }
        else
        {
            uint4 o;
            uint32_t ex;
            mx8_half(a, o, ex);                        // every lane (idle ones on zeros, pairs never straddle t = 144)
            if (on)
            {
                *(uint4*) (sc.aq + (size_t) i * I + 16 * t) = o;
                if (!(t & 1)) sc.as[(size_t) i * (I / 32) + (t >> 1)] = (uint8_t) ex;
            }
        }
    }
}

template <int F>
__global__ void __launch_bounds__(NT, Cfg<F>::C) moe4i_b_kernel(const int* __restrict__ ids, const int* rows_dev, int rmax,
    int nb, Tabs tb, Scr sc, int minu)
{
    B4_SHARED Plan pl;
    B4_DYN_SMEM(ring_dyn);
    constexpr int S = Cfg<F>::S;
    make_plan(ids, nrows(rows_dev, rmax), nb, pl);
    stream<F, KB2, S>(pl, tb.w2, sc.aq, sc.as, 0, sc.ds, ring_dyn + (threadIdx.x >> 5) * S * (Fm<F>::UB / 4), minu);
}

// fin: warp job (row, 128 columns): the row's band slots in slot order, each down sum times its row scale (NVFP4),
// rounded to bf16 (the GEMM's output type on the GB300; round_bf16 = 0 skips it), summed in fp32. Clears the down sums.
template <int F>
__global__ void __launch_bounds__(NT) moe4i_fin_kernel(const int* __restrict__ ids, const int* rows_dev, int rmax, int nb,
    Scr sc, float* __restrict__ out, int round_bf16)
{
    pdl_wait();
    const int R = nrows(rows_dev, rmax), lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int q = blockIdx.x * WPB + w; q < R * HC; q += gridDim.x * WPB)
    {
        const int r = q / HC, col = (q % HC) * 128 + lane * 4;
        float o[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k = 0; k < TOPK; ++k)
        {
            const int i = r * TOPK + k;
            if ((unsigned) ids[i] < (unsigned) nb)
            {
                acc_t* src = sc.ds + (size_t) i * H + col;
                float s = 1.f;
                if constexpr (F == NVFP4) s = sc.rs2[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    float v = fx2f<F>(__ldcg(src + j));
                    __stcg(src + j, (acc_t) 0);
                    if constexpr (F == NVFP4) v = __fmul_rn(v, s);
                    if (round_bf16) v = bf16r(v);
                    o[j] = __fadd_rn(o[j], v);
                }
            }
        }
        *(float4*) (out + (size_t) r * H + col) = make_float4(o[0], o[1], o[2], o[3]);
    }
}

// probe: one warp, one unit x 8 activation columns of 64 k -> the unit's raw sums as 64-bit fixed point [64][8]
// (layout / exactness check against ref4.py: bit-exact in the exact build)
template <int F>
__global__ void moe4i_probe_kernel(const uint8_t* __restrict__ unit, const uint8_t* __restrict__ q,
                                   const uint8_t* __restrict__ s, acc_t* __restrict__ out)
{
    B4_SHARED __attribute__((aligned(16))) uint32_t st[Fm<F>::UB / 4];
    const int lane = threadIdx.x;
    for (int i = lane; i < Fm<F>::UB / 4; i += 32) st[i] = ((const uint32_t*) unit)[i];
    __syncwarp();
    const int g = lane >> 2, tq = lane & 3, srow = g + 8 * (lane & 1);
    const uint8_t* qp[1] = {q + g * Fm<F>::qs(64) + tq * 4};
    const uint8_t* sp[1] = {s + g * Fm<F>::ss(64)};
    const bool live[1] = {true};
    sum_t<F> c[1][4][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) c[0][t][0] = c[0][t][1] = c[0][t][2] = c[0][t][3] = 0;
    unit_mma<F, 1>(st, qp, sp, live, 0, lane, srow, c);
    auto fx = [](sum_t<F> v) -> acc_t
    {
        if constexpr (ISUM<F>) return (acc_t) v;
        else return (acc_t) f2fx<F>(v);
    };
    #pragma unroll
    for (int t = 0; t < 4; ++t)
    {
        out[(16 * t + g) * 8 + 2 * tq] = fx(c[0][t][0]);
        out[(16 * t + g) * 8 + 2 * tq + 1] = fx(c[0][t][1]);
        out[(16 * t + g + 8) * 8 + 2 * tq] = fx(c[0][t][2]);
        out[(16 * t + g + 8) * 8 + 2 * tq + 1] = fx(c[0][t][3]);
    }
}

// act1: the activation alone on given bf16 (gate, up) pairs: gu [n] interleaved, gamma -> a [n / 2] (fp32 values of the
// bf16 results). For the cross-device table check (RTX vs GB300 .approx) and for dumping tables.
__global__ void moe4i_situ_kernel(const uint16_t* __restrict__ gu, float gamma, const float* lut, float* __restrict__ a, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 2; i += gridDim.x * blockDim.x)
        a[i] = situ(__uint_as_float((uint32_t) gu[2 * i] << 16), __uint_as_float((uint32_t) gu[2 * i + 1] << 16), gamma, lut);
}
// tab: GS[g] = fl(softcap4(g) * sigmoid(g)) and U[u] = softcap25(u) over every bf16 pattern, with this GPU's .approx
__global__ void moe4i_tab_kernel(float* __restrict__ tab)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 65536; i += gridDim.x * blockDim.x)
    {
        const float v = __uint_as_float((uint32_t) i << 16);
        tab[i] = __fmul_rn(softcap4(v), sigmoid_approx(v));
        tab[65536 + i] = softcap25(v);
    }
}

}  // namespace

#ifdef MOE4I_HOST
// =====================================================================================================================
// host driver (CPU emulation): the same chain, one kernel after the other, one block at a time. sms = the number of SMs
// to pretend (grids as the GPU launcher computes them).
namespace {
template <typename Body> void host_launch(const char* name, int grid, int threads, Body body)
{
    for (int b = 0; b < grid; ++b) b4host::run_block(name, (unsigned) b, (unsigned) grid, (unsigned) threads, body);
}
template <int F>
void host_chain(int sms, const uint16_t* x, const int* ids, const float* gam, const int* rd, int R, int nb, Tabs tb, Scr sc,
                float* out, int round_bf16, int stages, int minu)
{
    const int g_stream = sms * Cfg<F>::C;
    const int g_act = std::min(R * TOPK, 4 * sms);
    const int g_fin = std::min((R * HC + WPB - 1) / WPB, 2 * sms);
    if (stages & 1) host_launch("prep", R, QT, [&] { moe4i_prep_kernel<F>(x, ids, rd, R, nb, sc); });
    if (stages & 2) host_launch("A", g_stream, NT, [&] { moe4i_a_kernel<F>(ids, rd, R, nb, tb, sc, minu); });
    if (stages & 4) host_launch("act", g_act, AT, [&] { moe4i_act_kernel<F>(ids, gam, rd, R, nb, tb, sc); });
    if (stages & 8) host_launch("B", g_stream, NT, [&] { moe4i_b_kernel<F>(ids, rd, R, nb, tb, sc, minu); });
    if (stages & 16) host_launch("fin", g_fin, NT, [&] { moe4i_fin_kernel<F>(ids, rd, R, nb, sc, out, round_bf16); });
}
}  // namespace

extern "C" {
int moe4i_host_exact() { return EXACT ? 1 : 0; }
int moe4i_host_fasti() { return FASTI ? 1 : 0; }
int moe4i_host_const(int which)
{
    switch (which) { case 0: return H; case 1: return I; case 2: return MAXR; case 3: return NBMAX; case 4: return FPP;
                     case 5: return Fm<NVFP4>::UB; case 6: return Fm<MXFP8>::UB; case 7: return X_FMA_COLS;
                     case 8: return ACT_FMA_COLS; default: return -1; }
}
// scratch pointers: xq [MAXR][H] u8, xs [MAXR][H/16] u8, xa [MAXR] f32, gu [MAXP][N13] u64, aq [MAXP][I] u8,
// as [MAXP][I/16] u8, rs2 [MAXP] f32, ds [MAXP][H] u64 (gu and ds zero on entry); w13 / w2: nb pointers to packed experts
void moe4i_host_forward(int fmt, int sms, int R, const uint16_t* x, const int* ids, const float* gam, int rows_word, int nb,
                        const int64_t* w13, const int64_t* w2, const float* a13, const float* a2, float rcp13, float rcp2,
                        const float* lut, uint8_t* xq, uint8_t* xs, float* xa, acc_t* gu, uint8_t* aq, uint8_t* as,
                        float* rs2, acc_t* ds, float* out, int round_bf16, int stages, int minu, long* counters)
{
    Tabs tb{w13, w2, a13, a2, rcp13, rcp2, lut};
    Scr sc{xq, xs, xa, gu, aq, as, rs2, ds};
    const int* rd = rows_word >= 0 ? &rows_word : nullptr;
    b4host::State& s = b4host::S();
    s.n_mma = s.n_shfl = s.n_sync = s.n_cp = 0;
    if (fmt == NVFP4) host_chain<NVFP4>(sms, x, ids, gam, rd, R, nb, tb, sc, out, round_bf16, stages, minu);
    else host_chain<MXFP8>(sms, x, ids, gam, rd, R, nb, tb, sc, out, round_bf16, stages, minu);
    if (counters) { counters[0] = s.n_mma; counters[1] = s.n_shfl; counters[2] = s.n_sync; counters[3] = s.n_cp; }
}
void moe4i_host_probe(int fmt, const uint8_t* unit, const uint8_t* q, const uint8_t* s, acc_t* out)
{
    if (fmt == NVFP4) b4host::run_block("probe", 0, 1, 32, [&] { moe4i_probe_kernel<NVFP4>(unit, q, s, out); });
    else b4host::run_block("probe", 0, 1, 32, [&] { moe4i_probe_kernel<MXFP8>(unit, q, s, out); });
}
void moe4i_host_situ(const uint16_t* gu, float gamma, const float* lut, float* a, int n)
{
    b4host::run_block("situ", 0, 1, 32, [&] { moe4i_situ_kernel(gu, gamma, lut, a, n); });
}
void moe4i_host_tab(float* tab) { b4host::run_block("tab", 0, 1, 32, [&] { moe4i_tab_kernel(tab); }); }
}
#else
// =====================================================================================================================
namespace {
template <typename Kern, typename... Args>
void launch(Kern k, int grid, int block, int smem, cudaStream_t st, bool pdl, Args... args)
{
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
}

template <int F>
void run_chain(cudaStream_t st, int sms, const uint16_t* x, const int* ids, const float* gam, const int* rd, int R,
               int nb, Tabs tb, Scr sc, float* out, int round_bf16, int stages, int minu)
{
    constexpr int smem = Cfg<F>::S * Fm<F>::UB * WPB;
    static bool attr = [] {
        C10_CUDA_CHECK(cudaFuncSetAttribute(moe4i_a_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        C10_CUDA_CHECK(cudaFuncSetAttribute(moe4i_b_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        return true;
    }();
    (void) attr;
    const int g_stream = sms * Cfg<F>::C;
    const int g_act = std::min(R * TOPK, 4 * sms);
    const int g_fin = std::min((R * HC + WPB - 1) / WPB, 2 * sms);
    // the first kernel of the chain is launched without the PDL attribute: it orders the chain after whatever precedes
    // it on the stream (the staging of the call's rows / ids / weights)
    bool first = true;
    auto pdl = [&] { const bool p = !first; first = false; return p; };
    if (stages & 1) launch(moe4i_prep_kernel<F>, R, QT, 0, st, pdl(), x, ids, rd, R, nb, sc);
    if (stages & 2) launch(moe4i_a_kernel<F>, g_stream, NT, smem, st, pdl(), ids, rd, R, nb, tb, sc, minu);
    if (stages & 4) launch(moe4i_act_kernel<F>, g_act, AT, 0, st, pdl(), ids, gam, rd, R, nb, tb, sc);
    if (stages & 8) launch(moe4i_b_kernel<F>, g_stream, NT, smem, st, pdl(), ids, rd, R, nb, tb, sc, minu);
    if (stages & 16) launch(moe4i_fin_kernel<F>, g_fin, NT, 0, st, pdl(), ids, rd, R, nb, sc, out, round_bf16);
}
}  // namespace

// scratch for up to MAXR rows (gu and ds start at zero; the chain leaves them at zero); one per stream, any layer:
// xq, xs, xa, gu, aq, as, rs2, ds
std::vector<at::Tensor> moe4i_scratch(at::Device dev)
{
    auto o = at::TensorOptions().device(dev);
    return {at::zeros({MAXR, H}, o.dtype(at::kByte)), at::zeros({MAXR, H / 16}, o.dtype(at::kByte)),
            at::zeros({MAXR}, o.dtype(at::kFloat)), at::zeros({MAXP, N13}, o.dtype(at::kLong)),
            at::zeros({MAXP, I}, o.dtype(at::kByte)), at::zeros({MAXP, I / 16}, o.dtype(at::kByte)),
            at::zeros({MAXP}, o.dtype(at::kFloat)), at::zeros({MAXP, H}, o.dtype(at::kLong))};
}

// x [Rmax][H] bf16 (read by prep only: with stages bit 1 clear the caller has written the quantized rows into
// scr[0..2] itself and x may be empty); ids [Rmax][8] int32 (local band ids; < 0 or >= nb: not in the band; distinct
// within a row); gam [Rmax][8] fp32 routing weights; fmt 0 NVFP4 / 1 MXFP8 (the whole layer); w13 / w2: int64 [nb] device
// pointers to packed matrices; a13 / a2: fp32 [nb] weight amax (NVFP4; ignored for MXFP8); rcp13 / rcp2: rcp_rn(1536 *
// denominator) (fp32 values); lut: fp32 [2][65536] SiTU tables or empty (PTX .approx); scr: moe4i_scratch; out
// [>= Rmax][H] fp32, rows [0, R) written; rows: int32 [1] device word with R (empty: R = Rmax); round_bf16: round each
// slot's down output to bf16 before the sum (the GB300's numerics; 0 only for diagnostics); stages: kernel mask (1 prep,
// 2 A, 4 act, 8 B, 16 fin); minu: minimum units per warp in the stream kernels.
void moe4i_forward(at::Tensor x, at::Tensor ids, at::Tensor gam, int64_t nb, int64_t fmt, at::Tensor w13, at::Tensor w2,
                   at::Tensor a13, at::Tensor a2, double rcp13, double rcp2, at::Tensor lut, std::vector<at::Tensor> scr,
                   at::Tensor out, at::Tensor rows, bool round_bf16, int64_t stages, int64_t minu)
{
    const at::cuda::OptionalCUDAGuard guard(ids.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int) ids.size(0);
    TORCH_CHECK(fmt == NVFP4 || fmt == MXFP8, "moe4i: fmt 0 (NVFP4) or 1 (MXFP8)");
    TORCH_CHECK(R >= 1 && R <= MAXR, "moe4i: 1..64 rows");
    TORCH_CHECK(!(stages & 1) || (x.size(0) == R && x.size(1) == H && x.scalar_type() == at::kBFloat16 && x.is_contiguous()
                                  && x.device() == ids.device()), "moe4i: x");
    TORCH_CHECK(ids.scalar_type() == at::kInt && ids.size(1) == TOPK && ids.is_contiguous(), "moe4i: ids");
    TORCH_CHECK(gam.scalar_type() == at::kFloat && gam.size(0) == R && gam.size(1) == TOPK && gam.is_contiguous(), "moe4i: gam");
    TORCH_CHECK(out.scalar_type() == at::kFloat && out.size(0) >= R && out.size(1) == H && out.is_contiguous(), "moe4i: out");
    TORCH_CHECK(nb >= 1 && nb <= NBMAX && w13.numel() >= nb && w2.numel() >= nb && w13.scalar_type() == at::kLong
                && w2.scalar_type() == at::kLong, "moe4i: nb / pointer tables");
    TORCH_CHECK(fmt == MXFP8 || (a13.numel() >= nb && a2.numel() >= nb && a13.scalar_type() == at::kFloat
                && a2.scalar_type() == at::kFloat), "moe4i: amax tables");
    TORCH_CHECK(lut.numel() == 0 || (lut.numel() == 2 * 65536 && lut.scalar_type() == at::kFloat && lut.is_contiguous()
                                     && lut.device() == ids.device()), "moe4i: lut fp32 [2][65536]");
    TORCH_CHECK(scr.size() == 8 && scr[3].scalar_type() == at::kLong && scr[7].scalar_type() == at::kLong, "moe4i: scratch");
    for (const auto& t : {gam, w13, w2}) TORCH_CHECK(t.device() == ids.device(), "moe4i: device");
    // out may be a GPU view of pinned host memory (the band's slot), written through its unified address; such a view
    // can carry another GPU's index (vLLM's get_accelerator_view_from_cpu_tensor), so only its kind is checked
    TORCH_CHECK(out.is_cuda(), "moe4i: out must be on a GPU or a GPU view of pinned host memory");
    const int* rd = nullptr;
    if (rows.numel())
    {
        TORCH_CHECK(rows.scalar_type() == at::kInt && rows.device() == ids.device(), "moe4i: rows int32 [1] on the device");
        rd = (const int*) rows.data_ptr();
    }
    Tabs tb{(const int64_t*) w13.data_ptr(), (const int64_t*) w2.data_ptr(),
            fmt == NVFP4 ? (const float*) a13.data_ptr() : nullptr, fmt == NVFP4 ? (const float*) a2.data_ptr() : nullptr,
            (float) rcp13, (float) rcp2, lut.numel() ? (const float*) lut.data_ptr() : nullptr};
    Scr sc{(uint8_t*) scr[0].data_ptr(), (uint8_t*) scr[1].data_ptr(), (float*) scr[2].data_ptr(), (acc_t*) scr[3].data_ptr(),
           (uint8_t*) scr[4].data_ptr(), (uint8_t*) scr[5].data_ptr(), (float*) scr[6].data_ptr(), (acc_t*) scr[7].data_ptr()};
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const auto* xp = (stages & 1) ? (const uint16_t*) x.data_ptr() : nullptr;
    if (fmt == NVFP4)
        run_chain<NVFP4>(st, sms, xp, (const int*) ids.data_ptr(), (const float*) gam.data_ptr(), rd, R, (int) nb, tb, sc,
                         (float*) out.data_ptr(), (int) round_bf16, (int) stages, (int) minu);
    else
        run_chain<MXFP8>(st, sms, xp, (const int*) ids.data_ptr(), (const float*) gam.data_ptr(), rd, R, (int) nb, tb, sc,
                         (float*) out.data_ptr(), (int) round_bf16, (int) stages, (int) minu);
}

// unit [UB] uint8, q [8][qs(64)], s [8][ss(64)] -> out int64 [64][8]: the raw sums of one unit in fixed point
void moe4i_probe(int64_t fmt, at::Tensor unit, at::Tensor q, at::Tensor s, at::Tensor out)
{
    const at::cuda::OptionalCUDAGuard guard(unit.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(out.scalar_type() == at::kLong && out.numel() == 64 * 8 && out.is_contiguous(), "moe4i: probe out int64 [64][8]");
    if (fmt == NVFP4) moe4i_probe_kernel<NVFP4><<<1, 32, 0, st>>>(unit.data_ptr<uint8_t>(), q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), (acc_t*) out.data_ptr());
    else moe4i_probe_kernel<MXFP8><<<1, 32, 0, st>>>(unit.data_ptr<uint8_t>(), q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), (acc_t*) out.data_ptr());
    C10_CUDA_CHECK(cudaGetLastError());
}

// the activation alone: gu bf16 [n] ((gate, up) interleaved) -> fp32 [n / 2] (bf16 values); lut as in forward
at::Tensor moe4i_situ(at::Tensor gu, double gamma, at::Tensor lut)
{
    const at::cuda::OptionalCUDAGuard guard(gu.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(gu.scalar_type() == at::kBFloat16 && gu.is_contiguous() && gu.numel() % 2 == 0, "moe4i: gu");
    at::Tensor a = at::empty({gu.numel() / 2}, gu.options().dtype(at::kFloat));
    moe4i_situ_kernel<<<256, 256, 0, st>>>((const uint16_t*) gu.data_ptr(), (float) gamma,
                                           lut.numel() ? (const float*) lut.data_ptr() : nullptr, a.data_ptr<float>(), (int) gu.numel());
    C10_CUDA_CHECK(cudaGetLastError());
    return a;
}

// this GPU's SiTU tables: fp32 [2][65536]
at::Tensor moe4i_tables(at::Device dev)
{
    const at::cuda::OptionalCUDAGuard guard(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor t = at::empty({2, 65536}, at::TensorOptions().device(dev).dtype(at::kFloat));
    moe4i_tab_kernel<<<64, 256, 0, st>>>(t.data_ptr<float>());
    C10_CUDA_CHECK(cudaGetLastError());
    return t;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("scratch", &moe4i_scratch);
    m.def("forward", &moe4i_forward);
    m.def("probe", &moe4i_probe);
    m.def("situ", &moe4i_situ);
    m.def("tables", &moe4i_tables);
    m.attr("H") = H; m.attr("I") = I; m.attr("MAXR") = MAXR; m.attr("NBMAX") = NBMAX; m.attr("FPP") = FPP;
    m.attr("UB_NVFP4") = Fm<NVFP4>::UB; m.attr("UB_MXFP8") = Fm<MXFP8>::UB;
    m.attr("UNITS13") = G * KB13; m.attr("UNITS2") = G * KB2; m.attr("EXACT") = EXACT; m.attr("FASTI") = FASTI;
    m.attr("S4") = Cfg<NVFP4>::S; m.attr("C4") = Cfg<NVFP4>::C; m.attr("S8") = Cfg<MXFP8>::S; m.attr("C8") = Cfg<MXFP8>::C;
    m.attr("X_FMA_COLS") = X_FMA_COLS; m.attr("ACT_FMA_COLS") = ACT_FMA_COLS;
}
#endif
