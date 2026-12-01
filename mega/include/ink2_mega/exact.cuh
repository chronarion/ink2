// The official expert numerics of Inkling 2 Small as the serving image computes them on the GB300, written so that a
// CUDA kernel produces the same bits: the activation (SiTU) of the gate / up outputs and the NVFP4 quantization of an
// activation row ("fouroversix_mae": a 6-based and a 4-based block scale per 16 values, the one with the smaller
// reconstruction error wins).
//
// Reference: the image's vllm/models/inkling2/ops/activation.py (_sigmoid_approx, _div_rn, _softcap, _situ,
// _situ_quantize_kernel) and ops/nvfp4.py (_block_scales, _quantize_block, _pack_roundtrip, _block_error), as Triton
// compiles them for the GB300 and as the assembler of the serving image (the CUDA 13.0 ptxas) turns their PTX into
// machine code. Every floating-point operation here is written with an explicit rounding (an intrinsic or inline PTX),
// so the compiler can neither contract two of them into one nor reorder them.
//
// One detail is not in the image's source but in its machine code: the reconstruction error |(q * s) * outer - x| of
// the quantizer is computed with ONE rounding (a fused multiply-subtract) where Triton packed two floats into one
// instruction (`mul.rn.f32x2` + `sub.rn.f32x2`, which that ptxas fuses into FFMA2), and with two roundings elsewhere.
// For decode-sized calls (up to 2,048 tokens) the activation kernel packs the first 2,048 columns of a row and not the
// last 256, so `fused` below is true for the blocks of columns [0, 2048) only. In nearly tied blocks the two forms can
// choose different scales, so the split matters for the bits.
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace ink2_mega {
namespace exact {

constexpr float kFP32Max = 3.4028234663852886e38f;

// The image's constants as bit patterns: fl(1/25), fl(1/1536), fl(1/6)
__device__ __forceinline__ float c_rcp25() { return __uint_as_float(0x3D23D70Au); }
__device__ __forceinline__ float c_rcp1536() { return __uint_as_float(0x3A2AAAABu); }
__device__ __forceinline__ float c_rcp6() { return __uint_as_float(0x3E2AAAABu); }

// ---- the activation ----------------------------------------------------------------------------------------------------
// sigmoid(x) = rcp.approx(1 + ex2.approx(x * -log2(e))): the image's _sigmoid_approx, the same instructions
__device__ __forceinline__ float sigmoid_approx(float x) {
    float r;
    asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
        "rcp.approx.ftz.f32 %0, t; }" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float tanh_approx(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// softcap(x, 4) = 4 tanh(x / 4), the quotient as the product with 0.25 (exact)
__device__ __forceinline__ float softcap4(float x) {
    return __fmul_rn(tanh_approx(__fmul_rn(x, 0.25f)), 4.0f);
}

// softcap(x, 25) = 25 tanh(x / 25), the quotient as the product with fl(1/25) and one correction step whose residual
// is clamped (the image's _div_rn: equal to the correctly rounded quotient for every float)
__device__ __forceinline__ float softcap25(float x) {
    const float q = __fmul_rn(x, c_rcp25());
    float r = __fmaf_rn(q, 25.0f, -x);
    r = fmaxf(r, -kFP32Max);
    const float q2 = __fmaf_rn(r, -c_rcp25(), q);
    return __fmul_rn(tanh_approx(q2), 25.0f);
}

// a = bf16(((softcap(g, 4) * sigmoid(g)) * softcap(u, 25)) * gamma), returned as the float of that bf16 value.
// g and u are the bf16 gate / up outputs (as floats), gamma the routing weight of the row
__device__ __forceinline__ float situ(float g, float u, float gamma) {
    const float gs = __fmul_rn(sigmoid_approx(g), softcap4(g));
    const float p = __fmul_rn(__fmul_rn(gs, softcap25(u)), gamma);
    return __bfloat162float(__float2bfloat16_rn(p));
}

// ---- number formats -------------------------------------------------------------------------------------------------------
// e4m3 byte of v (round to nearest even, saturating), and the value of an e4m3 byte (exact)
__device__ __forceinline__ uint32_t e4m3_byte(float v) {
    return static_cast<uint32_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e4m3_value(uint32_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(h));
}

// e2m1 byte of the pair (lo, hi): lo in the low nibble, round to nearest even, saturating (the image's _pack_roundtrip)
__device__ __forceinline__ uint32_t e2m1_pair(float lo, float hi) {
    uint32_t r;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

// The same, and both rounded values back as floats (exact), with the image's instructions: the e2m1 pair widened to
// two halves, each half to a float
__device__ __forceinline__ uint32_t e2m1_pair_rt(float lo, float hi, float& lo_r, float& hi_r) {
    uint32_t r, h;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %3, %2; cvt.u32.u8 %0, q; cvt.rn.f16x2.e2m1x2 %1, q; }"
        : "=r"(r), "=r"(h) : "f"(lo), "f"(hi));
    lo_r = __half2float(__ushort_as_half(static_cast<unsigned short>(h & 0xffffu)));
    hi_r = __half2float(__ushort_as_half(static_cast<unsigned short>(h >> 16)));
    return r;
}

// ---- the NVFP4 quantization of one row -----------------------------------------------------------------------------------
// What a row's 16-blocks share: the decoder scale, the outer scale and the encoder scale times 1/6 and 1/4
struct RowQuant {
    float dec, outer, enc6, enc4;
};

// The row's scales from its amax (the image: encoder = min(1536 / amax, FLT_MAX), decoder = 1 / encoder,
// outer = amax * fl(1/1536); the block scales use encoder * fl(1/6) and encoder * 0.25)
__device__ __forceinline__ RowQuant row_quant(float amax) {
    RowQuant q;
    const float enc = fminf(__fdiv_rn(1536.0f, amax), kFP32Max);
    q.dec = __fdiv_rn(1.0f, enc);
    q.outer = __fmul_rn(amax, c_rcp1536());
    q.enc6 = __fmul_rn(enc, c_rcp6());
    q.enc4 = __fmul_rn(enc, 0.25f);
    return q;
}

// rcp(1536 * den) with the image's instructions (a product, then rcp.rn.ftz: libdevice's rcp_rn under Triton's
// flush-to-zero setting)
__device__ __forceinline__ float rcp_den(float den) {
    float r;
    asm("rcp.rn.ftz.f32 %0, %1;" : "=f"(r) : "f"(__fmul_rn(den, 1536.0f)));
    return r;
}

// The output scale of a row of the down projection: (amax * w_amax) * rcp(1536 * den)
__device__ __forceinline__ float row_scale(float amax, float w_amax, float rcp) {
    return __fmul_rn(rcp, __fmul_rn(amax, w_amax));
}

// reconstruction error of one value q (an e2m1 value as a float): q * s is exact; fused: one rounding of
// (q * s) * outer - x, else the product is rounded before the subtraction
__device__ __forceinline__ float rec_error(float q, float scale, float outer, float x, bool fused) {
    const float r = __fmul_rn(q, scale);
    return fabsf(fused ? __fmaf_rn(r, outer, -x) : __fsub_rn(__fmul_rn(r, outer), x));
}

// One 16-block: the packed values (bytes 0-3 in w0, 4-7 in w1; byte k holds columns 2k (low nibble) and 2k + 1) and the
// e4m3 scale byte
__device__ __forceinline__ void quantize_block(const float (&x)[16], const RowQuant& rq, bool fused,
                                               uint32_t& w0, uint32_t& w1, uint32_t& scale_byte) {
    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++ j)
        bmax = fmaxf(bmax, fabsf(x[j]));
    const float s6 = e4m3_value(e4m3_byte(fminf(__fmul_rn(bmax, rq.enc6), 448.0f)));
    const float s4 = e4m3_value(e4m3_byte(fminf(__fmul_rn(bmax, rq.enc4), 448.0f)));
    const float i6 = fminf(__fdiv_rn(1.0f, __fmul_rn(rq.dec, s6)), kFP32Max);
    const float i4 = fminf(__fdiv_rn(1.0f, __fmul_rn(rq.dec, s4)), kFP32Max);
    uint32_t p6[8], p4[8];
    float e6[8], e4[8];
    #pragma unroll
    for (int k = 0; k < 8; ++ k) {
        float q6l, q6h, q4l, q4h;
        p6[k] = e2m1_pair_rt(__fmul_rn(x[2 * k], i6), __fmul_rn(x[2 * k + 1], i6), q6l, q6h);
        p4[k] = e2m1_pair_rt(__fmul_rn(x[2 * k], i4), __fmul_rn(x[2 * k + 1], i4), q4l, q4h);
        e6[k] = __fadd_rn(rec_error(q6l, s6, rq.outer, x[2 * k], fused), rec_error(q6h, s6, rq.outer, x[2 * k + 1], fused));
        e4[k] = __fadd_rn(rec_error(q4l, s4, rq.outer, x[2 * k], fused), rec_error(q4h, s4, rq.outer, x[2 * k + 1], fused));
    }
    // the pairwise tree of _block_error: (0 + 1), (2 + 3), ... then pairs of those
    const float E6 = __fadd_rn(__fadd_rn(__fadd_rn(e6[0], e6[1]), __fadd_rn(e6[2], e6[3])),
                               __fadd_rn(__fadd_rn(e6[4], e6[5]), __fadd_rn(e6[6], e6[7])));
    const float E4 = __fadd_rn(__fadd_rn(__fadd_rn(e4[0], e4[1]), __fadd_rn(e4[2], e4[3])),
                               __fadd_rn(__fadd_rn(e4[4], e4[5]), __fadd_rn(e4[6], e4[7])));
    const bool four = E4 < E6;
    uint32_t p[8];
    #pragma unroll
    for (int k = 0; k < 8; ++ k)
        p[k] = four ? p4[k] : p6[k];
    w0 = p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24);
    w1 = p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24);
    scale_byte = e4m3_byte(four ? s4 : s6);
}

} // namespace exact
} // namespace ink2_mega
