// 6-bit codes of NVFP4 block scales (ink2/sf6.py). A scale byte b (e4m3, 72..127) is stored as b - 64 in 6 bits, 16
// codes in 12 bytes, code i of a group at bit 6 i (little-endian): the layout the tensor map of the 6-bit type
// (CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B) loads and the scale copy's 6-bit form widens. A unit is one group: 16 scale
// bytes (four words) <-> 12 code bytes (three words), in the tensors' own byte order.
//   sf6_unpack   scale bytes <- codes         (prompt chunks and other calls of the image's kernels read bytes)
//   sf6_pack     codes <- scale bytes; counts the bytes outside 72..127 in *bad (nothing is clamped: the caller keeps
//                the bytes of such a tensor)
//   sf6_span     counts the bytes outside 72..127 of a byte tensor in *bad
#include <cstdint>

static constexpr uint32_t kBase = 0x40404040u;

__device__ __forceinline__ uint32_t widen(uint32_t v) {      // four codes (24 bits) -> four bytes
    return (v & 63u) | ((v >> 6 & 63u) << 8) | ((v >> 12 & 63u) << 16) | ((v >> 18 & 63u) << 24);
}

__device__ __forceinline__ uint32_t narrow(uint32_t w) {     // four bytes (each < 64) -> four codes (24 bits)
    return (w & 63u) | ((w >> 8 & 63u) << 6) | ((w >> 16 & 63u) << 12) | ((w >> 24 & 63u) << 18);
}

__device__ __forceinline__ uint32_t outside(uint32_t w) {    // bytes of w outside 72..127
    uint32_t n = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 255u;
        n += (b < 72u or b > 127u) ? 1u : 0u;
    }
    return n;
}

extern "C" __global__ void sf6_unpack(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, uint64_t units) {
    for (uint64_t u = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; u < units;
         u += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint32_t s0 = src[3 * u], s1 = src[3 * u + 1], s2 = src[3 * u + 2];
        uint4 o;
        o.x = widen(s0 & 0xFFFFFFu) + kBase;
        o.y = widen((s0 >> 24 | s1 << 8) & 0xFFFFFFu) + kBase;
        o.z = widen((s1 >> 16 | s2 << 16) & 0xFFFFFFu) + kBase;
        o.w = widen(s2 >> 8) + kBase;
        *reinterpret_cast<uint4*>(dst + 4 * u) = o;
    }
}

extern "C" __global__ void sf6_pack(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, uint64_t units,
                                    uint32_t* bad) {
    uint32_t n = 0;
    for (uint64_t u = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; u < units;
         u += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint4 w = *reinterpret_cast<const uint4*>(src + 4 * u);
        n += outside(w.x) + outside(w.y) + outside(w.z) + outside(w.w);
        const uint32_t a = narrow(w.x - kBase), b = narrow(w.y - kBase), c = narrow(w.z - kBase), d = narrow(w.w - kBase);
        dst[3 * u] = a | b << 24;
        dst[3 * u + 1] = b >> 8 | c << 16;
        dst[3 * u + 2] = c >> 16 | d << 8;
    }
    if (n)
        atomicAdd(bad, n);
}

extern "C" __global__ void sf6_span(const uint32_t* __restrict__ src, uint64_t words, uint32_t* bad) {
    uint32_t n = 0;
    for (uint64_t u = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; u < words;
         u += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        n += outside(src[u]);
    if (n)
        atomicAdd(bad, n);
}
