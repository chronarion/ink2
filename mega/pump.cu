// ink2: pull a weight range into the GPU's second-level cache ahead of the kernel that reads it (ink2/pump.py).
// A hint only: no result depends on it. A plain kernel on a side stream: it starts, issues its prefetches or loads,
// and exits. It never waits for anything (no flag, no dependency instruction), so its blocks hold their SMs for
// microseconds whatever else runs.
//   ctl[site]       0: nothing; 1: one bulk prefetch per piece; 2: one prefetch per 128-byte line; 3 / 4: loads, one
//                   word per 128 / 32 bytes
//   ctl[8 + site]   bytes of the range to pull (0: all of it)
//   ctl[16 + site]  bytes per bulk piece (0: 65536)
//   ctl[24 + site]  1: the small ranges too (the next small kernels' parameters and inputs), by bulk prefetches;
//                   2: by loads of one word per 128 bytes
#include <cstdint>

// up to eight ranges: range 0 is the weight matrix (the modes above), ranges 1-7 small state (one bulk prefetch per
// 64 KB piece, whole 128-byte lines)
struct Ranges { const uint8_t* p[8]; uint64_t n[8]; };

__device__ __forceinline__ void bulk_range(const uint8_t* p, uint64_t bytes, uint32_t piece, uint32_t first)
{
    // pieces of the range are dealt round robin to the blocks; `first`: the block that takes the range's piece 0
    const uint32_t G = gridDim.x;
    const uint32_t j0 = (blockIdx.x + G - first % G) % G;
    for (uint64_t off = static_cast<uint64_t>(j0) * piece; off < bytes; off += static_cast<uint64_t>(G) * piece) {
        const uint64_t left = bytes - off;
        const uint32_t n = left < piece ? static_cast<uint32_t>(left) : piece;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p + off), "r"(n) : "memory");
    }
}

extern "C" __global__ void ink2_pump(Ranges r, const int32_t* ctl, int32_t site, uint64_t* sink)
{
    const int32_t mode = ctl[site];
    uint64_t bytes = r.n[0];
    const uint64_t limit = static_cast<uint32_t>(ctl[8 + site]);
    if (limit != 0 && limit < bytes) bytes = limit;
    const uint32_t piece = ctl[16 + site] > 0 ? static_cast<uint32_t>(ctl[16 + site]) : 65536u;
    const int32_t small = ctl[24 + site];
    if (small == 2) {                       // the small ranges first: the kernels that read them come first
        uint64_t s = 0;
        for (int i = 1; i < 8; ++ i) {
            if (r.p[i] == nullptr || r.n[i] == 0) continue;
            const uint64_t lo = reinterpret_cast<uint64_t>(r.p[i]) & ~127ull;
            const uint64_t n = (reinterpret_cast<uint64_t>(r.p[i]) + r.n[i] + 127ull - lo) / 128;
            for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < n;
                 j += static_cast<uint64_t>(gridDim.x) * blockDim.x)
                s += *reinterpret_cast<const volatile uint64_t*>(lo + j * 128);
        }
        if (s == 0x9e3779b97f4a7c15ull) sink[1] = s;      // (never: keeps the loads)
    }
    if (threadIdx.x == 0) {
        if (small == 1) {
            uint32_t first = 0;
            for (int i = 1; i < 8; ++ i) {
                if (r.p[i] == nullptr || r.n[i] == 0) continue;
                const uint64_t lo = reinterpret_cast<uint64_t>(r.p[i]) & ~127ull;
                const uint64_t hi = (reinterpret_cast<uint64_t>(r.p[i]) + r.n[i] + 127ull) & ~127ull;
                bulk_range(reinterpret_cast<const uint8_t*>(lo), hi - lo, 65536u, first);
                first += static_cast<uint32_t>((hi - lo + 65535ull) / 65536ull);
            }
        }
        if (mode == 1 && r.p[0] != nullptr)
            bulk_range(r.p[0], bytes, piece, 0);
    }
    if (mode == 2 && r.p[0] != nullptr) {
        const uint64_t lines = (bytes + 127) / 128;
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < lines;
             i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(r.p[0] + i * 128) : "memory");
    } else if ((mode == 3 || mode == 4) && r.p[0] != nullptr) {
        const uint32_t stride = mode == 3 ? 128u : 32u;
        const uint64_t n = bytes / stride;
        uint64_t s = 0;
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
            s += *reinterpret_cast<const volatile uint64_t*>(r.p[0] + i * stride);
        if (s == 0x9e3779b97f4a7c15ull) sink[0] = s;      // (never: keeps the loads)
    }
}
