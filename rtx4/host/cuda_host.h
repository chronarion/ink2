// Host emulation shim for moe4i.cu (-DMOE4I_HOST): runs the SAME kernel source on the CPU, one CUDA block at a time, every
// CUDA thread of the block as a fiber (ucontext) under a cooperative scheduler. Warp-collective operations (shuffles,
// mma.sync, __syncwarp) and __syncthreads are rendezvous points: a fiber deposits its operands and yields; when every
// lane of the warp (every live thread of the block) has arrived, the scheduler computes the results and resumes them.
// A lane that returned while its warp waits, mismatched collective operations, or a block with no runnable fiber are
// reported as errors (they are control-flow bugs on the GPU too).
//
// What is emulated exactly: integer / IEEE fp32 arithmetic (compile with -ffp-contract=off -fno-fast-math), the e2m1 /
// e4m3 / bf16 conversions (round to nearest even, saturating), the fragment layouts of the sm_120 block-scaled MMAs
// (cute/atom/mma_traits_sm120.hpp: SM120_16x8x64_TN_VS / SM120_16x8x32_TN_VS, SM80_16x8_Row), cp.async as an immediate
// copy. What is a MODEL: the arithmetic inside one MMA (exact sum of the products plus the accumulator in fp64, one
// rounding to fp32), and the PTX .approx functions (correctly rounded tanh / 2^x / reciprocal, as ref4.situ_tables).
#pragma once
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define B4_SHARED static
using std::max;
using std::min;

struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
struct dim3 { unsigned x = 1, y = 1, z = 1; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

namespace b4host {

enum { RUN = 0, WAIT_WARP = 1, WAIT_BLOCK = 2, DONE = 3 };
enum { OP_NONE = 0, OP_SHFL_XOR, OP_SHFL_UP, OP_SYNCWARP, OP_MMA_NVF4, OP_MMA_MXF8, OP_SYNCTHREADS };

struct MmaOps { uint32_t a[4], b[2]; float c[4]; uint32_t sfa, sfb; float d[4]; };

struct Fiber
{
    ucontext_t ctx;
    std::vector<char> stack;
    int state = RUN, op = OP_NONE, param = 0;
    uint64_t val = 0, res = 0;           // shuffle operand / result (raw bits)
    MmaOps mma;
    dim3 tidx;
};

struct State
{
    std::vector<Fiber> fib;
    ucontext_t sched;
    Fiber* cur = nullptr;
    dim3 bidx, gdim, bdim;
    std::function<void()> body;
    char* smem_base = nullptr;           // base of the dynamic shared memory (cp.async destinations are offsets from it)
    long n_mma = 0, n_shfl = 0, n_sync = 0, n_cp = 0;
    const char* kernel = "";
};
inline State& S() { static State s; return s; }

[[noreturn]] inline void die(const char* msg)
{
    State& s = S();
    fprintf(stderr, "b4host: %s (kernel %s, block %u of %u", msg, s.kernel, s.bidx.x, s.gdim.x);
    if (s.cur) fprintf(stderr, ", thread %u", s.cur->tidx.x);
    fprintf(stderr, ")\n");
    for (size_t i = 0; i < s.fib.size(); i += 32)
    {
        fprintf(stderr, "  warp %zu:", i / 32);
        for (size_t j = i; j < std::min(i + 32, s.fib.size()); ++j) fprintf(stderr, " %d/%d", s.fib[j].state, s.fib[j].op);
        fprintf(stderr, "\n");
    }
    abort();
}

inline void yield() { State& s = S(); swapcontext(&s.cur->ctx, &s.sched); }

inline void trampoline()
{
    State& s = S();
    s.body();
    s.cur->state = DONE;
    swapcontext(&s.cur->ctx, &s.sched);
}

// ---- number formats (round to nearest even) --------------------------------------------------------------------------
inline double e4m3_dec(uint32_t b)
{
    const int sg = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
    const double v = e == 0 ? m * 0x1p-9 : (8 + m) * std::ldexp(1.0, e - 10);
    return sg ? -v : v;
}
inline uint32_t e4m3_enc(float f)        // cvt.rn.satfinite.e4m3x2.f32 of one value
{
    const uint32_t sg = std::signbit(f) ? 0x80u : 0u;
    const double a = std::fabs((double) f);
    if (!(a == a)) return 0x7fu;
    uint32_t lo = 0, hi = 0x7e;          // largest code with value <= a
    if (a >= e4m3_dec(0x7e)) return sg | 0x7e;
    while (lo < hi) { const uint32_t mid = (lo + hi + 1) >> 1; if (e4m3_dec(mid) <= a) lo = mid; else hi = mid - 1; }
    const double d0 = a - e4m3_dec(lo), d1 = e4m3_dec(lo + 1) - a;
    if (d1 < d0 || (d1 == d0 && (lo & 1))) ++lo;
    return sg | lo;
}
inline double e2m1_dec(uint32_t nib)
{
    static const double mag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return (nib & 8) ? -mag[nib & 7] : mag[nib & 7];
}
inline uint32_t e2m1_enc(float f)        // one value of cvt.rn.satfinite.e2m1x2.f32
{
    static const double mag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    const uint32_t sg = std::signbit(f) ? 8u : 0u;
    const double a = std::min(std::fabs((double) f), 6.0);
    int i = 0;
    while (i < 7 && mag[i + 1] <= a) ++i;
    if (i < 7)
    {
        const double d0 = a - mag[i], d1 = mag[i + 1] - a;
        if (d1 < d0 || (d1 == d0 && (i & 1))) ++i;
    }
    return sg | (uint32_t) i;
}

// ---- the collective operations -----------------------------------------------------------------------------------------
inline void do_mma(Fiber* w, int n, int op)
{
    if (n != 32) die("mma.sync in a partial warp");
    double A[16][64] = {}, B[8][64] = {}, SA[16][4] = {}, SB[8][4] = {};
    bool sa_set[16] = {}, sb_set[8] = {};
    uint32_t sa_raw[16] = {}, sb_raw[8] = {};
    const int K = op == OP_MMA_NVF4 ? 64 : 32;
    for (int L = 0; L < 32; ++L)
    {
        const MmaOps& o = w[L].mma;
        const int t0 = L & 3, t1 = L >> 2;
        for (int r = 0; r < 4; ++r)
        {
            const int row = t1 + 8 * (r & 1);
            if (op == OP_MMA_NVF4)
                for (int j = 0; j < 8; ++j) A[row][8 * t0 + 32 * (r >> 1) + j] = e2m1_dec((o.a[r] >> (4 * j)) & 15u);
            else
                for (int j = 0; j < 4; ++j) A[row][4 * t0 + 16 * (r >> 1) + j] = e4m3_dec((o.a[r] >> (8 * j)) & 255u);
        }
        for (int r = 0; r < 2; ++r)
        {
            if (op == OP_MMA_NVF4)
                for (int j = 0; j < 8; ++j) B[t1][8 * t0 + 32 * r + j] = e2m1_dec((o.b[r] >> (4 * j)) & 15u);
            else
                for (int j = 0; j < 4; ++j) B[t1][4 * t0 + 16 * r + j] = e4m3_dec((o.b[r] >> (8 * j)) & 255u);
        }
        // scale registers: SFA is read from 16 lanes (row = t1 + 8 * (lane & 1)), SFB from 8 (column t1); the redundant
        // lanes must hold the same value (the hardware's thread-id selector picks one of them)
        const int srow = t1 + 8 * (L & 1);
        const uint32_t sfa = op == OP_MMA_NVF4 ? o.sfa : (o.sfa & 255u), sfb = op == OP_MMA_NVF4 ? o.sfb : (o.sfb & 255u);
        if (sa_set[srow] && sa_raw[srow] != sfa) die("mma.sync: lanes disagree on SFA of a row");
        if (sb_set[t1] && sb_raw[t1] != sfb) die("mma.sync: lanes disagree on SFB of a column");
        sa_set[srow] = sb_set[t1] = true; sa_raw[srow] = sfa; sb_raw[t1] = sfb;
    }
    for (int r = 0; r < 16; ++r)
        for (int b = 0; b < 4; ++b)
            SA[r][b] = op == OP_MMA_NVF4 ? e4m3_dec((sa_raw[r] >> (8 * b)) & 255u) : std::ldexp(1.0, (int) sa_raw[r] - 127);
    for (int c = 0; c < 8; ++c)
        for (int b = 0; b < 4; ++b)
            SB[c][b] = op == OP_MMA_NVF4 ? e4m3_dec((sb_raw[c] >> (8 * b)) & 255u) : std::ldexp(1.0, (int) sb_raw[c] - 127);
    for (int L = 0; L < 32; ++L)
    {
        MmaOps& o = w[L].mma;
        const int t0 = L & 3, t1 = L >> 2;
        for (int v = 0; v < 4; ++v)
        {
            const int row = t1 + 8 * (v >> 1), col = 2 * t0 + (v & 1);
            double s = 0.0;                                   // exact in fp64 for both formats' value ranges here
            for (int k = 0; k < K; ++k)
            {
                const int b = op == OP_MMA_NVF4 ? k / 16 : 0;
                s += (A[row][k] * SA[row][b]) * (B[col][k] * SB[col][b]);
            }
            o.d[v] = (float) ((double) o.c[v] + s);           // MODEL: one rounding per instruction
        }
    }
}

inline void complete_warp(int w0, int n)
{
    State& s = S();
    Fiber* w = &s.fib[w0];
    const int op = w[0].op, param = w[0].param;
    for (int i = 0; i < n; ++i)
        if (w[i].op != op || w[i].param != param) die("lanes of a warp arrived at different collective operations");
    switch (op)
    {
        case OP_SHFL_XOR: for (int i = 0; i < n; ++i) w[i].res = (i ^ param) < n ? w[i ^ param].val : w[i].val; ++s.n_shfl; break;
        case OP_SHFL_UP: for (int i = 0; i < n; ++i) w[i].res = i >= param ? w[i - param].val : w[i].val; ++s.n_shfl; break;
        case OP_SYNCWARP: ++s.n_sync; break;
        case OP_MMA_NVF4: case OP_MMA_MXF8: do_mma(w, n, op); ++s.n_mma; break;
        default: die("unknown warp operation");
    }
    for (int i = 0; i < n; ++i) { w[i].state = RUN; w[i].op = OP_NONE; }
}

inline void warp_op(int op, int param)
{
    Fiber* f = S().cur;
    f->op = op; f->param = param; f->state = WAIT_WARP;
    yield();
}

// run one block: `threads` fibers over body()
inline void run_block(const char* kernel, unsigned block, unsigned grid, unsigned threads, const std::function<void()>& body)
{
    State& s = S();
    s.kernel = kernel; s.bidx.x = block; s.gdim.x = grid; s.bdim.x = threads; s.body = body;
    if (s.fib.size() != threads) s.fib = std::vector<Fiber>(threads);
    for (unsigned t = 0; t < threads; ++t)
    {
        Fiber& f = s.fib[t];
        if (f.stack.empty()) f.stack.resize(256 * 1024);
        f.state = RUN; f.op = OP_NONE; f.tidx.x = t;
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = f.stack.data(); f.ctx.uc_stack.ss_size = f.stack.size(); f.ctx.uc_link = nullptr;
        makecontext(&f.ctx, (void (*)()) trampoline, 0);
    }
    for (;;)
    {
        bool progressed = false, all_done = true;
        for (unsigned t = 0; t < threads; ++t)
        {
            Fiber& f = s.fib[t];
            if (f.state != RUN) { all_done &= f.state == DONE; continue; }
            all_done = false; progressed = true;
            s.cur = &f;
            swapcontext(&s.sched, &f.ctx);
            s.cur = nullptr;
            if (f.state == WAIT_WARP)
            {
                const int w0 = (int) (t & ~31u), n = (int) std::min(32u, threads - w0);
                bool ready = true;
                for (int i = 0; i < n; ++i)
                {
                    if (s.fib[w0 + i].state == DONE) { s.cur = &f; die("a lane returned while its warp waits in a collective operation"); }
                    ready &= s.fib[w0 + i].state == WAIT_WARP;
                }
                if (ready) complete_warp(w0, n);
            }
            else if (f.state == WAIT_BLOCK || f.state == DONE)
            {
                bool ready = true, any = false;
                for (unsigned i = 0; i < threads; ++i)
                {
                    ready &= s.fib[i].state == WAIT_BLOCK || s.fib[i].state == DONE;
                    any |= s.fib[i].state == WAIT_BLOCK;
                }
                if (ready && any)
                    for (unsigned i = 0; i < threads; ++i)
                        if (s.fib[i].state == WAIT_BLOCK) { s.fib[i].state = RUN; s.fib[i].op = OP_NONE; }
            }
        }
        if (all_done) break;
        if (!progressed) die("deadlock: no runnable thread");
    }
}

}  // namespace b4host

#define threadIdx (b4host::S().cur->tidx)
#define blockIdx (b4host::S().bidx)
#define gridDim (b4host::S().gdim)
#define blockDim (b4host::S().bdim)

// ---- CUDA intrinsics used by moe4i.cu -----------------------------------------------------------------------------------
template <typename T> inline T __shfl_xor_sync(unsigned, T v, int i)
{
    b4host::Fiber* f = b4host::S().cur;
    f->val = 0; memcpy(&f->val, &v, sizeof(T));
    b4host::warp_op(b4host::OP_SHFL_XOR, i);
    T r; memcpy(&r, &f->res, sizeof(T)); return r;
}
template <typename T> inline T __shfl_up_sync(unsigned, T v, int d)
{
    b4host::Fiber* f = b4host::S().cur;
    f->val = 0; memcpy(&f->val, &v, sizeof(T));
    b4host::warp_op(b4host::OP_SHFL_UP, d);
    T r; memcpy(&r, &f->res, sizeof(T)); return r;
}
inline void __syncwarp() { b4host::warp_op(b4host::OP_SYNCWARP, 0); }
inline void __syncthreads()
{
    b4host::Fiber* f = b4host::S().cur;
    f->op = b4host::OP_SYNCTHREADS; f->state = b4host::WAIT_BLOCK;
    b4host::yield();
}
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { const unsigned long long o = *p; *p = o + v; return o; }
inline unsigned long long atomicOr(unsigned long long* p, unsigned long long v) { const unsigned long long o = *p; *p = o | v; return o; }
inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float __frcp_rn(float a) { return 1.0f / a; }
inline long long __float2ll_rn(float v) { return std::llrintf(v); }
inline float __ll2float_rn(long long v) { return (float) v; }
inline float __uint_as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline int __float_as_int(float f) { int u; memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int u) { float f; memcpy(&f, &u, 4); return f; }
template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename T> inline T __ldcg(const T* p) { return *p; }
template <typename T> inline void __stcg(T* p, T v) { *p = v; }

// ---- the wrappers moe4i.cu defines with PTX on the GPU ---------------------------------------------------------------------
inline uint32_t su32(const void* p) { return (uint32_t) ((const char*) p - b4host::S().smem_base); }
inline uint64_t evict_first() { return 0; }
inline void cp16(uint32_t dst, const void* src, uint64_t) { memcpy(b4host::S().smem_base + dst, src, 16); ++b4host::S().n_cp; }
inline void cp_commit() {}
template <int N> inline void cp_wait() {}
inline void pdl_wait() {}
inline void pdl_launch() {}
inline uint32_t ldg32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
// D = A x B + C (block-scaled, sm_120): d and c are distinct register sets
inline void mma_nvf4(float* d, const uint4& a, uint32_t b0, uint32_t b1, const float* c, uint32_t sfa, uint32_t sfb)
{
    b4host::MmaOps& o = b4host::S().cur->mma;
    o.a[0] = a.x; o.a[1] = a.y; o.a[2] = a.z; o.a[3] = a.w; o.b[0] = b0; o.b[1] = b1; o.sfa = sfa; o.sfb = sfb;
    for (int i = 0; i < 4; ++i) o.c[i] = c[i];
    b4host::warp_op(b4host::OP_MMA_NVF4, 0);
    for (int i = 0; i < 4; ++i) d[i] = b4host::S().cur->mma.d[i];
}
inline void mma_mxf8(float* d, const uint4& a, uint32_t b0, uint32_t b1, const float* c, uint32_t sfa, uint32_t sfb)
{
    b4host::MmaOps& o = b4host::S().cur->mma;
    o.a[0] = a.x; o.a[1] = a.y; o.a[2] = a.z; o.a[3] = a.w; o.b[0] = b0; o.b[1] = b1; o.sfa = sfa; o.sfb = sfb;
    for (int i = 0; i < 4; ++i) o.c[i] = c[i];
    b4host::warp_op(b4host::OP_MMA_MXF8, 0);
    for (int i = 0; i < 4; ++i) d[i] = b4host::S().cur->mma.d[i];
}
inline float bf16r(float v)
{
    uint64_t b = __float_as_uint(v);
    b = ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16) << 16;
    return __uint_as_float((uint32_t) b);
}
inline uint32_t e4m3_byte(float v) { return b4host::e4m3_enc(v); }
inline float e4m3_val(uint32_t b) { return (float) b4host::e4m3_dec(b); }
inline uint32_t e2m1x2(float lo, float hi) { return b4host::e2m1_enc(lo) | (b4host::e2m1_enc(hi) << 4); }
inline float sigmoid_approx(float x)
{
    const float t = x * __uint_as_float(0xBFB8AA3Bu);
    return 1.0f / ((float) std::exp2((double) t) + 1.0f);
}
inline float tanh_approx(float x) { return (float) std::tanh((double) x); }
