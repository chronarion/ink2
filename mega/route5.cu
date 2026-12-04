// route5: the routing of a decode-sized MoE call (up to 32 rows) on the serving GPU, one launch.
//
// It writes what ink2/route3.py writes, byte for byte: for the two GPU parts (the hot experts in GPU memory and the
// tail read from host memory) the tile-padded row layout of the expert GEMMs (src2dst, routing weights, row list,
// tile table) with each row quantized into it (NVFP4 values, block scales and output scale, or MXFP8 values and
// exponents), and the second GPU's hand-off slot (the bf16 row or its quantized form, the local ids and the routing
// weights of its picks). The arithmetic is that of the serving image's routing kernel (vllm/models/inkling2/ops/
// moe.py, nvfp4.py, mxfp8.py) as its binary runs it:
//   logits   the router product on the tensor cores in k order, 16 inputs per instruction, one accumulator per
//            1,024 inputs; the five partial sums added in order
//   keys     order-preserving bits of fl(1 / (1 + exp(-logit))) + bias, ties to the lower expert
//   weights  exp(lp - logsumexp(lp)) * scale over the 8 picks' log-sigmoids, with the image's order of the sum
//   rows     NVFP4: row amax / 1536 outer scale, per 16 inputs the better of a 6-based and a 4-based e4m3 scale; the
//            error of a candidate is |fma(q * s, outer, -x)|, one rounding, as the image's binary computes it for
//            every column of a token row; MXFP8: a round-up power-of-two scale per 32 inputs
//
// One grid, two kinds of blocks, so that the two long pieces of work run side by side (a kernel's code is cold when
// its launch starts; a short path per block matters more than the number of blocks):
//   routers   60 blocks: 32 experts x one group of 1,024 inputs. Their weights are in shared memory before the
//             previous kernel has finished; then the call's rows, 64 chained tensor-core steps (fragments loaded
//             ahead of their products, from rows laid out free of bank conflicts), partial sums out
//   rows      one block per row of the call. While the routers run: the row quantized, 16 inputs per thread, the
//             slot's copy stored. When every router has reported: the 384 logits, keys, the 8 largest (two rounds
//             of warp reductions), the second GPU's ids, the routing weights. When every row has reported its
//             picks: each block lays out its own row (every pick of the call against a row mask per expert gives
//             the tile, rank and row of its picks) and stores its quantized row into them
// Blocks meet through two words in a scratch buffer that only ever count up (routers done, rows with their picks
// out): a block reads the word before the previous kernel ends and waits for it to move. Nothing is reset, and no
// state of the image's own routing kernels (their counters and masks) is touched. A wait that does not end traps.
//
// Megakernel mode (F_MEGA; mega/megamoe.py): the same routing, weights and quantized rows, and the band slot as above,
// but the two GPU parts' rows go into one layout for the megakernel instead of the parts' own: tiles of 16 rows (an
// expert with more rows takes the next tile too), the hot part's tiles first, then the tail's; block scales in R128c4
// with one 128-row atom per tile (NVFP4: a word per 64 inputs, MXFP8: per 128); per layout row its routing weight, its
// pick and (NVFP4) its output scale; per pick its layout row. The first row block also writes the tile counts and
// zeroes the megakernel's claim counters, the call's tile words and the band's done word, and every block lets the
// megakernel launch at once (it reads nothing of the call before its dependency wait). The rows per position of both
// parts are counted here (combine2 counts them otherwise).
//
// A hot part that can grow (megakernel mode; ink2/grow.py): its tensors hold more experts than the part has at the
// start (Part.cap of them), and where the part ends is a word in device memory that every call reads (Args.hot_hi):
// positions below the word are computed from GPU memory, the ones from it on from host memory, where each of them
// keeps its bytes at the place it always had (the tail's numbering does not move with the word). Whoever moves the
// word does it in stream order between two calls and only over positions whose bytes are in both places.
//
// Mailbox (F_PEER; ink2/peer.py, rtx/peer.cuh): the second GPU runs a persistent kernel that takes each call by itself
// instead of being launched per call behind an event. A row block then writes its routing weights and ids into one
// mailbox for all layers (pinned host memory) instead of the layer's slot, in this order: weights; a fence at system
// scope (the row in the slot and the weights are visible to the second GPU from here on); the eight ids, each word
// carrying the call's sequence number. The first row block also zeroes the slot's done word before its fence and
// writes the head (sequence number, layer, rows) after its ids. The second GPU polls head and ids: no launch, no
// event, and it starts about a microsecond before this kernel ends. route5_peer_leave writes the head that makes the
// persistent kernel leave (the end of a forward).
// F_PEER_EARLY: as soon as its row is in the slot, a row block also says so (a fence, then its early word; the first
// row block the early head too): the second GPU fetches the rows while the routers here still run.
//
// Build: nvcc --cubin for sm_103a, no fast math, no contraction (the quantizers' and weights' operations are written
// out with explicit rounding). Test builds: -DR5_X_FMA=0 (the unfused error term of the image's source), -DR5_STAMPS
// (clock stamps per stage), -DR5_TEST_STALL with -DR5_SPIN_MAX=n (a wait that cannot end).
#include <cstdint>

namespace {

constexpr int H = 4608, E = 384, TOPK = 8, MAXT = 32;
constexpr int KG = 1024, GROUPS = 5;                 // router inputs per accumulator; groups (the last: 512 inputs)
#ifndef R5_ET
#define R5_ET 32
#endif
constexpr int ET = R5_ET, NT = E / ET;               // experts per router block (16 or 32); blocks per group
constexpr int NR = NT * GROUPS;                      // router blocks
constexpr int THREADS = 384, NW = THREADS / 32;       // one thread per expert (select, place); 288 quantize a row
constexpr int QT = H / 16;                           // quantizing threads: 16 inputs each
constexpr int ROWB = 2 * KG;                         // bytes of one shared-memory row (1,024 bf16)
constexpr float FP32_MAX = 3.4028234663852886e38f;
constexpr uint32_t FULL = 0xffffffffu;
#ifndef R5_SPIN_MAX
#define R5_SPIN_MAX (1u << 28)
#endif
constexpr uint32_t SPIN_MAX = R5_SPIN_MAX;           // polls before a wait gives up (seconds)
#ifndef R5_X_FMA
#define R5_X_FMA 1
#endif

enum { NVFP4 = 0, MXFP8 = 1 };
enum { F_WRITE_X = 1, F_BAND_Q = 2, F_COUNT = 4, F_MEGA = 8, F_PEER = 16, F_PEER_EARLY = 32 };
constexpr int MT = 16;                               // rows per tile of the megakernel's layout (F_MEGA)

// the scratch buffer (one per device, shared by every layer: calls never overlap)
constexpr int OFF_RDONE = 0, OFF_SDONE = 128, OFF_ERR = 384;                    // counting words, a cache line apart
constexpr int OFF_PSEQ = 512;                                                   // F_PEER: the last call's sequence number
constexpr int BOX_EHEAD = 8, BOX_EARLY = 128 + 2 * 32 * TOPK * 4;               // F_PEER_EARLY: the mailbox's early head
                                                                                // and early words (rtx/peer.cuh)
constexpr int OFF_PART = 1024;                                                  // fp32 [MAXT][E][8]: partial sums
constexpr int OFF_SID = OFF_PART + MAXT * E * 8 * 4;                            // int32 [MAXT * 8]: picks by position
constexpr int OFF_STAMP = OFF_SID + MAXT * TOPK * 4;                            // int64 [64]: clock stamps (R5_STAMPS)
constexpr int SCRATCH_BYTES = OFF_STAMP + 64 * 8;

struct Part                      // one GPU part's outputs and state, as route3 takes them
{
    int32_t* src2dst;            // [T * 8] layout row of each (row, pick), -1: not in this part
    float* gammas;               // [rows] routing weight per layout row
    int32_t* rows;               // [T * 8] routed layout rows in expert order
    int32_t* tiles;              // [2 mc + 3] expert and end row per tile; tiles, padded rows, routed rows
    uint8_t* qval;               // [rows][H / 2] e2m1 pairs | [rows][H] e4m3
    uint8_t* qsca;               // block scales in tiles of 8 rows x 4 blocks (e4m3 | exponents)
    float* qrow;                 // [rows] output scale of the gate / up product (NVFP4)
    const float* wamax;          // [hi - lo] weight amax per expert (NVFP4)
    const float* wden;           // [1] outer-scale denominator (NVFP4)
    int32_t lo, hi, mc, cap;     // positions [lo, hi); tiles in the table; cap: the hot part's tensors hold this many
                                 // experts and its end is read from Args.hot_hi (megakernel mode; 0: the end is hi)
};

struct Mega                      // F_MEGA: the megakernel's layout instead of the parts' (mega/megamoe.py Layout)
{
    uint8_t* qval;               // [tiles * 16][H / 2 | H] quantized rows: the hot part's tiles, then the tail's
    uint8_t* qsca;               // [tiles][H / 64 | H / 128][512] block scales, R128c4 with one 128-row atom per tile
    float* qrow;                 // [tiles * 16] output scale of the gate / up product per layout row (NVFP4)
    float* gammas;               // [tiles * 16] routing weight per layout row
    int32_t* row_pick;           // [tiles * 16] each layout row's pick (row * 8 + slot)
    int32_t* src2dst;            // [T * 8] layout row of each pick in the hot part or the tail, -1 elsewhere
    int32_t* tile_expert;        // [tiles] expert of each tile, numbered within its part
    int32_t* tile_end;           // [tiles] end row of each tile
    int32_t* num_tiles;          // [2] tiles of the hot part, of the tail
    uint32_t* task_counts;       // [160] the megakernel's claim counters (words 0, 32, 64, 96, 128) and its seen
                                 // word (144): zeroed
    uint64_t* tile_words;        // [2 * tiles] the call's tile words: zeroed
    long long* acc;              // [E] rows per position of the hot part's and the tail's picks, or null
    uint32_t* done;              // the band's done word (host memory), zeroed; or null
};

struct Args
{
    const uint16_t* x;           // [T][H] bf16
    const uint16_t* w;           // [E][H] bf16 router weight
    const float* bias;           // [E]
    const uint8_t* padding;      // [T] or null
    uint8_t* scratch;
    Part a, c;                   // hot part, tail part
    uint16_t* xb;                // slot: [T][H] bf16 rows (F_WRITE_X)
    int32_t* idsb;               // slot: [T * 8] local ids of the picks in [band_lo, band_hi), -1 elsewhere
    float* gamb;                 // slot: [T * 8] their routing weights, 0 elsewhere
    uint8_t* qvalb;              // slot: the quantized row (F_BAND_Q), one slot row per token
    uint8_t* qscab;
    float* qrowb;                // slot: the row amax (NVFP4, F_BAND_Q)
    long long* accb;             // [E] rows per position (F_COUNT)
    int32_t band_lo, band_hi, T, tile;
    float route_scale;
    int32_t flags;
    Mega m;                      // F_MEGA
    unsigned long long* head;    // F_PEER: the mailbox's head (host memory); idsb / gamb are the mailbox's then
    int32_t layer, pad;          // F_PEER: the layer the head names
    const int32_t* hot_hi;       // F_MEGA with a.cap > 0: where the hot part ends now (device memory), in [a.hi, a.cap]
};

// ---- PTX helpers -------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_wait_all()
{
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// loads of words another block of this launch writes: from the shared cache, never from this block's own
__device__ __forceinline__ uint32_t ldcg(const void* p)
{
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ldcgf(const void* p) { return __uint_as_float(ldcg(p)); }
__device__ __forceinline__ uint4 ldcg4(const void* p)
{
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void trap() { asm volatile("trap;" ::: "memory"); }
// F_PEER: what the second GPU reads (rtx/peer.cuh has the same three functions). A fence at system scope makes a
// block's earlier stores visible to it
__device__ __forceinline__ void fence_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
// the sequence number after s: + 1, skipping the numbers whose low 23 bits no id word may carry (all zeros: a word the
// second GPU has taken and wiped; all ones: a plain -1)
__device__ __forceinline__ uint32_t next_seq(uint32_t s)
{
    return ((s + 1u) & 0x7fffffu) == 0u ? s + 2u : (((s + 1u) & 0x7fffffu) == 0x7fffffu ? s + 3u : s + 1u);
}
// an id word: the sequence number's low 23 bits, then the local id (511: the pick is not the second GPU's)
__device__ __forceinline__ int32_t id_word(uint32_t seq, int32_t id) { return (int32_t) ((seq << 9) | ((uint32_t) id & 511u)); }
// the head: sequence number, layer, rows (0: the persistent kernel leaves)
__device__ __forceinline__ unsigned long long head_word(uint32_t seq, uint32_t layer, uint32_t rows)
{
    return ((unsigned long long) seq << 32) | (layer << 8) | rows;
}
// -DR5_STAMPS (diagnosis): the first block of each kind writes the clock at its stages into the scratch buffer
// (-DR5_STAMPS=2: the global nanosecond clock, which blocks on different SMs share)
#ifdef R5_STAMPS
__device__ __forceinline__ long long stamp_clock()
{
#if R5_STAMPS + 0 == 2
    long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return clock64();
#endif
}
#define STAMP(first, slot) do { if ((first) && threadIdx.x == 0) *(volatile long long*) (a.scratch + OFF_STAMP + 8 * (slot)) = stamp_clock(); } while (0)
#else
#define STAMP(first, slot) do { } while (0)
#endif

// exp, log1p and log as the image's routing kernel runs them: the instruction sequences of its binary (the math
// library's flush-to-zero paths), operation for operation, so a result never depends on a library version.
__device__ __forceinline__ float exp_img(float x)
{
    uint32_t r;
    asm("{ .reg .b32 t, k, e;\n"
        "fma.rn.ftz.f32 t, %1, 0f3BBB989D, 0f3F000000;\n"
        "cvt.ftz.sat.f32.f32 t, t;\n"
        "fma.rm.ftz.f32 k, t, 0f437C0000, 0f4B400001;\n"
        "add.rn.f32 t, k, 0fCB40007F;\n"
        "neg.f32 t, t;\n"
        "fma.rn.ftz.f32 e, %1, 0f3FB8AA3B, t;\n"
        "fma.rn.ftz.f32 e, %1, 0f32A57060, e;\n"
        "ex2.approx.ftz.f32 e, e;\n"
        "shl.b32 k, k, 23;\n"
        "mul.rn.f32 %0, e, k; }" : "=r"(r) : "r"(__float_as_uint(x)));
    return __uint_as_float(r);
}
// log(1 + y) for 0 <= y <= 1 (what this kernel passes: y = exp(-|logit|))
__device__ __forceinline__ float log1p_img(float y)
{
    uint32_t r;
    asm("{ .reg .b32 u, i, m, t, n, p;\n"
        "add.rz.ftz.f32 u, %1, 0f3F800000;\n"
        "add.s32 i, u, -1061158912;\n"
        "and.b32 i, i, -8388608;\n"
        "sub.s32 m, %1, i;\n"
        "sub.s32 t, 1082130432, i;\n"
        "fma.rn.ftz.f32 t, 0f3E800000, t, 0fBF800000;\n"
        "add.rn.f32 t, t, m;\n"
        "cvt.rn.f32.s32 n, i;\n"
        "mul.rn.f32 n, n, 0f34000000;\n"
        "fma.rn.ftz.f32 p, 0fBD39BF78, t, 0f3DD80012;\n"
        "fma.rn.ftz.f32 p, p, t, 0fBE0778E0;\n"
        "fma.rn.ftz.f32 p, p, t, 0f3E146475;\n"
        "fma.rn.ftz.f32 p, p, t, 0fBE2A68DD;\n"
        "fma.rn.ftz.f32 p, p, t, 0f3E4CAF9E;\n"
        "fma.rn.ftz.f32 p, p, t, 0fBE800042;\n"
        "fma.rn.ftz.f32 p, p, t, 0f3EAAAAE6;\n"
        "fma.rn.ftz.f32 p, p, t, 0fBF000000;\n"
        "mul.rn.f32 p, t, p;\n"
        "fma.rn.ftz.f32 p, p, t, t;\n"
        "fma.rn.ftz.f32 %0, n, 0f3F317218, p; }" : "=r"(r) : "r"(__float_as_uint(y)));
    return __uint_as_float(r);
}
// log(x) for normal x >= 1 (what this kernel passes: a sum of 8 terms in (0, 1], the largest of them 1)
__device__ __forceinline__ float log_img(float x)
{
    uint32_t r;
    asm("{ .reg .b32 i, m, n, p;\n"
        "add.s32 i, %1, -1059760811;\n"
        "and.b32 i, i, -8388608;\n"
        "sub.s32 m, %1, i;\n"
        "cvt.rn.f32.s32 n, i;\n"
        "fma.rn.ftz.f32 n, n, 0f34000000, 0f00000000;\n"
        "add.rn.f32 m, m, 0fBF800000;\n"
        "fma.rn.ftz.f32 p, 0fBE055027, m, 0f3E1039F6;\n"
        "fma.rn.ftz.f32 p, p, m, 0fBDF8CDCC;\n"
        "fma.rn.ftz.f32 p, p, m, 0f3E0F2955;\n"
        "fma.rn.ftz.f32 p, p, m, 0fBE2AD8B9;\n"
        "fma.rn.ftz.f32 p, p, m, 0f3E4CED0B;\n"
        "fma.rn.ftz.f32 p, p, m, 0fBE7FFF22;\n"
        "fma.rn.ftz.f32 p, p, m, 0f3EAAAA78;\n"
        "fma.rn.ftz.f32 p, p, m, 0fBF000000;\n"
        "mul.rn.f32 p, m, p;\n"
        "fma.rn.ftz.f32 p, p, m, m;\n"
        "fma.rn.ftz.f32 %0, n, 0f3F317218, p; }" : "=r"(r) : "r"(__float_as_uint(x)));
    return __uint_as_float(r);
}
__device__ __forceinline__ float rcp_img(float x)
{
    uint32_t r;
    asm("rcp.rn.ftz.f32 %0, %1;" : "=r"(r) : "r"(__float_as_uint(x)));
    return __uint_as_float(r);
}

// wait until the counting word at p has moved n steps past `base`; a wait that does not end is an error, never a hang
__device__ __noinline__ void wait_word(uint8_t* scratch, int off, uint32_t base, uint32_t n)
{
    for (uint32_t i = 0; ldcg(scratch + off) - base < n; ++i)
        if (i > SPIN_MAX)
        {
            *(volatile uint32_t*) (scratch + OFF_ERR) = 1u + (uint32_t) off;
            trap();
        }
}

// D[16 x 8] += A[16 x 16] * B[16 x 8] (bf16, fp32 accumulation), the instruction the image's router product runs.
// Fragments: lane (g = lane / 4, t = lane % 4) holds a0 = A[g][2t, 2t + 1], a1 = A[g + 8][2t..], a2 = A[g][8 + 2t..],
// a3 = A[g + 8][8 + 2t..]; b0 = B[2t, 2t + 1][g], b1 = B[8 + 2t..][g]; d0, d1 = D[g][2t, 2t + 1], d2, d3 = D[g + 8][..].
__device__ __forceinline__ void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldm2(uint32_t addr, uint32_t& r0, uint32_t& r1)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}

// ---- the image's quantizers (ops/nvfp4.py _quantize_block, ops/mxfp8.py _mxfp8_block) ----------------------------------
// e4m3 byte of v (round to nearest even, saturating) and its value
__device__ __forceinline__ uint32_t e4m3_byte(float v)
{
    uint32_t r;
    asm("{ .reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %1; cvt.u32.u16 %0, q; }" : "=r"(r) : "f"(v));
    return r & 0xffu;
}
__device__ __forceinline__ float e4m3_val(uint32_t b)
{
    float r;
    asm("{ .reg .b16 q, l, u; .reg .b32 h, w; mov.b32 w, %1; cvt.u16.u32 q, w; cvt.rn.f16x2.e4m3x2 h, q; "
        "mov.b32 {l, u}, h; cvt.f32.f16 %0, l; }" : "=f"(r) : "r"(b | (b << 8)));
    return r;
}
// e2m1 pair byte of (lo, hi), lo in the low nibble, and both values as rounded
__device__ __forceinline__ uint32_t e2m1_pair(float lo, float hi, float& rlo, float& rhi)
{
    uint32_t r;
    asm("{ .reg .b8 q; .reg .b32 h; .reg .b16 l, u; cvt.rn.satfinite.e2m1x2.f32 q, %4, %3; cvt.u32.u8 %0, q; "
        "cvt.rn.f16x2.e2m1x2 h, q; mov.b32 {l, u}, h; cvt.f32.f16 %1, l; cvt.f32.f16 %2, u; }"
        : "=r"(r), "=f"(rlo), "=f"(rhi) : "f"(lo), "f"(hi));
    return r;
}
// reconstruction error of one value: q * s is exact; then one rounding of (q s) outer - x (the image's binary), or
// the product rounded first (its source; R5_X_FMA=0)
__device__ __forceinline__ float rec_err(float q, float scale, float outer, float x)
{
    const float r = __fmul_rn(q, scale);
#if R5_X_FMA
    return fabsf(__fmaf_rn(r, outer, -x));
#else
    return fabsf(__fsub_rn(__fmul_rn(r, outer), x));
#endif
}
// one candidate of a 16-block: 8 bytes and the error, summed in pairs of neighbours
__device__ __noinline__ float nv4_candidate(const float* x, float inv, float scale, float outer, uint32_t& w0, uint32_t& w1)
{
    float e[8];
    uint32_t p[8];
    for (int k = 0; k < 8; ++k)
    {
        float rl, rh;
        p[k] = e2m1_pair(__fmul_rn(x[2 * k], inv), __fmul_rn(x[2 * k + 1], inv), rl, rh);
        e[k] = __fadd_rn(rec_err(rl, scale, outer, x[2 * k]), rec_err(rh, scale, outer, x[2 * k + 1]));
    }
    w0 = p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24);
    w1 = p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24);
    return __fadd_rn(__fadd_rn(__fadd_rn(e[0], e[1]), __fadd_rn(e[2], e[3])),
                     __fadd_rn(__fadd_rn(e[4], e[5]), __fadd_rn(e[6], e[7])));
}
// one 16-block of a row with encoder / decoder / outer scales -> 8 bytes and the e4m3 scale byte
__device__ __forceinline__ void nv4_block(const float* x, float enc, float dec, float outer, uint32_t& w0, uint32_t& w1,
                                          uint32_t& sbyte)
{
    float bm = 0.f;
    for (int j = 0; j < 16; ++j) bm = fmaxf(bm, fabsf(x[j]));
    const uint32_t b6 = e4m3_byte(fminf(__fmul_rn(bm, __fmul_rn(enc, (float) (1.0 / 6.0))), 448.f));
    const uint32_t b4 = e4m3_byte(fminf(__fmul_rn(bm, __fmul_rn(enc, 0.25f)), 448.f));
    const float s6 = e4m3_val(b6), s4 = e4m3_val(b4);
    const float i6 = fminf(__fdiv_rn(1.f, __fmul_rn(s6, dec)), FP32_MAX);
    const float i4 = fminf(__fdiv_rn(1.f, __fmul_rn(s4, dec)), FP32_MAX);
    uint32_t u0, u1, v0, v1;
    const float e6 = nv4_candidate(x, i6, s6, outer, u0, u1);
    const float e4 = nv4_candidate(x, i4, s4, outer, v0, v1);
    const bool c4 = e4 < e6;
    w0 = c4 ? v0 : u0;
    w1 = c4 ? v1 : u1;
    sbyte = c4 ? b4 : b6;
}
// half (16 values) of an MXFP8 32-block; the partner lane (lane ^ 1) holds the other half. 16 e4m3 bytes, the exponent.
__device__ __forceinline__ void mx8_half(const float* x, uint4& out, uint32_t& expo)
{
    float m = 0.f;
    for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(x[j]));
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 1));
    const float raw = __fmul_rn(m, (float) (1.0 / 448.0));
    const float min_scale = 0x1p-127f;
    int ex = ((__float_as_int(raw) + 0x007FFFFF) & 0x7F800000) >> 23;
    ex = raw <= min_scale ? 0 : min(ex, 254);
    if (raw != raw) ex = 255;
    const float scale = fmaxf(__int_as_float(ex << 23), min_scale);
    float inv = ex == 0 ? 0x1p127f : rcp_img(scale);
    if (ex == 255) inv = 0.f;
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    for (int j = 0; j < 16; ++j)
        w[j >> 2] |= e4m3_byte(fminf(fmaxf(__fmul_rn(x[j], inv), -448.f), 448.f)) << (8 * (j & 3));
    out = make_uint4(w[0], w[1], w[2], w[3]);
    expo = (uint32_t) ex;
}
// offset of block scale (row, col) of a matrix with `cols` scales per row, in tiles of 8 rows x 4 blocks
__device__ __forceinline__ size_t sca_off(int row, int col, int cols)
{
    return (size_t) ((row >> 3) * (cols >> 2) + (col >> 2)) * 32 + (row & 7) * 4 + (col & 3);
}

// ---- routers ---------------------------------------------------------------------------------------------------------------
// Shared memory holds rows of 1,024 bf16 (the block's experts, then the call's rows). The eight rows of a tensor-core
// fragment lie 2,048 bytes apart, which is the same memory bank for all of them: the 16-byte pieces of row r are
// therefore stored at piece index (c ^ (r & 7)), so the eight rows of any fragment fall into eight different pieces
// of a 128-byte line.
__device__ __forceinline__ uint32_t piece(uint32_t row_base, int row, int c) { return row_base + ((c ^ (row & 7)) << 4); }

__device__ __forceinline__ void router(const Args& a, char* sm)
{
    const int b = blockIdx.x, grp = b / NT, et = b % NT, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int kg = grp == GROUPS - 1 ? H - (GROUPS - 1) * KG : KG;          // inputs of this group
    const int cpr = kg / 8;                                                    // 16-byte pieces per row
    const uint32_t ws = su32(sm);                                              // weights [ET][kg] bf16
    const uint32_t xs = ws + ET * ROWB;                                        // rows [T][kg] bf16
    STAMP(b == 0, 0);
    const char* wg = (const char*) (a.w + (size_t) et * ET * H + grp * KG);
    for (int c = t; c < ET * cpr; c += THREADS)
    {
        const int row = c / cpr, pc = c % cpr;
        cp16(piece(ws + row * ROWB, row, pc), wg + (size_t) row * (2 * H) + pc * 16);
    }
    cp_wait_all();
    STAMP(b == 0, 1);
    pdl_wait();
    STAMP(b == 0, 2);
    const int T = a.T;
    const char* xg = (const char*) (a.x + grp * KG);
    for (int c = t; c < T * cpr; c += THREADS)
    {
        const int row = c / cpr, pc = c % cpr;
        cp16(piece(xs + row * ROWB, row, pc), xg + (size_t) row * (2 * H) + pc * 16);
    }
    cp_wait_all();
    __syncthreads();
    STAMP(b == 0, 3);
    // warp = (token tile of 8, 16 of the block's experts): 16 experts x 8 rows per instruction
    const int es = warp % (ET / 16), tt = warp / (ET / 16);
    if (tt * 8 < T)
    {
        // the fragment row and half (8 inputs = one piece) this lane addresses: weights (4 matrices), rows (2)
        const int mi = lane >> 3, mr = lane & 7;
        const int ra = es * 16 + (mi & 1) * 8 + mr, ha = mi >> 1, rx = tt * 8 + mr, hx = mi & 1;
        const uint32_t wa = ws + ra * ROWB, xa = xs + rx * ROWB;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        // eight steps at a time: their fragments, then the eight products, each on the one before (a step's loads
        // would otherwise sit in the chain between two products)
        #pragma unroll 1
        for (int c = 0; c < cpr; c += 16)
        {
            uint32_t fa[8][4], fb[8][2];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                ldm4(piece(wa, ra, c + 2 * i + ha), fa[i][0], fa[i][1], fa[i][2], fa[i][3]);
                ldm2(piece(xa, rx, c + 2 * i + hx), fb[i][0], fb[i][1]);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) mma_bf16(d, fa[i][0], fa[i][1], fa[i][2], fa[i][3], fb[i][0], fb[i][1]);
        }
        STAMP(b == 0, 4);
        float* part = (float*) (a.scratch + OFF_PART);
        const int e0 = et * ET + es * 16 + (lane >> 2), k0 = tt * 8 + 2 * (lane & 3);
        if (k0 < T)
        {
            part[((size_t) k0 * E + e0) * 8 + grp] = d[0];
            part[((size_t) k0 * E + e0 + 8) * 8 + grp] = d[2];
        }
        if (k0 + 1 < T)
        {
            part[((size_t) (k0 + 1) * E + e0) * 8 + grp] = d[1];
            part[((size_t) (k0 + 1) * E + e0 + 8) * 8 + grp] = d[3];
        }
        __threadfence();
    }
    __syncthreads();
    STAMP(b == 0, 5);
    if (t == 0) atomicAdd((unsigned int*) (a.scratch + OFF_RDONE), 1u);
}

// ---- one row: quantize, select, place, store ------------------------------------------------------------------------------
template <int F>
__device__ __forceinline__ void token(const Args& a, char* sm)
{
    const int tok = blockIdx.x - NR, t = threadIdx.x, lane = t & 31, warp = t >> 5, T = a.T;
    const bool first = tok == 0;
    // shared memory of the block
    float* lg = (float*) sm;                                 // [E] logits
    uint32_t* chi = (uint32_t*) (lg + E);                    // [NW * 8] each warp's 8 largest keys: high words
    uint32_t* clo = chi + NW * TOPK;                         //                                      low words
    float* w8 = (float*) (clo + NW * TOPK);                  // [8] the picks' unnormalized weights
    uint32_t* mask = (uint32_t*) (w8 + 8);                   // [E] rows of each expert, a bit per row of the call
    int32_t* pre_t = (int32_t*) (mask + E);                  // [E + 1] experts with rows before each position
    int32_t* pre_r = pre_t + E + 1;                          // [E + 1] routed rows before each position
    uint32_t* ball = (uint32_t*) (pre_r + E + 1);            // [NW] per warp: experts with rows; rows
    int32_t* wsum = (int32_t*) (ball + NW);
    int32_t* dsts = wsum + NW;                               // [8] part and layout row of this row's picks
    float* red = (float*) (dsts + 8);                        // [QT / 32] warp maxima of |x|
    // what does not come from the previous kernel, before it has finished
    const float bias = a.bias[t];
    const bool pad = a.padding != nullptr && a.padding[tok] != 0;
    const uint32_t r0 = ldcg(a.scratch + OFF_RDONE), s0 = ldcg(a.scratch + OFF_SDONE);
    float rcp[2] = {0.f, 0.f};
    if constexpr (F == NVFP4)
    {
        rcp[0] = rcp_img(__fmul_rn(1536.f, *a.a.wden));
        rcp[1] = rcp_img(__fmul_rn(1536.f, *a.c.wden));
    }
    mask[t] = 0u;
    STAMP(first, 8);
    pdl_wait();
    STAMP(first, 9);
    const bool peer = (a.flags & F_PEER) != 0;
    const uint32_t pseq = peer ? next_seq(*(const uint32_t*) (a.scratch + OFF_PSEQ)) : 0u;   // this call's sequence number

    // ---- the row quantized (while the routers run): 16 inputs per thread, the slot's copy first
    const bool act = t < QT;
    float v[16];
    for (int j = 0; j < 16; ++j) v[j] = 0.f;
    if (act)
    {
        const uint4* src = (const uint4*) (a.x + (size_t) tok * H + 16 * t);
        const uint4 p0 = src[0], p1 = src[1];
        if (a.flags & F_WRITE_X)
        {
            uint4* dst = (uint4*) (a.xb + (size_t) tok * H + 16 * t);
            dst[0] = p0;
            dst[1] = p1;
        }
        const uint32_t pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        for (int j = 0; j < 8; ++j)
        {
            v[2 * j] = __uint_as_float(pw[j] << 16);
            v[2 * j + 1] = __uint_as_float(pw[j] & 0xffff0000u);
        }
    }
    uint32_t q[4] = {0u, 0u, 0u, 0u}, sb = 0u;
    float amax = 0.f;
    if constexpr (F == NVFP4)
    {
        float m = 0.f;
        for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
        for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, i));
        if (act && lane == 0) red[warp] = m;
        __syncthreads();
        for (int i = 0; i < QT / 32; ++i) amax = fmaxf(amax, red[i]);
        const float enc = fminf(__fdiv_rn(1536.f, amax), FP32_MAX);
        const float dec = __fdiv_rn(1.f, enc);
        const float outer = __fmul_rn(amax, (float) (1.0 / 1536.0));
        if (act) nv4_block(v, enc, dec, outer, q[0], q[1], sb);
    }
    else
    {
        uint4 o;
        mx8_half(v, o, sb);
        q[0] = o.x, q[1] = o.y, q[2] = o.z, q[3] = o.w;
    }
    constexpr int QB = F == NVFP4 ? H / 2 : H;               // bytes of a quantized row
    constexpr int SC = F == NVFP4 ? H / 16 : H / 32;         // block scales per row
    constexpr int VB = F == NVFP4 ? 8 : 16;                  // value bytes per thread
    const bool scale_thread = F == NVFP4 ? act : (act && !(t & 1));
    const int scol = F == NVFP4 ? t : t >> 1;
    // one row out: the values and its block scale
    auto store = [&](uint8_t* qv, uint8_t* qs, int row)
    {
        if (act)
        {
            if constexpr (F == NVFP4) *(uint2*) (qv + (size_t) row * QB + VB * t) = make_uint2(q[0], q[1]);
            else *(uint4*) (qv + (size_t) row * QB + VB * t) = make_uint4(q[0], q[1], q[2], q[3]);
        }
        if (scale_thread) qs[sca_off(row, scol, SC)] = (uint8_t) sb;
    };
    // F_MEGA: one row into the megakernel's layout, block scales R128c4 with one 128-row atom per tile of 16 rows
    const bool mega = (a.flags & F_MEGA) != 0;
    // where the hot part ends and the tail begins in this call (a hot part that can grow: its word, read behind the
    // dependency wait, so every block of the call sees what the stream wrote before it)
    int hot_hi = a.a.hi, tail_lo = a.c.lo;
    if (mega && a.a.cap > 0)
    {
        hot_hi = min(max((int) ldcg(a.hot_hi), a.a.hi), a.a.cap);
        tail_lo = max(a.c.lo, hot_hi);
    }
    auto store_mega = [&](int row)
    {
        if (act)
        {
            if constexpr (F == NVFP4) *(uint2*) (a.m.qval + (size_t) row * QB + VB * t) = make_uint2(q[0], q[1]);
            else *(uint4*) (a.m.qval + (size_t) row * QB + VB * t) = make_uint4(q[0], q[1], q[2], q[3]);
        }
        if (scale_thread)
        {
            const int tile = row / MT, r = row % MT;
            a.m.qsca[(size_t) (tile * (SC / 4) + (scol >> 2)) * 512 + 16 * r + (scol & 3)] = (uint8_t) sb;
        }
    };
    STAMP(first, 10);
    if (a.flags & F_BAND_Q)
    {
        store(a.qvalb, a.qscab, tok);
        if constexpr (F == NVFP4) if (t == 0) a.qrowb[tok] = amax;
    }
    if (peer && (a.flags & F_PEER_EARLY))
    {
        // the row is in the second GPU's slot: visible to it (a fence behind the block's barrier), then said so, with
        // the call's sequence number. Thread 0 waits for the routers next: the fence costs this block nothing
        __syncthreads();
        if (t == 0)
        {
            fence_sys();
            *(volatile uint32_t*) ((char*) a.head + BOX_EARLY + tok * 4) = pseq;
            if (first) *(volatile unsigned long long*) ((char*) a.head + BOX_EHEAD) = head_word(pseq, (uint32_t) a.layer, (uint32_t) T);
        }
    }

    // ---- the picks, once every router has reported
    if (t == 0) wait_word(a.scratch, OFF_RDONE, r0, NR);
    __syncthreads();
    STAMP(first, 11);
    const float* part = (const float*) (a.scratch + OFF_PART) + ((size_t) tok * E + t) * 8;
    const uint4 pv = ldcg4(part);
    const float logit = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(pv.x), __uint_as_float(pv.y)),
                                                      __uint_as_float(pv.z)), __uint_as_float(pv.w)), ldcgf(part + 4));
    lg[t] = logit;
    // key: (order-preserving bits of sigmoid + bias, E - expert): the larger key wins, ties go to the lower expert
    const float sel = __fadd_rn(__fdiv_rn(1.f, __fadd_rn(1.f, exp_img(-logit))), bias);
    uint32_t hi = __float_as_uint(sel);
    hi ^= (hi & 0x80000000u) ? 0xffffffffu : 0x80000000u;
#ifdef R5_TIE_CKPT
    // equal values go to the lower checkpoint id: the positions' ids lie behind the bias (ink2/tie.py)
    uint32_t lo = ((uint32_t) (E - ((const int*) a.bias)[E + t]) << 16) | (uint32_t) (E - t);
#else
    uint32_t lo = (uint32_t) (E - t);
#endif
    // each warp's 8 largest
    #pragma unroll 1
    for (int r = 0; r < TOPK; ++r)
    {
        const uint32_t m = __reduce_max_sync(FULL, hi);
        const uint32_t l = __reduce_max_sync(FULL, hi == m ? lo : 0u);
        if (lane == 0)
        {
            chi[warp * TOPK + r] = m;
            clo[warp * TOPK + r] = l;
        }
        if (hi == m && lo == l) hi = 0u, lo = 0u;
    }
    __syncthreads();
    STAMP(first, 12);
    // warp 0: the 8 largest of the 96 (three candidates per lane); lane r ends up with pick r. Then the routing
    // weights, on every lane of the warp (lanes 8 and up on a spare logit, storing nothing)
    const bool pick = t < TOPK;
    int pos = -1, pi = -1;                                   // lane k < 8: pick k's position and part (0 hot, 1 tail)
    float wgt = 0.f, wam = 0.f;
    if (warp == 0)
    {
        uint64_t k0 = ((uint64_t) chi[lane] << 32) | clo[lane];
        uint64_t k1 = ((uint64_t) chi[lane + 32] << 32) | clo[lane + 32];
        uint64_t k2 = ((uint64_t) chi[lane + 64] << 32) | clo[lane + 64];
        #pragma unroll 1
        for (int r = 0; r < TOPK; ++r)
        {
            uint64_t best = k0 > k1 ? k0 : k1;
            best = best > k2 ? best : k2;
            const uint32_t m = __reduce_max_sync(FULL, (uint32_t) (best >> 32));
            const uint32_t l = __reduce_max_sync(FULL, (uint32_t) (best >> 32) == m ? (uint32_t) best : 0u);
            const uint64_t win = ((uint64_t) m << 32) | l;
            if (k0 == win) k0 = 0;
            if (k1 == win) k1 = 0;
            if (k2 == win) k2 = 0;
            if (lane == r) pos = E - (int) (l & 0xffffu);
        }
        const bool inb = pick && !pad && pos >= a.band_lo && pos < a.band_hi;
        if (pick && !pad) pi = (pos >= a.a.lo && pos < hot_hi) ? 0 : (pos >= tail_lo && pos < a.c.hi) ? 1 : -1;
        if constexpr (F == NVFP4) if (pi >= 0) wam = (pi ? a.c : a.a).wamax[pos - (pi ? a.c : a.a).lo];
        if (pick)
        {
            // the second GPU's ids first (the store is on its way; nothing here waits for it), then the picks by
            // position for the other rows' blocks: an exchange is stored when it returns, so the count that
            // follows tells them that all eight are there
            // (with a mailbox the ids are the last thing out, behind the weights and a fence: below)
            if (!peer) a.idsb[tok * TOPK + lane] = inb ? pos - a.band_lo : -1;
            atomicExch((int*) (a.scratch + OFF_SID + (tok * TOPK + lane) * 4), pad ? -1 : pos);
        }
        __syncwarp();
#ifndef R5_TEST_STALL                  // (a test build's first row never reports: the other rows' wait must trap)
        if (lane == 0) atomicAdd((unsigned int*) (a.scratch + OFF_SDONE), 1u);
#else
        if (lane == 0 && !first) atomicAdd((unsigned int*) (a.scratch + OFF_SDONE), 1u);
#endif
        STAMP(first, 13);
        if (inb && (a.flags & F_COUNT)) atomicAdd((unsigned long long*) (a.accb + pos), 1ull);
        // routing weights: the 8 picks' sigmoids, renormalized through their logs
        const float l = lg[pick ? pos : 0];
        const float lp = __fsub_rn(fminf(l, 0.f), log1p_img(exp_img(-fabsf(l))));
        float mx = lp;
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
        if (pick) w8[lane] = exp_img(__fsub_rn(lp, mx));
        __syncwarp();
        const float total = __fadd_rn(__fadd_rn(__fadd_rn(w8[0], w8[2]), __fadd_rn(w8[1], w8[3])),
                                      __fadd_rn(__fadd_rn(w8[4], w8[6]), __fadd_rn(w8[5], w8[7])));
        wgt = __fmul_rn(exp_img(__fsub_rn(lp, __fadd_rn(mx, log_img(total)))), a.route_scale);
        if (pick) a.gamb[tok * TOPK + lane] = inb ? wgt : 0.f;
        if (peer)
        {
            // the row (in the slot since this block's start) and its weights are out; the first row block: the done
            // word's zero too (the second GPU may answer at once). A fence makes them visible to the second GPU, then
            // the ids go out, each with the call's sequence number, and the head
            if (first && lane == 0 && a.m.done != nullptr) *(volatile uint32_t*) a.m.done = 0u;
            __syncwarp();
            if (lane == 0) fence_sys();
            __syncwarp();
            if (pick) a.idsb[tok * TOPK + lane] = id_word(pseq, inb ? pos - a.band_lo : 511);
            if (first && lane == 0)
            {
                *(volatile unsigned long long*) a.head = head_word(pseq, (uint32_t) a.layer, (uint32_t) T);
                *(uint32_t*) (a.scratch + OFF_PSEQ) = pseq;
                STAMP(true, 6);
            }
        }
        STAMP(first, 14);
        // every row's picks are needed for the layout
        if (lane == 0 && T > 1) wait_word(a.scratch, OFF_SDONE, s0, (uint32_t) T);
    }
    __syncthreads();
    STAMP(first, 15);

    // ---- the layout: every pick of the call against a row mask per expert -> tile, rank and row of this row's picks
    {
        // thread j: pick j of the call = (row j / 8, slot j % 8); its part: 0 hot, 1 tail, -1 neither
        const int p = t < T * TOPK ? (int32_t) ldcg(a.scratch + OFF_SID + t * 4) : -1;
        if ((p >= a.a.lo && p < hot_hi) || (p >= tail_lo && p < a.c.hi)) atomicOr(mask + p, 1u << (t >> 3));
    }
    __syncthreads();
    const uint32_t m = mask[t];
    const int cnt = __popc(m);
    if (mega)
    {
        // the megakernel's tiles: 16 rows each, an expert with more rows takes the next tile too; pre_t: the first
        // tile of each position (the tail's tiles follow the hot part's: the band's positions have no rows here)
        const int nt = (cnt + MT - 1) / MT;
        const int tot = __reduce_add_sync(FULL, nt);
        int sc = nt;
        for (int dlt = 1; dlt < 32; dlt <<= 1)
        {
            const int up = __shfl_up_sync(FULL, sc, dlt);
            if (lane >= dlt) sc += up;
        }
        if (lane == 0) wsum[warp] = tot;
        __syncthreads();
        int tb = 0;
        for (int w = 0; w < warp; ++w) tb += wsum[w];
        pre_t[t] = tb + sc - nt;
        if (t == E - 1) pre_t[E] = tb + tot;
        __syncthreads();
    }
    else
    {
        const uint32_t bal = __ballot_sync(FULL, m != 0u);
        const int tot = __reduce_add_sync(FULL, cnt);
        int sc = cnt;                                        // rows of this warp's experts up to this one
        for (int dlt = 1; dlt < 32; dlt <<= 1)
        {
            const int up = __shfl_up_sync(FULL, sc, dlt);
            if (lane >= dlt) sc += up;
        }
        if (lane == 0)
        {
            ball[warp] = bal;
            wsum[warp] = tot;
        }
        __syncthreads();
        int tb = 0, rb = 0;
        for (int w = 0; w < warp; ++w)
        {
            tb += __popc(ball[w]);
            rb += wsum[w];
        }
        pre_t[t] = tb + __popc(bal & ((1u << lane) - 1u));
        pre_r[t] = rb + sc - cnt;
        if (t == E - 1)
        {
            pre_t[E] = tb + __popc(bal);
            pre_r[E] = rb + tot;
        }
        __syncthreads();
    }
    STAMP(first, 16);
    if (pick)
    {
        // lane k: pick k of this row
        int d = -1;
        if (pi >= 0)
        {
            const Part& p = pi ? a.c : a.a;
            const uint32_t mm = mask[pos];
            const int rank = __popc(mm & ((1u << tok) - 1u));
            if (mega)
            {
                const int tile = pre_t[pos] + rank / MT;
                d = tile * MT + rank % MT;
                if (rank % MT == 0)
                {
                    a.m.tile_expert[tile] = pos - p.lo;
                    a.m.tile_end[tile] = tile * MT + min(MT, __popc(mm) - rank);
                }
                a.m.gammas[d] = wgt;
                if constexpr (F == NVFP4) a.m.qrow[d] = __fmul_rn(__fmul_rn(amax, wam), rcp[pi]);
                a.m.row_pick[d] = tok * TOPK + t;
                if (a.m.acc != nullptr) atomicAdd((unsigned long long*) (a.m.acc + pos), 1ull);
            }
            else
            {
                const int tile = pre_t[pos] - pre_t[p.lo];
                d = tile * a.tile + rank;
                p.rows[pre_r[pos] - pre_r[p.lo] + rank] = d;
                if (rank == 0)
                {
                    p.tiles[tile] = pos - p.lo;
                    p.tiles[p.mc + tile] = tile * a.tile + __popc(mm);
                }
                p.gammas[d] = wgt;
                if constexpr (F == NVFP4) p.qrow[d] = __fmul_rn(__fmul_rn(amax, wam), rcp[pi]);
            }
        }
        if (mega) a.m.src2dst[tok * TOPK + t] = d;
        else
        {
            a.a.src2dst[tok * TOPK + t] = pi == 0 ? d : -1;
            a.c.src2dst[tok * TOPK + t] = pi == 1 ? d : -1;
        }
        dsts[t] = pi < 0 ? -1 : (d | (pi << 30));
    }
    if (mega)
    {
        if (first)                                            // once per call: the totals; zero the megakernel's
        {                                                     // counters, the call's tile words and the done word
            const int nh = pre_t[hot_hi] - pre_t[a.a.lo], nt = pre_t[a.c.hi] - pre_t[tail_lo];
            if (t == 0)
            {
                a.m.num_tiles[0] = nh;
                a.m.num_tiles[1] = nt;
                // (with a mailbox the done word is zeroed earlier, before the ids go out)
                if (a.m.done != nullptr && !peer) *(volatile uint32_t*) a.m.done = 0u;
            }
            if (t < 5) a.m.task_counts[32 * t] = 0u;
            if (t == 5) a.m.task_counts[144] = 0u;            // (the done word as the megakernel's watchers see it)
            for (int i = t; i < 2 * (nh + nt); i += THREADS) a.m.tile_words[i] = 0ull;
        }
    }
    else if (first && t >= 8 && t < 10)                      // the tables' totals, once per call
    {
        const Part& p = t == 9 ? a.c : a.a;
        const int nt = pre_t[p.hi] - pre_t[p.lo];
        p.tiles[2 * p.mc] = nt;
        p.tiles[2 * p.mc + 1] = nt * a.tile;
        p.tiles[2 * p.mc + 2] = pre_r[p.hi] - pre_r[p.lo];
    }
    __syncthreads();
    STAMP(first, 17);
    // ---- the quantized row into each of its layout rows
    #pragma unroll 1
    for (int k = 0; k < TOPK; ++k)
    {
        const int32_t d = dsts[k];
        if (d < 0) continue;
        if (mega)
        {
            store_mega(d & 0x3fffffff);
            continue;
        }
        const Part& p = (d >> 30) ? a.c : a.a;
        store(p.qval, p.qsca, d & 0x3fffffff);
    }
    STAMP(first, 18);
}

}  // namespace

// grid NR + T, THREADS threads; dynamic shared memory: the router's (ET + T rounded up to eights) rows of ROWB bytes
template <int F>
__global__ void __launch_bounds__(THREADS) route5_kernel(const Args a)
{
    extern __shared__ __align__(16) char sm[];
    const int b = blockIdx.x;
    // the megakernel may launch at once: it reads nothing of this call before its dependency wait
    if (a.flags & F_MEGA) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (b < NR) router(a, sm);
    else token<F>(a, sm);
}

template __global__ void route5_kernel<NVFP4>(const Args);
template __global__ void route5_kernel<MXFP8>(const Args);

// The head that makes the second GPU's persistent kernel leave (one block, one thread; head null: nothing, a launch
// that only loads the kernel)
__global__ void route5_peer_leave(uint8_t* scratch, unsigned long long* head)
{
    if (blockIdx.x != 0 || threadIdx.x != 0 || head == nullptr) return;
    uint32_t* ps = (uint32_t*) (scratch + OFF_PSEQ);
    const uint32_t seq = next_seq(*ps);
    *ps = seq;
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(head), "l"(head_word(seq, 0u, 0u)) : "memory");
}

// what the host side must know: sizes of the argument block and the scratch, the grid's constants
__global__ void route5_info(uint32_t* out)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        out[0] = sizeof(Args);
        out[1] = sizeof(Part);
        out[2] = SCRATCH_BYTES;
        out[3] = NR;
        out[4] = THREADS;
        out[5] = ET * ROWB;          // shared memory: the router's weights, plus ROWB per row of the call (in eights)
        out[6] = ROWB;
        out[7] = R5_X_FMA;
        out[8] = 1;                  // blocks per row besides the routers
        out[9] = 0;                  // and blocks per call
    }
}
