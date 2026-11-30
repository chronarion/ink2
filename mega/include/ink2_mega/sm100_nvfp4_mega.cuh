// An NVFP4 MoE megakernel for one GPU (SM100 family) with the exact numerics of Inkling 2 Small's serving path:
// GEMM 1 (gate / up), the activation, its NVFP4 quantization, GEMM 2 (down) and each token's sum of its rows in one
// persistent launch, bit for bit what the TRT-LLM batched GEMMs, the image's activation kernel and the combine compute.
//
// Derived from DeepGEMM (MIT, Copyright (c) 2025 DeepSeek; see LICENSE.DeepGEMM at the top of the mega directory):
//   - trunk: include/deep_gemm/impls/sm100_nvfp4_mega_moe.cuh of the vllm-project/DeepGEMM fork (the routed NVFP4 path:
//     two BLOCK_K tiles per pipeline stage, 2-CTA block-scaled MMA, persistent task queue, TMEM epilogues);
//   - the TRT-LLM weight layout loads (rows shuffled in blocks of 32, block scales in the R128c4 layout) follow
//     include/deep_gemm/impls/sm100_fp4_fp4_mega_moe.cuh of the same fork.
// What was changed against the trunk:
//   - no dispatch: no per-expert counts, no count exchange between ranks, no token pulls into a ring, no workspace
//     cleaning, no grid or cross-rank barriers, no shared experts, one rank. The four dispatch warps are gone (384
//     threads per CTA instead of 512);
//   - the kernel starts at the scheduler. Its work is a task table that a routing kernel wrote before the launch: tiles
//     of BLOCK_M rows, one expert per tile (an expert with more rows takes several tiles), with the expert and end row
//     per tile and the number of tiles of each part. The table's size and the number of experts are run-time values,
//     so one compiled kernel serves every layer;
//   - two parts: experts in GPU memory, and experts in host memory (Grace) read in place through their own tensor
//     maps. A call's host tiles are computed by a lane of the last clusters (they take host tasks first, then join the
//     others), so the slow reads of host memory never hold up the tiles in GPU memory;
//   - the rows are read where the routing kernel put them: quantized values [rows][K / 2 bytes] in tiles of BLOCK_M rows
//     sorted by expert, one fp32 output scale per row, block scales in the R128c4 layout with one 128-row atom per tile;
//     the activation and each row's output live in dense buffers with one row per (token, slot) pick;
//   - expert weights are read in the TRT-LLM layout the serving engine keeps them in (no second copy), a pipeline
//     stage's 256 inputs in one request of 128 bytes per row (two cache lines: requests of one line per row read host
//     memory a fifth more slowly, and ever more slowly the more CTAs read it);
//   - the epilogues and the combine are Inkling's (exact.cuh):
//       GEMM 1:   gate / up = bf16(S1 * row scale); a = bf16(((softcap(g, 4) sigmoid(g)) softcap(u, 25)) gamma), stored
//                 as bf16 rows with the max |a| of each 16-block;
//       finalize: when all 36 blocks of a tile are done, the CTA whose block was counted last quantizes the tile's
//                 rows (row amax, the two-candidate NVFP4 rule with the image's fused error terms) into GEMM 2's
//                 operand buffers and stores each row's output scale (amax * w2_amax) * rcp(1536 * den2);
//       GEMM 2:   down = bf16(S2 * row scale), one row per (token, slot) in a row-indexed buffer;
//       combine:  per token, the rows of its slots in slot order summed in fp32, then another tier's fp32 partial (the
//                 RTX band) if given, one rounding to bf16; claimed per (token, 256 columns) by warps that have no GEMM
//                 work left, each waiting only for the GEMM 2 blocks of those columns, and for the partial's done
//                 word (set by the other device once the partial is in host memory) before it reads the partial. The
//                 word is in host memory, and warps that keep asking for it slow every read of host memory; so a
//                 few idle warps watch it and pass it on in a word in GPU memory, which the combine waits for.
// Hand-overs between CTAs are bits of two words per tile, published with asynchronous release reductions (a fenced
// release waits for all the SM's loads in flight) and read with acquire loads.
// The MMA sequence of the trunk is unchanged (same instruction, same K order, one accumulator).
#pragma once

#include <cstdint>
#include <cuda_fp4.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/nvfp4.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

#include <ink2_mega/exact.cuh>

namespace ink2_mega {

using namespace deep_gemm;

// What the routing kernel leaves for one call, the experts' scales and the kernel's own working buffers. Pointers are
// device memory unless noted.
struct MegaArgs {
    // Task table: tile t holds rows [t * BLOCK_M, tile_end[t]) of expert tile_expert[t]. The first num_tiles[0] tiles
    // are experts in GPU memory, the next num_tiles[1] experts in host memory (Grace), each tile's expert numbered
    // within its own part's weight tensors
    const int32_t* tile_expert;
    const int32_t* tile_end;
    const int32_t* num_tiles;
    // Zeroed by the routing kernel for every call: five claim counters 32 words apart (GEMM 1 tasks, GEMM 2 tasks,
    // combine units, host GEMM 1 tasks, host GEMM 2 tasks), word 144 of the same buffer (the other tier's done word as
    // the watchers saw it) and two words per tile: [2 t] bits 0..35 finished GEMM 1
    // blocks, bit 36 the tile's activation quantized; [2 t + 1] bits 0..35 finished GEMM 2 blocks, bits 48..63 the
    // count of GEMM 1 blocks that have ended (which CTA quantizes the tile)
    uint32_t* task_counts;
    uint64_t* tile_words;
    // Per layout row: output scale of GEMM 1, routing weight, and the row's pick (token * top-k + slot), which is its
    // row in the dense buffers below; per pick: layout row or -1
    const float* row_scale;
    const float* gammas;
    const int32_t* row_pick;
    const int32_t* src2dst;
    // The down projection's weight scales of each part: amax per expert, the outer-scale denominator (one value)
    const float* w2_amax;
    const float* w2_amax_host;
    const float* w2_den;
    const float* w2_den_host;
    // Working set. Dense, one row per pick: the bf16 activation [picks][I], the max |a| per 16-block [picks][I / 16],
    // each pick's output [picks][H]. By layout row: the output scale of GEMM 2 [rows], the quantized activation
    // [rows][I / 2] with its block scales ([I / 64][tiles * 128] words, one 128-row atom per tile)
    nv_bfloat16* act;
    float* act_bmax;
    float* row_scale2;
    uint8_t* l2_acts;
    uint8_t* l2_sf;
    nv_bfloat16* down;
    // Another tier's fp32 partial [tokens][H], added to each token's sum before the rounding (the RTX band), or null;
    // if extra_done is given (a word in host memory that the other tier sets once the partial is complete, zeroed by
    // the routing kernel), the partial is read only after the word is seen set
    const float* extra;
    const uint32_t* extra_done;
    uint32_t num_tokens;
    // Clusters that take the host tiles (the last ones of the grid) when a call has any
    uint32_t lane_clusters;
    // Bit 0: a cluster that has no work left on the tiles in GPU memory helps with what is left of the host tiles,
    // once its own tasks are done (kMegaSteal)
    uint32_t flags;
    uint32_t reserved;
    // Diagnosis only: 32 clock values per CTA (builds with INK2_MEGA_STAMPS), the bf16 gate / up outputs [rows][2 I]
    // with gate_i at column 2 i and up_i at 2 i + 1 (builds with INK2_MEGA_TAP); null when unused
    uint64_t* stamps;
    nv_bfloat16* tap_gu;
};

#ifdef INK2_MEGA_STAMPS
#define INK2_MEGA_STAMP(k, cond) \
    do { if (args.stamps != nullptr and (cond)) args.stamps[blockIdx.x * 32 + (k)] = static_cast<uint64_t>(clock64()); } while (0)
#define INK2_MEGA_FIRST(k) (args.stamps != nullptr and args.stamps[blockIdx.x * 32 + (k)] == 0)
#else
#define INK2_MEGA_STAMP(k, cond) do {} while (0)
#define INK2_MEGA_FIRST(k) false
#endif

enum class BlockPhase : uint32_t { None = 0, Linear1 = 1, Linear2 = 2 };

constexpr uint32_t kMegaSteal = 1;

struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t expert_idx;
    uint32_t n_cluster_idx;
    uint32_t tile_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;
    uint32_t is_host;           // the expert's weights are in host memory (the host part's tensor maps)

    CUTLASS_DEVICE uint32_t is_valid() const { return block_phase != BlockPhase::None; }
    CUTLASS_DEVICE uint32_t get_umma_aligned_valid_m() const { return math::align(valid_m, 16u); }
};

#if defined(__CUDACC__)

// ---- memory ordering between CTAs (all with a compiler barrier) ---------------------------------------------------------
CUTLASS_DEVICE void bar_sync(const uint32_t& barrier_idx, const uint32_t& num_threads) {
    asm volatile("bar.sync %0, %1;" :: "r"(barrier_idx), "r"(num_threads) : "memory");
}

CUTLASS_DEVICE uint64_t ld_acquire_gpu(const uint64_t* ptr) {
    uint64_t ret;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE uint32_t ld_relaxed_gpu(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE float ld_relaxed_gpu(const float* ptr) {
    return __uint_as_float(ld_relaxed_gpu(reinterpret_cast<const uint32_t*>(ptr)));
}

CUTLASS_DEVICE uint32_t ld_acquire_gpu(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ret) : "l"(ptr) : "memory");
    return ret;
}

// A word another device sets (in host memory): acquire at system scope
CUTLASS_DEVICE uint32_t ld_acquire_sys(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ret) : "l"(ptr) : "memory");
    return ret;
}

// 16 bytes another device wrote (in host memory), read after the acquire of its done word: strong at system scope, so
// no copy cached before the write can be returned
CUTLASS_DEVICE float4 ld_relaxed_sys_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.relaxed.sys.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}

CUTLASS_DEVICE void red_or_release_gpu(uint64_t* ptr, const uint64_t& value) {
    asm volatile("red.release.gpu.global.or.b64 [%0], %1;" :: "l"(ptr), "l"(value) : "memory");
}

// Publish a bit of a tile word (each bit is added once, so the add is an OR) with release semantics at GPU scope.
// The asynchronous reduction does not stall the warp behind the SM's other memory traffic, which the fenced form
// (MEMBAR.ALL.GPU, then the reduction) waits for: several microseconds while the weights stream
// (INK2_MEGA_FENCED_RELEASE: the fenced form, for measurements)
CUTLASS_DEVICE void publish_bit(uint64_t* ptr, const uint64_t& bit) {
#ifdef INK2_MEGA_FENCED_RELEASE
    red_or_release_gpu(ptr, bit);
#else
    asm volatile("red.async.release.gpu.global.add.u64 [%0], %1;" :: "l"(ptr), "l"(bit) : "memory");
#endif
}

CUTLASS_DEVICE uint64_t atom_add_relaxed_gpu(uint64_t* ptr, const uint64_t& value) {
    uint64_t ret;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(ret) : "l"(ptr), "l"(value) : "memory");
    return ret;
}

CUTLASS_DEVICE void fence_proxy_async_global() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

// 16 bytes from L2 (not through this SM's L1: the data was written by other SMs during this launch)
CUTLASS_DEVICE uint4 ld_l2(const void* ptr) {
    return __ldcg(reinterpret_cast<const uint4*>(ptr));
}

// Spin until `pred()` holds. A wait that never ends is a fault, not a hang: the bound is 2^26 polls, seconds
// (INK2_MEGA_SPIN_LOG2: a shorter bound, for the test that provokes it)
#ifndef INK2_MEGA_SPIN_LOG2
#define INK2_MEGA_SPIN_LOG2 26
#endif
template <typename pred_t>
CUTLASS_DEVICE void spin_until(const pred_t& pred) {
    uint32_t spins = 0;
    while (not pred()) {
        if (++ spins == (1u << INK2_MEGA_SPIN_LOG2))
            asm volatile("trap;");
    }
}

// The other tier's done word as this kernel's warps see it: word kSeenWord of the claim counters' buffer (GPU memory,
// zeroed by the routing kernel). The done word itself is in host memory, and a warp that keeps asking for it at
// system scope costs the link: measured with CTAs that only load, a polling warp in each of 144 CTAs takes 19-27% off
// the rate at which 8 others read host memory (two polling warps per CTA: two thirds), while 16 polling CTAs take
// nothing. So the combine's warps do not ask the host word. In each of the first kNumDoneWatchClusters clusters, the
// two warps of the second CTA that have no other work (MMA issue and scheduling are the leader's) ask, one thread
// each; the first to see the word set publishes it in the seen word, which the combine's warps wait for (an acquire
// at GPU scope: free). A waiting call also sees the word sooner than one poll takes: eight polls are in flight
// (-DINK2_MEGA_DIRECT_DONE: every waiting warp asks the host word, for measurements)
constexpr uint32_t kSeenWord = 144;
#ifndef INK2_MEGA_WATCH_CLUSTERS
#define INK2_MEGA_WATCH_CLUSTERS 4
#endif
constexpr uint32_t kNumDoneWatchClusters = INK2_MEGA_WATCH_CLUSTERS;

CUTLASS_DEVICE void watch_done_word(const MegaArgs& args, const uint32_t& lane_idx) {
#ifndef INK2_MEGA_DIRECT_DONE
    if (lane_idx == 0) {
        uint32_t* seen = args.task_counts + kSeenWord;
        // (a wait that never ends is a fault, as every wait here; the second test: another watcher was first)
        spin_until([&]() { return ld_acquire_sys(args.extra_done) != 0u or ld_relaxed_gpu(seen) != 0u; });
        asm volatile("red.release.gpu.global.or.b32 [%0], 1;" :: "l"(seen) : "memory");
    }
#endif
}

// Whether the other tier's partial may be read (one look)
CUTLASS_DEVICE bool done_word_seen(const MegaArgs& args) {
#ifndef INK2_MEGA_DIRECT_DONE
    return ld_acquire_gpu(args.task_counts + kSeenWord) != 0u;
#else
    return ld_acquire_sys(args.extra_done) != 0u;
#endif
}

// The two-stage task queue between the scheduling warp of the leader CTA and every other warp of the cluster
// (DeepGEMM's MegaMoEScheduler without the routing state)
struct TaskQueue {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t stage_idx = 0, phase = 0;
    Barrier* full_barriers;
    Barrier* empty_barriers;
    TaskInfo* task_infos;

    CUTLASS_DEVICE TaskQueue(Barrier* full_barriers, Barrier* empty_barriers, TaskInfo* task_infos):
        full_barriers(full_barriers), empty_barriers(empty_barriers), task_infos(task_infos) {}

    CUTLASS_DEVICE void advance() {
        stage_idx ^= 1;
        phase ^= stage_idx == 0;
    }

    CUTLASS_DEVICE bool get_next_task(TaskInfo& task_info) {
        full_barriers[stage_idx].wait(phase);
        task_info = task_infos[stage_idx];
        advance();
        return task_info.is_valid();
    }

    CUTLASS_DEVICE void release_task_info() const {
        // Complete metadata reads before the scheduler can overwrite this slot
        ptx::fence_acq_rel_cta();
        empty_barriers[stage_idx ^ 1].arrive(0u);
    }

    CUTLASS_DEVICE void wait_empty() {
        empty_barriers[stage_idx].wait(phase ^ 1);
    }

    // Both slots released: every task published so far has had its accumulator handed to the epilogue (the slot
    // published last is the other one; its release completes that barrier's phase `phase` if the current slot is 1,
    // else `phase ^ 1`). Before any publication, this returns at once
    CUTLASS_DEVICE void wait_drained() {
        wait_empty();
        empty_barriers[stage_idx ^ 1].wait(stage_idx == 1 ? phase : phase ^ 1);
    }

    CUTLASS_DEVICE void publish(const TaskInfo& task_info, const uint32_t& lane_idx) {
        if (lane_idx < 2) {
            full_barriers[stage_idx].arrive_and_expect_tx(sizeof(TaskInfo), lane_idx);
            ptx::st_async_cluster(task_infos + stage_idx, task_info, lane_idx, full_barriers[stage_idx]);
        }
        __syncwarp();
        advance();
    }
};

template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t kNumMaxTiles,
    uint32_t kNumPipelineStages,
    uint32_t kNumSMs,
    uint32_t kActFmaCols,
    bool kStaticFirstWave,
    uint32_t SF_BLOCK_M = 128, uint32_t SF_BLOCK_N = 128,
    uint32_t kNumNonEpilogueThreads = 128, uint32_t kNumEpilogueThreads = 256,
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumSFTokens = kNumMaxTiles * SF_BLOCK_M
>
struct MegaConfig {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    static constexpr uint32_t kGranK = 16;
    static constexpr uint32_t LAYOUT_AD_M = 128;
    static constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    static constexpr uint32_t UMMA_N = BLOCK_M;                 // A and B are swapped: the rows are the MMA's N side
    static constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;       // each CTA of the cluster loads half of the rows
    static constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    static constexpr uint32_t kNumRoutedTilesPerStage = 2;      // two BLOCK_K tiles per pipeline stage
    static constexpr uint32_t ROUTED_STAGE_K = BLOCK_K * kNumRoutedTilesPerStage;
    static constexpr uint32_t kSwizzleCDMode = 128;
    static constexpr uint32_t kNumEpilogueStages = 2;
    static constexpr uint32_t kSharedMemoryAlignment = 1024;
    static constexpr uint32_t kNumScheduleStages = 2;
    static constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;
    static constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;     // activation channels per GEMM 1 block
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL1Clusters = kNumL1BlockNs / 2;
    static constexpr uint32_t kNumL2Clusters = kNumL2BlockNs / 2;
    static constexpr uint32_t kNumActBlocks = kIntermediateHidden / 16;    // 16-blocks of an activation row
    // The tile words: one bit per finished GEMM 1 block and the bit of the quantized activation; one bit per GEMM 2 block
    static constexpr uint32_t kActReadyBit = 36;
    static constexpr uint64_t kL1DoneMask = (1ull << kNumL1BlockNs) - 1;
    // The second word's bits 48..63 count the GEMM 1 blocks that have ended (the election of the finalizing CTA)
    static constexpr uint32_t kElectShift = 48;
    // The combine works in units of (token, 256 columns): the columns of one GEMM 2 cluster task
    static constexpr uint32_t kCombineCols = 2 * BLOCK_N;
    static constexpr uint32_t kNumCombineChunks = kHidden / kCombineCols;

    // Bytes per CTA and tile that the tensor-map loads deliver
    static constexpr uint32_t kRoutedABytes = LOAD_BLOCK_M * BLOCK_K / 2, kRoutedBBytes = LOAD_BLOCK_N * BLOCK_K / 2;
    static constexpr uint32_t kRoutedSFABytes = SF_BLOCK_M * (BLOCK_K / 64) * 4, kRoutedSFBBytes = SF_BLOCK_N * (BLOCK_K / 64) * 4;

    struct SharedStorage {
        // GEMM 2's epilogue: a store block of bf16 rows, transposed through shared memory
        alignas(kSharedMemoryAlignment) nv_bfloat16 smem_d[kNumEpilogueWarpgroups][STORE_BLOCK_M * BLOCK_N];
        alignas(kSharedMemoryAlignment) uint8_t smem_a[kNumPipelineStages][kRoutedABytes * kNumRoutedTilesPerStage];
        alignas(kSharedMemoryAlignment) uint8_t smem_b[kNumPipelineStages][kRoutedBBytes * kNumRoutedTilesPerStage];
        uint32_t smem_sfa[kNumPipelineStages][SF_BLOCK_M * (ROUTED_STAGE_K / 64)];
        uint32_t smem_sfb[kNumPipelineStages][SF_BLOCK_N * (ROUTED_STAGE_K / 64)];
        // The finalize stage: each row's quantization scales, and whether this CTA quantizes the tile
        exact::RowQuant fin_rows[BLOCK_M];
        uint32_t fin_flag;
        // The combine: the first unit of this CTA's epilogue warps
        uint32_t combine_base;
        TaskInfo task_infos[kNumScheduleStages];
        Barrier full_barriers[kNumPipelineStages];
        Barrier empty_barriers[kNumPipelineStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
    };

    // Tensor memory: two accumulator stages, then one column group per K = 64 scale group of a stage for each operand
    static constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    static constexpr uint32_t kNumSFSubblocks = ROUTED_STAGE_K / 64;
    static constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32 * kNumSFSubblocks;
    static constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32 * kNumSFSubblocks;
    static constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    static constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    static constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;

    static constexpr uint32_t kSmemBytes = sizeof(SharedStorage);
    static constexpr uint32_t kThreads = kNumThreads;
};

// The finalize stage of one tile, run by the 256 epilogue threads of the CTA that finished the tile's last GEMM 1
// block: (1) each row's amax from the per-block maxima, its quantization scales and GEMM 2's output scale; (2) every
// 16-block of the rows quantized into GEMM 2's operand buffers; (3) the tile's activation bit set
template <typename Config, uint32_t kIntermediateHidden, uint32_t BLOCK_M, uint32_t kNumEpilogueThreads,
          uint32_t kActFmaCols, uint32_t kNumSFTokens, uint32_t kBarrierIdx>
CUTLASS_DEVICE void finalize_tile(const MegaArgs& args, typename Config::SharedStorage& smem, const uint32_t& tile_idx,
                                  const uint32_t& valid_m, const uint32_t& expert_idx, const bool& is_host,
                                  const uint32_t& epilogue_warp_idx, const uint32_t& lane_idx) {
    constexpr uint32_t kNumBlocks = Config::kNumActBlocks;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    DG_STATIC_ASSERT(BLOCK_M <= 32, "A lane holds the pick of one row of the tile");
    const uint32_t m_idx = tile_idx * BLOCK_M;
    const uint32_t thread_idx = epilogue_warp_idx * 32 + lane_idx;

    // 0. Every GEMM 1 block of the tile has ended (the election), but their releases are asynchronous: wait until all
    // 36 are visible, which also makes their values visible to this CTA's loads below
    uint64_t* l1_word = args.tile_words + 2 * tile_idx;
    // The rows' picks (their rows in the dense buffers): lane r of every warp holds row r's
    const uint32_t lane_pick = lane_idx < valid_m ? static_cast<uint32_t>(__ldg(args.row_pick + m_idx + lane_idx)) : 0u;
    spin_until([&]() { return (ld_acquire_gpu(l1_word) & Config::kL1DoneMask) == Config::kL1DoneMask; });
    const uint32_t num_pairs = valid_m * kNumBlocks;
    const auto block_src = [&](const uint32_t& p) {
        const uint32_t r = p / kNumBlocks, b = p - r * kNumBlocks;
        const uint32_t pick = __shfl_sync(0xffffffff, lane_pick, r);
        return args.act + static_cast<uint64_t>(pick) * kIntermediateHidden + b * 16;
    };

#ifndef INK2_MEGA_FIN_PLAIN
    // The values of this thread's first (row, 16-block) are loaded while the row scales are computed (every lane
    // takes part in the pick exchange; lanes past the tile's pairs load nothing)
    uint4 cur_lo = make_uint4(0, 0, 0, 0), cur_hi = make_uint4(0, 0, 0, 0);
    {
        const nv_bfloat16* src = block_src(thread_idx < num_pairs ? thread_idx : 0u);
        if (thread_idx < num_pairs) {
            cur_lo = ld_l2(src);
            cur_hi = ld_l2(src + 8);
        }
    }
#endif

    // 1. Row scales (a warp per row)
    const float rcp2 = exact::rcp_den((is_host ? args.w2_den_host : args.w2_den)[0]);
    const float w_amax = (is_host ? args.w2_amax_host : args.w2_amax)[expert_idx];
    for (uint32_t r = epilogue_warp_idx; r < valid_m; r += kNumEpilogueWarps) {
        const uint32_t pick = __shfl_sync(0xffffffff, lane_pick, r);
        const float* bmax = args.act_bmax + static_cast<uint64_t>(pick) * kNumBlocks;
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < (kNumBlocks + 31) / 32; ++ i) {
            if (lane_idx + 32 * i < kNumBlocks)
                amax = fmaxf(amax, __ldcg(bmax + lane_idx + 32 * i));
        }
        #pragma unroll
        for (uint32_t i = 16; i > 0; i >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, i));
        if (lane_idx == 0) {
            smem.fin_rows[r] = exact::row_quant(amax);
            args.row_scale2[m_idx + r] = exact::row_scale(amax, w_amax, rcp2);
        }
    }
    bar_sync(kBarrierIdx, kNumEpilogueThreads);
    INK2_MEGA_STAMP(18, thread_idx == 0 and INK2_MEGA_FIRST(18));

    // 2. Every (row, 16-block) of the tile; the first kActFmaCols columns with the fused error term. The next
    // pair's values are loaded while this one is quantized. All lanes of a warp run the same number of iterations
    // (the pick exchange needs the whole warp); a lane past the tile's pairs stores nothing
    const uint32_t num_iters = (num_pairs + kNumEpilogueThreads - 1) / kNumEpilogueThreads;
    for (uint32_t it = 0, p = thread_idx; it < num_iters; ++ it, p += kNumEpilogueThreads) {
        const bool valid = p < num_pairs;
        const uint32_t r = p / kNumBlocks, b = p - r * kNumBlocks;
#ifndef INK2_MEGA_FIN_PLAIN
        const uint4 lo = cur_lo, hi = cur_hi;
        {
            const uint32_t q = p + kNumEpilogueThreads;
            const nv_bfloat16* src = block_src(q < num_pairs ? q : 0u);
            if (q < num_pairs) {
                cur_lo = ld_l2(src);
                cur_hi = ld_l2(src + 8);
            }
        }
#else
        const nv_bfloat16* src = block_src(valid ? p : 0u);
        uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
        if (valid) {
            lo = ld_l2(src);
            hi = ld_l2(src + 8);
        }
#endif
        if (not valid)
            continue;
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float x[16];
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++ j) {
            x[2 * j] = __uint_as_float(words[j] << 16);
            x[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
        }
        const exact::RowQuant rq = smem.fin_rows[r];
        uint32_t w0, w1, scale_byte;
        exact::quantize_block(x, rq, b * 16 < kActFmaCols, w0, w1, scale_byte);
        *reinterpret_cast<uint2*>(args.l2_acts + static_cast<uint64_t>(m_idx + r) * (kIntermediateHidden / 2) + b * 8) =
            make_uint2(w0, w1);
        // Block scale (row r, block b): byte b % 4 of the word of K chunk b / 4 at the row's place in the tile's atom
        args.l2_sf[(static_cast<uint64_t>(b / 4) * kNumSFTokens + tile_idx * 128 + r * 4) * 4 + b % 4] =
            static_cast<uint8_t>(scale_byte);
    }

    // 3. The tile's GEMM 2 tasks may read it (through the tensor-map unit: the async proxy)
    INK2_MEGA_STAMP(19, thread_idx == 0 and INK2_MEGA_FIRST(19));
    fence_proxy_async_global();
    bar_sync(kBarrierIdx, kNumEpilogueThreads);
    if (thread_idx == 0)
        publish_bit(l1_word, 1ull << Config::kActReadyBit);
}

template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t kNumMaxTiles,
    uint32_t kNumPipelineStages,
    uint32_t kNumSMs,
    uint32_t kActFmaCols,
    bool kStaticFirstWave,
    uint32_t kNumHbmStages,
    uint32_t SF_BLOCK_M = 128, uint32_t SF_BLOCK_N = 128,
    uint32_t kNumNonEpilogueThreads = 128, uint32_t kNumEpilogueThreads = 256,
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumSFTokens = kNumMaxTiles * SF_BLOCK_M
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_nvfp4_mega_impl(void* y,
                      const MegaArgs args,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_host,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf_host,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_host,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf_host) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000))
    using Config = MegaConfig<kHidden, kIntermediateHidden, kNumTopk, BLOCK_M, BLOCK_N, BLOCK_K, STORE_BLOCK_M,
                              kNumMaxTiles, kNumPipelineStages, kNumSMs, kActFmaCols, kStaticFirstWave>;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    using SharedStorage = typename Config::SharedStorage;
    using routed_dtype_t = cutlass::float_e2m1_t;

    // Template checks
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads == 256, "Two epilogue warpgroups");
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0 and BLOCK_M <= 32, "One 128-row scale atom per tile holds up to 32 rows");
    DG_STATIC_ASSERT(BLOCK_N == 128 and SF_BLOCK_M == 128 and SF_BLOCK_N == 128, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K == 128 and Config::kNumRoutedTilesPerStage == 2, "The loads below move 64-byte rows of the "
                     "call's rows and 128-byte rows of the weights");
    DG_STATIC_ASSERT(kHidden % 256 == 0 and kIntermediateHidden % 256 == 0, "Invalid hidden sizes");
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA clusters");
    DG_STATIC_ASSERT(Config::kNumL1BlockNs <= Config::kActReadyBit and Config::kNumL2BlockNs <= 64, "Tile words too small");
    DG_STATIC_ASSERT(L1_SHAPE_K % Config::ROUTED_STAGE_K == 0 and L2_SHAPE_K % Config::ROUTED_STAGE_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(kNumPipelineStages >= 2 and kNumPipelineStages <= 32, "Invalid number of stages");
    DG_STATIC_ASSERT(kActFmaCols % 16 == 0 and kActFmaCols <= kIntermediateHidden, "Fused columns: whole 16-blocks");
    DG_STATIC_ASSERT(kHidden % Config::kCombineCols == 0 and Config::kCombineCols == 32 * 8, "A combine unit: 8 columns per lane");
    DG_STATIC_ASSERT(kNumTopk <= 32u, "Top-k must fit in a single warp");

    constexpr uint32_t UMMA_M = Config::UMMA_M;
    constexpr uint32_t UMMA_N = Config::UMMA_N;
    constexpr uint32_t LOAD_BLOCK_M = Config::LOAD_BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N = Config::LOAD_BLOCK_N;
    constexpr uint32_t kNumRoutedTilesPerStage = Config::kNumRoutedTilesPerStage;
    constexpr uint32_t ROUTED_STAGE_K = Config::ROUTED_STAGE_K;
    constexpr uint32_t kSwizzleCDMode = Config::kSwizzleCDMode;
    constexpr uint32_t kNumEpilogueStages = Config::kNumEpilogueStages;
    constexpr uint32_t kNumScheduleStages = Config::kNumScheduleStages;
    constexpr uint32_t kNumScheduleConsumerThreads = Config::kNumScheduleConsumerThreads;
    constexpr uint32_t L1_OUT_BLOCK_N = Config::L1_OUT_BLOCK_N;
    constexpr uint32_t kNumL1BlockNs = Config::kNumL1BlockNs;
    constexpr uint32_t kNumL1Clusters = Config::kNumL1Clusters;
    constexpr uint32_t kNumL2Clusters = Config::kNumL2Clusters;
    constexpr uint32_t kNumActBlocks = Config::kNumActBlocks;
    constexpr uint32_t kRoutedABytes = Config::kRoutedABytes, kRoutedBBytes = Config::kRoutedBBytes;
    constexpr uint32_t kRoutedSFABytes = Config::kRoutedSFABytes, kRoutedSFBBytes = Config::kRoutedSFBBytes;
    constexpr uint32_t kNumSFSubblocks = Config::kNumSFSubblocks;
    constexpr uint32_t kNumTmemCols = Config::kNumTmemCols;
    constexpr uint32_t kTmemStartColOfSFA = Config::kTmemStartColOfSFA;
    constexpr uint32_t kTmemStartColOfSFB = Config::kTmemStartColOfSFB;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    INK2_MEGA_STAMP(0, warp_idx == 0 and lane_idx == 0);

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
    } else if (warp_idx == 1) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_host);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf_host);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_host);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf_host);
    }

    // Shared memory
    extern __shared__ __align__(Config::kSharedMemoryAlignment) uint8_t smem_buffer[];
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // A cluster sync is essential for 2CTA tensor memory allocation
    cute::cluster_arrive_relaxed();
    cute::cluster_wait();

    // Initialization
    if (warp_idx == 2) {
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumPipelineStages; ++ i) {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();
    INK2_MEGA_STAMP(1, warp_idx == 0 and lane_idx == 0);

    // Wait for the routing kernel
    cudaGridDependencySynchronize();
    INK2_MEGA_STAMP(2, warp_idx == 0 and lane_idx == 0);

    TaskQueue queue(shared_storage.task_info_full_barriers,
                    shared_storage.task_info_empty_barriers,
                    shared_storage.task_infos);

    // Pipeline depth of this CTA: in a call with host tiles, the lane's CTAs use every stage (host memory is far
    // away: more bytes in flight keep its reads at the link's rate), the others kNumHbmStages (a release waits for the
    // SM's loads in flight, so fewer stages hand a tile over sooner). Both CTAs of a cluster agree (one cluster index)
    DG_STATIC_ASSERT(kNumHbmStages >= 2 and kNumHbmStages <= kNumPipelineStages, "Invalid pipeline depth");
    const uint32_t num_stages = [&]() {
        constexpr uint32_t kNumClusters = kNumSMs / 2;
        const uint32_t lane = args.num_tiles[1] > 0 ? cute::min(args.lane_clusters, kNumClusters - 1) : 0u;
        return sm_idx / 2 + lane >= kNumClusters ? kNumPipelineStages : kNumHbmStages;
    }();

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == num_stages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kEpilogueFullBarrierIdx = 1;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 2;

    // Adjust registers
    constexpr uint32_t kNumNonEpilogueRegisters = 40;
    constexpr uint32_t kNumEpilogueRegisters = 208;
    DG_STATIC_ASSERT(kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 64512, "Too many registers");

    if (warp_idx == 0) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // TMA load warp for the rows with their block scales
        TaskInfo task_info;
        while (queue.get_next_task(task_info)) {
            const bool is_l1 = task_info.block_phase == BlockPhase::Linear1;
            const auto tensor_map_a_ptr = is_l1 ? &tensor_map_l1_acts : &tensor_map_l2_acts;
            const auto num_k_blocks = task_info.shape_k / ROUTED_STAGE_K;
            const uint32_t tile_idx = task_info.tile_idx;

            if (not is_l1) {
                // A GEMM 2 task reads the tile's quantized activation: wait until the finalize stage has written it
                const uint64_t* word = args.tile_words + 2 * tile_idx;
                INK2_MEGA_STAMP(20, lane_idx == 0 and INK2_MEGA_FIRST(20));
                spin_until([&]() { return (ld_acquire_gpu(word) >> Config::kActReadyBit) & 1ull; });
                fence_proxy_async_global();
                INK2_MEGA_STAMP(21, lane_idx == 0 and INK2_MEGA_FIRST(21));
            }

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Row offsets: the non-leader CTA takes the second half of the tile's (16-aligned) rows
                uint32_t m_idx = tile_idx * BLOCK_M;
                const uint32_t k_idx = k_block_idx * ROUTED_STAGE_K;
                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t r = 0; r < kNumRoutedTilesPerStage; ++ r) {
                        tma::copy<BLOCK_K, LOAD_BLOCK_M, BLOCK_K / 2, routed_dtype_t>(
                            tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx],
                            reinterpret_cast<routed_dtype_t*>(shared_storage.smem_a[stage_idx] + r * kRoutedABytes),
                            k_idx + r * BLOCK_K, m_idx, 2);
                        auto* sf_dst = shared_storage.smem_sfa[stage_idx] + r * SF_BLOCK_M * (BLOCK_K / 64);
                        const uint32_t sf_k_chunk = (k_block_idx * kNumRoutedTilesPerStage + r) * (BLOCK_K / 64);
                        if (is_l1) {
                            // The routing kernel's block scales: [tile][K chunk][128 words] (R128c4, one atom per tile)
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                &tensor_map_l1_acts_sf,
                                reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]),
                                static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                sf_dst, 0, sf_k_chunk, tile_idx);
                        } else {
                            // The kernel's own: [K chunk][tile * 128 words]
                            tma::copy<SF_BLOCK_M, BLOCK_K / 64, 0>(
                                &tensor_map_l2_acts_sf, &shared_storage.full_barriers[stage_idx],
                                sf_dst, tile_idx * SF_BLOCK_M, sf_k_chunk, 2);
                        }
                    }
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            (kRoutedABytes + kRoutedSFABytes) * 2 * kNumRoutedTilesPerStage);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
                INK2_MEGA_STAMP(13, lane_idx == 0 and INK2_MEGA_FIRST(13));
            }
        }
    } else if (warp_idx == 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // TMA load warp for the weights with their block scales, in the TRT-LLM layout. It never waits for the other
        // tiles: a GEMM 2 task's weights stream into the pipeline while its activation is still being quantized.
        // Every routed weight tile is read once per launch: its L2 cache lines are marked evict-first
        // (INK2_MEGA_WEIGHTS_EVICT_NORMAL: the default policy, for measurements)
#ifdef INK2_MEGA_WEIGHTS_EVICT_NORMAL
        constexpr uint64_t kWeightCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
#else
        constexpr uint64_t kWeightCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
#endif
        // (INK2_MEGA_HOST_EVICT_NORMAL: the default policy for the host part's weights, for measurements)
#ifdef INK2_MEGA_HOST_EVICT_NORMAL
        constexpr uint64_t kHostWeightCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
#else
        constexpr uint64_t kHostWeightCacheHint = kWeightCacheHint;
#endif
        TaskInfo task_info;
        while (queue.get_next_task(task_info)) {
            const bool is_l1 = task_info.block_phase == BlockPhase::Linear1;
            const auto shape_n = task_info.shape_n;
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = task_info.shape_k / ROUTED_STAGE_K;
            // Row of the expert's block in its part's weight tensor (rows of all experts back to back)
            const uint32_t n_idx = task_info.expert_idx * shape_n + n_block_idx * BLOCK_N;
            auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
            // The part's tensor maps: GPU memory, or host memory read in place (the lane's tiles)
            const bool is_host = task_info.is_host != 0;
            const auto* map_w13 = is_host ? &tensor_map_l1_weights_host : &tensor_map_l1_weights;
            const auto* map_s13 = is_host ? &tensor_map_l1_weights_sf_host : &tensor_map_l1_weights_sf;
            const auto* map_w2 = is_host ? &tensor_map_l2_weights_host : &tensor_map_l2_weights;
            const auto* map_s2 = is_host ? &tensor_map_l2_weights_sf_host : &tensor_map_l2_weights_sf;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);

                if (cute::elect_one_sync()) {
#ifndef INK2_MEGA_NARROW_WEIGHTS
                    // The stage's 256 inputs in one request per operand: 128 bytes per weight row (a 128-byte swizzle
                    // atom), and the four scale words per row that go with them
                    {
                        const uint32_t k_idx = k_block_idx * ROUTED_STAGE_K;
                        auto* b_dst = shared_storage.smem_b[stage_idx];
                        auto* sf_dst = shared_storage.smem_sfb[stage_idx];
                        const uint32_t sf_k_chunk = k_idx / 64;
                        const uint32_t sf_row_block = n_idx / 128;
                        const uint64_t hint = is_host ? kHostWeightCacheHint : kWeightCacheHint;
                        if (is_l1) {
                            // Gate / up rows as stored (shuffled in blocks of 32): the epilogue undoes the order
                            if (is_host and kHostWeightCacheHint != kWeightCacheHint) {
                                tma::copy<ROUTED_STAGE_K, LOAD_BLOCK_N, ROUTED_STAGE_K / 2, routed_dtype_t, false, kHostWeightCacheHint>(
                                    map_w13, &shared_storage.full_barriers[stage_idx],
                                    reinterpret_cast<routed_dtype_t*>(b_dst), k_idx, n_idx, 2);
                            } else {
                                tma::copy<ROUTED_STAGE_K, LOAD_BLOCK_N, ROUTED_STAGE_K / 2, routed_dtype_t, false, kWeightCacheHint>(
                                    map_w13, &shared_storage.full_barriers[stage_idx],
                                    reinterpret_cast<routed_dtype_t*>(b_dst), k_idx, n_idx, 2);
                            }
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                map_s13, full, hint, sf_dst, 0, sf_k_chunk, sf_row_block);
                        } else {
                            // Down rows: the 4-D map walks each block of 32 stored rows in the original row order
                            // (stored row 8 b + a holds row 4 a + b), and the 5-D map does the same for the scales
                            cute::SM100_TMA_2SM_LOAD_4D::copy(
                                map_w2, full, hint, b_dst, k_idx / 2, 0, 0, n_idx / 32);
                            cute::SM100_TMA_2SM_LOAD_5D::copy(
                                map_s2, full, hint, sf_dst, 0, 0, 0, sf_k_chunk, sf_row_block);
                        }
                    }
#else
                    // (measurement switch: two requests of 64 bytes per row, as the trunk loads them)
                    #pragma unroll
                    for (uint32_t r = 0; r < kNumRoutedTilesPerStage; ++ r) {
                        const uint32_t k_idx = k_block_idx * ROUTED_STAGE_K + r * BLOCK_K;
                        auto* b_dst = shared_storage.smem_b[stage_idx] + r * kRoutedBBytes;
                        auto* sf_dst = shared_storage.smem_sfb[stage_idx] + r * SF_BLOCK_N * (BLOCK_K / 64);
                        const uint32_t sf_k_chunk = k_idx / 64;
                        const uint32_t sf_row_block = n_idx / 128;
                        const uint64_t hint = is_host ? kHostWeightCacheHint : kWeightCacheHint;
                        if (is_l1) {
                            if (is_host and kHostWeightCacheHint != kWeightCacheHint) {
                                tma::copy<BLOCK_K, LOAD_BLOCK_N, BLOCK_K / 2, routed_dtype_t, false, kHostWeightCacheHint>(
                                    map_w13, &shared_storage.full_barriers[stage_idx],
                                    reinterpret_cast<routed_dtype_t*>(b_dst), k_idx, n_idx, 2);
                            } else {
                                tma::copy<BLOCK_K, LOAD_BLOCK_N, BLOCK_K / 2, routed_dtype_t, false, kWeightCacheHint>(
                                    map_w13, &shared_storage.full_barriers[stage_idx],
                                    reinterpret_cast<routed_dtype_t*>(b_dst), k_idx, n_idx, 2);
                            }
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                map_s13, full, hint, sf_dst, 0, sf_k_chunk, sf_row_block);
                        } else {
                            cute::SM100_TMA_2SM_LOAD_4D::copy(
                                map_w2, full, hint, b_dst, k_idx / 2, 0, 0, n_idx / 32);
                            cute::SM100_TMA_2SM_LOAD_5D::copy(
                                map_s2, full, hint, sf_dst, 0, 0, 0, sf_k_chunk, sf_row_block);
                        }
                    }
#endif
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            (kRoutedBBytes + kRoutedSFBBytes) * 2 * kNumRoutedTilesPerStage);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
                INK2_MEGA_STAMP(4, lane_idx == 0 and INK2_MEGA_FIRST(4));
            }
        }
    } else if (warp_idx == 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta) {
            // Instruction descriptor with block scaling. A and B are always swapped
            auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                    routed_dtype_t, routed_dtype_t, float, cutlass::float_ue4m3_t,
                    UMMA_M, UMMA_N,
                    cute::UMMA::Major::K, cute::UMMA::Major::K
                >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            auto routed_a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, BLOCK_K, BLOCK_K / 2>(
                reinterpret_cast<routed_dtype_t*>(shared_storage.smem_a[0]), 0, 0);
#ifndef INK2_MEGA_NARROW_WEIGHTS
            // (the weights of a stage: one tile of 128 rows x 128 bytes under a 128-byte swizzle)
            auto routed_b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, ROUTED_STAGE_K, ROUTED_STAGE_K / 2>(
                reinterpret_cast<routed_dtype_t*>(shared_storage.smem_b[0]), 0, 0);
#else
            auto routed_b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, BLOCK_K, BLOCK_K / 2>(
                reinterpret_cast<routed_dtype_t*>(shared_storage.smem_b[0]), 0, 0);
#endif
            const uint32_t routed_a_desc_lo = routed_a_desc.lo;
            const uint32_t routed_b_desc_lo = routed_b_desc.lo;

            // Checks for MMA instructions
            DG_STATIC_ASSERT(UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256,
                             "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            TaskInfo task_info;
            while (queue.get_next_task(task_info)) {
                const auto num_k_blocks = task_info.shape_k / ROUTED_STAGE_K;

                // Dynamic update of UMMA N based on effective M
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());

                // Wait tensor memory empty barrier arrival
                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                // Empty barrier arrival
                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                // Launch MMAs
                #pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait TMA load completion
                    shared_storage.full_barriers[stage_idx].wait(phase);
                    ptx::tcgen05_after_thread_sync();
                    INK2_MEGA_STAMP(5, lane_idx == 0 and INK2_MEGA_FIRST(5));

                    if (cute::elect_one_sync()) {
                        // Each NVFP4 instruction consumes K = 64 and four E4M3 scales. The stage holds
                        // `kNumRoutedTilesPerStage` consecutive BLOCK_K tiles (A, B and scale factors)
                        constexpr uint32_t kNumKPerTile = BLOCK_K / 64;
                        #pragma unroll
                        for (uint32_t k = 0; k < ROUTED_STAGE_K / 64; ++ k) {
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            if (k % kNumSFSubblocks == 0) {
                                #pragma unroll
                                for (uint32_t j = 0; j < kNumSFSubblocks; ++ j) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < SF_BLOCK_M / 128; ++ i) {
                                        mma::sm100::replace_smem_desc_addr(sf_desc,
                                            shared_storage.smem_sfa[stage_idx] + (k + j) * SF_BLOCK_M + i * 128);
                                        cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + j * (SF_BLOCK_M / 32) + i * 4);
                                    }
                                    mma::sm100::replace_smem_desc_addr(sf_desc,
                                        shared_storage.smem_sfb[stage_idx] + (k + j) * SF_BLOCK_N);
                                    cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + j * (SF_BLOCK_N / 32));
                                }
                            }
                            routed_a_desc.lo = routed_a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16 +
                                (k / kNumKPerTile) * (kRoutedABytes / 16) + (k % kNumKPerTile) * 2;
#ifndef INK2_MEGA_NARROW_WEIGHTS
                            routed_b_desc.lo = routed_b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16 + k * 2;
#else
                            routed_b_desc.lo = routed_b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16 +
                                (k / kNumKPerTile) * (kRoutedBBytes / 16) + (k % kNumKPerTile) * 2;
#endif
                            ptx::SM100_MMA_NVF4_2x1SM_SS::fma(
                                routed_b_desc, routed_a_desc, accum_stage_idx * UMMA_N,
                                k_block_idx > 0 or k > 0,
                                mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, 0, 0),
                                kTmemStartColOfSFB + (k % kNumSFSubblocks) * (SF_BLOCK_N / 32),
                                kTmemStartColOfSFA + (k % kNumSFSubblocks) * (SF_BLOCK_M / 32));
                        }
                    }
                    __syncwarp();

                    // Commit to the mbarrier object
                    // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by `tcgen05.commit`
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
            }

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0) {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages].wait(accum_phase_idx);
            }
        } else if (args.extra_done != nullptr and sm_idx / 2 < kNumDoneWatchClusters) {
            watch_done_word(args, lane_idx);
        }
    } else if (warp_idx == 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // The scheduler of the leader CTA: claims (tile, N cluster) tasks from counters shared by all clusters. All
        // GEMM 1 tasks of a part are claimed before its first GEMM 2 task, so no GEMM 2 task waits for an unclaimed
        // block. When the call has host tiles, the last `lane_clusters` clusters (the lane) take them, GEMM 1 then
        // GEMM 2, before they join the other clusters on the tiles in GPU memory; no other cluster takes a host
        // tile, so the reads of host memory never hold up the tiles in GPU memory
        if (is_leader_cta) {
            const uint32_t num_hbm_tiles = cute::min(static_cast<uint32_t>(args.num_tiles[0]), kNumMaxTiles);
            const uint32_t num_host_tiles = cute::min(static_cast<uint32_t>(args.num_tiles[1]), kNumMaxTiles - num_hbm_tiles);
            constexpr uint32_t kNumClusters = kNumSMs / 2;
            const uint32_t lane = num_host_tiles > 0 ? cute::min(args.lane_clusters, kNumClusters - 1) : 0u;
            // (host tiles and no lane: nobody would compute them, and the combine would wait for ever)
            if (num_host_tiles > 0 and lane == 0)
                asm volatile("trap;");
            const uint32_t num_hbm_clusters = kNumClusters - lane;
            const uint32_t cluster_idx = sm_idx / 2;
            const bool is_lane = cluster_idx >= num_hbm_clusters;
            // Phases: 0 host GEMM 1, 1 host GEMM 2, 2 GEMM 1, 3 GEMM 2. Their tasks, and their counters (32 words
            // apart; [64] is the combine's)
            const auto num_tasks = [&](const uint32_t& ph) {
                return (ph < 2 ? num_host_tiles : num_hbm_tiles) * ((ph & 1) ? kNumL2Clusters : kNumL1Clusters);
            };
            const auto counter = [&](const uint32_t& ph) {
                return args.task_counts + (ph == 0 ? 96u : ph == 1 ? 128u : ph == 2 ? 0u : 32u);
            };
            // With a static first wave, each cluster starts on a task of its first phase without touching the counter
            // (lane cluster j on host task j, the others on task `cluster_idx`), which then counts from the number
            // of clusters that started that way
            const auto static_offset = [&](const uint32_t& ph) {
                return not kStaticFirstWave ? 0u : ph == 0 ? lane : ph == 2 ? num_hbm_clusters : 0u;
            };
            const uint32_t static_task = is_lane ? cluster_idx - num_hbm_clusters : cluster_idx;
            // The phases in this cluster's order: the lane takes host tasks first, then joins the tiles in GPU memory;
            // the other clusters take the tiles in GPU memory, and with kMegaSteal then help with what is left of the
            // host tiles. They claim a host task only once their own tasks are done: a claimed task waits in the
            // cluster's queue behind its earlier ones, and a host task claimed behind a GEMM 2 task that waits for
            // a hand-over would hold up the host tiles instead of speeding them up
            const bool steal = (args.flags & kMegaSteal) != 0 and num_host_tiles > 0;
            const uint32_t num_steps = is_lane ? 4u : (steal ? 4u : 2u);
            const auto phase_of = [&](const uint32_t& step) { return is_lane ? step : (step + 2u) & 3u; };
            uint32_t step = 0, phase = phase_of(0);
            bool first = kStaticFirstWave, drained = is_lane;
            const auto claim = [&](uint32_t* count_ptr) {
                uint32_t result = 0;
                if (cute::elect_one_sync())
                    result = ptx::atomic_add(count_ptr, 1u);
                return ptx::exchange(result, 0);
            };
            while (true) {
                queue.wait_empty();

                uint32_t task_idx = 0;
                bool found = false;
                while (not found and step < num_steps) {
                    phase = phase_of(step);
                    if (num_tasks(phase) > 0) {             // (a phase without tasks costs no claim)
                        if (phase < 2 and not drained) {
                            queue.wait_drained();
                            drained = true;
                        }
                        task_idx = first ? static_task : claim(counter(phase)) + static_offset(phase);
                        found = task_idx < num_tasks(phase);
                    }
                    first = false;
                    if (not found)
                        ++ step;
                }
                if (not found)
                    break;
                if (phase == 3 or phase == 1)
                    INK2_MEGA_STAMP(11, lane_idx == 0 and INK2_MEGA_FIRST(11));
                const bool is_l1 = phase == 0 or phase == 2;
                const bool is_host = phase < 2;
                const uint32_t num_clusters_per_tile = is_l1 ? kNumL1Clusters : kNumL2Clusters;
                const uint32_t tile_idx = task_idx / num_clusters_per_tile + (is_host ? num_hbm_tiles : 0u);
                const uint32_t expert_idx = static_cast<uint32_t>(args.tile_expert[tile_idx]);
                const uint32_t valid_m = static_cast<uint32_t>(args.tile_end[tile_idx]) - tile_idx * BLOCK_M;
                TaskInfo task_info;
                task_info.block_phase = is_l1 ? BlockPhase::Linear1 : BlockPhase::Linear2;
                task_info.expert_idx = expert_idx;
                task_info.n_cluster_idx = task_idx % num_clusters_per_tile;
                task_info.tile_idx = tile_idx;
                task_info.valid_m = cute::min(valid_m, BLOCK_M);
                task_info.shape_n = is_l1 ? L1_SHAPE_N : L2_SHAPE_N;
                task_info.shape_k = is_l1 ? L1_SHAPE_K : L2_SHAPE_K;
                task_info.is_host = is_host ? 1u : 0u;
                queue.publish(task_info, lane_idx);
                INK2_MEGA_STAMP(3, lane_idx == 0 and INK2_MEGA_FIRST(3));
            }

            // Sentinel
            TaskInfo none;
            none.block_phase = BlockPhase::None;
            none.expert_idx = none.n_cluster_idx = none.tile_idx = none.valid_m = none.shape_n = none.shape_k = none.is_host = 0;
            queue.publish(none, lane_idx);
            INK2_MEGA_STAMP(12, lane_idx == 0);
        } else if (args.extra_done != nullptr and sm_idx / 2 < kNumDoneWatchClusters) {
            watch_done_word(args, lane_idx);
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - kNumNonEpilogueThreads / 32;
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;

        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4 (each warp: 32 tensor-memory lanes)
        //  - a warpgroup's rows are taken in atoms of 8: a lane holds rows 2 (lane % 4) and 2 (lane % 4) + 1 of an atom
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M = 8;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtoms = WG_BLOCK_M / ATOM_M;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0 and WG_BLOCK_M <= 32, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        TaskInfo task_info;
        while (queue.get_next_task(task_info)) {
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t tile_idx = task_info.tile_idx;
            const uint32_t m_idx = tile_idx * BLOCK_M;
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const uint32_t n_idx = n_block_idx * BLOCK_N;
            const uint32_t wg_start_m = epilogue_wg_idx * WG_BLOCK_M;
            const bool wg_row_valid = lane_idx < WG_BLOCK_M and wg_start_m + lane_idx < valid_m;
            uint64_t* l1_word = args.tile_words + 2 * tile_idx;
            const bool is_l1 = task_info.block_phase == BlockPhase::Linear1;

            // Per row of this warpgroup (lane i: row wg_start_m + i): the output scale of the task's GEMM, and for
            // GEMM 1 the routing weight. They do not depend on the accumulator, so they are read while the MMAs run
            // (GEMM 2's scales once the tile's finalize stage has stored them: it also released the operands the
            // task's MMAs wait for, so this wait ends before the accumulator is ready)
            float row_scale_v = 0.0f, row_gamma = 0.0f;
            // and each row's pick: its row in the dense activation and output buffers
            const uint32_t row_pick_v = wg_row_valid ? static_cast<uint32_t>(__ldg(args.row_pick + m_idx + wg_start_m + lane_idx)) : 0u;
#ifndef INK2_MEGA_LATE_SCALES
            if (is_l1) {
                row_scale_v = wg_row_valid ? args.row_scale[m_idx + wg_start_m + lane_idx] : 0.0f;
                row_gamma = wg_row_valid ? args.gammas[m_idx + wg_start_m + lane_idx] : 0.0f;
            } else {
                spin_until([&]() { return (ld_acquire_gpu(l1_word) >> Config::kActReadyBit) & 1ull; });
                row_scale_v = wg_row_valid ? ld_relaxed_gpu(args.row_scale2 + m_idx + wg_start_m + lane_idx) : 0.0f;
            }
#endif

            // Wait UMMA arrival
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();
            INK2_MEGA_STAMP(6, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(6));

            // Now we can release the task
            queue.release_task_info();

#ifdef INK2_MEGA_LATE_SCALES
            // (measurement switch: the per-row inputs read after the accumulator is ready, as S2 did)
            if (is_l1) {
                row_scale_v = wg_row_valid ? args.row_scale[m_idx + wg_start_m + lane_idx] : 0.0f;
                row_gamma = wg_row_valid ? args.gammas[m_idx + wg_start_m + lane_idx] : 0.0f;
            } else {
                (void) ld_acquire_gpu(l1_word);
                row_scale_v = wg_row_valid ? ld_relaxed_gpu(args.row_scale2 + m_idx + wg_start_m + lane_idx) : 0.0f;
            }
#endif

            if (is_l1) {
                const float row_rs1 = row_scale_v;

                // TMEM -> registers. In the stored (shuffled) row order a lane holds the gate and the up row of two
                // output channels: channel 2 g (k = 0) and 2 g + 1 (k = 1) of the warp's 16, g = lane / 4
                uint2 raw[kNumAtoms][4];
                #pragma unroll
                for (uint32_t j = 0; j < kNumAtoms; ++ j) {
                    if (wg_start_m + j * ATOM_M < valid_m) {
                        const uint32_t tmem_addr = accum_stage_idx * UMMA_N + wg_start_m + j * ATOM_M;
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                            raw[j][0].x, raw[j][0].y, raw[j][1].x, raw[j][1].y);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                            raw[j][2].x, raw[j][2].y, raw[j][3].x, raw[j][3].y);
                    }
                }
                cutlass::arch::fence_view_async_tmem_load();
                ptx::tcgen05_before_thread_sync();
                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);

                // The warp's 16 channels of this block: one 16-block of the activation row
                const uint32_t channel = n_block_idx * L1_OUT_BLOCK_N + warp_idx_in_wg * 16 + (lane_idx / 4) * 2;
                const uint32_t act_block = n_block_idx * (L1_OUT_BLOCK_N / 16) + warp_idx_in_wg;
                #pragma unroll
                for (uint32_t j = 0; j < kNumAtoms; ++ j) {
                    if (wg_start_m + j * ATOM_M >= valid_m)
                        break;
                    // Rows x = 2 (lane % 4) and y = x + 1 of the atom (relative to the warpgroup's first row)
                    const uint32_t row_x = j * ATOM_M + (lane_idx % 4) * 2;
                    const float rs_x = ptx::exchange(row_rs1, row_x), rs_y = ptx::exchange(row_rs1, row_x + 1);
                    const float gamma_x = ptx::exchange(row_gamma, row_x), gamma_y = ptx::exchange(row_gamma, row_x + 1);
                    const uint32_t pick_x = ptx::exchange(row_pick_v, row_x), pick_y = ptx::exchange(row_pick_v, row_x + 1);
                    float a[2][2];
                    #pragma unroll
                    for (uint32_t k = 0; k < 2; ++ k) {
                        // gate / up = bf16(S1 * row scale): the TRT-LLM GEMM's epilogue (times 1.0 after it: exact)
                        const float2 gv = *reinterpret_cast<const float2*>(&raw[j][k * 2 + 0]);
                        const float2 uv = *reinterpret_cast<const float2*>(&raw[j][k * 2 + 1]);
                        const float g_x = __bfloat162float(__float2bfloat16_rn(__fmul_rn(gv.x, rs_x)));
                        const float g_y = __bfloat162float(__float2bfloat16_rn(__fmul_rn(gv.y, rs_y)));
                        const float u_x = __bfloat162float(__float2bfloat16_rn(__fmul_rn(uv.x, rs_x)));
                        const float u_y = __bfloat162float(__float2bfloat16_rn(__fmul_rn(uv.y, rs_y)));
#ifdef INK2_MEGA_TAP
                        if (args.tap_gu != nullptr) {
                            const uint32_t c = channel + k;
                            if (wg_start_m + row_x < valid_m) {
                                auto* t = args.tap_gu + static_cast<uint64_t>(m_idx + wg_start_m + row_x) * (2 * kIntermediateHidden) + 2 * c;
                                t[0] = __float2bfloat16_rn(g_x);
                                t[1] = __float2bfloat16_rn(u_x);
                            }
                            if (wg_start_m + row_x + 1 < valid_m) {
                                auto* t = args.tap_gu + static_cast<uint64_t>(m_idx + wg_start_m + row_x + 1) * (2 * kIntermediateHidden) + 2 * c;
                                t[0] = __float2bfloat16_rn(g_y);
                                t[1] = __float2bfloat16_rn(u_y);
                            }
                        }
#endif
                        a[k][0] = exact::situ(g_x, u_x, gamma_x);
                        a[k][1] = exact::situ(g_y, u_y, gamma_y);
                    }

                    // max |a| of the block, per row: the lanes with the same lane % 4 hold the row's 16 channels
                    float m_x = fmaxf(fabsf(a[0][0]), fabsf(a[1][0]));
                    float m_y = fmaxf(fabsf(a[0][1]), fabsf(a[1][1]));
                    #pragma unroll
                    for (uint32_t i = 4; i < 32; i <<= 1) {
                        m_x = fmaxf(m_x, __shfl_xor_sync(0xffffffff, m_x, i));
                        m_y = fmaxf(m_y, __shfl_xor_sync(0xffffffff, m_y, i));
                    }

                    // The two rows' channels 2 g and 2 g + 1 as one bf16 pair each, and the block maxima
                    const uint32_t tile_row_x = wg_start_m + row_x;
                    if (tile_row_x < valid_m) {
                        const auto row = static_cast<uint64_t>(pick_x);
                        *reinterpret_cast<__nv_bfloat162*>(args.act + row * kIntermediateHidden + channel) =
                            __floats2bfloat162_rn(a[0][0], a[1][0]);
                        if (lane_idx < 4)
                            args.act_bmax[row * kNumActBlocks + act_block] = m_x;
                    }
                    if (tile_row_x + 1 < valid_m) {
                        const auto row = static_cast<uint64_t>(pick_y);
                        *reinterpret_cast<__nv_bfloat162*>(args.act + row * kIntermediateHidden + channel) =
                            __floats2bfloat162_rn(a[0][1], a[1][1]);
                        if (lane_idx < 4)
                            args.act_bmax[row * kNumActBlocks + act_block] = m_y;
                    }
                }

                // Count this block of the tile. The CTA whose block completes the tile quantizes the tile's rows
                INK2_MEGA_STAMP(16, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(16));
                bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
                if (epilogue_warp_idx == 0 and lane_idx == 0) {
                    // Publish the block's values (release), then count the block in the election word: the CTA whose
                    // count is the tile's last quantizes the tile (the election carries no data, so it is relaxed)
                    publish_bit(l1_word, 1ull << n_block_idx);
                    const uint64_t count = atom_add_relaxed_gpu(l1_word + 1, 1ull << Config::kElectShift) >> Config::kElectShift;
                    shared_storage.fin_flag = count == kNumL1BlockNs - 1;
                    INK2_MEGA_STAMP(17, INK2_MEGA_FIRST(17));
                }
                bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
                INK2_MEGA_STAMP(8, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(8));
                if (ptx::ld_shared(&shared_storage.fin_flag)) {
                    INK2_MEGA_STAMP(14, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(14));
                    finalize_tile<Config, kIntermediateHidden, BLOCK_M, kNumEpilogueThreads, kActFmaCols, kNumSFTokens,
                                  kEpilogueFullBarrierIdx>(
                        args, shared_storage, tile_idx, valid_m, task_info.expert_idx, task_info.is_host != 0,
                        epilogue_warp_idx, lane_idx);
                    INK2_MEGA_STAMP(15, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(15));
                }
            } else {
                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

                // The rows' output scales (read above, after the tile's activation bit)
                const float row_rs2 = row_scale_v;

                // L2 BF16 epilogue: every row's output block goes to its pick's row of the buffer the combine reads
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid row range
                    if (wg_start_m + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + wg_start_m + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        // down = bf16(S2 * row scale): values 2 v hold row x = 2 (lane % 4) of the atom, 2 v + 1 row x + 1
                        const uint32_t row_x = s * STORE_BLOCK_M + i * ATOM_M + (lane_idx % 4) * 2;
                        const float rs_x = ptx::exchange(row_rs2, row_x), rs_y = ptx::exchange(row_rs2, row_x + 1);
                        #pragma unroll
                        for (uint32_t v = 0; v < ATOM_M; ++ v)
                            values[v] = __float_as_uint(__fmul_rn(__uint_as_float(values[v]), (v & 1) ? rs_y : rs_x));

                        // Wait shared memory release from the previous store block
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == kNumAtomsPerStore - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d[epilogue_wg_idx]) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                            i * ATOM_M * kSwizzleCDMode +
                            row * (kNumBankGroupBytes * 8) +
                            (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]),
                            smem_ptr
                        );
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Each warp writes 2 rows (lane_idx / 16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;
                    // The rows' picks (their rows in the dense output buffer), exchanged before any lane leaves
                    uint32_t store_picks[kNumRowsPerWarp];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j)
                        store_picks[j] = __shfl_sync(0xffffffff, row_pick_v, s * STORE_BLOCK_M + j * 8 + warp_idx_in_wg * 2 + lane_idx / 16);

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = wg_start_m + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the tile's rows
                        if (m_idx_in_block >= valid_m)
                            break;

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Write the row's block
                        const auto dst_ptr = math::advance_ptr<float4>(
                            args.down,
                            static_cast<uint64_t>(store_picks[j]) * (kHidden * sizeof(nv_bfloat16)) +
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *dst_ptr = packed;
                    }
                }

                // Ensure the next epilogue safe to use shared memory, then mark this block of the tile as done
                bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
                if (epilogue_warp_idx == 0 and lane_idx == 0)
                    publish_bit(l1_word + 1, 1ull << n_block_idx);
                __syncwarp();
            }
        }

        INK2_MEGA_STAMP(7, epilogue_warp_idx == 0 and lane_idx == 0);

        // This CTA has no GEMM work left: the kernel after the MoE may launch now (it waits for this one's completion
        // before it reads anything)
        cudaTriggerProgrammaticLaunchCompletion();

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Combine: per (token, 256 columns), the rows of the token's slots in slot order summed in fp32, another tier's
        // partial added, one rounding to bf16. Units are claimed in token order by warps without GEMM work: the CTA
        // claims one unit per epilogue warp with one atomic, then each warp claims its next unit alone
        constexpr uint32_t kNumCombineChunks = Config::kNumCombineChunks;
        const uint32_t num_units = args.num_tokens * kNumCombineChunks;
        uint32_t* unit_counter = args.task_counts + 64;
        if (epilogue_warp_idx == 0 and lane_idx == 0)
            shared_storage.combine_base = ptx::atomic_add(unit_counter, kNumEpilogueWarps);
        bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
        uint32_t unit = ptx::ld_shared(&shared_storage.combine_base) + epilogue_warp_idx;
        // The other tier's partial may be read once its done word is seen set (each warp checks once)
        bool extra_ready = args.extra_done == nullptr;
        while (unit < num_units) {
            const uint32_t token_idx = unit / kNumCombineChunks;
            const uint32_t chunk_idx = unit - token_idx * kNumCombineChunks;
            const uint32_t col = chunk_idx * Config::kCombineCols + lane_idx * 8;

            // What the GEMMs do not write is read at once: each lane < top-k holds one slot's layout row, every lane
            // its eight columns of the partial if it is there already. A partial written by another device is read
            // only once its done word is seen set (as the watchers pass it on; then at system scope); if it is not set
            // yet, the slots are summed first and the warp waits for the word afterwards, so only the partial's add and
            // the store remain behind the other device
            const int stored_row = lane_idx < kNumTopk ? args.src2dst[token_idx * kNumTopk + lane_idx] : -1;
            const auto load_extra = [&](float* ev) {
                const float* extra_src = args.extra + static_cast<uint64_t>(token_idx) * kHidden + col;
                float4 e0, e1;
                if (args.extra_done != nullptr) {
                    e0 = ld_relaxed_sys_f4(extra_src);
                    e1 = ld_relaxed_sys_f4(extra_src + 4);
                } else {
                    e0 = reinterpret_cast<const float4*>(extra_src)[0];
                    e1 = reinterpret_cast<const float4*>(extra_src)[1];
                }
                ev[0] = e0.x, ev[1] = e0.y, ev[2] = e0.z, ev[3] = e0.w, ev[4] = e1.x, ev[5] = e1.y, ev[6] = e1.z, ev[7] = e1.w;
            };
            float ev[8];
            bool have_extra = false;
            if (args.extra != nullptr) {
                if (not extra_ready)        // one look at the word (it is usually set already when the GPU is last)
                    extra_ready = __all_sync(0xffffffff, done_word_seen(args));
                if (extra_ready) {
                    load_extra(ev);
                    have_extra = true;
                }
            }

            // Wait until GEMM 2 has written these columns of every row of the token
            const uint64_t need = 3ull << (2 * chunk_idx);
            const uint64_t* l2_word = args.tile_words + 2 * (stored_row >= 0 ? static_cast<uint32_t>(stored_row) / BLOCK_M : 0u) + 1;
            spin_until([&]() {
                return __all_sync(0xffffffff, stored_row < 0 or (ld_acquire_gpu(l2_word) & need) == need);
            });
            INK2_MEGA_STAMP(9, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(9));

            // Eight columns per lane: the rows of all slots in flight at once (a pick's row of the dense buffer), then
            // the sum in slot order
            uint4 rows[kNumTopk];
            #pragma unroll
            for (uint32_t slot = 0; slot < kNumTopk; ++ slot) {
                const int r = __shfl_sync(0xffffffff, stored_row, slot);
                if (r >= 0)
                    rows[slot] = ld_l2(args.down + static_cast<uint64_t>(token_idx * kNumTopk + slot) * kHidden + col);
            }
            float acc[8];
            #pragma unroll
            for (uint32_t v = 0; v < 8; ++ v)
                acc[v] = 0.0f;
            #pragma unroll
            for (uint32_t slot = 0; slot < kNumTopk; ++ slot) {
                const int r = __shfl_sync(0xffffffff, stored_row, slot);
                if (r >= 0) {
                    const uint32_t w[4] = {rows[slot].x, rows[slot].y, rows[slot].z, rows[slot].w};
                    #pragma unroll
                    for (uint32_t v = 0; v < 4; ++ v) {
                        acc[2 * v] = __fadd_rn(acc[2 * v], __uint_as_float(w[v] << 16));
                        acc[2 * v + 1] = __fadd_rn(acc[2 * v + 1], __uint_as_float(w[v] & 0xffff0000u));
                    }
                }
            }
            if (args.extra != nullptr) {
                if (not have_extra) {
                    // The other device's done word (a bounded wait: a partial that never arrives is a fault, never a
                    // silent drop)
                    spin_until([&]() { return __all_sync(0xffffffff, done_word_seen(args)); });
                    extra_ready = true;
                    load_extra(ev);
                }
                #pragma unroll
                for (uint32_t v = 0; v < 8; ++ v)
                    acc[v] = __fadd_rn(acc[v], ev[v]);
            }
            uint4 out;
            uint32_t* o = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (uint32_t v = 0; v < 4; ++ v) {
                const __nv_bfloat162 pair = __floats2bfloat162_rn(acc[2 * v], acc[2 * v + 1]);
                o[v] = *reinterpret_cast<const uint32_t*>(&pair);
            }
            *reinterpret_cast<uint4*>(static_cast<nv_bfloat16*>(y) + static_cast<uint64_t>(token_idx) * kHidden + col) = out;

            // The next unit
            uint32_t next = num_units;
            if (lane_idx == 0 and ld_relaxed_gpu(unit_counter) < num_units)
                next = ptx::atomic_add(unit_counter, 1u);
            unit = __shfl_sync(0xffffffff, next, 0);
        }
        INK2_MEGA_STAMP(10, epilogue_warp_idx == 0 and lane_idx == 0);
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports the SM100 family");
#endif
}

#endif  // __CUDACC__

} // namespace ink2_mega
