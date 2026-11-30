// A stripped NVFP4 MoE megakernel for one GPU (SM100 family): GEMM 1 (gate / up), activation with its re-quantization,
// GEMM 2 (down) and the weighted sum of each token's rows in one persistent launch.
//
// Derived from DeepGEMM (MIT, Copyright (c) 2025 DeepSeek; see LICENSE.DeepGEMM at the top of the mega directory):
//   - trunk: include/deep_gemm/impls/sm100_nvfp4_mega_moe.cuh of the vllm-project/DeepGEMM fork (the routed NVFP4 path:
//     two BLOCK_K tiles per pipeline stage, 2-CTA block-scaled MMA, the SwiGLU epilogue with a static activation scale,
//     the weighted combine);
//   - the TRT-LLM weight layout loads (rows shuffled in blocks of 32, block scales in the R128c4 layout) follow
//     include/deep_gemm/impls/sm100_fp4_fp4_mega_moe.cuh of the same fork.
// What was changed against the trunk:
//   - no dispatch: no per-expert counts, no count exchange between ranks, no token pulls into a ring, no workspace
//     cleaning, no grid or cross-rank barriers, no shared experts, one rank. The four dispatch warps are gone (384
//     threads per CTA instead of 512);
//   - the kernel starts at the scheduler. Its work is a task table that a routing kernel wrote before the launch: tiles
//     of BLOCK_M rows, one expert per tile (expert position and end row per tile, the number of tiles). The table's
//     size and the number of experts are run-time values, so one compiled kernel serves every layer;
//   - the rows are read where the routing kernel put them: quantized values [rows][K / 2 bytes] in tiles of BLOCK_M rows
//     sorted by expert, one fp32 scale per row, block scales in the R128c4 layout with one 128-row atom per tile;
//   - expert weights are read in the TRT-LLM layout the serving engine keeps them in (no second copy);
//   - GEMM 2 writes each row's output to a row-indexed buffer; the combine finds a token's rows through the routing
//     kernel's (token, slot) -> row map and waits per tile, on a word that counts the tile's finished blocks.
// The arithmetic of the trunk is unchanged (the same MMA sequence, epilogue operations and summation order).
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

namespace ink2_mega {

using namespace deep_gemm;

// What the routing kernel leaves for one call, and the kernel's own working buffers. All pointers are device memory.
struct MegaArgs {
    // Task table: tile t holds rows [t * BLOCK_M, tile_end[t]) of expert tile_expert[t]
    const int32_t* tile_expert;
    const int32_t* tile_end;
    const int32_t* num_tiles;
    // Zeroed by the routing kernel for every call: the two claim counters (a 128-byte line apart) and one word per
    // tile (bits 0..35: finished GEMM 1 blocks, bits 40..: number of finished GEMM 2 blocks)
    uint32_t* task_counts;
    uint64_t* tile_ready;
    // Per layout row: output scale of GEMM 1 and routing weight; per (token, slot): layout row or -1
    const float* row_scale;
    const float* gammas;
    const int32_t* src2dst;
    // Working set: block scales of the re-quantized activations ([K2 / 64][tiles * 128] words) and each row's output
    uint8_t* l2_sf;
    nv_bfloat16* down;
    // Optional per-expert factors of the two GEMM outputs
    const float* l1_alpha;
    const float* l2_alpha;
    float l2_activation_scale;
    uint32_t num_tokens;
    // Diagnosis only (builds with INK2_MEGA_STAMPS): 16 clock values per CTA, or null
    uint64_t* stamps;
};

#ifdef INK2_MEGA_STAMPS
#define INK2_MEGA_STAMP(k, cond) \
    do { if (args.stamps != nullptr and (cond)) args.stamps[sm_idx * 16 + (k)] = static_cast<uint64_t>(clock64()); } while (0)
#else
#define INK2_MEGA_STAMP(k, cond) do {} while (0)
#endif

enum class BlockPhase : uint32_t { None = 0, Linear1 = 1, Linear2 = 2 };

struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t expert_idx;
    uint32_t n_cluster_idx;
    uint32_t tile_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;
    uint32_t reserved;

    CUTLASS_DEVICE uint32_t is_valid() const { return block_phase != BlockPhase::None; }
    CUTLASS_DEVICE uint32_t get_umma_aligned_valid_m() const { return math::align(valid_m, 16u); }
};

#if defined(__CUDACC__)

CUTLASS_DEVICE void red_add_rel_u64(uint64_t* ptr, const uint64_t& value) {
    asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(ptr), "l"(value) : "memory");
}

// Spin until `pred()` holds. A wait that never ends is a fault, not a hang: the bound is a few seconds
template <typename pred_t>
CUTLASS_DEVICE void spin_until(const pred_t& pred) {
    uint32_t spins = 0;
    while (not pred()) {
        if (++ spins == (1u << 26))
            asm volatile("trap;");
    }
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
    bool kFastMath,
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
    static constexpr uint32_t kNumUTCCPAlignedElems = 128;
    static constexpr uint32_t LAYOUT_AD_M = 128;
    static constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    static constexpr uint32_t UMMA_N = BLOCK_M;                 // A and B are swapped: the rows are the MMA's N side
    static constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;       // each CTA of the cluster loads half of the rows
    static constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    static constexpr uint32_t kNumRoutedTilesPerStage = 2;      // two BLOCK_K tiles per pipeline stage
    static constexpr uint32_t ROUTED_STAGE_K = BLOCK_K * kNumRoutedTilesPerStage;
    static constexpr uint32_t kSwizzleCDMode = 128;
    static constexpr uint32_t kNumEpilogueStages = 2;
    static constexpr uint32_t kNumTMAStoreStages = 2;
    static constexpr uint32_t kSharedMemoryAlignment = 1024;
    static constexpr uint32_t kNumScheduleStages = 2;
    static constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;
    static constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL1Clusters = kNumL1BlockNs / 2;
    static constexpr uint32_t kNumL2Clusters = kNumL2BlockNs / 2;
    // The tile word: one bit per finished GEMM 1 block, a count of finished GEMM 2 blocks above them
    static constexpr uint32_t kL2DoneShift = 40;
    static constexpr uint64_t kL1DoneMask = (1ull << kNumL1BlockNs) - 1;

    // Bytes per CTA and tile that the tensor-map loads deliver
    static constexpr uint32_t kRoutedABytes = LOAD_BLOCK_M * BLOCK_K / 2, kRoutedBBytes = LOAD_BLOCK_N * BLOCK_K / 2;
    static constexpr uint32_t kRoutedSFABytes = SF_BLOCK_M * (BLOCK_K / 64) * 4, kRoutedSFBBytes = SF_BLOCK_N * (BLOCK_K / 64) * 4;

    struct SharedStorage {
        union {
            alignas(kSharedMemoryAlignment) uint8_t l1[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M * L1_OUT_BLOCK_N];
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M * BLOCK_N];
        } smem_d;
        alignas(kSharedMemoryAlignment) uint8_t smem_a[kNumPipelineStages][kRoutedABytes * kNumRoutedTilesPerStage];
        alignas(kSharedMemoryAlignment) uint8_t smem_b[kNumPipelineStages][kRoutedBBytes * kNumRoutedTilesPerStage];
        uint32_t smem_sfa[kNumPipelineStages][SF_BLOCK_M * (ROUTED_STAGE_K / 64)];
        uint32_t smem_sfb[kNumPipelineStages][SF_BLOCK_N * (ROUTED_STAGE_K / 64)];
        TaskInfo task_infos[kNumScheduleStages];
        Barrier full_barriers[kNumPipelineStages];
        Barrier empty_barriers[kNumPipelineStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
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

template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t kNumMaxTiles,
    uint32_t kNumPipelineStages,
    uint32_t kNumSMs,
    bool kFastMath,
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
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_nvfp4_mega_impl(void* y,
                      const MegaArgs args,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000))
    using Config = MegaConfig<kHidden, kIntermediateHidden, kNumTopk, BLOCK_M, BLOCK_N, BLOCK_K, STORE_BLOCK_M,
                              kNumMaxTiles, kNumPipelineStages, kNumSMs, kFastMath, kStaticFirstWave>;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    using SharedStorage = typename Config::SharedStorage;
    using routed_dtype_t = cutlass::float_e2m1_t;

    // Template checks
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0 and BLOCK_M <= 32, "One 128-row scale atom per tile holds up to 32 rows");
    DG_STATIC_ASSERT(BLOCK_N == 128 and SF_BLOCK_M == 128 and SF_BLOCK_N == 128, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K == 128, "The TRT-LLM layout loads below move 64-byte rows");
    DG_STATIC_ASSERT(kHidden % 256 == 0 and kIntermediateHidden % 256 == 0, "Invalid hidden sizes");
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA clusters");
    DG_STATIC_ASSERT(Config::kNumL1BlockNs <= Config::kL2DoneShift, "The tile word has no room for the GEMM 1 bits");
    DG_STATIC_ASSERT(L1_SHAPE_K % Config::ROUTED_STAGE_K == 0 and L2_SHAPE_K % Config::ROUTED_STAGE_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(kNumPipelineStages >= 2 and kNumPipelineStages <= 32, "Invalid number of stages");

    constexpr uint32_t kGranK = Config::kGranK;
    constexpr uint32_t kNumUTCCPAlignedElems = Config::kNumUTCCPAlignedElems;
    constexpr uint32_t UMMA_M = Config::UMMA_M;
    constexpr uint32_t UMMA_N = Config::UMMA_N;
    constexpr uint32_t LOAD_BLOCK_M = Config::LOAD_BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N = Config::LOAD_BLOCK_N;
    constexpr uint32_t kNumRoutedTilesPerStage = Config::kNumRoutedTilesPerStage;
    constexpr uint32_t ROUTED_STAGE_K = Config::ROUTED_STAGE_K;
    constexpr uint32_t kSwizzleCDMode = Config::kSwizzleCDMode;
    constexpr uint32_t kNumEpilogueStages = Config::kNumEpilogueStages;
    constexpr uint32_t kNumTMAStoreStages = Config::kNumTMAStoreStages;
    constexpr uint32_t kNumScheduleStages = Config::kNumScheduleStages;
    constexpr uint32_t kNumScheduleConsumerThreads = Config::kNumScheduleConsumerThreads;
    constexpr uint32_t L1_OUT_BLOCK_N = Config::L1_OUT_BLOCK_N;
    constexpr uint32_t kNumL1BlockNs = Config::kNumL1BlockNs;
    constexpr uint32_t kNumL2BlockNs = Config::kNumL2BlockNs;
    constexpr uint32_t kNumL1Clusters = Config::kNumL1Clusters;
    constexpr uint32_t kNumL2Clusters = Config::kNumL2Clusters;
    constexpr uint32_t kL2DoneShift = Config::kL2DoneShift;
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
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
    }

    // UTCCP 4x32 transpose index mapping within each 128-element group
    const auto transform_sf_token_idx = [](const uint32_t& token_idx_in_tile) {
        const uint32_t idx = token_idx_in_tile % BLOCK_M;
        return token_idx_in_tile / BLOCK_M * SF_BLOCK_M +
               (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
    };

    // Shared memory
    extern __shared__ __align__(Config::kSharedMemoryAlignment) uint8_t smem_buffer[];
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, full_barriers);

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
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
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

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumPipelineStages - 1 ? 0 : stage_idx + 1;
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
            const uint64_t* ready_ptr = args.tile_ready + tile_idx;
            uint64_t ready_bits = 0;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (not is_l1) {
                    // A GEMM 2 tile needs the GEMM 1 blocks that feed its K range (two per BLOCK_K tile)
                    constexpr uint32_t kNumL1BlockNsPerStage = ROUTED_STAGE_K / (BLOCK_N / 2);
                    const uint64_t need = ((1ull << kNumL1BlockNsPerStage) - 1) << (k_block_idx * kNumL1BlockNsPerStage);
                    if ((ready_bits & need) != need)
                        spin_until([&]() { return ((ready_bits = ptx::ld_acq_gpu(ready_ptr)) & need) == need; });
                }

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
                INK2_MEGA_STAMP(13, lane_idx == 0 and args.stamps[sm_idx * 16 + 13] == 0);
            }
        }
    } else if (warp_idx == 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // TMA load warp for the weights with their block scales, in the TRT-LLM layout.
        // Every routed weight tile is read once per launch: its L2 cache lines are marked evict-first
        // (INK2_MEGA_WEIGHTS_EVICT_NORMAL: the default policy, for measurements)
#ifdef INK2_MEGA_WEIGHTS_EVICT_NORMAL
        constexpr uint64_t kWeightCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
#else
        constexpr uint64_t kWeightCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
#endif
        TaskInfo task_info;
        while (queue.get_next_task(task_info)) {
            const bool is_l1 = task_info.block_phase == BlockPhase::Linear1;
            const auto shape_n = task_info.shape_n;
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = task_info.shape_k / ROUTED_STAGE_K;
            // Row of the expert's block in the weight tensor (rows of all experts back to back)
            const uint32_t n_idx = task_info.expert_idx * shape_n + n_block_idx * BLOCK_N;
            auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t r = 0; r < kNumRoutedTilesPerStage; ++ r) {
                        const uint32_t k_idx = k_block_idx * ROUTED_STAGE_K + r * BLOCK_K;
                        auto* b_dst = shared_storage.smem_b[stage_idx] + r * kRoutedBBytes;
                        auto* sf_dst = shared_storage.smem_sfb[stage_idx] + r * SF_BLOCK_N * (BLOCK_K / 64);
                        const uint32_t sf_k_chunk = k_idx / 64;
                        const uint32_t sf_row_block = n_idx / 128;
                        if (is_l1) {
                            // Gate / up rows as stored (shuffled in blocks of 32): the epilogue undoes the order
                            tma::copy<BLOCK_K, LOAD_BLOCK_N, BLOCK_K / 2, routed_dtype_t, false, kWeightCacheHint>(
                                &tensor_map_l1_weights, &shared_storage.full_barriers[stage_idx],
                                reinterpret_cast<routed_dtype_t*>(b_dst), k_idx, n_idx, 2);
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                &tensor_map_l1_weights_sf, full, kWeightCacheHint, sf_dst, 0, sf_k_chunk, sf_row_block);
                        } else {
                            // Down rows: the 4-D map walks each block of 32 stored rows in the original row order
                            // (stored row 8 b + a holds row 4 a + b), and the 5-D map does the same for the scales
                            cute::SM100_TMA_2SM_LOAD_4D::copy(
                                &tensor_map_l2_weights, full, kWeightCacheHint, b_dst, k_idx / 2, 0, 0, n_idx / 32);
                            cute::SM100_TMA_2SM_LOAD_5D::copy(
                                &tensor_map_l2_weights_sf, full, kWeightCacheHint, sf_dst, 0, 0, 0, sf_k_chunk, sf_row_block);
                        }
                    }
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            (kRoutedBBytes + kRoutedSFBBytes) * 2 * kNumRoutedTilesPerStage);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
                INK2_MEGA_STAMP(4, lane_idx == 0 and args.stamps[sm_idx * 16 + 4] == 0);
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
            auto routed_b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, BLOCK_K, BLOCK_K / 2>(
                reinterpret_cast<routed_dtype_t*>(shared_storage.smem_b[0]), 0, 0);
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
                    INK2_MEGA_STAMP(5, lane_idx == 0 and args.stamps[sm_idx * 16 + 5] == 0);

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
                            routed_b_desc.lo = routed_b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16 +
                                (k / kNumKPerTile) * (kRoutedBBytes / 16) + (k % kNumKPerTile) * 2;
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
        }
    } else if (warp_idx == 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // The scheduler of the leader CTA: claims (tile, N cluster) tasks from two counters shared by all clusters.
        // All GEMM 1 tasks are claimed before the first GEMM 2 task, so no GEMM 2 task waits for an unclaimed block
        if (is_leader_cta) {
            const uint32_t num_tiles = cute::min(static_cast<uint32_t>(*args.num_tiles), kNumMaxTiles);
            const uint32_t num_l1_tasks = num_tiles * kNumL1Clusters;
            const uint32_t num_l2_tasks = num_tiles * kNumL2Clusters;
            const uint32_t* l1_count_ptr = args.task_counts;
            const uint32_t* l2_count_ptr = args.task_counts + 32;
            // With a static first wave, cluster c starts on task c without touching the counter, which then
            // counts from the number of clusters on
            constexpr uint32_t kNumClusters = kNumSMs / 2;
            const uint32_t cluster_idx = sm_idx / 2;
            bool first = kStaticFirstWave;
            bool l1_open = true;
            const auto claim = [&](const uint32_t* count_ptr) {
                uint32_t result = 0;
                if (cute::elect_one_sync())
                    result = ptx::atomic_add(count_ptr, 1u);
                return ptx::exchange(result, 0);
            };
            while (true) {
                queue.wait_empty();

                uint32_t task_idx = 0;
                if (l1_open) {
                    task_idx = first ? cluster_idx : claim(l1_count_ptr) + (kStaticFirstWave ? kNumClusters : 0u);
                    first = false;
                    l1_open = task_idx < num_l1_tasks;
                }
                if (not l1_open) {
                    INK2_MEGA_STAMP(11, lane_idx == 0 and args.stamps[sm_idx * 16 + 11] == 0);
                    task_idx = claim(l2_count_ptr);
                    if (task_idx >= num_l2_tasks)
                        break;
                }
                const uint32_t num_clusters_per_tile = l1_open ? kNumL1Clusters : kNumL2Clusters;
                const uint32_t tile_idx = task_idx / num_clusters_per_tile;
                const uint32_t expert_idx = static_cast<uint32_t>(args.tile_expert[tile_idx]);
                const uint32_t valid_m = static_cast<uint32_t>(args.tile_end[tile_idx]) - tile_idx * BLOCK_M;
                TaskInfo task_info;
                task_info.block_phase = l1_open ? BlockPhase::Linear1 : BlockPhase::Linear2;
                task_info.expert_idx = expert_idx;
                task_info.n_cluster_idx = task_idx % num_clusters_per_tile;
                task_info.tile_idx = tile_idx;
                task_info.valid_m = cute::min(valid_m, BLOCK_M);
                task_info.shape_n = l1_open ? L1_SHAPE_N : L2_SHAPE_N;
                task_info.shape_k = l1_open ? L1_SHAPE_K : L2_SHAPE_K;
                task_info.reserved = 0;
                queue.publish(task_info, lane_idx);
                INK2_MEGA_STAMP(3, lane_idx == 0 and args.stamps[sm_idx * 16 + 3] == 0);
            }

            // Sentinel
            TaskInfo none;
            none.block_phase = BlockPhase::None;
            none.expert_idx = none.n_cluster_idx = none.tile_idx = none.valid_m = none.shape_n = none.shape_k = none.reserved = 0;
            queue.publish(none, lane_idx);
            INK2_MEGA_STAMP(12, lane_idx == 0);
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
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - `STORE_BLOCK_M` in further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M = 8;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        TaskInfo task_info;
        while (queue.get_next_task(task_info)) {
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();
            INK2_MEGA_STAMP(6, epilogue_warp_idx == 0 and lane_idx == 0 and args.stamps[sm_idx * 16 + 6] == 0);

            // Now we can release the task
            queue.release_task_info();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t tile_idx = task_info.tile_idx;
            const uint32_t m_idx = tile_idx * BLOCK_M;
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const uint32_t n_idx = n_block_idx * BLOCK_N;
            const float gemm_alpha = task_info.block_phase == BlockPhase::Linear1 ?
                (args.l1_alpha == nullptr ? 1.0f : args.l1_alpha[task_info.expert_idx]) :
                (args.l2_alpha == nullptr ? 1.0f : args.l2_alpha[task_info.expert_idx]);

            if (task_info.block_phase == BlockPhase::Linear1) {
                // Drain this warpgroup's accumulator slice from TMEM first, then release the TMEM stage, so the next
                // task's MMAs overlap the SwiGLU, quantization and stores below. The slice is kept as the per-row-scaled,
                // BF16-rounded gate/up pairs that SwiGLU consumes.
                constexpr uint32_t kNumStoreBlocks = WG_BLOCK_M / STORE_BLOCK_M;
                constexpr uint32_t kNumAtoms = WG_BLOCK_M / ATOM_M;
                constexpr uint32_t kNumTokenCaches = math::constexpr_ceil_div(WG_BLOCK_M, 32u);
                const uint32_t wg_start_m = epilogue_wg_idx * WG_BLOCK_M;
                const uint32_t num_valid_store_blocks = valid_m <= wg_start_m ? 0u :
                    cute::min(math::ceil_div(valid_m - wg_start_m, STORE_BLOCK_M), kNumStoreBlocks);

                // Per-row scales, one register cache per 32 rows
                DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                float cached_x_scales[kNumTokenCaches];
                #pragma unroll
                for (uint32_t c = 0; c < kNumTokenCaches; ++ c) {
                    cached_x_scales[c] = 1.0f;
                    if (WG_BLOCK_M % 32 == 0 or c * 32 + lane_idx < WG_BLOCK_M)
                        cached_x_scales[c] = args.row_scale[m_idx + wg_start_m + c * 32 + lane_idx];
                }

                // TMEM -> registers, one store block of loads in flight
                __nv_bfloat162 gate_up[kNumAtoms][2][2];
                #pragma unroll
                for (uint32_t s = 0; s < kNumStoreBlocks; ++ s) {
                    if (s < num_valid_store_blocks) {
                        uint2 raw_values[kNumAtomsPerStore][4];
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            const uint32_t tmem_addr = accum_stage_idx * UMMA_N + wg_start_m + (s * kNumAtomsPerStore + i) * ATOM_M;
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                raw_values[i][0].x, raw_values[i][0].y, raw_values[i][1].x, raw_values[i][1].y);
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                raw_values[i][2].x, raw_values[i][2].y, raw_values[i][3].x, raw_values[i][3].y);
                        }
                        cutlass::arch::fence_view_async_tmem_load();
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            const uint32_t j = s * kNumAtomsPerStore + i;

                            // Per-row scales join the per-expert alpha before BF16 rounding
                            const float2 x_scales = {
                                ptx::exchange(cached_x_scales[(j * ATOM_M) / 32], (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                                ptx::exchange(cached_x_scales[(j * ATOM_M) / 32], (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                            };
                            const float2 l1_scales = __fmul2_rn(x_scales, {gemm_alpha, gemm_alpha});
                            const auto fp32_values = reinterpret_cast<const float2*>(raw_values[i]);
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                // In the stored (shuffled) row order a lane holds the gate and the up row of one
                                // output channel in each of its two TMEM fragments: channel 2 g (k = 0) and
                                // 2 g + 1 (k = 1) of the warp's 16 channels, g = lane / 4
                                gate_up[j][k][0] = __float22bfloat162_rn(__fmul2_rn(fp32_values[k * 2 + 0], l1_scales));
                                gate_up[j][k][1] = __float22bfloat162_rn(__fmul2_rn(fp32_values[k * 2 + 1], l1_scales));
                            }
                        }
                    }
                }
                ptx::tcgen05_before_thread_sync();
                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);

                // L1 epilogue: SwiGLU, then the activation's NVFP4 form
                #pragma unroll
                for (uint32_t s = 0; s < kNumStoreBlocks; ++ s) {
                    // Early break if the entire store block is beyond the valid row range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m)
                        break;

                    // Iterate all atoms in the store block
                    float2 activation_values[kNumAtomsPerStore][2];
                    float2 amax_values[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Apply SwiGLU: gate * sigmoid(gate) * up
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            const auto gate = __bfloat1622float2(gate_up[j][k][0]);
                            auto neg_gate_exp = make_float2(
                                kFastMath ? __expf(-gate.x) : expf(-gate.x),
                                kFastMath ? __expf(-gate.y) : expf(-gate.y));
                            const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                            float2 gated;
                            if constexpr (kFastMath) {
                                gated = __fmul2_rn(
                                    gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                            } else {
                                gated = {gate.x / denom.x, gate.y / denom.y};
                            }
                            const auto up = __bfloat1622float2(gate_up[j][k][1]);
                            activation_values[i][k] = __fmul2_rn(gated, up);
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                            thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                        }

                        // Amax reduction (warp-level): one warp owns the 16 output channels of one block scale
                        amax_values[i].x = math::warp_reduce<4, true>(
                            thread_local_amax.x, math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(
                            thread_local_amax.y, math::ReduceMax<float>());
                    }

                    // Wait shared memory release from previous TMA store
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Cast to packed E2M1 with an E4M3 block scale and store into shared memory
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // `amax / (6 * l2_activation_scale)`: the division's FMA-corrected fast path with the
                        // divisor's refined reciprocal hoisted; this matches IEEE division for every quotient in
                        // the [2^-9, 448] clamp range, and larger inputs are capped so `amax * r1` stays finite
                        const float quant_d = 6.0f * args.l2_activation_scale;
                        const float quant_r = math::fast_rcp(quant_d);
                        const float quant_r1 = __fmaf_rn(quant_r, __fmaf_rn(-quant_d, quant_r, 1.0f), quant_r);
                        const float quant_cap = 448.0f * quant_d;
                        const auto div_d = [&](float a) {
                            a = a > quant_cap ? quant_cap : a;
                            const float q0 = __fmul_rn(a, quant_r1);
                            return __fmaf_rn(quant_r1, __fmaf_rn(-quant_d, q0, a), q0);
                        };
                        const __nv_fp8_e4m3 sf_x(fminf(448.0f, fmaxf(0x1p-9f, div_d(amax_values[i].x))));
                        const __nv_fp8_e4m3 sf_y(fminf(448.0f, fmaxf(0x1p-9f, div_d(amax_values[i].y))));
                        const float2 inv = {1.0f / (static_cast<float>(sf_x) * args.l2_activation_scale),
                                            1.0f / (static_cast<float>(sf_y) * args.l2_activation_scale)};
                        const uint32_t token_base = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        const uint32_t row = token_base + (lane_idx % 4) * 2;

                        // A lane holds two adjacent output channels (k = 0, 1) of two rows: one byte per row, at
                        // byte g of the warp's eight, staged as a 32B-swizzled tile that TMA stores into the
                        // activation buffer
                        const uint32_t smem_row = i * ATOM_M + (lane_idx % 4) * 2;
                        const uint32_t col = warp_idx_in_wg * 8 + lane_idx / 4;
                        const auto v0 = __fmul2_rn(activation_values[i][0], inv);
                        const auto v1 = __fmul2_rn(activation_values[i][1], inv);
                        auto dst = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx]) +
                            smem_row * (L1_OUT_BLOCK_N / 2) + (col ^ ((smem_row & 4) << 2));
                        dst[0] = __nv_cvt_float2_to_fp4x2(float2{v0.x, v1.x}, __NV_E2M1, cudaRoundNearest);
                        dst[L1_OUT_BLOCK_N / 2] = __nv_cvt_float2_to_fp4x2(float2{v0.y, v1.y}, __NV_E2M1, cudaRoundNearest);

                        // Scale bytes of the two rows: lanes 0-3 and 4-7 (the amax is identical across lanes
                        // with the same `lane_idx % 4`)
                        if (lane_idx < 8) {
                            const uint32_t sf_k = n_block_idx * 4 + warp_idx_in_wg;
                            const uint32_t sf_row = tile_idx * SF_BLOCK_M + transform_sf_token_idx(row);
                            auto sf_dst = args.l2_sf + ((sf_k / 4) * kNumSFTokens + sf_row) * 4 + sf_k % 4;
                            if (lane_idx < 4)
                                sf_dst[0] = sf_x.__x;
                            else
                                sf_dst[16] = sf_y.__x;
                        }
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output,
                            shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx],
                            out_n_idx,
                            m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Tell GEMM 2 that this block of its input is complete
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::red_or_rel_gpu(args.tile_ready + tile_idx, 1ull << n_block_idx);
                __syncwarp();
            } else {
                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

                // L2 BF16 epilogue: every row's output block goes to the row-indexed buffer the combine reads
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid row range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    #pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        #pragma unroll
                        for (uint32_t v = 0; v < ATOM_M; ++ v)
                            values[v] = __float_as_uint(__uint_as_float(values[v]) * gemm_alpha);

                        // Wait shared memory release from the previous store block
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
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

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the tile's rows
                        if (m_idx_in_block >= valid_m)
                            break;

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Write the row's block
                        const auto dst_ptr = math::advance_ptr<float4>(
                            args.down,
                            static_cast<uint64_t>(m_idx + m_idx_in_block) * (kHidden * sizeof(nv_bfloat16)) +
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *dst_ptr = packed;
                    }
                }

                // Ensure the next epilogue safe to use shared memory, then count this block of the tile as done
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    red_add_rel_u64(args.tile_ready + tile_idx, 1ull << kL2DoneShift);
                __syncwarp();
            }
        }

        INK2_MEGA_STAMP(7, epilogue_warp_idx == 0 and lane_idx == 0);

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Combine: the weighted sum of each token's rows in slot order, one rounding
        // NOTES: reuse shared memory from start up to the barriers
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // NOTES: either 1 or 2 chunks for simplicity
        // NOTES: Restrict on both smem and register
        constexpr uint32_t kNumChunks =
            kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes <= kNumReusableSmemBytes and kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes / kNumChunks <= kNumReusableSmemBytes, "Hidden is too large");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk <= 32u, "Top-k must fit in a single warp");

        // Per-warp buffer: 2 stage load buffers + 1 store buffer
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer  = math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes);

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        // The other warps of this CTA have left the shared memory that the combine reuses
        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        INK2_MEGA_STAMP(8, epilogue_warp_idx == 0 and lane_idx == 0);

        // Iterate over all token chunks
        const uint32_t num_tokens = args.num_tokens;
        for (uint32_t token_chunk_idx = epilogue_warp_idx * kNumSMs + sm_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumSMs * kNumEpilogueWarps) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;
            const uint32_t chunk_idx = token_chunk_idx % kNumChunks;

            // Each lane reads one slot's layout row and routing weight
            const int stored_row = lane_idx < kNumTopk ? args.src2dst[token_idx * kNumTopk + lane_idx] : -1;
            const bool is_routed = stored_row >= 0;
            const uint32_t total_mask = __ballot_sync(0xffffffff, is_routed);
            const float stored_weight = is_routed ? args.gammas[stored_row] : 0.0f;

            // Wait until GEMM 2 has finished every block of the tiles that hold this token's rows
            const uint64_t* ready_ptr = args.tile_ready + (is_routed ? static_cast<uint32_t>(stored_row) / BLOCK_M : 0u);
            spin_until([&]() {
                return __all_sync(0xffffffff, not is_routed or (ptx::ld_acq_gpu(ready_ptr) >> kL2DoneShift) == kNumL2BlockNs);
            });

            INK2_MEGA_STAMP(9, epilogue_warp_idx == 0 and lane_idx == 0 and args.stamps[sm_idx * 16 + 9] == 0);
            const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

            // Move mask and load
            uint32_t mask = total_mask;
            const auto move_mask_and_load = [&](const uint32_t& i, float& weight) {
                if (mask) {
                    // Move
                    const uint32_t slot_idx = __ffs(mask) - 1;
                    mask ^= 1 << slot_idx;
                    weight = ptx::exchange(stored_weight, slot_idx);
                    const uint32_t row = static_cast<uint32_t>(ptx::exchange(stored_row, slot_idx));

                    // Load
                    if (cute::elect_one_sync()) {
                        const auto src_ptr = math::advance_ptr<uint8_t>(
                            args.down, static_cast<uint64_t>(row) * kNumHiddenBytes + chunk_byte_offset);
                        ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                    }
                    __syncwarp();
                    return true;
                }
                return false;
            };

            // Load the first selection
            float weight = 1.0f, next_weight = 1.0f;
            bool do_reduce = move_mask_and_load(load_stage_idx, weight);

            // Accumulate all weighted top-k contributions for this chunk in float registers
            float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
            while (do_reduce) {
                // Prefetch next top-k into the buffer while current is being accumulated
                do_reduce = move_mask_and_load(load_stage_idx ^ 1, next_weight);

                // Accumulate
                combine_load_barriers[load_stage_idx]->wait(combine_phase);
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                    const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        reduced[j * kNumElemsPerUint4 + l] = __ffma2_rn(
                            __bfloat1622float2(bf16_values[l]), {weight, weight}, reduced[j * kNumElemsPerUint4 + l]);
                }
                cutlass::arch::fence_view_async_shared();
                combine_phase ^= load_stage_idx;
                load_stage_idx ^= 1;
                weight = next_weight;
            }

            // Cast
            #pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                uint4 casted;
                auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                #pragma unroll
                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                    casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);

                // Wait share memory release and write
                if (j == 0) {
                    ptx::tma_store_wait<0>();
                    __syncwarp();
                }
                ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                               casted.x, casted.y, casted.z, casted.w);
            }
            __syncwarp();

            // TMA store the token chunk
            if (cute::elect_one_sync()) {
                cute::tma_store_fence();
                ptx::tma_store_1d(
                    math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset),
                    combine_store_buffer, kNumChunkBytes);
                cute::tma_store_arrive();
            }
            __syncwarp();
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
