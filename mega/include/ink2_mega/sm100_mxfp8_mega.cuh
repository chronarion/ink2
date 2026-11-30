// An MXFP8 MoE megakernel for one GPU (SM100 family) with the exact numerics of Inkling 2 Small's serving path for the
// layers whose experts are MXFP8 (e4m3 values, a power-of-two scale per 32 on both operands): GEMM 1 (gate / up), the
// activation, its MXFP8 quantization, GEMM 2 (down) and each token's sum of its rows in one persistent launch, bit for
// bit what the TRT-LLM batched GEMMs, the image's activation kernel and the combine compute.
//
// The sibling of sm100_nvfp4_mega.cuh (the task table, the two parts with the host lane, the scheduler, the tile words,
// the dense output buffer and the combine are the same; its first comment describes them). Derived from DeepGEMM (MIT,
// Copyright (c) 2025 DeepSeek; see LICENSE.DeepGEMM at the top of the mega directory): the tensor-core loop is that of
// include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh of the vllm-project/DeepGEMM fork with FP8 weights (one
// block-scaled MMA per 32 inputs in input order, four per 128-input tile with the tile's scales, one accumulator).
// What differs from the NVFP4 kernel:
//   - operands: rows [rows][K bytes] e4m3 with block scales in the R128c4 layout, one 128-row atom per tile and one
//     word per (row, 128 inputs); expert weights e4m3 in the TRT-LLM layout the engine keeps them in (rows shuffled in
//     blocks of 32, scales R128c4), read in place, 16 KB per 128 x 128 tile;
//   - GEMM 1:   gate / up = bf16(S1) (the sums carry their scales: no row scale);
//               a = bf16(((softcap(g, 4) sigmoid(g)) softcap(u, 25)) gamma), quantized at once: the 32 columns of a
//               block lie in two neighbouring warps, which exchange their maxima; the e4m3 values and the scale byte
//               go straight into GEMM 2's operand buffers. No finalize stage: a row's scale is not needed;
//   - GEMM 2:   its rows' loads wait, stage by stage, for the GEMM 1 blocks that write the stage's columns;
//               down = bf16(S2), one row per (token, slot) in the dense output buffer;
//   - sums of MXFP8 products are not exact in fp32: equality with the TRT-LLM kernel rests on the same instruction in
//     the same order on the same hardware (measured, not derived).
#pragma once

#include <ink2_mega/sm100_nvfp4_mega.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>

namespace ink2_mega {

#if defined(__CUDACC__)

template <
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t kNumMaxTiles,
    uint32_t kNumPipelineStages,
    uint32_t kNumSMs,
    uint32_t kNumTilesPerStage,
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
struct Mx8Config {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    static constexpr uint32_t LAYOUT_AD_M = 128;
    static constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    static constexpr uint32_t UMMA_N = BLOCK_M;                 // A and B are swapped: the rows are the MMA's N side
    static constexpr uint32_t UMMA_K = 32;                      // inputs per instruction: one block scale each
    static constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;       // each CTA of the cluster loads half of the rows
    static constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    static constexpr uint32_t STAGE_K = BLOCK_K * kNumTilesPerStage;
    static constexpr uint32_t kSwizzleMode = 128;
    static constexpr uint32_t kNumEpilogueStages = 2;
    static constexpr uint32_t kSharedMemoryAlignment = 1024;
    static constexpr uint32_t kNumScheduleStages = 2;
    static constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;
    static constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;     // activation channels per GEMM 1 block
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL1Clusters = kNumL1BlockNs / 2;
    static constexpr uint32_t kNumL2Clusters = kNumL2BlockNs / 2;
    // GEMM 1 blocks whose activation channels one pipeline stage of GEMM 2 reads
    static constexpr uint32_t kNumL1BlocksPerL2Stage = STAGE_K / L1_OUT_BLOCK_N;
    // The combine works in units of (token, 256 columns): the columns of one GEMM 2 cluster task
    static constexpr uint32_t kCombineCols = 2 * BLOCK_N;
    static constexpr uint32_t kNumCombineChunks = kHidden / kCombineCols;
    static constexpr uint32_t kNumAtoms = BLOCK_M / kNumEpilogueWarpgroups / 8;    // 8-row atoms of a warpgroup

    // Bytes per CTA and 128-input tile that the tensor-map loads deliver
    static constexpr uint32_t kABytes = LOAD_BLOCK_M * BLOCK_K, kBBytes = LOAD_BLOCK_N * BLOCK_K;
    static constexpr uint32_t kSFABytes = SF_BLOCK_M * 4, kSFBBytes = SF_BLOCK_N * 4;

    struct SharedStorage {
        // GEMM 2's epilogue: a store block of bf16 rows, transposed through shared memory
        alignas(kSharedMemoryAlignment) nv_bfloat16 smem_d[kNumEpilogueWarpgroups][STORE_BLOCK_M * BLOCK_N];
        alignas(kSharedMemoryAlignment) uint8_t smem_a[kNumPipelineStages][kABytes * kNumTilesPerStage];
        alignas(kSharedMemoryAlignment) uint8_t smem_b[kNumPipelineStages][kBBytes * kNumTilesPerStage];
        uint32_t smem_sfa[kNumPipelineStages][SF_BLOCK_M * kNumTilesPerStage];
        uint32_t smem_sfb[kNumPipelineStages][SF_BLOCK_N * kNumTilesPerStage];
        // GEMM 1's epilogue: each warp's maxima of |a| over its 16 columns, per row (lane % 4: rows 2 q and 2 q + 1 of
        // an atom), for the neighbouring warp that holds the other half of the 32-column blocks
        float2 amax[kNumEpilogueWarps][kNumAtoms][4];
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

    // Tensor memory: two accumulator stages, then the block scales of one 128-input tile for each operand
    static constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    static constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    static constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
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
    uint32_t kNumTilesPerStage,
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
sm100_mxfp8_mega_impl(void* y,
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
    using Config = Mx8Config<kHidden, kIntermediateHidden, kNumTopk, BLOCK_M, BLOCK_N, BLOCK_K, STORE_BLOCK_M,
                             kNumMaxTiles, kNumPipelineStages, kNumSMs, kNumTilesPerStage, kStaticFirstWave>;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    using SharedStorage = typename Config::SharedStorage;
    using dtype_t = cutlass::float_e4m3_t;

    // Template checks
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads == 256, "Two epilogue warpgroups");
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0 and BLOCK_M <= 32, "One 128-row scale atom per tile holds up to 32 rows");
    DG_STATIC_ASSERT(BLOCK_N == 128 and SF_BLOCK_M == 128 and SF_BLOCK_N == 128, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K == 128, "One swizzle atom and one scale word per row and tile");
    DG_STATIC_ASSERT(kNumTilesPerStage >= 1 and kNumTilesPerStage <= 4, "Invalid stage size");
    DG_STATIC_ASSERT(kHidden % 256 == 0 and kIntermediateHidden % 256 == 0, "Invalid hidden sizes");
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA clusters");
    DG_STATIC_ASSERT(Config::kNumL1BlockNs <= 64 and Config::kNumL2BlockNs <= 64, "Tile words too small");
    DG_STATIC_ASSERT(L1_SHAPE_K % Config::STAGE_K == 0 and L2_SHAPE_K % Config::STAGE_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(kNumPipelineStages >= 2 and kNumPipelineStages <= 32, "Invalid number of stages");
    DG_STATIC_ASSERT(kHidden % Config::kCombineCols == 0 and Config::kCombineCols == 32 * 8, "A combine unit: 8 columns per lane");
    DG_STATIC_ASSERT(kNumTopk <= 32u, "Top-k must fit in a single warp");

    constexpr uint32_t UMMA_M = Config::UMMA_M;
    constexpr uint32_t UMMA_N = Config::UMMA_N;
    constexpr uint32_t UMMA_K = Config::UMMA_K;
    constexpr uint32_t LOAD_BLOCK_M = Config::LOAD_BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N = Config::LOAD_BLOCK_N;
    constexpr uint32_t STAGE_K = Config::STAGE_K;
    constexpr uint32_t kSwizzleMode = Config::kSwizzleMode;
    constexpr uint32_t kSwizzleCDMode = 128;
    constexpr uint32_t kNumEpilogueStages = Config::kNumEpilogueStages;
    constexpr uint32_t kNumScheduleStages = Config::kNumScheduleStages;
    constexpr uint32_t kNumScheduleConsumerThreads = Config::kNumScheduleConsumerThreads;
    constexpr uint32_t L1_OUT_BLOCK_N = Config::L1_OUT_BLOCK_N;
    constexpr uint32_t kNumL1BlockNs = Config::kNumL1BlockNs;
    constexpr uint32_t kNumL1Clusters = Config::kNumL1Clusters;
    constexpr uint32_t kNumL2Clusters = Config::kNumL2Clusters;
    constexpr uint32_t kABytes = Config::kABytes, kBBytes = Config::kBBytes;
    constexpr uint32_t kSFABytes = Config::kSFABytes, kSFBBytes = Config::kSFBBytes;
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

    // Pipeline depth of this CTA: in a call with host tiles the lane's CTAs use every stage, the others kNumHbmStages
    // (see the NVFP4 kernel). Both CTAs of a cluster agree (one cluster index)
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
            const auto num_k_blocks = task_info.shape_k / STAGE_K;
            const uint32_t tile_idx = task_info.tile_idx;
            const uint64_t* l1_word = args.tile_words + 2 * tile_idx;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (not is_l1) {
                    // A GEMM 2 stage reads STAGE_K columns of the tile's quantized activation: wait until the GEMM 1
                    // blocks that write them (64 columns each) have published them
                    const uint64_t need = ((1ull << Config::kNumL1BlocksPerL2Stage) - 1ull)
                        << (k_block_idx * Config::kNumL1BlocksPerL2Stage);
                    INK2_MEGA_STAMP(20, lane_idx == 0 and INK2_MEGA_FIRST(20));
                    spin_until([&]() { return (ld_acquire_gpu(l1_word) & need) == need; });
                    fence_proxy_async_global();
                    INK2_MEGA_STAMP(21, lane_idx == 0 and INK2_MEGA_FIRST(21));
                }

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Row offsets: the non-leader CTA takes the second half of the tile's (16-aligned) rows
                uint32_t m_idx = tile_idx * BLOCK_M;
                const uint32_t k_idx = k_block_idx * STAGE_K;
                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t r = 0; r < kNumTilesPerStage; ++ r) {
                        tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleMode, dtype_t>(
                            tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx],
                            reinterpret_cast<dtype_t*>(shared_storage.smem_a[stage_idx] + r * kABytes),
                            k_idx + r * BLOCK_K, m_idx, 2);
                        auto* sf_dst = shared_storage.smem_sfa[stage_idx] + r * SF_BLOCK_M;
                        const uint32_t sf_k_chunk = k_block_idx * kNumTilesPerStage + r;
                        if (is_l1) {
                            // The routing kernel's block scales: [tile][K chunk][128 words] (R128c4, one atom per tile)
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                &tensor_map_l1_acts_sf,
                                reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]),
                                static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                sf_dst, 0, sf_k_chunk, tile_idx);
                        } else {
                            // The kernel's own: [K chunk][tile * 128 words]
                            tma::copy<SF_BLOCK_M, 1, 0>(
                                &tensor_map_l2_acts_sf, &shared_storage.full_barriers[stage_idx],
                                sf_dst, tile_idx * SF_BLOCK_M, sf_k_chunk, 2);
                        }
                    }
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            (kABytes + kSFABytes) * 2 * kNumTilesPerStage);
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
        // tiles: a GEMM 2 task's weights stream into the pipeline while its activation is still being written.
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
            const auto num_k_blocks = task_info.shape_k / STAGE_K;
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
                    #pragma unroll
                    for (uint32_t r = 0; r < kNumTilesPerStage; ++ r) {
                        const uint32_t k_idx = k_block_idx * STAGE_K + r * BLOCK_K;
                        auto* b_dst = shared_storage.smem_b[stage_idx] + r * kBBytes;
                        auto* sf_dst = shared_storage.smem_sfb[stage_idx] + r * SF_BLOCK_N;
                        const uint32_t sf_k_chunk = k_idx / 128;
                        const uint32_t sf_row_block = n_idx / 128;
                        const uint64_t hint = is_host ? kHostWeightCacheHint : kWeightCacheHint;
                        if (is_l1) {
                            // Gate / up rows as stored (shuffled in blocks of 32): the epilogue undoes the order
                            if (is_host and kHostWeightCacheHint != kWeightCacheHint) {
                                tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleMode, dtype_t, false, kHostWeightCacheHint>(
                                    map_w13, &shared_storage.full_barriers[stage_idx],
                                    reinterpret_cast<dtype_t*>(b_dst), k_idx, n_idx, 2);
                            } else {
                                tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleMode, dtype_t, false, kWeightCacheHint>(
                                    map_w13, &shared_storage.full_barriers[stage_idx],
                                    reinterpret_cast<dtype_t*>(b_dst), k_idx, n_idx, 2);
                            }
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                map_s13, full, hint, sf_dst, 0, sf_k_chunk, sf_row_block);
                        } else {
                            // Down rows: the 4-D map walks each block of 32 stored rows in the original row order
                            // (stored row 8 b + a holds row 4 a + b), and the 5-D map does the same for the scales
                            cute::SM100_TMA_2SM_LOAD_4D::copy(
                                map_w2, full, hint, b_dst, k_idx, 0, 0, n_idx / 32);
                            cute::SM100_TMA_2SM_LOAD_5D::copy(
                                map_s2, full, hint, sf_dst, 0, 0, 0, sf_k_chunk, sf_row_block);
                        }
                    }
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            (kBBytes + kSFBBytes) * 2 * kNumTilesPerStage);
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
                    dtype_t, dtype_t, float, cutlass::float_ue8m0_t,
                    UMMA_M, UMMA_N,
                    cute::UMMA::Major::K, cute::UMMA::Major::K
                >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, BLOCK_K, kSwizzleMode>(
                reinterpret_cast<dtype_t*>(shared_storage.smem_a[0]), 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, BLOCK_K, kSwizzleMode>(
                reinterpret_cast<dtype_t*>(shared_storage.smem_b[0]), 0, 0);
            const uint32_t a_desc_lo = a_desc.lo;
            const uint32_t b_desc_lo = b_desc.lo;

            // Checks for MMA instructions
            DG_STATIC_ASSERT(UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256,
                             "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            TaskInfo task_info;
            while (queue.get_next_task(task_info)) {
                const auto num_k_blocks = task_info.shape_k / STAGE_K;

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

                    const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                    const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                    if (cute::elect_one_sync()) {
                        // Per 128-input tile: its block scales into tensor memory, then one instruction per 32 inputs
                        // in input order (the tile's scale byte k), all into one accumulator
                        #pragma unroll
                        for (uint32_t r = 0; r < kNumTilesPerStage; ++ r) {
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / 128; ++ i) {
                                mma::sm100::replace_smem_desc_addr(sf_desc,
                                    shared_storage.smem_sfa[stage_idx] + r * SF_BLOCK_M + i * 128);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / 128; ++ i) {
                                mma::sm100::replace_smem_desc_addr(sf_desc,
                                    shared_storage.smem_sfb[stage_idx] + r * SF_BLOCK_N + i * 128);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < BLOCK_K / UMMA_K; ++ i) {
#ifdef INK2_MEGA_MX8_REVERSE_K
                                // (the tests' control build: a tile's four instructions in reverse input order. The
                                // same products in another order of accumulation: some sums round differently)
                                const uint32_t k = BLOCK_K / UMMA_K - 1 - i;
#else
                                const uint32_t k = i;
#endif
                                a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleMode, dtype_t>(
                                        a_desc_base_lo, r * kABytes, k * UMMA_K);
                                b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleMode, dtype_t>(
                                        b_desc_base_lo, r * kBBytes, k * UMMA_K);
                                ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                    b_desc, a_desc, accum_stage_idx * UMMA_N,
                                    k_block_idx > 0 or r > 0 or i > 0,
                                    mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, k, k),
                                    kTmemStartColOfSFB, kTmemStartColOfSFA);
                            }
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

        // The scheduler of the leader CTA (the NVFP4 kernel's: tasks, phases, the lane and its order)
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
            const auto static_offset = [&](const uint32_t& ph) {
                return not kStaticFirstWave ? 0u : ph == 0 ? lane : ph == 2 ? num_hbm_clusters : 0u;
            };
            const uint32_t static_task = is_lane ? cluster_idx - num_hbm_clusters : cluster_idx;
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
        constexpr uint32_t kNumAtoms = Config::kNumAtoms;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0 and WG_BLOCK_M <= 32, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0 and kNumAtoms * ATOM_M == WG_BLOCK_M, "Invalid store block M");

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

            // Per row of this warpgroup (lane i: row wg_start_m + i), read while the MMAs run: GEMM 1's routing weight,
            // GEMM 2's pick (the row of the dense output buffer)
            float row_gamma = 0.0f;
            uint32_t row_pick_v = 0u;
            if (is_l1)
                row_gamma = wg_row_valid ? args.gammas[m_idx + wg_start_m + lane_idx] : 0.0f;
            else
                row_pick_v = wg_row_valid ? static_cast<uint32_t>(__ldg(args.row_pick + m_idx + wg_start_m + lane_idx)) : 0u;

            // Wait UMMA arrival
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();
            INK2_MEGA_STAMP(6, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(6));

            // Now we can release the task
            queue.release_task_info();

            if (is_l1) {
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

                // The warp's 16 channels of this block: half of a 32-column block of the activation row (warps 0 and
                // 1 of a warpgroup hold the block's two halves, as do warps 2 and 3)
                const uint32_t channel = n_block_idx * L1_OUT_BLOCK_N + warp_idx_in_wg * 16 + (lane_idx / 4) * 2;
                float a[kNumAtoms][2][2];
                float2 amax_v[kNumAtoms];
                const bool wg_valid = wg_start_m < valid_m;
                #pragma unroll
                for (uint32_t j = 0; j < kNumAtoms; ++ j) {
                    if (wg_start_m + j * ATOM_M >= valid_m)
                        break;
                    // Rows x = 2 (lane % 4) and y = x + 1 of the atom (relative to the warpgroup's first row)
                    const uint32_t row_x = j * ATOM_M + (lane_idx % 4) * 2;
                    const float gamma_x = ptx::exchange(row_gamma, row_x), gamma_y = ptx::exchange(row_gamma, row_x + 1);
                    #pragma unroll
                    for (uint32_t k = 0; k < 2; ++ k) {
                        // gate / up = bf16(S1): the TRT-LLM GEMM's epilogue (times 1.0 after it: exact)
                        const float2 gv = *reinterpret_cast<const float2*>(&raw[j][k * 2 + 0]);
                        const float2 uv = *reinterpret_cast<const float2*>(&raw[j][k * 2 + 1]);
                        const float g_x = __bfloat162float(__float2bfloat16_rn(gv.x));
                        const float g_y = __bfloat162float(__float2bfloat16_rn(gv.y));
                        const float u_x = __bfloat162float(__float2bfloat16_rn(uv.x));
                        const float u_y = __bfloat162float(__float2bfloat16_rn(uv.y));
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
                        a[j][k][0] = exact::situ(g_x, u_x, gamma_x);
                        a[j][k][1] = exact::situ(g_y, u_y, gamma_y);
                    }

                    // max |a| of the warp's 16 channels, per row: the lanes with the same lane % 4 hold them
                    float m_x = fmaxf(fabsf(a[j][0][0]), fabsf(a[j][1][0]));
                    float m_y = fmaxf(fabsf(a[j][0][1]), fabsf(a[j][1][1]));
                    #pragma unroll
                    for (uint32_t i = 4; i < 32; i <<= 1) {
                        m_x = fmaxf(m_x, __shfl_xor_sync(0xffffffff, m_x, i));
                        m_y = fmaxf(m_y, __shfl_xor_sync(0xffffffff, m_y, i));
                    }
                    amax_v[j] = make_float2(m_x, m_y);
                    if (lane_idx < 4)
                        shared_storage.amax[epilogue_warp_idx][j][lane_idx] = amax_v[j];
                }

                // The other half of each 32-column block is the neighbouring warp's
                if (wg_valid)
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                INK2_MEGA_STAMP(16, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(16));

                // The block's quantization and its place in GEMM 2's operand buffers: block c of the row (32 columns)
                // is byte c % 4 of the word of K chunk c / 4 at the row's place in the tile's atom
                const uint32_t act_block = n_block_idx * (L1_OUT_BLOCK_N / 32) + warp_idx_in_wg / 2;
                #pragma unroll
                for (uint32_t j = 0; j < kNumAtoms; ++ j) {
                    if (wg_start_m + j * ATOM_M >= valid_m)
                        break;
                    const float2 other = ptx::ld_shared(&shared_storage.amax[epilogue_warp_idx ^ 1][j][lane_idx % 4]);
                    const exact::Mx8Scale s_x = exact::mx8_scale(fmaxf(amax_v[j].x, other.x));
                    const exact::Mx8Scale s_y = exact::mx8_scale(fmaxf(amax_v[j].y, other.y));
                    const uint32_t p_x = exact::mx8_pair(a[j][0][0], a[j][1][0], s_x.inverse);
                    const uint32_t p_y = exact::mx8_pair(a[j][0][1], a[j][1][1], s_y.inverse);
                    const uint32_t tile_row_x = wg_start_m + j * ATOM_M + (lane_idx % 4) * 2;
                    const bool sf_lane = warp_idx_in_wg % 2 == 0 and lane_idx < 4;
                    if (tile_row_x < valid_m) {
                        *reinterpret_cast<uint16_t*>(args.l2_acts + static_cast<uint64_t>(m_idx + tile_row_x) * kIntermediateHidden + channel) =
                            static_cast<uint16_t>(p_x);
                        if (sf_lane)
                            args.l2_sf[(static_cast<uint64_t>(act_block / 4) * kNumSFTokens + tile_idx * 128 + tile_row_x * 4) * 4 + act_block % 4] =
                                static_cast<uint8_t>(s_x.exponent);
                    }
                    if (tile_row_x + 1 < valid_m) {
                        *reinterpret_cast<uint16_t*>(args.l2_acts + static_cast<uint64_t>(m_idx + tile_row_x + 1) * kIntermediateHidden + channel) =
                            static_cast<uint16_t>(p_y);
                        if (sf_lane)
                            args.l2_sf[(static_cast<uint64_t>(act_block / 4) * kNumSFTokens + tile_idx * 128 + (tile_row_x + 1) * 4) * 4 + act_block % 4] =
                                static_cast<uint8_t>(s_y.exponent);
                    }
                }

                // Publish this block of the tile: the GEMM 2 stages that read its columns may load them
                bar_sync(kEpilogueFullBarrierIdx, kNumEpilogueThreads);
                if (epilogue_warp_idx == 0 and lane_idx == 0)
                    publish_bit(l1_word, 1ull << n_block_idx);
                __syncwarp();
                INK2_MEGA_STAMP(8, epilogue_warp_idx == 0 and lane_idx == 0 and INK2_MEGA_FIRST(8));
            } else {
                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

                // L2 BF16 epilogue: down = bf16(S2); every row's output block goes to its pick's row of the buffer the
                // combine reads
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

        // Combine (the NVFP4 kernel's): per (token, 256 columns), the rows of the token's slots in slot order summed in
        // fp32, another tier's partial added, one rounding to bf16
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
