#pragma once

#include <climits>

#include <kernel_operator.h>
#include <comm_api/aicore/asccomm_work_queue/asccomm_work_queue_simt.h>
#include <simt_api/asc_simt.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>

#include <deep_ep/comm/barrier.hpp>
#include <deep_ep/layout/common/context.hpp>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/comm/handle.hpp>
#include <deep_ep/layout/ep/token.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/common/reduction.hpp>
#include <deep_ep/common/simt.hpp>

namespace deep_ep {

// Reserve one extra bit for the exclusive end of the 16-bit SQ index range.
static constexpr uint32_t kSqIndexRange = static_cast<uint32_t>(UINT16_MAX) + 1U;
static constexpr uint32_t kOnePhysicalWQE = kSqIndexRange << 1;
static constexpr int kNumWQEBBsPerSQESlot = asc::simt::urma_jetty<>::num_slots(handle::kNumSGEsPerToken * handle::kNumMaxSGEPairsPerSQE);

template <int kNumExperts, int kNumRanks, int kNumMaxURMAEntries, int kNumMaxLocalCopies>
struct alignas(kNumUbAlignmentBytes) DispatchUBLayout {
    static constexpr int kNumMaxSGEs = kNumMaxURMAEntries + kNumRanks * handle::kNumMaxSGEPairsPerSQE;

    // Stats
    int expert_histogram[kNumExperts];
    int rank_histogram[kNumRanks];
    int rank_psum[kNumRanks];

    // SGE metadata
    int sgep_idx[kNumMaxURMAEntries];
    int sgep_to_entry[kNumMaxSGEs];
    int dst_rank_idx[kNumMaxURMAEntries];
    int dst_slot_idx[kNumMaxURMAEntries];

    // SQE metadata
    // NOTES: only the physical SQE is for networking
    int lsqe_counter;
    // One atomic reservation returns both the physical WQE ordinal and its compact WQEBB offset.
    uint32_t sq_reservations;
    int lsqe_base_idx[kNumRanks];

    // Local copy status
    // Scalar will do copy using this flags
    volatile int local_copy_ready, metadata_ready;
    int local_copy_dst_slot_idx[kNumMaxLocalCopies];

    // Jetty and peer metadata
    asc::urma_jetty<>::work_queue jetty_info;
    using SimtBatchState = asc::simt::urma_jetty<>::batch_state;
    SimtBatchState jetty_batch_state;
    asc::urma_jetty<>::peer_info::peer_entity peer_info[kNumRanks];
};

template <typename ub_layout_t, int kNumHiddenBytes, int kNumSFPacks, int kNumTopk,
          int kNumMaxTokensPerVecCore, int kNumUbBytes, bool kCachedMode>
struct UBLayoutWithBuffer {
    static constexpr int kNumMetadataTokenBytes = layout::TokenLayout(0, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, not kCachedMode).get_num_bytes();
    static constexpr int kNumHiddenMTEStageBytes = math::align(kNumHiddenBytes, kNumUbAlignmentBytes);
    static constexpr int kNumAvailableMetadataBytes = kNumUbBytes - static_cast<int>(sizeof(ub_layout_t)) - kNumHiddenMTEStageBytes;
    EP_STATIC_ASSERT(kNumAvailableMetadataBytes >= 4 * kNumMetadataTokenBytes, "Insufficient dispatch UB buffer space");
    static constexpr int kNumTokensPerMetadataMTE = kNumAvailableMetadataBytes / kNumMetadataTokenBytes >= 64 ? 64 : 4;
    static constexpr int kNumMetadataMTEStageBytes = kNumTokensPerMetadataMTE * kNumMetadataTokenBytes;
    static constexpr int kNumMetadataMTEStages = math::min(
        math::min(8, math::ceil_div(kNumMaxTokensPerVecCore, kNumTokensPerMetadataMTE)),
        kNumAvailableMetadataBytes / kNumMetadataMTEStageBytes);
    static constexpr int kNumHiddenMTEStages = math::min(8,
        (kNumUbBytes - static_cast<int>(sizeof(ub_layout_t)) - kNumMetadataMTEStages * kNumMetadataMTEStageBytes) /
            kNumHiddenMTEStageBytes);

    ub_layout_t workspace;
    alignas(kNumUbAlignmentBytes) uint8_t metadata[kNumMetadataMTEStages][kNumMetadataMTEStageBytes];
    alignas(kNumUbAlignmentBytes) uint8_t hidden[kNumHiddenMTEStages][kNumHiddenMTEStageBytes];
};

template <int kNumMaxTokensPerRank,
          int kNumRanks, int kNumExperts, int kNumTopk, int kExpertAlignment,
          bool kCachedMode, bool kDoCPUSync, int kNumVecCores, int kNumThreads,
          int kNumSGEPairsPerSQE,
          int64_t kNumTimeoutCycles,
          int kNumExpertsPerRank = kNumExperts / kNumRanks,
          int kNumMaxTokensPerVecCore = math::ceil_div(kNumMaxTokensPerRank, kNumVecCores),
          int kNumWarps = kNumThreads / warpSize,
          typename ub_layout_t = DispatchUBLayout<kNumExperts, kNumRanks, kNumMaxTokensPerVecCore * kNumTopk, kNumMaxTokensPerVecCore>>
__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void simt_persistent_worker(
    const layout::EPWorkspaceLayout workspace_layout, const layout::EPWorkspaceLayout host_workspace_layout,
    __ubuf__ ub_layout_t* ub_layout,
    __gm__ const uint8_t* x, __gm__ const uint8_t* metadata_send_buffer,
    __gm__ const layout::DeviceContext* device_context,
    __gm__ const int64_t* topk_idx,
    __gm__ int* cumulative_local_expert_recv_stats,
    __gm__ int* psum_num_recv_tokens_per_rank,
    __gm__ int* psum_num_recv_tokens_per_expert, __gm__ int* num_unaligned_recv_tokens_per_expert,
    __gm__ int* dst_buffer_slot_idx, __gm__ int* dst_gsge_idx,
    const uint64_t recv_buffer_offset,
    const int num_hidden_bytes, const int num_metadata_bytes, const int num_token_bytes,
    const int num_tokens, const int vec_core_idx, const int rank_idx) {
    const auto error_status = layout::DeviceContext::get_error_status(*device_context);
    // Each warp attaches to the SIMD queue and reserves a disjoint range for its variable-length WRITE.
    const asc::simt::urma_jetty<> jetty(
        &ub_layout->jetty_info, reinterpret_cast<__ubuf__ uint8_t*>(&ub_layout->jetty_batch_state));
    // Indices
    // TODO: try intrinsics
    // TODO: reshuffling, but also ensure coalescing
    // TODO: after shuffling, please note that the data access coalescing will be break
    // `thread_idx` can be `threadIdx.x` to save registers (without shuffling)
    const int thread_idx = static_cast<int>(threadIdx.x);
    const int warp_idx = thread_idx / warpSize;
    const int lane_idx = thread_idx % warpSize;

    // Checks
    EP_STATIC_ASSERT(kNumExperts <= kNumThreads);
    EP_STATIC_ASSERT(kNumRanks <= kNumThreads);
    EP_STATIC_ASSERT(kNumVecCores > 0);
    EP_STATIC_ASSERT(kNumTopk > 0 and kNumTopk <= warpSize);

    // Clean: < 1 us
    if (thread_idx == 0) {
        ub_layout->lsqe_counter = 0;
        ub_layout->sq_reservations = 0;
    }
    if constexpr (not kCachedMode) {
        if (thread_idx < kNumExperts)
            ub_layout->expert_histogram[thread_idx] = 0;
        if (thread_idx < kNumRanks)
            ub_layout->rank_histogram[thread_idx] = 0;
    }
    for (int i = thread_idx; i < kNumMaxTokensPerVecCore; i += kNumThreads)
        ub_layout->local_copy_dst_slot_idx[i] = -1;
    for (int i = thread_idx; i < ub_layout_t::kNumMaxSGEs; i += kNumThreads)
        ub_layout->sgep_to_entry[i] = -1;

    asc_syncthreads();

    // Each AIV owns a bounded contiguous token range, including the final partial range.
    if constexpr (kCachedMode) {
        // Restore the cached slots and inverse SGE mapping for this vector core.
        int max_gsge_idx = -1;
        const auto num_entries = math::max(0, math::min(kNumMaxTokensPerVecCore, num_tokens - vec_core_idx * kNumMaxTokensPerVecCore)) * kNumTopk;
        for (int entry_idx = thread_idx; entry_idx < num_entries; entry_idx += kNumThreads) {
            const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + entry_idx / kNumTopk;
            const auto topk_offset = token_idx * kNumTopk + entry_idx % kNumTopk;
            const auto dst_slot_idx = dst_buffer_slot_idx[topk_offset];
            const auto dst_rank_idx = dst_slot_idx >= 0 ? static_cast<int>(topk_idx[topk_offset]) / kNumExpertsPerRank : -1;
            const auto gsge_idx = dst_gsge_idx[topk_offset];
            ub_layout->dst_rank_idx[entry_idx] = dst_rank_idx;
            ub_layout->dst_slot_idx[entry_idx] = dst_slot_idx;
            if (gsge_idx >= 0) {
                ub_layout->sgep_to_entry[gsge_idx] = entry_idx;
                max_gsge_idx = math::max(max_gsge_idx, gsge_idx);
            } else if (dst_rank_idx == rank_idx) {
                ub_layout->local_copy_dst_slot_idx[entry_idx / kNumTopk] = dst_slot_idx;
            }
        }
        max_gsge_idx = asc_reduce_max(max_gsge_idx);
        if (lane_idx == 0)
            asc_atomic_max(&ub_layout->lsqe_counter, math::ceil_div(max_gsge_idx + 1, kNumSGEPairsPerSQE));
    } else {
        // If topk is small, a single warp can scan multiple tokens
        static constexpr int num_threads_per_group = kNumTopk == 1 ? 1 : 1 << (32 - __builtin_clz(static_cast<unsigned>(kNumTopk - 1)));
        static constexpr int num_groups_per_wave = kNumThreads / num_threads_per_group;
        const int group_idx = thread_idx / num_threads_per_group;
        const int group_lane_idx = thread_idx % num_threads_per_group;
        const auto routing_group_mask =
            (0xffffffffu >> (warpSize - num_threads_per_group))
            << (lane_idx / num_threads_per_group * num_threads_per_group);
        // Histogram by atomic add
        // Also assign SQEs and SGEs
        // NOTES: this part cost ~6 us (with 4K tokens)
        // TODO: if local copy can be avoided, the iteration pattern will be not like this
        const auto num_iterations = math::align(math::max(0, math::min(kNumMaxTokensPerVecCore, num_tokens - vec_core_idx * kNumMaxTokensPerVecCore)), num_groups_per_wave);
        for (int i = group_idx; i < num_iterations; i += num_groups_per_wave) {
            const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + i;
            const auto entry_idx = i * kNumTopk + group_lane_idx;

            if (i < kNumMaxTokensPerVecCore and token_idx < num_tokens) {
                // Load expert indices and atomic add on expert histogram
                int dst_expert_idx = -1;
                if (group_lane_idx < kNumTopk)
                    dst_expert_idx = static_cast<int>(topk_idx[token_idx * kNumTopk + group_lane_idx]);
                if (dst_expert_idx >= 0)
                    asc_atomic_add(ub_layout->expert_histogram + dst_expert_idx, 1);

                // Deduplicate into rank indices, allocate SGEs and store rank indices
                auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
                dst_rank_idx = simt::deduplicate<kNumRanks>(dst_rank_idx, lane_idx, routing_group_mask) ? dst_rank_idx : -1;
                if (dst_rank_idx >= 0) {
                    // The results are also the SGE indices
                    const auto dst_sgep_idx = asc_atomic_add(ub_layout->rank_histogram + dst_rank_idx, 1);
                    if (dst_rank_idx != rank_idx) {
                        ub_layout->sgep_idx[entry_idx] = dst_sgep_idx;
                    } else {
                        ub_layout->local_copy_dst_slot_idx[i] = dst_sgep_idx;
                    }
                }
                if (group_lane_idx < kNumTopk)
                    ub_layout->dst_rank_idx[entry_idx] = dst_rank_idx;
            }
        }
        asc_syncthreads();

        // Create logical SQE range
        if (thread_idx < kNumRanks) {
            // TODO: add `vec_core_idx` into shuffling
            const auto peer_rank_idx = (rank_idx + thread_idx) % kNumRanks;
            if (peer_rank_idx != rank_idx) {
                ub_layout->lsqe_base_idx[peer_rank_idx] = asc_atomic_add(
                    &ub_layout->lsqe_counter,
                    math::ceil_div(ub_layout->rank_histogram[peer_rank_idx], kNumSGEPairsPerSQE));
            }
        }

        // Reduce all vector cores' expert histogram results.
        if (thread_idx < kNumExperts) {
            asc_atomic_add(
                workspace_layout.get_local_expert_histogram_ptr(thread_idx),
                reduction::kReductionIdentity | ub_layout->expert_histogram[thread_idx]);
        }

        EP_STATIC_ASSERT(kNumVecCores <= 2 * warpSize and kNumVecCores <= kNumMaxVecCores);
        if (thread_idx < kNumRanks) {
            // local-rank-histogram[kNumVecCores, kNumRanks]
            auto ptr = workspace_layout.get_local_rank_histogram_ptr(vec_core_idx, thread_idx);
            *ptr = reduction::kReductionIdentity | ub_layout->rank_histogram[thread_idx];
            asc_threadfence();
        }
        asc_syncthreads();
        // calculate prefix sum of rank counts
        // local-rank-histogram-new[i, j] = \sum_{k=0}^{i-1} local-rank-histogram[k, j]
        for (int peer_idx = vec_core_idx + warp_idx * kNumVecCores; peer_idx < kNumRanks; peer_idx += kNumVecCores * kNumWarps) {
            const auto lower_ptr = workspace_layout.get_local_rank_histogram_ptr(lane_idx, peer_idx);
            const auto upper_ptr = workspace_layout.get_local_rank_histogram_ptr(lane_idx + warpSize, peer_idx);
            int lower = 0, upper = 0;
            if (lane_idx < kNumVecCores)
                lower = reduction::get_reduction_value(reduction::simt::wait_ready(lower_ptr, 1));
            const auto lower_sum = simt::warp_inclusive_sum(lower, lane_idx);
            const auto lower_total = simt::exchange(lower_sum, warpSize - 1);
            if (lane_idx + warpSize < kNumVecCores)
                upper = reduction::get_reduction_value(reduction::simt::wait_ready(upper_ptr, 1));
            const auto upper_sum = simt::warp_inclusive_sum(upper, lane_idx);
            const auto upper_total = simt::exchange(upper_sum, warpSize - 1);
            // Finish reading both halves before replacing counts with prefixes.
            asc_threadfence();
            if (lane_idx == 0)
                ub_layout->rank_psum[peer_idx] = lower_total + upper_total;
            if (lane_idx < kNumVecCores)
                *lower_ptr = 2 * reduction::kReductionIdentity | (lower_sum - lower);
            if (lane_idx + warpSize < kNumVecCores)
                *upper_ptr = 2 * reduction::kReductionIdentity | (lower_total + upper_sum - upper);
        }
        // obtain the final psum of rank counts
        // rank-hist[rank_idx] = local-rank-histogram-new[vec_core_idx, rank_idx]
        if (thread_idx < kNumRanks) {
            const auto ptr = workspace_layout.get_local_rank_histogram_ptr(vec_core_idx, thread_idx);
            ub_layout->rank_histogram[thread_idx] = reduction::get_reduction_value(reduction::simt::wait_ready(ptr, 2));
            *ptr = 0;
        }
        asc_syncthreads();

        // Assign slots and create local copies' metadata
        // Also, create the global SGE to entry mapping
        // NOTES: this costs 1 us
        for (int i = group_idx; i < num_iterations; i += num_groups_per_wave) {
            const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + i;
            const auto entry_idx = i * kNumTopk + group_lane_idx;
            int dst_rank_idx = -1, dst_slot_idx = -1, global_sgep_idx = -1;
            if (i < kNumMaxTokensPerVecCore and token_idx < num_tokens and group_lane_idx < kNumTopk) {
                // Read rank index
                dst_rank_idx = ub_layout->dst_rank_idx[entry_idx];

                // Assign slots
                if (dst_rank_idx >= 0) {
                    if (dst_rank_idx != rank_idx) {
                        const auto sgep_idx = ub_layout->sgep_idx[entry_idx];
                        dst_slot_idx = ub_layout->rank_histogram[dst_rank_idx] + sgep_idx;
                        const auto lsqe_base_idx = ub_layout->lsqe_base_idx[dst_rank_idx];
                        global_sgep_idx = lsqe_base_idx * kNumSGEPairsPerSQE + sgep_idx;
                        ub_layout->sgep_to_entry[global_sgep_idx] = entry_idx;
                    } else {
                        dst_slot_idx = ub_layout->rank_histogram[dst_rank_idx] + ub_layout->local_copy_dst_slot_idx[i];
                    }
                }
                ub_layout->dst_slot_idx[entry_idx] = dst_slot_idx;
                dst_buffer_slot_idx[token_idx * kNumTopk + group_lane_idx] = dst_slot_idx;
                dst_gsge_idx[token_idx * kNumTopk + group_lane_idx] = global_sgep_idx;
            }

            // For local copies
            if (i < kNumMaxTokensPerVecCore and token_idx < num_tokens) {
                if ((asc_ballot(dst_rank_idx == rank_idx) & routing_group_mask) == 0) {
                    if (group_lane_idx == 0)
                        ub_layout->local_copy_dst_slot_idx[i] = -1;
                } else if (dst_rank_idx == rank_idx) {
                    ub_layout->local_copy_dst_slot_idx[i] = dst_slot_idx;
                }
            }
        }
    }
    asc_syncthreads();
    if (thread_idx == 0)
        ub_layout->local_copy_ready = 1;

    // Load descriptors while the scalar pipeline copies local payloads.
    using SimtPeer = asc::simt::asccomm_peer<asc::COMM_PROTOCOL_UB_CTP>;
    const auto channels = reinterpret_cast<GM_ADDR>(const_cast<__gm__ uint64_t*>(device_context->scaleup_jetties));
    if (thread_idx < kNumRanks and thread_idx != rank_idx) {
        SimtPeer peer(ub_layout->peer_info + thread_idx, channels,
                         thread_idx < rank_idx ? thread_idx : thread_idx - 1);
    }
    asc_syncthreads();

    if constexpr (not kCachedMode) {
        // scatter rank counts to remote ranks
        for (int peer_idx = vec_core_idx + thread_idx * kNumVecCores; peer_idx < kNumRanks; peer_idx += kNumVecCores * kNumThreads) {
            auto ptr = layout::get_sym_ptr(
                workspace_layout.get_barrier_signals(), *device_context,
                workspace_layout.get_remote_rank_histogram_ptr(rank_idx),
                peer_idx
            );
            *ptr = reduction::make_reduction_status(kNumVecCores, static_cast<int>(ub_layout->rank_psum[peer_idx]));
        }
    }

    // Write SQEs
    const asc::simt::asccomm_coop_warp warp{};
    const int num_sqes = ub_layout->lsqe_counter;

    const int num_sqes_per_warp = math::ceil_div(num_sqes, kNumWarps);
    const int start_lsqe_idx = warp_idx * num_sqes_per_warp;
    const int end_lsqe_idx = math::min(start_lsqe_idx + num_sqes_per_warp, num_sqes);
    // Indexed WRITEs bypass automatic reservation. Check each range against the available
    // SQ space and reserve room for one completion across all warps.
    uint32_t free_wqebbs = 0;
    if (lane_idx == 0 and start_lsqe_idx < end_lsqe_idx) {
        const uint32_t used = jetty.get_sq_pi() - jetty.get_sq_ci();
        if (used > jetty.get_sq_depth() or jetty.get_cq_pi() - jetty.get_cq_ci() >= jetty.get_cq_depth())
            record_error_and_trap_simt(error_status, layout::kSQCapacityExceeded);
        free_wqebbs = jetty.get_sq_depth() - used;
    }
    for (int i = start_lsqe_idx; i < end_lsqe_idx; ++ i) {
        // Now we need to know the SGEs' source and destination (rank and slot)
        // Also, we use `entry_idx` to see whether the SGE is valid
        int entry_idx = -1, dst_rank_idx = -1, dst_slot_idx = -1;
        if (lane_idx < kNumSGEPairsPerSQE) {
            entry_idx = ub_layout->sgep_to_entry[i * kNumSGEPairsPerSQE + lane_idx];
            if (entry_idx >= 0) {
                dst_rank_idx = ub_layout->dst_rank_idx[entry_idx];
                dst_slot_idx = ub_layout->dst_slot_idx[entry_idx];
            }
        }
        const auto pairs = __reduce_add(entry_idx >= 0);
        const auto peer_rank = simt::exchange(dst_rank_idx, 0);
        const auto dst_slot = simt::exchange(dst_slot_idx, 0);
        const auto source_entry = simt::exchange(entry_idx, math::min(lane_idx / handle::kNumSGEsPerToken, kNumSGEPairsPerSQE - 1));
        asc::simt::asccomm_sge sge{};
        if (lane_idx < pairs * handle::kNumSGEsPerToken) {
            const auto token = vec_core_idx * kNumMaxTokensPerVecCore + source_entry / kNumTopk;
            sge.addr = lane_idx % handle::kNumSGEsPerToken == 0 ?
                reinterpret_cast<uint64_t>(x) + static_cast<uint64_t>(token) * num_hidden_bytes :
                reinterpret_cast<uint64_t>(metadata_send_buffer) + static_cast<uint64_t>(token) * num_metadata_bytes;
            sge.len = lane_idx % handle::kNumSGEsPerToken == 0 ? num_hidden_bytes : num_metadata_bytes;
        }
        auto* peer = ub_layout->peer_info + peer_rank;
        const auto offset = recv_buffer_offset + static_cast<uint64_t>(dst_slot) * num_token_bytes;
        // Check the entire token range before passing Jetty an absolute destination.
        if (offset > peer->remote_buffer_size or
            static_cast<uint64_t>(pairs) * num_token_bytes > peer->remote_buffer_size - offset)
            record_error_and_trap_simt(error_status, layout::kInvalidCommMetadata);
        const auto dst = reinterpret_cast<GM_ADDR>(peer->remote_base_addr + offset);
        // Bind the SDK peer to metadata initialized above, without reloading it for each WRITE.
        const SimtPeer sdk_peer(peer);
        const uint32_t sge_count = static_cast<uint32_t>(pairs * handle::kNumSGEsPerToken);
        const uint32_t stride = asc::simt::urma_jetty<>::num_slots(sge_count);

        // The old four-WQEBB stride filled unused slots with NOPs. Reserve the actual length
        // and WRITE ordinal together so the last reservation owns the only CQE.
        uint32_t reservation = 0;
        if (lane_idx == 0) {
            reservation = asc_atomic_add(&ub_layout->sq_reservations, kOnePhysicalWQE + stride);
            if ((reservation % kOnePhysicalWQE) + stride > free_wqebbs)
                record_error_and_trap_simt(error_status, layout::kSQCapacityExceeded);
        }
        reservation = simt::exchange(reservation, 0);
        const uint32_t sq_offset = reservation % kOnePhysicalWQE;

        // Request a fence and a CQE for the last physical SQE.
        int32_t status;
        if (reservation / kOnePhysicalWQE + 1U == static_cast<uint32_t>(num_sqes))
            status = jetty.template write_nbi<asc::ASCCOMM_JETTY_DEFAULT_CFG>(
                warp, jetty.get_sq_pi() + sq_offset, sdk_peer, dst, sge_count, sge);
        else
            status = jetty.write_nbi(warp, jetty.get_sq_pi() + sq_offset, sdk_peer, dst, sge_count, sge);
        if (status != 0)
            record_error_and_trap_simt(error_status, layout::kSQCapacityExceeded);
    }

    while (ub_layout->metadata_ready != 1)
        simt::nop<15>();
    asc_syncthreads();
    const auto num_iters = math::max(0, math::min(kNumMaxTokensPerVecCore, num_tokens - vec_core_idx * kNumMaxTokensPerVecCore));
    for (int i = warp_idx; i < num_iters; i += kNumWarps) {
        const auto dst_slot_idx = ub_layout->local_copy_dst_slot_idx[i];
        if (dst_slot_idx >= 0) {
            const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + i;
            const auto src = reinterpret_cast<__gm__ const uint64_t*>(metadata_send_buffer + static_cast<int64_t>(token_idx) * num_metadata_bytes);
            const auto dst = reinterpret_cast<__gm__ uint64_t*>(
                reinterpret_cast<uint64_t>(&workspace_layout.get_barrier_signals()) + recv_buffer_offset +
                static_cast<uint64_t>(dst_slot_idx) * num_token_bytes + num_hidden_bytes);
            for (int word_idx = lane_idx; word_idx < num_metadata_bytes / sizeof(uint64_t); word_idx += warpSize)
                asc_stcg(dst + word_idx, src[word_idx]);
        }
    }

    if constexpr (kCachedMode)
        return;

    // Expert reduction: wait for all vector cores, send to remote and clean reduction workspace
    if (vec_core_idx == 0 and thread_idx < kNumExperts) {
        const auto status = reduction::simt::wait_ready(
            workspace_layout.get_local_expert_histogram_ptr(thread_idx), kNumVecCores);

        // Send to the responsible rank
        const auto dst_rank_idx = thread_idx / kNumExpertsPerRank;
        const auto num_local_tokens = reduction::get_reduction_value(status);
        const auto dst_expert_idx = thread_idx - dst_rank_idx * kNumExpertsPerRank;
        asc_atomic_add(
            layout::get_sym_ptr(workspace_layout.get_barrier_signals(), *device_context,
                                workspace_layout.get_remote_expert_histogram_ptr(dst_expert_idx), dst_rank_idx),
            reduction::kReductionIdentity | num_local_tokens
        );

        // Clean for later usages
        *workspace_layout.get_local_expert_histogram_ptr(thread_idx) = 0;
    }

    // Expert reduction: wait for all ranks' arrival
    if (vec_core_idx == 0 and thread_idx < kNumExpertsPerRank) {
        const auto status = reduction::simt::wait_ready<kNumTimeoutCycles>(
            workspace_layout.get_remote_expert_histogram_ptr(thread_idx), kNumRanks,
            error_status);

        // Record the token count into UB, GM and host buffers
        // TODO: the results to host may be not aligned
        const auto num_recv_tokens = reduction::get_reduction_value(status);
        if constexpr (kDoCPUSync) {
            *host_workspace_layout.get_host_expert_count_ptr(thread_idx) =
                reduction::make_reduction_status(kNumRanks, math::align(num_recv_tokens, kExpertAlignment));
        }
        num_unaligned_recv_tokens_per_expert[thread_idx] = num_recv_tokens;
        ub_layout->expert_histogram[thread_idx] = num_recv_tokens;
        if (cumulative_local_expert_recv_stats != nullptr)
            asc_atomic_add(cumulative_local_expert_recv_stats + thread_idx, num_recv_tokens);

        // Clean for later usages
        *workspace_layout.get_remote_expert_histogram_ptr(thread_idx) = 0;
    }

    // Rank reduction: wait for all vector cores, send to remote, wait for all ranks and clean reduction workspace
    EP_STATIC_ASSERT(kNumRanks <= kNumThreads);
    EP_STATIC_ASSERT(kNumVecCores > 1);
    if (vec_core_idx == 1 and thread_idx < kNumRanks) {
        // Wait remote arrival
        ub_layout->rank_psum[thread_idx] = reduction::get_reduction_value(
            reduction::simt::wait_ready<kNumTimeoutCycles>(
                workspace_layout.get_remote_rank_histogram_ptr(thread_idx), kNumVecCores,
                error_status));

        // Clean workspace for next usages
        *workspace_layout.get_remote_rank_histogram_ptr(thread_idx) = 0;
    }
    asc_syncthreads();

    // Create expert psum layout
    if (vec_core_idx == 0 and thread_idx < warpSize) {
        int inclusive_psum = 0;
        #pragma unroll
        for (int i = 0; i < math::ceil_div(kNumExpertsPerRank, warpSize); ++ i) {
            const auto idx = i * warpSize + thread_idx;
            const auto value = idx < kNumExpertsPerRank ? ub_layout->expert_histogram[idx] : 0;
            const auto aligned = math::align(value, kExpertAlignment);
            const auto inclusive_warp_psum = simt::warp_inclusive_sum(aligned, thread_idx);
            const auto exclusive_warp_psum = inclusive_warp_psum - aligned;

            // Store into global memory
            // NOTES: elements in psum are aligned, but the current value is not aligned
            if (idx < kNumExpertsPerRank)
                psum_num_recv_tokens_per_expert[idx] = inclusive_psum + exclusive_warp_psum + value;

            // Maintain in-loop psum
            inclusive_psum += simt::exchange(inclusive_warp_psum, warpSize - 1);
        }
    }

    // Create rank psum layout
    if (vec_core_idx == 1 and thread_idx < warpSize) {
        int inclusive_psum = 0;
        #pragma unroll
        for (int i = 0; i < math::ceil_div(kNumRanks, warpSize); ++ i) {
            const auto idx = i * warpSize + lane_idx;
            const auto value = idx < kNumRanks ? ub_layout->rank_psum[idx] : 0;
            const auto inclusive_warp_psum = simt::warp_inclusive_sum(value, lane_idx);
            const auto psum = inclusive_psum + inclusive_warp_psum;

            // Write global memory
            if (idx < kNumRanks) {
                psum_num_recv_tokens_per_rank[idx] = psum;
                if constexpr (kDoCPUSync) {
                    *host_workspace_layout.get_host_rank_count_ptr(idx) =
                        reduction::make_reduction_status(kNumRanks, value);
                }
            }

            // Maintain in-loop psum
            inclusive_psum += simt::exchange(inclusive_warp_psum, warpSize - 1);
        }
    }
}

template <int kNumRanks, int kNumExperts, int kNumTopk,
          int kExpertAlignment, bool kCachedMode, bool kDoCPUSync,
          int kNumVecCores,
          int kNumHiddenBytes, int kNumSFPacks, int kNumMaxTokensPerRank, int kNumUbBytes,
          int64_t kNumTimeoutCycles, bool kDoBarrier = false,
          int kNumMaxTokensPerVecCore = math::ceil_div(kNumMaxTokensPerRank, kNumVecCores),
          int kNumJetties = kNumVecCores,
          int kNumSGEPairsPerSQE = 6>
__global__ __vector__ void dispatch_impl(
    __gm__ void* x, __gm__ sf_pack_t* sf,
    __gm__ int64_t* topk_idx, __gm__ float* topk_weights,
    __gm__ uint8_t* metadata_send_buffer,
    __gm__ int* cumulative_local_expert_recv_stats,
    __gm__ int* psum_num_recv_tokens_per_rank,
    __gm__ int* psum_num_recv_tokens_per_expert, __gm__ int* num_unaligned_recv_tokens_per_expert,
    __gm__ int* dst_buffer_slot_idx, __gm__ int* dst_gsge_idx,
    __gm__ void* buffer, __gm__ void* workspace, __gm__ void* host_workspace,
    __gm__ void* device_context_ptr,
    const int rank_idx,
    const int num_tokens,
    const int sf_token_stride,
    const int sf_hidden_stride) {
    // TODO(HUAWEI): kernel launch & init SoC cost 1.9 us, which is slow
    AscendC::InitSocState();
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);
    const auto error_status = layout::DeviceContext::get_error_status(*device_context);

    // Checks
    // NOTES: the one-to-many-rank Jetty is private for this vector core
    EP_STATIC_ASSERT(kNumRanks <= kNumMaxEPRanks);
    EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0);
    EP_STATIC_ASSERT(math::is_power_of_2(kExpertAlignment));
    EP_STATIC_ASSERT(kNumVecCores > 0);
    EP_STATIC_ASSERT(kNumTopk > 0);
    EP_STATIC_ASSERT(kNumMaxTokensPerRank > 0);
    EP_STATIC_ASSERT(kNumMaxTokensPerVecCore > 0);
    EP_STATIC_ASSERT(kNumSGEPairsPerSQE <= handle::kNumMaxSGEPairsPerSQE);
    EP_STATIC_ASSERT(kNumRanks <= reduction::kReductionMaxHighCount and kNumVecCores <= reduction::kReductionMaxHighCount,
                     "Reduction arrival count exceeds 8 bits");
    EP_STATIC_ASSERT(static_cast<int64_t>(kNumMaxTokensPerRank) * kNumRanks <= reduction::kReductionMaxLowCount,
                     "Per-expert token count exceeds the 24-bit reduction value");
    EP_STATIC_ASSERT(not kDoCPUSync or math::align<int64_t>(
                         static_cast<int64_t>(kNumMaxTokensPerRank) * kNumRanks, kExpertAlignment) <= reduction::kReductionMaxLowCount,
                     "Aligned expert count exceeds the 24-bit host notification value");
    EP_STATIC_ASSERT(math::align<int64_t>(
                         static_cast<int64_t>(kNumMaxTokensPerRank) * kNumRanks * math::min(kNumTopk, kNumExperts / kNumRanks) +
                         static_cast<int64_t>(kExpertAlignment - 1) * (kNumExperts / kNumRanks), kExpertAlignment) <= INT_MAX,
                     "Expanded token count including expert padding overflows int");

    // Each remote peer can leave one partially filled SQE; all SQEs are written before the doorbell.
    static constexpr int64_t kNumMaxRemoteEntries =
        static_cast<int64_t>(kNumMaxTokensPerVecCore) * math::min(kNumTopk, kNumRanks - 1);
    static constexpr int64_t kNumMaxSQEs = math::min(kNumMaxRemoteEntries, math::min<int64_t>(
        static_cast<int64_t>(kNumRanks - 1) * math::ceil_div(kNumMaxTokensPerVecCore, kNumSGEPairsPerSQE),
        (kNumMaxRemoteEntries + static_cast<int64_t>(kNumRanks - 1) * (kNumSGEPairsPerSQE - 1)) / kNumSGEPairsPerSQE));
    EP_STATIC_ASSERT(kNumMaxSQEs * kNumWQEBBsPerSQESlot <= kSqIndexRange,
                     "Dispatch WQEBBs exceed the 16-bit SQ index range");
    EP_STATIC_ASSERT(kNumMaxSQEs <= UINT32_MAX / kOnePhysicalWQE, "Dispatch WQE count exceeds the reservation counter");
    // TODO: tune the best Jetty count
    EP_STATIC_ASSERT(kNumJetties == kNumVecCores and kNumJetties <= kNumMaxVecCores);
    EP_DEVICE_ASSERT(0 <= num_tokens and num_tokens <= kNumMaxTokensPerRank);
    if constexpr (kNumSFPacks > 0)
        EP_DEVICE_ASSERT(sf_token_stride > 0 and sf_hidden_stride > 0);

    const auto vec_core_idx = static_cast<int>(AscendC::GetBlockIdx());
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace);
    const auto host_workspace_layout = layout::EPWorkspaceLayout(host_workspace);

    // Token and buffer layouts
    // Cached dispatch reuses source metadata from the handle; only SF and weights travel again.
    const auto token_layout = layout::TokenLayout(
        kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, not kCachedMode);
    const auto recv_buffer = layout::BufferLayout(
        token_layout, kNumRanks, kNumMaxTokensPerRank,
        math::advance_ptr<void>(buffer, 0)
    ).get_rank_buffer(rank_idx);

    // Assign unified buffer
    using ub_layout_t = DispatchUBLayout<kNumExperts, kNumRanks, kNumMaxTokensPerVecCore * kNumTopk, kNumMaxTokensPerVecCore>;
    using ub_layout_with_buffer_t = UBLayoutWithBuffer<ub_layout_t, kNumHiddenBytes, kNumSFPacks,
        kNumTopk, kNumMaxTokensPerVecCore, kNumUbBytes, kCachedMode>;
    EP_STATIC_ASSERT(sizeof(ub_layout_with_buffer_t) <= kNumUbBytes, "Dispatch buffers exceed UB capacity");
    constexpr auto kNumMetadataMTEStages = ub_layout_with_buffer_t::kNumMetadataMTEStages;
    constexpr auto kNumHiddenMTEStages = ub_layout_with_buffer_t::kNumHiddenMTEStages;
    constexpr auto kNumTokensPerMetadataMTE = ub_layout_with_buffer_t::kNumTokensPerMetadataMTE;
    const auto ub = reinterpret_cast<__ubuf__ ub_layout_with_buffer_t*>(0);
    const auto ub_layout = &ub->workspace;
    const auto metadata_token_layout = layout::TokenLayout(
        0, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, not kCachedMode);
    const auto ub_metadata_buffer = layout::BufferLayout(
        metadata_token_layout, kNumMetadataMTEStages, kNumTokensPerMetadataMTE,
        math::advance_ptr<void>(ub->metadata, 0)
    );

    // Barrier before dispatch
    // NOTES: this costs 4 us (8 ranks)
    // NOTES: marking is for aligning different ranks' time
#if defined(ASCENDC_TRACE_ON)
    static constexpr uint16_t kTraceBarrierBefore = 0x101;
    static constexpr uint16_t kTraceBarrierAfter = 0x102;
    if (vec_core_idx == 0)
        asc_mark_stamp<PIPE_S>(kTraceBarrierBefore);
#endif
    comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles, false>(
        workspace_layout.get_barrier_signals(), *device_context, vec_core_idx, rank_idx);
#if defined(ASCENDC_TRACE_ON)
    if (vec_core_idx == 0)
        asc_mark_stamp<PIPE_S>(kTraceBarrierAfter);
#endif

    // SIMD initializes shared UB state before S-to-V handoff for SIMT attach.
    auto jetty = [&]() __aicore__ {
        if constexpr (kNumRanks > 1)
            return asc::urma_jetty<>(&ub_layout->jetty_info, reinterpret_cast<GM_ADDR>(device_context->scaleup_jetties), vec_core_idx);
        else
            return nullptr;
    }();
    // Mapping raw UB does not run constructors. Zero the shared state once before SIMT attach.
    // Bisheng cannot assign {} to a __ubuf__ object, so initialize each field explicitly.
    auto& state = ub_layout->jetty_batch_state;
    state.wqebb_count = 0;
    state.last_offset = 0;
    state.failed = 0;

    // Do notify, SQE writes and local copy pipeline using a SIMT persistent worker
    {
        static constexpr int kNumThreads = 512;
        ub_layout->local_copy_ready = 0;
        ub_layout->metadata_ready = 0;

        // Fence S -> V
        asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(0));
        asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(0));

        // Call VF
        // TODO(HUAWEI): launching this VF costs 0.5 us, which is slow
        asc_vf_call<
            simt_persistent_worker<kNumMaxTokensPerRank, kNumRanks, kNumExperts, kNumTopk, kExpertAlignment, kCachedMode, kDoCPUSync,
                                   kNumVecCores, kNumThreads, kNumSGEPairsPerSQE, kNumTimeoutCycles>>(
            dim3(kNumThreads, 1, 1),
            workspace_layout, host_workspace_layout, ub_layout,
            static_cast<__gm__ const uint8_t*>(x), metadata_send_buffer,
            device_context,
            topk_idx, cumulative_local_expert_recv_stats,
            psum_num_recv_tokens_per_rank, psum_num_recv_tokens_per_expert, num_unaligned_recv_tokens_per_expert,
            dst_buffer_slot_idx, dst_gsge_idx,
            reinterpret_cast<uint64_t>(recv_buffer.base) - reinterpret_cast<uint64_t>(workspace),
            kNumHiddenBytes, static_cast<int>(token_layout.get_num_bytes(true)),
            static_cast<int>(token_layout.get_num_bytes()),
            num_tokens, vec_core_idx, rank_idx
        );
    }

    auto preload_metadata = [&](const int token_idx, const int stage_idx) __aicore__ {
        const auto ub_metadata = ub_metadata_buffer.get_token_buffer(stage_idx * kNumTokensPerMetadataMTE);
        const auto num_metadata_bytes = static_cast<uint32_t>(metadata_token_layout.get_num_bytes());
        const auto num_tokens_in_stage = math::min(
            kNumTokensPerMetadataMTE,
            math::max(0, math::min(num_tokens, (vec_core_idx + 1) * kNumMaxTokensPerVecCore) - token_idx));

        // Copy metadata within this AIV's contiguous token range
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
        if constexpr (kNumSFPacks > 0) {
            const auto gm_sf = math::advance_ptr<__gm__ sf_pack_t>(
                sf, static_cast<int64_t>(token_idx) * sf_token_stride * sizeof(sf_pack_t));
            if (sf_hidden_stride == 1) {
                asc_copy_gm2ub_align(
                    ub_metadata.template get_sf_ptr<__ubuf__ sf_pack_t>(), gm_sf,
                    /* n_burst= */ static_cast<uint16_t>(num_tokens_in_stage),
                    /* len_burst= */ kNumSFPacks * sizeof(sf_pack_t),
                    /* left_padding_num= */ 0, /* right_padding_num= */ 0,
                    /* enable_constant_pad= */ false,
                    /* l2_cache_mode= */ static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                    /* src_stride= */ static_cast<uint64_t>(sf_token_stride) * sizeof(sf_pack_t),
                    /* dst_stride= */ num_metadata_bytes
                );
            } else {
                const nddma_desc sf_desc(
                    nddma_desc::loop_desc(
                        static_cast<uint32_t>(num_tokens_in_stage),
                        num_metadata_bytes / sizeof(sf_pack_t),
                        static_cast<uint32_t>(sf_token_stride)),
                    nddma_desc::loop_desc(
                        kNumSFPacks, 1, static_cast<uint32_t>(sf_hidden_stride))
                );
                nddma_out_to_ub(
                    ub_metadata.template get_sf_ptr<__ubuf__ sf_pack_t>(), gm_sf,
                    /* sid= */ 0, sf_desc, /* pad_val= */ 0, CONSTANT_PADDING,
                    /* l2_cache_ctl= */ static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV)
                );
            }
        }
        if constexpr (not kCachedMode) {
            asc_copy_gm2ub_align(
                ub_metadata.template get_topk_idx_ptr<__ubuf__ uint8_t>(),
                math::advance_ptr<__gm__ uint8_t>(topk_idx, static_cast<int64_t>(token_idx) * kNumTopk * sizeof(int64_t)),
                /* n_burst= */ static_cast<uint16_t>(num_tokens_in_stage),
                /* len_burst= */ kNumTopk * sizeof(int64_t),
                /* left_padding_num= */ 0, /* right_padding_num= */ 0,
                /* enable_constant_pad= */ false,
                /* l2_cache_mode= */ static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                /* src_stride= */ static_cast<uint64_t>(kNumTopk) * sizeof(int64_t),
                /* dst_stride= */ num_metadata_bytes
            );
        }
        if (topk_weights != nullptr) {
            asc_copy_gm2ub_align(
                ub_metadata.template get_topk_weights_ptr<__ubuf__ float>(), topk_weights + token_idx * kNumTopk,
                /* n_burst= */ static_cast<uint16_t>(num_tokens_in_stage),
                /* len_burst= */ kNumTopk * sizeof(float),
                /* left_padding_num= */ 0, /* right_padding_num= */ 0,
                /* enable_constant_pad= */ false,
                /* l2_cache_mode= */ static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                /* src_stride= */ static_cast<uint64_t>(kNumTopk) * sizeof(float),
                /* dst_stride= */ num_metadata_bytes
            );
        }
        asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(stage_idx));
    };

    // Start metadata and local copies as soon as SIMT publishes the local slots.
    EP_STATIC_ASSERT(kNumMetadataMTEStages <= 8, "Insufficient metadata events");
    EP_STATIC_ASSERT(kNumHiddenMTEStages > 0 and kNumHiddenMTEStages <= 8, "Insufficient hidden-buffer events");
    EP_STATIC_ASSERT(kNumTokensPerMetadataMTE > 0);
    const auto num_tokens_for_vec_core = math::max(
        0, math::min(kNumMaxTokensPerVecCore, num_tokens - vec_core_idx * kNumMaxTokensPerVecCore));
    const auto num_metadata_batches = math::ceil_div(num_tokens_for_vec_core, kNumTokensPerMetadataMTE);
    const auto num_active_stages = math::min(num_metadata_batches, kNumMetadataMTEStages);

    for (int stage_idx = 0; stage_idx < num_active_stages; ++ stage_idx)
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
    for (int stage_idx = 0; stage_idx < num_active_stages; ++ stage_idx)
        preload_metadata(vec_core_idx * kNumMaxTokensPerVecCore + stage_idx * kNumTokensPerMetadataMTE, stage_idx);

    // Prepare metadata while SIMT computes the routing slots.
    for (int batch_idx = 0; batch_idx < num_metadata_batches; ++ batch_idx) {
        const auto stage_idx = batch_idx % kNumMetadataMTEStages;
        const auto first_metadata_idx = batch_idx * kNumTokensPerMetadataMTE;
        const auto num_tokens_in_stage = math::min(kNumTokensPerMetadataMTE, num_tokens_for_vec_core - first_metadata_idx);
        asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(stage_idx));
        if constexpr (not kCachedMode) {
            for (int i = 0; i < num_tokens_in_stage; ++ i) {
                const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + first_metadata_idx + i;
                const auto ub_metadata = ub_metadata_buffer.get_token_buffer(stage_idx * kNumTokensPerMetadataMTE + i);
                *ub_metadata.template get_src_token_global_idx_ptr<__ubuf__ int>() = rank_idx * kNumMaxTokensPerRank + token_idx;
            }
        }
        const auto first_token_idx = vec_core_idx * kNumMaxTokensPerVecCore + first_metadata_idx;
        const auto num_metadata_bytes = static_cast<uint32_t>(metadata_token_layout.get_num_bytes());
        asc_sync_notify(PIPE_S, PIPE_MTE3, static_cast<event_t>(stage_idx));
        asc_sync_wait(PIPE_S, PIPE_MTE3, static_cast<event_t>(stage_idx));
        asc_copy_ub2gm_align(
            metadata_send_buffer + static_cast<int64_t>(first_token_idx) * num_metadata_bytes,
            ub_metadata_buffer.get_token_buffer(stage_idx * kNumTokensPerMetadataMTE).template get_base_ptr<__ubuf__ uint8_t>(),
            static_cast<uint16_t>(num_tokens_in_stage), num_metadata_bytes,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
            static_cast<uint64_t>(num_metadata_bytes), num_metadata_bytes);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
        const auto next_batch_idx = batch_idx + kNumMetadataMTEStages;
        if (next_batch_idx < num_metadata_batches)
            preload_metadata(vec_core_idx * kNumMaxTokensPerVecCore + next_batch_idx * kNumTokensPerMetadataMTE, stage_idx);
    }
    for (int stage_idx = 0; stage_idx < num_active_stages; ++ stage_idx)
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    ub_layout->metadata_ready = 1;

    while (ub_layout->local_copy_ready != 1)
        asm volatile("nop");

    for (int stage_idx = 0; stage_idx < kNumHiddenMTEStages; ++ stage_idx)
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));

    int hidden_stage_idx = 0;
    for (int i = 0; i < num_tokens_for_vec_core; ++ i) {
        const auto dst_slot_idx = ub_layout->local_copy_dst_slot_idx[i];
        if (dst_slot_idx >= 0) {
            const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + i;
            const auto ub_hidden = ub->hidden[hidden_stage_idx];

            // Copy token data into UB
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(hidden_stage_idx));
            asc_copy_gm2ub_align(
                ub_hidden,
                math::advance_ptr<__gm__ uint8_t>(x, static_cast<int64_t>(token_idx) * kNumHiddenBytes),
                /* n_burst= */ 1, /* len_burst= */ kNumHiddenBytes,
                /* left_padding_num= */ 0, /* right_padding_num= */ 0,
                /* enable_constant_pad= */ false,
                /* l2_cache_mode= */ asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                /* src_gap= */ 0, /* dst_gap= */ 0
            );
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(hidden_stage_idx));

            // Copy token data into the local receive buffer
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(hidden_stage_idx));
            asc_copy_ub2gm_align(
                recv_buffer.get_token_buffer(dst_slot_idx).template get_hidden_ptr<__gm__ uint8_t>(),
                ub_hidden,
                /* n_burst= */ 1, /* len_burst= */ kNumHiddenBytes,
                /* l2_cache_mode= */ asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                /* dst_gap= */ 0, /* src_gap= */ 0
            );
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(hidden_stage_idx));
            hidden_stage_idx = (hidden_stage_idx + 1) % kNumHiddenMTEStages;
        }
    }
    for (int stage_idx = 0; stage_idx < kNumHiddenMTEStages; ++ stage_idx)
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

    // Wait until SIMT finishes routing and count reduction
    // TODO: ring DB overlappingly
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if constexpr (kNumRanks > 1) {
        // Only the final physical WRITE requests a CQE for this published interval.
        if (ub_layout->lsqe_counter > 0)
            jetty.ring_doorbell(jetty.get_sq_pi() + (ub_layout->sq_reservations % kOnePhysicalWQE), 1U);
    }

    // benchmark only: wait for all urma traffic to measure URMA latency
    if constexpr (kDoBarrier)
        comm::scalar::barrier<
            kNumRanks, kNumRanks, kNumTimeoutCycles, true, true, true, kNumVecCores, kNumJetties>(
                workspace_layout.get_barrier_signals(), *device_context, vec_core_idx, rank_idx);
}

}  // namespace deep_ep
