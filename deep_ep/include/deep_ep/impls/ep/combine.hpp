#pragma once

#include <deep_ep/comm/barrier.hpp>
#include <deep_ep/comm/handle.hpp>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/impls/ep/combine_utils.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/layout/common/context.hpp>
#include <deep_ep/common/bitset.hpp>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/common/math.hpp>

#include <kernel_operator.h>
#include <comm_api/aicore/asccomm_work_queue/asccomm_work_queue_simt.h>
#include <simt_api/asc_simt.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>

namespace deep_ep {

struct CombineTask {
    int16_t rank_idx;
    int16_t num_tokens;
    int32_t rank_slot_idx;
};

static constexpr uint32_t kNumWQEBBsPerToken = asc::simt::urma_jetty<>::num_slots(handle::kNumSGEsPerToken);

template <int kNumRanks, int kNumTopk, int kHidden, int kNumTokensPerTask, int kNumStages, int kNumUbBytes>
struct CombineUBLayout {
    static constexpr int kNumMetadataElems = kNumTopk + 2;
    static constexpr int kNumUbMetadataElems = math::max(warpSize, kNumMetadataElems + 1);
    static constexpr int kNumHiddenBytes = kHidden * sizeof(bfloat16_t);
    static constexpr int kNumTopkWeightBytes = math::align<int>(kNumTopk * sizeof(float), kNumUbAlignmentBytes);
    static constexpr int kNumTopkWeightElems = kNumTopkWeightBytes / sizeof(float);
    static constexpr int kNumTokenBytes = kNumHiddenBytes + kNumTopkWeightBytes;
    // UB starts at address zero. Keep the SDK queue descriptor at a nonzero offset.
    alignas(kNumUbAlignmentBytes) int metadata[kNumStages][kNumTokensPerTask][kNumUbMetadataElems];
    alignas(kNumUbAlignmentBytes) asc::urma_jetty<>::work_queue jetty_info;
    using SimtBatchState = asc::simt::urma_jetty<>::batch_state;
    SimtBatchState jetty_batch_state;
    alignas(kNumUbAlignmentBytes) asc::urma_jetty<>::peer_info::peer_entity peer_infos[kNumRanks];
    alignas(kNumUbAlignmentBytes) int remaining_tokens[kNumRanks];
    alignas(kNumUbAlignmentBytes) int rank_next_recv_slot_idx[kNumRanks];

    static constexpr int kNumFixedBytes =
        math::align(static_cast<int>(sizeof(jetty_info)), kNumUbAlignmentBytes) +
        math::align(static_cast<int>(sizeof(SimtBatchState)), kNumUbAlignmentBytes) +
        math::align(static_cast<int>(sizeof(peer_infos)), kNumUbAlignmentBytes) +
        2 * math::align(kNumRanks * static_cast<int>(sizeof(int)), kNumUbAlignmentBytes) +
        math::align(kNumStages * kNumTokensPerTask * kNumUbMetadataElems * static_cast<int>(sizeof(int)), kNumUbAlignmentBytes);
    static constexpr int kNumAvailableHiddenBytes = math::max(0, math::align<int, false>(kNumUbBytes, kNumUbAlignmentBytes) - kNumFixedBytes);
    static constexpr int kNumHiddenRingSlots = math::min(32, kNumAvailableHiddenBytes / kNumHiddenBytes);
    using HiddenReducer = RingReducer<kHidden, kNumTopk, kNumHiddenRingSlots>;
    alignas(kNumUbAlignmentBytes) typename HiddenReducer::Buffer hidden;
};

template <int kNumRanks, int kNumTopk, int kNumMaxTokensPerRank, int kNumVecCores,
          int kNumTokensPerTask, typename ub_layout_t, bool kHasTopkWeights, bool kTailTask>
__simt_vf__ __aicore__ __launch_bounds__(kNumTokensPerTask * warpSize) void load_meta_issue_wqe(
        __ubuf__ ub_layout_t* ub, __gm__ const int* src_metadata, __gm__ const bfloat16_t* x, __gm__ uint8_t* send_buffer, __gm__ uint8_t* combine_recv_buffer, __gm__ const uint32_t* topk_weights,
        const uint64_t combine_recv_buffer_offset, const CombineTask task, const uint32_t task_sqebb_idx,
        const int stage_idx, const int rank_idx, const bool issue_wqe) {
    EP_STATIC_ASSERT(kNumTopk > 0 and kNumTopk <= warpSize);

    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto token_idx = thread_idx / warpSize;
    const auto lane_idx = thread_idx % warpSize;
    const auto valid_token = token_idx < task.num_tokens;
    const auto gm_token_metadata = src_metadata + (task.rank_slot_idx + token_idx * kNumVecCores) * ub_layout_t::kNumMetadataElems;
    int slot_idx = -1, metadata_value = -1;
    // load metadata from GM to register
    #pragma unroll
    for (int metadata_idx = lane_idx; metadata_idx < ub_layout_t::kNumMetadataElems; metadata_idx += warpSize) {
        metadata_value = valid_token ? gm_token_metadata[metadata_idx] : -1;
        if (metadata_idx < kNumTopk)
            slot_idx = metadata_value;
        else
            ub->metadata[stage_idx][token_idx][metadata_idx] = metadata_value;
    }

    // write compacted metadata to ub (remove all -1 value and write only the valid slot_idx)
    const auto valid_slot_mask = asc_ballot(slot_idx >= 0);
    const auto num_slots = __popc(valid_slot_mask);
    if (slot_idx >= 0) {
        const auto packed_idx = __popc(valid_slot_mask & ((1U << lane_idx) - 1));
        ub->metadata[stage_idx][token_idx][packed_idx] = slot_idx;
    }
    if (lane_idx == 0)
        ub->metadata[stage_idx][token_idx][ub_layout_t::kNumUbMetadataElems - 1] = num_slots;

    const auto src_token_global_idx = asc_shfl(metadata_value, kNumTopk % warpSize);
    const auto master_topk_idx = asc_shfl(metadata_value, (kNumTopk + 1) % warpSize);

    // copy topk weights
    if constexpr (kHasTopkWeights) {
        if (valid_token and lane_idx < ub_layout_t::kNumTopkWeightElems) {
            const auto weight = lane_idx < kNumTopk and slot_idx >= 0 ? topk_weights[slot_idx] : 0;
            const auto is_local = task.rank_idx == rank_idx;
            const auto slot_group_idx = kNumRanks < kNumTopk ? rank_idx : master_topk_idx;
            const auto src_token_idx = src_token_global_idx - rank_idx * kNumMaxTokensPerRank;
            const auto local_slot_idx = static_cast<int64_t>(slot_group_idx) * kNumMaxTokensPerRank + src_token_idx;
            const auto remote_slot_idx = static_cast<int64_t>(task.rank_slot_idx) + token_idx * kNumVecCores;
            const auto dst = (is_local ? combine_recv_buffer : send_buffer) +
                (is_local ? local_slot_idx : remote_slot_idx) * ub_layout_t::kNumTokenBytes + ub_layout_t::kNumHiddenBytes;
            asc_stcg(reinterpret_cast<__gm__ uint32_t*>(dst) + lane_idx, weight);
        }
    }

    const auto first_slot_lane_idx = valid_slot_mask == 0 ? 0 : __ffs(static_cast<int>(valid_slot_mask)) - 1;
    const auto first_slot_idx = asc_shfl(slot_idx, first_slot_lane_idx);

    if (issue_wqe and valid_token) {
        const auto recv_slot = task.rank_slot_idx + token_idx * kNumVecCores;
        const auto subslot = kNumRanks < kNumTopk ? rank_idx : master_topk_idx;
        const auto remote_token = src_token_global_idx - task.rank_idx * kNumMaxTokensPerRank;
        const uint64_t offset = combine_recv_buffer_offset +
            (static_cast<uint64_t>(subslot) * kNumMaxTokensPerRank + remote_token) * ub_layout_t::kNumTokenBytes;
        auto* entity = ub->peer_infos + task.rank_idx;
        // Check the full remote row before passing Jetty an absolute destination.
        if (offset > entity->remote_buffer_size or ub_layout_t::kNumTokenBytes > entity->remote_buffer_size - offset)
            record_error_and_trap_simt(nullptr, layout::kInvalidCommMetadata);
        using Peer = asc::simt::asccomm_peer<asc::COMM_PROTOCOL_UB_CTP>;
        // load_combine_peers populated this rank's UB descriptor before the task VFs.
        const Peer peer(entity);
        const uint64_t staged = reinterpret_cast<uint64_t>(send_buffer) + static_cast<uint64_t>(recv_slot) * ub_layout_t::kNumTokenBytes;
        const asc::simt::urma_jetty<> jetty(&ub->jetty_info, reinterpret_cast<__ubuf__ uint8_t*>(&ub->jetty_batch_state));
        // Lane 0 sends the original hidden row for a single slot or the staged reduction
        // for multiple slots. Lane 1 appends weights; all other SGEs are empty.
        const uint64_t hidden_addr = num_slots == 1
            ? reinterpret_cast<uint64_t>(x) + static_cast<uint64_t>(first_slot_idx) * ub_layout_t::kNumHiddenBytes
            : staged;
        asc::simt::asccomm_sge sge{};
        sge.addr = lane_idx == 0 ? hidden_addr : (lane_idx == 1 ? staged + ub_layout_t::kNumHiddenBytes : 0);
        sge.len = lane_idx == 0 ? ub_layout_t::kNumHiddenBytes : (lane_idx == 1 ? ub_layout_t::kNumTopkWeightBytes : 0);
        const uint32_t pi = task_sqebb_idx + token_idx * kNumWQEBBsPerToken;
        const auto dst = reinterpret_cast<GM_ADDR>(entity->remote_base_addr + offset);
        int32_t status;
        if (kTailTask and token_idx + 1 == task.num_tokens)
            status = jetty.template write_nbi<handle::kTailAck>(asc::simt::asccomm_coop_warp{}, pi, peer, dst, handle::kNumSGEsPerToken, sge);
        else
            status = jetty.write_nbi(asc::simt::asccomm_coop_warp{}, pi, peer, dst, handle::kNumSGEsPerToken, sge);
        if (status != 0)
            record_error_and_trap_simt(nullptr, layout::kInvalidCommMetadata);
    }
}

template <int kNumRanks>
__simt_vf__ __aicore__ __launch_bounds__(math::align(kNumRanks, warpSize))
void load_combine_peers(__ubuf__ asc::urma_jetty<>::peer_info::peer_entity* peers,
                        GM_ADDR channels, const int rank_idx, __gm__ layout::ErrorStatusSlot* error_status) {
    const auto peer_idx = static_cast<int>(threadIdx.x);
    if (peer_idx < kNumRanks and peer_idx != rank_idx) {
        const auto channel_idx = peer_idx < rank_idx ? peer_idx : peer_idx - 1;
        const auto addr = reinterpret_cast<__gm__ const uint64_t*>(channels)[channel_idx];
        // DeepEP registers one region per peer. The SDK accepts multiple regions and selects the last one.
        if (addr == 0 or reinterpret_cast<__gm__ const asc::ChannelEntity*>(addr)->remoteBufferNum != 1)
            record_error_and_trap_simt(error_status, layout::kInvalidCommMetadata);
        asc::simt::asccomm_peer<asc::COMM_PROTOCOL_UB_CTP> peer(peers + peer_idx, channels, channel_idx);
    }
}

template <int kNumRanks, int kNumTopk, int kHidden, int kNumMaxTokensPerRank, int kNumVecCores,
          int64_t kNumTimeoutCycles, int kNumUbBytes,
          bool kDoBarrier = false, bool kHasTopkWeights = true>
__global__ __vector__ void combine_impl(__gm__ bfloat16_t* x, __gm__ float* topk_weights, __gm__ int* src_metadata,
                                        __gm__ int* psum_num_recv_tokens_per_rank, __gm__ uint8_t* combine_recv_buffer,
                                        __gm__ uint8_t* send_buffer, __gm__ void* workspace, __gm__ void* device_context_ptr,
                                        const int rank_idx) {
    AscendC::InitSocState();
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);
    const auto error_status = layout::DeviceContext::get_error_status(*device_context);

    constexpr auto kNumTokensPerTask = 8;
    constexpr auto kNumStages = 2;
    constexpr auto kNumTasksPerDoorbell = 8;

    EP_STATIC_ASSERT(math::is_power_of_2(kNumTasksPerDoorbell));

    using UBLayout = CombineUBLayout<kNumRanks, kNumTopk, kHidden, kNumTokensPerTask, kNumStages, kNumUbBytes>;
    using HiddenReducer = typename UBLayout::HiddenReducer;
    constexpr auto kNumTokenBytes = UBLayout::kNumTokenBytes;

    EP_STATIC_ASSERT(kNumTokensPerTask > 0);
    EP_STATIC_ASSERT(kNumTokensPerTask <= 8);
    EP_STATIC_ASSERT(kNumTopk <= UBLayout::kNumHiddenRingSlots, "Combine UB cannot hold top-k inputs");
    EP_STATIC_ASSERT(kNumVecCores > 0);
    EP_STATIC_ASSERT(kNumRanks <= kNumMaxEPRanks);
    EP_STATIC_ASSERT(kNumMaxTokensPerRank > 0);

    const auto topk_weight_u32 = reinterpret_cast<__gm__ uint32_t*>(topk_weights);
    const auto vec_core_idx = static_cast<int>(AscendC::GetBlockIdx());
    const auto combine_recv_buffer_offset = reinterpret_cast<uint64_t>(combine_recv_buffer) - reinterpret_cast<uint64_t>(workspace);
    auto& signals = *static_cast<__gm__ layout::EPSignals*>(workspace);

    EP_STATIC_ASSERT(sizeof(UBLayout) <= kNumUbBytes, "Combine task stages and hidden ring exceed UB capacity");
    __ubuf__ UBLayout* ub = 0;

    comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles, false>(
        signals.barrier_signals, *device_context, vec_core_idx, rank_idx);

    auto jetty = [&]() __aicore__ {
        if constexpr (kNumRanks > 1)
            return asc::urma_jetty<>(&ub->jetty_info, reinterpret_cast<GM_ADDR>(device_context->scaleup_jetties), vec_core_idx);
        else
            return nullptr;
    }();
    if constexpr (kNumRanks > 1) {
        asc_vf_call<load_combine_peers<kNumRanks>>(
            dim3(math::align(kNumRanks, warpSize), 1, 1), ub->peer_infos,
            reinterpret_cast<GM_ADDR>(device_context->scaleup_jetties), rank_idx, error_status);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    }

    Bitset<kNumRanks> active_ranks = {};

    int num_total_tasks = 0;
    int num_remote_tasks = 0;
    uint32_t num_remote_tokens = 0;

    const auto remaining_tokens = ub->remaining_tokens;
    const auto rank_next_recv_slot_idx = ub->rank_next_recv_slot_idx;
    for (int src_rank_idx = 0; src_rank_idx < kNumRanks; ++ src_rank_idx) {
        const auto recv_slot_idx = src_rank_idx == 0 ? 0 : psum_num_recv_tokens_per_rank[src_rank_idx - 1];
        const auto num_tokens = psum_num_recv_tokens_per_rank[src_rank_idx] - recv_slot_idx;
        // apply a swizzle to vec-cores to ensure balanced jetty workload
        const auto start_idx = (vec_core_idx + src_rank_idx * math::ceil_div(kNumVecCores, kNumRanks)) % kNumVecCores;
        const auto num_iters = start_idx < num_tokens ? math::ceil_div(num_tokens - start_idx, kNumVecCores) : 0;
        remaining_tokens[src_rank_idx] = num_iters;
        rank_next_recv_slot_idx[src_rank_idx] = recv_slot_idx + start_idx;
        if (num_iters > 0)
            active_ranks.set(src_rank_idx);
        const auto num_tasks = math::ceil_div(num_iters, kNumTokensPerTask);
        num_total_tasks += num_tasks;
        if (src_rank_idx != rank_idx) {
            num_remote_tasks += num_tasks;
            num_remote_tokens += num_iters;
        }
    }

    // Stagger the round-robin peer order across ranks and vector cores.
    int16_t next_rank_idx = (rank_idx + vec_core_idx + 1) % kNumRanks;
    const auto get_task = [&]() __aicore__ {
        auto task_rank_idx = next_rank_idx;
        if (remaining_tokens[task_rank_idx] == 0)
            task_rank_idx = active_ranks.find(next_rank_idx);
        const auto rank_slot_idx = rank_next_recv_slot_idx[task_rank_idx];
        int16_t num_task_tokens = math::min(kNumTokensPerTask, remaining_tokens[task_rank_idx]);
        rank_next_recv_slot_idx[task_rank_idx] += num_task_tokens * kNumVecCores;
        remaining_tokens[task_rank_idx] -= num_task_tokens;
        if (remaining_tokens[task_rank_idx] == 0)
            active_ranks.clear(task_rank_idx);
        next_rank_idx = task_rank_idx + 1 == kNumRanks ? 0 : task_rank_idx + 1;
        return CombineTask{task_rank_idx, num_task_tokens, rank_slot_idx};
    };

    uint32_t next_remote_sqebb_idx = 0, final_pi = 0, padding = 0;
    if constexpr (kNumRanks > 1) {
        if (num_remote_tasks > 0) {
            next_remote_sqebb_idx = jetty.get_sq_pi();
            const uint64_t needed = static_cast<uint64_t>(num_remote_tokens) * kNumWQEBBsPerToken;
            const uint32_t used = next_remote_sqebb_idx - jetty.get_sq_ci();
            final_pi = next_remote_sqebb_idx + static_cast<uint32_t>(needed);
            // The old four-slot alignment always appended a NOP for the CQE. The last data
            // WRITE can now request it directly when the end PI is even.
            // Each two-SGE WRITE spans two WQEBBs. An odd starting PI leaves every
            // warp's 128-byte descriptor straddling a 128-byte boundary. Fix the next
            // batch's start once; subsequent even-start batches need no padding.
            static_assert(kNumWQEBBsPerToken == 2);
            padding = final_pi & 1U;
            if (needed + used + padding > jetty.get_sq_depth() or jetty.get_cq_pi() - jetty.get_cq_ci() >= jetty.get_cq_depth())
                record_error_and_trap(error_status, layout::kSQCapacityExceeded);
            // Mapping raw UB does not run constructors. Zero the shared state once before SIMT attach.
            // Bisheng cannot assign {} to a __ubuf__ object, so initialize each field explicitly.
            auto& state = ub->jetty_batch_state;
            state.wqebb_count = 0;
            state.last_offset = 0;
            state.failed = 0;
            // Publish the scalar queue and batch state before the first VF attaches.
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        }
    }
    HiddenReducer reducer(&ub->hidden);
    CombineTask fetched_tasks[kNumStages];
    uint32_t fetched_sq_ends[kNumStages];
    const auto issue_load_meta_wqe = [&](const uint8_t stage_idx, const int task_idx) __aicore__ {
        if (task_idx >= num_total_tasks)
            return;
        const auto task = get_task();
        const auto issue_wqe = task.rank_idx != rank_idx;
        fetched_tasks[stage_idx] = task;
        // Only remote tokens consume SQ space. Each stage remembers its exclusive end PI
        // so SIMD can publish a ready prefix while the next stage prepares its descriptors.
        const auto task_sqebb_idx = next_remote_sqebb_idx;
        if (issue_wqe)
            next_remote_sqebb_idx += task.num_tokens * kNumWQEBBsPerToken;
        // Only the last remote task needs a VF capable of requesting completion.
        // Its last valid token owns the CQE even when the SQ index wraps.
        const auto issue = [&](auto tail) __aicore__ {
            asc_vf_call<load_meta_issue_wqe<kNumRanks, kNumTopk, kNumMaxTokensPerRank,
                    kNumVecCores, kNumTokensPerTask, UBLayout, kHasTopkWeights, decltype(tail)::value>>(
                dim3(kNumTokensPerTask * warpSize, 1, 1),
                ub, src_metadata, x, send_buffer, combine_recv_buffer, topk_weight_u32,
                combine_recv_buffer_offset, task, task_sqebb_idx, stage_idx, rank_idx, issue_wqe);
        };
        if (issue_wqe and padding == 0 and next_remote_sqebb_idx == final_pi)
            issue(std::true_type{});
        else
            issue(std::false_type{});
        // Signal only this stage so SIMD can publish its prefix while the next VF fills the SQ.
        asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(stage_idx));
        fetched_sq_ends[stage_idx] = next_remote_sqebb_idx;
    };

    #pragma unroll 1
    for (uint8_t stage_idx = 0; stage_idx < kNumStages; ++ stage_idx) {
        issue_load_meta_wqe(stage_idx, stage_idx);
    }

    int num_issued_remote_tasks = 0;
    uint8_t stage_idx = 0;
    for (int task_iter_idx = 0; task_iter_idx < num_total_tasks; ++ task_iter_idx) {
        const auto current_task = fetched_tasks[stage_idx];
        const auto current_sq_end = fetched_sq_ends[stage_idx];
        const auto num_stage_tokens = current_task.num_tokens;
        const auto is_local = current_task.rank_idx == rank_idx;

        asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(stage_idx));
        for (int token_idx = 0; token_idx < num_stage_tokens; ++ token_idx) {
            const auto meta = ub->metadata[stage_idx][token_idx];
            const auto recv_slot_idx = current_task.rank_slot_idx + token_idx * kNumVecCores;
            const auto src_token_idx = meta[kNumTopk] - rank_idx * kNumMaxTokensPerRank;
            const auto subslot_idx = kNumRanks < kNumTopk ? rank_idx : meta[kNumTopk + 1];
            const auto combine_slot_idx = subslot_idx * kNumMaxTokensPerRank + src_token_idx;
            const auto output_addr = is_local ?
                reinterpret_cast<__gm__ bfloat16_t*>(
                    combine_recv_buffer + static_cast<int64_t>(combine_slot_idx) * kNumTokenBytes) :
                reinterpret_cast<__gm__ bfloat16_t*>(send_buffer + static_cast<int64_t>(recv_slot_idx) * kNumTokenBytes);
            const auto num_slots = meta[UBLayout::kNumUbMetadataElems - 1];
            const auto first_slot_idx = num_slots > 0 ? meta[0] : -1;
            if (num_slots >= 2) {
                reducer.load_first_2_token(x, meta[0], meta[1], asc_load_l2_cache_mode::NOTALLOC_KEEP);
                for (int slot_idx = 2; slot_idx < num_slots; ++ slot_idx)
                    reducer.load_next_token(x + static_cast<int64_t>(meta[slot_idx]) * kHidden,
                                           asc_load_l2_cache_mode::NOTALLOC_KEEP);
            }
            if (is_local and num_slots == 1) {
                reducer.load_next_token(
                    x + static_cast<int64_t>(first_slot_idx) * kHidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                reducer.store_last_token(output_addr);
            } else if (num_slots > 1) {
                reducer.reduce(num_slots);
                reducer.store_last_token(output_addr);
            }
        }

        issue_load_meta_wqe(stage_idx, task_iter_idx + kNumStages);
        // The VF supplies SQEs; MTE3 supplies staged payloads. Publish after both are ready.
        if (not is_local and (++ num_issued_remote_tasks % kNumTasksPerDoorbell == 0)) {
            asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(stage_idx));
            asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(stage_idx));
            if constexpr (kNumRanks > 1) {
                // SIMT may already be filling the next stage. Count only the CQE in this ready prefix.
                const bool tail = padding == 0 and current_sq_end == final_pi;
                jetty.ring_doorbell(current_sq_end, tail ? 1U : 0U);
            }
        }

        stage_idx = stage_idx + 1 == kNumStages ? 0 : stage_idx + 1;
    }

    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);

    // A full group already published its data. Padding, when enabled, has its own exclusive end.
    if constexpr (kNumRanks > 1) {
        if (padding != 0) {
            // Channel zero maps to the first non-self peer loaded by load_combine_peers.
            // Keep the tail CQE on the padding slot without issuing a hardware NOP.
            handle::write_nop<handle::kTailAck>(ub->jetty_info, final_pi, ub->peer_infos + (rank_idx == 0));
            jetty.ring_doorbell(final_pi + 1U, 1U);
        } else if (num_remote_tasks % kNumTasksPerDoorbell != 0) {
            jetty.ring_doorbell(final_pi, 1U);
        }
    }

    if constexpr (kDoBarrier)
        comm::scalar::barrier<
            kNumRanks, kNumRanks, kNumTimeoutCycles, true, false, true, kNumVecCores, kNumVecCores>(
                signals.barrier_signals, *device_context, vec_core_idx, rank_idx);
}

} // namespace deep_ep
