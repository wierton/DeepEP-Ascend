#pragma once

#include <simt_api/asc_simt.h>

#include <deep_ep/common/utils.hpp>
#include <deep_ep/comm/bucket.hpp>
#include <deep_ep/comm/handle.hpp>
#include <deep_ep/layout/ep/lb.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/layout/common/context.hpp>

namespace deep_ep {

inline constexpr asc::wqe_config kGradPadding{};

template <int kNumRanks,
          int kNumLocalExperts,
          int kNumRedundantExpertsPerRank,
          int64_t kNumTimeoutCycles,
          int kNumWarps>
__global__ __vector__ void lb_reduce_grads_issue_impl(
        __gm__ const int* redundancy_mapping, __gm__ void* workspace, __gm__ void* device_context_ptr,
        const int rank_idx, const layout::EPWeight weight) {
    AscendC::InitSocState();

    auto& signals = static_cast<__gm__ layout::EPSignals*>(workspace)->barrier_signals;
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);
    const auto error_status = layout::DeviceContext::get_error_status(*device_context);
    const auto block_idx = static_cast<int>(AscendC::GetBlockIdx());

    alignas(kNumUbAlignmentBytes) __ubuf__ uint8_t ub_storage[layout::kNumLBUbBytes];
    auto& ub = *reinterpret_cast<__ubuf__ layout::EPLBUBLayout*>(ub_storage);

    asc_vf_call<layout::EPLBUBLayout::build_tasks<kNumRanks, kNumLocalExperts, kNumRedundantExpertsPerRank, kNumWarps, true>>(
        dim3(kNumWarps * warpSize, 1, 1), redundancy_mapping, rank_idx, error_status, &ub);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

    comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles, true, true, true>(
        signals, *device_context, block_idx, rank_idx);

    // Only use one SQ to avoid concurrent READs
    if (block_idx != 0)
        return;
    const auto channels = reinterpret_cast<GM_ADDR>(device_context->scaleup_jetties);
    auto jetty = [&]() __aicore__ {
        if constexpr (kNumRanks > 1) {
            return asc::urma_jetty<>(&ub.jetty_info, channels, 0);
        } else {
            return nullptr;
        }
    }();
    // Keep the EVENT_ID0 pair from copy_sqe_to_sq: S -> MTE3 before copying, MTE3 -> S before UB reuse.
    if constexpr (kNumRanks > 1)
        jetty.set_wqe_buff(ub.ub_sqe, EVENT_ID0);

    // Initialize each remote peer once in UB and reuse its local handle across chunks.
    // For trivially copyable Peer, memcpy saves the object representation and
    // bit_cast recovers the same value without assuming a live Peer in the byte array.
    // Bisheng -O2 disassembly (dav-3510, 16 ranks) shows no extra copy versus direct assignment.
    using Peer = asc::urma_jetty<>::peer_info;
    alignas(Peer) uint8_t peers[kNumRanks][sizeof(Peer)];
    #pragma unroll 1
    for (int dst_rank_idx = 0; dst_rank_idx < kNumRanks; ++ dst_rank_idx) {
        if (dst_rank_idx != rank_idx) {
            const Peer peer(&ub.peer_infos[dst_rank_idx], channels, dst_rank_idx < rank_idx ? dst_rank_idx : dst_rank_idx - 1);
            __builtin_memcpy(peers[dst_rank_idx], &peer, sizeof(peer));
        }
    }
    layout::EPWeightIterator<1, comm::kNumMaxReadBytes> iterator(ub, &weight, 0, 1);
    while (iterator.next()) {
        if (iterator.dst_rank_idx != rank_idx) {
            if constexpr (kNumRanks > 1) {
                const auto peer = __builtin_bit_cast(Peer, peers[iterator.dst_rank_idx]);
                // As in get, reduce the remote redundant gradient into the local original. Keep
                // both build_sqe checks and convert the byte count to FP32 elements for Jetty.
                const auto offset = reinterpret_cast<uint64_t>(iterator.dst_ptr) - reinterpret_cast<uint64_t>(workspace);
                EP_DEVICE_ASSERT(offset <= peer.entity->remote_buffer_size and
                                 iterator.num_chunk_bytes <= peer.entity->remote_buffer_size - offset);
                const auto src = reinterpret_cast<GM_ADDR>(peer.entity->remote_base_addr + offset);
                EP_DEVICE_ASSERT(iterator.num_chunk_bytes % sizeof(float) == 0);
                // A READ may reclaim space and return a previous CQE failure to the caller.
                if (jetty.template read_reduce_nbi<float, asc::asccomm_reduce_op::SUM>(
                        peer, reinterpret_cast<GM_ADDR>(iterator.src_ptr), src, iterator.num_chunk_bytes / sizeof(float)) != 0)
                    record_error_and_trap(error_status, layout::kCQEError);
            }
        } else {
            // Retain local contributions for compatibility.
            asc_set_atomic_add_float();
            block_copy(static_cast<__gm__ uint8_t*>(iterator.dst_ptr), static_cast<__gm__ uint8_t*>(iterator.src_ptr),
                       iterator.num_chunk_bytes, 0, 1);
            asc_set_atomic_none();
        }
    }
    if constexpr (kNumRanks > 1) {
        // Preserve the original four-WQEBB boundary and single tail CQE with zero-SGE WRITEs.
        // Indexed padding bypasses automatic reservation, so check both queues first.
        const uint32_t head = jetty.get_sq_pi();
        const uint32_t padding = (-head) & (kSQEBBAlignment - 1);
        if (padding != 0) {
            // If space is tight, drain the published READs before padding. A failed CQE
            // now returns to this caller instead of trapping inside HcommJetty::poll_cq.
            if ((head - jetty.get_sq_ci() > jetty.get_sq_depth() - padding or
                 jetty.get_cq_pi() - jetty.get_cq_ci() >= jetty.get_cq_depth()) and
                jetty.template drain<kNumTimeoutCycles>() != 0)
                record_error_and_trap(error_status, layout::kCQEError);
            const auto padding_peer = __builtin_bit_cast(Peer, peers[rank_idx == 0 ? 1 : 0]);
            for (uint32_t i = 0; i + 1 < padding; ++ i)
                handle::write_nop<kGradPadding>(ub.jetty_info, head + i, padding_peer.entity);
            handle::write_nop<handle::kTailAck>(ub.jetty_info, head + padding - 1, padding_peer.entity);
            jetty.ring_doorbell(head + padding, 1U);
        }
    }
}

}  // namespace deep_ep
