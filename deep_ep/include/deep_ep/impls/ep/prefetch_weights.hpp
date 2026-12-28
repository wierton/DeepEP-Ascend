#pragma once

#include <comm_api/aicore/asccomm_work_queue/asccomm_work_queue.h>

#include <simt_api/asc_simt.h>

#include <deep_ep/common/utils.hpp>
#include <deep_ep/comm/bucket.hpp>
#include <deep_ep/layout/ep/lb.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/layout/common/context.hpp>

namespace deep_ep {

template <int kNumRanks,
          int kNumLocalExperts,
          int kNumRedundantExpertsPerRank,
          int kNumWeights,
          int kNumWriteBytes,
          int64_t kNumTimeoutCycles,
          int kNumWarps>
__global__ __vector__ void lb_prefetch_weights_issue_impl(
        __gm__ const int* redundancy_mapping, __gm__ void* workspace, __gm__ void* device_context_ptr,
        const int rank_idx, const layout::EPWeightList weights) {
    AscendC::InitSocState();

    auto& signals = static_cast<__gm__ layout::EPSignals*>(workspace)->barrier_signals;
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);
    const auto error_status = layout::DeviceContext::get_error_status(*device_context);
    const auto block_idx = static_cast<int>(AscendC::GetBlockIdx());
    const auto num_blocks = static_cast<int>(AscendC::GetBlockNum());

    alignas(kNumUbAlignmentBytes) __ubuf__ uint8_t ub_storage[layout::kNumLBUbBytes];
    auto& ub = *reinterpret_cast<__ubuf__ layout::EPLBUBLayout*>(ub_storage);

    asc_vf_call<layout::EPLBUBLayout::build_tasks<kNumRanks, kNumLocalExperts, kNumRedundantExpertsPerRank, kNumWarps>>(
        dim3(kNumWarps * warpSize, 1, 1), redundancy_mapping, rank_idx, error_status, &ub);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

    comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles, false, false, true>(
        signals, *device_context, block_idx, rank_idx);

    // One private queue per AIV.
    const auto channels = reinterpret_cast<GM_ADDR>(device_context->scaleup_jetties);
    auto jetty = [&]() __aicore__ {
        if constexpr (kNumRanks > 1) {
            return asc::urma_jetty<>(&ub.jetty_info, channels, block_idx);
        } else {
            return nullptr;
        }
    }();
    if constexpr (kNumRanks > 1)
        jetty.set_wqe_buff(ub.ub_sqe, EVENT_ID0);

    // Initialize each remote peer once in UB and reuse its local handle across chunks.
    // For trivially copyable peer_t, memcpy saves the object representation and
    // bit_cast recovers the same value without assuming a live peer_t in the byte array.
    // Bisheng -O2 disassembly (dav-3510, 16 ranks) shows no extra copy versus direct assignment.
    using peer_t = asc::urma_jetty<>::peer_info;
    alignas(peer_t) uint8_t peers[kNumRanks][sizeof(peer_t)];
    #pragma unroll 1
    for (int dst_rank_idx = 0; dst_rank_idx < kNumRanks; ++ dst_rank_idx) {
        if (dst_rank_idx != rank_idx) {
            const peer_t peer(&ub.peer_infos[dst_rank_idx], channels, dst_rank_idx < rank_idx ? dst_rank_idx : dst_rank_idx - 1);
            __builtin_memcpy(peers[dst_rank_idx], &peer, sizeof(peer));
        }
    }
    layout::EPWeightIterator<kNumWeights, kNumWriteBytes> iterator(ub, weights.weights, block_idx, num_blocks);
    while (iterator.next()) {
        if (iterator.dst_rank_idx == rank_idx) {
            block_copy(static_cast<__gm__ uint8_t*>(iterator.src_ptr), static_cast<__gm__ uint8_t*>(iterator.dst_ptr),
                       iterator.num_chunk_bytes, 0, 1);
        } else if constexpr (kNumRanks > 1) {
            const auto peer = __builtin_bit_cast(peer_t, peers[iterator.dst_rank_idx]);
            const auto offset = reinterpret_cast<uint64_t>(iterator.dst_ptr) - reinterpret_cast<uint64_t>(workspace);
            EP_DEVICE_ASSERT(offset <= peer.entity->remote_buffer_size and
                             iterator.num_chunk_bytes <= peer.entity->remote_buffer_size - offset);
            const auto dst = reinterpret_cast<GM_ADDR>(peer.entity->remote_base_addr + offset);
            if (jetty.template write_nbi<>(peer, dst, reinterpret_cast<GM_ADDR>(iterator.src_ptr),
                                           iterator.num_chunk_bytes) != 0)
                record_error_and_trap(error_status, layout::kCQEError);
        }
    }
}

}  // namespace deep_ep
