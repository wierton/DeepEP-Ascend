#pragma once

#include <deep_ep/comm/handle.hpp>

#include <deep_ep/common/utils.hpp>
#include <deep_ep/comm/bucket.hpp>
#include <deep_ep/layout/bucket/send_recv.hpp>
#include <deep_ep/layout/bucket/workspace.hpp>
#include <deep_ep/layout/common/context.hpp>

namespace deep_ep {

template <int kNumRanks, int kNumScaleupRanks, int kNumVecCores, int kNumScaleoutJetties, int64_t kNumTimeoutCycles>
__global__ __vector__ void urma_send_recv_impl(__gm__ void* workspace, __gm__ void* local_base,
                                              __gm__ void* buffer, __gm__ void* device_context_ptr,
                                              const int rank_idx, const int num_entries,
                                              const layout::SendRecvList entries) {
    AscendC::InitSocState();
    constexpr bool kScaleout = kNumScaleupRanks < kNumRanks;
    EP_STATIC_ASSERT(kNumRanks > 0 and kNumRanks <= (kScaleout ? kNumMaxScaleoutRanks : kNumMaxScaleupRanks));
    EP_STATIC_ASSERT(kNumScaleupRanks == 1 or kNumScaleupRanks == kNumRanks);

    const auto block_idx = static_cast<int>(AscendC::GetBlockIdx());
    const auto num_blocks = static_cast<int>(AscendC::GetBlockNum());
    auto& signals = *static_cast<__gm__ layout::BucketSignals*>(workspace);
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);
    const auto error_status = layout::DeviceContext::get_error_status(*device_context);

    // Ensure dsts are consumed
    comm::scalar::barrier<kNumRanks, kNumScaleupRanks, kNumTimeoutCycles, false, false, true,
                          kNumVecCores, 0, kNumScaleoutJetties>(
        signals.barrier_signals, *device_context, block_idx, rank_idx, local_base);

    auto* jetties = kNumScaleupRanks == 1 ? device_context->scaleout_jetties : device_context->scaleup_jetties;
    // Idle blocks participate in the barrier above but have no channel to initialize.
    if (kNumRanks == 1 or block_idx >= num_entries)
        return;
    using PeerEntity = asc::urma_jetty<>::peer_info::peer_entity;
    using QueueInfo = asc::urma_jetty<>::work_queue;
    alignas(PeerEntity) __ubuf__ uint8_t peer_info[sizeof(PeerEntity)];
    alignas(QueueInfo) __ubuf__ uint8_t jetty_info[sizeof(QueueInfo)];
    alignas(kNumUbAlignmentBytes) __ubuf__ uint8_t ub_sqe[handle::kMinJettyStagingBytes];
    auto* channels = reinterpret_cast<GM_ADDR>(jetties);
    asc::urma_jetty<> jetty(reinterpret_cast<__ubuf__ QueueInfo*>(jetty_info), channels, block_idx);
    // Keep the EVENT_ID0 pair from copy_sqe_to_sq: S -> MTE3 before copying, MTE3 -> S before UB reuse.
    jetty.set_wqe_buff(ub_sqe, EVENT_ID0);
    for (int entry_idx = block_idx; entry_idx < num_entries; entry_idx += num_blocks) {
        const auto& entry = entries.entries[entry_idx];
        const auto dst_rank_idx = entry.dst_rank_idx;
        if (dst_rank_idx == rank_idx)
            continue;
        const auto dst_jetty_idx = dst_rank_idx < rank_idx ? dst_rank_idx : dst_rank_idx - 1;
        const asc::urma_jetty<>::peer_info peer(reinterpret_cast<__ubuf__ PeerEntity*>(peer_info), channels, dst_jetty_idx);

        const auto src = math::advance_ptr<__gm__ uint8_t>(buffer, entry.src_offset);
        const auto dst = math::advance_ptr<__gm__ uint8_t>(buffer, entry.dst_offset);
        // put used build_sqe to check each chunk. write_nbi takes an absolute remote
        // address and publishes each chunk immediately, as put did.
        for (int64_t offset = 0; offset < entry.num_bytes; offset += comm::kNumMaxWriteBytes) {
            const auto bytes = math::min<int64_t>(comm::kNumMaxWriteBytes, entry.num_bytes - offset);
            const auto target_offset = reinterpret_cast<uint64_t>(dst + offset) - reinterpret_cast<uint64_t>(local_base);
            EP_DEVICE_ASSERT(target_offset <= peer.entity->remote_buffer_size and
                             bytes <= peer.entity->remote_buffer_size - target_offset);
            const auto target = reinterpret_cast<GM_ADDR>(peer.entity->remote_base_addr + target_offset);
            // Report any failed CQE encountered while making room for this chunk, as put did internally.
            if (jetty.template write_nbi<>(peer, target, src + offset, bytes) != 0)
                record_error_and_trap(error_status, layout::kCQEError);
        }
    }
}

}  // namespace deep_ep
