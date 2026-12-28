#pragma once

#include <deep_ep/comm/handle.hpp>

#include <deep_ep/common/utils.hpp>
#include <deep_ep/comm/bucket.hpp>
#include <deep_ep/layout/bucket/chunk.hpp>
#include <deep_ep/layout/bucket/workspace.hpp>
#include <deep_ep/layout/common/context.hpp>

namespace deep_ep {

template <int kNumRanks, int kNumScaleupRanks, int kNumVecCores, int kNumChunkBytes, int64_t kNumTimeoutCycles>
__global__ __vector__ void urma_reduce_scatter_impl(
        __gm__ void* workspace, __gm__ void* local_base, __gm__ void* buffer,
        __gm__ void* device_context_ptr, const int rank_idx, const int num_buckets,
        comm::BucketList src_buckets) {
    constexpr bool kScaleout = kNumScaleupRanks < kNumRanks;
    EP_STATIC_ASSERT(kNumRanks > 0 and kNumRanks <= (kScaleout ? kNumMaxScaleoutRanks : kNumMaxScaleupRanks));
    EP_STATIC_ASSERT(kNumScaleupRanks == 1 or kNumScaleupRanks == kNumRanks);
    EP_STATIC_ASSERT(kNumChunkBytes > 0 and kNumChunkBytes % kNumUrmaAlignmentBytes == 0);
    EP_STATIC_ASSERT(kNumChunkBytes <= comm::kNumMaxReadBytes);

    AscendC::InitSocState();
    const auto block_idx = static_cast<int>(AscendC::GetBlockIdx());

    auto& signals = *static_cast<__gm__ layout::BucketSignals*>(workspace);
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);
    const auto error_status = layout::DeviceContext::get_error_status(*device_context);
    auto* jetties = kScaleout ? device_context->scaleout_jetties : device_context->scaleup_jetties;

    // Every rank must finish producing its source shards before peers can read them.
    comm::scalar::barrier<kNumRanks, kNumScaleupRanks, kNumTimeoutCycles,
                          false, false, true, kNumVecCores, 0, kScaleout ? 1 : 0>(
        signals.barrier_signals, *device_context, block_idx, rank_idx, local_base);

    // Load queue state after the barrier, which uses scale-out Jetty 0.
    if constexpr (kNumRanks == 1)
        return;
    using PeerEntity = asc::urma_jetty<>::peer_info::peer_entity;
    using QueueInfo = asc::urma_jetty<>::work_queue;
    alignas(PeerEntity) __ubuf__ uint8_t peer_info[sizeof(PeerEntity)];
    alignas(QueueInfo) __ubuf__ uint8_t jetty_info[sizeof(QueueInfo)];
    alignas(kNumUbAlignmentBytes) __ubuf__ uint8_t ub_sqe[handle::kMinJettyStagingBytes];
    const auto channels = reinterpret_cast<GM_ADDR>(jetties);
    asc::urma_jetty<> jetty(reinterpret_cast<__ubuf__ QueueInfo*>(jetty_info), channels, block_idx);
    // Keep the EVENT_ID0 pair from copy_sqe_to_sq: S -> MTE3 before copying, MTE3 -> S before UB reuse.
    jetty.set_wqe_buff(ub_sqe, EVENT_ID0);

    // One queue owns each output chunk, seeded by this rank's original shard.
    for (int rank_offset = 1; rank_offset < kNumRanks; ++ rank_offset) {
        const auto src_rank_idx = (rank_idx + rank_offset) % kNumRanks;
        const auto src_jetty_idx = src_rank_idx < rank_idx ? src_rank_idx : src_rank_idx - 1;
        const asc::urma_jetty<>::peer_info peer(reinterpret_cast<__ubuf__ PeerEntity*>(peer_info), channels, src_jetty_idx);
        layout::ChunkIterator<kNumChunkBytes, kNumVecCores> chunks(num_buckets, src_buckets, block_idx);
        while (chunks.next()) {
            auto* ptr = math::advance_ptr<__gm__ uint8_t>(buffer,
                chunks.bucket.offset + static_cast<int64_t>(rank_idx) * chunks.bucket.num_bytes +
                chunks.chunk_offset_in_bucket);
            // get used build_sqe to check the remote source and FP32 byte count.
            // read_reduce_nbi takes a translated source and an element count.
            const auto offset = reinterpret_cast<uint64_t>(ptr) - reinterpret_cast<uint64_t>(local_base);
            EP_DEVICE_ASSERT(offset <= peer.entity->remote_buffer_size and
                             chunks.num_chunk_bytes <= peer.entity->remote_buffer_size - offset);
            const auto src = reinterpret_cast<GM_ADDR>(peer.entity->remote_base_addr + offset);
            EP_DEVICE_ASSERT(chunks.num_chunk_bytes % sizeof(float) == 0);
            const auto count = chunks.num_chunk_bytes / sizeof(float);
            // Use strong placement order on this peer's first/last SQEs and relaxed
            // placement order in between to reduce ordering overhead.
            // This preserved cyclic accumulation order in testing;
            // first-only or last-only strong placement order failed bitwise checks.
            // Both orderings return CQE errors from space reclamation to the caller.
            const auto rc = chunks.chunk_idx == block_idx or chunks.last()
                ? jetty.read_reduce_nbi<float, asc::asccomm_reduce_op::SUM, true, handle::kStrongPlacement>(peer, ptr, src, count)
                : jetty.read_reduce_nbi<float, asc::asccomm_reduce_op::SUM>(peer, ptr, src, count);
            if (rc != 0)
                record_error_and_trap(error_status, layout::kCQEError);
        }
    }
}

}  // namespace deep_ep
