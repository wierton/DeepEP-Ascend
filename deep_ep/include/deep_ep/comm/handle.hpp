#pragma once

#include <cstddef>

#include <deep_ep/common/compiled.hpp>
#ifdef EP_AICORE
#include <kernel_operator.h>
#include <comm_api/aicore/asccomm_work_queue/asccomm_work_queue.h>
#elif defined(EP_AICPU)
#include <cstring>
#include <hcomm/hcomm.h>
#include <deep_ep/common/aicpu.hpp>
#endif

#include <deep_ep/common/error.hpp>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/common/error.hpp>

namespace deep_ep::handle {

static constexpr int kNumMaxSGEPairsPerSQE = 6;
static constexpr int kNumWQEBBBytes = 64;
// set_wqe_buff requires at least 128 UB bytes to stage a two-WQEBB WRITE_WITH_NOTIFY.
static constexpr int kMinJettyStagingBytes = 2 * kNumWQEBBBytes;
// Each token contributes a hidden vector and either Dispatch metadata or Combine weights.
static constexpr int kNumSGEsPerToken = 2;
static constexpr uint32_t kSQDepth = 32768;

// sqe_bb_idx[15:0] = 0, odr[18:16] = 0, cqe[21] = 0,
// owner[31] = 0 (filled per WQEBB), opcode[47:40] = 0x11.
static constexpr uint64_t kNopSQEHeaderTemplate = 0x0000110000000000ULL;

#ifdef EP_AICORE
// HcommJetty recorded CQE errors internally. SIMD Jetty returns them from post or drain,
// so callers record kCQEError and trap. On beta.3 the SDK traps directly on poll timeout.
// Automatic reclamation uses the SDK timeout. Explicit drains retain kNumTimeoutCycles.

// ODR 6 preserves strong placement at AllGather notifications and ReduceScatter peer boundaries.
inline constexpr asc::wqe_config kStrongPlacement{.odr = 6U, .fence = 1U, .cqe = 1U};
// ODR 2 preserves the WRITE ordering of the payload. Request one CQE on the final slot, including padding.
inline constexpr asc::wqe_config kTailAck{.odr = 2U, .cqe = 1U};

// CANN 9.3.0-beta.3 hardware NOPs can stall the SQ, and SQ-indexed write_nbi rejects zero SGEs.
// On asc-comm master, replace this helper at each call site with jetty.write_nop_nbi<config>(pi).
// It writes one zero-SGE WRITE without advancing PI. The caller still publishes the slot and counts its CQE.
template <auto const& config>
__aicore__ inline void write_nop(__ubuf__ const asc::urma_jetty<>::work_queue& sq,
                                 uint32_t pi, __ubuf__ const asc::urma_jetty<>::peer_info::peer_entity* peer) {
    // Word 0 packs PI [15:0], ODR [18:16], CQE [21], token enable [28], remote Jetty type [30:29] and opcode [47:40].
    constexpr uint64_t kTokenEnable = 1ULL << 28U;
    constexpr uint64_t kRemoteJettyType = 1ULL << 29U;
    constexpr uint64_t header = (static_cast<uint64_t>(asc::asccomm_urma_op_code::WRITE) << 40U) |
                                kTokenEnable | kRemoteJettyType | (static_cast<uint64_t>(config.odr) << 16U) |
                                (static_cast<uint64_t>(config.cqe) << 21U);
    const uint32_t slot = pi & (sq.sq_depth - 1U);
    auto* dst = reinterpret_cast<__gm__ uint64_t*>(sq.sq_base_addr + static_cast<uint64_t>(slot) * sq.num_wqebb_bytes);
    // Word 1 retains TP ID [23:0] and token ID [51:32], clearing the SGE count on reused slots.
    // Words 2-5 hold the EID, the 32-bit token value with UDF cleared, and the remote address.
    constexpr uint64_t kRouteMask = 0x000FFFFF00FFFFFFULL;
    AscendC::WriteGmByPassDCache(dst + 1, static_cast<uint64_t>(peer->tp_id_num_sges_remote_token_id & kRouteMask));
    AscendC::WriteGmByPassDCache(dst + 2, peer->remote_eid[0]);
    AscendC::WriteGmByPassDCache(dst + 3, peer->remote_eid[1]);
    AscendC::WriteGmByPassDCache(dst + 4, static_cast<uint64_t>(peer->remote_token_value_udf & UINT32_MAX));
    AscendC::WriteGmByPassDCache(dst + 5, peer->remote_base_addr);
    AscendC::WriteGmByPassDCache(dst, static_cast<uint64_t>(header | (pi & UINT16_MAX)));
}
#endif

#ifdef EP_AICPU
namespace aicpu {

namespace memory = ::deep_ep::aicpu;

// Assumes that HCOMM tables and descriptors stay immutable while in use.
EP_INLINE const AscendC::ChannelEntity* load_channel(const void* jetty_ptrs, const int jetty_idx) {
    const auto value = static_cast<const uint64_t*>(jetty_ptrs)[jetty_idx];
    EP_DEVICE_ASSERT(value != 0);
    const auto channel = reinterpret_cast<const AscendC::ChannelEntity*>(value);
    return channel;
}

struct HcommPeer {
    uint64_t remote_base_addr, remote_buffer_size;
    uint64_t remote_eid[2];
    uint32_t tp_id, remote_token_id, remote_token_value;

    EP_INLINE HcommPeer(const void* jetty_ptrs, const int peer_idx) {
        const auto channel = load_channel(jetty_ptrs, peer_idx);
        EP_DEVICE_ASSERT(channel->remoteBufferNum == 1 and channel->sqNum > 0);
        const auto buffer = channel->remoteBufferAddr;
        const auto sq = channel->sqContextAddr + AscendC::HCOMM_URMA_DEFAULT_QP_IDX;
        remote_base_addr = buffer->bufferInfo.rma.addr;
        remote_buffer_size = buffer->bufferInfo.rma.size;
        remote_token_id = buffer->bufferInfo.rma.protectionInfo.memInfo.ub.tokenId;
        remote_token_value = buffer->bufferInfo.rma.protectionInfo.memInfo.ub.tokenValue;
        tp_id = sq->contextInfo.ubJfs.tpID;
        std::memcpy(remote_eid, sq->contextInfo.ubJfs.remoteEID, sizeof(remote_eid));
    }
};

struct HcommJetty {
private:
    uint8_t* sq_base;
    uint8_t* cq_base;
    uint64_t* sq_head_ptr;
    uint32_t* sq_doorbell;
    uint32_t* cq_tail_ptr;
    uint32_t* cq_doorbell;
    uint32_t* completion_tail_ptr;
    uint32_t cq_depth, num_cqe_bytes, max_outstanding;
    // committed_head is the first SQ WQEBB not yet published to the device.
    uint32_t sq_head, expected_tail, current_tail, committed_head;
    void* error_status = nullptr;

    template <int64_t kNumTimeoutNs>
    EP_INLINE void wait_for_room() {
        if (expected_tail - current_tail < max_outstanding)
            return;
        // Commit pending requests before waiting for their completions.
        const auto num_to_reclaim = math::min<uint32_t>(100, expected_tail - current_tail);
        poll_cq<kNumTimeoutNs>(current_tail + num_to_reclaim);
    }

    template <int64_t kNumTimeoutNs, bool kIsRead, bool kDoReduce, bool kWithNotify,
              bool kDoCommit, bool kStrongPlacementOrder, bool kInline = false, typename InlineT = uint64_t>
    EP_INLINE uint32_t post(
            const HcommPeer& peer, void* local_base, void* remote_sym_ptr, void* local_ptr,
            uint64_t num_bytes, void* notify_sym_ptr = nullptr, const uint64_t notify_value = 0,
            const InlineT inline_data = {}, const bool request_cqe = true) {
        EP_STATIC_ASSERT(!kIsRead or (!kWithNotify and !kInline));
        EP_STATIC_ASSERT(!kInline or (!kDoReduce and !kWithNotify));
        if constexpr (kInline) {
            EP_STATIC_ASSERT(sizeof(InlineT) == 4 or sizeof(InlineT) == 8);
            num_bytes = sizeof(InlineT);
        }
        EP_DEVICE_ASSERT(num_bytes <= UINT32_MAX);
        if constexpr (kDoReduce)
            EP_DEVICE_ASSERT(num_bytes % sizeof(float) == 0);
        const auto offset = reinterpret_cast<uintptr_t>(remote_sym_ptr) - reinterpret_cast<uintptr_t>(local_base);
        EP_DEVICE_ASSERT(offset <= peer.remote_buffer_size and num_bytes <= peer.remote_buffer_size - offset);
        wait_for_room<kNumTimeoutNs>();

        // 48-byte header and 16-byte SGE. Requested completions are ordered.
        EP_STATIC_ASSERT(sizeof(AscendC::HcommUrmaSqeCtx) == 48 and sizeof(AscendC::HcommUrmaSgeCtx) == 16);
        const uint64_t flags = (kStrongPlacementOrder ? 6U : 5U) | (1U << 3) | (request_cqe ? 1U << 5 : 0) |
            (kDoReduce ? 1U << 7 : 0) | (kInline ? 1U << 6 : 0);
        const auto opcode = kIsRead ? AscendC::HcommUrmaOpCode::READ :
            (kWithNotify ? AscendC::HcommUrmaOpCode::WRITE_WITH_NOTIFY : AscendC::HcommUrmaOpCode::WRITE);
        alignas(kNumWQEBBBytes) uint64_t sqe[kWithNotify ? 16 : 8]{};
        sqe[0] = (sq_head & (kSQDepth - 1)) | (flags << 16) | (1ULL << 28) | (1ULL << 29) |
            (static_cast<uint64_t>((sq_head & kSQDepth) == 0) << 31) | (static_cast<uint64_t>(opcode) << 40) |
            (kInline ? static_cast<uint64_t>(sizeof(InlineT)) << 54 : 0);
        sqe[1] = peer.tp_id | (kInline ? 0 : 1ULL << 24) | (static_cast<uint64_t>(peer.remote_token_id) << 32);
        sqe[2] = peer.remote_eid[0];
        sqe[3] = peer.remote_eid[1];
        sqe[4] = peer.remote_token_value | (kDoReduce ? (0x7ULL << 40) | (0xAULL << 44) : 0);
        sqe[5] = peer.remote_base_addr + offset;
        if constexpr (kWithNotify) {
            const auto notify_offset =
                reinterpret_cast<uintptr_t>(notify_sym_ptr) - reinterpret_cast<uintptr_t>(local_base);
            EP_DEVICE_ASSERT(notify_offset <= peer.remote_buffer_size and
                             sizeof(uint64_t) <= peer.remote_buffer_size - notify_offset);
            sqe[6] = peer.remote_token_id | (static_cast<uint64_t>(peer.remote_token_value) << 32);
            sqe[7] = peer.remote_base_addr + notify_offset;
            sqe[8] = notify_value;
        }
        constexpr int kSgeWord = kWithNotify ? 10 : 6;
        if constexpr (kInline) {
            std::memcpy(sqe + kSgeWord, &inline_data, sizeof(InlineT));
        } else {
            sqe[kSgeWord] = num_bytes;
            sqe[kSgeWord + 1] = reinterpret_cast<uintptr_t>(local_ptr);
        }

        constexpr uint32_t kNumWQEBBs = kWithNotify ? 2 : 1;
        for (uint32_t bb = 0; bb < kNumWQEBBs; ++ bb) {
            auto* dst = reinterpret_cast<volatile uint64_t*>(
                sq_base + ((sq_head + bb) & (kSQDepth - 1)) * kNumWQEBBBytes);
            for (int word = 1; word < 8; ++ word)
                dst[word] = sqe[bb * 8 + word];
            dst[0] = sqe[bb * 8];
        }
        sq_head += kNumWQEBBs;
        expected_tail += request_cqe;
        if constexpr (kDoCommit)
            ring_doorbell();
        return expected_tail;
    }

public:
    EP_INLINE HcommJetty(const void* jetty_ptrs, const int jetty_idx, void* error_status = nullptr):
        error_status(error_status) {
        const auto channel = load_channel(jetty_ptrs, jetty_idx);
        EP_DEVICE_ASSERT(channel->sqNum > 0 and channel->cqNum > 0);
        const auto sq = channel->sqContextAddr + AscendC::HCOMM_URMA_DEFAULT_QP_IDX;
        const auto cq = channel->cqContextAddr + AscendC::HCOMM_URMA_DEFAULT_QP_IDX;
        const auto& sq_info = sq->contextInfo.ubJfs;
        const auto& cq_info = cq->contextInfo.ubJfc;
        sq_base = reinterpret_cast<uint8_t*>(sq_info.sqVa);
        sq_head_ptr = reinterpret_cast<uint64_t*>(sq_info.headAddr);
        completion_tail_ptr = reinterpret_cast<uint32_t*>(sq_info.tailAddr);
        sq_doorbell = reinterpret_cast<uint32_t*>(sq_info.dbVa);
        cq_base = reinterpret_cast<uint8_t*>(cq_info.scqVa);
        cq_tail_ptr = reinterpret_cast<uint32_t*>(cq_info.tailAddr);
        cq_doorbell = reinterpret_cast<uint32_t*>(cq_info.dbVa);
        // Use the same fixed SQ depth and owner-bit convention as AICore HcommJetty.
        cq_depth = cq_info.cqDepth;
        num_cqe_bytes = cq_info.cqeSize;
        // Read fresh queue cursors
        memory::refresh_and_load_gm(
            [&] {
                memory::refresh_gm<false>(sq_head_ptr);
                memory::refresh_gm<false>(cq_tail_ptr);
            },
            [&] {
                const auto packed_head = *reinterpret_cast<const volatile uint64_t*>(sq_head_ptr);
                sq_head = committed_head = static_cast<uint32_t>(packed_head);
                expected_tail = static_cast<uint32_t>(packed_head >> 32);
                current_tail = *reinterpret_cast<const volatile uint32_t*>(cq_tail_ptr);
            });
        // At most four WQEBBs per CQE, including the NOPs used by align_sq().
        max_outstanding = math::min<uint32_t>(cq_depth - 1, kSQDepth / kSQEBBAlignment - 1);
    }

    EP_INLINE void ring_doorbell() {
        if (sq_head == committed_head)
            return;
        const auto num_pending = sq_head - committed_head;
        const auto sq_idx = committed_head & (kSQDepth - 1);
        const auto first = math::min<uint32_t>(num_pending, kSQDepth - sq_idx);
        *reinterpret_cast<volatile uint64_t*>(sq_head_ptr) = static_cast<uint64_t>(sq_head) |
                                                           (static_cast<uint64_t>(expected_tail) << 32);
        memory::publish_gm<false>(sq_base + sq_idx * kNumWQEBBBytes, first * kNumWQEBBBytes);
        if (first < num_pending)
            memory::publish_gm<false>(sq_base, (num_pending - first) * kNumWQEBBBytes);
        memory::publish_gm<false>(sq_head_ptr);
        memory::fence();
        *reinterpret_cast<volatile uint32_t*>(sq_doorbell) = sq_head;
        memory::fence();
        committed_head = sq_head;
    }

    template <int64_t kNumTimeoutNs, bool kDoReduce = false, bool kDoCommit = true, bool kStrongPlacementOrder = false>
    EP_INLINE uint32_t put(const HcommPeer& peer, void* local_base, void* dst_sym_ptr, void* src_ptr,
                          const uint64_t num_bytes) {
        return post<kNumTimeoutNs, false, kDoReduce, false, kDoCommit, kStrongPlacementOrder>(
            peer, local_base, dst_sym_ptr, src_ptr, num_bytes);
    }

    template <int64_t kNumTimeoutNs, bool kDoReduce = false, bool kDoCommit = true, bool kStrongPlacementOrder = false>
    EP_INLINE uint32_t get(const HcommPeer& peer, void* local_base, void* dst_ptr, void* src_sym_ptr,
                          const uint64_t num_bytes) {
        return post<kNumTimeoutNs, true, kDoReduce, false, kDoCommit, kStrongPlacementOrder>(
            peer, local_base, src_sym_ptr, dst_ptr, num_bytes);
    }

    template <int64_t kNumTimeoutNs, bool kDoCommit = true, bool kStrongPlacementOrder = false>
    EP_INLINE uint32_t put_with_notify(const HcommPeer& peer, void* local_base, void* dst_sym_ptr, void* src_ptr,
                                      const uint64_t num_bytes, void* notify_sym_ptr, const uint64_t notify_value) {
        return post<kNumTimeoutNs, false, false, true, kDoCommit, kStrongPlacementOrder>(
            peer, local_base, dst_sym_ptr, src_ptr, num_bytes, notify_sym_ptr, notify_value);
    }

    // Without a CQE, the caller must bound outstanding SQEs and establish completion through its protocol.
    template <int64_t kNumTimeoutNs, bool kDoCommit = true, bool kStrongPlacementOrder = true, typename dtype_t>
    EP_INLINE uint32_t put_value(const HcommPeer& peer, void* local_base, void* dst_sym_ptr, const dtype_t value,
                                 const bool request_cqe = true) {
        return post<kNumTimeoutNs, false, false, false, kDoCommit, kStrongPlacementOrder, true, dtype_t>(
            peer, local_base, dst_sym_ptr, nullptr, sizeof(value), nullptr, 0, value, request_cqe);
    }

    EP_INLINE uint32_t get_expected_cq_tail() const { return expected_tail; }
    EP_INLINE uint32_t get_current_cq_tail() const { return current_tail; }

    // Consume only the ready CQEs. Return the exclusive completion tail.
    EP_INLINE uint32_t try_poll_cq(const uint32_t target) {
        const auto initial_tail = current_tail;
        while (static_cast<int32_t>(target - current_tail) > 0) {
            const auto cqe = reinterpret_cast<const uint32_t*>(
                cq_base + static_cast<uint64_t>(current_tail & (cq_depth - 1)) * num_cqe_bytes);
            const auto header = memory::refresh_and_load_gm(cqe);
            if (((header >> 2) & 1) == ((current_tail / cq_depth) & 1))
                break;
            if (header >> 16) {
                record_error(error_status, layout::kCQEError);
                throw EPExceptionWithLineInfo("URMA CQE", "tail=" + std::to_string(current_tail) +
                    ", status=" + std::to_string(header >> 24) +
                    ", substatus=" + std::to_string((header >> 16) & 255));
            }
            ++ current_tail;
        }
        if (current_tail != initial_tail) {
            // Batch local GM cursors and the CQ software doorbell between ordering fences.
            memory::store_and_publish_gm(
                [&] {
                    *reinterpret_cast<volatile uint32_t*>(cq_tail_ptr) = current_tail;
                    *reinterpret_cast<volatile uint32_t*>(cq_doorbell) = current_tail & 0xFFFFFFU;
                    *reinterpret_cast<volatile uint32_t*>(completion_tail_ptr) = current_tail;
                },
                [&] {
                    memory::publish_gm<false>(cq_tail_ptr);
                    memory::publish_gm<false>(cq_doorbell);
                    memory::publish_gm<false>(completion_tail_ptr);
                });
        }
        return current_tail;
    }

    template <int64_t kNumTimeoutNs>
    EP_INLINE void poll_cq(const uint32_t target) {
        ring_doorbell();
        if (static_cast<int32_t>(target - current_tail) <= 0)
            return;
        memory::timeout_while<kNumTimeoutNs>([&](const bool timeout) {
            if (static_cast<int32_t>(target - try_poll_cq(target)) <= 0)
                return true;
            if (timeout) {
                record_error(error_status, layout::kCQEPollTimeout);
                throw EPExceptionWithLineInfo("URMA CQ timeout", "current tail=" + std::to_string(current_tail) +
                    ", expected tail=" + std::to_string(target));
            }
            return false;
        });
    }

    // Preserve the four-WQEBB boundary before handing this queue to an AICore kernel.
    template <int64_t kNumTimeoutNs>
    EP_INLINE void align_sq() {
        const auto num_padding = (-sq_head) & (kSQEBBAlignment - 1);
        if (num_padding == 0)
            return;
        wait_for_room<kNumTimeoutNs>();
        for (uint32_t i = 0; i < num_padding; ++ i) {
            const auto idx = sq_head + i;
            const auto owner = static_cast<uint64_t>((idx & kSQDepth) == 0) << 31;
            const auto flags = i + 1 == num_padding ? (2ULL << 16) | (1ULL << 21) : 0;
            auto* dst = reinterpret_cast<uint64_t*>(sq_base + (idx & (kSQDepth - 1)) * kNumWQEBBBytes);
            *reinterpret_cast<volatile uint64_t*>(dst) = kNopSQEHeaderTemplate | flags | owner |
                (idx & (kSQDepth - 1));
        }
        sq_head += num_padding;
        ++ expected_tail;
        ring_doorbell();
    }

    template <int64_t kNumTimeoutNs>
    EP_INLINE void drain() { poll_cq<kNumTimeoutNs>(expected_tail); }
};

}  // namespace aicpu
#endif

}  // namespace deep_ep::handle
