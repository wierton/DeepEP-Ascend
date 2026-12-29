#pragma once

#include <kernel_operator.h>
#include <comm_api/aicore/asccomm_work_queue/asccomm_work_queue.h>

namespace deep_ep::comm {

// Hardware NOPs can stall the SQ. A non-inline WRITE with zero SGEs occupies
// the same single WQEBB. CANN 9.3.0-beta.3 rejects zero SGEs in SQ-indexed write_nbi.
template <auto const& config>
__aicore__ inline void pad_sq(__ubuf__ const asc::urma_jetty<>::work_queue& sq,
                              uint32_t pi, __ubuf__ const asc::urma_jetty<>::peer_info::peer_entity* peer) {
    constexpr uint64_t header = (static_cast<uint64_t>(asc::asccomm_urma_op_code::WRITE) << 40U) |
                                (1ULL << 28U) | (1ULL << 29U) | (static_cast<uint64_t>(config.odr) << 16U) |
                                (static_cast<uint64_t>(config.cqe) << 21U);
    const uint32_t slot = pi & (sq.sq_depth - 1U);
    auto* dst = reinterpret_cast<__gm__ uint64_t*>(sq.sq_base_addr + static_cast<uint64_t>(slot) * sq.num_wqebb_bytes);
    // Keep the peer route and token. Clear the SGE count and UDF even on a reused slot.
    AscendC::WriteGmByPassDCache(dst + 1, static_cast<uint64_t>(peer->tp_id_num_sges_remote_token_id & 0x000FFFFF00FFFFFFULL));
    AscendC::WriteGmByPassDCache(dst + 2, peer->remote_eid[0]);
    AscendC::WriteGmByPassDCache(dst + 3, peer->remote_eid[1]);
    AscendC::WriteGmByPassDCache(dst + 4, static_cast<uint64_t>(peer->remote_token_value_udf & 0xFFFFFFFFULL));
    AscendC::WriteGmByPassDCache(dst + 5, peer->remote_base_addr);
    AscendC::WriteGmByPassDCache(dst, static_cast<uint64_t>(header | (pi & 0xFFFFU)));
}

}  // namespace deep_ep::comm
