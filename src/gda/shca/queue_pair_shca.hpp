// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "gda/shca/provider_gda_shca.hpp"
#include "gda/queue_pair/queue_pair_device.hpp"

namespace rocshmem {

class QueuePairSHCA;

template <> struct QueuePairTraits<QueuePairSHCA> {
  enum class OpCode : uint8_t {
    RDMA_WRITE = IBV_WR_RDMA_WRITE,
    RDMA_READ = IBV_WR_RDMA_READ,
    ATOMIC_CS = IBV_WR_ATOMIC_CMP_AND_SWP,
    ATOMIC_FA = IBV_WR_ATOMIC_FETCH_AND_ADD,
  };
  static constexpr endian::Order Endianness = endian::Order::Native;
  // A 64-byte WQE has two 16-byte segments left after control and raddr.
  static constexpr size_t InlineMax = 32 - sizeof(shca_wqe_inline_data_seg);
  static_assert(InlineMax == 28);
  static constexpr size_t InlineThreshold = 8;
};

class QueuePairSHCA : public QueuePairDevice<QueuePairSHCA> {
 public:
  using QueuePairDevice::QueuePairDevice;

  // SHCA rings immediately even when the caller requests batching.
  template <OpCode Op, typename... Options>
  __device__ void post_wqe_rma(uintptr_t laddr, uint32_t lkey, uintptr_t raddr,
      uint32_t rkey, size_t size, const ActiveWFInfo& wf, PostOpt<Options...> = {}) {
    post_wqe_rma(size, raddr, rkey, laddr, lkey, static_cast<uint8_t>(Op),
                      wf);
  }

  template <OpCode Op, typename... Options>
  __device__ void post_wqe_rma_single(uintptr_t laddr, uint32_t lkey,
      uintptr_t raddr, uint32_t rkey, size_t size, PostOpt<Options...> = {}) {
    post_wqe_rma_single(size, laddr, lkey, raddr, rkey,
                             static_cast<uint8_t>(Op));
  }

  template <OpCode Op, AMOFetchType Fetch, typename... Options>
  __device__ amo_ret_t<Fetch> post_wqe_amo(uintptr_t raddr, uint32_t rkey,
      uint64_t data, uint64_t cmp, const ActiveWFInfo& wf, PostOpt<Options...> = {}) {
    static_assert(Fetch != AMOFetchType::NonBlocking);
    constexpr bool fetch = Fetch == AMOFetchType::Blocking;
    auto result = post_wqe_amo(raddr, rkey, static_cast<uint8_t>(Op),
        data, cmp, wf, fetch, false);
    if constexpr (fetch) return result;
  }

  template <OpCode Op, AMOFetchType Fetch, typename... Options>
  __device__ amo_ret_t<Fetch> post_wqe_amo_single(uintptr_t raddr, uint32_t rkey,
      uint64_t data, uint64_t cmp, PostOpt<Options...> = {}) {
    static_assert(Fetch != AMOFetchType::NonBlocking);
    constexpr bool fetch = Fetch == AMOFetchType::Blocking;
    auto result = post_wqe_amo_single(raddr, rkey, static_cast<uint8_t>(Op),
        data, cmp, fetch, false);
    if constexpr (fetch) return result;
  }

  __device__ void quiet_single();

  __device__ __forceinline__ uint64_t cq_target() {
    return __hip_atomic_load(&quiet_posted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  }

  __device__ bool poll_cq_once(uint64_t target);

  __device__ void quiet_dp_single_lane();
  __device__ void post_wqe_rma_dp_single_lane(int32_t size, uintptr_t laddr,
      uintptr_t raddr, uint8_t opcode);
  __device__ void post_wqe_amo_dp_single_lane(int32_t size, uintptr_t raddr,
      uint8_t opcode, int64_t data, int64_t cmp, bool fetch);

 private:
  friend class GDABackend;
  static constexpr uint32_t SHCA_OUTSTANDING_TABLE_SIZE = 1u << 16;
  shca_cqe64 *cq_buf{nullptr};
  volatile uint32_t *cq_dbrec{nullptr};
  uint32_t cq_cnt{0};
  uint32_t cq_log_cnt{0};
  volatile uint32_t *dbrec{nullptr};
  uint64_t *sq_buf{nullptr};
  uint16_t sq_wqe_cnt{0};
  uint64_t sq_posted{0};
  // Next SQ ticket allowed to publish, including deferred reservations.
  uint64_t sq_db_touched{0};
  uint64_t sq_sunk{0};
  uint64_t quiet_active{0};  // Next CQE to reserve for wave or DP polling.
  uint64_t quiet_posted{0};
  uint64_t quiet_completed{0};
  uint64_t outstanding_wqes[SHCA_OUTSTANDING_TABLE_SIZE]{0};
  shca_db_reg_t db;
  uint32_t fwb_bufsize{0};

  __device__ void check_cqe_error(const volatile shca_cqe64 *cqe, uint8_t opcode, uint64_t cq_index);
  __device__ void write_doorbell(uint64_t db_val,
                                      uint64_t my_sq_counter, bool flush_hdp = true);
  __device__ void quiet_internal();
  __device__ void quiet_wave();
  __device__ void wait_for_free_sq_slots(
    uint64_t wave_sq_counter, uint8_t num_active_lanes);
  __device__ void build_rma_wqe(
    uint64_t my_sq_counter, uint64_t my_sq_index, uintptr_t laddr,
    uint32_t local_key, uintptr_t raddr, uint32_t remote_key,
    int32_t size, uint8_t opcode);
  __device__ void wait_for_db_touched_eq(
    uint64_t target_sq_counter);
  __device__ void ring_doorbell(
    uint64_t wave_sq_counter, uint8_t num_wqes, bool flush_hdp = true);
  __device__ void post_wqe_rma(int32_t size, uintptr_t raddr,
    uint32_t remote_key, uintptr_t laddr, uint32_t local_key,
    uint8_t opcode, const ActiveWFInfo &wf_info);
  __device__ uint64_t*
      allocate_wave_fetching_atomic_buffer(
    uint64_t wave_sq_counter, bool is_leader,
    uint64_t leader_phys_lane_id);
  __device__ void build_amo_wqe(
    uint64_t my_sq_counter, uint64_t my_sq_index, uintptr_t raddr,
    uint32_t remote_key, uint8_t opcode, int64_t atomic_data,
    int64_t atomic_cmp, bool fetching,
    uint64_t *wave_fetch_atomic);
  __device__ uint64_t post_wqe_amo(
    uintptr_t raddr, uint32_t remote_key, uint8_t opcode,
    int64_t atomic_data, int64_t atomic_cmp, const ActiveWFInfo &wf_info,
    bool fetching, bool fence);
  __device__ void post_wqe_rma_single(
    int32_t length, uintptr_t laddr, uint32_t local_key,
    uintptr_t raddr, uint32_t remote_key, uint8_t opcode);
  __device__ uint64_t post_wqe_amo_single(
    uintptr_t raddr, uint32_t remote_key, uint8_t opcode,
    int64_t atomic_data, int64_t atomic_cmp, bool fetching, bool fence);
};

}  // namespace rocshmem
