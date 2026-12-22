// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "queue_pair_shca.hpp"
#include "segment_builder_shca.hpp"

namespace rocshmem {

__device__ void QueuePairSHCA::post_wqe_rma_dp_single_lane(int32_t size, uintptr_t laddr, uintptr_t raddr, uint8_t opcode) {
  uint64_t my_sq_counter = __hip_atomic_fetch_add(&sq_posted, 1, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
  uint64_t my_sq_index = my_sq_counter & (sq_wqe_cnt - 1);

  SegmentBuilder_SHCA seg_build(my_sq_index, sq_buf);
  seg_build.update_ctrl_seg(my_sq_counter, opcode, 0, qp_num, 0, 3, 0, 0);
  seg_build.update_raddr_seg(raddr, heap.rkey);
  seg_build.update_data_seg(laddr, size, heap.lkey);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  wait_for_db_touched_eq(my_sq_counter);

  uint8_t *base_ptr = reinterpret_cast<uint8_t*>(sq_buf);
  uint64_t* ctrl_wqe_8B_for_db = reinterpret_cast<uint64_t*>(&base_ptr[64 * my_sq_index]);
  write_doorbell(*ctrl_wqe_8B_for_db, my_sq_counter + 1);

  __hip_atomic_store(&sq_db_touched, my_sq_counter + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ void QueuePairSHCA::post_wqe_amo_dp_single_lane(int32_t size, uintptr_t raddr, uint8_t opcode,
                                                            int64_t atomic_data, int64_t atomic_cmp, bool fetching) {
  uint64_t my_sq_counter = __hip_atomic_fetch_add((uint64_t*)&sq_posted, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  uint64_t my_sq_index = my_sq_counter & (sq_wqe_cnt - 1);

  SegmentBuilder_SHCA seg_build(my_sq_index, sq_buf);
  seg_build.update_ctrl_seg(my_sq_counter, opcode, 0, qp_num, 0, 4, 0, 0);
  seg_build.update_raddr_seg(raddr, heap.rkey);
  seg_build.update_atomic_seg(atomic_data, atomic_cmp);
  seg_build.update_data_seg(reinterpret_cast<uintptr_t>(nonfetching_atomic), 8, nonfetching_atomic_lkey);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  wait_for_db_touched_eq(my_sq_counter);

  uint8_t *base_ptr = reinterpret_cast<uint8_t*>(sq_buf);
  uint64_t* ctrl_wqe_8B_for_db = reinterpret_cast<uint64_t*>(&base_ptr[64 * my_sq_index]);
  write_doorbell(*ctrl_wqe_8B_for_db, my_sq_counter + 1, /*flush_hdp=*/false);

  __hip_atomic_store(&sq_db_touched, my_sq_counter + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// DP WQEs are unsignaled. Reap only CQEs already available on this QP.
__device__ void QueuePairSHCA::quiet_dp_single_lane() {
  const uint64_t posted = __hip_atomic_load(&quiet_posted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  const uint64_t first = __hip_atomic_load(&quiet_completed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  if (first >= posted ||
      __hip_atomic_load(&quiet_active, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != first) {
    return;
  }

  uint64_t end = first;
  for (; end < posted; ++end) {
    const volatile shca_cqe64 *cqe = &cq_buf[end % cq_cnt];
    const uint8_t status = cqe->own_se_op;
    const uint8_t owner = (end >> cq_log_cnt) & 1;
    if ((status & 1) == owner || (status >> 4) == SHCA_CQE_INVALID) break;
  }

  // A concurrent poller may have claimed this range while we checked readiness.
  uint64_t expected = first;
  if (end == first || !__hip_atomic_compare_exchange_strong(
          &quiet_active, &expected, end, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
          __HIP_MEMORY_SCOPE_AGENT)) {
    return;
  }

  uint64_t sunk = 0;
  for (uint64_t i = first; i < end; ++i) {
    volatile shca_cqe64 *cqe = &cq_buf[i % cq_cnt];
    check_cqe_error(cqe, cqe->own_se_op >> 4, i);
    const uint16_t counter = cqe->wqe_counter;
    const uint64_t next = outstanding_wqes[counter] + 1;
    if (next > sunk) sunk = next;
    const uint8_t owner = (i >> cq_log_cnt) & 1;
    cqe->own_se_op = static_cast<uint8_t>((SHCA_CQE_INVALID << 4) | owner);
  }
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  *cq_dbrec = static_cast<uint32_t>(end);
  __hip_atomic_fetch_max(&sq_sunk, sunk, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&quiet_completed, end, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

}  // namespace rocshmem
