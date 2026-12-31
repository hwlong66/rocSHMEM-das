// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "queue_pair_shca.hpp"
#include "log.hpp"
#include "util.hpp"
#include "containers/free_list_impl.hpp"
#include "segment_builder_shca.hpp"

namespace rocshmem {

__device__ void QueuePairSHCA::check_cqe_error(const volatile shca_cqe64 *cqe, uint8_t opcode, uint64_t cq_index) {
  if (opcode == SHCA_CQE_REQ_ERR || opcode == SHCA_CQE_RESP_ERR || opcode == SHCA_CQE_SIG_ERR) {
    LOGD_ERROR_ABORT("SHCA CQE error qp=%u cq=%llu opcode=%u syndrome=%u wqe=%u sop_qpn=%x",
                    qp_num, (unsigned long long)cq_index, (unsigned)opcode,
                    (unsigned)cqe->syndrome, (unsigned)cqe->wqe_counter, (unsigned)cqe->sop_qpn);
  }
}

__device__ void QueuePairSHCA::write_doorbell(uint64_t db_val,
                                               uint64_t my_sq_counter, bool flush_hdp) {
  if (flush_hdp && hdp_register() != nullptr) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(hdp_register()), (uint32_t)0x1, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
  }

  *dbrec = (uint32_t)my_sq_counter;
  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  // QPs on the same NIC can share the MMIO doorbell. One wave store to
  // the same address from multiple lanes can lose a doorbell write.
  auto lanes = __ballot(true);
  while (lanes) {
    if (static_cast<int>(__lane_id()) == __ffsll(lanes) - 1) {
      __hip_atomic_store(db.ptr, db_val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    lanes &= lanes - 1;
  }

  if (fwb_bufsize > 0) {
      uint64_t db_uint = __hip_atomic_load(&db.uint, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      db_uint ^= 0x100;
      __hip_atomic_store(&db.uint, db_uint, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

__device__ void QueuePairSHCA::quiet_internal() {
  // CQ reservations, ballots, and the per-wave scratch entry must all
  // refer to one QP, even when a wave has several active PE groups.
  const auto qp = reinterpret_cast<uintptr_t>(this);
  auto lanes = __ballot(true);
  while (lanes) {
    const auto leader = __ffsll(lanes) - 1;
    const auto leader_qp = __shfl(qp, leader);
    const auto group = __ballot(qp == leader_qp);
    if (qp == leader_qp) {
      quiet_wave();
    }
    lanes &= ~group;
  }
}

__device__ void QueuePairSHCA::quiet_wave() {
  constexpr size_t BROADCAST_SIZE = 1024 / WF_SIZE;
  __shared__ uint64_t wqe_broadcast[BROADCAST_SIZE];
  uint8_t wavefront_id = get_flat_block_id() / WF_SIZE;
  wqe_broadcast[wavefront_id] = 0;

  uint64_t activemask = get_active_lane_mask();
  uint8_t num_active_lanes = get_active_lane_count(activemask);
  uint8_t my_logical_lane_id = get_active_lane_num(activemask);
  bool is_leader{my_logical_lane_id == 0};
  const uint64_t leader_phys_lane_id = get_first_active_lane_id(activemask);

  while (true) {
    bool done{false};
    uint64_t quiet_amount{0};
    uint64_t wave_cq_consumer{0};
    while (!done) {
      uint64_t active = __hip_atomic_load(&quiet_active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      uint64_t posted = __hip_atomic_load(&quiet_posted, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      uint64_t completed = __hip_atomic_load(&quiet_completed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (!(posted - completed)) {
        return;
      }
      int64_t quiet_val = posted - active;
      if (quiet_val <= 0) {
        continue;
      }
      quiet_amount = min(num_active_lanes, quiet_val);
      if (is_leader) {
        done = __hip_atomic_compare_exchange_strong(&quiet_active, &active, active + quiet_amount, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (done) {
          wave_cq_consumer = active;
        }
      }
      done = __shfl(done, leader_phys_lane_id);
    }
    wave_cq_consumer = __shfl(wave_cq_consumer, leader_phys_lane_id);
    uint64_t my_cq_consumer = wave_cq_consumer + my_logical_lane_id;
    uint64_t my_cq_index = my_cq_consumer % cq_cnt;

    if (my_logical_lane_id < quiet_amount) {
      volatile shca_cqe64 *cqe_entry = &cq_buf[my_cq_index];
      uint16_t wqe_counter{0};
      uint8_t own_se_op{0};
      uint8_t owner_bit = (my_cq_consumer >> cq_log_cnt) & 1;
      bool vote_failed{true};

      while (vote_failed) {
        own_se_op = *((volatile uint8_t*)&cqe_entry->own_se_op);
        bool my_ownership_vote = (own_se_op & 1) != owner_bit;
        bool my_opcode_vote = (own_se_op >> 4) != SHCA_CQE_INVALID;
        uint64_t votes = __ballot(my_ownership_vote && my_opcode_vote);
        vote_failed = __popcll(votes) < quiet_amount;
        if (!vote_failed) {
          check_cqe_error(cqe_entry, own_se_op >> 4, my_cq_consumer);
          wqe_counter = *((volatile uint16_t*)&cqe_entry->wqe_counter);
        }
      }

      uint64_t wqe_id = outstanding_wqes[wqe_counter];
      __hip_atomic_fetch_max(&wqe_broadcast[wavefront_id], wqe_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      uint8_t shca_invld_bits = SHCA_CQE_INVALID << 4 | owner_bit;
      *((volatile uint8_t*)&cqe_entry->own_se_op) = shca_invld_bits;
      __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }
    if (is_leader) {
      uint64_t completed {0};
      do {
        completed = __hip_atomic_load(&quiet_completed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      } while (completed != wave_cq_consumer);

      *cq_dbrec = wave_cq_consumer + quiet_amount;
      __atomic_signal_fence(__ATOMIC_SEQ_CST);

      uint64_t sunk_wqe_id = wqe_broadcast[wavefront_id];
      __hip_atomic_fetch_max(&sq_sunk, sunk_wqe_id + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_fetch_add((uint64_t*)&quiet_completed, quiet_amount, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

__device__ void QueuePairSHCA::wait_for_free_sq_slots(
    uint64_t wave_sq_counter, uint8_t num_active_lanes) {
  while (true) {
    uint64_t db_touched = __hip_atomic_load(&sq_db_touched,
                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    uint64_t sunk       = __hip_atomic_load(&sq_sunk,
                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    int64_t num_active_sq_entries =
        static_cast<int64_t>(db_touched) -
        static_cast<int64_t>(sunk);

    if (num_active_sq_entries < 0) {
      continue;
    }

    uint64_t num_free_entries =
        min(sq_wqe_cnt, cq_cnt) -
        static_cast<uint64_t>(num_active_sq_entries);

    uint64_t num_entries_until_wave_last_entry =
        wave_sq_counter + num_active_lanes - db_touched;

    if (num_free_entries >= num_entries_until_wave_last_entry) {
      break;
    }

    quiet_internal();
  }
}

__device__ void QueuePairSHCA::build_rma_wqe(
    uint64_t my_sq_counter, uint64_t my_sq_index, uintptr_t laddr,
    uint32_t local_key, uintptr_t raddr, uint32_t remote_key,
    int32_t size, uint8_t opcode) {
  outstanding_wqes[my_sq_counter % SHCA_OUTSTANDING_TABLE_SIZE] = my_sq_counter;

  SegmentBuilder_SHCA seg_build(my_sq_index, sq_buf);

  const bool inlined = opcode == static_cast<uint8_t>(OpCode::RDMA_WRITE) &&
                       can_inline<OpCode::RDMA_WRITE>(size);
  // Inline payloads above 12 bytes extend into the fourth segment.
  const uint8_t ds = inlined && size + sizeof(shca_wqe_inline_data_seg) > 16 ? 4 : 3;
  seg_build.update_ctrl_seg(my_sq_counter, opcode, 0, qp_num,
                            SHCA_WQE_CTRL_CQ_ALWAYS, ds, 0, 0);
  seg_build.update_raddr_seg(raddr, remote_key);

  if (inlined) {
    seg_build.update_inl_data_seg(reinterpret_cast<const void*>(laddr), size);
  } else {
    seg_build.update_data_seg(laddr, size, local_key);
  }
}

__device__ void QueuePairSHCA::wait_for_db_touched_eq(
    uint64_t target_sq_counter) {
  uint64_t db_touched {0};
  do {
    db_touched = __hip_atomic_load(&sq_db_touched,
                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  } while (db_touched != target_sq_counter);
}

__device__ void QueuePairSHCA::ring_doorbell(
    uint64_t wave_sq_counter, uint8_t num_wqes, bool flush_hdp) {
  wait_for_db_touched_eq(wave_sq_counter);
  const uint64_t end = wave_sq_counter + num_wqes;
  const uint64_t index = (end - 1) % sq_wqe_cnt;
  write_doorbell(sq_buf[index * (64 / sizeof(uint64_t))], end, flush_hdp);

  // Only regular WQEs request CQEs. DP calls write_doorbell directly.
  __hip_atomic_fetch_add(&quiet_posted, static_cast<uint64_t>(num_wqes),
                         __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&sq_db_touched, end, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ void QueuePairSHCA::post_wqe_rma(int32_t size, uintptr_t raddr,
    uint32_t remote_key, uintptr_t laddr, uint32_t local_key,
    uint8_t opcode, const ActiveWFInfo &wf_info) {
  uint8_t num_active_lanes = wf_info.num_pe_group_lanes;
  uint8_t my_logical_lane_id = wf_info.pe_group_logical_lane_id;
  bool is_leader = wf_info.is_pe_group_first;
  uint64_t leader_phys_lane_id = wf_info.pe_group_first_phys_lane_id;

  uint8_t  num_wqes        = num_active_lanes;
  uint64_t wave_sq_counter = 0;
  uint64_t my_sq_counter   = 0;
  uint64_t my_sq_index     = 0;

  // 1. Leader allocates SQ entries for the whole wave
  if (is_leader) {
    wave_sq_counter = __hip_atomic_fetch_add((uint64_t*)&sq_posted, num_wqes,
                      __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
  }
  wave_sq_counter = __shfl(wave_sq_counter, leader_phys_lane_id);
  my_sq_counter   = wave_sq_counter + my_logical_lane_id;
  my_sq_index     = my_sq_counter % sq_wqe_cnt;

  // 2. Wait for SQ space for the whole wave
  wait_for_free_sq_slots(wave_sq_counter, num_active_lanes);

  // 3. Build the WQE for this lane
  build_rma_wqe(my_sq_counter, my_sq_index, laddr, local_key,
                     raddr, remote_key, size, opcode);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  // 4. Leader publishes or defers the wave
  if (is_leader) {
    ring_doorbell(wave_sq_counter, num_wqes);
  }
}

__device__ __forceinline__ uint64_t*
QueuePairSHCA::allocate_wave_fetching_atomic_buffer(
    uint64_t wave_sq_counter, bool is_leader,
    uint64_t leader_phys_lane_id) {
  uint64_t* wave_fetch_atomic{nullptr};
  if (is_leader) {
    wait_for_db_touched_eq(wave_sq_counter);

    auto res = fetching_atomic_freelist->pop_front();
    while (!res.success) {
      res = fetching_atomic_freelist->pop_front();
    }
    wave_fetch_atomic = res.value;
  }
  wave_fetch_atomic = (uint64_t*)__shfl((uint64_t)wave_fetch_atomic,
                        leader_phys_lane_id);
  return wave_fetch_atomic;
}

__device__ void QueuePairSHCA::build_amo_wqe(
    uint64_t my_sq_counter, uint64_t my_sq_index, uintptr_t raddr,
    uint32_t remote_key, uint8_t opcode, int64_t atomic_data,
    int64_t atomic_cmp, bool fetching,
    uint64_t *wave_fetch_atomic) {
  outstanding_wqes[my_sq_counter % SHCA_OUTSTANDING_TABLE_SIZE] = my_sq_counter;

  SegmentBuilder_SHCA seg_build(my_sq_index, sq_buf);
  seg_build.update_ctrl_seg(my_sq_counter, opcode, 0, qp_num,
                            SHCA_WQE_CTRL_CQ_ALWAYS, 4, 0, 0);
  seg_build.update_raddr_seg(raddr, remote_key);
  seg_build.update_atomic_seg(atomic_data, atomic_cmp);

  if (fetching) {
    seg_build.update_data_seg(reinterpret_cast<uintptr_t>(wave_fetch_atomic), 8, fetching_atomic_lkey);
  } else {
    seg_build.update_data_seg(reinterpret_cast<uintptr_t>(nonfetching_atomic), 8, nonfetching_atomic_lkey);
  }
}

__device__ uint64_t QueuePairSHCA::post_wqe_amo(
    uintptr_t raddr, uint32_t remote_key, uint8_t opcode,
    int64_t atomic_data, int64_t atomic_cmp, const ActiveWFInfo &wf_info,
    bool fetching, bool fence) {
  uint8_t num_active_lanes = wf_info.num_pe_group_lanes;
  uint8_t my_logical_lane_id = wf_info.pe_group_logical_lane_id;
  bool is_leader = wf_info.is_pe_group_first;
  uint64_t leader_phys_lane_id = wf_info.pe_group_first_phys_lane_id;

  uint8_t  num_wqes        = num_active_lanes;
  uint64_t wave_sq_counter = 0;
  uint64_t my_sq_counter   = 0;
  uint64_t my_sq_index     = 0;

  // 1. Leader allocates SQ entries for the whole wave
  if (is_leader) {
    wave_sq_counter = __hip_atomic_fetch_add((uint64_t*)&sq_posted, num_wqes,
                      __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  wave_sq_counter = __shfl(wave_sq_counter, leader_phys_lane_id);
  my_sq_counter   = wave_sq_counter + my_logical_lane_id;
  my_sq_index     = my_sq_counter % sq_wqe_cnt;

  // 2. Wait for SQ space for the whole wave
  wait_for_free_sq_slots(wave_sq_counter, num_active_lanes);

  uint64_t* wave_fetch_atomic{nullptr};
  if (fetching) {
    wave_fetch_atomic = allocate_wave_fetching_atomic_buffer(
        wave_sq_counter,
        is_leader,
        leader_phys_lane_id);
  }

  // 3. Build the WQE for this lane
  build_amo_wqe(my_sq_counter, my_sq_index, raddr, remote_key, opcode,
                     atomic_data, atomic_cmp, fetching,
                     fetching ? wave_fetch_atomic + my_logical_lane_id : nullptr);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  // 4. Leader rings doorbell for the wave
  if (is_leader) {
    ring_doorbell(wave_sq_counter, num_wqes, /*flush_hdp=*/false);
  }

  // 5. Fetch result if requested
  uint64_t ret{0};
  if (fetching) {
    quiet_internal();
    ret = wave_fetch_atomic[my_logical_lane_id];

    __atomic_signal_fence(__ATOMIC_SEQ_CST);

    if (is_leader) {
      fetching_atomic_freelist->push_back(wave_fetch_atomic);
    }
  }
  return ret;
}

__device__ void QueuePairSHCA::post_wqe_rma_single(
    int32_t length, uintptr_t laddr, uint32_t local_key,
    uintptr_t raddr, uint32_t remote_key, uint8_t opcode) {
  uint64_t sq_counter = __hip_atomic_fetch_add(&sq_posted, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  wait_for_free_sq_slots(sq_counter, 1);
  uint64_t sq_index = sq_counter % sq_wqe_cnt;
  build_rma_wqe(sq_counter, sq_index, laddr, local_key,
                     raddr, remote_key, length, opcode);
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  ring_doorbell(sq_counter, 1);
}

__device__ uint64_t QueuePairSHCA::post_wqe_amo_single(
    uintptr_t raddr, uint32_t remote_key, uint8_t opcode,
    int64_t atomic_data, int64_t atomic_cmp, bool fetching, bool fence) {
  (void)fence;
  uint64_t sq_counter = __hip_atomic_fetch_add(&sq_posted, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  wait_for_free_sq_slots(sq_counter, 1);
  uint64_t sq_index = sq_counter % sq_wqe_cnt;
  uint64_t *atomic_addr = nonfetching_atomic;
  if (fetching) {
    // Reserve fetch buffers in SQ order, as in the wave path.
    wait_for_db_touched_eq(sq_counter);
    auto res = fetching_atomic_freelist->pop_front();
    while (!res.success) res = fetching_atomic_freelist->pop_front();
    atomic_addr = res.value;
  }

  build_amo_wqe(sq_counter, sq_index, raddr, remote_key, opcode,
                     atomic_data, atomic_cmp, fetching, atomic_addr);
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  ring_doorbell(sq_counter, static_cast<uint8_t>(1), /*flush_hdp=*/false);

  uint64_t result = 0;
  if (fetching) {
    quiet_internal();
    result = *atomic_addr;
    fetching_atomic_freelist->push_back(atomic_addr);
  }
  return result;
}

__device__ bool QueuePairSHCA::poll_cq_once(uint64_t target) {
  // Already reclaimed (including target zero). The slot may have been reused.
  if (__hip_atomic_load(&quiet_completed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >= target) {
    return true;
  }

  // Regular WQEs request one ordered CQE each. Observe the last one in the
  // snapshot without consuming it, so lanes sharing this QP can poll independently.
  const uint64_t index = target - 1;
  const volatile shca_cqe64 *cqe = &cq_buf[index % cq_cnt];
  const uint8_t status = cqe->own_se_op;
  const uint8_t owner = (index >> cq_log_cnt) & 1;
  if ((status & 1) == owner || (status >> 4) == SHCA_CQE_INVALID) return false;

  check_cqe_error(cqe, status >> 4, index);
  return true;
}

__device__ void QueuePairSHCA::quiet_single() {
  quiet_internal();
}

}  // namespace rocshmem
