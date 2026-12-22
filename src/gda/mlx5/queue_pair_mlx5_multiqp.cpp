// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "gda/mlx5/queue_pair_mlx5.hpp"
#include "util.hpp"
#include "containers/free_list_impl.hpp"
#include "gda/endian.hpp"

namespace rocshmem {

__device__ void QueuePairMLX5::post_wqe_rma_dp_single_lane(int32_t size, uintptr_t laddr, uintptr_t raddr, uint8_t opcode) {
  // get SQ lock
  acquire_lock(&sq.lock);

  // wqe_idx is the logical WQE id that wraps at 0xFFFF, sq_idx is the index into the actual SQ
  uint16_t wqe_idx = sq.post;
  uint16_t sq_idx = wqe_idx & (sq.depth - 1);

  const bool inlined = opcode == static_cast<uint8_t>(OpCode::RDMA_WRITE) &&
                       can_inline<OpCode::RDMA_WRITE>(size);
  // construct the WQE on the stack
  gda_mlx5_wqe wqe{wqe_idx, opcode, qp_num, 0,
                   raddr, heap.rkey, laddr, heap.lkey,
                   static_cast<uint32_t>(size), inlined};

  // copy to SQ
  sq.buf[sq_idx] = wqe;
  
  // increment post counter
  sq.post += 1;

  // ring doorbell for this WQE
  ring_doorbell(sq.post, sq.buf[sq_idx]);

  // release SQ lock
  release_lock(&sq.lock);
}

__device__ void QueuePairMLX5::post_wqe_amo_dp_single_lane(int32_t size, uintptr_t raddr, uint8_t opcode,
                                                            int64_t atomic_data, int64_t atomic_cmp, bool fetching) {
  // get SQ lock
  acquire_lock(&sq.lock);

  uint64_t* atomic_laddr = nonfetching_atomic;
  uint32_t atomic_lkey = nonfetching_atomic_lkey;

  // wqe_idx is the logical WQE id that wraps at 0xFFFF, sq_idx is the index into the actual SQ
  uint16_t wqe_idx = sq.post;
  uint16_t sq_idx = wqe_idx & (sq.depth - 1);

  // construct the WQE on the stack
  gda_mlx5_wqe wqe{wqe_idx, opcode, qp_num, 0, raddr, heap.rkey,
                   static_cast<uint64_t>(atomic_data), static_cast<uint64_t>(atomic_cmp),
                   reinterpret_cast<uintptr_t>(atomic_laddr), atomic_lkey};

  // copy to SQ
  sq.buf[sq_idx] = wqe;

  // increment post counter
  sq.post += 1;

  // ring doorbell for this WQE
  ring_doorbell(sq.post, sq.buf[sq_idx]);

  // release SQ lock
  release_lock(&sq.lock);
}

__device__ void QueuePairMLX5::quiet_dp_single_lane() {
  poll_cq_until(sq.depth);
}

}

