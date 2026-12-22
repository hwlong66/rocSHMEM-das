// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "gda/backend_gda.hpp"
#include "gda/debug_gda.hpp"
#include "util.hpp"

namespace rocshmem {

void GDABackend::shca_initialize_gpu_qp(QueuePair* gpu_qp, int conn_num) {
  shca_dv_cq cq_out{};
  shca_dv_obj shca_obj{};
  shca_obj.cq.in = cqs[conn_num];
  shca_obj.cq.out = &cq_out;
  int err = shcadv.init_obj(&shca_obj, SHCA_DV_OBJ_CQ);
  CHECK_ZERO(err, "shca_dv_init_obj (CQ)");
  dump_shcadv_cq(&cq_out, conn_num);

  QueuePairSHCA qp(qps[conn_num]->qp_num, gpu_qp_init_info(conn_num));
  qp.cq_buf = reinterpret_cast<shca_cqe64*>(cq_out.buf);
  qp.cq_cnt = cq_out.cqe_cnt;
  qp.cq_log_cnt = log2(cq_out.cqe_cnt);
  qp.cq_dbrec = reinterpret_cast<uint32_t*>(cq_out.dbrec);

  shca_dv_qp qp_out{};
  shca_obj.qp.in = qps[conn_num];
  shca_obj.qp.out = &qp_out;
  err = shcadv.init_obj(&shca_obj, SHCA_DV_OBJ_QP);
  CHECK_ZERO(err, "shca_dv_init_obj (QP)");
  dump_shcadv_qp(&qp_out, conn_num);

  qp.dbrec = reinterpret_cast<uint32_t*>(&qp_out.dbrec[1]);
  qp.sq_buf = reinterpret_cast<uint64_t*>(qp_out.sq.buf);
  qp.sq_wqe_cnt = qp_out.sq.wqe_cnt;
  // The 2 in qp_out.fwb.size * 2 below facilitates the switching between fast wqe buffer registers

  int hip_dev_id{-1};
  CHECK_HIP(hipGetDevice(&hip_dev_id));
  void* gpu_ptr{nullptr};
  if (qp_out.fwb.size > 0) {
      rocm_memory_lock_to_fine_grain(qp_out.fwb.reg, qp_out.fwb.size * 2, &gpu_ptr, hip_dev_id);
  } else {
      rocm_memory_lock_to_fine_grain(qp_out.fwb.reg, 8, &gpu_ptr, hip_dev_id);
  }
  qp.fwb_bufsize = qp_out.fwb.size;
  qp.db.ptr = reinterpret_cast<uint64_t*>(gpu_ptr);
  new (gpu_qp) QueuePair(std::move(qp));
}

}  // namespace rocshmem
