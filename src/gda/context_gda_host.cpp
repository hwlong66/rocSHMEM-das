/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/


#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include <algorithm>

#include "context_gda_host.hpp"
#include "backend_type.hpp"
#include "context_incl.hpp"
#include "backend_gda.hpp"
#include "host/host.hpp"
#include "rocshmem/rocshmem.hpp"

namespace rocshmem {

namespace {

constexpr size_t host_proxy_chunk = 16 * 1024;

__global__ void host_proxy_rma(void *dest, const void *source, size_t bytes,
                              int pe, bool put) {
  if (put) {
    rocshmem_putmem(dest, source, bytes, pe);
  } else {
    rocshmem_getmem(dest, source, bytes, pe);
  }
}

__global__ void host_proxy_atomic(uint64_t *dest, uint64_t value, uint64_t compare,
                                 int pe, bool cas, uint64_t *result) {
  *result = cas ? rocshmem_uint64_atomic_compare_swap(dest, compare, value, pe)
                : rocshmem_uint64_atomic_fetch_add(dest, value, pe);
}

}  // namespace

bool GDAHostContext::use_host_proxy(int pe) const {
  const auto &routes = host_proxy_backend_->onesided_host_routes();
  if (routes.empty()) return false;

  const int agent = routes[pe];
  if (agent < 0) {
    LOG_ERROR_EXIT("PXN has no compatible host route from PE %d to PE %d", my_pe, pe);
  }
  return agent != my_pe;
}

void GDAHostContext::ensure_host_proxy_resources() {
  if (host_proxy_stream_) return;

  CHECK_HIP(hipStreamCreateWithFlags(&host_proxy_stream_, hipStreamNonBlocking));
  CHECK_HIP(hipMalloc(&host_proxy_staging_buffer_, host_proxy_chunk));
}

void GDAHostContext::quiet_host_proxy() {
  std::lock_guard<std::mutex> lock(host_proxy_mutex_);
  if (host_proxy_stream_) CHECK_HIP(hipStreamSynchronize(host_proxy_stream_));
}

bool GDAHostContext::submit_host_proxy_rma(void *dest, const void *source,
    size_t bytes, int pe, bool put, bool blocking) {
  if (!use_host_proxy(pe)) return false;
  if (!bytes) return true;

  // Only the staging buffer is accessed by the GPU launcher. HIP copies
  // handle host or device buffers on the issuing side.
  std::lock_guard<std::mutex> lock(host_proxy_mutex_);
  ensure_host_proxy_resources();
  auto *output = static_cast<unsigned char *>(dest);
  auto *input = static_cast<const unsigned char *>(source);
  for (size_t offset = 0; offset < bytes;) {
    const size_t chunk = std::min(bytes - offset, host_proxy_chunk);
    if (put) {
      CHECK_HIP(hipMemcpyAsync(host_proxy_staging_buffer_, input + offset, chunk,
                                hipMemcpyDefault, host_proxy_stream_));
      host_proxy_rma<<<1, 1, 0, host_proxy_stream_>>>(
          output + offset, host_proxy_staging_buffer_, chunk, pe, true);
      CHECK_HIP(hipGetLastError());
    } else {
      host_proxy_rma<<<1, 1, 0, host_proxy_stream_>>>(
          host_proxy_staging_buffer_, input + offset, chunk, pe, false);
      CHECK_HIP(hipGetLastError());
      CHECK_HIP(hipMemcpyAsync(output + offset, host_proxy_staging_buffer_, chunk,
                                hipMemcpyDefault, host_proxy_stream_));
    }
    offset += chunk;
  }
  if (blocking) CHECK_HIP(hipStreamSynchronize(host_proxy_stream_));
  return true;
}

bool GDAHostContext::submit_host_proxy_atomic(void *dest, size_t bytes,
    uint64_t value, uint64_t compare, int pe, bool cas, uint64_t *result) {
  if (!use_host_proxy(pe)) return false;
  if (bytes != sizeof(uint64_t)) {
    LOG_ERROR_EXIT("PXN host AMO requires a 64-bit operand");
  }

  std::lock_guard<std::mutex> lock(host_proxy_mutex_);
  ensure_host_proxy_resources();
  host_proxy_atomic<<<1, 1, 0, host_proxy_stream_>>>(
      static_cast<uint64_t *>(dest), value, compare, pe, cas,
      static_cast<uint64_t *>(host_proxy_staging_buffer_));
  CHECK_HIP(hipGetLastError());

  if (result) {
    CHECK_HIP(hipMemcpyAsync(result, host_proxy_staging_buffer_, sizeof(*result),
                              hipMemcpyDeviceToHost, host_proxy_stream_));
    CHECK_HIP(hipStreamSynchronize(host_proxy_stream_));
  }
  return true;
}

__host__ GDAHostContext::GDAHostContext(Backend *backend,
                                        [[maybe_unused]] int64_t options)
    : Context(backend) {
  GDABackend *b{static_cast<GDABackend *>(backend)};

  host_proxy_backend_ = b;
  host_interface = b->host_interface;

  context_window_info = host_interface->acquire_window_context();

  int *pes_with_ipc_avail = new int[backend->ipcImpl.shm_size];
  char** ipc_bases = new char*[b->ipcImpl.shm_size];
  if (backend->ipcImpl.pes_with_ipc_avail != nullptr) {
    CHECK_HIP(hipMemcpy(pes_with_ipc_avail,
                  backend->ipcImpl.pes_with_ipc_avail,
                  backend->ipcImpl.shm_size * sizeof(int),
                  hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(ipc_bases,
                  backend->ipcImpl.ipc_bases,
                  backend->ipcImpl.shm_size * sizeof(char *),
                  hipMemcpyDeviceToHost));
  }
  ipcImpl_.pes_with_ipc_avail = pes_with_ipc_avail;
  ipcImpl_.ipc_bases = ipc_bases;
  ipcImpl_.shm_size = backend->ipcImpl.shm_size;
  ipcImpl_.shm_rank = backend->ipcImpl.shm_rank;
  ipcImpl_.ipc_first_pe = backend->ipcImpl.ipc_first_pe;
  ipcImpl_.ipc_stride = backend->ipcImpl.ipc_stride;

}

__host__ GDAHostContext::~GDAHostContext() {
  if (host_proxy_stream_) {
    quiet_host_proxy();
    CHECK_HIP(hipFree(host_proxy_staging_buffer_));
    CHECK_HIP(hipStreamDestroy(host_proxy_stream_));
  }

  delete[] ipcImpl_.pes_with_ipc_avail;
  delete[] ipcImpl_.ipc_bases;

  host_interface->release_window_context(context_window_info);
}

__host__ void GDAHostContext::putmem_nbi(void *dest, const void *source,
                                         size_t nelems, int pe) {
  if (submit_host_proxy_rma(dest, source, nelems, pe, true, false)) return;
  host_interface->putmem_nbi(dest, source, nelems, pe, context_window_info);
}

__host__ void GDAHostContext::getmem_nbi(void *dest, const void *source,
                                         size_t nelems, int pe) {
  if (submit_host_proxy_rma(dest, source, nelems, pe, false, false)) return;
  host_interface->getmem_nbi(dest, source, nelems, pe, context_window_info);
}

__host__ void GDAHostContext::putmem(void *dest, const void *source,
                                     size_t nelems, int pe) {
  if (submit_host_proxy_rma(dest, source, nelems, pe, true, true)) return;
  host_interface->putmem(dest, source, nelems, pe, context_window_info);
}

__host__ void GDAHostContext::getmem(void *dest, const void *source,
                                     size_t nelems, int pe) {
  if (submit_host_proxy_rma(dest, source, nelems, pe, false, true)) return;
  host_interface->getmem(dest, source, nelems, pe, context_window_info);
}

__host__ void GDAHostContext::fence() {
  quiet_host_proxy();
  host_interface->fence(context_window_info);
}

__host__ void GDAHostContext::quiet() {
  quiet_host_proxy();
  host_interface->quiet(context_window_info);
}

__host__ void *GDAHostContext::shmem_ptr(const void *dest, int pe) {
  void *ret = nullptr;
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(my_pe, pe, &local_pe)) {
    void *dst = const_cast<void *>(dest);
    uint64_t L_offset = reinterpret_cast<char *>(dst) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ret = ipcImpl_.ipc_bases[local_pe] + L_offset;
  }
  return ret;
}

__host__ void GDAHostContext::sync_all() {
  host_interface->sync_all(context_window_info);
}

__host__ void GDAHostContext::sync(rocshmem_team_t team) {
  host_interface->sync(team, context_window_info);
}

__host__ void GDAHostContext::barrier_all() {
  quiet_host_proxy();
  host_interface->barrier_all(context_window_info);
}

__host__ void GDAHostContext::barrier(rocshmem_team_t team) {
  quiet_host_proxy();
  host_interface->barrier(team, context_window_info);
}

__host__ void GDAHostContext::barrier_all_on_stream(hipStream_t stream) {
  host_interface->barrier_all_on_stream(stream);
}

__host__ void GDAHostContext::barrier_on_stream(rocshmem_team_t team,
                                                hipStream_t stream) {
  host_interface->barrier_on_stream(team, stream);
}

__host__ void GDAHostContext::quiet_on_stream(hipStream_t stream) {
  LOG_TRACE("GDA backend: quiet_on_stream");
  host_interface->quiet_on_stream(stream);
}

__host__ void GDAHostContext::sync_all_on_stream(hipStream_t stream) {
  host_interface->sync_all_on_stream(stream);
}

__host__ void GDAHostContext::sync_on_stream(rocshmem_team_t team,
                                             hipStream_t stream) {
  host_interface->sync_on_stream(team, stream);
}

__host__ void GDAHostContext::alltoallmem_on_stream(rocshmem_team_t team,
                                                    void *dest,
                                                    const void *source,
                                                    size_t nelems,
                                                    hipStream_t stream) {
  host_interface->alltoallmem_on_stream(team, dest, source, nelems, stream);
}

__host__ void GDAHostContext::broadcastmem_on_stream(rocshmem_team_t team,
                                                     void *dest,
                                                     const void *source,
                                                     size_t nelems, int pe_root,
                                                     hipStream_t stream) {
  host_interface->broadcastmem_on_stream(team, dest, source, nelems, pe_root,
                                         stream);
}

__host__ void GDAHostContext::getmem_on_stream(void *dest, const void *source,
                                               size_t nelems, int pe,
                                               hipStream_t stream) {
  host_interface->getmem_on_stream(dest, source, nelems, pe, stream);
}

__host__ void GDAHostContext::putmem_on_stream(void *dest, const void *source,
                                               size_t nelems, int pe,
                                               hipStream_t stream) {
  LOG_TRACE("GDA backend: putmem_on_stream (pe=%d, size=%zu)", pe, nelems);
  host_interface->putmem_on_stream(dest, source, nelems, pe, stream);
}

__host__ void GDAHostContext::putmem_signal_on_stream(
    void *dest, const void *source, size_t nelems, uint64_t *sig_addr,
    uint64_t signal, int sig_op, int pe, hipStream_t stream) {
  host_interface->putmem_signal_on_stream(dest, source, nelems, sig_addr,
                                          signal, sig_op, pe, stream);
}

__host__ void GDAHostContext::signal_wait_until_on_stream(uint64_t *sig_addr,
                                                          int cmp,
                                                          uint64_t cmp_value,
                                                          hipStream_t stream) {
  host_interface->signal_wait_until_on_stream(sig_addr, cmp, cmp_value, stream);
}

}  // namespace rocshmem
