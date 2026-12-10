// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include "gda/context_gda_device.hpp"

namespace rocshmem {

namespace {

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
  CHECK_HIP(hipMalloc(&host_proxy_staging_buffer_, proxy::kOnesidedProxyChunk));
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
    const size_t chunk = std::min(bytes - offset, proxy::kOnesidedProxyChunk);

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

}  // namespace rocshmem
