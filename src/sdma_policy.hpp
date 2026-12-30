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

#ifndef LIBRARY_SRC_SDMA_POLICY_HPP_
#define LIBRARY_SRC_SDMA_POLICY_HPP_

#include <hip/hip_runtime.h>

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "util.hpp"

#if defined(USE_SDMA)
#include "sdma/anvil.hpp"
#include "sdma/anvil_device.hpp"
#endif

namespace rocshmem {

#if defined(USE_SDMA)
class SdmaImpl {
 public:
  // Configuration (set from environment variables during init)
  bool sdmaEnabled{true};
  // Dirty bitmask: bit [local_pe * numChannels + ch] set = channel ch has a
  // pending SDMA op to local_pe.  With up to 8 PEs × 8 channels = 64 bits.
  uint64_t sdmaDirty{0};
  size_t sdmaThreshold{256};  // Use SDMA for transfers >= 256B
  int numChannels{1};
  int sdmaChannel{0};       // Per-context base channel (= ctx_id % numChannels)
  int sdmaChannelStride{0}; // 0 = use sdmaChannel as-is; 1 = add wf_id offset

  // Device resources - 2D array: [shm_size * numChannels]
  // Index as: deviceHandles_d[local_pe * numChannels + sdmaChannel]
  sdma_anvil::SdmaQueueDeviceHandle** deviceHandles_d{nullptr};
#if defined(USE_DAS)
  sdma_anvil::SdmaQueueDeviceHandle* dasHandles{nullptr};
  uint64_t dasAgent{0};
  // Context-local high water marks use exactly the same indices as sdmaDirty.
  // A physical queue may be shared by multiple peers and contexts.
  uint64_t dasSequence[64]{};
  // Completed high water marks are monotonic, including across concurrent
  // fence and quiet callers. Never clear a submitted sequence on a wait.
  uint64_t dasCompleted[64]{};
#endif
  int shm_size{0};
  int my_pe{0};
  int local_rank{0};

  // Host initialization (called from IpcOnImpl::ipcHostInit)
  __host__ void sdmaHostInit(int pe, int num_pes, int local_rank);
  __host__ void sdmaHostStop();

  template <MemcpyKind Kind>
  __device__ bool useSdma(size_t bytes, int pe) const {
    if (!sdmaEnabled || !bytes || bytes < sdmaThreshold) return false;
#if defined(USE_DAS)
    if (dasHandles) return pe != local_rank && is_put(Kind);
#endif
    return true;
  }

  __device__ void waitChannel(int idx) {
#if defined(USE_DAS)
    if (dasHandles) {
      const auto target = __hip_atomic_load(&dasSequence[idx], __ATOMIC_ACQUIRE,
                                            __HIP_MEMORY_SCOPE_AGENT);
      if (!target) return;
      const auto completed = __hip_atomic_load(&dasCompleted[idx], __ATOMIC_ACQUIRE,
                                               __HIP_MEMORY_SCOPE_AGENT);
      if (completed >= target) return;
      sdma_anvil::wait_das(deviceHandles_d[idx]->das, target);
      // Another waiter may already have completed a newer submission.
      __hip_atomic_fetch_max(&dasCompleted[idx], target, __ATOMIC_RELEASE,
                             __HIP_MEMORY_SCOPE_AGENT);
      return;
    }
#endif
    auto* handle = deviceHandles_d[idx];
    if (!handle) return;
    sdma_anvil::quiet(*handle);
  }

  // Device-side copy with optional wavefront-affine channel spreading.
  //
  // sdmaChannelStride controls the mode (set host-side in assignSdmaChannel):
  //
  // - 0 (default for per-WG contexts, ctx_id>=1): effective_channel = sdmaChannel.
  //   wg_ctx_create already distributes WGs across channels via ctx_id % numChannels;
  //   adding a wf_id offset would only reshuffle contention without reducing it.
  //
  // - 1 (default context ctx_id=0, or ROCSHMEM_SDMA_SPREAD_CHANNELS=1):
  //   effective_channel = (sdmaChannel + wf_id) % numChannels.
  //   When all WGs share one context, the offset spreads N*W wavefronts across
  //   W channels, reducing per-channel CAS contention from N*W to N.
  template <MemcpyKind Kind = MemcpyKind::Put>
  __device__ sdma_anvil::SdmaQueueDeviceHandle* sdmaCopy(void* dst, void* src,
                                                    size_t size, int local_pe) {
    int effective_channel = (sdmaChannel +
        sdmaChannelStride * (get_flat_block_id() / WF_SIZE)) % numChannels;
    int idx = local_pe * numChannels + effective_channel;
    sdma_anvil::SdmaQueueDeviceHandle* handle = deviceHandles_d[idx];
    if (handle != nullptr) {
      // Flush GL0/GL1 → GL2 before submitting the SDMA descriptor.
      // Fine-grain memory on AMD CDNA is CC (cache-coherent, cached in GL2):
      // the SDMA engine reads from GL2, but __syncthreads() in the caller only
      // drains stores to GL0 without flushing to GL2.  Agent scope is sufficient
      // because SDMA probes GL2 via the coherence protocol on the same die.
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(USE_DAS)
      if (dasHandles) {
        uint64_t seq = 0;
        sdma_anvil::put_das(handle->das, dst, src, size, &seq);
        if constexpr (is_blocking(Kind)) {
          sdma_anvil::wait_das(handle->das, seq);
        } else {
          // Concurrent producers can finish publishing in reverse order.
          __hip_atomic_fetch_max(&dasSequence[idx], seq, __ATOMIC_RELEASE,
                                 __HIP_MEMORY_SCOPE_AGENT);
        }
      } else
#endif
      {
        sdma_anvil::put(*handle, dst, src, size);
        if constexpr (is_blocking(Kind)) handle->quietAll();
      }
      // DAS tracks submitted sequences directly. Clearing a shared dirty bit
      // cannot establish completion for concurrent waiters.
#if defined(USE_DAS)
      if (!dasHandles)
#endif
      if constexpr (!is_blocking(Kind)) {
        uint64_t bit = 1ULL << (local_pe * numChannels + effective_channel);
        __hip_atomic_fetch_or(&sdmaDirty, bit, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    return handle;
  }

  // Wait for SDMA completions for a specific PE across all channels.
  // Atomically clears all (local_pe, ch) dirty bits and drains only the
  // channels that had pending work on that context.
  // The caller must use rocshmem_ctx_fence(ctx, pe) for it to read sdmaDirty from
  // the same context (and SdmaImpl) that submitted the puts.
  __device__ void sdmaQuiet(int local_pe) {
#if defined(USE_DAS)
    if (dasHandles) {
      // Keep the high water marks after waiting so concurrent fences also
      // observe the submissions they must complete.
      for (int ch = 0; ch < numChannels; ++ch)
        waitChannel(local_pe * numChannels + ch);
      return;
    }
#endif
    // Build mask covering all channels for this PE.
    uint64_t pe_mask = ((1ULL << numChannels) - 1) << (local_pe * numChannels);
    uint64_t was_dirty = __hip_atomic_fetch_and(&sdmaDirty, ~pe_mask,
                                                __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_AGENT) & pe_mask;
    if (!was_dirty) return;
    // Drain only the channels that were marked dirty.
    for (int ch = 0; ch < numChannels; ch++) {
      if (was_dirty & (1ULL << (local_pe * numChannels + ch))) {
        waitChannel(local_pe * numChannels + ch);
      }
    }
  }

  // Wait for all SDMA completions across all PEs and channels.
  // Iterates the sdmaDirty bitmask where each set bit corresponds to a
  // (pe, channel) pair that has a pending SDMA op.
  __device__ void sdmaQuietAll() {
#if defined(USE_DAS)
    if (dasHandles) {
      for (int pe = 0; pe < shm_size; ++pe) {
        if (pe == local_rank) continue;
        sdmaQuiet(pe);
      }
      return;
    }
#endif
    uint64_t dirty = __hip_atomic_exchange(&sdmaDirty, 0ULL, __ATOMIC_ACQUIRE,
                                           __HIP_MEMORY_SCOPE_AGENT);
    while (dirty) {
      int bit = __builtin_ffsll(dirty) - 1;  // bit = pe * numChannels + ch
      waitChannel(bit);
      dirty &= ~(1ULL << bit);
    }
  }
};
#endif  // USE_SDMA

}  // namespace rocshmem

#endif  // LIBRARY_SRC_SDMA_POLICY_HPP_
