// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include "gda/proxy/route_device.hpp"

namespace rocshmem::proxy {

// Worker shutdown control and completion statistics.
struct OnesidedProxyControl {
  unsigned stop;       // Host stop flag polled by the worker.
  uint64_t completed;  // Request slots processed by the worker before exit.
};

// Local tracking indexed by proxy IPC rank. Remote workers never access this record.
struct OnesidedProxyPending {
  unsigned lock;
  bool active;
  unsigned context;  // Issuing context ID used by quiet.
  int target;
  int dp_qp;         // Issuer QP index for quiet_dp, or -1 for a regular request.
  unsigned char *get_result;  // Caller buffer for a deferred GET result.
};

// One inbox slot per issuing IPC rank in the proxy's registered
// symmetric heap. The proxy NIC can access the payload directly.
struct alignas(64) OnesidedProxySlot {
  static constexpr size_t capacity = kOnesidedProxyChunk;
  enum State : unsigned { Idle, Ready, Done };

  unsigned state;      // Request handoff from issuer to worker and back.
  int target;
  size_t heap_offset;  // Data or AMO offset in the target symmetric heap.
  size_t bytes;        // Payload size for this transfer chunk.
  bool is_put;
  bool has_signal;

  OnesidedProxyAtomic atomic_op;
  bool fetch_atomic;
  int sig_op;
  size_t sig_offset;   // Signal offset in the target symmetric heap.
  uint64_t operand;    // AMO operand or PUT+Signal value.
  uint64_t compare;    // Expected old value for CAS.

  OnesidedProxyPending outgoing;  // Issuer-local tracking indexed by proxy IPC rank.
  alignas(64) unsigned char data[capacity];  // Payload or fetched AMO value.
};

}  // namespace rocshmem::proxy

namespace rocshmem {

// Route construction runs once per PE after the PXN topology is published.
/**
 * @brief Precompute one sender-side endpoint per world target PE.
 */
__global__ void build_onesided_proxy_routes(int *routes) {
  const int me = constmem.my_pe;
  const int pe = blockIdx.x * blockDim.x + threadIdx.x;
  if (pe >= constmem.num_pes) return;

  if (proxy::ClassifyProxyTransfer(me, pe) == proxy::ProxyTransferKind::Ipc) {
    routes[pe] = me;
    return;
  }

  int first = -1;
  int end = -1;
  for (int domain = 0; domain < constmem.world_proxy_ipc_domain_count; ++domain) {
    first = constmem.world_proxy_ipc_domain_first_pes[domain];
    end = domain + 1 < constmem.world_proxy_ipc_domain_count
        ? constmem.world_proxy_ipc_domain_first_pes[domain + 1] : constmem.num_pes;
    if (me >= first && me < end) break;
  }

  const auto route = proxy::SelectProxyDataRoute(
      {nullptr, first, end, pe, pe + 1, -1, pe, me, pe}, pe);
  routes[pe] = route.source_pe;
}

namespace proxy {

/**
 * @brief Serialize submitters that share the same local pending record.
 */
__device__ inline void LockOnesidedPending(OnesidedProxyPending &pending) {
  unsigned expected = 0;
  while (!__hip_atomic_compare_exchange_strong(
      &pending.lock, &expected, 1u, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED,
      __HIP_MEMORY_SCOPE_SYSTEM)) {
    expected = 0;
    __builtin_amdgcn_s_sleep(1);
  }
}

/**
 * @brief Release the pending record after publishing or retiring a request.
 */
__device__ inline void UnlockOnesidedPending(OnesidedProxyPending &pending) {
  __hip_atomic_store(&pending.lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// The mailbox is aligned. Keep arbitrary user buffer offsets and tails safe.
template <MemcpyKind Kind>
__device__ inline void CopyOnesidedPayload(unsigned char *dst, const unsigned char *src, size_t bytes) {
  const auto addresses = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  if ((addresses & 15) == 0) {
    memcpy_lane<Kind>(dst, const_cast<unsigned char *>(src), bytes);
    return;
  }

  size_t i = 0;
  if ((addresses & 7) == 0) {
    for (; i + 8 <= bytes; i += 8) __builtin_memcpy(dst + i, src + i, 8);
  }

  for (; i < bytes; ++i) dst[i] = src[i];
}

/**
 * @brief Wait for proxy completion, deliver any result, and release the remote slot.
 */
__device__ inline void CompleteOnesidedRequest(OnesidedProxySlot &slot, unsigned char *result) {
  while (__hip_atomic_load(&slot.state, __ATOMIC_ACQUIRE,
                           __HIP_MEMORY_SCOPE_SYSTEM) != OnesidedProxySlot::Done) {
    __builtin_amdgcn_s_sleep(1);
  }

  // Done is published after RDMA completion and any result writeback.
  if (result) {
    CopyOnesidedPayload<MemcpyKind::Get>(result, slot.data, slot.bytes);
  }

  __hip_atomic_store(&slot.state, static_cast<unsigned>(OnesidedProxySlot::Idle),
                     __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/**
 * @brief Complete the outstanding request before reusing its inbox.
 */
__device__ inline void RetireOnesidedRequest(OnesidedProxySlot &slot,
                                             OnesidedProxyPending &pending) {
  CompleteOnesidedRequest(slot, pending.get_result);
  pending.active = false;
}

/**
 * @brief Lock the inbox and retire any request still using its slot.
 */
__device__ inline void AcquireOnesidedInbox(OnesidedProxySlot &slot,
                                           OnesidedProxyPending &pending) {
  LockOnesidedPending(pending);
  if (pending.active) RetireOnesidedRequest(slot, pending);
}

/**
 * @brief Publish staged data and either wait or save completion metadata.
 */
__device__ inline void PublishOnesidedRequest(
    OnesidedProxySlot &slot, OnesidedProxyPending &pending, unsigned context,
    int target, bool blocking, unsigned char *result, int dp_qp) {
  // Release orders descriptor and payload writes before the worker sees Ready.
  __hip_atomic_store(&slot.state, static_cast<unsigned>(OnesidedProxySlot::Ready),
                     __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

  if (blocking) {
    CompleteOnesidedRequest(slot, result);
  } else {
    pending.context = context;
    pending.target = target;
    pending.dp_qp = dp_qp;
    pending.get_result = result;
    pending.active = true;
  }
}

}  // namespace proxy

/**
 * @brief Return the precomputed sender endpoint for a world target PE.
 */
__device__ int GDAContext::get_onesided_proxy_agent(int pe) {
  const int agent = onesided_device_routes_[pe];
  if (agent < 0) {
    LOGD_ERROR_ABORT("PXN has no compatible route from PE %d to PE %d",
                     constmem.my_pe, pe);
  }

  return agent;
}

/**
 * @brief Map this issuer’s slot in the selected proxy PE’s symmetric heap.
 */
__device__ proxy::OnesidedProxySlot *GDAContext::get_onesided_proxy_inbox(int agent, int &local_agent) {
  const int me = constmem.my_pe;
  if (!ipcImpl_.isIpcAvailable(me, agent, &local_agent)) {
    LOGD_ERROR_ABORT("PXN proxy PE %d is not IPC reachable", agent);
  }

  auto *slot = reinterpret_cast<proxy::OnesidedProxySlot *>(
      ipcImpl_.ipcPeerPtr(onesided_proxy_slots_ + ipcImpl_.shm_rank, local_agent));
  if (!slot) LOGD_ERROR_ABORT("PXN inbox is not IPC mapped");

  return slot;
}

/**
 * @brief Submit PUT, GET, or PUT with signal through a sender-side proxy.
 */
__device__ bool GDAContext::try_proxy_rma(
    void *dest, const void *source, size_t bytes, int pe, bool is_put, bool blocking,
    uint64_t *sig_addr, uint64_t signal, int sig_op, int dp_qp) {
  const int agent = get_onesided_proxy_agent(pe);
  if (agent == constmem.my_pe) return false;
  if (bytes == 0 && !sig_addr) return true;

  const auto offset = reinterpret_cast<uintptr_t>(is_put ? dest : source) -
                      constmem.heap_base;
  if (bytes && (offset >= constmem.heap_size || bytes > constmem.heap_size - offset)) {
    LOGD_ERROR_ABORT("PXN RMA requires a remote address in the symmetric heap");
  }

  const auto sig_offset = reinterpret_cast<uintptr_t>(sig_addr) - constmem.heap_base;
  if (sig_addr && (sig_offset >= constmem.heap_size ||
                   sizeof(*sig_addr) > constmem.heap_size - sig_offset ||
                   sig_offset % alignof(uint64_t) != 0)) {
    LOGD_ERROR_ABORT("PXN put_signal requires an aligned signal in the symmetric heap");
  }

  using Slot = proxy::OnesidedProxySlot;
  int local_agent = -1;
  auto *slot = get_onesided_proxy_inbox(agent, local_agent);
  auto &outgoing = onesided_proxy_slots_[local_agent].outgoing;

  // Serialize lock acquisition within a wave so a waiting lane cannot
  // prevent the owner lane from completing work and releasing the lock.
  auto lanes = __ballot(true);
  while (lanes) {
    if (static_cast<int>(__lane_id()) == __ffsll(lanes) - 1) {
      proxy::AcquireOnesidedInbox(*slot, outgoing);

      size_t done = 0;
      do {
        const size_t chunk = min(bytes - done, Slot::capacity);
        slot->target = pe;
        slot->heap_offset = offset + done;
        slot->bytes = chunk;
        slot->is_put = is_put;
        slot->atomic_op = proxy::OnesidedProxyAtomic::None;

        // A signal belongs only to the final chunk, including a zero-byte PUT.
        slot->has_signal = sig_addr && chunk == bytes - done;
        if (slot->has_signal) {
          slot->sig_offset = sig_offset;
          slot->operand = signal;
          slot->sig_op = sig_op;
        }

        auto *result = is_put ? nullptr : static_cast<unsigned char *>(dest) + done;
        if (is_put && chunk) {
          const auto *input = static_cast<const unsigned char *>(source) + done;
          proxy::CopyOnesidedPayload<MemcpyKind::Put>(slot->data, input, chunk);
        }

        done += chunk;
        // The mailbox can leave only the final chunk pending.
        proxy::PublishOnesidedRequest(*slot, outgoing, ctx_id_, pe,
                                      blocking || done < bytes, result, dp_qp);
      } while (done < bytes);

      proxy::UnlockOnesidedPending(outgoing);
    }

    lanes &= lanes - 1;
  }

  return true;
}

/**
 * @brief Submit one 64-bit AMO and wait when the caller requests the old value.
 */
__device__ bool GDAContext::try_proxy_atomic(
    void *dest, int pe, proxy::OnesidedProxyAtomic op, uint64_t value, uint64_t compare,
    uint64_t *result, int dp_qp) {
  if (!onesided_proxy_slots_) return false;

  const int agent = get_onesided_proxy_agent(pe);
  if (agent == constmem.my_pe) return false;

  const auto offset = reinterpret_cast<uintptr_t>(dest) - constmem.heap_base;
  if (offset >= constmem.heap_size || sizeof(value) > constmem.heap_size - offset ||
      offset % alignof(uint64_t) != 0) {
    LOGD_ERROR_ABORT("PXN AMO requires an aligned destination in the symmetric heap");
  }

  int local_agent = -1;
  auto *slot = get_onesided_proxy_inbox(agent, local_agent);
  auto &outgoing = onesided_proxy_slots_[local_agent].outgoing;

  auto lanes = __ballot(true);
  while (lanes) {
    if (static_cast<int>(__lane_id()) == __ffsll(lanes) - 1) {
      proxy::AcquireOnesidedInbox(*slot, outgoing);

      slot->target = pe;
      slot->heap_offset = offset;
      slot->bytes = sizeof(value);
      slot->has_signal = false;
      slot->atomic_op = op;
      slot->compare = compare;
      slot->fetch_atomic = result != nullptr;
      slot->operand = value;

      proxy::PublishOnesidedRequest(*slot, outgoing, ctx_id_, pe, result != nullptr,
                                    reinterpret_cast<unsigned char *>(result), dp_qp);
      proxy::UnlockOnesidedPending(outgoing);
    }

    lanes &= lanes - 1;
  }

  return true;
}

/**
 * @brief Retire this context’s proxy requests matching the optional target and DP QP.
 */
__device__ void GDAContext::quiet_onesided_proxy(int target, int dp_qp) {
  if (!onesided_proxy_slots_) return;

  // A target has one fixed sender. Direct and unroutable targets have no pending slot.
  int first = 0;
  int end = ipcImpl_.shm_size;
  if (target >= 0) {
    const int agent = onesided_device_routes_[target];
    if (agent < 0 || agent == constmem.my_pe ||
        !ipcImpl_.isIpcAvailable(constmem.my_pe, agent, &first)) return;
    end = first + 1;
  }

  auto lanes = __ballot(true);
  while (lanes) {
    if (static_cast<int>(__lane_id()) == __ffsll(lanes) - 1) {
      for (int local_agent = first; local_agent < end; ++local_agent) {
        if (local_agent == ipcImpl_.shm_rank) continue;

        auto &outgoing = onesided_proxy_slots_[local_agent].outgoing;
        proxy::LockOnesidedPending(outgoing);

        // DP quiet filters issuer QP indices rather than worker QPs.
        if (outgoing.active && outgoing.context == ctx_id_ &&
            (target < 0 || outgoing.target == target) &&
            (dp_qp < 0 || outgoing.dp_qp == dp_qp)) {
          auto *slot = reinterpret_cast<proxy::OnesidedProxySlot *>(
              ipcImpl_.ipcPeerPtr(onesided_proxy_slots_ + ipcImpl_.shm_rank, local_agent));
          proxy::RetireOnesidedRequest(*slot, outgoing);
        }

        proxy::UnlockOnesidedPending(outgoing);
      }
    }

    lanes &= lanes - 1;
  }
}

// Keep the CAS retry on one proxy QP. All intermediate attempts are
// private to the worker and only the successful operation publishes a result.
__device__ __attribute__((noinline)) static uint64_t ExecuteProxyAtomic(
    QueuePair &qp, void *remote, uint32_t rkey, const proxy::OnesidedProxySlot &slot,
    ActiveWFInfo &wf_info) {
  using Op = proxy::OnesidedProxyAtomic;
  const auto value = slot.operand;

  if (slot.atomic_op == Op::Add) {
    if (slot.fetch_atomic) return qp.atomic_fetch_add(remote, rkey, value, wf_info);
    qp.atomic_add(remote, rkey, value, wf_info);
    return 0;
  }

  if (slot.atomic_op == Op::CompareSwap) {
    if (slot.fetch_atomic) return qp.atomic_cas(remote, rkey, value, slot.compare, wf_info);
    qp.atomic_cas_nofetch(remote, rkey, value, slot.compare, wf_info);
    return 0;
  }

  uint64_t expected = 0;
  while (true) {
    uint64_t desired = value;
    switch (slot.atomic_op) {
      case Op::And: desired = expected & value; break;
      case Op::Or: desired = expected | value; break;
      case Op::Xor: desired = expected ^ value; break;
      default: break;  // Swap uses the requested bit pattern.
    }

    const uint64_t old = qp.atomic_cas(remote, rkey, desired, expected, wf_info);
    if (old == expected) return old;
    expected = old;
  }
}

/**
 * @brief Poll local inboxes and execute requests on this PE’s GDA QPs.
 */
__device__ void GDAContext::run_onesided_proxy(
    proxy::OnesidedProxySlot *slots, proxy::OnesidedProxyControl *control, int domain_size) {
  using Slot = proxy::OnesidedProxySlot;
  uint64_t completed = 0;

  while (__hip_atomic_load(&control->stop, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
    for (int source = 0; source < domain_size; ++source) {
      if (source == ipcImpl_.shm_rank) continue;

      auto &slot = slots[source];
      if (__hip_atomic_load(&slot.state, __ATOMIC_ACQUIRE,
                            __HIP_MEMORY_SCOPE_SYSTEM) != Slot::Ready) {
        continue;
      }

      auto *heap = reinterpret_cast<char *>(constmem.heap_base);
      const int target = slot.target;
      ActiveWFInfo wf_info(target);
      const int qp_index = get_qp_index(target, wf_info);
      auto &qp = qps[qp_index];

      if (slot.atomic_op != proxy::OnesidedProxyAtomic::None) {
        auto [raddr, rkey] = qp.get_raddr_info(heap + slot.heap_offset);
        const uint64_t old = ExecuteProxyAtomic(qp, reinterpret_cast<void *>(raddr),
                                                rkey, slot, wf_info);
        if (slot.fetch_atomic) __builtin_memcpy(slot.data, &old, sizeof(old));
        qp.quiet(wf_info);
      } else if (slot.bytes) {
        auto *addr = heap + slot.heap_offset;
        if (slot.is_put) {
          qp.put_nbi(addr, slot.data, slot.bytes, wf_info);
        } else {
          qp.get_nbi(slot.data, addr, slot.bytes, wf_info);
        }
        qp.quiet(wf_info);
      }

      // Signal the target only after the final payload write has completed.
      if (slot.has_signal) {
        apply_put_signal(reinterpret_cast<uint64_t *>(heap + slot.sig_offset),
                         slot.operand, slot.sig_op, target, qp_index, wf_info);
        qp.quiet(wf_info);
      }

      ++completed;
      __hip_atomic_store(&slot.state, static_cast<unsigned>(Slot::Done),
                         __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    __builtin_amdgcn_s_sleep(1);
  }

  control->completed = completed;
}

/**
 * @brief Run the inbox consumer on an independent HSA queue.
 */
extern "C" __global__ void rocshmem_pxn_onesided_worker(
    GDAContext *context, proxy::OnesidedProxySlot *slots, proxy::OnesidedProxyControl *control, int domain_size) {
  if (threadIdx.x == 0) context->run_onesided_proxy(slots, control, domain_size);
}

}  // namespace rocshmem
