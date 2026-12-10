// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include "gda/proxy/route_device.hpp"

namespace rocshmem::proxy {

// Private contexts use one inbox. Workgroups sharing the default context spread across inboxes.
inline constexpr unsigned kInboxCount = 16;

__device__ inline unsigned SubmissionShard(unsigned context) {
  return (context ? context : blockIdx.x) % kInboxCount;
}

__device__ inline unsigned InboxIndex(int rank, unsigned shard) {
  return rank * kInboxCount + shard;
}

// Worker shutdown control and completion statistics.
struct OnesidedProxyControl {
  unsigned stop;       // Host stop flag polled by the worker.
  uint64_t completed[kInboxCount];  // Request slots processed by the worker before exit.
};

// Local tracking indexed by proxy IPC rank. Remote workers never access this record.
struct OnesidedProxyPending {
  unsigned lock;
  unsigned active;
  unsigned context;  // Issuing context ID used by quiet.
  int target;
  int dp_qp;         // Issuer QP index for quiet_dp, or -1 for a regular request.
  unsigned char *get_result;  // Caller buffer for a deferred GET result.
};

// One inbox per context shard and issuing IPC rank in the proxy's registered
// symmetric heap. The proxy NIC can access the payload directly.
struct alignas(64) OnesidedProxySlot {
  static constexpr size_t capacity = kOnesidedProxyChunk;
  enum State : unsigned { Idle, Ready, Done };

  unsigned state;      // Request handoff from issuer to worker and back.
  int target;
  size_t heap_offset;  // Data or AMO offset in the target symmetric heap.
  size_t bytes;        // Request size; heap-backed payloads are chunked by the worker.
  bool is_put;
  bool has_signal;
  bool ipc_payload;  // Worker stages heap-backed payloads with a cooperative IPC copy.
  size_t local_heap_offset;

  OnesidedProxyAtomic atomic_op;
  bool fetch_atomic;
  int sig_op;
  uint32_t peer_lkey;  // Worker-owned key for the issuer heap. Zero selects staging.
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
  __hip_atomic_store(&pending.active, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

/**
 * @brief Lock the inbox and retire any request still using its slot.
 */
__device__ inline void AcquireOnesidedInbox(OnesidedProxySlot &slot,
                                           OnesidedProxyPending &pending) {
  LockOnesidedPending(pending);
  if (__hip_atomic_load(&pending.active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
    RetireOnesidedRequest(slot, pending);
  }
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
    __hip_atomic_store(&pending.active, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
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
      ipcImpl_.ipcPeerPtr(onesided_proxy_slots_ + proxy::InboxIndex(ipcImpl_.shm_rank, proxy::SubmissionShard(ctx_id_)), local_agent));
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
  auto &outgoing = onesided_proxy_slots_[proxy::InboxIndex(local_agent, proxy::SubmissionShard(ctx_id_))].outgoing;

  const auto local_offset = reinterpret_cast<uintptr_t>(is_put ? source : dest) - constmem.heap_base;
  const bool ipc_payload = local_offset < constmem.heap_size &&
      bytes <= constmem.heap_size - local_offset;

  // Serialize lock acquisition within a wave so a waiting lane cannot
  // prevent the owner lane from completing work and releasing the lock.
  auto lanes = __ballot(true);
  while (lanes) {
    if (static_cast<int>(__lane_id()) == __ffsll(lanes) - 1) {
      proxy::AcquireOnesidedInbox(*slot, outgoing);

      size_t done = 0;
      do {
        const size_t chunk = ipc_payload ? bytes - done : min(bytes - done, proxy::kOnesidedProxyChunk);
        slot->target = pe;
        slot->heap_offset = offset + done;
        slot->bytes = chunk;
        slot->is_put = is_put;
        slot->ipc_payload = ipc_payload;
        slot->local_heap_offset = local_offset + done;
        slot->atomic_op = proxy::OnesidedProxyAtomic::None;

        // A signal belongs only to the final chunk, including a zero-byte PUT.
        slot->has_signal = sig_addr && chunk == bytes - done;
        if (slot->has_signal) {
          slot->sig_offset = sig_offset;
          slot->operand = signal;
          slot->sig_op = sig_op;
        }

        auto *result = is_put || ipc_payload ? nullptr : static_cast<unsigned char *>(dest) + done;
        if (is_put && !ipc_payload && chunk) {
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
  auto &outgoing = onesided_proxy_slots_[proxy::InboxIndex(local_agent, proxy::SubmissionShard(ctx_id_))].outgoing;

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

        // A different workgroup may quiet the default context. Visit every shard,
        // starting with our own, and recheck active requests under the slot lock.
        const unsigned count = ctx_id_ ? 1 : proxy::kInboxCount;
        for (unsigned i = 0; i < count; ++i) {
          const unsigned shard = (proxy::SubmissionShard(ctx_id_) + i) % proxy::kInboxCount;
          auto &outgoing = onesided_proxy_slots_[proxy::InboxIndex(local_agent, shard)].outgoing;
          if (!__hip_atomic_load(&outgoing.active, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) continue;

          proxy::LockOnesidedPending(outgoing);
          if (__hip_atomic_load(&outgoing.active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) &&
              outgoing.context == ctx_id_ && (target < 0 || outgoing.target == target) &&
              (dp_qp < 0 || outgoing.dp_qp == dp_qp)) {
            auto *inbox = onesided_proxy_slots_ + proxy::InboxIndex(ipcImpl_.shm_rank, shard);
            auto *slot = reinterpret_cast<proxy::OnesidedProxySlot *>(
                ipcImpl_.ipcPeerPtr(inbox, local_agent));
            proxy::RetireOnesidedRequest(*slot, outgoing);
          }
          proxy::UnlockOnesidedPending(outgoing);
        }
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
    proxy::OnesidedProxySlot *slots, proxy::OnesidedProxyControl *control,
    int domain_size, size_t chunk_bytes) {
  using Slot = proxy::OnesidedProxySlot;
  uint64_t completed = 0;
  while (true) {
    unsigned stop = 0;
    if (threadIdx.x == 0) {
      stop = __hip_atomic_load(&control->stop, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (__syncthreads_or(stop != 0)) break;
    for (int source = 0; source < domain_size; ++source) {
      if (source == ipcImpl_.shm_rank) continue;

      auto &slot = slots[source * proxy::kInboxCount + blockIdx.x];
      unsigned ready = 0;
      if (threadIdx.x == 0) {
        ready = __hip_atomic_load(&slot.state, __ATOMIC_ACQUIRE,
                                  __HIP_MEMORY_SCOPE_SYSTEM) == Slot::Ready;
      }
      if (!__syncthreads_or(ready != 0)) continue;
      // Each participating lane acquires the descriptor published by the issuer.
      __hip_atomic_load(&slot.state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

      auto *heap = reinterpret_cast<char *>(constmem.heap_base);
      // Each worker handles one issuer at a time. Reuse its registered buffer
      // pair across issuers, keeping only fallback payloads in their inboxes.
      auto *staging = reinterpret_cast<unsigned char *>(slots + domain_size * proxy::kInboxCount);
      auto *buffer = staging + blockIdx.x * 2 * proxy::kOnesidedProxyMaxChunk;
      const bool staged = slot.atomic_op == proxy::OnesidedProxyAtomic::None && slot.ipc_payload;
      // Keep GET staged: peer DMA writes are slower than cooperative IPC stores on SHCA.
      const bool direct_dma = staged && slot.is_put && slot.peer_lkey && slot.bytes <= UINT32_MAX;
      const bool pipeline = staged && !direct_dma && slot.bytes > chunk_bytes;
      auto *payload = staged ? buffer : slot.data;
      auto *next = buffer + proxy::kOnesidedProxyMaxChunk;
      size_t done = 0;
      do {
        // Heap-backed requests use one handoff; staging stays bounded by the worker buffer size.
        const size_t chunk = direct_dma ? slot.bytes : min(slot.bytes - done, chunk_bytes);
        if (staged && !direct_dma && slot.is_put && chunk) {
          auto *input = ipcImpl_.ipcPeerPtr(heap + slot.local_heap_offset + done, source);
          memcpy_wg<MemcpyKind::Get>(payload, input, chunk);
          // Every lane publishes its staged bytes before lane zero submits RDMA.
          __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          const int target = slot.target;
          ActiveWFInfo wf_info(target);
          // Pin each worker to a QP row without racing the context route counter.
          const int qp_index = (blockIdx.x % num_qps_per_pe) * constmem.num_pes + target;
          auto &qp = qps[qp_index];


          if (slot.atomic_op != proxy::OnesidedProxyAtomic::None) {
            auto [raddr, rkey] = qp.get_raddr_info(heap + slot.heap_offset);
            const uint64_t old = ExecuteProxyAtomic(qp, reinterpret_cast<void *>(raddr),
                                                    rkey, slot, wf_info);
            if (slot.fetch_atomic) __builtin_memcpy(slot.data, &old, sizeof(old));
            qp.quiet(wf_info);
          } else if (chunk) {
            auto *addr = heap + slot.heap_offset + done;
            const size_t remaining = slot.bytes - done - chunk;
            if (direct_dma) {
              auto *peer = ipcImpl_.ipcPeerPtr(heap + slot.local_heap_offset, source);
              auto [remote, key] = qp.get_raddr_info(addr);
              auto *remote_ptr = reinterpret_cast<void *>(remote);
              qp.put_nbi(remote_ptr, key, peer, slot.peer_lkey, chunk, wf_info);
              qp.quiet(wf_info);
            } else if (slot.is_put) {
              // Finish the previous NIC read after staging this chunk on the other buffer.
              if (pipeline && done) qp.quiet(wf_info);
              qp.put_nbi(addr, payload, chunk, wf_info);
              if (!pipeline || !remaining) qp.quiet(wf_info);
            } else {
              // Prefetch the next chunk before the workgroup copies this one back.
              if (!pipeline || !done) qp.get_nbi(payload, addr, chunk, wf_info);
              qp.quiet(wf_info);
              if (pipeline && remaining) {
                qp.get_nbi(next, addr + chunk, min(remaining, chunk_bytes), wf_info);
              }
            }
          }

          // Signal the target only after the final payload write has completed.
          if (slot.has_signal && chunk == slot.bytes - done) {
            apply_put_signal(reinterpret_cast<uint64_t *>(heap + slot.sig_offset),
                             slot.operand, slot.sig_op, target, qp_index, wf_info);
            qp.quiet(wf_info);
          }
        }

        __syncthreads();
        if (staged && !slot.is_put && chunk) {
          // QP completion was polled by thread zero; all readers acquire NIC writes.
          detail::atomic::threadfence<detail::atomic::memory_scope_system,
                                      detail::atomic::memory_order_acquire>();
          auto *result = ipcImpl_.ipcPeerPtr(heap + slot.local_heap_offset + done, source);
          memcpy_wg<MemcpyKind::Put>(result, payload, chunk);
          // All writing lanes must drain peer stores before lane zero publishes Done.
          __threadfence_system();
        }
        __syncthreads();
        done += chunk;
        if (pipeline) {
          auto *previous = payload;
          payload = next;
          next = previous;
        }
      } while (done < slot.bytes);

      if (threadIdx.x == 0) {
        ++completed;
        __hip_atomic_store(&slot.state, static_cast<unsigned>(Slot::Done),
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      }
      __syncthreads();
    }

    __builtin_amdgcn_s_sleep(1);
  }

  if (threadIdx.x == 0) control->completed[blockIdx.x] = completed;
}

/**
 * @brief Run the inbox consumer on an independent HSA queue.
 */
extern "C" __global__ void rocshmem_pxn_onesided_worker(
    GDAContext *context, proxy::OnesidedProxySlot *slots, proxy::OnesidedProxyControl *control,
    int domain_size, size_t chunk_bytes) {
  context->run_onesided_proxy(slots, control, domain_size, chunk_bytes);
}

}  // namespace rocshmem
