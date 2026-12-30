// SPDX-License-Identifier: MIT
#pragma once
#include <hsa/hsa_ext_amd.h>

namespace sdma_anvil {
// gfx936 DTK group queue ABI, as used by rccl_sdma. Queue pointers count
// hardware packet bytes, while the HSA create call takes a descriptor count.
constexpr uint32_t kDasDepth = 128 * 4096;
constexpr uint64_t kDasPacketBytes = 128;
constexpr size_t kDasCopyLimit = 4u << 20;
struct DasQueue {
  hsa_sdma_info_t* slots;
  uint64_t reserved;
  uint64_t armed;
  uint64_t published;
  unsigned int lock;
};

#if defined(__HIPCC__) || defined(__CUDACC__)
__device__ inline void wait_das(DasQueue& q, uint64_t n) {
  if (!n) return;
  volatile auto& slot = q.slots[(n - 1) % kDasDepth];
  while (__atomic_load_n(&slot.completion_signal, __ATOMIC_ACQUIRE)) {
    if (__atomic_load_n(&q.published, __ATOMIC_ACQUIRE) - n >= kDasDepth) break;
    __builtin_amdgcn_s_sleep(1);
  }
}

__device__ inline void quiet_das(DasQueue& q) {
  wait_das(q, __atomic_load_n(&q.published, __ATOMIC_ACQUIRE));
}

// Only serialize half-ring advances. Never spin while owning the lock:
// another lane of this wave may still need to publish an earlier slot.
__device__ inline void arm_das(DasQueue& q, uint64_t ticket) {
  if (atomicCAS(&q.lock, 0u, 1u) != 0) return;
  const uint64_t armed = __atomic_load_n(&q.armed, __ATOMIC_ACQUIRE);
  if (ticket >= armed) {
    constexpr uint64_t ring = kDasDepth * kDasPacketBytes;
    volatile auto& slot = q.slots[armed % kDasDepth];
    const uint64_t w = __atomic_load_n(slot.wptr, __ATOMIC_RELAXED);
    const uint64_t r = __atomic_load_n(slot.rptr, __ATOMIC_RELAXED);
    // DTK may already have pre-armed descriptors. At ring wrap, wait for
    // the old generation to drain before granting another half-ring.
    uint64_t next = w;
    if (w == armed * kDasPacketBytes &&
        (w % ring == 0 ? r == w : r % ring != 0)) {
      next += ring / 2;
      __atomic_store_n(slot.wptr, next, __ATOMIC_SEQ_CST);
      asm volatile("" ::: "memory");
      __atomic_store_n(reinterpret_cast<uint64_t*>(slot.doorbell), next, __ATOMIC_SEQ_CST);
    }
    if (next > armed * kDasPacketBytes)
      __atomic_store_n(&q.armed, next / kDasPacketBytes, __ATOMIC_RELEASE);
  }
  __atomic_store_n(&q.lock, 0u, __ATOMIC_RELEASE);
}

__device__ inline void put_das(DasQueue& q, void* dst, void* src, size_t bytes,
                               uint64_t* sequence = nullptr) {
  if (!bytes) return;
  uint64_t ticket = 0;
  bool pending = false;
  while (bytes) {
    if (!pending) {
      ticket = __atomic_fetch_add(&q.reserved, uint64_t{1}, __ATOMIC_RELAXED);
      pending = true;
    }
    if (ticket >= __atomic_load_n(&q.armed, __ATOMIC_ACQUIRE)) {
      arm_das(q, ticket);
      continue;
    }
    volatile auto& slot = q.slots[ticket % kDasDepth];
    const size_t chunk = bytes > kDasCopyLimit ? kDasCopyLimit : bytes;
    slot.completion_signal = 1;
    slot.src_addr = reinterpret_cast<uint64_t>(src);
    slot.dst_addr = reinterpret_cast<uint64_t>(dst);
    slot.data_size = static_cast<uint32_t>(chunk);
    // Publish descriptor contents to the engine with one release store.
    __atomic_store_n(&slot.dep_signal, 1u, __ATOMIC_RELEASE);
    // Producers may finish out of order. The engine consumes tickets in
    // order, so completion of the highest issued ticket covers its prefix.
    uint64_t prev = __atomic_load_n(&q.published, __ATOMIC_RELAXED);
    while (prev < ticket + 1 &&
           !__atomic_compare_exchange_n(&q.published, &prev, ticket + 1, false,
                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
    pending = false;
    bytes -= chunk;
    src = static_cast<char*>(src) + chunk;
    dst = static_cast<char*>(dst) + chunk;
  }
  if (sequence) *sequence = ticket + 1;
}
#endif
}  // namespace sdma_anvil
