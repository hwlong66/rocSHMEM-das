// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>

#include "gda/ibv_wrapper.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <utility>

namespace rocshmem::proxy {

struct OnesidedProxyArgs {
  GDAContext *context;
  OnesidedProxySlot *slots;  // Local inbox array indexed by issuer IPC rank.
  OnesidedProxyControl *control;  // Shared stop flag and completion count.
  int domain_size;  // Number of PEs in the worker's IPC domain, including itself.
  size_t chunk_bytes;  // Active staging size, bounded by the worker buffer capacity.
};

struct OnesidedProxyWorker {
  hsa_queue_t *queue{nullptr};
  hsa_signal_t complete{};  // Signals exit of the worker kernel.
  void *kernarg{nullptr};   // Mapped storage for the HSA kernel arguments.
  OnesidedProxyControl *control{nullptr};  // Shared stop flag and completion count.
};

/**
 * @brief Report the named HSA operation and terminate if it failed.
 */
inline void CheckOnesidedHsa(hsa_status_t status, const char *operation) {
  if (status == HSA_STATUS_SUCCESS) return;

  const char *reason = nullptr;
  hsa_status_string(status, &reason);
  LOG_ERROR_EXIT("PXN one-sided %s failed: %s", operation, reason ? reason : "unknown HSA error");
}

/**
 * @brief Find the HSA GPU agent matching the HIP device PCI address.
 * @param agent The current agent supplied by hsa_iterate_agents().
 * @param data HIP device properties and the output slot for the matching agent.
 * @return HSA_STATUS_INFO_BREAK when matched, HSA_STATUS_SUCCESS to continue,
 * or the error returned by an HSA query.
 */
inline hsa_status_t FindOnesidedAgent(hsa_agent_t agent, void *data) {
  auto &match = *static_cast<std::pair<const hipDeviceProp_t *, hsa_agent_t> *>(data);
  hsa_device_type_t type{};
  auto status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status != HSA_STATUS_SUCCESS || type != HSA_DEVICE_TYPE_GPU) return status;

  uint32_t bdf = 0;
  uint32_t domain = 0;
  status = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf);
  if (status != HSA_STATUS_SUCCESS) return status;

  status = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &domain);
  if (status != HSA_STATUS_SUCCESS) return status;

  // BDF packs bus in bits [15:8] and device in bits [7:3]. HSA reports
  // the PCI domain separately.
  const auto &device = *match.first;
  if (domain == static_cast<uint32_t>(device.pciDomainID) &&
      ((bdf >> 8) & 0xff) == static_cast<uint32_t>(device.pciBusID) &&
      ((bdf >> 3) & 0x1f) == static_cast<uint32_t>(device.pciDeviceID)) {
    match.second = agent;
    return HSA_STATUS_INFO_BREAK;
  }

  return HSA_STATUS_SUCCESS;
}

/**
 * @brief Dispatch the worker from the loaded HIP image on an independent HSA queue.
 */
inline OnesidedProxyWorker *StartOnesidedProxy(
    void *module_anchor, GDAContext *context, OnesidedProxySlot *slots, int domain_size) {
  const size_t chunk_bytes = envvar::pxn_onesided_chunk_size;
  if (chunk_bytes < kOnesidedProxyChunk || chunk_bytes > kOnesidedProxyMaxChunk ||
      chunk_bytes % 16 != 0) {
    LOG_ERROR_EXIT("PXN_ONESIDED_CHUNK_SIZE must be a multiple of 16 between %zu and %zu",
                   kOnesidedProxyChunk, kOnesidedProxyMaxChunk);
  }
  int current_device = -1;
  hipDeviceProp_t device{};
  CHECK_HIP(hipGetDevice(&current_device));
  CHECK_HIP(hipGetDeviceProperties(&device, current_device));
  const size_t worker_waves = envvar::pxn_onesided_worker_waves;
  if (worker_waves == 0 || worker_waves > 8 ||
      worker_waves > static_cast<size_t>(device.maxThreadsPerBlock / device.warpSize)) {
    LOG_ERROR_EXIT("PXN_ONESIDED_WORKER_WAVES must be between 1 and 8 and fit the device workgroup limit");
  }

  // Match by PCI address because HIP device ordinals can be filtered or reordered.
  std::pair<const hipDeviceProp_t *, hsa_agent_t> match{&device, {}};
  const auto match_status = hsa_iterate_agents(FindOnesidedAgent, &match);
  if (match_status != HSA_STATUS_INFO_BREAK) {
    CheckOnesidedHsa(match_status, "find HIP device agent");
    LOG_ERROR_EXIT("PXN one-sided cannot locate HSA agent for HIP device %d", current_device);
  }
  const auto agent = match.second;

  // Resolve the worker in the HIP image that owns the GDA device globals.
  hsa_ven_amd_loader_1_00_pfn_t loader{};
  CheckOnesidedHsa(hsa_system_get_major_extension_table(
      HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader), &loader), "query loader extension");
  if (!loader.hsa_ven_amd_loader_query_executable) {
    LOG_ERROR_EXIT("PXN one-sided requires HSA loaded executable lookup");
  }

  hsa_executable_t executable{};
  CheckOnesidedHsa(loader.hsa_ven_amd_loader_query_executable(module_anchor, &executable),
              "find HIP executable");

  hsa_executable_symbol_t kernel{};
  CheckOnesidedHsa(hsa_executable_get_symbol_by_name(
      executable, "rocshmem_pxn_onesided_worker.kd", &agent, &kernel), "get worker kernel");

  // Use the loaded kernel metadata for the AQL descriptor and segment sizes.
  hsa_kernel_dispatch_packet_t packet{};
  uint32_t kernarg_size = 0;
  CheckOnesidedHsa(hsa_executable_symbol_get_info(kernel,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_size), "get kernarg size");
  CheckOnesidedHsa(hsa_executable_symbol_get_info(kernel,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &packet.kernel_object), "get worker descriptor");
  CheckOnesidedHsa(hsa_executable_symbol_get_info(kernel,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &packet.private_segment_size),
      "get private segment size");
  CheckOnesidedHsa(hsa_executable_symbol_get_info(kernel,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &packet.group_segment_size),
      "get group segment size");

  if (kernarg_size < sizeof(OnesidedProxyArgs)) LOG_ERROR_EXIT("Invalid PXN one-sided kernarg size");

  // Keep the argument block and stop flag mapped until the worker exits.
  auto *worker = new OnesidedProxyWorker;
  CHECK_HIP(hipHostMalloc(&worker->kernarg, kernarg_size, hipHostMallocMapped));
  CHECK_HIP(hipHostMalloc(&worker->control, sizeof(*worker->control), hipHostMallocMapped));
  *worker->control = {};

  OnesidedProxyControl *device_control = nullptr;
  CHECK_HIP(hipHostGetDevicePointer(reinterpret_cast<void **>(&device_control), worker->control, 0));
  const OnesidedProxyArgs args{context, slots, device_control, domain_size, chunk_bytes};

  // Zero the full kernarg segment, including bytes beyond the explicit arguments.
  std::memset(worker->kernarg, 0, kernarg_size);
  std::memcpy(worker->kernarg, &args, sizeof(args));
  CHECK_HIP(hipHostGetDevicePointer(&packet.kernarg_address, worker->kernarg, 0));

  // Start with the dispatch pending. HSA decrements the signal when it exits.
  CheckOnesidedHsa(hsa_signal_create(1, 0, nullptr, &worker->complete), "create completion signal");

  // Use a raw HSA queue so HIP stream synchronization can finish while the worker polls.
  CheckOnesidedHsa(hsa_queue_create(agent, 64, HSA_QUEUE_TYPE_MULTI,
      [](hsa_status_t status, hsa_queue_t *, void *) { CheckOnesidedHsa(status, "worker queue"); },
      nullptr, UINT32_MAX, UINT32_MAX, &worker->queue), "create progress queue");

  // Thread zero polls inboxes; the whole workgroup stages and writes back payloads.
  packet.setup = 1;
  packet.workgroup_size_x = device.warpSize * worker_waves;
  packet.grid_size_x = packet.workgroup_size_x * kInboxCount;
  packet.workgroup_size_y = packet.workgroup_size_z = 1;
  packet.grid_size_y = packet.grid_size_z = 1;
  // Code object V5 reads launch dimensions from its implicit kernarg record,
  // rather than only from AQL. Keep that record consistent with this packet.
  constexpr size_t implicit_args_v5_bytes = 256;
  if (kernarg_size == sizeof(args) + implicit_args_v5_bytes) {
    struct LaunchDimensions {
      uint32_t block_count[3];
      uint16_t group_size[3];
      uint16_t remainder[3];
    };
    static_assert(sizeof(LaunchDimensions) == 24);
    const LaunchDimensions dimensions{{kInboxCount, 1, 1},
        {packet.workgroup_size_x, packet.workgroup_size_y, packet.workgroup_size_z}, {0, 0, 0}};
    std::memcpy(static_cast<char *>(worker->kernarg) + sizeof(args),
                &dimensions, sizeof(dimensions));
  }
  packet.completion_signal = worker->complete;

  // Reserve a ring entry and fill it before making the dispatch visible.
  const uint64_t index = hsa_queue_add_write_index_relaxed(worker->queue, 1);
  auto &entry = static_cast<hsa_kernel_dispatch_packet_t *>(worker->queue->base_address)
      [index % worker->queue->size];
  entry = packet;

  const uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

  // Publish the packet header only after all other dispatch fields are set.
  __atomic_store_n(&entry.header, header, __ATOMIC_RELEASE);
  hsa_signal_store_screlease(worker->queue->doorbell_signal, index);

  return worker;
}

/**
 * @brief Stop the worker, wait for dispatch completion, and release host resources.
 */
inline uint64_t StopOnesidedProxy(OnesidedProxyWorker *worker) {
  __atomic_store_n(&worker->control->stop, 1u, __ATOMIC_RELEASE);
  hsa_signal_wait_scacquire(worker->complete, HSA_SIGNAL_CONDITION_EQ,
                            0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);

  CheckOnesidedHsa(hsa_queue_destroy(worker->queue), "destroy progress queue");
  CheckOnesidedHsa(hsa_signal_destroy(worker->complete), "destroy completion signal");

  uint64_t completed = 0;
  for (auto count : worker->control->completed) completed += count;
  CHECK_HIP(hipHostFree(worker->control));
  CHECK_HIP(hipHostFree(worker->kernarg));
  delete worker;

  return completed;
}

}  // namespace rocshmem::proxy

namespace rocshmem {

/**
 * @brief Allocate symmetric inboxes and a device route table for eligible layouts.
 */
void GDABackend::allocate_onesided_proxy() {
  if (!envvar::disable_pxn && world_proxy_pe_nic_map_available() &&
      world_proxy_ipc_domain_first_pes().size() > 1 &&
      world_proxy_ipc_domain_first_pes().size() < static_cast<size_t>(num_pes)) {
    // Each PE has one candidate. Use the largest IPC domain size
    // to keep inbox allocations symmetric across all PEs.
    std::map<int, int> domain_sizes;
    int capacity = 0;
    for (const auto &candidate : proxy_routing_state_.candidates) {
      capacity = std::max(capacity, ++domain_sizes[candidate.ipc_domain_first_pe]);
    }
    if (capacity < ipcImpl.shm_size) LOG_ERROR_EXIT("PXN inbox capacity below IPC domain size");

    const size_t inbox_bytes = sizeof(proxy::OnesidedProxySlot) * capacity * proxy::kInboxCount;
    const size_t bytes = inbox_bytes + 2 * proxy::kOnesidedProxyMaxChunk * proxy::kInboxCount;
    heap.malloc(reinterpret_cast<void **>(&onesided_proxy_slots_), bytes);
    if (!onesided_proxy_slots_) LOG_ERROR_EXIT("Cannot allocate PXN one-sided inbox");
    CHECK_HIP(hipMemset(onesided_proxy_slots_, 0, bytes));

    CHECK_HIP(hipMalloc(&onesided_device_routes_, num_pes * sizeof(int)));
  }
}

/**
 * @brief Build routes after topology publication and start workers on proxy-capable PEs.
 */
void GDABackend::setup_onesided_proxy() {
  if (!onesided_proxy_slots_) return;

  constexpr int threads = 64;
  hipLaunchKernelGGL(build_onesided_proxy_routes, dim3((num_pes + threads - 1) / threads),
                    dim3(threads), 0, hipStreamPerThread, onesided_device_routes_);
  CHECK_HIP(hipGetLastError());
  CHECK_HIP(hipStreamSynchronize(hipStreamPerThread));

  // Host contexts use the same route decisions as device contexts.
  onesided_host_routes_.resize(num_pes);
  CHECK_HIP(hipMemcpy(onesided_host_routes_.data(), onesided_device_routes_,
                      num_pes * sizeof(int), hipMemcpyDeviceToHost));

  if (ipcImpl.shm_size >= 2) {
    // A local key belongs to one protection domain. Keep staging for multi-NIC QPs.
    if (envvar::pxn_onesided_ipc_mr && num_nics_ == 1) {
      std::vector<char *> bases(ipcImpl.shm_size);
      CHECK_HIP(hipMemcpy(bases.data(), ipcImpl.ipc_bases, bases.size() * sizeof(char *),
                          hipMemcpyDeviceToHost));
      for (int rank = 0; rank < ipcImpl.shm_size; ++rank) {
        if (rank == ipcImpl.shm_rank || !bases[rank]) continue;
        auto *mr = ibv.reg_mr(nic_devices_[0].pd_orig, bases[rank], heap.get_size(),
                              IBV_ACCESS_LOCAL_WRITE);
        if (!mr) continue;
        onesided_peer_mrs_.push_back(mr);
        for (unsigned shard = 0; shard < proxy::kInboxCount; ++shard) {
          auto &slot = onesided_proxy_slots_[rank * proxy::kInboxCount + shard];
          CHECK_HIP(hipMemcpy(&slot.peer_lkey, &mr->lkey, sizeof(mr->lkey), hipMemcpyHostToDevice));
        }
      }
      LOG_INFO("PXN PE %d registered %zu peer heaps", my_pe, onesided_peer_mrs_.size());
    }

    void *module_anchor = nullptr;
    CHECK_HIP(hipGetSymbolAddress(&module_anchor, HIP_SYMBOL(constmem)));

    onesided_proxy_worker_ = proxy::StartOnesidedProxy(module_anchor,
        static_cast<GDAContext *>(default_context_proxy_.get()), onesided_proxy_slots_, ipcImpl.shm_size);
    LOG_INFO("PXN one-sided worker started on PE %d", my_pe);
  }

  // All issuers must see initialized routes and started proxy workers.
  rte_barrier();
}

/**
 * @brief Stop the worker before releasing its route table and symmetric inbox.
 */
void GDABackend::cleanup_onesided_proxy() {
  if (!onesided_proxy_slots_) return;

  if (onesided_proxy_worker_) {
    const auto completed = proxy::StopOnesidedProxy(onesided_proxy_worker_);
    LOG_INFO("PXN one-sided worker on PE %d completed %llu requests", my_pe,
             static_cast<unsigned long long>(completed));
  }

  for (auto *mr : onesided_peer_mrs_) {
    if (ibv.dereg_mr(mr)) LOG_ERROR_EXIT("Cannot deregister PXN peer heap");
  }
  onesided_peer_mrs_.clear();
  CHECK_HIP(hipFree(onesided_device_routes_));
  heap.free(onesided_proxy_slots_);
}

}  // namespace rocshmem
