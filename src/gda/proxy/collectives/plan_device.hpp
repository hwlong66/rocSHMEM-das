// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "gda/proxy/route_device.hpp"

namespace rocshmem::proxy {

// One WG reuses this plan for eligibility, tiling and transport.
struct WorldAlltoallPlan {
  bool valid;
  int max_local_pe_count;
  int max_batches;
  int source_proxies[ROCSHMEM_PROXY_MAX_PES];  // Target PE -> local source proxy.
  int scratch_batches[ROCSHMEM_PROXY_MAX_PES];  // Target PE -> scratch batch.
  int domain_batches[ROCSHMEM_PROXY_MAX_IPC_DOMAINS];  // Target domain -> global batch count.
  uint64_t direct_sources[ROCSHMEM_PROXY_MAX_PES];  // Target PE -> local input-owner bitmap.
  bool direct_sources_cached;
};

/** @brief Reuse direct-owner decisions across every tile; larger domains use the common classifier. */
__device__ inline bool IsDirectAlltoallSource(const WorldAlltoallPlan &plan, int local_first,
                                              int source, int target) {
  if (plan.direct_sources_cached) {
    return (plan.direct_sources[target] & (uint64_t{1} << (source - local_first))) != 0;
  }

  return !constmem.proxy_route_round_robin &&
      ClassifyProxyTransfer(source, target) == ProxyTransferKind::Rdma;
}

/** @brief Select a source proxy while keeping the destination PE fixed. */
__device__ __forceinline__ int SelectWorldAlltoallSourceProxy(
    int source_ipc_domain_first_pe, int target_ipc_domain_first_pe, int target_pe,
    uint64_t operation_index) {
  const auto route = SelectProxyDataRoute(
      {nullptr, source_ipc_domain_first_pe, WorldProxyIpcDomainEnd(source_ipc_domain_first_pe),
       target_ipc_domain_first_pe, WorldProxyIpcDomainEnd(target_ipc_domain_first_pe),
       -1, target_pe},
      operation_index);

  return route.source_pe;
}

/**
 * @brief Build the WORLD alltoall plan and store outgoing routes for the local IPC domain.
 *
 * local_first is the first WORLD PE in the local IPC domain.
 * Scan all ordered domain pairs to compute common batch counts for WORLD synchronization.
 */
__device__ inline __noinline__ void BuildWorldAlltoallPlan(
    int local_first, uint64_t operation, WorldAlltoallPlan &plan) {
  plan.valid = false;
  plan.direct_sources_cached = false;
  plan.max_local_pe_count = 0;
  plan.max_batches = 0;
  const int domains = constmem.world_proxy_ipc_domain_count;

  if (!constmem.world_proxy_pe_nic_map_available || domains <= 1 ||
      domains > ROCSHMEM_PROXY_MAX_IPC_DOMAINS || constmem.num_pes > ROCSHMEM_PROXY_MAX_PES ||
      WorldProxyIpcDomainEnd(local_first) <= local_first) {
    return;
  }

  // Cache one bit per local input owner for each target PE. For domains larger than 64 PEs,
  // IsDirectAlltoallSource checks each transfer on demand.
  plan.direct_sources_cached =
      WorldProxyIpcDomainEnd(local_first) - local_first <= static_cast<int>(sizeof(uint64_t) * 8);
  for (int pe = 0; pe < constmem.num_pes; pe++) {
    plan.source_proxies[pe] = -1;
    plan.scratch_batches[pe] = -1;
    plan.direct_sources[pe] = 0;
  }

  for (int domain = 0; domain < domains; domain++) {
    const int first = constmem.world_proxy_ipc_domain_first_pes[domain];
    const int end = WorldProxyIpcDomainEnd(first);
    // Use the largest domain as the scratch row width so all PEs compute the same tile capacity.
    plan.max_local_pe_count = max(plan.max_local_pe_count, end - first);
    plan.domain_batches[domain] = 0;
  }

  int proxy_load[ROCSHMEM_PROXY_MAX_PES];

  for (int source = 0; source < domains; source++) {
    const int source_first = constmem.world_proxy_ipc_domain_first_pes[source];
    const int source_end = WorldProxyIpcDomainEnd(source_first);

    for (int target = 0; target < domains; target++) {
      if (source == target) {
        continue;
      }

      // Target domains run sequentially, so each proxy can reuse scratch starting at batch 0.
      for (int pe = source_first; pe < source_end; pe++) {
        proxy_load[pe] = 0;
      }

      const int target_first = constmem.world_proxy_ipc_domain_first_pes[target];
      const int target_end = WorldProxyIpcDomainEnd(target_first);

      for (int pe = target_first; pe < target_end; pe++) {
        // Keep the destination PE fixed and select a source proxy for contributions that need staging.
        const int proxy = SelectWorldAlltoallSourceProxy(source_first, target_first, pe, operation);

        if (proxy < source_first || proxy >= source_end) {
          return;
        }

        // Scratch is indexed by [batch][source slot], with no target PE dimension.
        // If PE2 serves PE4 and PE5, assign them batches 0 and 1. Other proxies can also use batch 0.
        const int batch = proxy_load[proxy]++;
        // The busiest proxy across all source domains sets the batch count for this target domain.
        // The maximum batch count across target domains bounds the tile capacity.
        plan.domain_batches[target] = max(plan.domain_batches[target], batch + 1);
        plan.max_batches = max(plan.max_batches, batch + 1);

        // Each source domain may choose a different proxy for pe. Keep only the local assignment.
        if (source_first == local_first) {
          plan.source_proxies[pe] = proxy;
          plan.scratch_batches[pe] = batch;

          if (source_end - source_first <= static_cast<int>(sizeof(uint64_t) * 8)) {
            // Bit (owner - source_first) marks a direct sender. The proxy skips that contribution
            // during both staging and sending. Round-robin routing sends all contributions via the proxy.
            for (int owner = source_first; owner < source_end; owner++) {
              if (!constmem.proxy_route_round_robin &&
                  ClassifyProxyTransfer(owner, pe) == ProxyTransferKind::Rdma) {
                plan.direct_sources[pe] |= uint64_t{1} << (owner - source_first);
              }
            }
          }
        }
      }
    }
  }

  plan.valid = plan.max_batches > 0;
}

}  // namespace rocshmem::proxy

#if defined(USE_DAS)

namespace rocshmem {

// Shared proxy route plans.
// Share one type-independent plan across fcollect and both reduction outputs.
__device__ inline __noinline__ const int *GDAContext::internal_build_collective_proxy_plan_wg(GDATeam *team_obj,
                                                                                              uint64_t route_sequence) {
  const auto *info = team_obj->tinfo_wrt_world;
  const auto view = proxy::GetProxyTeamView(team_obj, info->pe_start, info->stride, team_obj->num_pes);
  __shared__ int proxies[ROCSHMEM_PROXY_MAX_IPC_DOMAINS];

  if (is_thread_zero_in_block()) {
    if (constmem.world_proxy_pe_nic_map_available) {
      if (proxy::BuildProxyDomainLanes(view, route_sequence, 1, 1, proxies) == 0) {
        LOGD_ERROR_ABORT("PXN collective has no common compatible-NIC group");
      }
    } else {
      for (int domain = 0; domain < view.ipc_domain_count; domain++) {
        proxies[domain] = proxy::GetValidatedDomainProxy(view.team, view.domain_first(domain));

        if (proxies[domain] < 0) {
          LOGD_ERROR_ABORT("PXN collective has no usable domain data proxy");
        }
      }
    }
  }

  __syncthreads();

  return proxies;
}

// Reuse one owner table for all reduction tiles. Every lane has one distinct
// owner per IPC domain, so simultaneous transfers cannot overwrite scratch.
__device__ inline __noinline__ const int *GDAContext::internal_build_reduction_proxy_plan_wg(GDATeam *team_obj,
                                                                                             uint64_t route_sequence,
                                                                                             int requested_lanes,
                                                                                             int &lanes) {
  const auto *info = team_obj->tinfo_wrt_world;
  const auto view = proxy::GetProxyTeamView(team_obj, info->pe_start, info->stride, team_obj->num_pes);
  __shared__ int owners[ROCSHMEM_PROXY_PLAN_CAPACITY];
  __shared__ int lane_count;

  if (is_thread_zero_in_block()) {
    if (view.ipc_domain_count <= 0 || requested_lanes <= 0 ||
        requested_lanes > ROCSHMEM_PROXY_PLAN_CAPACITY / view.ipc_domain_count) {
      LOGD_ERROR_ABORT("PXN reduction proxy plan exceeds owner capacity");
    }

    if (constmem.world_proxy_pe_nic_map_available) {
      lane_count = proxy::BuildProxyDomainLanes(view, route_sequence, requested_lanes, requested_lanes, owners);

      if (lane_count == 0) {
        LOGD_ERROR_ABORT("PXN reduction has no common compatible-NIC group");
      }
    } else {
      for (int domain = 0; domain < view.ipc_domain_count; domain++) {
        owners[domain * requested_lanes] = proxy::GetValidatedDomainProxy(view.team, view.domain_first(domain));

        if (owners[domain * requested_lanes] < 0) {
          LOGD_ERROR_ABORT("PXN reduction has no usable domain data proxy");
        }
      }

      lane_count = 1;
    }
  }

  __syncthreads();
  lanes = lane_count;

  return owners;
}

// Build one type-independent plan in LDS for the complete WG operation.
__device__ inline __noinline__ const proxy::WorldAlltoallPlan *
GDAContext::internal_build_alltoall_proxy_plan_wg(GDATeam *team_obj, int source_ipc_domain_first_pe) {
  __shared__ proxy::WorldAlltoallPlan plan;

  if (is_thread_zero_in_block()) {
    proxy::BuildWorldAlltoallPlan(
        source_ipc_domain_first_pe, team_obj->proxy_data_route_sequence + team_obj->pool_index_, plan);
  }

  __syncthreads();

  return &plan;
}

}  // namespace rocshmem

#endif  // USE_DAS
