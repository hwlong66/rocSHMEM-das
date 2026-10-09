#include "constmem.hpp"
#include "backend_bc.hpp"
#include "envvar.hpp"
#include "device_module_registry.hpp"
#if defined(USE_GDA)
#include "gda/backend_gda.hpp"
#endif

/**
 * @file constmem.cpp
 */

namespace rocshmem {

extern Backend *backend;

void init_constant_memory(void) {
  std::string envstr;
  constmem_t constmem_values;

  memset(&constmem_values, 0, sizeof(constmem_t));

  envstr = envvar::gda::alltoallv_wg_algo;

  if (envstr.empty() || envstr.find("GET") != std::string::npos) {
    constmem_values.alltoall_wg_algo = gda::ALLTOALLV_WG_ALGO_GET;
  } else {
    constmem_values.alltoall_wg_algo = gda::ALLTOALLV_WG_ALGO_COPY;
  }

  constmem_values.my_pe = backend->getMyPE();
  constmem_values.num_pes = backend->getNumPEs();

  constmem_values.ipc_first_pe = backend->ipcImpl.ipc_first_pe;
  constmem_values.ipc_stride = backend->ipcImpl.ipc_stride;
  // ipc_shm_size == 0 means IPC disabled (fast early return on device).
  // Non-zero when IPC is available, regardless of stride pattern.
  constmem_values.ipc_shm_size = (backend->ipcImpl.pes_with_ipc_avail != nullptr)
                                 ? backend->ipcImpl.shm_size : 0;

  
#if defined(USE_SDMA)
  constmem_values.ipc_sdma_threshold =
      static_cast<bool>(envvar::sdma::enabled)
          ? static_cast<size_t>(envvar::sdma::threshold)
          : SDMA_THRESHOLD_DISABLED;
#else
  constmem_values.ipc_sdma_threshold = SDMA_THRESHOLD_DISABLED;
#endif

  constmem_values.heap_base =
      reinterpret_cast<uintptr_t>(backend->heap.get_local_heap_base());
  constmem_values.heap_size = backend->heap.get_size();

  constmem_values.backend_type = backend->get_type();
#if defined(USE_GDA)
  if (constmem_values.backend_type == BackendType::GDA_BACKEND) {
    constmem_values.gda_provider = static_cast<GDABackend*>(backend)->get_gda_provider();
    constmem_values.inline_threshold = GDABackend::get_inline_threshold(constmem_values.gda_provider);
    LOG_TRACE("GDA RDMA WRITE inline threshold: %u bytes",
              static_cast<unsigned>(constmem_values.inline_threshold));
    constmem_values.pxn_enabled = !envvar::disable_pxn;
    constmem_values.proxy_route_round_robin = constmem_values.pxn_enabled &&
        static_cast<std::string>(envvar::pxn_route_policy) == "proxy";
    constmem_values.world_proxy_sync_available = static_cast<GDABackend*>(backend)->world_proxy_sync_available();
    constmem_values.world_proxy_aligned_data_available = static_cast<GDABackend*>(backend)->world_proxy_aligned_data_available();
    const auto& sync_proxies = static_cast<GDABackend*>(backend)->world_proxy_sync_pes();
    for (size_t i = 0; i < sync_proxies.size(); i++) {
      constmem_values.world_proxy_sync_pes[i] = sync_proxies[i];
    }
    const auto& ipc_domain_first_pes = static_cast<GDABackend*>(backend)->world_proxy_ipc_domain_first_pes();
    constmem_values.world_proxy_ipc_domain_count = static_cast<int>(ipc_domain_first_pes.size());
    for (size_t i = 0; i < ipc_domain_first_pes.size(); i++) {
      constmem_values.world_proxy_ipc_domain_first_pes[i] = ipc_domain_first_pes[i];
    }
    auto* gda_backend = static_cast<GDABackend*>(backend);
    constmem_values.proxy_network_planes_enabled = gda_backend->proxy_network_planes().configured;
    const auto& plane_ids = gda_backend->proxy_nic_plane_ids();
    for (size_t i = 0; i < plane_ids.size(); i++) {
      constmem_values.proxy_nic_plane_ids[i] = plane_ids[i];
    }
    constmem_values.world_proxy_nic_layout_available = gda_backend->world_proxy_nic_layout_available();
    constmem_values.world_proxy_nic_name_count = gda_backend->world_proxy_nic_name_count();
    const auto& pe_nic_name_ids = gda_backend->world_proxy_pe_nic_name_ids();
    for (size_t i = 0; i < pe_nic_name_ids.size(); i++) {
      constmem_values.world_proxy_pe_nic_name_ids[i] = pe_nic_name_ids[i];
    }
  }
#endif

  CHECK_HIP(hipMemcpyToSymbol(HIP_SYMBOL(constmem), &constmem_values, sizeof(constmem_t)));
  sync_device_modules();
}

}  // namespace rocshmem

/**
 * @brief Exported C function for GIN QP factory to initialize __constant__ constmem.
 *
 * Lives in librocshmem.a so HIP_SYMBOL(constmem) resolves via device linking.
 * Callable from librccl.so via -rdynamic symbol export.
 *
 * @param[in] provider GDA provider enumerator from rocshmem::gda::provider / rocshmem::GDAProvider.
 * @param[in] rank Rank of this PE.
 */
extern "C" void rocshmem_gin_init_constmem(int provider, int rank) {
  using namespace rocshmem;

  // Initialize constmem.gda_provider for QP device dispatch
  GDAProvider gda_prov = static_cast<GDAProvider>(provider);
  constmem_t* cm_addr{nullptr};
  if (hipGetSymbolAddress(reinterpret_cast<void**>(&cm_addr),
                          HIP_SYMBOL(constmem)) == hipSuccess) {
    CHECK_HIP(hipMemcpy(&cm_addr->gda_provider, &gda_prov, sizeof(gda_prov), hipMemcpyDefault));
#if defined(USE_GDA)
    const auto threshold = GDABackend::get_inline_threshold(gda_prov);
    CHECK_HIP(hipMemcpy(&cm_addr->inline_threshold, &threshold, sizeof(threshold), hipMemcpyDefault));
#endif
  }

  // Initialize logd_constants for device-side error reporting
  log_pe_number = rank;
  uint32_t log_flags = 0;
  if (envvar::log_flags.show_error) log_flags |= logd_constants::SHOW_ERROR;
  if (envvar::log_flags.show_warn)  log_flags |= logd_constants::SHOW_WARN;
  if (envvar::log_flags.show_info)  log_flags |= logd_constants::SHOW_INFO;
  if (envvar::log_flags.show_trace) log_flags |= logd_constants::SHOW_TRACE;
  if (envvar::log_flags.show_color) log_flags |= logd_constants::SHOW_COLOR;
  struct logd_constants host_logd{rank, log_flags};
  struct logd_constants* logd_addr{nullptr};
  if (hipGetSymbolAddress(reinterpret_cast<void**>(&logd_addr),
                          HIP_SYMBOL(logd_constants)) == hipSuccess) {
    CHECK_HIP(hipMemcpy(logd_addr, &host_logd, sizeof(host_logd), hipMemcpyDefault));
  }
}
