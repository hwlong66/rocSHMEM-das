// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "gda/backend_gda.hpp"
#include "gda/debug_gda.hpp"
#include "util.hpp"

namespace rocshmem {

void* GDABackend::shca_dv_dlopen() {
  void* dv_handle{nullptr};
  dv_handle = dlopen("libshca.so", RTLD_NOW);
  if (!dv_handle) {
    LOG_TRACE("Could not open libshca.so. Returning");
  }
  return dv_handle;
}

int GDABackend::shca_dv_dl_init() {
  shcadv_handle_ = shca_dv_dlopen();
  if (!shcadv_handle_)
    return ROCSHMEM_ERROR;

  DLSYM_HELPER(shcadv, shca_dv_, shcadv_handle_, init_obj);
  return ROCSHMEM_SUCCESS;
}

}  // namespace rocshmem
