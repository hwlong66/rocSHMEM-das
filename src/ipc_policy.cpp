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

#include "ipc_policy.hpp"

#include <algorithm>
#include <numeric>
#include "memory/p2p_internode.hpp"
#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "memory/default_allocator.hpp"
#include "backend_bc.hpp"
#include "context_incl.hpp"
#include "envvar.hpp"
#include "util.hpp"
#include "log.hpp"
#include "sdma_policy.hpp"
#include "memfabric/pod_detection.hpp"

namespace rocshmem {

namespace {

int getMnvlPesPerSupernode() {
  const int num_pes = envvar::ipc_mnvl_npes;
  if (num_pes != 4 && num_pes != 16 && num_pes != 32) {
    fprintf(stderr,
            "ROCSHMEM_IPC_MNVL_NPES must be one of 4, 16, or 32 (got %d)\n",
            num_pes);
    abort();
  }
  return num_pes;
}

std::vector<int> getMnvlRanks(int my_pe, int num_pes) {
  const int mnvl_npes = getMnvlPesPerSupernode();
  const int first_pe = (my_pe / mnvl_npes) * mnvl_npes;
  const int last_pe = std::min(first_pe + mnvl_npes, num_pes);
  std::vector<int> ranks(last_pe - first_pe);
  std::iota(ranks.begin(), ranks.end(), first_pe);
  return ranks;
}

template <typename ExchangeHandles>
void initMnvlHeap(IpcOnImpl &ipc, int my_pe, int num_pes, char *local_base,
                  ExchangeHandles exchange_handles) {
  const auto ranks = getMnvlRanks(my_pe, num_pes);
  ipc.shm_size = ranks.size();
  ipc.shm_rank = my_pe - ranks.front();

  std::vector<hsa_ext_rpc_memory_t> handles(ipc.shm_size);
  CHECK_HIP(p2pExportInterNodeBuffer(local_base, ipc.heap_size, &handles[ipc.shm_rank]));
  exchange_handles(handles.data(), sizeof(handles[0]), ranks);

  CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc.ipc_bases),
                      ranks.size() * sizeof(*ipc.ipc_bases)));
  int device;
  CHECK_HIP(hipGetDevice(&device));
  CHECK_HIP(p2pImportInterNodeBuffers(handles.data(), ipc.shm_size, ipc.shm_rank,
                                     device, local_base, ipc.ipc_bases));

  if (!(envvar::disable_mixed_ipc || envvar::ro::disable_ipc || envvar::disable_ipc)) {
    ipc.ipcDetectPattern(ranks.data(), ipc.shm_size);
    const size_t bytes = ranks.size() * sizeof(int);
    CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc.pes_with_ipc_avail), bytes));
    CHECK_HIP(hipMemcpy(ipc.pes_with_ipc_avail, ranks.data(), bytes, hipMemcpyHostToDevice));
  }
}

}  // namespace

__host__ void IpcOnImpl::ipcHostInit(int my_pe, const HEAP_BASES_T &heap_bases,
                                     MPI_Comm thread_comm, size_t allocation_size) {
  mnvl_enabled = allocation_size != 0 && envvar::ipc_mnvl == 1;
  heap_size = allocation_size;
  if (mnvl_enabled) {
    int num_pes = 0;
    mpilib_ftable_.Comm_size(thread_comm, &num_pes);
    initMnvlHeap(*this, my_pe, num_pes, heap_bases[my_pe],
                 [thread_comm, my_pe](hsa_ext_rpc_memory_t *handles, size_t handle_size,
                                           const std::vector<int> &ranks) {
                   MPI_Comm mnvl_comm;
                   mpilib_ftable_.Comm_split(thread_comm, ranks.front(), my_pe, &mnvl_comm);
                   mpilib_ftable_.Allgather(MPI_IN_PLACE, handle_size, MPI_CHAR,
                                           handles, handle_size, MPI_CHAR, mnvl_comm);
                   mpilib_ftable_.Comm_free(&mnvl_comm);
                 });
    return;
  }
  MPI_Comm shmcomm;
  std::vector<int> ipc_ranks;

  // Check if we should use pod-based detection (for VMM Fabric allocator)
  HIPAllocator *allocator = get_default_allocator();
  bool use_pod_detection = (allocator->get_type() == AllocatorTypeVMMFabric);

  if (use_pod_detection) {
    // Use pod-based detection
    PodIds localPodIds = detectLocalPodIds();
    if (IS_PODIDS_ZERO(localPodIds)) {
      printf("Could not detect local Pod ID. Please use a different heap allocator\n");
      abort();
    }

    // Get communicator info
    int all_ranks;
    mpilib_ftable_.Comm_size(thread_comm, &all_ranks);
    int my_rank;
    mpilib_ftable_.Comm_rank(thread_comm, &my_rank);

    // AllGather pod IDs across all ranks
    std::vector<PodIds> allPodIds(all_ranks);
    mpilib_ftable_.Allgather(&localPodIds, sizeof(PodIds), MPI_CHAR,
                            allPodIds.data(), sizeof(PodIds), MPI_CHAR, thread_comm);

    // Match IPC-capable ranks
    ipc_ranks = matchIpcCapableRanks(my_rank, allPodIds);
    shm_size = ipc_ranks.size();
    shm_rank = std::find(ipc_ranks.begin(), ipc_ranks.end(), my_rank) - ipc_ranks.begin();

    // Create a group and communicator from IPC-capable ranks
    MPI_Group thread_grp, ipc_grp;
    mpilib_ftable_.Comm_group(thread_comm, &thread_grp);
    mpilib_ftable_.Group_incl(thread_grp, ipc_ranks.size(), ipc_ranks.data(), &ipc_grp);
    mpilib_ftable_.Comm_create_group(thread_comm, ipc_grp, 0, &shmcomm);
    mpilib_ftable_.Group_free(&ipc_grp);
    mpilib_ftable_.Group_free(&thread_grp);
  } else {
    // Fallback to MPI_COMM_TYPE_SHARED (original implementation)
    mpilib_ftable_.Comm_split_type(thread_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                                   &shmcomm);

    /*
     * Figure out how many local process there are.
     */
    int Shm_size;
    mpilib_ftable_.Comm_size(shmcomm, &Shm_size);
    shm_size = Shm_size;

    /*
     * Figure out how this process' rank among local processes.
     */
    mpilib_ftable_.Comm_rank(shmcomm, &shm_rank);
  }

  /*
   * Allocate a host-side c-array to hold the IPC handles.
   */
  HIPIpcHandleVec *vec_ipc_handle = allocator->AllocateIpcHandleVec(shm_size);

  /*
   * Call into the hip runtime to get an IPC handle for my symmetric
   * heap and store that IPC handle into the host-side c-array which was
   * just allocated.
   */
  char *base_heap = heap_bases[my_pe];
  CHECK_HIP(allocator->GetIpcHandle(base_heap, vec_ipc_handle->GetHandleVecElem(shm_rank)));

  /*
   * Do an all-to-all exchange with each local processing element to
   * share the symmetric heap IPC handles.
   */
  size_t ipc_handle_size = allocator->GetIpcHandleSize();
  mpilib_ftable_.Allgather(MPI_IN_PLACE, ipc_handle_size, MPI_CHAR,
                           vec_ipc_handle->GetHandleVecElem(0), ipc_handle_size, MPI_CHAR, shmcomm);

  /*
   * Allocate device-side array to hold the IPC symmetric heap base
   * addresses.
   */
  char **ipc_base;
  CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc_base),
                      shm_size * sizeof(char **)));

  /*
   * For all local processing elements, initialize the device-side array
   * with the IPC symmetric heap base addresses.
   */
  for (int i = 0; i < shm_size; i++) {
    if (i != shm_rank) {
      void **ipc_base_uncast = reinterpret_cast<void **>(&ipc_base[i]);
      CHECK_HIP(allocator->OpenIpcHandle(ipc_base_uncast,
                                         vec_ipc_handle->GetHandleVecElem(i)));
    } else {
      ipc_base[i] = base_heap;
    }
  }

  /*
   * Set member variables used by subsequent method calls.
   */
  ipc_bases = ipc_base;

  /*
   * Free the host-side memory used to exchange the symmetric heap base
   * addresses.
   */
  delete vec_ipc_handle;

  if (envvar::ro::disable_ipc || envvar::disable_ipc) {
    if (0 == my_pe) {
      LOG_WARN("ROCSHMEM_RO_DISABLE_IPC and RO_DISABLE_IPC environment variables have been deprecated."
               "Please use ROCSHMEM_DISABLE_MIXED_IPC as a replacement.");
    }
  }
  auto disable_ipc = envvar::disable_mixed_ipc || envvar::ro::disable_ipc || envvar::disable_ipc;
  if (!disable_ipc) {
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&pes_with_ipc_avail), shm_size * sizeof(int)));

    if (use_pod_detection) {
      // In pod detection path, ipc_ranks already contains global ranks
      ipcDetectPattern(ipc_ranks.data(), shm_size);
      CHECK_HIP(hipMemcpy(pes_with_ipc_avail, ipc_ranks.data(), shm_size * sizeof(int), hipMemcpyHostToDevice));
    } else {
      // In fallback path, need to translate from shmcomm ranks to thread_comm ranks
      MPI_Group thread_grp;
      MPI_Group shm_grp;
      int *host_pes_with_ipc_avail = new int[shm_size];

      mpilib_ftable_.Comm_group(thread_comm, &thread_grp);
      mpilib_ftable_.Comm_group(shmcomm, &shm_grp);
      int *seqranks = new int[shm_size];
      for(int i = 0; i < shm_size; i++)
        seqranks[i] = i;
      mpilib_ftable_.Group_translate_ranks(shm_grp, shm_size, seqranks, thread_grp, host_pes_with_ipc_avail);
      ipcDetectPattern(host_pes_with_ipc_avail, shm_size);
      CHECK_HIP(hipMemcpy(pes_with_ipc_avail, host_pes_with_ipc_avail, shm_size * sizeof(int), hipMemcpyHostToDevice));
      // since we delete host_pes_with_ipc_avail, want to make sure the data transfer is complete
      CHECK_HIP(hipStreamSynchronize(0));

      delete [] host_pes_with_ipc_avail;
      delete [] seqranks;
      mpilib_ftable_.Group_free(&shm_grp);
      mpilib_ftable_.Group_free(&thread_grp);
    }
  }
}

__host__ void IpcOnImpl::ipcHostInit(int my_pe, const HEAP_BASES_T &heap_bases,
                                     TcpBootstrap *bootstr, size_t allocation_size) {
  mnvl_enabled = allocation_size != 0 && envvar::ipc_mnvl == 1;
  heap_size = allocation_size;
  if (mnvl_enabled) {
    initMnvlHeap(*this, my_pe, bootstr->getNranks(), heap_bases[my_pe],
                 [bootstr](hsa_ext_rpc_memory_t *handles, size_t handle_size,
                           const std::vector<int> &ranks) {
                   bootstr->groupAllGather(handles, handle_size, ranks);
                 });
    return;
  }
  // Check if we should use pod-based detection (for VMM Fabric allocator)
  HIPAllocator *allocator = get_default_allocator();
  bool use_pod_detection = (allocator->get_type() == AllocatorTypeVMMFabric);

  // For VMM_FABRIC, use pod-based IPC capability detection; otherwise use local ranks
  auto shm_ranks = use_pod_detection ? bootstr->getIpcCapableRanks() : bootstr->getLocalRanks();
  shm_size = shm_ranks.size();
  if (shm_size == 0) {
    printf("Error in detecting IPC / shared memory rank, shm_size is 0\n");
    abort();
  }
  shm_rank = std::find(shm_ranks.begin(), shm_ranks.end(), my_pe) - shm_ranks.begin();

  /*
   * Allocate a host-side c-array to hold the IPC handles.
   */
  HIPIpcHandleVec *vec_ipc_handle = allocator->AllocateIpcHandleVec(shm_size);

  /*
   * Call into the hip runtime to get an IPC handle for my symmetric
   * heap and store that IPC handle into the host-side c-array which was
   * just allocated.
   */
  char *base_heap = heap_bases[my_pe];
  CHECK_HIP(allocator->GetIpcHandle(base_heap, vec_ipc_handle->GetHandleVecElem(shm_rank)));

  /*
   * Do an all-to-all exchange with each local processing element to
   * share the symmetric heap IPC handles.
   */
  size_t ipc_handle_size = allocator->GetIpcHandleSize();
  bootstr->groupAllGather(vec_ipc_handle->GetHandleVecElem(0), ipc_handle_size, shm_ranks);

  /*
   * Allocate device-side array to hold the IPC symmetric heap base
   * addresses.
   */
  char **ipc_base;
  CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc_base),
                      shm_size * sizeof(char **)));

  /*
   * For all local processing elements, initialize the device-side array
   * with the IPC symmetric heap base addresses.
   */
  for (int i = 0; i < shm_size; i++) {
    if (i != shm_rank) {
      void **ipc_base_uncast = reinterpret_cast<void **>(&ipc_base[i]);
      CHECK_HIP(allocator->OpenIpcHandle(ipc_base_uncast,
                                         vec_ipc_handle->GetHandleVecElem(i)));
    } else {
      ipc_base[i] = base_heap;
    }
  }

  /*
   * Set member variables used by subsequent method calls.
   */
  ipc_bases = ipc_base;

  /*
   * Free the host-side memory used to exchange the symmetric heap base
   * addresses.
   */
  delete vec_ipc_handle;

  if (envvar::ro::disable_ipc || envvar::disable_ipc) {
    if (0 == my_pe) {
      LOG_WARN("ROCSHMEM_RO_DISABLE_IPC and RO_DISABLE_IPC environment variables have been deprecated."
               "Please use ROCSHMEM_DISABLE_MIXED_IPC as a replacement.");
    }
  }
  auto disable_ipc = envvar::disable_mixed_ipc || envvar::ro::disable_ipc || envvar::disable_ipc;
  if (!disable_ipc) {
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&pes_with_ipc_avail), shm_size * sizeof(int)));
    ipcDetectPattern(shm_ranks.data(), shm_size);
    CHECK_HIP(hipMemcpy(pes_with_ipc_avail, shm_ranks.data(), shm_size * sizeof(int), hipMemcpyHostToDevice));
  }

}

__host__ void IpcOnImpl::ipcHostStop() {
  HIPAllocator *allocator = get_default_allocator();

  for (int i = 0; i < shm_size; i++) {
    if (i != shm_rank) {
      if (mnvl_enabled) {
        CHECK_HIP(p2pFreeInterNodeBuffer(ipc_bases[i]));
      } else {
        CHECK_HIP(allocator->CloseIpcHandle(ipc_bases[i]));
      }
    }
  }
  CHECK_HIP(hipFree(ipc_bases));

  if (nullptr != pes_with_ipc_avail) {
    CHECK_HIP(hipFree(pes_with_ipc_avail));
  }
}


#if defined(USE_SDMA)

__host__ void IpcSdmaImpl::ipcHostInit(int my_pe, const HEAP_BASES_T &heap_bases,
                                       MPI_Comm thread_comm, size_t allocation_size) {
  IpcOnImpl::ipcHostInit(my_pe, heap_bases, thread_comm, allocation_size);
  sdmaImpl_.sdmaHostInit(my_pe, shm_size, shm_rank);
}

__host__ void IpcSdmaImpl::ipcHostInit(int my_pe, const HEAP_BASES_T &heap_bases,
                                       TcpBootstrap *bootstrap, size_t allocation_size) {
  IpcOnImpl::ipcHostInit(my_pe, heap_bases, bootstrap, allocation_size);
  sdmaImpl_.sdmaHostInit(my_pe, shm_size, shm_rank);
}

__host__ void IpcSdmaImpl::ipcHostStop() {
  sdmaImpl_.sdmaHostStop();
  IpcOnImpl::ipcHostStop();
}

#endif  // USE_SDMA

}  // namespace rocshmem
