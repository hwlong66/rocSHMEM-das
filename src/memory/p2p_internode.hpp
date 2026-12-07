#ifndef P2P_INTERNODE_HPP
#define P2P_INTERNODE_HPP

#if __has_include(<hsa/hsa_ext_gpu.h>)
#include <hsa/hsa_ext_gpu.h>
#define ROCSHMEM_HAVE_HSA_RPC_MEMORY 1
#else
// Keep builds with standard ROCm headers working when MNVL is disabled.
struct hsa_ext_rpc_memory_t {};
#endif
#include <stdint.h>
#include <stdbool.h>
#include <hip/hip_runtime.h>
constexpr size_t kMnvlAlignment = 2 * 1024 * 1024;

bool getDevFabricUniqueID(int cudaDev, char uniqueID[], int size);

bool fabricIdInTopo(char* ID, int size);
//hsa_ext_rpc_memory_t
hipError_t p2pExportInterNodeBuffer(void* ptr, size_t size, hsa_ext_rpc_memory_t* rpcHandle);

hipError_t p2pImportInterNodeBuffers(const hsa_ext_rpc_memory_t* handles, int count,
                                     int local_rank, int device, char* local_base,
                                     char** mapped_bases);

hipError_t p2pFreeInterNodeBuffer(void* mappedPtr);


union MemHandleInner {
    hipIpcMemHandle_t hip_ipc_mem_handle;
    hsa_ext_rpc_memory_t hsa_mem_fabric_handle;
};

struct MemHandle {
    MemHandleInner inner;
    size_t size;
};

constexpr size_t HANDLE_SIZE = sizeof(MemHandle);
#endif
