// SPDX-License-Identifier: MIT
#pragma once
#include <cstdlib>
#include <vector>

namespace rocshmem {
namespace {
using DasHandle = sdma_anvil::SdmaQueueDeviceHandle;

void validateAgent_das(hsa_agent_t agent, int device) {
  hsa_device_type_t type{};
  uint32_t chip = 0, fw = 0, node = 0;
  if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS ||
      type != HSA_DEVICE_TYPE_GPU ||
      hsa_agent_get_info(agent, HSA_AGENT_INFO_NODE, &node) != HSA_STATUS_SUCCESS ||
      hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_CHIP_ID),
                         &chip) != HSA_STATUS_SUCCESS ||
      hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_SDMA_UCODE_VERSION),
                         &fw) != HSA_STATUS_SUCCESS ||
      (chip != 0x6310 && chip != 0x6320 && chip != 0x6430) || fw < 9) {
    LOG_ERROR_ABORT("DAS SDMA invalid GPU or firmware device=%d chip=%#x fw=%u", device, chip, fw);
  }
  LOG_INFO("DAS SDMA GPU device=%d node=%u chip=%#x fw=%u", device, node, chip, fw);
}

// One runtime-owned group per source GPU. As in RCCL, select one non-self
// peer for creation and share the queue state across all local destinations.
bool sdmaHostInit_das(SdmaImpl& impl, int device) {
  hipDeviceProp_t prop{};
  CHECK_HIP(hipGetDeviceProperties(&prop, device));
  if (std::string(prop.gcnArchName).rfind("gfx936", 0) != 0) return false;
  if (impl.shm_size == 1) {
    impl.sdmaEnabled = false;
    LOG_INFO("DAS SDMA no peer on this node");
    return true;
  }
  if (device != impl.local_rank || impl.shm_size * impl.numChannels > 64)
    LOG_ERROR_ABORT("DAS SDMA invalid rank/device mapping or channel mask rank=%d device=%d peers=%d channels=%d",
                    impl.local_rank, device, impl.shm_size, impl.numChannels);
  auto& lib = sdma_anvil::anvil;
  auto src = lib.getHipGpuAgent(device);
  validateAgent_das(src, device);
  int peer = device == 0 ? 1 : 0;
  for (int i = 0; i < impl.shm_size; ++i) {
    if (i == device) continue;
    validateAgent_das(lib.getHipGpuAgent(i), i);
    sdma_anvil::EnablePeerAccess(device, i);
  }
  auto dst = lib.getHipGpuAgent(peer);
  hsa_sdma_group_queue_t group{};
  auto status = hsa_ext_create_sdma_group_queue(src, dst, sdma_anvil::kDasDepth,
      HSA_SDMA_GROUP_QUEUE_FLAG_PROFILING, &group);
  if (status != HSA_STATUS_SUCCESS || !group.queue_count ||
      group.queue_count > HSA_MAX_SDMA_QUEUE_NUM)
    LOG_ERROR_ABORT("DAS SDMA create %d->%d status=%#x queues=%u", device, peer,
                    unsigned(status), group.queue_count);
  impl.dasAgent = src.handle;
  // Explicit channel settings take precedence. Respect the per-context
  // 64-bit dirty mask, including the local PE's unused channel slots.
  if (!std::getenv("ROCSHMEM_SDMA_NUM_CHANNELS"))
    impl.numChannels = std::min(int(group.queue_count), 64 / impl.shm_size);
  const unsigned count = std::min(group.queue_count, unsigned(impl.numChannels));
  LOG_INFO("DAS SDMA gfx936 group %d->%d queues=%u used=%u channels=%d depth=%u",
           device, peer, group.queue_count, count, impl.numChannels, sdma_anvil::kDasDepth);
  std::vector<DasHandle> handles(count);
  for (unsigned i = 0; i < count; ++i) {
    auto* slot = group.sdma_info[i];
    if (!slot || !slot->rptr || !slot->wptr || !slot->doorbell)
      LOG_ERROR_ABORT("DAS SDMA invalid descriptor queue=%u", i);
    handles[i].das.slots = slot;
    LOG_INFO("DAS SDMA q=%u id=%u wptr=%llu rptr=%llu", i, slot->queue_id,
             (unsigned long long)*slot->wptr, (unsigned long long)*slot->rptr);
  }
  CHECK_HIP(hipMalloc(&impl.dasHandles, count * sizeof(DasHandle)));
  CHECK_HIP(hipMemcpy(impl.dasHandles, handles.data(), count * sizeof(DasHandle),
                      hipMemcpyHostToDevice));
  std::vector<DasHandle*> table(impl.shm_size * impl.numChannels, nullptr);
  for (int i = 0; i < impl.shm_size; ++i) {
    if (i == device) continue;
    // Rotate by directed peer distance. With eight GPUs and seven queues
    // each sender and each receiver uses every queue index once per channel.
    const unsigned peerOffset = (i + impl.shm_size - device - 1) % impl.shm_size;
    for (int c = 0; c < impl.numChannels; ++c)
      table[i * impl.numChannels + c] = impl.dasHandles + (peerOffset + c) % count;
  }
  CHECK_HIP(hipMalloc(&impl.deviceHandles_d, table.size() * sizeof(DasHandle*)));
  CHECK_HIP(hipMemcpy(impl.deviceHandles_d, table.data(), table.size() * sizeof(DasHandle*),
                      hipMemcpyHostToDevice));
  return true;
}

void sdmaHostStop_das(SdmaImpl& impl) {
  CHECK_HIP(hipFree(impl.dasHandles));
  impl.dasHandles = nullptr;
  auto status = hsa_ext_destroy_sdma_group_queue(hsa_agent_t{impl.dasAgent});
  if (status != HSA_STATUS_SUCCESS)
    LOG_ERROR_ABORT("DAS SDMA destroy failed status=%#x", unsigned(status));
  impl.dasAgent = 0;
}
}  // namespace
}  // namespace rocshmem
