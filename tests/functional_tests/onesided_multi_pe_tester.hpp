// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#ifndef _ONESIDED_MULTI_PE_TESTER_HPP_
#define _ONESIDED_MULTI_PE_TESTER_HPP_

#include "tester.hpp"
#include <vector>

/******************************************************************************
 * HOST TESTER CLASS
 *****************************************************************************/
class OnesidedMultiPeTester final : public Tester {
 public:
  OnesidedMultiPeTester(TesterArguments args, int signal_op);
  ~OnesidedMultiPeTester() override;
  void execute() override;

 protected:
  void resetBuffers(uint64_t size) override;
  void preLaunchKernel() override;
  void postLaunchKernel() override;
  void launchKernel(dim3 gridSize, dim3 blockSize, int loop, uint64_t size) override;
  void verifyResults(uint64_t size) override;

 private:
  double elapsedMicroseconds() override;
  void postPrint(uint64_t size) override;
  bool peLaunchesKernel() override;

  struct PairStatistics {
    size_t volume;
    size_t bytes;
    size_t messages;
    double latency;
    double bandwidth;
    double msg_rate;
  };
  std::vector<PairStatistics> pair_statistics;

  uint64_t message_size = 0;
  double host_time_us = 0;
  double max_time_us = 0;
  double avg_time_us = 0;
  double avg_msg_rate = 0;

  rocshmem::rocshmem_team_t team = rocshmem::ROCSHMEM_TEAM_INVALID;
  rocshmem::rocshmem_ctx_t host_ctx{};
  char *src = nullptr;
  char *dst = nullptr;
  uint64_t *signal = nullptr;
  uint64_t *result = nullptr;
  uint64_t *cycles = nullptr;
  int signal_op = rocshmem::ROCSHMEM_SIGNAL_SET;
};

bool supports_onesided_multi_pe(TestType type);
bool supports_onesided_signal_modes(TestType type);

#endif  // _ONESIDED_MULTI_PE_TESTER_HPP_
