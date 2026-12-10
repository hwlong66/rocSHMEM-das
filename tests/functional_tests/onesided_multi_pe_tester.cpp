// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "onesided_multi_pe_tester.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "backend_bc.hpp"
#include "mpi_instance.hpp"

namespace rocshmem {
extern Backend *backend;
}

namespace {

using namespace rocshmem;

enum class Effect {
  Read, Write, Signal, Increment, IncrementFetch, UnchangedFetch, Set, SetFetch,
  And, AndFetch, Or, OrFetch, Xor, XorFetch, Wait, Test, WaitIndex, WaitCount,
  WaitMaskedIndex, WaitMaskedCount
};
enum class ContextKind { Default, Private, Team, DPDefault, DPPrivate, Host, HostPrivate, HostWait };
enum class Scope { Thread, Wave, Group };

struct Operation {
  Effect effect;
  ContextKind context;
  Scope scope;
  const char *name;
};

// Each row keeps the original test ID tied to the API it exercises.
#define DEVICE_CASES(X) \
  X(Get, Read, Private, Thread, rocshmem_ctx_getmem(ctx, dst, src, bytes, peer)) \
  X(GetNBI, Read, Private, Thread, rocshmem_ctx_getmem_nbi(ctx, dst, src, bytes, peer)) \
  X(Put, Write, Private, Thread, rocshmem_ctx_putmem(ctx, dst, src, bytes, peer)) \
  X(PutNBI, Write, Private, Thread, rocshmem_ctx_putmem_nbi(ctx, dst, src, bytes, peer)) \
  X(DefaultCTXGet, Read, Default, Thread, rocshmem_ctx_getmem(ctx, dst, src, bytes, peer)) \
  X(DefaultCTXGetNBI, Read, Default, Thread, rocshmem_ctx_getmem_nbi(ctx, dst, src, bytes, peer)) \
  X(DefaultCTXPut, Write, Default, Thread, rocshmem_ctx_putmem(ctx, dst, src, bytes, peer)) \
  X(DefaultCTXPutNBI, Write, Default, Thread, rocshmem_ctx_putmem_nbi(ctx, dst, src, bytes, peer)) \
  X(TeamCtxGet, Read, Team, Thread, rocshmem_ctx_getmem(ctx, dst, src, bytes, peer)) \
  X(TeamCtxGetNBI, Read, Team, Thread, rocshmem_ctx_getmem_nbi(ctx, dst, src, bytes, peer)) \
  X(TeamCtxPut, Write, Team, Thread, rocshmem_ctx_putmem(ctx, dst, src, bytes, peer)) \
  X(TeamCtxPutNBI, Write, Team, Thread, rocshmem_ctx_putmem_nbi(ctx, dst, src, bytes, peer)) \
  X(WGGet, Read, Private, Group, rocshmem_ctx_getmem_wg(ctx, dst, src, bytes, peer)) \
  X(WGGetNBI, Read, Private, Group, rocshmem_ctx_getmem_nbi_wg(ctx, dst, src, bytes, peer)) \
  X(WGPut, Write, Private, Group, rocshmem_ctx_putmem_wg(ctx, dst, src, bytes, peer)) \
  X(WGPutNBI, Write, Private, Group, rocshmem_ctx_putmem_nbi_wg(ctx, dst, src, bytes, peer)) \
  X(WAVEGet, Read, Private, Wave, rocshmem_ctx_getmem_wave(ctx, dst, src, bytes, peer)) \
  X(WAVEGetNBI, Read, Private, Wave, rocshmem_ctx_getmem_nbi_wave(ctx, dst, src, bytes, peer)) \
  X(WAVEPut, Write, Private, Wave, rocshmem_ctx_putmem_wave(ctx, dst, src, bytes, peer)) \
  X(WAVEPutNBI, Write, Private, Wave, rocshmem_ctx_putmem_nbi_wave(ctx, dst, src, bytes, peer)) \
  X(P, Write, Private, Thread, rocshmem_ctx_char_p(ctx, dst, *src, peer)) \
  X(G, Read, Private, Thread, *dst = rocshmem_ctx_char_g(ctx, src, peer)) \
  X(DefaultCTXP, Write, Default, Thread, rocshmem_ctx_char_p(ctx, dst, *src, peer)) \
  X(DefaultCTXG, Read, Default, Thread, *dst = rocshmem_ctx_char_g(ctx, src, peer)) \
  X(PutSignal, Signal, Private, Thread, rocshmem_ctx_putmem_signal(ctx, dst, src, bytes, signal, 1, signal_op, peer)) \
  X(PutSignalNBI, Signal, Private, Thread, rocshmem_ctx_putmem_signal_nbi(ctx, dst, src, bytes, signal, 1, signal_op, peer)) \
  X(WGPutSignal, Signal, Private, Group, rocshmem_ctx_putmem_signal_wg(ctx, dst, src, bytes, signal, 1, signal_op, peer)) \
  X(WGPutSignalNBI, Signal, Private, Group, rocshmem_ctx_putmem_signal_nbi_wg(ctx, dst, src, bytes, signal, 1, signal_op, peer)) \
  X(WAVEPutSignal, Signal, Private, Wave, rocshmem_ctx_putmem_signal_wave(ctx, dst, src, bytes, signal, 1, signal_op, peer)) \
  X(WAVEPutSignalNBI, Signal, Private, Wave, rocshmem_ctx_putmem_signal_nbi_wave(ctx, dst, src, bytes, signal, 1, signal_op, peer)) \
  X(AMO_FAdd, IncrementFetch, Private, Thread, *result = rocshmem_ctx_uint64_atomic_fetch_add(ctx, signal, 1, peer)) \
  X(AMO_FInc, IncrementFetch, Private, Thread, *result = rocshmem_ctx_uint64_atomic_fetch_inc(ctx, signal, peer)) \
  X(AMO_Fetch, UnchangedFetch, Private, Thread, *result = rocshmem_ctx_uint64_atomic_fetch(ctx, signal, peer)) \
  X(AMO_FCswap, SetFetch, Private, Thread, *result = rocshmem_ctx_uint64_atomic_compare_swap(ctx, signal, 0, 7, peer)) \
  X(AMO_Add, Increment, Private, Thread, rocshmem_ctx_uint64_atomic_add(ctx, signal, 1, peer)) \
  X(AMO_Inc, Increment, Private, Thread, rocshmem_ctx_uint64_atomic_inc(ctx, signal, peer)) \
  X(AMO_Set, Set, Private, Thread, rocshmem_ctx_uint64_atomic_set(ctx, signal, 7, peer)) \
  X(AMO_Swap, SetFetch, Private, Thread, *result = rocshmem_ctx_uint64_atomic_swap(ctx, signal, 7, peer)) \
  X(AMO_FetchAnd, AndFetch, Private, Thread, *result = rocshmem_ctx_uint64_atomic_fetch_and(ctx, signal, 3, peer)) \
  X(AMO_And, And, Private, Thread, rocshmem_ctx_uint64_atomic_and(ctx, signal, 3, peer)) \
  X(AMO_FetchOr, OrFetch, Private, Thread, *result = rocshmem_ctx_uint64_atomic_fetch_or(ctx, signal, 3, peer)) \
  X(AMO_Or, Or, Private, Thread, rocshmem_ctx_uint64_atomic_or(ctx, signal, 3, peer)) \
  X(AMO_FetchXor, XorFetch, Private, Thread, *result = rocshmem_ctx_uint64_atomic_fetch_xor(ctx, signal, 3, peer)) \
  X(AMO_Xor, Xor, Private, Thread, rocshmem_ctx_uint64_atomic_xor(ctx, signal, 3, peer)) \
  X(DefaultCtx_WAVEPutNBI_DP, Write, DPDefault, Wave, rocshmem_ctx_schar_put_nbi_wave_dp(ctx, reinterpret_cast<signed char *>(dst), reinterpret_cast<signed char *>(src), bytes, qp_index, peer)) \
  X(DefaultCtx_AMO_Add_DP, Increment, DPDefault, Thread, rocshmem_ctx_longlong_atomic_add_dp(ctx, reinterpret_cast<long long *>(signal), 1, qp_index, peer)) \
  X(WAVEPutNBI_DP, Write, DPPrivate, Wave, rocshmem_ctx_schar_put_nbi_wave_dp(ctx, reinterpret_cast<signed char *>(dst), reinterpret_cast<signed char *>(src), bytes, qp_index, peer)) \
  X(AMO_Add_DP, Increment, DPPrivate, Thread, rocshmem_ctx_longlong_atomic_add_dp(ctx, reinterpret_cast<long long *>(signal), 1, qp_index, peer))

#define HOST_CASES(X) \
  X(HostPutmem, Write, Host, Thread, rocshmem_putmem(dst, src, bytes, peer)) \
  X(HostGetmem, Read, Host, Thread, rocshmem_getmem(dst, src, bytes, peer)) \
  X(HostCtxPutmem, Write, HostPrivate, Thread, rocshmem_ctx_putmem(ctx, dst, src, bytes, peer)) \
  X(HostCtxGetmem, Read, HostPrivate, Thread, rocshmem_ctx_getmem(ctx, dst, src, bytes, peer)) \
  X(HostAmoFAdd, IncrementFetch, Host, Thread, *result = rocshmem_long_atomic_fetch_add(reinterpret_cast<long *>(signal), 1, peer)) \
  X(HostAmoFCswap, SetFetch, Host, Thread, *result = rocshmem_long_atomic_compare_swap(reinterpret_cast<long *>(signal), 0, 7, peer)) \
  X(HostAmoAdd, Increment, Host, Thread, rocshmem_long_atomic_add(reinterpret_cast<long *>(signal), 1, peer)) \
  X(HostIntAmoFAdd, IncrementFetch, Host, Thread, *result = rocshmem_int_atomic_fetch_add(reinterpret_cast<int *>(signal), 1, peer)) \
  X(HostIntAmoFCswap, SetFetch, Host, Thread, *result = rocshmem_int_atomic_compare_swap(reinterpret_cast<int *>(signal), 0, 7, peer)) \
  X(HostWaitUntil, Wait, HostWait, Thread, rocshmem_uint64_wait_until(signal, ROCSHMEM_CMP_EQ, 1)) \
  X(HostTest, Test, HostWait, Thread, *result = rocshmem_uint64_test(signal, ROCSHMEM_CMP_EQ, 1)) \
  X(HostWaitUntilAll, Wait, HostWait, Thread, rocshmem_uint64_wait_until_all(signal, 2, nullptr, ROCSHMEM_CMP_EQ, 1)) \
  X(HostWaitUntilAny, WaitIndex, HostWait, Thread, *result = rocshmem_uint64_wait_until_any(signal, 2, nullptr, ROCSHMEM_CMP_EQ, 1)) \
  X(HostWaitUntilSome, WaitCount, HostWait, Thread, *result = rocshmem_uint64_wait_until_some(signal, 2, indices, nullptr, ROCSHMEM_CMP_EQ, 1)) \
  X(HostWaitUntilAllVector, Wait, HostWait, Thread, rocshmem_uint64_wait_until_all_vector(signal, 2, nullptr, ROCSHMEM_CMP_EQ, values)) \
  X(HostWaitUntilAnyVector, WaitIndex, HostWait, Thread, *result = rocshmem_uint64_wait_until_any_vector(signal, 2, nullptr, ROCSHMEM_CMP_EQ, values)) \
  X(HostWaitUntilSomeVector, WaitCount, HostWait, Thread, *result = rocshmem_uint64_wait_until_some_vector(signal, 2, indices, nullptr, ROCSHMEM_CMP_EQ, values)) \
  X(HostWaitUntilAllStatus, Wait, HostWait, Thread, rocshmem_uint64_wait_until_all(signal, 2, status, ROCSHMEM_CMP_EQ, 1)) \
  X(HostWaitUntilAnyStatus, WaitMaskedIndex, HostWait, Thread, *result = rocshmem_uint64_wait_until_any(signal, 2, status, ROCSHMEM_CMP_EQ, 1)) \
  X(HostWaitUntilSomeStatus, WaitMaskedCount, HostWait, Thread, *result = rocshmem_uint64_wait_until_some(signal, 2, indices, status, ROCSHMEM_CMP_EQ, 1))

Operation operation_for(TestType type) {
  switch (type) {
#define OPERATION(name, effect, context, scope, call) \
    case name##TestType: return {Effect::effect, ContextKind::context, Scope::scope, #name};
    DEVICE_CASES(OPERATION)
    HOST_CASES(OPERATION)
#undef OPERATION
    default: return {};
  }
}

struct Pair {
  int peer;
  bool sender;
};

Pair peer_for(int rank, int count, int offset) {
  const int pairs = count / 2;
  if (rank < pairs) return {pairs + (rank + offset) % pairs, true};
  if (rank < 2 * pairs) return {(rank - offset) % pairs, false};
  return {-1, false};
}

/******************************************************************************
 * DEVICE TEST KERNEL
 *****************************************************************************/
__global__ void run_device(TestType type, ContextKind context, Scope scope, char *dst, char *src,
                           uint64_t *signal, uint64_t *result, size_t bytes,
                           int peer, int loops, int signal_op, long options,
                           rocshmem_team_t team, uint64_t *cycles) {
  const size_t block = blockIdx.x;
  const size_t stride = (bytes + 15) & ~size_t{15};
  src += block * stride;
  dst += block * stride;
  signal += block * 2;
  result += block;
  cycles += block * 2;
  __shared__ rocshmem_ctx_t ctx;
  const bool private_ctx = context == ContextKind::Private ||
                           context == ContextKind::Team ||
                           context == ContextKind::DPPrivate;
  if (context == ContextKind::Team) {
    rocshmem_wg_team_create_ctx(team, options, &ctx);
  } else if (private_ctx) {
    rocshmem_wg_ctx_create(options, &ctx);
  } else if (threadIdx.x == 0) {
    ctx = ROCSHMEM_CTX_DEFAULT;
  }
  __syncthreads();

  int qp_index = peer;
  if (context == ContextKind::DPDefault || context == ContextKind::DPPrivate) {
    const auto rows = rocshmem_ctx_num_qps_per_pe(ctx);
    if (!rows || gridDim.x > rows) {
      if (threadIdx.x == 0) *cycles = UINT64_MAX;
      if (private_ctx) rocshmem_wg_ctx_destroy(&ctx);
      return;
    }
    qp_index = blockIdx.x * rocshmem_n_pes() + peer;
  }

  const auto start = wall_clock64();
  for (int i = 0; i < loops; ++i) {
    if (scope != Scope::Thread || threadIdx.x == 0) {
    switch (type) {
#define DEVICE_OP(name, effect, context, scope, call) case name##TestType: call; break;
      DEVICE_CASES(DEVICE_OP)
#undef DEVICE_OP
      default: break;
    }
    }
    if (threadIdx.x == 0) {
      if (context == ContextKind::DPDefault) {
        rocshmem_quiet_dp(qp_index);
      } else {
        rocshmem_ctx_quiet(ctx);
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    cycles[0] = start;
    cycles[1] = wall_clock64();
  }
  if (private_ctx) rocshmem_wg_ctx_destroy(&ctx);
}

void run_host(TestType type, rocshmem_ctx_t ctx, char *dst, char *src, size_t bytes,
              uint64_t *signal, uint64_t *result, int peer) {
  size_t indices[2]{};
  int status[]{1, 0};
  uint64_t values[]{1, 1};
  switch (type) {
#define HOST_OP(name, effect, context, scope, call) case name##TestType: call; break;
    HOST_CASES(HOST_OP)
#undef HOST_OP
    default: break;
  }
}

#undef DEVICE_CASES
#undef HOST_CASES

bool is_wait(ContextKind kind) { return kind == ContextKind::HostWait; }

bool is_host(ContextKind kind) {
  return kind == ContextKind::Host || kind == ContextKind::HostPrivate || is_wait(kind);
}

bool is_payload(Effect effect) {
  return effect == Effect::Read || effect == Effect::Write || effect == Effect::Signal;
}

size_t payload_size(TestType type, size_t bytes) {
  switch (type) {
    case PTestType:
    case GTestType:
    case DefaultCTXPTestType:
    case DefaultCTXGTestType: return 1;
    default: return bytes;
  }
}

uint64_t atomic_initial(Effect effect) {
  return effect == Effect::And || effect == Effect::AndFetch ? 7 : 0;
}

uint64_t atomic_value(Effect effect, int operations) {
  if (!operations) return atomic_initial(effect);
  switch (effect) {
    case Effect::Increment:
    case Effect::IncrementFetch: return operations;
    case Effect::Set:
    case Effect::SetFetch: return 7;
    case Effect::And: case Effect::AndFetch:
    case Effect::Or: case Effect::OrFetch: return 3;
    case Effect::Xor: case Effect::XorFetch: return operations % 2 ? 3 : 0;
    default: return atomic_initial(effect);
  }
}

bool fetches(Effect e) {
  return e == Effect::IncrementFetch || e == Effect::UnchangedFetch ||
         e == Effect::SetFetch || e == Effect::AndFetch ||
         e == Effect::OrFetch || e == Effect::XorFetch;
}

unsigned char pattern(int rank, size_t index) {
  return static_cast<unsigned char>(static_cast<uint64_t>(rank) * 37 + index * 13);
}

void fail(const TesterArguments &args, Operation op, const char *reason) {
  std::cerr << "[PE " << args.myid << "] " << op.name << " FAIL " << reason << '\n';
  rocshmem_global_exit(EXIT_FAILURE);
}

// Gather durations because device clocks have independent origins.
using TimingTotals = std::array<double, 4>;

TimingTotals sumTimings(const TesterArguments &args, Operation op, const TimingTotals &local) {
  std::vector<TimingTotals> samples(args.numprocs);
  samples[args.myid] = local;
  if (backend->backend_comm != MPI_COMM_NULL) {
    if (mpilib_ftable_.Allgather(MPI_IN_PLACE, sizeof(TimingTotals), MPI_CHAR,
                                samples.data(), sizeof(TimingTotals), MPI_CHAR,
                                backend->backend_comm) != MPI_SUCCESS) {
      fail(args, op, "timing gather failed");
    }
  } else {
    backend->backend_bootstr->allGather(samples.data(), sizeof(TimingTotals));
  }
  TimingTotals totals{};
  for (const auto &sample : samples) {
    totals[0] = std::max(totals[0], sample[0]);
    totals[1] += sample[1];
    totals[2] += sample[2];
    totals[3] += sample[3];
  }
  return totals;
}

void verifyRound(const TesterArguments &args, Operation op, Pair pair, rocshmem_ctx_t host_ctx,
                 char *src, char *dst, uint64_t *signal, uint64_t *result,
                 size_t bytes, int loops, int signal_op) {
  if (pair.peer >= 0) {
    if (is_wait(op.context) && !pair.sender) {
      // Check arrival first so a lost notification reports an error at this point.
      if (!rocshmem_uint64_test(signal, ROCSHMEM_CMP_EQ, 1) ||
          !rocshmem_uint64_test(signal + 1, ROCSHMEM_CMP_EQ, 1)) {
        fail(args, op, "wait operands were not delivered");
      }
      run_host(static_cast<TestType>(args.algorithm), host_ctx, dst, src, bytes, signal, result, pair.peer);
      if ((op.effect == Effect::Test && *result != 1) ||
          (op.effect == Effect::WaitIndex && *result >= 2) ||
          (op.effect == Effect::WaitCount && *result != 2) ||
          (op.effect == Effect::WaitMaskedIndex && *result != 1) ||
          (op.effect == Effect::WaitMaskedCount && *result != 1)) {
        fail(args, op, "incorrect wait/test return value");
      }
    } else if (args.verif && is_payload(op.effect)) {
      if (pair.sender == (op.effect == Effect::Read)) {
        std::vector<unsigned char> output(bytes);
        CHECK_HIP(hipMemcpy(output.data(), dst, bytes, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < bytes; ++i) {
          if (output[i] != pattern(pair.peer, i)) fail(args, op, "payload mismatch");
        }
        if (op.effect == Effect::Signal) {
          uint64_t actual;
          CHECK_HIP(hipMemcpy(&actual, signal, sizeof(actual), hipMemcpyDeviceToHost));
          if (actual != static_cast<uint64_t>(signal_op == ROCSHMEM_SIGNAL_SET ? 1 : loops)) {
            fail(args, op, "signal mismatch");
          }
        }
      }
    } else if (args.verif && !is_wait(op.context)) {
      if (pair.sender && fetches(op.effect) && *result != atomic_value(op.effect, loops - 1)) {
        fail(args, op, "incorrect fetched atomic value");
      }
      if (!pair.sender) {
        uint64_t actual;
        CHECK_HIP(hipMemcpy(&actual, signal, sizeof(actual), hipMemcpyDeviceToHost));
        if (actual != atomic_value(op.effect, loops)) fail(args, op, "incorrect atomic destination");
      }
    }
  }
}

void resetRound(Effect effect, char *dst, uint64_t *signal, uint64_t *result,
                uint64_t *cycles, size_t bytes) {
  CHECK_HIP(hipMemset(dst, 0xff, bytes));
  uint64_t initial[]{atomic_initial(effect), 0};
  CHECK_HIP(hipMemcpy(signal, initial, sizeof(initial), hipMemcpyHostToDevice));
  *result = UINT64_MAX;
  cycles[0] = cycles[1] = 0;
}

double launchRound(const TesterArguments &args, hipStream_t stream, int wf_size,
                   Operation op, Pair pair, rocshmem_ctx_t host_ctx, rocshmem_team_t team,
                   char *src, char *dst, uint64_t *signal, uint64_t *result,
                   uint64_t *cycles, size_t bytes, int loops, int signal_op) {
  double time_us = 0;
  if (pair.sender) {
    if (is_wait(op.context)) {
      rocshmem_uint64_atomic_add(signal, 1, pair.peer);
      rocshmem_uint64_atomic_add(signal + 1, 1, pair.peer);
      rocshmem_quiet();
    } else if (is_host(op.context)) {
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < loops; ++i) {
        run_host(static_cast<TestType>(args.algorithm), host_ctx, dst, src, bytes, signal, result, pair.peer);
        if (op.context == ContextKind::HostPrivate) rocshmem_ctx_quiet(host_ctx);
        else rocshmem_quiet();
      }
      time_us = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - start).count();
    } else {
      const unsigned threads = op.scope == Scope::Thread ? wf_size :
                               op.scope == Scope::Wave ? wf_size : args.wg_size;
      hipLaunchKernelGGL(run_device, dim3(args.num_wgs), dim3(threads), 0, stream, static_cast<TestType>(args.algorithm), op.context, op.scope, dst, src,
                         signal, result, bytes, pair.peer, loops, signal_op,
                         static_cast<long>(args.shmem_context), team, cycles);
      CHECK_HIP(hipGetLastError());
    }
  }
  return time_us;
}

}  // namespace

/******************************************************************************
 * HOST TESTER CLASS METHODS
 *****************************************************************************/
OnesidedMultiPeTester::OnesidedMultiPeTester(TesterArguments args, int signal_op)
    : Tester(args), signal_op(signal_op) {
  const Operation op = operation_for(_type);
  const int offset = std::max(0, args.pair_offset);
  const Pair pair = peer_for(args.myid, args.numprocs, offset);
  const bool payload = is_payload(op.effect);
  const size_t limit = payload ? max_msg_size : sizeof(uint64_t);
  const size_t first = payload ? args.min_msg_size : sizeof(uint64_t);
  if (!limit || !first || first > limit || args.loop <= 0 ||
      args.loop_large <= 0 || args.skip < 0) {
    fail(args, op, "invalid message size or iteration count");
  }

  if (op.context == ContextKind::Team &&
      rocshmem_team_split_strided(ROCSHMEM_TEAM_WORLD, 0, 1, args.numprocs,
                                  nullptr, 0, &team) != ROCSHMEM_SUCCESS) {
    fail(args, op, "team creation failed");
  }

  if (!args.num_wgs || limit > SIZE_MAX - 15 || ((limit + 15) & ~size_t{15}) > SIZE_MAX / args.num_wgs) {
    fail(args, op, "invalid workgroup count or buffer size overflow");
  }
  if (is_host(op.context) && args.num_wgs != 1) {
    fail(args, op, "host operations require -w 1");
  }

  src = static_cast<char *>(alloc_test_buffer(((limit + 15) & ~size_t{15}) * args.num_wgs));
  dst = static_cast<char *>(alloc_test_buffer(((limit + 15) & ~size_t{15}) * args.num_wgs));
  signal = static_cast<uint64_t *>(alloc_test_buffer(2 * args.num_wgs * sizeof(uint64_t)));
  CHECK_HIP(hipMallocManaged(&result, args.num_wgs * sizeof(*result)));
  CHECK_HIP(hipMallocManaged(&cycles, 2 * args.num_wgs * sizeof(*cycles)));
  std::vector<char> data(limit);
  for (size_t i = 0; i < limit; ++i) data[i] = static_cast<char>(pattern(args.myid, i));
  CHECK_HIP(hipMemcpy(src, data.data(), limit, hipMemcpyHostToDevice));

  if (pair.sender && op.context == ContextKind::HostPrivate &&
      rocshmem_ctx_create(args.shmem_context, &host_ctx) != ROCSHMEM_SUCCESS) {
    fail(args, op, "host context creation failed");
  }

  const bool wait = is_wait(op.context);
  const bool scalar = _type == PTestType || _type == GTestType ||
                      _type == DefaultCTXPTestType || _type == DefaultCTXGTestType;
  _print_results = !wait;

  this->args.min_msg_size = scalar ? 1 : first;
  max_msg_size = scalar ? 1 : limit;
}

OnesidedMultiPeTester::~OnesidedMultiPeTester() {
  const Operation op = operation_for(_type);
  const Pair pair = peer_for(args.myid, args.numprocs, std::max(0, args.pair_offset));
  if (pair.sender && op.context == ContextKind::HostPrivate) rocshmem_ctx_destroy(host_ctx);
  if (team != ROCSHMEM_TEAM_INVALID) rocshmem_team_destroy(team);
  CHECK_HIP(hipFree(cycles));
  CHECK_HIP(hipFree(result));
  free_test_buffer(signal);
  free_test_buffer(dst);
  free_test_buffer(src);
  if (args.myid == 0 && message_size != 0) std::cout << "# " << op.name << " PASS\n";
}

void OnesidedMultiPeTester::resetBuffers(uint64_t size) {
  if (args.myid == 0 && size == args.min_msg_size) {
    const Operation op = operation_for(_type);
    std::cout << "# " << op.name << " PE=" << args.numprocs
              << " pairs=" << args.numprocs / 2
              << " offset=" << std::max(0, args.pair_offset) << '\n';
    if (op.effect == Effect::Signal) {
      std::cout << "# Signal operation "
                << (signal_op == ROCSHMEM_SIGNAL_SET ? "SET" : "ADD") << '\n';
    }
  }
  message_size = size;
  const Operation op = operation_for(_type);
  const size_t bytes = payload_size(_type, size);
  std::vector<char> data(bytes);
  for (size_t i = 0; i < bytes; ++i) data[i] = static_cast<char>(pattern(args.myid, i));
  for (unsigned block = 0; block < args.num_wgs; ++block) {
    CHECK_HIP(hipMemcpy(src + block * ((bytes + 15) & ~size_t{15}), data.data(), bytes, hipMemcpyHostToDevice));
    resetRound(op.effect, dst + block * ((bytes + 15) & ~size_t{15}), signal + block * 2,
               result + block, cycles + block * 2, bytes);
  }
}

void OnesidedMultiPeTester::preLaunchKernel() {
  const Operation op = operation_for(_type);
  if (!args.skip || is_wait(op.context)) {
    return;
  }

  const size_t bytes = payload_size(_type, message_size);
  const Pair pair = peer_for(args.myid, args.numprocs, std::max(0, args.pair_offset));
  launchRound(args, stream, wf_size, op, pair, host_ctx, team, src, dst,
              signal, result, cycles, bytes, args.skip, signal_op);
  if (pair.sender && !is_host(op.context)) {
    CHECK_HIP(hipStreamSynchronize(stream));
    for (unsigned block = 0; block < args.num_wgs; ++block) {
      if (cycles[block * 2] == UINT64_MAX) fail(args, op, "DP requires a backend with device QPs");
    }
  }

  // Finish warmup on all PEs before resetting the buffers for timing.
  rocshmem_barrier_all();
  for (unsigned block = 0; block < args.num_wgs; ++block) {
    resetRound(op.effect, dst + block * ((bytes + 15) & ~size_t{15}), signal + block * 2,
               result + block, cycles + block * 2, bytes);
  }
  rocshmem_barrier_all();
}

bool OnesidedMultiPeTester::peLaunchesKernel() {
  return args.myid < args.numprocs / 2;
}

void OnesidedMultiPeTester::launchKernel(dim3, dim3, int loop, uint64_t size) {
  const Operation op = operation_for(_type);
  const Pair pair = peer_for(args.myid, args.numprocs, std::max(0, args.pair_offset));
  host_time_us = launchRound(args, stream, wf_size, op, pair, host_ctx, team, src, dst,
                             signal, result, cycles, payload_size(_type, size),
                             is_wait(op.context) ? 1 : loop, signal_op);
}

void OnesidedMultiPeTester::postLaunchKernel() {
  const Operation op = operation_for(_type);
  const Pair pair = peer_for(args.myid, args.numprocs, std::max(0, args.pair_offset));
  if (is_wait(op.context)) {
    if (!args.verif) verifyResults(message_size);
    return;
  }

  double local_time_us = 0;
  if (pair.sender) {
    for (unsigned block = 0; block < args.num_wgs; ++block) {
      if (cycles[block * 2] == UINT64_MAX) fail(args, op, "DP requires a backend with device QPs");
    }
    if (is_host(op.context)) {
      local_time_us = host_time_us;
    } else {
      uint64_t first = UINT64_MAX;
      uint64_t last = 0;
      for (unsigned block = 0; block < args.num_wgs; ++block) {
        first = std::min(first, cycles[block * 2]);
        last = std::max(last, cycles[block * 2 + 1]);
      }
      local_time_us = static_cast<double>(last - first) / (wall_clk_rate * 1e-3);
    }
  }
  const int loops = num_loops;
  const int skip = args.skip;
  TimingTotals local{};
  if (pair.sender && std::isfinite(local_time_us) && local_time_us > 0) {
    local = {local_time_us, static_cast<double>(loops) * args.num_wgs * 1e6 / local_time_us, 1.0, local_time_us};
  }
  const auto [total_time_us, total_msg_rate, valid_pairs, sum_time_us] = sumTimings(args, op, local);
  const int pairs = args.numprocs / 2;
  if (valid_pairs != pairs) fail(args, op, "missing or invalid pair timing");
  // The standard row reports total traffic over the slowest pair duration.
  num_timed_msgs = static_cast<size_t>(loops) * pairs * args.num_wgs;
  num_msgs = (static_cast<size_t>(loops) + skip) * pairs * args.num_wgs;
  max_time_us = total_time_us;
  avg_time_us = sum_time_us / pairs;
  avg_msg_rate = total_msg_rate / pairs;
}

double OnesidedMultiPeTester::elapsedMicroseconds() {
  return max_time_us;
}

void OnesidedMultiPeTester::execute() {
  pair_statistics.clear();
  Tester::execute();

  if (args.myid != 0 || pair_statistics.empty()) return;

  // Print the collected rows after the complete standard results table.
  printf("\n# Average per-pair statistics\n");
  printf("%-15s%-15s%-15s%20s%20s%27s%27s%21s\n",
         "# Volume (B)", "Msg Size (B)", "# of timed Msgs",
         "Latency (us)", "Bandwidth (GB/s)", "AlgBwAlignRccl (GB/s)",
         "BusBwAlignRccl (GB/s)", "Msg Rate (Msg/s)");
  for (const auto &row : pair_statistics) {
    printf("%-15zu%-15zu%-15zu%20.2f%20.2f%27s%27s%20.2f\n",
           row.volume, row.bytes, row.messages, row.latency, row.bandwidth,
           "N/A", "N/A", row.msg_rate);
  }
  fflush(stdout);
}

void OnesidedMultiPeTester::postPrint(uint64_t size) {
  const size_t bytes = payload_size(_type, size);
  const size_t messages = num_timed_msgs / (args.numprocs / 2);
  const size_t volume = size_factor * bytes * messages / num_loops;
  const double latency = avg_time_us / num_loops / rtt_factor;
  const double bandwidth = avg_msg_rate * bw_factor * size_factor * bytes / (1ULL << 30);

  pair_statistics.push_back({volume, bytes, messages, latency, bandwidth, avg_msg_rate});
}

void OnesidedMultiPeTester::verifyResults(uint64_t size) {
  const Operation op = operation_for(_type);
  const Pair pair = peer_for(args.myid, args.numprocs, std::max(0, args.pair_offset));
  const size_t bytes = payload_size(_type, size);
  for (unsigned block = 0; block < args.num_wgs; ++block) {
    verifyRound(args, op, pair, host_ctx, src + block * ((bytes + 15) & ~size_t{15}), dst + block * ((bytes + 15) & ~size_t{15}),
                signal + block * 2, result + block, bytes,
                is_wait(op.context) ? 1 : num_loops, signal_op);
  }
}

bool supports_onesided_multi_pe(TestType type) {
  return operation_for(type).name != nullptr;
}

bool supports_onesided_signal_modes(TestType type) {
  return operation_for(type).effect == Effect::Signal;
}
