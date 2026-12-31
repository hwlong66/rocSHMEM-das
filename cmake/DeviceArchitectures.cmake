# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Generate device guards for all supported GPUs, even in single-target builds.
# Add newly supported GPU architectures here.
set(ROCSHMEM_SUPPORTED_GPU_ARCHS
    gfx936
    gfx938
)

list(TRANSFORM ROCSHMEM_SUPPORTED_GPU_ARCHS REPLACE "^(.+)$" "defined(__\\1__)" OUTPUT_VARIABLE _guards)
list(JOIN _guards " || " ROCSHMEM_HYGON_ARCH_CONDITION)
configure_file(cmake/device_arch.hpp.in include/rocshmem/device_arch.hpp @ONLY)

set(ROCSHMEM_GPU_TARGETS_HELP "GPU architectures to compile for")

# DTK prefixes the first entry. JOIN supplies the prefix for subsequent IDs.
macro(rocshmem_defer_gpu_targets)
  set(_saved_gpu_targets "${GPU_TARGETS}")
  get_property(_gpu_help CACHE GPU_TARGETS PROPERTY HELPSTRING)
  if(DEFINED CACHE{GPU_TARGETS} AND NOT _gpu_help STREQUAL "${ROCSHMEM_GPU_TARGETS_HELP}")
    # A fresh -D may equal the last automatically selected value.
    unset(ROCSHMEM_GPU_TARGETS_DERIVED CACHE)
  endif()
  add_library(rocshmem_arch INTERFACE)
  set(GPU_TARGETS "$<JOIN:$<TARGET_PROPERTY:rocshmem_arch,GPU_TARGETS_SELECTED>,$<SEMICOLON>--offload-arch=>"
      CACHE STRING "Deferred HIP targets" FORCE)
endmacro()

macro(rocshmem_restore_gpu_targets)
  set(GPU_TARGETS "${_saved_gpu_targets}" CACHE STRING "${ROCSHMEM_GPU_TARGETS_HELP}" FORCE)
  unset(_saved_gpu_targets)
endmacro()

function(rocshmem_filter_gpu_targets targets)
  if(NOT "${${targets}}" STREQUAL "")
    set(_requested_targets "${${targets}}")
  elseif(BUILD_LOCAL_GPU_TARGET_ONLY)
    set(_requested_targets "${DEFAULT_GPUS}")
  elseif(NOT "$ENV{GPU_TARGETS}" STREQUAL "")
    set(_requested_targets "$ENV{GPU_TARGETS}")
  elseif(NOT "$ENV{AMDGPU_TARGETS}" STREQUAL "")
    set(_requested_targets "$ENV{AMDGPU_TARGETS}")
  else()
    set(_requested_targets "${DEFAULT_GPU_TARGETS}")
  endif()

  string(REPLACE "," ";" _requested_targets "${_requested_targets}")
  list(TRANSFORM _requested_targets STRIP)
  list(REMOVE_DUPLICATES _requested_targets)
  # Match complete base IDs and preserve feature suffixes for compiler validation.
  list(JOIN ROCSHMEM_SUPPORTED_GPU_ARCHS "|" _supported_regex)
  set(_filtered_targets "${_requested_targets}")
  list(FILTER _filtered_targets INCLUDE REGEX "^(${_supported_regex})(:|$)")
  if(NOT _filtered_targets)
    message(FATAL_ERROR "No supported GPU targets in '${_requested_targets}'. Supported: ${ROCSHMEM_SUPPORTED_GPU_ARCHS}")
  elseif(NOT _filtered_targets STREQUAL _requested_targets)
    message(STATUS "Filtered GPU targets: ${_requested_targets} -> ${_filtered_targets}")
  endif()
  set(${targets} "${_filtered_targets}" PARENT_SCOPE)
endfunction()
