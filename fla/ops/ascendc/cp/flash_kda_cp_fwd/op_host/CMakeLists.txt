# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
set(_shmem "$ENV{SHMEM_ROOT}")
file(STRINGS "${_shmem}/VERSION" _shmem_version LIMIT_COUNT 1)
if(NOT _shmem_version STREQUAL "1.7.0")
    message(FATAL_ERROR "KCP SHMEM forward requires SHMEM v1.7.0")
endif()

add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE flash_kda_cp_fwd_def.cpp)
endif()
add_modules_sources(OPTYPE flash_kda_cp_fwd ACLNNTYPE aclnn_inner)
option(KCP_PROFILE_STAGE "Enable in-kernel KCP stage cycle tracing (stage_trace.h)" OFF)
set(_kcp_stage_options -DKCP_SHMEM_SCAN_L1_SUMMARY -DKCP_SHMEM_REUSE_ZERO_TAIL -DKCP_SHMEM_SCAN_SCORE_OVERLAP -DKCP_SHMEM_SCAN_RELEASE_DELTA)
if(KCP_PROFILE_STAGE)
    list(APPEND _kcp_stage_options -DKCP_STAGE_TRACE)
endif()
set_property(SOURCE
    "${CMAKE_CURRENT_LIST_DIR}/op_api/aclnn_flash_kda_cp_fwd.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/op_tiling/flash_kda_cp_fwd_tiling.cpp"
    APPEND PROPERTY COMPILE_DEFINITIONS KCP_SHMEM_REUSE_ZERO_TAIL)
add_ops_compile_options(OP_NAME FlashKdaCpFwd OPTIONS
    "-I${_shmem}/include" "-I${_shmem}/src" "-I${_shmem}/src/device"
    ${_kcp_stage_options}
    --cce-auto-sync=off -Wno-deprecated-declarations)
include("${OPS_ADV_CMAKE_DIR}/kcp_shmem.cmake")
kcp_add_shmem_rdma_option(FlashKdaCpFwd "${_shmem}")
