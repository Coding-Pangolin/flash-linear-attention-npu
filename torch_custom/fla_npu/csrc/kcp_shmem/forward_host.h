// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "aclnn/opdev/platform.h"
#include "kcp_shmem/session_api.h"

namespace KcpShmem {
const char* PlanForward(NpuArch arch, const KcpHostConfig& config, KcpForwardPlan& plan);
int InitializeForward(const KcpForwardPlan&, const KcpHostConfig&, uint8_t* arena,
                      const int64_t* peers, int64_t* words);
int CheckForward(const KcpForwardPlan&, const KcpHostConfig&, uint8_t* arena, uint32_t epoch);
int ResetForward(const KcpForwardPlan&, const KcpHostConfig&, uint8_t* arena);
} // namespace KcpShmem
