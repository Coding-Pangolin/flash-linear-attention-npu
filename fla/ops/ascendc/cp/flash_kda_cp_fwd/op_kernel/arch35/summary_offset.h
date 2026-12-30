// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>

namespace KcpShmem {
#if defined(__NPU_ARCH__)
__aicore__
#endif
constexpr uint64_t SummaryRowOffset(uint32_t row, uint32_t cols)
{
    return uint64_t{row} * cols;
}
} // namespace KcpShmem
