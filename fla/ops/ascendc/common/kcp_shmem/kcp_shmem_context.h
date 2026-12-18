// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include <cstdint>

namespace KcpShmem {

// Device ABI for the session-owned forward window and per-batch metadata.
constexpr uint32_t kForwardWindowHeader = 5;
constexpr uint32_t kLine = 32;
// 64B cache-line isolated stride for barrierA/barrierB/switchLatch (A5 & A3 safe).
constexpr uint32_t kBarrierStride = 2U * kLine;
enum ExchangeMode : uint32_t {
    kExchangeNone = 0,
    kExchangeAllGather = 1,
    kExchangeScan = 2,
    kExchangeDirect = 3,
    kExchangeGatherPruned = 4,
    kExchangeIntraDirectRelay = 5,
    kExchangeHierarchicalScan = 6,
};
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
__aicore__
#endif
constexpr bool IsLogSlotExchangeMode(uint32_t mode)
{
    return mode == kExchangeScan || mode == kExchangeIntraDirectRelay || mode == kExchangeHierarchicalScan;
}
constexpr uint32_t kMaxHostEpoch = 0x7fffffffU;
constexpr uint32_t kMrPhaseBits = 4U;
constexpr uint32_t kMrMaxPhases = 1U << kMrPhaseBits;
// Conservative host-epoch ceiling for 4-bit phase encoding:
// ((kMaxMrHostEpoch << 4) | 15) == 0x7fffffef < 0x7fffffff < kShmemForwardError.
constexpr uint32_t kMaxMrHostEpoch = 0x07fffffeU;
// This diagnostic state persists for the lifetime of the forward window.
constexpr uint32_t kShmemForwardError = 0xffffffffU;
}
