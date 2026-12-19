// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "kcp_shmem_context.h"

namespace KcpShmem {
constexpr uint32_t kState = 128 * 128 * sizeof(float);
constexpr uint32_t kSummary = 2 * kState;
constexpr uint32_t kPrefixWorker = 256 * 1024;
constexpr uint32_t kForwardA5ComputeGroups = 32;

// One receive slot per logical source. A rank never sends to itself, so its
// own source slot doubles as the staging area for its outgoing summary.
struct GatherWindow {
    uint64_t payloadBytes;
    uint32_t signals;
    uint32_t barrierRounds;
    uint64_t states;
    uint64_t scratch;
    uint64_t ready;
    uint64_t free;
    uint64_t staging;
    uint64_t received;
    uint64_t sent;
    uint64_t completed;
    uint64_t barrierA;
    uint64_t barrierB;
    uint64_t switchLatch;
    uint64_t bytes;
};

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
__aicore__
#endif
constexpr GatherWindow BuildGatherWindow(uint32_t ranks, uint32_t headCapacity, uint32_t mode,
                                         bool localStateScratch = true)
{
    uint32_t barrierRounds = 0;
    for (uint32_t distance = 1; distance < ranks; distance <<= 1) {
        ++barrierRounds;
    }
    uint32_t signals = ranks;
    uint32_t slots = ranks;
    if (IsLogSlotExchangeMode(mode)) {
        signals = barrierRounds;
        slots = signals + 1;
    }
    const uint64_t payload = uint64_t{headCapacity} * kSummary;
    const uint64_t states = uint64_t{slots} * payload;
    const uint64_t scratch = states + (localStateScratch ? uint64_t{headCapacity} * kState : 0);
    const uint32_t workers = headCapacity < kForwardA5ComputeGroups ? headCapacity : kForwardA5ComputeGroups;
    const uint64_t ready = scratch + (localStateScratch ? uint64_t{workers} * kPrefixWorker : 0);
    // Quadruple ready lines for log-slot modes so Wave 7 multi-wave streaming can signal
    // up to 4 waves (ready[w * signals + slot], w = 0..3) independently with zero extra payload HBM.
    // SHMEM Arena ABI v5 note: appends 64B-aligned barrierA/barrierB/switchLatch within the
    // existing 2 MiB heap rounding slack (0 B heap_bytes delta); upgrade host runtime and OPP together.
    const uint32_t readyLines = IsLogSlotExchangeMode(mode) ? (4U * signals) : signals;
    const uint64_t free = ready + uint64_t{readyLines} * kLine;
    const uint64_t staging = free + uint64_t{signals} * kLine;
    const uint64_t received = staging + 2 * kLine;
    const uint64_t sent = received + kLine;
    const uint64_t completed = received + 2 * kLine;
    const uint64_t afterCompleted = received + 3 * kLine;
    const uint64_t barrierA = (afterCompleted + kBarrierStride - 1ULL) & ~(uint64_t{kBarrierStride} - 1ULL);
    const uint64_t barrierB = barrierA + uint64_t{barrierRounds} * kBarrierStride;
    const uint64_t switchLatch = barrierB + uint64_t{barrierRounds} * kBarrierStride;
    const uint64_t bytes = switchLatch + kBarrierStride;
    return {payload, signals, barrierRounds, states, scratch, ready, free, staging,
            received, sent, completed, barrierA, barrierB, switchLatch, bytes};
}
} // namespace KcpShmem
