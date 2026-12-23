// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "kcp_shmem_context.h"

namespace KcpShmem {
constexpr uint32_t kState = 128 * 128 * sizeof(float);
constexpr uint32_t kSummary = 2 * kState;
constexpr uint32_t kPrefixWorker = 256 * 1024;
// Core-count-independent latch + optional stage_trace area (64B-aligned):
// [0..16 KiB): mutually exclusive ScanLatch / MultiRootLatch
// [16..48 KiB): optional stage_trace (up to 256 slots * 128 B = 32 KiB)
constexpr uint64_t kWindowLatchBytes = 48ULL * 1024ULL;

// Log-slot receive window with one staging send slot and core-independent latch area.
struct GatherWindow {
    uint64_t payloadBytes;
    uint32_t signals;
    uint32_t barrierRounds;
    uint64_t states;
    uint64_t latch;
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
    (void)mode;
    uint32_t barrierRounds = 0;
    for (uint32_t distance = 1; distance < ranks; distance <<= 1) {
        ++barrierRounds;
    }
    const uint32_t signals = barrierRounds;
    const uint32_t slots = signals + 1;
    const uint64_t payload = uint64_t{headCapacity} * kSummary;
    const uint64_t states = uint64_t{slots} * payload;
    const uint64_t latch = states + (localStateScratch ? uint64_t{headCapacity} * kState : 0);
    const uint64_t ready = latch + (localStateScratch ? kWindowLatchBytes : 0);
    // Quadruple ready lines for log-slot modes so multi-wave streaming can signal
    // up to 4 waves (ready[w * signals + slot], w = 0..3) independently with zero extra payload HBM.
    // SHMEM Arena ABI v6: replaces core-coupled per-worker scratch with fixed 48 KiB window.latch
    // (-8 MiB SHMEM heap per rank) and unified log-slot layout; upgrade host runtime and OPP together.
    const uint32_t readyLines = 4U * signals;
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
    return {payload, signals, barrierRounds, states, latch, ready, free, staging,
            received, sent, completed, barrierA, barrierB, switchLatch, bytes};
}
} // namespace KcpShmem
