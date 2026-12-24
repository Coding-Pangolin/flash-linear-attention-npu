// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "forward_policy.h"

constexpr uint64_t kChunkRecurrenceWorkerBytes = 802 * 1024;

namespace KcpShmem {
constexpr uint32_t kRepairBankBytes = 2U * 32U * 32U * sizeof(float);
constexpr uint32_t kRepairWorkerBytes = 2U * 2U * kRepairBankBytes;
// WavePlan bit 17 triggers the in-stream B2 barrier + local control-plane reset prologue.
constexpr uint32_t kFlagSwitchReset = 1U << 17;
// WavePlan bit 18 selects Clean-Sheet V2.1 3-Zone cache + whole-head PrepTile -> E||M Sum128 -> FwdTile.
constexpr uint32_t kFlagV2Cache3Zone = 1U << 18;
// WavePlan bit 19 selects Clean-Sheet V2.1 Rank0 L2 Ring (S=8/16) when waveHeads > workers / 2.
constexpr uint32_t kFlagV2Rank0Ring = 1U << 19;
// WavePlan bit 20 selects single-node (N==1, udma_peers==0) 4K 2-Wave Early-Emit MR.
constexpr uint32_t kFlagMrIntraNode2Wave = 1U << 20;

struct RuntimeMath {
    GateKind gate;
    bool norm;
    bool beta;
};
} // namespace KcpShmem

struct FlashKdaCpFwdTiling {
    uint32_t tokens;
    uint32_t ranks;
    uint32_t segments;
    uint32_t heads;
    uint32_t workers;
    uint32_t controlWorker;
    uint32_t epoch;
    uint32_t gateFlags;
    uint32_t hasBias;
    uint32_t saveFinal;
    uint32_t useInputStrides;
    uint32_t preNumRanks;
    uint32_t postNumRanks;
    uint32_t exchangeMode;
    float queryScale;
    float lowerBound;
    uint32_t saveTraining;
    uint32_t disableRecompute;
    uint32_t savedChunks;
    uint32_t stateVFirst;
    uint32_t relativeScores;
    uint32_t useGateInKernel;
    uint32_t useQkL2Norm;
    uint32_t useBetaSigmoid;
    uint32_t hasAlpha;
    uint32_t hasInitialState;
    uint64_t inputStrides[5][3];
    uint64_t systemWorkspace;
    uint32_t prepareCacheChunks;
    uint32_t scanFlags;
    uint32_t prepareCacheHeads;
    uint32_t wavePlan;
    uint64_t globalSeqStart;
    uint32_t qkGroup;
};
