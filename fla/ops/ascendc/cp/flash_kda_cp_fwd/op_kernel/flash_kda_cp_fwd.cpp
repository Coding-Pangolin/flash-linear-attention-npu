// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "kernel_operator.h"
#include "flash_kda_cp_fwd_tiling.h"
#include "flash_kda_cp_fwd_tiling_key.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#ifndef ACLSHMEM_SOC_950
#define ACLSHMEM_SOC_950
#endif
#include "arch35/gather_forward.h"
#include "switch_reset_prologue.h"
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
using namespace KcpShmem;
namespace {
constexpr uint32_t kMaxHeads = 128;

__aicore__ inline bool DecodeGather(GM_ADDR context, GM_ADDR meta, const FlashKdaCpFwdTiling& td,
                                    GatherForward& p)
{
    const auto* ctx = reinterpret_cast<__gm__ const int64_t*>(context);
    const auto rank = ctx[1];
    const auto address = static_cast<uint64_t>(ctx[2]);
    const auto capacity = ctx[4];
    const auto mode = ctx[0];
    if (mode < kExchangeAllGather || mode > kExchangeHierarchicalScan ||
        (td.exchangeMode != kExchangeNone && td.exchangeMode != mode &&
         !(IsLogSlotExchangeMode(mode) && IsLogSlotExchangeMode(td.exchangeMode))) ||
        rank < 0 || rank >= td.ranks || capacity < td.heads || capacity > kMaxHeads ||
        address == 0 || address % kLine != 0) {
        return false;
    }
    const auto window = BuildGatherWindow(td.ranks, capacity, mode);
    if (ctx[3] != window.bytes) {
        return false;
    }
    const auto* peers = ctx + kForwardWindowHeader;
    // Creation verifies the world and local PE before publishing this immutable
    // descriptor. AIC and AIV must take the same validation exits.
    p.arena = reinterpret_cast<GM_ADDR>(address);
    p.window = window;
    for (uint32_t source = 0; source < td.ranks; ++source) {
        if (peers[source] < 0 || peers[source] >= td.ranks) {
            return false;
        }
    }
    p.rankToPe = peers;
    p.rank = rank;
    if (td.preNumRanks > rank || td.postNumRanks >= td.ranks - rank) {
        return false;
    }
    const auto* offsets = reinterpret_cast<__gm__ const int32_t*>(meta);
    if (offsets[0] != 0 || offsets[td.segments] != td.tokens) {
        return false;
    }
    uint32_t chunks = 0;
    for (uint32_t segment = 0; segment < td.segments; ++segment) {
        if (offsets[segment + 1] <= offsets[segment]) {
            return false;
        }
        if (td.savedChunks != 0) {
            chunks += (static_cast<uint32_t>(offsets[segment + 1] - offsets[segment]) + 31U) / 32U;
        }
    }
    if (chunks != td.savedChunks) {
        return false;
    }
    p.offsets = meta;
    p.firstSource = rank - td.preNumRanks;
    p.postNumRanks = td.postNumRanks;
    p.exchangeMode = td.exchangeMode;
    return true;
}
} // namespace
#endif

template<uint32_t KERNEL_ID>
__global__ __aicore__ void flash_kda_cp_fwd(
    GM_ADDR commContext, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate, GM_ADDR beta,
    GM_ADDR alpha, GM_ADDR bias, GM_ADDR offsets, GM_ADDR initialState, GM_ADDR output, GM_ADDR finalState,
    GM_ADDR h0, GM_ADDR aqk, GM_ADDR akk, GM_ADDR gk, GM_ADDR w, GM_ADDR qg, GM_ADDR kg,
    GM_ADDR vNew, GM_ADDR h, GM_ADDR qHat, GM_ADDR kHat, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FlashKdaCpFwdTiling);
    GET_TILING_DATA(td, tiling);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    using T = KeyTraits<KERNEL_ID>;
    using Save = typename T::Save;
    GatherForward gather{};
    gather.q = q;
    gather.k = k;
    gather.v = v;
    gather.gate = gate;
    gather.beta = beta;
    gather.alpha = td.hasAlpha ? alpha : nullptr;
    gather.bias = td.hasBias ? bias : nullptr;
    // Local segments enumerate consecutive global sequences, including a possible
    // leading continuation. Keep byte arithmetic wide for large packed batches.
    gather.hasInitialState = td.hasInitialState != 0U;
    gather.initialState = td.hasInitialState ? initialState + td.globalSeqStart * td.heads * kState : nullptr;
    gather.output = output;
    gather.finalState = finalState;
    gather.ranks = td.ranks;
    gather.tokens = td.tokens;
    gather.segments = td.segments;
    gather.heads = td.heads;
    gather.qkGroup = td.qkGroup ? td.qkGroup : 1U;
    gather.workers = td.workers;
    gather.controlWorker = td.controlWorker;
    gather.epoch = td.epoch;
    gather.gateFlags = td.gateFlags;
    gather.queryScale = td.queryScale;
    gather.lowerBound = td.lowerBound;
    gather.inputStrides = td.useInputStrides ? td.inputStrides : nullptr;
    gather.saveFinal = td.saveFinal;
    gather.stateVFirst = td.stateVFirst;
    gather.relativeScores = td.relativeScores;
    gather.useGateInKernel = td.useGateInKernel;
    gather.useQkL2Norm = td.useQkL2Norm;
    gather.useBetaSigmoid = td.useBetaSigmoid;
    gather.prepareCacheChunks = td.prepareCacheChunks;
    gather.scanFlags = td.scanFlags;
    gather.prepareCacheHeads = td.prepareCacheHeads;
    gather.wavePlan = td.wavePlan;
    if constexpr (Save::writeTrainingH0) {
        if (td.saveTraining) {
            gather.caches = {h0, aqk, akk,
                             (Save::mayWriteFullActivations && td.disableRecompute) ? gk : nullptr,
                             (Save::mayWriteFullActivations && td.disableRecompute) ? w : nullptr,
                             (Save::mayWriteFullActivations && td.disableRecompute) ? qg : nullptr,
                             (Save::mayWriteFullActivations && td.disableRecompute) ? kg : nullptr,
                             (Save::mayWriteFullActivations && td.disableRecompute) ? vNew : nullptr, nullptr,
                             td.useQkL2Norm ? qHat : nullptr, td.useQkL2Norm ? kHat : nullptr,
                             td.useQkL2Norm ? qRstd : nullptr, td.useQkL2Norm ? kRstd : nullptr,
                             td.useBetaSigmoid ? betaEff : nullptr, 0};
        }
    }
    if constexpr (Save::writeChunkState) {
        gather.caches.h = td.savedChunks != 0 ? h : nullptr;
        gather.caches.chunks = td.savedChunks;
    }
    bool valid = DecodeGather(commContext, offsets, td, gather);
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
    if constexpr (T::isMR) {
        valid = valid && CanRunMultiRootStripedTree<T::save != SavePolicy::INFER>(gather);
    } else if constexpr (T::isCommFallback) {
        if ((td.scanFlags & kScanFlagMultiRoot2Wave) != 0U) {
            const uint32_t width = (td.scanFlags >> 8U) & 0xffU;
            const bool r4 = (td.scanFlags & kScanFlagStageBRadix4) != 0U;
            valid = valid && CanRunMultiRootStripedTree(gather) && width != 0U &&
                CanRunMultiRoot2Wave(gather, width, td.ranks / width, MultiRootStageBSlots(td.ranks / width, r4));
        } else {
            valid = valid && CanRunHierarchicalScan(gather) &&
                (!(td.wavePlan & 8U) || IsHierWaveOverlap(gather));
        }
    } else if constexpr (T::isFlat) {
        valid = valid && (!(td.wavePlan & 1U) || IsMultiWaveStream(gather));
    }
#endif
    if (valid) {
        if ((gather.wavePlan & kFlagSwitchReset) != 0U && gather.ranks > 1U) {
            if (!RunSwitchResetPrologue(gather)) {
                return;
            }
        }
        using Policy = typename T::Math;
        if constexpr (Policy::kGuard) {
            // Private prefix, independent of whether this rank owns a PrepareCache.
            gather.repair = workspace;
            workspace += td.workers * kRepairWorkerBytes;
        }
        RunFamily<T>(gather, workspace);
#if defined(__DAV_C310_VEC__)
    } else if (gather.arena != nullptr) {
        if ASCEND_IS_AIV {
            if (AscendC::GetBlockIdx() == 0) {
                if ((gather.wavePlan & kFlagSwitchReset) != 0U && gather.ranks > 1U &&
                    gather.rankToPe != nullptr) {
                    PropagateSwitchResetError(gather);
                }
                Mark(gather.arena + gather.window.completed, kError);
                Mark(gather.arena + gather.window.received, kError);
                Mark(gather.arena + gather.window.sent, kError);
            }
        }
#endif
    }
#endif
}
