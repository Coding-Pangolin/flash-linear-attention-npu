// SPDX-License-Identifier: BSD-3-Clause
// Clean-Sheet V2.2 PrepTile Micro-Kernel Umbrella Header:
//   - prep_v2_layout.h : PrepKeyTraits, UB/L1 byte-budget maps, Mode-4 Flags, PrepTileArgs
//   - prep_v2_cube.h   : Cube Two-Pass Scores + WU PreMerge64 (__DAV_C310_CUBE__)
//   - prep_v2_vec_p0.h : Vector P0 Prefetch, 1-Pass Speculative Guard, Repair & Export (__DAV_C310_VEC__)
//   - prep_v2_vec_p2.h : Vector Pure-FP32 Inverse, PostInv Writeback & Batch Loops (__DAV_C310_VEC__)
#pragma once

#include "prep_v2_layout.h"
#include "prep_v2_cube.h"
#include "prep_v2_vec_p0.h"
#include "prep_v2_vec_p2.h"

namespace KcpV2 {

// ============================================================================
// Contract #1: Contiguous Pair-Range PrepTile Entry for Super-Tile & r0 L2 Ring
//   - template <bool kBypassColdL2>:
//       * Mid mode:      kBypassColdL2 = true  (Zone C-Fwd bypasses L2 -> -4.6%)
//       * r0 L2 Ring:    kBypassColdL2 = false (Zone H + Zone C-Fwd all hot in L2 Ring!)
//   - Decoupled cachePairBase allows writing either directly into global 3-Zone
//     cache [head * maxPairs + pairBegin] OR core-private L2 Ring [coreId * stride].
//   - Ends with IntraCoreFenceV2() so subsequent Sum64/FwdTile on the same core
//     sees all Cube FIX and AIV MTE3 writes with zero SyncAll and zero races.
// ============================================================================
// Dual-Segment Continuous PrepTile Range (zero drain & zero PipeBarrier between seg A and seg B!)
// When pairCountB == 0, executes seg A only via the exact same single call site!
template <uint32_t KeyId,
          bool kBypassColdL2,
          bool GateFp32 = false,
          bool BetaFp32 = false,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0),
          bool BypassRawL2 = true,
          bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunPrepTileDualRangeV2(
    const __gm__ PrepTileArgs* args,
    uint32_t coreId,
    uint32_t lane,
    uint32_t headA,
    uint32_t pairBeginA,
    uint32_t pairCountA,
    uint64_t cachePairBaseA,
    uint32_t headB,
    uint32_t pairBeginB,
    uint32_t pairCountB,
    uint64_t cachePairBaseB,
    bool initTables = true,
    bool doFence = true)
{
    const uint32_t nbA = (pairCountA + 1U) / 2U;
    const uint32_t nbB = (pairCountB + 1U) / 2U;
    const uint32_t totalBatches = nbA + nbB;
    if (totalBatches == 0U) {
        return;
    }
    const uint32_t totalChunks = args->totalChunks;

#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)headA; (void)headB; (void)initTables;
    DetailCube::InitCubeSpr();
    bool initUpper0 = true;
    bool initUpper1 = true;
    for (uint32_t k = 0U; k <= totalBatches; ++k) {
        if (k > 0U) {
            const uint32_t pb = k - 1U;
            const bool isB    = (pb >= nbA);
            const uint32_t si = isB ? (pb - nbA) : pb;
            const uint32_t pCnt = isB ? pairCountB : pairCountA;
            const uint32_t off  = si * 2U;
            const uint32_t base = (isB ? pairBeginB : pairBeginA) + off;
            const uint32_t cnt  = (off + 2U <= pCnt) ? 2U : 1U;
            const uint64_t cBase = (isB ? cachePairBaseB : cachePairBaseA) + off;
            DetailCube::CubeFormWuPreMergeBatch<SingleQuantFuse, kBypassColdL2>(
                args, cBase, base, cnt, pb & 1U, totalChunks, (k > 1U));
        }
        if (k < totalBatches) {
            const bool isB    = (k >= nbA);
            const uint32_t si = isB ? (k - nbA) : k;
            const uint32_t pCnt = isB ? pairCountB : pairCountA;
            const uint32_t off  = si * 2U;
            const uint32_t base = (isB ? pairBeginB : pairBeginA) + off;
            const uint32_t cnt  = (off + 2U <= pCnt) ? 2U : 1U;
            const uint64_t cBase = (isB ? cachePairBaseB : cachePairBaseA) + off;
            DetailCube::CubeFormScoresBatch<SingleQuantFuse, kBypassColdL2>(
                args, cBase, base, cnt, k & 1U, totalChunks, (k > 0U), initUpper0, initUpper1);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
    if (doFence) {
        IntraCoreFenceV2();
    } else {
        AscendC::PipeBarrier<PIPE_ALL>();
    }

#elif defined(__DAV_C310_VEC__)
    using Traits = PrepKeyTraits<KeyId>;
    if (initTables) {
        DetailVec::InitPersistentTables();
    }

    const uint32_t seqLen   = args->seqLen;
    const uint32_t dtBiasUb = PrepUbMap::kInput + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffDtBias;
    const uint32_t qkHeadA  = headA / args->qkGroup;
    const uint32_t qkHeadB  = headB / args->qkGroup;
    const GateKindV2 gateKind = ResolveGateKindV2<KeyId>(args->mathMode);
    const float defaultAlpha = (gateKind == GateKindV2::BoundedSigmoid)
        ? ((args->logAlpha != 0U) ? -1.0f : 1.0f) : 0.0f;
    float alphaA = defaultAlpha;
    float alphaB = defaultAlpha;
    if (gateKind != GateKindV2::DirectLog) {
        if (args->aLog != 0ULL) {
            const __gm__ float* aPtr = reinterpret_cast<__gm__ const float*>(args->aLog);
            if (gateKind == GateKindV2::BoundedSigmoid) {
                if (args->logAlpha != 0U) {
                    auto tmp = DetailVec::UbT<float>(dtBiasUb, 8U);
                    const float rawA = aPtr[headA];
                    AscendC::Duplicate(tmp, rawA, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tmp, tmp, 8);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    alphaA = -tmp.GetValue(0U);
                    if (alphaA == 0.0f) { alphaA = -1.17549435e-38f; }
                    if (nbB > 0U) {
                        if (headB == headA) {
                            alphaB = alphaA;
                        } else {
                            const float rawB = aPtr[headB];
                            AscendC::Duplicate(tmp, rawB, 8);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(tmp, tmp, 8);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            alphaB = -tmp.GetValue(0U);
                            if (alphaB == 0.0f) { alphaB = -1.17549435e-38f; }
                        }
                    }
                } else {
                    alphaA = aPtr[headA];
                    if (nbB > 0U) {
                        alphaB = aPtr[headB];
                    }
                }
            } else {
                alphaA = aPtr[headA];
                if (nbB > 0U) {
                    alphaB = aPtr[headB];
                }
            }
        }
        if (args->dtBias != 0ULL) {
            const uint32_t initH = (nbA > 0U) ? headA : headB;
            AscendC::GlobalTensor<float> dtGm;
            dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->dtBias) + static_cast<uint64_t>(initH) * kDim);
            AscendC::DataCopy(DetailVec::UbT<float>(dtBiasUb, kDim), dtGm, kDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
        } else {
            AscendC::Duplicate(DetailVec::UbT<float>(dtBiasUb, kDim), 0.0f, kDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    uint32_t repairedMask = 0U;
    for (uint32_t k = 0U; k <= totalBatches; ++k) {
        if (k < totalBatches) {
            const bool isB      = (k >= nbA);
            const uint32_t si   = isB ? (k - nbA) : k;
            const uint32_t pCnt = isB ? pairCountB : pairCountA;
            const uint32_t off  = si * 2U;
            const uint32_t base = (isB ? pairBeginB : pairBeginA) + off;
            const uint32_t cnt  = (off + 2U <= pCnt) ? 2U : 1U;
            const uint64_t cBase = (isB ? cachePairBaseB : cachePairBaseA) + off;
            const uint32_t curH  = isB ? headB : headA;
            const uint32_t curQk = isB ? qkHeadB : qkHeadA;
            const float curAlpha = isB ? alphaB : alphaA;

            // Reload dtBias ONLY when transitioning from seg A -> seg B with different head!
            if (gateKind != GateKindV2::DirectLog) {
                if (k == nbA && nbA > 0U && headB != headA && args->dtBias != 0ULL) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(5);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(5);
                    AscendC::GlobalTensor<float> dtGm;
                    dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->dtBias) + static_cast<uint64_t>(headB) * kDim);
                    AscendC::DataCopy(DetailVec::UbT<float>(dtBiasUb, kDim), dtGm, kDim);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
                }
            }

            DetailVec::RunAivP0Batch<KeyId, GateFp32, BetaFp32, SingleQuantFuse, BypassRawL2, kBypassColdL2, WriteTrainAux>(
                args, cBase, coreId, lane, curH, curQk, seqLen, totalChunks, curAlpha,
                k & 1U, base, cnt, (k > 0U), (k >= 2U), (k >= 2U), (k >= 2U), repairedMask);
        }
        if (k > 0U) {
            const uint32_t pb    = k - 1U;
            const bool isB       = (pb >= nbA);
            const uint32_t si    = isB ? (pb - nbA) : pb;
            const uint32_t pCnt  = isB ? pairCountB : pairCountA;
            const uint32_t off   = si * 2U;
            const uint32_t base  = (isB ? pairBeginB : pairBeginA) + off;
            const uint32_t cnt   = (off + 2U <= pCnt) ? 2U : 1U;
            const uint64_t cBase = (isB ? cachePairBaseB : cachePairBaseA) + off;
            const uint32_t pH    = isB ? headB : headA;

            const bool prefNext  = (k + 1U < totalBatches);
            const uint32_t nb    = k + 1U;
            const bool nIsB      = (nb >= nbA);
            const uint32_t nSi   = nIsB ? (nb - nbA) : nb;
            const uint32_t nPCnt = nIsB ? pairCountB : pairCountA;
            const uint32_t nOff  = nSi * 2U;
            const uint32_t nBase = (nIsB ? pairBeginB : pairBeginA) + nOff;
            const uint32_t nCnt  = (nOff + 2U <= nPCnt) ? 2U : 1U;
            const uint32_t nH    = nIsB ? headB : headA;
            const uint32_t nQk   = nIsB ? qkHeadB : qkHeadA;

            DetailVec::RunAivP2PostBatch<KeyId, GateFp32, BetaFp32, SingleQuantFuse, BypassRawL2, kBypassColdL2, WriteTrainAux>(
                args, cBase, coreId, lane, pH, nH, nQk, seqLen, totalChunks,
                pb & 1U, base, cnt, (k == totalBatches && totalBatches >= 2U),
                prefNext, nBase, nCnt, repairedMask);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
    if (totalBatches >= 2U) {
        DetailVec::WaitCubeMte3(PrepFlags::SlotFree((totalBatches - 2U) & 1U));
    }
    DetailVec::WaitCubeMte3(PrepFlags::SlotFree((totalBatches - 1U) & 1U));
    if (doFence) {
        IntraCoreFenceV2();
    } else {
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#else
    (void)args; (void)coreId; (void)lane; (void)headA; (void)pairBeginA; (void)pairCountA; (void)cachePairBaseA;
    (void)headB; (void)pairBeginB; (void)pairCountB; (void)cachePairBaseB; (void)initTables; (void)doFence;
    (void)totalChunks;
#endif
}

template <uint32_t KeyId,
          bool kBypassColdL2,
          bool GateFp32 = false,
          bool BetaFp32 = false,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0),
          bool BypassRawL2 = true,
          bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunPrepTileRangeV2(
    const __gm__ PrepTileArgs* args,
    uint32_t coreId,
    uint32_t lane,
    uint32_t head,
    uint32_t pairBegin,
    uint32_t pairCount,
    uint64_t cachePairBase,
    bool initTables = true,
    bool doFence = true)
{
    RunPrepTileDualRangeV2<KeyId, kBypassColdL2, GateFp32, BetaFp32, SingleQuantFuse, BypassRawL2, WriteTrainAux>(
        args, coreId, lane, head, pairBegin, pairCount, cachePairBase, head, 0U, 0U, 0ULL, initTables, doFence);
}

} // namespace KcpV2
