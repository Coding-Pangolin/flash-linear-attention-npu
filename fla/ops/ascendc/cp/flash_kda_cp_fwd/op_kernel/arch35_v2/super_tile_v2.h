// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Clean-Sheet V2.1 Phase 1.5: Same-Head Contiguous Super-Tile + Fused 3-Zone Sum128 Scheduler
//   - Compile-time tunable kSuperTilePairs (S=16 primary = 8 Quads/Super-Tile, S=8 A/B = 4 Quads/Super-Tile)
//   - Single-call-site unified task executors keep AIV/AIC I-Cache footprint compact (< 25 KiB/kernel,
//     icache_miss = 0.0%) while maintaining strictly HOT_CALL=0 and 0-Spill!
//   - Mode A (RunFusedMidPrepSumV2):
//       PrepTile<kBypassColdL2=true>(superTile) -> L2 hot Zone H (<= 25 MiB @ S=16, >= 99% L2 Hit) ->
//       Fused 3-Zone Sum128 (S 100% UB resident, 0 S_B L2 round-trips, 0 SyncAll inside loop;
//       supports Dual/Single heads + TailSplitGroup + halfSubOnly + midpoint export + GVA + odd/partial tails)
//   - Mode B (RunMidFull3StageV2):
//       Mode A + incoming state h0 injection + 3-Zone FwdTile<kBypassCacheReadL2=true>
//   - Mode C (RunRank0L2RingV2):
//       Unified Zero-HBM-Cache L2 Sliding Window:
//       PrepTile<kBypassColdL2=false>(superTile -> L2 Ring) -> FwdTile<kBypassCacheReadL2=false>(<- L2 Ring)
//       + Wave-2 DualStream TailSplit with Fused 3-Zone Sum128 Phase A (0 intra-core Compose!).
#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "cache_3zone_v2.h"
#ifndef KCP_V2_SUM_MODE
#define KCP_V2_SUM_MODE 1282
#endif

#include "prep_tile_v2.h"
#if KCP_V2_SUM_MODE == 64
#include "sum64_asym_v2.h"
#elif KCP_V2_SUM_MODE == 128
#include "sum128_l2_v2.h"
#elif KCP_V2_SUM_MODE == 1282
#include "sum128_em_v2.h"
#else
#error "Unsupported KCP_V2_SUM_MODE (must be 64, 128, or 1282)"
#endif
#include "fwd_tile_v2.h"

namespace KcpV2 {

// Unified runtime arguments for all 3 Super-Tile modes (ABI-invariant!)
struct alignas(64) SuperTileArgs {
    PrepTileArgs prep;
#if KCP_V2_SUM_MODE == 64
    Sum64Args    sum;
#else
    Sum128Args   sum;
#endif
    FwdTileArgs  fwd;
    uint64_t summaryOutBase;     // [H, 128, 256] FP32 final per-head affine summary
    uint64_t halfSubOutBase;     // [H, 128, 256] FP32 optional half-summary (Mid3 oddFullTask / halfSubOnly)
    uint64_t tailSubSumBase;     // [numCores, 128, 256] FP32 TailSplit sub-summaries & prefix summaries
    uint64_t tailInitStateBase;  // [numCores, 128, 128] FP32 TailSplit incoming states
    uint32_t halfSubOnly;        // 1 = Last-rank halfSubOnly mode (compute [0, fullPairs/2) -> halfSubOut)
    uint32_t reserved0;
};

namespace DetailSuperTile {

__aicore__ inline void GetWorkerLaneV2(uint32_t& coreId, uint32_t& lane)
{
#if defined(__DAV_C310_VEC__)
    const uint32_t rawBlk = AscendC::GetBlockIdx();
    coreId = rawBlk >> 1U;
    lane   = rawBlk & 1U;
#elif defined(__DAV_C310_CUBE__)
    coreId = AscendC::GetBlockIdx();
    lane   = 0U;
#else
    coreId = 0U;
    lane   = 0U;
#endif
}

__aicore__ inline GM_ADDR AddrIfNonZero(uint64_t base, uint64_t byteOff)
{
    return (base != 0ULL) ? reinterpret_cast<GM_ADDR>(base + byteOff) : nullptr;
}

#if KCP_V2_SUM_MODE == 64
// Descriptor for a single Prep+Sum task (unifies DualHead, SameHeadSplit2, halfSubOnly, TailSplit, and tiny tails)
struct PrepSumTask {
    uint32_t headA;
    uint32_t headB;
    uint32_t pBeginA;
    uint32_t pBeginB;
    uint32_t dualPairs;       // Number of DualStream Pair64 steps
    uint32_t numTailSteps;    // 0, 1, or 2 SingleStep tail operations
    uint32_t tailHead[2];
    uint32_t tailPair[2];
    uint32_t tailCount[2];    // 2 = Pair64, 1 = odd Chunk32
    uint32_t tailFlags[2];    // bit0: isFirst, bit1: useSlotB
    GM_ADDR  tailExport[2];
    GM_ADDR  dualExportA;     // Non-null to export S_A at end of dualPairs
    GM_ADDR  dualExportB;     // Non-null to export S_B at end of dualPairs
    GM_ADDR  composeEarly;    // Non-null => compose(composeEarly, composeLate -> composeDst)
    GM_ADDR  composeLate;
    GM_ADDR  composeDst;
};

__aicore__ inline void BuildDualHeadTask(
    PrepSumTask& t, uint32_t headA, uint32_t headB, uint32_t fullPairs, bool hasOddTailChunk,
    GM_ADDR outA, GM_ADDR outB)
{
    t.headA        = headA;
    t.headB        = headB;
    t.pBeginA      = 0U;
    t.pBeginB      = 0U;
    t.dualPairs    = fullPairs;
    t.dualExportA  = hasOddTailChunk ? nullptr : outA;
    t.dualExportB  = hasOddTailChunk ? nullptr : outB;
    t.composeEarly = nullptr;
    t.composeLate  = nullptr;
    t.composeDst   = nullptr;
    if (hasOddTailChunk) {
        t.numTailSteps  = 2U;
        t.tailHead[0]   = headA;
        t.tailPair[0]   = fullPairs;
        t.tailCount[0]  = 1U;
        t.tailFlags[0]  = (fullPairs == 0U) ? 1U : 0U;
        t.tailExport[0] = outA;
        t.tailHead[1]   = headB;
        t.tailPair[1]   = fullPairs;
        t.tailCount[1]  = 1U;
        t.tailFlags[1]  = ((fullPairs == 0U) ? 1U : 0U) | 2U;
        t.tailExport[1] = outB;
    } else {
        t.numTailSteps = 0U;
    }
}

__aicore__ inline void BuildSingleHeadTask(
    PrepSumTask& t, uint32_t head, uint32_t pBegin, uint32_t pEnd, bool hasOddTailChunk,
    GM_ADDR outSummary, GM_ADDR outHalfSub, GM_ADDR tmpEarly, GM_ADDR tmpLate)
{
    const uint32_t pairCount = (pEnd > pBegin) ? (pEnd - pBegin) : 0U;
    t.headA = head;
    t.headB = head;
    t.composeEarly = nullptr;
    t.composeLate  = nullptr;
    t.composeDst   = nullptr;

    if (pairCount >= 2U) {
        // SameHeadSplit2: Stream A = [pBegin, pBegin+mid), Stream B = [pBegin+mid, pBegin+2*mid) + tails
        const uint32_t mid = pairCount / 2U;
        const bool hasOddPair  = (pairCount & 1U) != 0U;
        const bool needTailOnB = hasOddPair || hasOddTailChunk;
        GM_ADDR sAOut = (outHalfSub != nullptr) ? outHalfSub : tmpEarly;
        GM_ADDR sBOut = tmpLate;

        t.pBeginA      = pBegin;
        t.pBeginB      = pBegin + mid;
        t.dualPairs    = mid;
        t.dualExportA  = sAOut;
        t.dualExportB  = needTailOnB ? nullptr : sBOut;
        t.composeEarly = sAOut;
        t.composeLate  = sBOut;
        t.composeDst   = outSummary;

        uint32_t nt = 0U;
        if (hasOddPair) {
            t.tailHead[nt]   = head;
            t.tailPair[nt]   = pBegin + 2U * mid;
            t.tailCount[nt]  = 2U;
            t.tailFlags[nt]  = 2U; // isFirst=false, useSlotB=true
            t.tailExport[nt] = hasOddTailChunk ? nullptr : sBOut;
            ++nt;
        }
        if (hasOddTailChunk) {
            t.tailHead[nt]   = head;
            t.tailPair[nt]   = pEnd;
            t.tailCount[nt]  = 1U;
            t.tailFlags[nt]  = 2U; // isFirst=false, useSlotB=true
            t.tailExport[nt] = sBOut;
            ++nt;
        }
        t.numTailSteps = nt;
    } else {
        // Tiny slice (pairCount < 2, e.g. T=65 -> pairCount=1, hasOddTailChunk=true)
        t.pBeginA     = pBegin;
        t.pBeginB     = pBegin;
        t.dualPairs   = 0U;
        t.dualExportA = nullptr;
        t.dualExportB = nullptr;
        uint32_t nt = 0U;
        if (pairCount == 1U) {
            t.tailHead[nt]   = head;
            t.tailPair[nt]   = pBegin;
            t.tailCount[nt]  = 2U;
            t.tailFlags[nt]  = 1U; // isFirst=true, useSlotB=false
            t.tailExport[nt] = hasOddTailChunk ? nullptr : outSummary;
            ++nt;
        }
        if (hasOddTailChunk) {
            t.tailHead[nt]   = head;
            t.tailPair[nt]   = pEnd;
            t.tailCount[nt]  = 1U;
            t.tailFlags[nt]  = (pairCount == 0U) ? 1U : 0U;
            t.tailExport[nt] = outSummary;
            ++nt;
        }
        t.numTailSteps = nt;
    }
}

#else
// Descriptor for a single-head sequential Prep+Sum128 task (unifies full heads, midpoint export,
// halfSubOnly, TailSplit sub-slices, odd Pair64, and odd Chunk32 tails T=65, 8224).
struct Sum128Task {
    uint32_t head;
    uint32_t pBegin;
    uint32_t pMid;         // Optional midpoint cut (when outHalfSub != nullptr && pMid > pBegin && pMid < pEnd)
    uint32_t pEnd;
    bool     hasOddTail;   // Trailing odd Chunk32 at pair index pEnd
    GM_ADDR  outHalfSub;   // Non-null to export midpoint S at pMid without breaking S recurrence
    GM_ADDR  outFinal;     // Final summary export address at pEnd (+ optional odd Chunk32)
};

#endif
} // namespace DetailSuperTile

// ============================================================================
// Mode A: FusedMidPrepSum (PrepTile<kBypassColdL2=true> -> L2 hot -> Sum128)
//   - Single unified task loop: ONLY 1 PrepTile call site + 1 Sum128 call site!
//   - Keeps AIV/AIC binary compact (icache_miss = 0.0%, HOT_CALL = 0, 0-Spill).
// ============================================================================
#if KCP_V2_SUM_MODE == 64
template <uint32_t KeyId,
          uint32_t kSuperTilePairs = kDefaultSuperTilePairs,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0)>
__aicore__ inline __attribute__((always_inline)) void RunFusedMidPrepSumV2(const __gm__ SuperTileArgs* args)
{
    static_assert(kSuperTilePairs >= 1U && (kSuperTilePairs % 2U == 0U || kSuperTilePairs == 1U));
    using namespace DetailSuperTile;

    uint32_t coreId = 0U, lane = 0U;
    GetWorkerLaneV2(coreId, lane);
    const uint32_t numCores    = args->prep.numCores;
    const uint32_t heads       = args->prep.heads;
    const uint32_t maxPairs    = args->prep.maxPairs;
    const uint32_t totalChunks = args->prep.totalChunks;
    const uint32_t fullPairs   = totalChunks / 2U;
    const bool hasOddTailChunk = (totalChunks & 1U) != 0U;
    const bool halfOnly        = (args->halfSubOnly != 0U);
    const uint32_t pSplit      = halfOnly ? 1U : TailSplitGroupV2(heads, numCores, fullPairs);

    // P0-2 SyncAll parity: cores with coreId >= numCores MUST execute the matching SyncAll!
    if (coreId >= numCores) {
        if (!halfOnly && pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
        }
        return;
    }

    const uint64_t coreScratch = args->sum.sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes;
    GM_ADDR tmpEarly = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreTmpEarlyOff);
    GM_ADDR tmpLate  = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreTmpLateOff);

    const uint32_t hBase     = (pSplit > 1U) ? (heads / numCores) * numCores : heads;
    const uint32_t tailHeads = heads - hBase;
    const uint32_t fullIters = (coreId < hBase) ? ((hBase - 1U - coreId) / numCores + 1U) : 0U;
    const uint32_t tailIdx   = (pSplit > 1U) ? (coreId / pSplit) : 0U;
    const uint32_t subId     = (pSplit > 1U) ? (coreId % pSplit) : 0U;
    const bool hasTailTask   = (!halfOnly && pSplit > 1U && tailIdx < tailHeads);

    const uint32_t dualTasks = halfOnly ? 0U : (fullIters / 2U);
    const uint32_t singleFullTasks = halfOnly ? ((fullPairs / 2U > 0U) ? fullIters : 0U) : (fullIters & 1U);
    const uint32_t totalTasks = dualTasks + singleFullTasks + (hasTailTask ? 1U : 0U);

    for (uint32_t ti = 0U; ti < totalTasks; ++ti) {
        PrepSumTask task;
        if (halfOnly) {
            const uint32_t head = coreId + ti * numCores;
            GM_ADDR outHalf = reinterpret_cast<GM_ADDR>(args->halfSubOutBase + static_cast<uint64_t>(head) * kSummaryBytes);
            BuildSingleHeadTask(task, head, 0U, fullPairs / 2U, false, outHalf, nullptr, tmpEarly, tmpLate);
        } else if (ti < dualTasks) {
            const uint32_t headA = coreId + (ti * 2U) * numCores;
            const uint32_t headB = coreId + (ti * 2U + 1U) * numCores;
            GM_ADDR outA = reinterpret_cast<GM_ADDR>(args->summaryOutBase + static_cast<uint64_t>(headA) * kSummaryBytes);
            GM_ADDR outB = reinterpret_cast<GM_ADDR>(args->summaryOutBase + static_cast<uint64_t>(headB) * kSummaryBytes);
            BuildDualHeadTask(task, headA, headB, fullPairs, hasOddTailChunk, outA, outB);
        } else if (ti < dualTasks + singleFullTasks) {
            const uint32_t head = coreId + (fullIters - 1U) * numCores;
            GM_ADDR outSum  = reinterpret_cast<GM_ADDR>(args->summaryOutBase + static_cast<uint64_t>(head) * kSummaryBytes);
            GM_ADDR outHalf = AddrIfNonZero(args->halfSubOutBase, static_cast<uint64_t>(head) * kSummaryBytes);
            BuildSingleHeadTask(task, head, 0U, fullPairs, hasOddTailChunk, outSum, outHalf, tmpEarly, tmpLate);
        } else {
            const uint32_t head = hBase + tailIdx;
            uint32_t pBegin = 0U, pEnd = 0U;
            TailSplitPairRange(fullPairs, pSplit, subId, pBegin, pEnd);
            const bool subOddTail = (subId + 1U == pSplit) && hasOddTailChunk;
            GM_ADDR subOut = reinterpret_cast<GM_ADDR>(
                args->tailSubSumBase + static_cast<uint64_t>(tailIdx * pSplit + subId) * kSummaryBytes);
            BuildSingleHeadTask(task, head, pBegin, pEnd, subOddTail, subOut, nullptr, tmpEarly, tmpLate);
        }

        // Unified Super-Tile + Tail executor with ONLY 1 PrepTile call site!
        const uint32_t numDualTiles = (task.dualPairs + kSuperTilePairs - 1U) / kSuperTilePairs;
        const uint32_t totalPhases  = numDualTiles + task.numTailSteps;
        #pragma nounroll
        for (uint32_t ph = 0U; ph < totalPhases; ++ph) {
            const bool isDualPhase = (ph < numDualTiles);
            const uint32_t off = ph * kSuperTilePairs;
            const uint32_t cnt = isDualPhase
                ? ((task.dualPairs - off < kSuperTilePairs) ? (task.dualPairs - off) : kSuperTilePairs)
                : 1U;
            const uint32_t ts = ph - numDualTiles;

            // Single Dual-Segment Continuous PrepTile<kBypassColdL2=true> call site!
            // Eliminates inter-head PipeBarrier and halves Super-Tile prologue/epilogue drain!
            const uint32_t h0  = isDualPhase ? task.headA : task.tailHead[ts];
            const uint32_t p0A = isDualPhase ? (task.pBeginA + off) : task.tailPair[ts];
            const uint32_t cA  = isDualPhase ? cnt : 1U;
            const uint64_t gA  = static_cast<uint64_t>(h0) * maxPairs + p0A;
            const uint32_t h1  = isDualPhase ? task.headB : h0;
            const uint32_t p0B = isDualPhase ? (task.pBeginB + off) : 0U;
            const uint32_t cB  = isDualPhase ? cnt : 0U;
            const uint64_t gB  = isDualPhase ? (static_cast<uint64_t>(h1) * maxPairs + p0B) : 0ULL;
            RunPrepTileDualRangeV2<KeyId, true, false, false, SingleQuantFuse, true>(
                &args->prep, coreId, lane, h0, p0A, cA, gA, h1, p0B, cB, gB, true, true);

            if (isDualPhase) {
                const uint64_t cA = static_cast<uint64_t>(task.headA) * maxPairs + task.pBeginA + off;
                const uint64_t cB = static_cast<uint64_t>(task.headB) * maxPairs + task.pBeginB + off;
                const bool isLast = (off + cnt == task.dualPairs);
                RunSum64DualStreamStep<false>(
                    &args->sum, coreId, lane, cA, cB, cnt, (off == 0U),
                    isLast ? task.dualExportA : nullptr,
                    isLast ? task.dualExportB : nullptr);
            } else {
                const uint64_t cT = static_cast<uint64_t>(task.tailHead[ts]) * maxPairs + task.tailPair[ts];
                const bool isFirst  = (task.tailFlags[ts] & 1U) != 0U;
                const bool useSlotB = (task.tailFlags[ts] & 2U) != 0U;
                RunSum64SingleStep<false>(
                    &args->sum, coreId, lane, cT, task.tailCount[ts], isFirst, useSlotB, task.tailExport[ts]);
            }
        }

        if (task.composeEarly != nullptr) {
            ComposeAffineSummaryV2<false>(task.composeEarly, task.composeLate, task.composeDst, lane);
        }
    }

    // TailSplitGroup cross-worker summary composition (1 SyncAll ONLY when pSplit > 1!)
    if (!halfOnly && pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
        AscendC::SyncAll<true>();
#endif
        if (tailIdx < tailHeads && subId == 0U) {
            const uint32_t head     = hBase + tailIdx;
            const uint32_t baseSlot = tailIdx * pSplit;
            GM_ADDR outFinal = reinterpret_cast<GM_ADDR>(args->summaryOutBase + static_cast<uint64_t>(head) * kSummaryBytes);
            GM_ADDR accAddr  = reinterpret_cast<GM_ADDR>(args->tailSubSumBase + static_cast<uint64_t>(baseSlot) * kSummaryBytes);
            for (uint32_t s = 1U; s < pSplit; ++s) {
                GM_ADDR laterAddr = reinterpret_cast<GM_ADDR>(
                    args->tailSubSumBase + static_cast<uint64_t>(baseSlot + s) * kSummaryBytes);
                const bool isLastHop = (s + 1U == pSplit);
                if (isLastHop) {
                    ComposeAffineSummaryV2<false>(accAddr, laterAddr, outFinal, lane);
                } else {
                    ComposeAffineSummaryV2<false>(accAddr, laterAddr, tmpEarly, lane);
#if defined(__DAV_C310_VEC__)
                    {
                        constexpr uint32_t kLaneElems = (kDim / 2U) * kWidth;
                        AscendC::GlobalTensor<float> srcGm, dstGm;
                        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tmpEarly));
                        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(laterAddr));
                        auto buf = DetailSum64::UbT<float>(0U, kLaneElems);
                        AscendC::DataCopy(buf, srcGm[lane * kLaneElems], kLaneElems);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                        AscendC::DataCopy(dstGm[lane * kLaneElems], buf, kLaneElems);
                    }
#endif
                    IntraCoreFenceV2();
                    accAddr = laterAddr;
                }
            }
        }
    }
}

#else
template <uint32_t KeyId,
          uint32_t kSuperTilePairs = kDefaultSuperTilePairs,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0)>
__aicore__ inline __attribute__((always_inline)) void RunFusedMidPrepSumV2(const __gm__ SuperTileArgs* args)
{
    static_assert(kSuperTilePairs >= 1U && (kSuperTilePairs % 2U == 0U || kSuperTilePairs == 1U));
    using namespace DetailSuperTile;

    uint32_t coreId = 0U, lane = 0U;
    GetWorkerLaneV2(coreId, lane);
    const uint32_t numCores    = args->prep.numCores;
    const uint32_t heads       = args->prep.heads;
    const uint32_t maxPairs    = args->prep.maxPairs;
    const uint32_t totalChunks = args->prep.totalChunks;
    const uint32_t fullPairs   = totalChunks / 2U;
    const bool hasOddTailChunk = (totalChunks & 1U) != 0U;
    const bool halfOnly        = (args->halfSubOnly != 0U);
    const uint32_t pSplit      = halfOnly ? 1U : TailSplitGroupV2(heads, numCores, fullPairs);

    // P0-2 SyncAll parity: cores with coreId >= numCores MUST execute the matching SyncAll!
    if (coreId >= numCores) {
        if (!halfOnly && pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
        }
        return;
    }

    const uint64_t coreScratch = args->sum.sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes;
    GM_ADDR tmpEarly = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreTmpEarlyOff);

    const uint32_t hBase     = (pSplit > 1U) ? (heads / numCores) * numCores : heads;
    const uint32_t tailHeads = heads - hBase;
    const uint32_t fullIters = (coreId < hBase) ? ((hBase - 1U - coreId) / numCores + 1U) : 0U;
    const uint32_t tailIdx   = (pSplit > 1U) ? (coreId / pSplit) : 0U;
    const uint32_t subId     = (pSplit > 1U) ? (coreId % pSplit) : 0U;
    const bool hasTailTask   = (!halfOnly && pSplit > 1U && tailIdx < tailHeads);

    const uint32_t activeFullTasks = halfOnly ? ((fullPairs / 2U > 0U) ? fullIters : 0U) : fullIters;
    const uint32_t totalTasks      = activeFullTasks + (hasTailTask ? 1U : 0U);

    #pragma nounroll
    for (uint32_t ti = 0U; ti < totalTasks; ++ti) {
        Sum128Task task{};
        if (halfOnly) {
            const uint32_t head = coreId + ti * numCores;
            task.head       = head;
            task.pBegin     = 0U;
            task.pMid       = 0U;
            task.pEnd       = fullPairs / 2U;
            task.hasOddTail = false;
            task.outHalfSub = nullptr;
            task.outFinal   = reinterpret_cast<GM_ADDR>(args->halfSubOutBase + static_cast<uint64_t>(head) * kSummaryBytes);
        } else if (ti < activeFullTasks) {
            const uint32_t head = coreId + ti * numCores;
            // Only the trailing odd full head needs halfSubOutBase for MidFull3Stage FwdTile SameHeadSplit2!
            const bool needMid  = (args->halfSubOutBase != 0ULL) && (fullPairs >= 2U) &&
                                  ((fullIters & 1U) != 0U) && (ti + 1U == fullIters);
            task.head       = head;
            task.pBegin     = 0U;
            task.pMid       = needMid ? (fullPairs / 2U) : 0U;
            task.pEnd       = fullPairs;
            task.hasOddTail = hasOddTailChunk;
            task.outHalfSub = needMid ? reinterpret_cast<GM_ADDR>(args->halfSubOutBase + static_cast<uint64_t>(head) * kSummaryBytes) : nullptr;
            task.outFinal   = reinterpret_cast<GM_ADDR>(args->summaryOutBase + static_cast<uint64_t>(head) * kSummaryBytes);
        } else {
            const uint32_t head = hBase + tailIdx;
            uint32_t pBegin = 0U, pEnd = 0U;
            TailSplitPairRange(fullPairs, pSplit, subId, pBegin, pEnd);
            task.head       = head;
            task.pBegin     = pBegin;
            task.pMid       = 0U;
            task.pEnd       = pEnd;
            task.hasOddTail = (subId + 1U == pSplit) && hasOddTailChunk;
            task.outHalfSub = nullptr;
            task.outFinal   = reinterpret_cast<GM_ADDR>(
                args->tailSubSumBase + static_cast<uint64_t>(tailIdx * pSplit + subId) * kSummaryBytes);
        }

        const bool splitMid    = (task.outHalfSub != nullptr) && (task.pMid > task.pBegin) && (task.pMid < task.pEnd);
        const uint32_t numSegs = splitMid ? 2U : 1U;

        #pragma nounroll
        for (uint32_t seg = 0U; seg < numSegs; ++seg) {
            const uint32_t sBegin      = (seg == 0U) ? task.pBegin : task.pMid;
            const uint32_t sEnd        = (splitMid && seg == 0U) ? task.pMid : task.pEnd;
            const bool     sOdd        = (seg + 1U == numSegs) && task.hasOddTail;
            const uint32_t sTotalPairs = (sEnd - sBegin) + (sOdd ? 1U : 0U);
            const bool     sSaveAfter  = splitMid && (seg == 0U);
            GM_ADDR        sExport     = (splitMid && seg == 0U) ? task.outHalfSub : task.outFinal;

            const uint32_t numTiles = (sTotalPairs + kSuperTilePairs - 1U) / kSuperTilePairs;
            #pragma nounroll
            for (uint32_t tl = 0U; tl < numTiles; ++tl) {
                const uint32_t off        = tl * kSuperTilePairs;
                const uint32_t rem        = sTotalPairs - off;
                const uint32_t cnt        = (rem < kSuperTilePairs) ? rem : kSuperTilePairs;
                const bool     isLastTile = (off + cnt == sTotalPairs);
                const bool     tileHasOdd = isLastTile && sOdd;
                const uint32_t tileFull   = tileHasOdd ? (cnt - 1U) : cnt;
                const uint32_t p0         = sBegin + off;
                const uint64_t cBase      = static_cast<uint64_t>(task.head) * maxPairs + p0;

                // Single PrepTile<kBypassColdL2=true> call site: writes <= S pairs of Zone H hot in L2!
                RunPrepTileDualRangeV2<KeyId, true, false, false, SingleQuantFuse, true>(
                    &args->prep, coreId, lane,
                    task.head, p0, cnt, cBase,
                    task.head, 0U, 0U, 0ULL, true, true);

                // Single Fused 3-Zone Sum128 call site: consumes those <= S pairs straight from hot L2!
                RunSum128RangeV2<false>(
                    &args->sum, coreId, lane,
                    cBase, tileFull, tileHasOdd,
                    (seg == 0U && tl == 0U),
                    (!isLastTile) || sSaveAfter,
                    isLastTile ? sExport : nullptr);
            }
        }
    }

    // TailSplitGroup cross-worker summary composition (1 SyncAll ONLY when pSplit > 1!)
    if (!halfOnly && pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
        AscendC::SyncAll<true>();
#endif
        if (tailIdx < tailHeads && subId == 0U) {
            const uint32_t head     = hBase + tailIdx;
            const uint32_t baseSlot = tailIdx * pSplit;
            GM_ADDR outFinal = reinterpret_cast<GM_ADDR>(args->summaryOutBase + static_cast<uint64_t>(head) * kSummaryBytes);
            GM_ADDR accAddr  = reinterpret_cast<GM_ADDR>(args->tailSubSumBase + static_cast<uint64_t>(baseSlot) * kSummaryBytes);
            for (uint32_t s = 1U; s < pSplit; ++s) {
                GM_ADDR laterAddr = reinterpret_cast<GM_ADDR>(
                    args->tailSubSumBase + static_cast<uint64_t>(baseSlot + s) * kSummaryBytes);
                const bool isLastHop = (s + 1U == pSplit);
                if (isLastHop) {
                    ComposeAffineSummaryV2<false>(accAddr, laterAddr, outFinal, lane);
                } else {
                    ComposeAffineSummaryV2<false>(accAddr, laterAddr, tmpEarly, lane);
#if defined(__DAV_C310_VEC__)
                    {
                        constexpr uint32_t kLaneElems = (kDim / 2U) * kWidth;
                        AscendC::GlobalTensor<float> srcGm, dstGm;
                        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tmpEarly));
                        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(laterAddr));
                        auto buf = DetailSum128::UbT<float>(0U, kLaneElems);
                        AscendC::DataCopy(buf, srcGm[lane * kLaneElems], kLaneElems);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                        AscendC::DataCopy(dstGm[lane * kLaneElems], buf, kLaneElems);
                    }
#endif
                    IntraCoreFenceV2();
                    accAddr = laterAddr;
                }
            }
        }
    }
}

#endif
// ============================================================================
// Mode B: MidFull3Stage (Mode A FusedMidPrepSum + h0 Injection + 3-Zone FwdTile)
//   - Single-call-site Stage 3 FwdTile (DualHead + SameHeadSplit2 + TailSplitGroup)
// ============================================================================
template <uint32_t KeyId,
          uint32_t kSuperTilePairs = kDefaultSuperTilePairs,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0)>
__aicore__ inline __attribute__((always_inline)) void RunMidFull3StageV2(const __gm__ SuperTileArgs* args)
{
    using namespace DetailSuperTile;
    // P2-3 guard: Mode B (MidFull3Stage) requires full-sequence summaries (halfSubOnly == 0)
    if (args->halfSubOnly != 0U) {
        return;
    }

    uint32_t coreId = 0U, lane = 0U;
    GetWorkerLaneV2(coreId, lane);
    const uint32_t numCores    = args->prep.numCores;
    const uint32_t heads       = args->prep.heads;
    const uint32_t maxPairs    = args->prep.maxPairs;
    const uint32_t totalChunks = args->prep.totalChunks;
    const uint32_t fullPairs   = totalChunks / 2U;
    const bool hasOddTailChunk = (totalChunks & 1U) != 0U;
    const uint32_t pSplit      = TailSplitGroupV2(heads, numCores, fullPairs);

    // Stage 1 + 2: Fused PrepTile + Fused 3-Zone Sum128 (handles coreId >= numCores SyncAll parity!)
    RunFusedMidPrepSumV2<KeyId, kSuperTilePairs, SingleQuantFuse>(args);

    // P0-2 SyncAll parity for Stage 2.5 when coreId >= numCores!
    if (coreId >= numCores) {
        if (pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
        }
        return;
    }

    const uint32_t hBase       = (pSplit > 1U) ? (heads / numCores) * numCores : heads;
    const uint32_t tailHeads   = heads - hBase;
    const uint32_t fullIters   = (coreId < hBase) ? ((hBase - 1U - coreId) / numCores + 1U) : 0U;
    const uint32_t tailIdx     = (pSplit > 1U) ? (coreId / pSplit) : 0U;
    const uint32_t subId       = (pSplit > 1U) ? (coreId % pSplit) : 0U;
    const bool vFirst          = (args->fwd.stateVFirst != 0U);
    GM_ADDR kvScratch          = reinterpret_cast<GM_ADDR>(
        args->sum.sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes + kSumCoreTmpLateOff);

    // Stage 2.5 (only when TailSplit pSplit > 1): compute incoming sub-states for tail sub-slices s = 1..pSplit-1
    if (pSplit > 1U) {
        if (tailIdx < tailHeads && subId == 0U) {
            const uint32_t head     = hBase + tailIdx;
            const uint32_t baseSlot = tailIdx * pSplit;
            GM_ADDR h0Head = AddrIfNonZero(args->fwd.initStateBase, static_cast<uint64_t>(head) * kStateBytes);
            for (uint32_t s = 1U; s < pSplit; ++s) {
                GM_ADDR prefixSum = reinterpret_cast<GM_ADDR>(
                    args->tailSubSumBase + static_cast<uint64_t>(baseSlot + s - 1U) * kSummaryBytes);
                GM_ADDR subH0Dst = reinterpret_cast<GM_ADDR>(
                    args->tailInitStateBase + static_cast<uint64_t>(baseSlot + s) * kStateBytes);
                ApplySummaryToStateV2(prefixSum, h0Head, subH0Dst, lane, vFirst, kvScratch);
            }
        }
#if defined(__DAV_C310_VEC__)
        AscendC::SyncAll<true>();
#endif
    }

    // Stage 3: Unified 3-Zone FwdTile loop (1 DualStream call site + 1 SingleRange call site!)
    const uint32_t dualTasks = fullIters / 2U;
    const uint32_t oddFullTask = fullIters & 1U;
    const uint32_t tailTask = (pSplit > 1U && tailIdx < tailHeads) ? 1U : 0U;
    const uint32_t totalFwdTasks = dualTasks + oddFullTask + tailTask;

    #pragma nounroll
    for (uint32_t ti = 0U; ti < totalFwdTasks; ++ti) {
        uint32_t headA = 0U, headB = 0U, pBeginA = 0U, pBeginB = 0U, dualPairs = 0U;
        GM_ADDR h0A = nullptr;
        GM_ADDR h0B = nullptr;
        GM_ADDR finA = nullptr;
        GM_ADDR finB = nullptr;
        bool h0AExt = true;
        bool h0BExt = true;
        uint32_t numSingles = 0U;
        uint32_t sHead[2] = {0U, 0U}, sPair[2] = {0U, 0U}, sFull[2] = {0U, 0U}, sSlot[2] = {0U, 0U};
        bool sOddTail[2] = {false, false}, sIsFirst[2] = {true, true}, sH0Ext[2] = {true, true};
        GM_ADDR sH0[2] = {nullptr, nullptr};
        GM_ADDR sFin[2] = {nullptr, nullptr};

        if (ti < dualTasks) {
            headA = coreId + (ti * 2U) * numCores;
            headB = coreId + (ti * 2U + 1U) * numCores;
            pBeginA = 0U; pBeginB = 0U; dualPairs = fullPairs;
            h0A  = AddrIfNonZero(args->fwd.initStateBase,  static_cast<uint64_t>(headA) * kStateBytes);
            h0B  = AddrIfNonZero(args->fwd.initStateBase,  static_cast<uint64_t>(headB) * kStateBytes);
            finA = AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(headA) * kStateBytes);
            finB = AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(headB) * kStateBytes);
            if (hasOddTailChunk) {
                numSingles = 2U;
                sHead[0] = headA; sPair[0] = fullPairs; sFull[0] = 0U; sOddTail[0] = true;
                sIsFirst[0] = (fullPairs == 0U); sSlot[0] = 0U; sH0[0] = h0A; sFin[0] = finA;
                sHead[1] = headB; sPair[1] = fullPairs; sFull[1] = 0U; sOddTail[1] = true;
                sIsFirst[1] = (fullPairs == 0U); sSlot[1] = 1U; sH0[1] = h0B; sFin[1] = finB;
                finA = nullptr; finB = nullptr;
            }
        } else if (ti < dualTasks + oddFullTask) {
            const uint32_t head = coreId + (fullIters - 1U) * numCores;
            GM_ADDR h0Head  = AddrIfNonZero(args->fwd.initStateBase,  static_cast<uint64_t>(head) * kStateBytes);
            GM_ADDR finHead = AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(head) * kStateBytes);
            if (fullPairs >= 2U && args->halfSubOutBase != 0ULL) {
                const uint32_t mid = fullPairs / 2U;
                const bool hasOddPair  = (fullPairs & 1U) != 0U;
                const bool needTailOnB = hasOddPair || hasOddTailChunk;
                GM_ADDR halfSum = reinterpret_cast<GM_ADDR>(args->halfSubOutBase + static_cast<uint64_t>(head) * kSummaryBytes);
                GM_ADDR hMid    = reinterpret_cast<GM_ADDR>(
                    args->sum.sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes + kSumCoreTmpEarlyOff);
                ApplySummaryToStateV2(halfSum, h0Head, hMid, lane, vFirst, kvScratch);
                headA = head; headB = head; pBeginA = 0U; pBeginB = mid; dualPairs = mid;
                h0A = h0Head; h0B = hMid; h0AExt = true; h0BExt = false; finA = nullptr; finB = needTailOnB ? nullptr : finHead;
                if (needTailOnB) {
                    numSingles = 1U;
                    sHead[0] = head; sPair[0] = 2U * mid; sFull[0] = hasOddPair ? 1U : 0U;
                    sOddTail[0] = hasOddTailChunk; sIsFirst[0] = false; sSlot[0] = 1U;
                    sH0[0] = nullptr; sFin[0] = finHead;
                }
            } else {
                dualPairs = 0U; numSingles = 1U;
                sHead[0] = head; sPair[0] = 0U; sFull[0] = fullPairs; sOddTail[0] = hasOddTailChunk;
                sIsFirst[0] = true; sSlot[0] = 0U; sH0[0] = h0Head; sFin[0] = finHead;
            }
        } else {
            const uint32_t head     = hBase + tailIdx;
            const uint32_t baseSlot = tailIdx * pSplit;
            uint32_t pBegin = 0U, pEnd = 0U;
            TailSplitPairRange(fullPairs, pSplit, subId, pBegin, pEnd);
            dualPairs = 0U; numSingles = 1U;
            sHead[0] = head; sPair[0] = pBegin; sFull[0] = pEnd - pBegin;
            sOddTail[0] = (subId + 1U == pSplit) && hasOddTailChunk;
            sIsFirst[0] = true; sSlot[0] = 0U;
            sH0Ext[0] = (subId == 0U);
            sH0[0] = (subId == 0U)
                ? AddrIfNonZero(args->fwd.initStateBase, static_cast<uint64_t>(head) * kStateBytes)
                : reinterpret_cast<GM_ADDR>(args->tailInitStateBase + static_cast<uint64_t>(baseSlot + subId) * kStateBytes);
            sFin[0] = (subId + 1U == pSplit)
                ? AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(head) * kStateBytes)
                : nullptr;
        }

        if (dualPairs > 0U) {
            RunFwdTileDualStreamStep<true>(
                &args->fwd, coreId, lane,
                headA, pBeginA, static_cast<uint64_t>(headA) * maxPairs + pBeginA, h0A, finA,
                headB, pBeginB, static_cast<uint64_t>(headB) * maxPairs + pBeginB, h0B, finB,
                dualPairs, true, (numSingles > 0U), h0AExt, h0BExt);
        }
        #pragma nounroll
        for (uint32_t si = 0U; si < numSingles; ++si) {
            RunFwdTileSingleRange<true>(
                &args->fwd, coreId, lane,
                sHead[si], sPair[si], static_cast<uint64_t>(sHead[si]) * maxPairs + sPair[si],
                sFull[si], sOddTail[si], sIsFirst[si], false, sSlot[si], sH0[si], sFin[si], sH0Ext[si]);
        }
    }
}

// ============================================================================
// Mode C: Rank0L2Ring (Unified Single-Call-Site Zero-HBM-Cache L2 Ring + DualStream Wave-2 TailSplit)
//   - Wave 1 (hBase heads): DualHead PrepTile<kBypassColdL2=false> -> L2 Ring -> FwdTile<false>
//     (0 GiB HBM Cache, 0 SyncAll, 99.999% L2 hit!)
//   - Wave 2 (tailHeads when pSplit > 1 && fullPairs/pSplit >= 4, e.g. H=64 on 28 cores => pSplit=3):
//     Zero-HBM-Cache DualStream L2-Ring TailSplit executed through the EXACT SAME single call sites:
//       Pass 0: Wave 1 DualHead r0ring + Wave 2 Phase A (ALL pSplit cores run L2-Ring Fused Sum128
//               producing halfSub in coreScratch+tmpEarly & subSum in tailSubSumBase, 0 Compose!)
//       SyncAll -> Phase B (subId==0 chains S_mid_1..S_mid_{pSplit-1}) -> SyncAll
//       Pass 1: Wave 2 Phase C (ALL pSplit cores compute own S_half in parallel & run DualStream r0ring!)
// ============================================================================
#if KCP_V2_SUM_MODE == 64
template <uint32_t KeyId,
          uint32_t kSuperTilePairs = kDefaultSuperTilePairs,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0)>
__aicore__ inline __attribute__((always_inline)) void RunRank0L2RingV2(const __gm__ SuperTileArgs* args)
{
    static_assert(kSuperTilePairs >= 2U, "RunRank0L2RingV2 requires kSuperTilePairs >= 2");
    constexpr uint32_t kRingPairs = RingSuperTilePairsV2(kSuperTilePairs);
    using namespace DetailSuperTile;
    uint32_t coreId = 0U, lane = 0U;
    GetWorkerLaneV2(coreId, lane);
    const uint32_t numCores    = args->prep.numCores;
    const uint32_t heads       = args->prep.heads;
    const uint32_t totalChunks = args->prep.totalChunks;
    const uint32_t fullPairs   = totalChunks / 2U;
    const uint32_t totalPairs  = args->prep.totalPairs;
    const bool hasOddTailChunk = (totalChunks & 1U) != 0U;
    const uint32_t rawPSplit   = TailSplitGroupV2(heads, numCores, fullPairs);
    const uint32_t pSplit      = (rawPSplit > 1U && (fullPairs / rawPSplit) >= 4U &&
                                  args->tailSubSumBase != 0ULL && args->tailInitStateBase != 0ULL &&
                                  args->sum.sumScratchBase != 0ULL)
                                 ? rawPSplit : 1U;

    // P0-2 SyncAll parity for coreId >= numCores!
    if (coreId >= numCores) {
        if (pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
            AscendC::SyncAll<true>();
#endif
        }
        return;
    }

    const uint64_t ringBaseA = static_cast<uint64_t>(coreId) * (2U * kRingPairs);
    const uint64_t ringBaseB = ringBaseA + kRingPairs;

    const uint32_t hBase     = (pSplit > 1U) ? (heads / numCores) * numCores : heads;
    const uint32_t tailHeads = heads - hBase;
    const uint32_t fullIters = (coreId < hBase) ? ((hBase - 1U - coreId) / numCores + 1U) : 0U;
    const uint32_t wave1Cnt  = (fullIters + 1U) / 2U;
    const uint32_t tailIdx   = (pSplit > 1U) ? (coreId / pSplit) : 0U;
    const uint32_t subId     = (pSplit > 1U) ? (coreId % pSplit) : 0U;
    const bool activeTail    = (pSplit > 1U) && (tailIdx < tailHeads);
    const uint32_t tailHead  = activeTail ? (hBase + tailIdx) : 0U;
    const uint32_t baseSlot  = tailIdx * pSplit;
    const uint32_t pStart    = activeTail ? ((fullPairs * subId) / pSplit) : 0U;
    const uint32_t pStop     = activeTail ? ((fullPairs * (subId + 1U)) / pSplit) : 0U;
    const uint32_t spLen     = activeTail ? (pStop - pStart) : 0U;
    const uint32_t spHalf    = spLen / 2U;
    const uint32_t spExtra   = spLen & 1U;
    const bool vFirst        = (args->fwd.stateVFirst != 0U);
    const uint32_t numPasses = (pSplit > 1U) ? 2U : 1U;

    const uint64_t coreScratch = args->sum.sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes;
    GM_ADDR kvScratch = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreSaOff);
    GM_ADDR tmpEarly  = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreTmpEarlyOff);
    GM_ADDR tmpLate   = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreTmpLateOff);

    #pragma nounroll
    for (uint32_t pass = 0U; pass < numPasses; ++pass) {
        const bool doPhaseA = (pass == 0U) && activeTail;
        const bool doPhaseC = (pass == 1U) && activeTail;
        const uint32_t numTasks = (pass == 0U) ? (wave1Cnt + (doPhaseA ? 1U : 0U)) : (doPhaseC ? 1U : 0U);

        // In Pass 1 (Phase C), all activeTail cores compute their own S_half in parallel (~10 us)!
        if (doPhaseC) {
            GM_ADDR sIn = (subId == 0U)
                ? AddrIfNonZero(args->fwd.initStateBase, static_cast<uint64_t>(tailHead) * kStateBytes)
                : reinterpret_cast<GM_ADDR>(args->tailInitStateBase + static_cast<uint64_t>(baseSlot + subId) * kStateBytes);
            GM_ADDR myHalfSum = (subId + 1U == pSplit)
                ? reinterpret_cast<GM_ADDR>(args->tailSubSumBase + static_cast<uint64_t>(baseSlot + subId) * kSummaryBytes)
                : tmpEarly;
            ApplySummaryToStateV2(myHalfSum, sIn, tmpLate, lane, (subId == 0U) && vFirst, kvScratch);
        }

        #pragma nounroll
        for (uint32_t ti = 0U; ti < numTasks; ++ti) {
            uint32_t kind = 0U; // 0 = r0ring Fwd (Dual or Single), 1 = L2-Ring Sum64
            uint32_t headA = 0U, headB = 0U;
            uint32_t p0A = 0U, p0B = 0U, sliceTotal = 0U;
            bool hasB = false, sliceHasOdd = false, h0AExt = true, h0BExt = true, finExt = true;
            uint32_t tailExtraPairs = 0U; // 1 when Pass 1 DualStream has an extra full pair at pStart + 2*spHalf
            GM_ADDR h0A = nullptr;
            GM_ADDR h0B = nullptr;
            GM_ADDR finA = nullptr;
            GM_ADDR finB = nullptr;
            GM_ADDR finTail = nullptr;
            GM_ADDR sumDst = nullptr;
            uint32_t sumHalf = 0U, sumExtra = 0U;

            if (pass == 0U && ti < wave1Cnt) {
                const uint32_t it = ti * 2U;
                hasB  = (it + 1U < fullIters);
                headA = coreId + it * numCores;
                headB = hasB ? (coreId + (it + 1U) * numCores) : headA;
                p0A = 0U; p0B = 0U;
                sliceTotal  = totalPairs;
                sliceHasOdd = hasOddTailChunk;
                h0A  = AddrIfNonZero(args->fwd.initStateBase,  static_cast<uint64_t>(headA) * kStateBytes);
                h0B  = hasB ? AddrIfNonZero(args->fwd.initStateBase,  static_cast<uint64_t>(headB) * kStateBytes) : nullptr;
                finA = AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(headA) * kStateBytes);
                finB = hasB ? AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(headB) * kStateBytes) : nullptr;
            } else if (pass == 0U) {
                // Wave 2 Phase A: ALL pSplit cores run SameHeadSplit2 L2-Ring Sum64 in parallel!
                //   subId < pSplit-1: [pStart..pStop) -> tmpEarly (halfSub) + tailSubSumBase (full subSum)
                //   subId == pSplit-1: [pStart..pStart+spHalf) -> tailSubSumBase (halfSub only! 2x faster!)
                kind = 1U;
                headA = tailHead; headB = tailHead;
                const uint32_t targetPairs = (subId + 1U == pSplit) ? spHalf : spLen;
                sumHalf  = targetPairs / 2U;
                sumExtra = targetPairs & 1U;
                p0A = pStart; p0B = pStart + sumHalf;
                sliceTotal = sumHalf;
                sumDst = reinterpret_cast<GM_ADDR>(
                    args->tailSubSumBase + static_cast<uint64_t>(baseSlot + subId) * kSummaryBytes);
            } else {
                // Wave 2 Phase C: ALL pSplit cores run DualStream r0ring on (firstHalf, secondHalf)!
                kind = 0U; hasB = true;
                headA = tailHead; headB = tailHead;
                p0A = pStart; p0B = pStart + spHalf;
                sliceTotal     = spHalf;
                tailExtraPairs = spExtra;
                sliceHasOdd    = (subId + 1U == pSplit) && hasOddTailChunk;
                h0AExt = (subId == 0U);
                h0BExt = false;
                finExt = true;
                h0A = (subId == 0U)
                    ? AddrIfNonZero(args->fwd.initStateBase, static_cast<uint64_t>(tailHead) * kStateBytes)
                    : reinterpret_cast<GM_ADDR>(args->tailInitStateBase + static_cast<uint64_t>(baseSlot + subId) * kStateBytes);
                h0B = tmpLate; // S_half computed right above!
                GM_ADDR finHead = (subId + 1U == pSplit)
                    ? AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(tailHead) * kStateBytes)
                    : nullptr;
                finA = nullptr;
                finB = (tailExtraPairs == 0U && !sliceHasOdd) ? finHead : nullptr;
                finTail = finHead;
            }

            const uint32_t numMainTiles  = (sliceTotal + kRingPairs - 1U) / kRingPairs;
            const bool needFwdTailPhase  = (kind == 0U && pass == 1U && (tailExtraPairs > 0U || sliceHasOdd));
            const uint32_t totalPhases   = numMainTiles +
                                           ((kind == 1U && sumExtra != 0U) ? 1U : 0U) +
                                           (needFwdTailPhase ? 1U : 0U);

            #pragma nounroll
            for (uint32_t ph = 0U; ph < totalPhases; ++ph) {
                const bool isSumExtra = (kind == 1U && ph == numMainTiles);
                const bool isFwdExtra = (needFwdTailPhase && ph == numMainTiles);
                const uint32_t off    = ph * kRingPairs;
                const uint32_t rem    = isSumExtra ? 1U
                                      : (isFwdExtra ? (tailExtraPairs + (sliceHasOdd ? 1U : 0U))
                                                    : (sliceTotal - off));
                const uint32_t cnt    = (rem < kRingPairs) ? rem : kRingPairs;
                const bool isFirst    = (ph == 0U);
                const bool isLastMain = (!isSumExtra && !isFwdExtra) && (off + cnt == sliceTotal);

                // SINGLE PrepTile<kBypassColdL2=false> call site for the ENTIRE r0ring kernel!
                const uint32_t prPairA  = isSumExtra ? (pStart + 2U * sumHalf)
                                        : (isFwdExtra ? (pStart + 2U * spHalf) : (p0A + off));
                const uint32_t prCntA   = cnt;
                const uint64_t prCacheA = (isSumExtra || isFwdExtra) ? ringBaseB : ringBaseA;
                const uint32_t prPairB  = p0B + off;
                const uint32_t prCntB   = (isSumExtra || isFwdExtra) ? 0U : ((kind == 1U || hasB) ? cnt : 0U);
                RunPrepTileDualRangeV2<KeyId, false, false, false, SingleQuantFuse, true>(
                    &args->prep, coreId, lane,
                    headA, prPairA, prCntA, prCacheA,
                    headB, prPairB, prCntB, ringBaseB, true, true);

                if (kind == 0U) {
                    if (!isFwdExtra) {
                        const bool tileHasOdd  = (pass == 0U) && sliceHasOdd && isLastMain;
                        const uint32_t cntFull = tileHasOdd ? (cnt - 1U) : cnt;
                        if (hasB && cntFull > 0U) {
                            const bool needResumeAfterDual = (!isLastMain) || tileHasOdd || needFwdTailPhase;
                            RunFwdTileDualStreamStep<false>(
                                &args->fwd, coreId, lane,
                                headA, p0A + off, ringBaseA, isFirst ? h0A : nullptr, needResumeAfterDual ? nullptr : finA,
                                headB, p0B + off, ringBaseB, isFirst ? h0B : nullptr, needResumeAfterDual ? nullptr : finB,
                                cntFull, isFirst, needResumeAfterDual, h0AExt, h0BExt);
                        }
                        if ((!hasB) || tileHasOdd) {
                            const uint32_t singleStreams = hasB ? 2U : 1U;
                            #pragma nounroll
                            for (uint32_t st = 0U; st < singleStreams; ++st) {
                                const uint32_t h      = (st == 0U) ? headA : headB;
                                const uint64_t rBase  = (st == 0U) ? ringBaseA : ringBaseB;
                                const uint32_t sBegin = hasB ? (p0A + off + cntFull) : (p0A + off);
                                const uint64_t sCache = hasB ? (rBase + cntFull) : rBase;
                                const uint32_t sFull  = hasB ? 0U : cntFull;
                                const bool sFirst     = hasB ? (fullPairs == 0U) : isFirst;
                                const bool sResume    = (!isLastMain);
                                GM_ADDR sH0  = sFirst ? ((st == 0U) ? h0A : h0B) : nullptr;
                                GM_ADDR sFin = isLastMain ? ((st == 0U) ? finA : finB) : nullptr;
                                RunFwdTileSingleRange<false>(
                                    &args->fwd, coreId, lane,
                                    h, sBegin, sCache, sFull, tileHasOdd, sFirst, sResume, st, sH0, sFin, h0AExt, finExt);
                            }
                        }
                    } else {
                        // Pass 1 extra pair and/or trailing odd Chunk32 resuming from Stream B scratch (slot 1)!
                        RunFwdTileSingleRange<false>(
                            &args->fwd, coreId, lane,
                            headB, pStart + 2U * spHalf, ringBaseB, tailExtraPairs, sliceHasOdd,
                            false, false, 1U, nullptr, finTail, false, true);
                    }
                } else {
                    if (!isSumExtra) {
                        RunSum64DualStreamStep<false>(
                            &args->sum, coreId, lane, ringBaseA, ringBaseB, cnt, isFirst,
                            isLastMain ? tmpEarly : nullptr,
                            (isLastMain && sumExtra == 0U) ? tmpLate : nullptr);
                    } else {
                        RunSum64SingleStep<false>(
                            &args->sum, coreId, lane, ringBaseB, 2U, (sumHalf == 0U), true,
                            (sumHalf == 0U) ? sumDst : tmpLate);
                    }
                }
            }
            if (kind == 1U && sumHalf > 0U) {
                ComposeAffineSummaryV2<false>(tmpEarly, tmpLate, sumDst, lane);
            }
        }

        // Between Pass 0 and Pass 1: Phase B (~20 us) chains S_mid_1..S_mid_{pSplit-1} (internal [K,V] layout!)
        if (pass == 0U && pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
            if (activeTail && subId == 0U) {
                GM_ADDR curIn = AddrIfNonZero(args->fwd.initStateBase, static_cast<uint64_t>(tailHead) * kStateBytes);
                for (uint32_t s = 0U; s + 1U < pSplit; ++s) {
                    GM_ADDR subSum = reinterpret_cast<GM_ADDR>(
                        args->tailSubSumBase + static_cast<uint64_t>(baseSlot + s) * kSummaryBytes);
                    GM_ADDR sOut = reinterpret_cast<GM_ADDR>(
                        args->tailInitStateBase + static_cast<uint64_t>(baseSlot + s + 1U) * kStateBytes);
                    ApplySummaryToStateV2(subSum, curIn, sOut, lane, (s == 0U) && vFirst, kvScratch);
                    curIn = sOut;
                }
            }
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
        }
    }
}

#else
template <uint32_t KeyId,
          uint32_t kSuperTilePairs = kDefaultSuperTilePairs,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0)>
__aicore__ inline __attribute__((always_inline)) void RunRank0L2RingV2(const __gm__ SuperTileArgs* args)
{
    // Cold Review R2 P2-1 fix: enforce kSuperTilePairs >= 2 for L2 Ring Wave-2 extra+odd tail capacity
    static_assert(kSuperTilePairs >= 2U, "RunRank0L2RingV2 requires kSuperTilePairs >= 2");
    constexpr uint32_t kRingPairs = RingSuperTilePairsV2(kSuperTilePairs);
    using namespace DetailSuperTile;

    uint32_t coreId = 0U, lane = 0U;
    GetWorkerLaneV2(coreId, lane);
    const uint32_t numCores    = args->prep.numCores;
    const uint32_t heads       = args->prep.heads;
    const uint32_t totalChunks = args->prep.totalChunks;
    const uint32_t fullPairs   = totalChunks / 2U;
    const uint32_t totalPairs  = args->prep.totalPairs;
    const bool hasOddTailChunk = (totalChunks & 1U) != 0U;
    const uint32_t rawPSplit   = TailSplitGroupV2(heads, numCores, fullPairs);
    const uint32_t pSplit      = (rawPSplit > 1U && (fullPairs / rawPSplit) >= 4U &&
                                  args->tailSubSumBase != 0ULL && args->tailInitStateBase != 0ULL &&
                                  args->sum.sumScratchBase != 0ULL)
                                 ? rawPSplit : 1U;

    // P0-2 SyncAll parity for coreId >= numCores!
    if (coreId >= numCores) {
        if (pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
            AscendC::SyncAll<true>();
#endif
        }
        return;
    }

    const uint64_t ringBaseA = static_cast<uint64_t>(coreId) * (2U * kRingPairs);
    const uint64_t ringBaseB = ringBaseA + kRingPairs;

    const uint32_t hBase     = (pSplit > 1U) ? (heads / numCores) * numCores : heads;
    const uint32_t tailHeads = heads - hBase;
    const uint32_t fullIters = (coreId < hBase) ? ((hBase - 1U - coreId) / numCores + 1U) : 0U;
    const uint32_t wave1Cnt  = (fullIters + 1U) / 2U;
    const uint32_t tailIdx   = (pSplit > 1U) ? (coreId / pSplit) : 0U;
    const uint32_t subId     = (pSplit > 1U) ? (coreId % pSplit) : 0U;
    const bool activeTail    = (pSplit > 1U) && (tailIdx < tailHeads);
    const uint32_t tailHead  = activeTail ? (hBase + tailIdx) : 0U;
    const uint32_t baseSlot  = tailIdx * pSplit;
    const uint32_t pStart    = activeTail ? ((fullPairs * subId) / pSplit) : 0U;
    const uint32_t pStop     = activeTail ? ((fullPairs * (subId + 1U)) / pSplit) : 0U;
    const uint32_t spLen     = activeTail ? (pStop - pStart) : 0U;
    const uint32_t spHalf    = spLen / 2U;
    const uint32_t spExtra   = spLen & 1U;
    const bool vFirst        = (args->fwd.stateVFirst != 0U);
    const uint32_t numPasses = (pSplit > 1U) ? 2U : 1U;

    const uint64_t coreScratch = args->sum.sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes;
    GM_ADDR kvScratch = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreSaOff);
    GM_ADDR tmpEarly  = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreTmpEarlyOff);
    GM_ADDR tmpLate   = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreTmpLateOff);

    #pragma nounroll
    for (uint32_t pass = 0U; pass < numPasses; ++pass) {
        const bool doPhaseA = (pass == 0U) && activeTail;
        const bool doPhaseC = (pass == 1U) && activeTail;
        const uint32_t numTasks = (pass == 0U) ? (wave1Cnt + (doPhaseA ? 1U : 0U)) : (doPhaseC ? 1U : 0U);

        // In Pass 1 (Phase C), all activeTail cores compute their own S_half in parallel (~10 us)!
        if (doPhaseC) {
            GM_ADDR sIn = (subId == 0U)
                ? AddrIfNonZero(args->fwd.initStateBase, static_cast<uint64_t>(tailHead) * kStateBytes)
                : reinterpret_cast<GM_ADDR>(args->tailInitStateBase + static_cast<uint64_t>(baseSlot + subId) * kStateBytes);
            GM_ADDR myHalfSum = (subId + 1U == pSplit)
                ? reinterpret_cast<GM_ADDR>(args->tailSubSumBase + static_cast<uint64_t>(baseSlot + subId) * kSummaryBytes)
                : tmpEarly;
            ApplySummaryToStateV2(myHalfSum, sIn, tmpLate, lane, (subId == 0U) && vFirst, kvScratch);
        }

        #pragma nounroll
        for (uint32_t ti = 0U; ti < numTasks; ++ti) {
            uint32_t kind = 0U; // 0 = r0ring Fwd (Dual or Single), 1 = L2-Ring Fused Sum128
            uint32_t headA = 0U, headB = 0U;
            uint32_t p0A = 0U, p0B = 0U, sliceTotal = 0U;
            bool hasB = false, sliceHasOdd = false, h0AExt = true, h0BExt = true, finExt = true;
            uint32_t tailExtraPairs = 0U;
            GM_ADDR h0A = nullptr;
            GM_ADDR h0B = nullptr;
            GM_ADDR finA = nullptr;
            GM_ADDR finB = nullptr;
            GM_ADDR finTail = nullptr;
            GM_ADDR sumDst = nullptr;
            uint32_t sumSeg0Len = 0U, sumSeg1Len = 0U;

            if (pass == 0U && ti < wave1Cnt) {
                const uint32_t it = ti * 2U;
                hasB  = (it + 1U < fullIters);
                headA = coreId + it * numCores;
                headB = hasB ? (coreId + (it + 1U) * numCores) : headA;
                p0A = 0U; p0B = 0U;
                sliceTotal  = totalPairs;
                sliceHasOdd = hasOddTailChunk;
                h0A  = AddrIfNonZero(args->fwd.initStateBase,  static_cast<uint64_t>(headA) * kStateBytes);
                h0B  = hasB ? AddrIfNonZero(args->fwd.initStateBase,  static_cast<uint64_t>(headB) * kStateBytes) : nullptr;
                finA = AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(headA) * kStateBytes);
                finB = hasB ? AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(headB) * kStateBytes) : nullptr;
            } else if (pass == 0U) {
                // Wave 2 Phase A: ALL pSplit cores run sequential L2-Ring Fused Sum128 (0 Compose!):
                //   subId < pSplit-1: Seg0 [pStart..pStart+spHalf) -> tmpEarly (halfSub),
                //                     Seg1 [pStart+spHalf..pStop)  -> tailSubSumBase (full subSum)
                //   subId == pSplit-1: Seg0 [pStart..pStart+spHalf) -> tailSubSumBase (halfSub only!)
                kind = 1U;
                headA = tailHead; headB = tailHead;
                sumSeg0Len = spHalf;
                sumSeg1Len = (subId + 1U < pSplit) ? (spLen - spHalf) : 0U;
                sumDst = reinterpret_cast<GM_ADDR>(
                    args->tailSubSumBase + static_cast<uint64_t>(baseSlot + subId) * kSummaryBytes);
            } else {
                // Wave 2 Phase C: ALL pSplit cores run DualStream r0ring on (firstHalf, secondHalf)!
                kind = 0U; hasB = true;
                headA = tailHead; headB = tailHead;
                p0A = pStart; p0B = pStart + spHalf;
                sliceTotal     = spHalf;
                tailExtraPairs = spExtra;
                sliceHasOdd    = (subId + 1U == pSplit) && hasOddTailChunk;
                h0AExt = (subId == 0U);
                h0BExt = false;
                finExt = true;
                h0A = (subId == 0U)
                    ? AddrIfNonZero(args->fwd.initStateBase, static_cast<uint64_t>(tailHead) * kStateBytes)
                    : reinterpret_cast<GM_ADDR>(args->tailInitStateBase + static_cast<uint64_t>(baseSlot + subId) * kStateBytes);
                h0B = tmpLate;
                GM_ADDR finHead = (subId + 1U == pSplit)
                    ? AddrIfNonZero(args->fwd.finalStateBase, static_cast<uint64_t>(tailHead) * kStateBytes)
                    : nullptr;
                finA = nullptr;
                finB = (tailExtraPairs == 0U && !sliceHasOdd) ? finHead : nullptr;
                finTail = finHead;
            }

            const uint32_t numMainTiles    = (kind == 0U)
                ? ((sliceTotal + kRingPairs - 1U) / kRingPairs)
                : ((sumSeg0Len + kRingPairs - 1U) / kRingPairs);
            const uint32_t numSumSeg1Tiles = (kind == 1U && sumSeg1Len > 0U)
                ? ((sumSeg1Len + kRingPairs - 1U) / kRingPairs) : 0U;
            const bool needFwdTailPhase    = (kind == 0U && pass == 1U && (tailExtraPairs > 0U || sliceHasOdd));
            const uint32_t totalPhases     = numMainTiles + numSumSeg1Tiles + (needFwdTailPhase ? 1U : 0U);

            #pragma nounroll
            for (uint32_t ph = 0U; ph < totalPhases; ++ph) {
                const bool isFwdExtra  = (needFwdTailPhase && ph == numMainTiles);
                const bool inSumSeg1   = (kind == 1U && ph >= numMainTiles);
                const uint32_t segPh   = inSumSeg1 ? (ph - numMainTiles) : ph;
                const uint32_t off     = segPh * kRingPairs;
                const uint32_t segLen  = (kind == 1U) ? (inSumSeg1 ? sumSeg1Len : sumSeg0Len) : sliceTotal;
                const uint32_t rem     = isFwdExtra ? (tailExtraPairs + (sliceHasOdd ? 1U : 0U)) : (segLen - off);
                const uint32_t cnt     = (rem < kRingPairs) ? rem : kRingPairs;
                const bool isFirst     = (ph == 0U);
                const bool isLastMain  = (!isFwdExtra) && (off + cnt == segLen);

                // SINGLE PrepTile<kBypassColdL2=false> call site for the ENTIRE r0ring kernel!
                const uint32_t prPairA  = (kind == 1U)
                                        ? ((inSumSeg1 ? (pStart + spHalf) : pStart) + off)
                                        : (isFwdExtra ? (pStart + 2U * spHalf) : (p0A + off));
                const uint32_t prCntA   = cnt;
                const uint64_t prCacheA = isFwdExtra ? ringBaseB : ringBaseA;
                const uint32_t prPairB  = p0B + off;
                const uint32_t prCntB   = (kind == 1U || isFwdExtra || !hasB) ? 0U : cnt;
                RunPrepTileDualRangeV2<KeyId, false, false, false, SingleQuantFuse, true>(
                    &args->prep, coreId, lane,
                    headA, prPairA, prCntA, prCacheA,
                    headB, prPairB, prCntB, ringBaseB, true, true);

                if (kind == 0U) {
                    if (!isFwdExtra) {
                        const bool tileHasOdd  = (pass == 0U) && sliceHasOdd && isLastMain;
                        const uint32_t cntFull = tileHasOdd ? (cnt - 1U) : cnt;
                        if (hasB && cntFull > 0U) {
                            const bool needResumeAfterDual = (!isLastMain) || tileHasOdd || needFwdTailPhase;
                            RunFwdTileDualStreamStep<false>(
                                &args->fwd, coreId, lane,
                                headA, p0A + off, ringBaseA, isFirst ? h0A : nullptr, needResumeAfterDual ? nullptr : finA,
                                headB, p0B + off, ringBaseB, isFirst ? h0B : nullptr, needResumeAfterDual ? nullptr : finB,
                                cntFull, isFirst, needResumeAfterDual, h0AExt, h0BExt);
                        }
                        if ((!hasB) || tileHasOdd) {
                            const uint32_t singleStreams = hasB ? 2U : 1U;
                            #pragma nounroll
                            for (uint32_t st = 0U; st < singleStreams; ++st) {
                                const uint32_t h      = (st == 0U) ? headA : headB;
                                const uint64_t rBase  = (st == 0U) ? ringBaseA : ringBaseB;
                                const uint32_t sBegin = hasB ? (p0A + off + cntFull) : (p0A + off);
                                const uint64_t sCache = hasB ? (rBase + cntFull) : rBase;
                                const uint32_t sFull  = hasB ? 0U : cntFull;
                                const bool sFirst     = hasB ? (fullPairs == 0U) : isFirst;
                                const bool sResume    = (!isLastMain);
                                GM_ADDR sH0  = sFirst ? ((st == 0U) ? h0A : h0B) : nullptr;
                                GM_ADDR sFin = isLastMain ? ((st == 0U) ? finA : finB) : nullptr;
                                RunFwdTileSingleRange<false>(
                                    &args->fwd, coreId, lane,
                                    h, sBegin, sCache, sFull, tileHasOdd, sFirst, sResume, st, sH0, sFin, h0AExt, finExt);
                            }
                        }
                    } else {
                        RunFwdTileSingleRange<false>(
                            &args->fwd, coreId, lane,
                            headB, pStart + 2U * spHalf, ringBaseB, tailExtraPairs, sliceHasOdd,
                            false, false, 1U, nullptr, finTail, false, true);
                    }
                } else {
                    const bool saveNext = (!isLastMain) || (!inSumSeg1 && sumSeg1Len > 0U);
                    GM_ADDR expOut      = isLastMain ? ((!inSumSeg1 && sumSeg1Len > 0U) ? tmpEarly : sumDst) : nullptr;
                    RunSum128RangeV2<false>(
                        &args->sum, coreId, lane,
                        ringBaseA, cnt, false, isFirst, saveNext, expOut);
                }
            }
        }

        // Between Pass 0 and Pass 1: Phase B (~20 us) chains S_mid_1..S_mid_{pSplit-1} (internal [K,V] layout!)
        if (pass == 0U && pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
            if (activeTail && subId == 0U) {
                GM_ADDR curIn = AddrIfNonZero(args->fwd.initStateBase, static_cast<uint64_t>(tailHead) * kStateBytes);
                for (uint32_t s = 0U; s + 1U < pSplit; ++s) {
                    GM_ADDR subSum = reinterpret_cast<GM_ADDR>(
                        args->tailSubSumBase + static_cast<uint64_t>(baseSlot + s) * kSummaryBytes);
                    GM_ADDR sOut = reinterpret_cast<GM_ADDR>(
                        args->tailInitStateBase + static_cast<uint64_t>(baseSlot + s + 1U) * kStateBytes);
                    ApplySummaryToStateV2(subSum, curIn, sOut, lane, (s == 0U) && vFirst, kvScratch);
                    curIn = sOut;
                }
            }
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
        }
    }
}

#endif
} // namespace KcpV2
