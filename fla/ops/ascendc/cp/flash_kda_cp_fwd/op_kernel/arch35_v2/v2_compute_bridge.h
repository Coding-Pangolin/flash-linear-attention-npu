// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Clean-Sheet V2.2 Full-Operator Bridge for FlashKdaCpFwd (Ascend 950DT / dav-c310).
// Enforces Track A DT Silicon Laws + Compact Single-Call-Site I-Cache Discipline:
//   - Law #1: Whole-head sequential PrepTile V2.2 -> E||M Sum128 (1282) (S = fullPairs, 0 tile drain tax)
//   - Law #2: Rank0L2Ring (S = 16) strictly gated on waveHeads >= 2 * workers (0 GiB HBM Cache, 100% L2 Hit)
#pragma once

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)

#include "cache_3zone_v2.h"
#include "prep_tile_v2.h"
#include "sum128_em_v2.h"
#include "fwd_tile_v2.h"
#include "../arch35/prepare_cache.h"
#include "../forward_exchange.h"

namespace KcpV2 {

constexpr uint32_t kBridgeArgsSlotBytes   = 1024U; // 3 disjoint sub-core slots (AIC/AIV0/AIV1) inside 4 KiB/worker
constexpr uint32_t kBridgeArgsWorkerBytes = 4096U;
constexpr uint32_t kBridgeRingPairs       = 16U;

struct alignas(64) BridgeArgs {
    PrepTileArgs prep;
    Sum128Args   sum;
    FwdTileArgs  fwd;
};
static_assert(sizeof(BridgeArgs) <= kBridgeArgsSlotBytes, "BridgeArgs must fit in 1024B private sub-core slot");

// Exact workspace sub-layout matching op_host/cache_budget.h (V2Cache3ZoneWorkspaceBytes / V2Rank0RingWorkspaceBytes).
struct BridgeLayout {
    Cache3ZoneLayout cache;
    GM_ADDR tailSubSumBase;
    GM_ADDR tailInitStateBase;
    GM_ADDR halfSubSumBase;
    GM_ADDR halfInitStateBase;
    GM_ADDR sumScratchBase;
    GM_ADDR fwdScratchBase;
    GM_ADDR prepScratchBase;
    GM_ADDR argsBase;
    uint32_t totalChunks;
    uint32_t fullPairs;
    uint32_t totalPairs;
    bool hasOddTailChunk;
};

static __aicore__ inline BridgeLayout BuildCache3ZoneLayout(const KcpShmem::GatherForward& p, GM_ADDR workspace)
{
    BridgeLayout bl{};
    const uint32_t cacheHeads = p.CacheHeads();
    const uint32_t chunks = (p.prepareCacheChunks != 0U) ? p.prepareCacheChunks : ((p.tokens + 31U) / 32U);
    const uint32_t totalPairs = (chunks + 1U) / 2U;
    const uint32_t maxPairs = CacheHeadStridePairsV2(totalPairs);
    bl.cache = {cacheHeads, maxPairs};
    const uint64_t cacheBytes = bl.cache.TotalBytes();
    const uint64_t w = static_cast<uint64_t>(p.workers);

    GM_ADDR cursor = workspace + cacheBytes;
    bl.tailSubSumBase    = cursor; cursor += w * kSummaryBytes;          // 128 KiB / worker
    bl.tailInitStateBase = cursor; cursor += w * kStateBytes;            //  64 KiB / worker
    bl.halfSubSumBase    = cursor; cursor += w * kSummaryBytes;          // 128 KiB / worker (SameHeadSplit2)
    bl.halfInitStateBase = cursor; cursor += w * kStateBytes;            //  64 KiB / worker (SameHeadSplit2)
    bl.sumScratchBase    = cursor;
    bl.fwdScratchBase    = cursor; cursor += w * kSumCoreScratchBytes;   // 528 KiB / worker (aliased by 128 KiB Fwd)
    bl.prepScratchBase   = cursor; cursor += w * kPrepCoreScratchBytes;  //   4 KiB / worker
    bl.argsBase          = cursor;                                       //   4 KiB / worker
    bl.totalChunks       = (p.tokens + 31U) / 32U;
    bl.fullPairs         = bl.totalChunks / 2U;
    bl.totalPairs        = (bl.totalChunks + 1U) / 2U;
    bl.hasOddTailChunk   = (bl.totalChunks & 1U) != 0U;
    return bl;
}

static __aicore__ inline BridgeLayout BuildRank0RingLayout(const KcpShmem::GatherForward& p, GM_ADDR workspace)
{
    BridgeLayout bl{};
    const uint64_t w = static_cast<uint64_t>(p.workers);
    bl.cache = {p.workers, 2U * kBridgeRingPairs};
    const uint64_t ringCacheBytes = bl.cache.TotalBytes();
    const bool hasTailHeads = (p.workers != 0U) && ((p.heads % p.workers) != 0U);

    GM_ADDR cursor = workspace + ringCacheBytes;
    if (hasTailHeads) {
        bl.tailSubSumBase    = cursor; cursor += w * kSummaryBytes;          // 128 KiB / worker
        bl.tailInitStateBase = cursor; cursor += w * kStateBytes;            //  64 KiB / worker
        bl.sumScratchBase    = cursor;
        bl.fwdScratchBase    = cursor; cursor += w * kSumCoreScratchBytes;   // 528 KiB / worker (aliased by 128 KiB Fwd)
    } else {
        bl.tailSubSumBase    = nullptr;
        bl.tailInitStateBase = nullptr;
        bl.sumScratchBase    = nullptr;
        bl.fwdScratchBase    = cursor; cursor += w * kFwdCoreScratchBytes;   // 128 KiB / worker
    }
    bl.prepScratchBase = cursor; cursor += w * kPrepCoreScratchBytes;        //   4 KiB / worker
    bl.argsBase        = cursor;                                             //   4 KiB / worker
    bl.totalChunks     = (p.tokens + 31U) / 32U;
    bl.fullPairs       = bl.totalChunks / 2U;
    bl.totalPairs      = (bl.totalChunks + 1U) / 2U;
    bl.hasOddTailChunk = (bl.totalChunks & 1U) != 0U;
    return bl;
}

// Each sub-core (AIC=0, AIV0=1, AIV1=2) writes and reads its own private disjoint 1024B BridgeArgs slot in GM:
// zero cross-core sync, zero stale cache lines, zero stack allocation (SP_ST=0 / SP_LD=0).
static __aicore__ inline const __gm__ BridgeArgs* InitPrivateBridgeArgs(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, const BridgeLayout& bl,
    uint32_t worker, uint32_t lane)
{
#if defined(__DAV_C310_CUBE__)
    (void)lane;
    const uint32_t subSlot = 0U;
#else
    const uint32_t subSlot = 1U + lane;
#endif
    const uint64_t baseAddr = reinterpret_cast<uint64_t>(cacheBase);
    const uint64_t zHCube   = baseAddr;
    const uint64_t zHAivU   = baseAddr + bl.cache.ZoneHCubeBytes();
    const uint64_t zHAivD   = zHAivU   + bl.cache.ZoneHAivUBytes();
    const uint64_t zCFwd    = zHAivD   + bl.cache.ZoneHAivDBytes();

    __gm__ BridgeArgs* dst = reinterpret_cast<__gm__ BridgeArgs*>(
        bl.argsBase + static_cast<uint64_t>(worker) * kBridgeArgsWorkerBytes +
        static_cast<uint64_t>(subSlot) * kBridgeArgsSlotBytes);

    dst->prep.q              = reinterpret_cast<uint64_t>(p.q);
    dst->prep.k              = reinterpret_cast<uint64_t>(p.k);
    dst->prep.v              = reinterpret_cast<uint64_t>(p.v);
    dst->prep.g              = reinterpret_cast<uint64_t>(p.gate);
    dst->prep.beta           = reinterpret_cast<uint64_t>(p.beta);
    dst->prep.aLog           = reinterpret_cast<uint64_t>(p.alpha);
    dst->prep.dtBias         = reinterpret_cast<uint64_t>(p.bias);
    dst->prep.zoneHCubeBase  = zHCube;
    dst->prep.zoneHAivUBase  = zHAivU;
    dst->prep.zoneHAivDBase  = zHAivD;
    dst->prep.zoneCFwdBase   = zCFwd;
    dst->prep.scratchBase    = reinterpret_cast<uint64_t>(bl.prepScratchBase);
    dst->prep.laneCycles     = 0ULL;
    dst->prep.heads          = p.heads;
    dst->prep.qkGroup        = p.qkGroup;
    dst->prep.seqLen         = p.tokens;
    dst->prep.maxPairs       = bl.cache.maxPairsPerHead;
    dst->prep.totalChunks    = bl.totalChunks;
    dst->prep.totalPairs     = bl.totalPairs;
    dst->prep.numCores       = p.workers;
    dst->prep.queryScale     = p.queryScale;
    dst->prep.lowerBound     = p.lowerBound;
    dst->prep.epsilon        = 1.0e-6f;
    dst->prep.logAlpha       = 1U;
    dst->prep.useInputStrides = (p.inputStrides != nullptr) ? 1U : 0U;
    const uint32_t mathGate  = !p.useGateInKernel ? 1U : ((p.lowerBound < 0.0f) ? 0U : 2U);
    dst->prep.mathMode       = 4U * mathGate + (p.useQkL2Norm ? 0U : 2U) + (p.useBetaSigmoid ? 0U : 1U);
    dst->prep.repairBase     = reinterpret_cast<uint64_t>(p.repair);
    dst->prep.trainAqk       = reinterpret_cast<uint64_t>(p.caches.aqk);
    dst->prep.trainAkk       = reinterpret_cast<uint64_t>(p.caches.akk);
    dst->prep.trainQHat      = reinterpret_cast<uint64_t>(p.caches.qHat);
    dst->prep.trainKHat      = reinterpret_cast<uint64_t>(p.caches.kHat);
    dst->prep.trainQRstd     = reinterpret_cast<uint64_t>(p.caches.qRstd);
    dst->prep.trainKRstd     = reinterpret_cast<uint64_t>(p.caches.kRstd);
    dst->prep.trainBetaEff   = reinterpret_cast<uint64_t>(p.caches.betaEff);
    if (p.inputStrides != nullptr) {
        #pragma unroll
        for (uint32_t i = 0U; i < 5U; ++i) {
            dst->prep.inputStrides[i][0] = p.inputStrides[i][0];
            dst->prep.inputStrides[i][1] = p.inputStrides[i][1];
        }
    }

    dst->sum.zoneHCubeBase  = zHCube;
    dst->sum.zoneHAivUBase  = zHAivU;
    dst->sum.zoneHAivDBase  = zHAivD;
    dst->sum.sumScratchBase = reinterpret_cast<uint64_t>(bl.sumScratchBase);
    dst->sum.heads          = p.heads;
    dst->sum.maxPairs       = bl.cache.maxPairsPerHead;
    dst->sum.totalChunks    = bl.totalChunks;
    dst->sum.numCores       = p.workers;

    dst->fwd.zoneHCubeBase   = zHCube;
    dst->fwd.zoneHAivUBase   = zHAivU;
    dst->fwd.zoneHAivDBase   = zHAivD;
    dst->fwd.zoneCFwdBase    = zCFwd;
    dst->fwd.outputBase      = reinterpret_cast<uint64_t>(p.output);
    dst->fwd.initStateBase   = 0ULL;
    dst->fwd.finalStateBase  = p.saveFinal ? reinterpret_cast<uint64_t>(p.finalState) : 0ULL;
    dst->fwd.recomputeH0Base = reinterpret_cast<uint64_t>(p.caches.h0);
    dst->fwd.fwdScratchBase  = reinterpret_cast<uint64_t>(bl.fwdScratchBase);
    // FlashKdaCpFwd output is ALWAYS token-major [T, H, 128] (BSND/TND).
    dst->fwd.outHeadStride   = kDim;
    dst->fwd.outRowStride    = p.heads * kDim;
    dst->fwd.heads           = p.heads;
    dst->fwd.seqLen          = p.tokens;
    dst->fwd.maxPairs        = bl.cache.maxPairsPerHead;
    dst->fwd.totalChunks     = bl.totalChunks;
    dst->fwd.numCores        = p.workers;
    dst->fwd.stateVFirst     = p.stateVFirst ? 1U : 0U;
    dst->fwd.reserved0       = 0U;

    return dst;
}

static __aicore__ inline GM_ADDR BridgeH0Addr(const KcpShmem::GatherForward& p, bool initial, GM_ADDR initStateBase, uint32_t head)
{
    if (!initial) {
        return nullptr;
    }
    return (initStateBase != nullptr)
        ? (initStateBase + static_cast<uint64_t>(head) * kStateBytes)
        : p.State(head);
}

static __aicore__ inline GM_ADDR BridgeInitAddr(const KcpShmem::GatherForward& p, uint32_t head)
{
    return p.hasInitialState ? (p.initialState + static_cast<uint64_t>(head) * kStateBytes) : nullptr;
}

static __aicore__ inline GM_ADDR BridgeFinAddr(const KcpShmem::GatherForward& p, uint32_t head)
{
    return p.saveFinal ? (p.finalState + static_cast<uint64_t>(head) * kStateBytes) : nullptr;
}

static __aicore__ inline GM_ADDR BridgeOutAddr(GM_ADDR outgoing, uint32_t head)
{
    return (outgoing != nullptr) ? (outgoing + static_cast<uint64_t>(head) * kStateBytes) : nullptr;
}

// ============================================================================
// Stage 1: Whole-Head Sequential PrepTile V2.1 (kBypassColdL2 = true)
//   - Single-call-site unified task loop (full heads + rolling waves + TailSplit).
// ============================================================================
template <bool Cube, uint32_t KeyId, bool GateFp32, bool BetaFp32, bool WriteTrainAux = false>
static __aicore__ __attribute__((noinline)) void V2PrepStage(
    const KcpShmem::GatherForward& p, GM_ADDR workspace,
    uint32_t worker, uint32_t lane,
    uint32_t headBegin, uint32_t headEnd,
    bool allowTailSplit, bool tailSlicesOnly)
{
#if defined(__DAV_C310_CUBE__)
    static_assert(Cube, "V2 bridge Cube template param must be true on AIC");
#else
    static_assert(!Cube, "V2 bridge Cube template param must be false on AIV");
#endif

    if (worker >= p.workers) {
        return;
    }
    const BridgeLayout bl = BuildCache3ZoneLayout(p, workspace);
    if (bl.totalPairs == 0U) {
        return;
    }
    const __gm__ BridgeArgs* args = InitPrivateBridgeArgs(p, workspace, bl, worker, lane);
    const uint32_t cacheHeads = p.CacheHeads();
    const uint32_t maxPairs   = bl.cache.maxPairsPerHead;
    const uint32_t effEnd     = (headEnd != 0U) ? headEnd : p.heads;
    const uint32_t pSplit     = (allowTailSplit || tailSlicesOnly)
        ? KcpCache32::TailSplitGroup(p.heads, p.workers, bl.totalChunks) : 1U;
    const uint32_t hBase      = (pSplit > 1U) ? ((p.heads / p.workers) * p.workers) : effEnd;
    const uint32_t fullEnd    = (pSplit > 1U && headBegin == 0U && effEnd == p.heads) ? hBase : effEnd;
    const uint32_t span       = (!tailSlicesOnly && fullEnd > headBegin) ? (fullEnd - headBegin) : 0U;
    const uint32_t fullIters  = (worker < span) ? ((span - 1U - worker) / p.workers + 1U) : 0U;
    const uint32_t tailHeads  = (pSplit > 1U) ? (p.heads - hBase) : 0U;
    const uint32_t tailIdx    = (pSplit > 1U) ? (worker / pSplit) : 0U;
    const uint32_t subId      = (pSplit > 1U) ? (worker % pSplit) : 0U;
    const bool hasTailTask    = (pSplit > 1U) && (tailIdx < tailHeads);
    const uint32_t totalTasks = fullIters + (hasTailTask ? 1U : 0U);

    #pragma nounroll
    for (uint32_t ti = 0U; ti < totalTasks; ++ti) {
        uint32_t head = 0U;
        uint32_t pBegin = 0U;
        uint32_t pCount = 0U;
        if (ti < fullIters) {
            head   = headBegin + worker + ti * p.workers;
            pBegin = 0U;
            pCount = bl.totalPairs;
        } else {
            head = hBase + tailIdx;
            uint32_t cBegin = 0U, cEnd = bl.totalChunks;
            KcpCache32::TailSplitChunkRange(bl.totalChunks, pSplit, subId, cBegin, cEnd);
            pBegin = cBegin / 2U;
            const uint32_t pEnd = (cEnd + 1U) / 2U;
            pCount = (pEnd > pBegin) ? (pEnd - pBegin) : 0U;
        }
        if (pCount > 0U) {
            const uint32_t slotHead = KcpCache32::CacheHeadSlot(head, cacheHeads);
            const uint64_t cachePairBase = static_cast<uint64_t>(slotHead) * maxPairs + pBegin;
            RunPrepTileRangeV2<KeyId, true, GateFp32, BetaFp32, false, true, WriteTrainAux>(
                &args->prep, worker, lane, head, pBegin, pCount, cachePairBase, (ti == 0U), true);
        }
    }
}

// ============================================================================
// Stage 2: Whole-Head Sequential E || M Sum128 (1282) (DT Silicon Law #1)
//   - Single-call-site unified loop (S = fullPairs, 0 tile drain tax).
// ============================================================================
template <bool Cube>
static __aicore__ __attribute__((noinline)) void V2SumStage(
    const KcpShmem::GatherForward& p, GM_ADDR workspace,
    GM_ADDR sendSlotBase, uint32_t worker, uint32_t lane,
    uint32_t headBegin, uint32_t headEnd,
    bool allowTailSplit, bool tailSlicesOnly, bool halfSubOnly, bool saveHalfMidpoint)
{
#if defined(__DAV_C310_CUBE__)
    static_assert(Cube, "V2 bridge Cube template param must be true on AIC");
#else
    static_assert(!Cube, "V2 bridge Cube template param must be false on AIV");
#endif

    const BridgeLayout bl = BuildCache3ZoneLayout(p, workspace);
    const uint32_t cacheHeads = p.CacheHeads();
    const uint32_t maxPairs   = bl.cache.maxPairsPerHead;
    const uint32_t effEnd     = (headEnd != 0U) ? headEnd : p.heads;
    const uint32_t pSplit     = (!halfSubOnly && (allowTailSplit || tailSlicesOnly))
        ? KcpCache32::TailSplitGroup(p.heads, p.workers, bl.totalChunks) : 1U;
    const bool doTailBarrier  = (pSplit > 1U && !halfSubOnly);
    const bool doTailCompose  = (pSplit > 1U && !halfSubOnly && sendSlotBase != nullptr);

    if (worker >= p.workers) {
        if (doTailBarrier) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
        }
        return;
    }

    const __gm__ BridgeArgs* args = InitPrivateBridgeArgs(p, workspace, bl, worker, lane);
    uint32_t hc0 = 0U, hc1 = 0U;
    KcpCache32::TailSplitChunkRange(bl.totalChunks, 2U, 0U, hc0, hc1);
    const uint32_t pMid = hc1 / 2U;

    const uint32_t hBase     = (pSplit > 1U) ? ((p.heads / p.workers) * p.workers) : effEnd;
    const uint32_t fullEnd   = (!halfSubOnly && pSplit > 1U && headBegin == 0U && effEnd == p.heads) ? hBase : effEnd;
    const uint32_t span      = (!tailSlicesOnly && fullEnd > headBegin) ? (fullEnd - headBegin) : 0U;
    const uint32_t fullIters = halfSubOnly
        ? ((worker < span && pMid > 0U) ? 1U : 0U)
        : ((worker < span) ? ((span - 1U - worker) / p.workers + 1U) : 0U);
    const uint32_t tailHeads = (!halfSubOnly && pSplit > 1U) ? (p.heads - hBase) : 0U;
    const uint32_t tailIdx   = (pSplit > 1U) ? (worker / pSplit) : 0U;
    const uint32_t subId     = (pSplit > 1U) ? (worker % pSplit) : 0U;
    const bool hasTailTask   = (!halfSubOnly && pSplit > 1U && tailIdx < tailHeads &&
                                ((sendSlotBase != nullptr) || (subId + 1U < pSplit)));
    const uint32_t totalTasks = fullIters + (hasTailTask ? 1U : 0U);

    #pragma nounroll
    for (uint32_t ti = 0U; ti < totalTasks; ++ti) {
        uint32_t head = 0U, pBegin = 0U, pEnd = 0U, midSplit = 0U;
        bool oddTail = false;
        GM_ADDR midGm = nullptr;
        GM_ADDR dstGm = nullptr;

        if (halfSubOnly) {
            head  = headBegin + worker;
            pEnd  = pMid;
            dstGm = bl.halfSubSumBase + static_cast<uint64_t>(worker) * kSummaryBytes;
        } else if (ti < fullIters) {
            head    = headBegin + worker + ti * p.workers;
            pEnd    = bl.fullPairs;
            oddTail = bl.hasOddTailChunk;
            dstGm   = sendSlotBase + static_cast<uint64_t>(head) * kSummaryBytes;
            const bool doMid = saveHalfMidpoint && (ti == 0U) && (pMid > 0U) &&
                ((pMid < bl.fullPairs) || (pMid == bl.fullPairs && bl.hasOddTailChunk));
            if (doMid) {
                midSplit = pMid;
                midGm    = bl.halfSubSumBase + static_cast<uint64_t>(worker) * kSummaryBytes;
            }
        } else {
            head = hBase + tailIdx;
            uint32_t cBegin = 0U, cEnd = bl.totalChunks;
            KcpCache32::TailSplitChunkRange(bl.totalChunks, pSplit, subId, cBegin, cEnd);
            pBegin  = cBegin / 2U;
            pEnd    = cEnd / 2U;
            oddTail = (subId + 1U == pSplit) && bl.hasOddTailChunk;
            dstGm   = bl.tailSubSumBase + static_cast<uint64_t>(tailIdx * pSplit + subId) * kSummaryBytes;
        }

        const uint32_t slotHead = KcpCache32::CacheHeadSlot(head, cacheHeads);
        const uint64_t headBase = static_cast<uint64_t>(slotHead) * maxPairs;
        const uint32_t segCount = (midSplit > 0U) ? 2U : 1U;
        #pragma nounroll
        for (uint32_t sg = 0U; sg < segCount; ++sg) {
            const bool isFirstSeg = (sg == 0U);
            const bool isLastSeg  = (sg + 1U == segCount);
            const uint32_t sBeg   = isFirstSeg ? pBegin : midSplit;
            const uint32_t sEnd   = isLastSeg  ? pEnd   : midSplit;
            const bool sOdd       = isLastSeg && oddTail;
            const bool saveNext   = !isLastSeg;
            GM_ADDR sOut          = isLastSeg ? dstGm : midGm;
            RunSum128RangeV2<false>(
                &args->sum, worker, lane, headBase + sBeg, sEnd - sBeg, sOdd, isFirstSeg, saveNext, sOut);
        }
    }

    if (doTailBarrier) {
#if defined(__DAV_C310_VEC__)
        AscendC::SyncAll<true>();
#endif
    }
    if (doTailCompose) {
        if (subId == 0U && tailIdx < tailHeads) {
            const uint32_t head = hBase + tailIdx;
            GM_ADDR dst  = sendSlotBase + static_cast<uint64_t>(head) * kSummaryBytes;
            GM_ADDR sub0 = bl.tailSubSumBase + static_cast<uint64_t>(tailIdx * pSplit) * kSummaryBytes;
            for (uint32_t s = 1U; s < pSplit; ++s) {
                GM_ADDR earlier = (s == 1U) ? sub0 : dst;
                GM_ADDR later   = bl.tailSubSumBase + static_cast<uint64_t>(tailIdx * pSplit + s) * kSummaryBytes;
                ComposeAffineSummaryV2<false>(earlier, later, dst, lane);
            }
        }
    }
}

// ============================================================================
// Stage 3: 3-Zone FwdTile V2.1 (Dual-Head, SameHeadSplit2, Single-Head, TailSplit, HalfWave)
//   - Compact 1 Dual-Stream call site + 1 Single-Range call site.
// ============================================================================
template <bool Cube>
static __aicore__ __attribute__((noinline)) void V2FwdStage(
    const KcpShmem::GatherForward& p, GM_ADDR workspace,
    uint32_t worker, uint32_t lane,
    bool initial, GM_ADDR outgoing, GM_ADDR initStateBase,
    uint32_t headBegin, uint32_t headEnd,
    bool allowTailSplit, bool tailSlicesOnly, bool midpointValid,
    uint32_t explicitSplitP, uint32_t halfSummaryBaseSlot)
{
#if defined(__DAV_C310_CUBE__)
    static_assert(Cube, "V2 bridge Cube template param must be true on AIC");
#else
    static_assert(!Cube, "V2 bridge Cube template param must be false on AIV");
#endif

    const BridgeLayout bl = BuildCache3ZoneLayout(p, workspace);
    const uint32_t cacheHeads = p.CacheHeads();
    const uint32_t maxPairs   = bl.cache.maxPairsPerHead;
    const uint32_t effEnd     = (headEnd != 0U) ? headEnd : p.heads;
    const uint32_t pSplit     = (explicitSplitP > 1U)
        ? explicitSplitP
        : ((allowTailSplit || tailSlicesOnly)
               ? KcpCache32::TailSplitGroup(p.heads, p.workers, bl.totalChunks) : 1U);
    const bool doTailSync = (pSplit > 1U);

    if (worker >= p.workers) {
        if (doTailSync) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
        }
        return;
    }

    const __gm__ BridgeArgs* args = InitPrivateBridgeArgs(p, workspace, bl, worker, lane);

    const bool isHalfWave  = (explicitSplitP > 1U);
    const uint32_t hBase   = (!isHalfWave && pSplit > 1U) ? ((p.heads / p.workers) * p.workers) : effEnd;
    const uint32_t fullEnd = (!isHalfWave && pSplit > 1U && headBegin == 0U && effEnd == p.heads) ? hBase : effEnd;
    const uint32_t span    = (!isHalfWave && !tailSlicesOnly && fullEnd > headBegin) ? (fullEnd - headBegin) : 0U;
    const uint32_t fullIters = (worker < span) ? ((span - 1U - worker) / p.workers + 1U) : 0U;

    uint32_t hc0 = 0U, hc1 = 0U;
    KcpCache32::TailSplitChunkRange(bl.totalChunks, 2U, 0U, hc0, hc1);
    const uint32_t pMid = hc1 / 2U;
    const bool doSameHead2 = (!isHalfWave && !tailSlicesOnly && midpointValid && initial &&
                              fullIters == 1U && span <= p.workers &&
                              KcpCache32::CanDualStreamSameHead(bl.totalChunks, p.tokens / 32U) &&
                              pMid > 0U && 2U * pMid <= bl.fullPairs);

    // Prepare HalfWave / TailSplit prefix states upfront if pSplit > 1
    const uint32_t tailBase  = isHalfWave ? headBegin : hBase;
    const uint32_t tailHeads = isHalfWave ? (effEnd - headBegin) : ((pSplit > 1U) ? (p.heads - hBase) : 0U);
    const uint32_t tailIdx   = (pSplit > 1U) ? (worker / pSplit) : 0U;
    const uint32_t subId     = (pSplit > 1U) ? (worker % pSplit) : 0U;
    const bool activeTail    = (pSplit > 1U) && (tailIdx < tailHeads);

    if (doTailSync) {
        if (subId == 0U && activeTail) {
            const uint32_t head = tailBase + tailIdx;
            GM_ADDR curIn = BridgeH0Addr(p, initial, initStateBase, head);
            for (uint32_t s = 0U; s + 1U < pSplit; ++s) {
                const uint32_t sumSlot = isHalfWave ? (halfSummaryBaseSlot + tailIdx) : (tailIdx * pSplit + s);
                GM_ADDR subSum = (isHalfWave ? bl.halfSubSumBase : bl.tailSubSumBase) + static_cast<uint64_t>(sumSlot) * kSummaryBytes;
                GM_ADDR stOut  = bl.tailInitStateBase + static_cast<uint64_t>(tailIdx * pSplit + s + 1U) * kStateBytes;
                ApplySummaryToStateV2(subSum, curIn, stOut, lane, false, nullptr);
                curIn = stOut;
            }
        }
#if defined(__DAV_C310_VEC__)
        AscendC::SyncAll<true>();
#endif
    }

    const uint32_t dualTasks   = doSameHead2 ? 1U : (fullIters / 2U);
    const bool hasOddFullHead  = (!doSameHead2) && ((fullIters & 1U) != 0U);
    const uint32_t totalTasks  = dualTasks + (hasOddFullHead ? 1U : 0U) + (activeTail ? 1U : 0U);

    #pragma nounroll
    for (uint32_t ti = 0U; ti < totalTasks; ++ti) {
        bool runDual = (ti < dualTasks);
        uint32_t sCount = 0U;
        uint32_t sHead[2] = {0U, 0U};
        uint32_t sPBegin[2] = {0U, 0U};
        uint64_t sCBase[2] = {0ULL, 0ULL};
        uint32_t sFullPairs[2] = {0U, 0U};
        bool sHasOdd[2] = {false, false};
        bool sFirst[2] = {true, true};
        uint32_t sSlot[2] = {0U, 1U};
        GM_ADDR sH0[2] = {nullptr, nullptr};
        GM_ADDR sFin[2] = {nullptr, nullptr};
        GM_ADDR sOut[2] = {nullptr, nullptr};

        if (runDual) {
            if (doSameHead2) {
                const uint32_t head = headBegin + worker;
                const uint64_t cBase = static_cast<uint64_t>(KcpCache32::CacheHeadSlot(head, cacheHeads)) * maxPairs;
                GM_ADDR h0Src = BridgeH0Addr(p, initial, initStateBase, head);
                GM_ADDR sub0  = bl.halfSubSumBase + static_cast<uint64_t>(worker) * kSummaryBytes;
                GM_ADDR init1 = bl.halfInitStateBase + static_cast<uint64_t>(worker) * kStateBytes;
                ApplySummaryToStateV2(sub0, h0Src, init1, lane, false, nullptr);

                const uint32_t remPairs = bl.fullPairs - 2U * pMid;
                const bool hasRem = (remPairs > 0U || bl.hasOddTailChunk);
                RunFwdTileDualStreamStep<true>(
                    &args->fwd, worker, lane,
                    head, 0U, cBase, h0Src, nullptr,
                    head, pMid, cBase + pMid, init1, hasRem ? nullptr : BridgeFinAddr(p, head),
                    pMid, true, hasRem, false, false,
                    nullptr, hasRem ? nullptr : BridgeOutAddr(outgoing, head));
                if (hasRem) {
                    sCount = 1U;
                    sHead[0] = head; sPBegin[0] = 2U * pMid; sCBase[0] = cBase + 2U * pMid;
                    sFullPairs[0] = remPairs; sHasOdd[0] = bl.hasOddTailChunk; sFirst[0] = false;
                    sSlot[0] = 1U; sH0[0] = nullptr; sFin[0] = BridgeFinAddr(p, head); sOut[0] = BridgeOutAddr(outgoing, head);
                }
            } else {
                const uint32_t headA = headBegin + worker + (2U * ti) * p.workers;
                const uint32_t headB = headBegin + worker + (2U * ti + 1U) * p.workers;
                const uint64_t cBaseA = static_cast<uint64_t>(KcpCache32::CacheHeadSlot(headA, cacheHeads)) * maxPairs;
                const uint64_t cBaseB = static_cast<uint64_t>(KcpCache32::CacheHeadSlot(headB, cacheHeads)) * maxPairs;
                if (bl.fullPairs > 0U) {
                    RunFwdTileDualStreamStep<true>(
                        &args->fwd, worker, lane,
                        headA, 0U, cBaseA, BridgeH0Addr(p, initial, initStateBase, headA),
                        bl.hasOddTailChunk ? nullptr : BridgeFinAddr(p, headA),
                        headB, 0U, cBaseB, BridgeH0Addr(p, initial, initStateBase, headB),
                        bl.hasOddTailChunk ? nullptr : BridgeFinAddr(p, headB),
                        bl.fullPairs, true, bl.hasOddTailChunk, false, false,
                        bl.hasOddTailChunk ? nullptr : BridgeOutAddr(outgoing, headA),
                        bl.hasOddTailChunk ? nullptr : BridgeOutAddr(outgoing, headB));
                }
                if (bl.hasOddTailChunk) {
                    const bool oddFirst = (bl.fullPairs == 0U);
                    sCount = 2U;
                    sHead[0] = headA; sPBegin[0] = bl.fullPairs; sCBase[0] = cBaseA + bl.fullPairs;
                    sFullPairs[0] = 0U; sHasOdd[0] = true; sFirst[0] = oddFirst; sSlot[0] = 0U;
                    sH0[0] = oddFirst ? BridgeH0Addr(p, initial, initStateBase, headA) : nullptr;
                    sFin[0] = BridgeFinAddr(p, headA); sOut[0] = BridgeOutAddr(outgoing, headA);

                    sHead[1] = headB; sPBegin[1] = bl.fullPairs; sCBase[1] = cBaseB + bl.fullPairs;
                    sFullPairs[1] = 0U; sHasOdd[1] = true; sFirst[1] = oddFirst; sSlot[1] = 1U;
                    sH0[1] = oddFirst ? BridgeH0Addr(p, initial, initStateBase, headB) : nullptr;
                    sFin[1] = BridgeFinAddr(p, headB); sOut[1] = BridgeOutAddr(outgoing, headB);
                }
            }
        } else if (hasOddFullHead && ti == dualTasks) {
            const uint32_t head = headBegin + worker + (fullIters - 1U) * p.workers;
            const uint64_t cBase = static_cast<uint64_t>(KcpCache32::CacheHeadSlot(head, cacheHeads)) * maxPairs;
            sCount = 1U;
            sHead[0] = head; sPBegin[0] = 0U; sCBase[0] = cBase;
            sFullPairs[0] = bl.fullPairs; sHasOdd[0] = bl.hasOddTailChunk; sFirst[0] = true; sSlot[0] = 0U;
            sH0[0] = BridgeH0Addr(p, initial, initStateBase, head);
            sFin[0] = BridgeFinAddr(p, head); sOut[0] = BridgeOutAddr(outgoing, head);
        } else {
            const uint32_t head = tailBase + tailIdx;
            const uint32_t slotHead = KcpCache32::CacheHeadSlot(head, cacheHeads);
            uint32_t cBegin = 0U, cEnd = bl.totalChunks;
            KcpCache32::TailSplitChunkRange(bl.totalChunks, pSplit, subId, cBegin, cEnd);
            const uint32_t pBegin = cBegin / 2U;
            const bool isLastSub = (subId + 1U == pSplit);
            sCount = 1U;
            sHead[0] = head; sPBegin[0] = pBegin; sCBase[0] = static_cast<uint64_t>(slotHead) * maxPairs + pBegin;
            sFullPairs[0] = (cEnd / 2U) - pBegin; sHasOdd[0] = isLastSub && bl.hasOddTailChunk;
            sFirst[0] = true; sSlot[0] = 0U;
            sH0[0] = (subId == 0U)
                ? BridgeH0Addr(p, initial, initStateBase, head)
                : (bl.tailInitStateBase + static_cast<uint64_t>(tailIdx * pSplit + subId) * kStateBytes);
            sFin[0] = isLastSub ? BridgeFinAddr(p, head) : nullptr;
            sOut[0] = isLastSub ? BridgeOutAddr(outgoing, head) : nullptr;
        }

        #pragma nounroll
        for (uint32_t s = 0U; s < sCount; ++s) {
            if (sFullPairs[s] >= 2U) {
                const bool needOdd = sHasOdd[s];
                RunFwdTileVColSplitStep<true>(
                    &args->fwd, worker, lane, sHead[s], sPBegin[s], sCBase[s],
                    sFullPairs[s], sFirst[s], needOdd, sSlot[s],
                    sH0[s], needOdd ? nullptr : sFin[s], false,
                    needOdd ? nullptr : sOut[s]);
                if (needOdd) {
                    RunFwdTileSingleRange<true>(
                        &args->fwd, worker, lane, sHead[s], sPBegin[s] + sFullPairs[s],
                        sCBase[s] + sFullPairs[s], 0U, true, false, false, sSlot[s],
                        nullptr, sFin[s], false, true, sOut[s]);
                }
            } else {
                RunFwdTileSingleRange<true>(
                    &args->fwd, worker, lane, sHead[s], sPBegin[s], sCBase[s],
                    sFullPairs[s], sHasOdd[s], sFirst[s], false, sSlot[s],
                    sH0[s], sFin[s], false, true, sOut[s]);
            }
        }
    }
}

// ============================================================================
// Stage 4: Rank 0 Zero-HBM-Cache L2 Sliding Ring (S = 16, DT Silicon Law #2)
//   - Single-call-site unified task loop (1 Prep call site + 1 DualFwd + 1 SingleFwd + 1 Sum128):
//     keeps AIV I-Cache footprint tiny (< 25 KiB -> icache_miss = 0.00%) & 0-Spill!
// ============================================================================
template <bool Cube, uint32_t KeyId, bool GateFp32, bool BetaFp32, bool WriteTrainAux = false>
static __aicore__ __attribute__((noinline)) void V2Rank0RingStage(
    const KcpShmem::GatherForward& p, GM_ADDR workspace,
    GM_ADDR sendSlotBase, uint32_t worker, uint32_t lane,
    uint32_t headBegin, uint32_t headEnd)
{
#if defined(__DAV_C310_CUBE__)
    static_assert(Cube, "V2 bridge Cube template param must be true on AIC");
#else
    static_assert(!Cube, "V2 bridge Cube template param must be false on AIV");
#endif

    const BridgeLayout bl = BuildRank0RingLayout(p, workspace);
    const uint32_t effEnd = (headEnd != 0U) ? headEnd : p.heads;
    const bool fullRange  = (headBegin == 0U && effEnd == p.heads);
    const uint32_t pSplit = (fullRange && bl.tailSubSumBase != nullptr)
        ? KcpCache32::TailSplitGroup(p.heads, p.workers, bl.totalChunks) : 1U;

    if (worker >= p.workers) {
        if (pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
            AscendC::SyncAll<true>();
#endif
        }
        return;
    }
    if (bl.totalPairs == 0U) {
        return;
    }

    const __gm__ BridgeArgs* args = InitPrivateBridgeArgs(p, workspace, bl, worker, lane);
    const uint64_t ringBaseA = static_cast<uint64_t>(worker) * (2U * kBridgeRingPairs);
    const uint64_t ringBaseB = ringBaseA + kBridgeRingPairs;
    const uint32_t hBase     = (pSplit > 1U) ? ((p.heads / p.workers) * p.workers) : effEnd;
    const uint32_t fullEnd   = (pSplit > 1U) ? hBase : effEnd;
    const uint32_t span      = (fullEnd > headBegin) ? (fullEnd - headBegin) : 0U;
    const uint32_t fullIters = (worker < span) ? ((span - 1U - worker) / p.workers + 1U) : 0U;
    const uint32_t wave1Cnt  = (fullIters + 1U) / 2U;
    const uint32_t tailHeads = (pSplit > 1U) ? (p.heads - hBase) : 0U;
    const uint32_t tailIdx   = (pSplit > 1U) ? (worker / pSplit) : 0U;
    const uint32_t subId     = (pSplit > 1U) ? (worker % pSplit) : 0U;
    const bool activeTail    = (pSplit > 1U) && (tailIdx < tailHeads);
    const uint32_t tailHead  = activeTail ? (hBase + tailIdx) : 0U;
    const bool isLastSub     = (subId + 1U == pSplit);
    uint32_t cBegin = 0U, cEnd = bl.totalChunks;
    if (activeTail) {
        KcpCache32::TailSplitChunkRange(bl.totalChunks, pSplit, subId, cBegin, cEnd);
    }
    const uint32_t tailPBegin    = cBegin / 2U;
    const uint32_t tailPEndFull  = cEnd / 2U;
    const bool tailSubHasOdd     = isLastSub && bl.hasOddTailChunk;
    const uint32_t tailSumPairs  = (tailPEndFull > tailPBegin) ? (tailPEndFull - tailPBegin) : 0U;
    const uint32_t tailFwdPairs  = tailSumPairs + (tailSubHasOdd ? 1U : 0U);
    const bool vFirst            = p.stateVFirst;
    const uint32_t numPasses     = (pSplit > 1U) ? 2U : 1U;

    #pragma nounroll
    for (uint32_t pass = 0U; pass < numPasses; ++pass) {
        const bool doPhaseA = (pass == 0U) && activeTail && !isLastSub && (tailSumPairs > 0U);
        const bool doPhaseC = (pass == 1U) && activeTail && (tailFwdPairs > 0U);
        const uint32_t numTasks = (pass == 0U) ? (wave1Cnt + (doPhaseA ? 1U : 0U)) : (doPhaseC ? 1U : 0U);

        #pragma nounroll
        for (uint32_t ti = 0U; ti < numTasks; ++ti) {
            bool isSumTask = false;
            bool hasB = false;
            uint32_t headA = 0U, headB = 0U;
            uint32_t p0 = 0U, taskPairs = 0U;
            bool taskHasOdd = false;
            bool h0Ext = true;
            GM_ADDR h0A = nullptr;
            GM_ADDR h0B = nullptr;
            GM_ADDR finA = nullptr;
            GM_ADDR finB = nullptr;
            GM_ADDR outA = nullptr;
            GM_ADDR outB = nullptr;
            GM_ADDR sumDst = nullptr;

            if (pass == 0U && ti < wave1Cnt) {
                const uint32_t itA = 2U * ti;
                const uint32_t itB = itA + 1U;
                hasB  = (itB < fullIters);
                headA = headBegin + worker + itA * p.workers;
                headB = hasB ? (headBegin + worker + itB * p.workers) : headA;
                p0 = 0U; taskPairs = bl.totalPairs; taskHasOdd = bl.hasOddTailChunk;
                h0A  = BridgeInitAddr(p, headA); h0B  = hasB ? BridgeInitAddr(p, headB) : nullptr;
                finA = BridgeFinAddr(p, headA);  finB = hasB ? BridgeFinAddr(p, headB)  : nullptr;
                outA = BridgeOutAddr(sendSlotBase, headA); outB = hasB ? BridgeOutAddr(sendSlotBase, headB) : nullptr;
            } else if (pass == 0U) {
                isSumTask = true;
                headA = tailHead; headB = tailHead;
                p0 = tailPBegin; taskPairs = tailSumPairs;
                sumDst = bl.tailSubSumBase + static_cast<uint64_t>(tailIdx * pSplit + subId) * kSummaryBytes;
            } else {
                headA = tailHead; headB = tailHead;
                p0 = tailPBegin; taskPairs = tailFwdPairs; taskHasOdd = tailSubHasOdd;
                h0Ext = (subId == 0U);
                h0A = h0Ext
                    ? BridgeInitAddr(p, tailHead)
                    : (bl.tailInitStateBase + static_cast<uint64_t>(tailIdx * pSplit + subId) * kStateBytes);
                finA = isLastSub ? BridgeFinAddr(p, tailHead) : nullptr;
                outA = isLastSub ? BridgeOutAddr(sendSlotBase, tailHead) : nullptr;
            }

            const uint32_t ringStep = (bl.totalPairs <= 64U) ? 8U : kBridgeRingPairs;
            #pragma nounroll
            for (uint32_t off = 0U; off < taskPairs; off += ringStep) {
                const uint32_t rem = taskPairs - off;
                const uint32_t cnt = (rem < ringStep) ? rem : ringStep;
                const bool isFirst = (off == 0U);
                const bool isLast  = (off + cnt >= taskPairs);
                const bool tileHasOdd = (!isSumTask) && isLast && taskHasOdd;
                const uint32_t cntFull = tileHasOdd ? (cnt - 1U) : cnt;

                // SINGLE PrepTile call site for all Rank0 L2 Ring work!
                RunPrepTileDualRangeV2<KeyId, false, GateFp32, BetaFp32, false, true, WriteTrainAux>(
                    &args->prep, worker, lane,
                    headA, p0 + off, cnt, ringBaseA,
                    headB, p0 + off, hasB ? cnt : 0U, ringBaseB,
                    true, true);

                if (isSumTask) {
                    RunSum128RangeV2<false>(
                        &args->sum, worker, lane, ringBaseA, cnt, false, isFirst, !isLast,
                        isLast ? sumDst : nullptr);
                } else {
                    const bool useVCol = (!hasB) && (cntFull > 0U);
                    if (hasB && cntFull > 0U) {
                        const bool needResume = (!isLast) || tileHasOdd;
                        RunFwdTileDualStreamStep<false>(
                            &args->fwd, worker, lane,
                            headA, p0 + off, ringBaseA, isFirst ? h0A : nullptr, needResume ? nullptr : finA,
                            headB, p0 + off, ringBaseB, isFirst ? h0B : nullptr, needResume ? nullptr : finB,
                            cntFull, isFirst, needResume, h0Ext, h0Ext,
                            needResume ? nullptr : outA,
                            needResume ? nullptr : outB);
                    } else if (useVCol) {
                        const bool needResume = (!isLast) || tileHasOdd;
                        RunFwdTileVColSplitStep<false>(
                            &args->fwd, worker, lane,
                            headA, p0 + off, ringBaseA, cntFull, isFirst, needResume, 0U,
                            isFirst ? h0A : nullptr, needResume ? nullptr : finA,
                            h0Ext, needResume ? nullptr : outA);
                    }
                    if (tileHasOdd) {
                        const uint32_t nSt = hasB ? 2U : 1U;
                        #pragma nounroll
                        for (uint32_t st = 0U; st < nSt; ++st) {
                            const uint32_t sH     = (st == 0U) ? headA : headB;
                            const uint64_t rBase  = (st == 0U) ? ringBaseA : ringBaseB;
                            const uint32_t sBeg   = p0 + off + cntFull;
                            const uint64_t sCache = rBase + cntFull;
                            const bool sFirst     = (isFirst && cntFull == 0U);
                            GM_ADDR sH0  = sFirst ? ((st == 0U) ? h0A : h0B) : nullptr;
                            GM_ADDR sFin = (st == 0U) ? finA : finB;
                            GM_ADDR sOut = (st == 0U) ? outA : outB;
                            RunFwdTileSingleRange<false>(
                                &args->fwd, worker, lane,
                                sH, sBeg, sCache, 0U, true, sFirst, false, st,
                                sH0, sFin, h0Ext, true, sOut);
                        }
                    }
                }
            }
        }

        if (pass == 0U && pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
            if (activeTail && subId == 0U) {
                GM_ADDR kvScratch = bl.sumScratchBase + static_cast<uint64_t>(worker) * kSumCoreScratchBytes + kSumCoreSaOff;
                GM_ADDR curIn = BridgeInitAddr(p, tailHead);
                for (uint32_t s = 0U; s + 1U < pSplit; ++s) {
                    GM_ADDR subSum = bl.tailSubSumBase + static_cast<uint64_t>(tailIdx * pSplit + s) * kSummaryBytes;
                    GM_ADDR stOut  = bl.tailInitStateBase + static_cast<uint64_t>(tailIdx * pSplit + s + 1U) * kStateBytes;
                    ApplySummaryToStateV2(subSum, curIn, stOut, lane, (s == 0U) && vFirst, kvScratch);
                    curIn = stOut;
                }
            }
#if defined(__DAV_C310_VEC__)
            AscendC::SyncAll<true>();
#endif
        }
    }
}

} // namespace KcpV2
#endif // __DAV_C310_CUBE__ || __DAV_C310_VEC__
