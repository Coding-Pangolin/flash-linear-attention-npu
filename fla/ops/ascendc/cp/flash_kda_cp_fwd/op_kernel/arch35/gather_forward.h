// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "../forward_schedule.h"
#include "stage_trace.h"

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "../affine_rows.h"
#if defined(KCP_SHMEM_SCAN_L1_SUMMARY)
#include "chunk32_l1_summary.h"
#else
#include "chunk32_summary.h"
#endif
#include "chunk32_w_cache.h"
#include "block_summary.h"
#include "block_summary_128.h"
#include "cached_forward.h"
#include "../chunk_recurrence.h"
#include "../v2_routing_policy.h"
#include "../arch35_v2/v2_compute_bridge.h"
#include "../arch35_v2/sum64_em_v2.h"

namespace KcpShmem {
using namespace AscendC;
using Arch35::WindowForward;
using Arch35::tokens_per_group;

constexpr bool kIsCube =
#if defined(__DAV_C310_CUBE__)
    true;
#else
    false;
#endif

constexpr uint32_t kDim = KcpSummary32::kDim;
constexpr uint32_t kRowsPerLane = kDim / 2;
constexpr uint16_t kProductInput = 8;
constexpr uint16_t kProductOutput = 9;
constexpr uint16_t kProductDone = 11;
static_assert(KcpSummary32::kScratchBytes <= kPrefixWorker);
static_assert(KcpSummary32::kPayload * sizeof(float) == kSummary);

__aicore__ inline GM_ADDR WorkerScratchAddr(const GatherForward& p, GM_ADDR workspace, uint32_t worker = 0U)
{
    return (p.prepareCacheChunks != 0U)
        ? KcpCache32::SummaryScratchAddr(workspace, p.CacheHeads(), p.prepareCacheChunks, p.workers, worker)
        : (workspace + uint64_t{worker} * kPrefixWorker);
}

// Direct log steps take precedence. A negative in-kernel bound selects bounded sigmoid.
template<typename Policy>
__aicore__ inline RuntimeMath DecodeMath(const GatherForward& p)
{
    if constexpr (Policy::isStatic) {
        return {Policy::gate, Policy::normalizeQK, Policy::sigmoidBeta};
    }
    const auto gate = !p.useGateInKernel ? GateKind::DirectLog :
        (p.lowerBound < 0.f ? GateKind::BoundedSigmoid : GateKind::Softplus);
    return {gate, p.useQkL2Norm != 0, p.useBetaSigmoid != 0};
}

#if defined(__DAV_C310_VEC__)
template<typename Policy, bool FoldQueryScale>
__aicore__ inline void BindGatherForwardVector(
    WindowForward<bfloat16_t, true, true, FoldQueryScale, Policy>& forward, const GatherForward& p, uint32_t windows, uint32_t segment, uint32_t head)
{
    union { float value; uint32_t bits; } bound{p.lowerBound}, eps{1.0e-6f};
    if constexpr (Policy::kGuard) {
        forward.math_ = DecodeMath<Policy>(p);
        forward.repair_ = p.repair;
    }
    forward.Init(windows, 0, bound.bits, p.alpha, p.gate, p.q, p.k, p.v, p.beta,
                 p.bias, p.output, p.output, nullptr, p.finalState, 0, p.saveFinal, p.tokens,
                 p.qkGroup, p.heads * p.segments, p.heads, p.workers, 2,
                 reinterpret_cast<uint64_t>(p.offsets), eps.bits, p.gateFlags);
    forward.SetStateVFirst(p.stateVFirst);
    forward.queryScale = p.queryScale;
    forward.inputStrides = p.inputStrides;
    forward.template BindTaskVarlen<int32_t, true>(segment * p.heads + head);
}
template<typename Policy>
__aicore__ inline void BindGatherForwardVectorSlice(
    WindowForward<bfloat16_t, true, true, false, Policy>& forward, const GatherForward& p, uint32_t windows, uint32_t segment, uint32_t head,
    uint32_t tokStart, uint32_t sliceLen, uint32_t saveFinal)
{
    union { float value; uint32_t bits; } bound{p.lowerBound}, eps{1.0e-6f};
    if constexpr (Policy::kGuard) {
        forward.math_ = DecodeMath<Policy>(p);
        forward.repair_ = p.repair;
    }
    forward.Init(windows, 0, bound.bits, p.alpha, p.gate, p.q, p.k, p.v, p.beta,
                 p.bias, p.output, p.output, nullptr, p.finalState, 0, saveFinal, p.tokens,
                 p.qkGroup, p.heads * p.segments, p.heads, p.workers, 2,
                 reinterpret_cast<uint64_t>(p.offsets), eps.bits, p.gateFlags);
    forward.SetStateVFirst(p.stateVFirst);
    forward.queryScale = p.queryScale;
    forward.inputStrides = p.inputStrides;
    forward.template BindTaskVarlenSlice<int32_t, true>(segment * p.heads + head, tokStart, sliceLen);
}
#endif

template<typename Policy, bool AllowFullCache = true, bool Cube = kIsCube>
__aicore__ __attribute__((noinline)) void GatherRunSegmentTailTrain(
    const GatherForward& p, GM_ADDR workspace, uint32_t worker, uint32_t lane, uint32_t segment,
    [[maybe_unused]] GM_ADDR outbound = nullptr, [[maybe_unused]] bool compactOutgoing = false)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
    const uint32_t chunks = (length + 31U) / 32U;
    const uint32_t pSplit = KcpCache32::TailSplitGroup(p.heads, p.workers, chunks);
    if (pSplit <= 1U) {
        return;
    }
    const uint32_t hBase = (p.heads / p.workers) * p.workers;
    const uint32_t tailHeads = p.heads - hBase;
    const uint32_t tailIdx = worker / pSplit;
    const uint32_t subId = worker % pSplit;
    if (tailIdx >= tailHeads) {
        return;
    }
    const uint32_t head = hBase + tailIdx;
    uint32_t cBegin = 0, cEnd = 0;
    KcpCache32::TailSplitChunkRange(chunks, pSplit, subId, cBegin, cEnd);
    const uint32_t tokStart = cBegin * 32U;
    const uint32_t tokEnd = (cEnd * 32U < length) ? (cEnd * 32U) : length;
    const uint32_t sLen = tokEnd - tokStart;
    const uint32_t sWindows = (sLen + tokens_per_group - 1U) / tokens_per_group;
    const auto& cache = p.caches;
#if defined(__DAV_C310_CUBE__)
    WindowForward<bfloat16_t> forward;
    forward.Init();
    if constexpr (AllowFullCache) {
        forward.BindValueCache(cache.vNew, head, p.tokens, bounds[segment] + tokStart, sLen);
    }
    forward.ProcessTask(sWindows);
    if constexpr (AllowFullCache) {
        KcpWCache::Run({cache.w, cache.akk, cache.kHat, cache.gk, cache.betaEff},
                       uint64_t{head} * p.tokens + bounds[segment] + tokStart, sLen);
    }
#else
    WindowForward<bfloat16_t, true, true, false, Policy> forward;
    const bool isLastSlice = (subId + 1U == pSplit);
    BindGatherForwardVectorSlice(forward, p, sWindows, segment, head, tokStart, sLen,
                                 isLastSlice ? p.saveFinal : 0U);
    forward.has_istate = 1;
    GM_ADDR subInit = KcpCache32::TailSubInitStateAddr(
        workspace, p.CacheHeads(), p.prepareCacheChunks, p.workers, tailIdx * pSplit + subId);
    forward.istate_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(subInit) + lane * kRowsPerLane * kDim);
    if constexpr (AllowFullCache) {
        forward.BindStateCache(cache.h, cache.chunks, segment, head, cBegin);
    }
    forward.BindMatrixCache(cache.aqk, cache.akk, head);
    forward.BindPrepareCache({cache.qHat, cache.kHat, cache.qRstd, cache.kRstd, cache.betaEff}, head);
    if constexpr (AllowFullCache) {
        forward.BindActivationCache({cache.gk, cache.qg, cache.kg}, head);
    }
    GM_ADDR saved = (segment == 0U && subId == 0U) ? (cache.h0 + head * kState) : nullptr;
    GM_ADDR sliceOut = (isLastSlice && outbound != nullptr)
        ? (outbound + head * (compactOutgoing ? kState : kSummary))
        : nullptr;
    forward.ProcessBoundTask(sWindows, false, sliceOut, compactOutgoing, saved);
    PipeBarrier<PIPE_ALL>();
    if constexpr (AllowFullCache) {
        KcpWCache::Run({cache.w, cache.akk, cache.kHat, cache.gk, cache.betaEff},
                       uint64_t{head} * p.tokens + bounds[segment] + tokStart, sLen, lane, forward);
    }
#endif
}

template<typename Policy, bool SaveTraining, bool AllowFullCache = true, bool Cube = kIsCube,
         bool FlatFp32Sender = false>
__aicore__ __attribute__((noinline)) void GatherRunSegment(
    const GatherForward& p, uint32_t worker, uint32_t lane, uint32_t segment, bool initial,
    [[maybe_unused]] bool firstPairReady, [[maybe_unused]] GM_ADDR outbound = nullptr,
    [[maybe_unused]] bool compactOutgoing = false, uint32_t maxHeads = 0U, uint32_t headBegin = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = bounds[segment + 1] - bounds[segment];
    const uint32_t windows = (length + tokens_per_group - 1) / tokens_per_group;
    const auto& cache = p.caches;
#if defined(__DAV_C310_CUBE__)
    WindowForward<bfloat16_t> forward;
#else
    WindowForward<bfloat16_t, true, true, !SaveTraining, Policy> forward;
    if constexpr (FlatFp32Sender) {
        // No receiver prologue on the Stream sender. SegmentSeed still handles external KV/VK.
        static_assert(!SaveTraining && !AllowFullCache);
        initial = false;
        firstPairReady = false;
        compactOutgoing = true;
    }
    // Incoming prefixes are always KV, even when caller states use VK.
    GM_ADDR entry = initial ? p.State(0U) : p.SegmentSeed(segment);
    const bool inputVk = !initial && p.stateVFirst;
#endif
    const uint32_t headLimit = maxHeads != 0U ? maxHeads : p.heads;
    for (uint32_t head = headBegin + worker; head < headLimit; head += p.workers) {
#if defined(__DAV_C310_CUBE__)
        forward.Init();
        if constexpr (SaveTraining && AllowFullCache) {
            forward.BindValueCache(cache.vNew, head, p.tokens, bounds[segment], length);
        }
        forward.ProcessTask(windows);
        if constexpr (SaveTraining && AllowFullCache) {
            KcpWCache::Run({cache.w, cache.akk, cache.kHat, cache.gk, cache.betaEff},
                          uint64_t{head} * p.tokens + bounds[segment], length);
        }
#else
        BindGatherForwardVector(forward, p, windows, segment, head);
        if constexpr (FlatFp32Sender) {
            forward.gate_flags = 3U;
        }
        if (entry != nullptr) {
            forward.has_istate = inputVk ? forward.kInputVk : 1U;
            forward.istate_gm.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(entry + uint64_t{head} * kState) +
                lane * (inputVk ? kRowsPerLane : kRowsPerLane * kDim));
            forward.istate_gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (AllowFullCache) {
            forward.BindStateCache(cache.h, cache.chunks, segment, head);
        }
        GM_ADDR outgoing = outbound == nullptr ? nullptr :
            outbound + head * (compactOutgoing ? kState : kSummary);
        if constexpr (SaveTraining) {
            forward.BindMatrixCache(cache.aqk, cache.akk, head);
            forward.BindPrepareCache({cache.qHat, cache.kHat, cache.qRstd, cache.kRstd, cache.betaEff}, head);
            if constexpr (AllowFullCache) {
                forward.BindActivationCache({cache.gk, cache.qg, cache.kg}, head);
            }
            GM_ADDR saved = (segment == 0U || entry != nullptr)
                ? cache.h0 + (uint64_t{segment} * p.heads + head) * kState : nullptr;
            forward.ProcessBoundTask(windows, false, outgoing, compactOutgoing, saved);
        } else {
#if defined(KCP_SHMEM_SCAN_PREPARE_RECEIVER)
            // Binding reset the cursor. Pair 0 is already in UB on the prepared path.
            forward.gqkdb_cnt = static_cast<uint32_t>(firstPairReady);
#endif
            forward.ProcessBoundTask(windows, firstPairReady, outgoing, compactOutgoing);
        }
        PipeBarrier<PIPE_ALL>();
        if constexpr (SaveTraining && AllowFullCache) {
            KcpWCache::Run({cache.w, cache.akk, cache.kHat, cache.gk, cache.betaEff},
                          uint64_t{head} * p.tokens + bounds[segment], length, lane, forward);
        }
#endif
    }
}

// Wave 10A: Zero-GM-scratch split-lane UB affine apply: stateOut = M(summary) @ stateIn + E(summary).
// Cube loads stateIn [128,128] FP32 ONCE into L0B, computes top/bottom [64,128] halves into L0C,
// and Fixpipes directly to AIV lane 0 / lane 1 UB [0..32 KiB) while AIV prefetches E into UB [32..64 KiB).
// Safe for in-place stateOut == stateIn because Cube loads all of stateIn into L1 before signaling AIV.
__aicore__ inline void ApplyAffineToCompactStateUb(
    GM_ADDR stateIn, GM_ADDR summary, GM_ADDR stateOut, [[maybe_unused]] uint32_t lane,
    uint16_t rhsStride = kDim)
{
#if defined(__DAV_C310_CUBE__)
    using Arch35::L0a;
    using Arch35::L0b;
    using Arch35::L0c;
    using Arch35::L1b;
    using Arch35::Ub;

    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput + 16);

    GlobalTensor<float> lhsGm, rhsGm;
    lhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(summary + kDim * sizeof(float)));
    lhsGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateIn));
    rhsGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    const auto b1 = L1b<float>(0);
    const auto a10 = L1b<float>(64 * 1024);
    const auto a11 = L1b<float>(96 * 1024);
    const auto b2 = L0b<float>(0);
    const auto a20 = L0a<float>(0);
    const auto a21 = L0a<float>(32 * 1024);
    const auto c0 = L0c<float>(0);
    const auto c1 = L0c<float>(32 * 1024);

    DataCopy(b1, rhsGm, Nd2NzParams{1, kDim, kDim, 0, rhsStride, kDim, 1, 0});
    DataCopy(a10, lhsGm[0], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    DataCopy(a11, lhsGm[kRowsPerLane * 2 * kDim], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    LoadData(b2, b1, LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
    LoadData(a20, a10, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(a21, a11, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    MmadParams matmul{kRowsPerLane, kDim, kDim, 0, false, true};
    matmul.disableGemv = true;
    Mmad(c0, a20, b2, matmul);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(c1, a21, b2, matmul);
    SetFlag<HardEvent::M_FIX>(1);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fix;
    fix.nSize = kDim;
    fix.mSize = kRowsPerLane;
    fix.srcStride = kRowsPerLane;
    fix.dstStride = kDim;
    fix.params.ndNum = 1;
    fix.dualDstCtl = 0;

    WaitFlag<HardEvent::M_FIX>(0);
    fix.subBlockId = false;
    Fixpipe<float, float, KcpState::kFixRowMajorUb>(Ub<float>(0), c0, fix);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput);

    WaitFlag<HardEvent::M_FIX>(1);
    fix.subBlockId = true;
    Fixpipe<float, float, KcpState::kFixRowMajorUb>(Ub<float>(0), c1, fix);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput + 16);
    PipeBarrier<PIPE_ALL>();
#else
    CrossCoreSetFlag<4, PIPE_MTE3>(kProductInput);
    constexpr uint32_t laneElems = kRowsPerLane * kDim;
    constexpr uint16_t blocks = kDim * sizeof(float) / 32;
    LocalTensor<float> prod(TPosition::VECCALC, 0, laneElems);
    LocalTensor<float> addE(TPosition::VECCALC, laneElems * sizeof(float), laneElems);
    GlobalTensor<float> eGm, dstGm;
    eGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(summary));
    eGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateOut));
    dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const DataCopyParams loadE{static_cast<uint16_t>(kRowsPerLane), blocks, blocks, 0};
    DataCopy(addE, eGm[lane * kRowsPerLane * 2 * kDim], loadE);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    CrossCoreWaitFlag<4, PIPE_V>(kProductOutput);
    Add(prod, prod, addE, laneElems);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dstGm[lane * laneElems], prod, laneElems);
    PipeBarrier<PIPE_ALL>();
#endif
}

// Wave 28A: Zero-GM-scratch on-chip pipelined 128x256 affine summary compose:
//   dst.E = M_later @ E_earlier + E_later  (Cube Fixpipe -> AIV UB, AIV adds prefetched E_later & writes dst.E)
//   dst.M = M_later @ M_earlier            (Cube reuses M_later in L0A, Fixpipe directly -> dst.M, overlaps AIV!)
// 100% in-place safe for dst == earlier or dst == later: all inputs are loaded on-chip before any write to dst.
template<bool Cube = kIsCube>
__aicore__ __attribute__((noinline)) void ComposeAffineSummary3StateUb(
    GM_ADDR earlier, GM_ADDR later, GM_ADDR dst, [[maybe_unused]] uint32_t lane,
    bool bypassEarlierL2, bool bypassLaterL2, bool bypassDstL2)
{
#if defined(__DAV_C310_CUBE__)
    using Arch35::L0a;
    using Arch35::L0b;
    using Arch35::L0c;
    using Arch35::L1b;
    using Arch35::Ub;

    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput + 16);

    GlobalTensor<float> laterMGm, earlierEGm, earlierMGm, dstMGm;
    laterMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(later + kDim * sizeof(float)));
    if (bypassLaterL2) {
        laterMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    earlierEGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(earlier));
    if (bypassEarlierL2) {
        earlierEGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    earlierMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(earlier + kDim * sizeof(float)));
    if (bypassEarlierL2) {
        earlierMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    dstMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst + kDim * sizeof(float)));
    if (bypassDstL2) {
        dstMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    const auto a10 = L1b<float>(0);
    const auto a11 = L1b<float>(32 * 1024);
    const auto b1E = L1b<float>(64 * 1024);
    const auto b1M = L1b<float>(128 * 1024);
    const auto a20 = L0a<float>(0);
    const auto a21 = L0a<float>(32 * 1024);
    const auto b2 = L0b<float>(0);
    const auto cE0 = L0c<float>(0);
    const auto cE1 = L0c<float>(32 * 1024);
    const auto cM0 = L0c<float>(64 * 1024);
    const auto cM1 = L0c<float>(96 * 1024);

    DataCopy(a10, laterMGm[0], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    DataCopy(a11, laterMGm[kRowsPerLane * 2 * kDim], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    DataCopy(b1E, earlierEGm, Nd2NzParams{1, kDim, kDim, 0, 2 * kDim, kDim, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(0);
    DataCopy(b1M, earlierMGm, Nd2NzParams{1, kDim, kDim, 0, 2 * kDim, kDim, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(1);

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadData(a20, a10, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(a21, a11, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(b2, b1E, LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    MmadParams matmul{kRowsPerLane, kDim, kDim, 0, false, true};
    matmul.disableGemv = true;
    Mmad(cE0, a20, b2, matmul);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(cE1, a21, b2, matmul);
    SetFlag<HardEvent::M_FIX>(1);
    SetFlag<HardEvent::M_MTE1>(0);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixUb;
    fixUb.nSize = kDim;
    fixUb.mSize = kRowsPerLane;
    fixUb.srcStride = kRowsPerLane;
    fixUb.dstStride = kDim;
    fixUb.params.ndNum = 1;
    fixUb.dualDstCtl = 0;

    WaitFlag<HardEvent::M_FIX>(0);
    fixUb.subBlockId = false;
    Fixpipe<float, float, KcpState::kFixRowMajorUb>(Ub<float>(0), cE0, fixUb);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput);

    WaitFlag<HardEvent::M_FIX>(1);
    fixUb.subBlockId = true;
    Fixpipe<float, float, KcpState::kFixRowMajorUb>(Ub<float>(0), cE1, fixUb);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput + 16);

    WaitFlag<HardEvent::MTE2_MTE1>(1);
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadData(b2, b1M, LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
    SetFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::MTE1_M>(1);

    Mmad(cM0, a20, b2, matmul);
    SetFlag<HardEvent::M_FIX>(2);
    Mmad(cM1, a21, b2, matmul);
    SetFlag<HardEvent::M_FIX>(3);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixGm;
    fixGm.nSize = kDim;
    fixGm.mSize = kRowsPerLane;
    fixGm.srcStride = kRowsPerLane;
    fixGm.dstStride = 2 * kDim;
    fixGm.params.ndNum = 1;

    WaitFlag<HardEvent::M_FIX>(2);
    Fixpipe<float, float, CFG_ROW_MAJOR>(dstMGm[0], cM0, fixGm);
    WaitFlag<HardEvent::M_FIX>(3);
    Fixpipe<float, float, CFG_ROW_MAJOR>(dstMGm[kRowsPerLane * 2 * kDim], cM1, fixGm);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductDone);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductDone + 16);
    PipeBarrier<PIPE_ALL>();
#else
    CrossCoreSetFlag<4, PIPE_MTE3>(kProductInput);
    constexpr uint32_t laneElems = kRowsPerLane * kDim;
    constexpr uint16_t blocks = kDim * sizeof(float) / 32;
    LocalTensor<float> prod(TPosition::VECCALC, 0, laneElems);
    LocalTensor<float> addE(TPosition::VECCALC, laneElems * sizeof(float), laneElems);
    GlobalTensor<float> eGm, dstGm;
    eGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(later));
    if (bypassLaterL2) {
        eGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
    if (bypassDstL2) {
        dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    const DataCopyParams loadE{static_cast<uint16_t>(kRowsPerLane), blocks, blocks, 0};
    const DataCopyParams storeE{static_cast<uint16_t>(kRowsPerLane), blocks, 0, blocks};
    DataCopy(addE, eGm[lane * kRowsPerLane * 2 * kDim], loadE);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    CrossCoreWaitFlag<4, PIPE_V>(kProductOutput);
    Add(prod, prod, addE, laneElems);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dstGm[lane * kRowsPerLane * 2 * kDim], prod, storeE);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductDone);
    PipeBarrier<PIPE_ALL>();
#endif
}

template<bool Cube = kIsCube>
__aicore__ inline void ComposeAffineSummaryUb(
    GM_ADDR earlier, GM_ADDR later, GM_ADDR dst, uint32_t lane,
    bool bypassLaterDstL2 = true)
{
    ComposeAffineSummary3StateUb<Cube>(earlier, later, dst, lane, true, bypassLaterDstL2, bypassLaterDstL2);
}

#if defined(__DAV_C310_CUBE__)
__aicore__ inline void PrefetchAffineSummaryL1(
    GM_ADDR earlierBase, GM_ADDR laterBase, uint32_t head, uint32_t bank, bool bypassLaterL2)
{
    using Arch35::L1b;
    const uint64_t off = uint64_t{head} * kSummary;
    const uint32_t l1Base = bank * (192U * 1024U);
    GlobalTensor<float> laterMGm, earlierEGm, earlierMGm;
    laterMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(laterBase + off + kDim * sizeof(float)));
    if (bypassLaterL2) {
        laterMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    earlierEGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(earlierBase + off));
    earlierEGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    earlierMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(earlierBase + off + kDim * sizeof(float)));
    earlierMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(L1b<float>(l1Base), laterMGm[0], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    DataCopy(L1b<float>(l1Base + 32U * 1024U), laterMGm[kRowsPerLane * 2 * kDim], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    DataCopy(L1b<float>(l1Base + 64U * 1024U), earlierEGm, Nd2NzParams{1, kDim, kDim, 0, 2 * kDim, kDim, 1, 0});
    DataCopy(L1b<float>(l1Base + 128U * 1024U), earlierMGm, Nd2NzParams{1, kDim, kDim, 0, 2 * kDim, kDim, 1, 0});
}
#endif

// Wave 28B orthogonal compose: Multi-head L1+UB double-buffered 128x256 affine summary compose.
// Uses 2 L1 banks (2x192 KiB = 384 KiB <= 512 KiB) and 2 UB banks (2x64 KiB = 128 KiB <= 248 KiB).
template<bool Cube = kIsCube>
__aicore__ __attribute__((noinline)) void ComposeAffineSummaryBatchUb(
    GM_ADDR earlierBase, GM_ADDR laterBase, GM_ADDR dstBase,
    uint32_t headStart, uint32_t headEnd, uint32_t headStride, [[maybe_unused]] uint32_t lane,
    bool bypassLaterDstL2 = true)
{
    if (headStart >= headEnd) {
        return;
    }
    const uint32_t count = (headEnd - 1U - headStart) / headStride + 1U;
    if (count == 1U) {
        const uint64_t off = uint64_t{headStart} * kSummary;
        ComposeAffineSummaryUb(earlierBase + off, laterBase + off, dstBase + off, lane, bypassLaterDstL2);
        return;
    }
#if defined(__DAV_C310_CUBE__)
    using Arch35::L0a;
    using Arch35::L0b;
    using Arch35::L0c;
    using Arch35::L1b;
    using Arch35::Ub;

    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput + 16);

    const auto a20 = L0a<float>(0);
    const auto a21 = L0a<float>(32 * 1024);
    const auto b2 = L0b<float>(0);
    const auto cE0 = L0c<float>(0);
    const auto cE1 = L0c<float>(32 * 1024);
    const auto cM0 = L0c<float>(64 * 1024);
    const auto cM1 = L0c<float>(96 * 1024);

    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);
    SetFlag<HardEvent::FIX_M>(2);
    SetFlag<HardEvent::FIX_M>(3);
    SetFlag<HardEvent::M_MTE1>(0);

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    PrefetchAffineSummaryL1(earlierBase, laterBase, headStart, 0U, bypassLaterDstL2);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    MmadParams matmul{kRowsPerLane, kDim, kDim, 0, false, true};
    matmul.disableGemv = true;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixUb;
    fixUb.nSize = kDim;
    fixUb.mSize = kRowsPerLane;
    fixUb.srcStride = kRowsPerLane;
    fixUb.dstStride = kDim;
    fixUb.params.ndNum = 1;
    fixUb.dualDstCtl = 0;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixGm;
    fixGm.nSize = kDim;
    fixGm.mSize = kRowsPerLane;
    fixGm.srcStride = kRowsPerLane;
    fixGm.dstStride = 2 * kDim;
    fixGm.params.ndNum = 1;

    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t b = i & 1U;
        const uint32_t nb = 1U - b;
        const uint32_t l1Base = b * (192U * 1024U);
        const uint32_t ubBase = b * (64U * 1024U);
        if (i + 1U < count) {
            WaitFlag<HardEvent::MTE1_MTE2>(nb);
            PrefetchAffineSummaryL1(earlierBase, laterBase, headStart + (i + 1U) * headStride, nb, bypassLaterDstL2);
            SetFlag<HardEvent::MTE2_MTE1>(nb);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(b);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadData(a20, L1b<float>(l1Base), LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
        LoadData(a21, L1b<float>(l1Base + 32U * 1024U), LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
        LoadData(b2, L1b<float>(l1Base + 64U * 1024U), LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(0);
        Mmad(cE0, a20, b2, matmul);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        Mmad(cE1, a21, b2, matmul);
        SetFlag<HardEvent::M_FIX>(1);
        SetFlag<HardEvent::M_MTE1>(1);

        if (i >= 2U) {
            CrossCoreWaitFlag<4, PIPE_FIX>(kProductInput);
            CrossCoreWaitFlag<4, PIPE_FIX>(kProductInput + 16);
        }
        WaitFlag<HardEvent::M_FIX>(0);
        fixUb.subBlockId = false;
        Fixpipe<float, float, KcpState::kFixRowMajorUb>(Ub<float>(ubBase), cE0, fixUb);
        SetFlag<HardEvent::FIX_M>(0);
        CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput);

        WaitFlag<HardEvent::M_FIX>(1);
        fixUb.subBlockId = true;
        Fixpipe<float, float, KcpState::kFixRowMajorUb>(Ub<float>(ubBase), cE1, fixUb);
        SetFlag<HardEvent::FIX_M>(1);
        CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput + 16);

        WaitFlag<HardEvent::M_MTE1>(1);
        LoadData(b2, L1b<float>(l1Base + 128U * 1024U), LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_MTE2>(b);
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(2);
        Mmad(cM0, a20, b2, matmul);
        SetFlag<HardEvent::M_FIX>(2);
        WaitFlag<HardEvent::FIX_M>(3);
        Mmad(cM1, a21, b2, matmul);
        SetFlag<HardEvent::M_FIX>(3);
        SetFlag<HardEvent::M_MTE1>(0);

        const uint32_t h = headStart + i * headStride;
        GlobalTensor<float> dstMGm;
        dstMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstBase + uint64_t{h} * kSummary + kDim * sizeof(float)));
        if (bypassLaterDstL2) {
            dstMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }

        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, CFG_ROW_MAJOR>(dstMGm[0], cM0, fixGm);
        SetFlag<HardEvent::FIX_M>(2);
        WaitFlag<HardEvent::M_FIX>(3);
        Fixpipe<float, float, CFG_ROW_MAJOR>(dstMGm[kRowsPerLane * 2 * kDim], cM1, fixGm);
        SetFlag<HardEvent::FIX_M>(3);
    }

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::FIX_M>(3);
    WaitFlag<HardEvent::M_MTE1>(0);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductDone);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductDone + 16);
    PipeBarrier<PIPE_ALL>();
#else
    CrossCoreSetFlag<4, PIPE_MTE3>(kProductInput);
    constexpr uint32_t laneElems = kRowsPerLane * kDim;
    constexpr uint16_t blocks = kDim * sizeof(float) / 32;
    const DataCopyParams loadE{static_cast<uint16_t>(kRowsPerLane), blocks, blocks, 0};
    const DataCopyParams storeE{static_cast<uint16_t>(kRowsPerLane), blocks, 0, blocks};

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);

    {
        GlobalTensor<float> eGm0;
        eGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(laterBase + uint64_t{headStart} * kSummary));
        if (bypassLaterDstL2) {
            eGm0.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(LocalTensor<float>(TPosition::VECCALC, laneElems * sizeof(float), laneElems),
                 eGm0[lane * kRowsPerLane * 2 * kDim], loadE);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t b = i & 1U;
        const uint32_t nb = 1U - b;
        const uint32_t ubBase = b * (64U * 1024U);
        if (i + 1U < count) {
            const uint32_t nh = headStart + (i + 1U) * headStride;
            GlobalTensor<float> eGmN;
            eGmN.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(laterBase + uint64_t{nh} * kSummary));
            if (bypassLaterDstL2) {
                eGmN.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            WaitFlag<HardEvent::V_MTE2>(nb);
            DataCopy(LocalTensor<float>(TPosition::VECCALC, nb * (64U * 1024U) + laneElems * sizeof(float), laneElems),
                     eGmN[lane * kRowsPerLane * 2 * kDim], loadE);
            SetFlag<HardEvent::MTE2_V>(nb);
        }
        LocalTensor<float> prod(TPosition::VECCALC, ubBase, laneElems);
        LocalTensor<float> addE(TPosition::VECCALC, ubBase + laneElems * sizeof(float), laneElems);
        WaitFlag<HardEvent::MTE2_V>(b);
        CrossCoreWaitFlag<4, PIPE_V>(kProductOutput);
        Add(prod, prod, addE, laneElems);
        SetFlag<HardEvent::V_MTE2>(b);
        SetFlag<HardEvent::V_MTE3>(b);
        WaitFlag<HardEvent::V_MTE3>(b);
        const uint32_t h = headStart + i * headStride;
        GlobalTensor<float> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstBase + uint64_t{h} * kSummary));
        if (bypassLaterDstL2) {
            dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        DataCopy(dstGm[lane * kRowsPerLane * 2 * kDim], prod, storeE);
        if (i + 2U < count) {
            CrossCoreSetFlag<4, PIPE_MTE3>(kProductInput);
        }
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductDone);
    PipeBarrier<PIPE_ALL>();
#endif
}

template <bool Compose>
__aicore__ inline void ApplyScanProduct(const GatherForward& p, [[maybe_unused]] uint32_t worker, uint32_t lane,
                                       uint32_t slot, uint32_t head)
{
    GM_ADDR earlier = p.Slot(slot, head);
    if constexpr (!Compose) {
        ApplyAffineToCompactStateUb(p.State(head), earlier, p.State(head), lane, kDim);
        return;
    }
    GM_ADDR later = p.Slot(p.window.signals, head);
    ComposeAffineSummaryUb(earlier, later, later, lane);
}

// Compose M_later @ E_earlier + E_later when earlier is compact E-only ([128, 128] FP32).
// Writes the compact E-only result into p.State(head) so Slot(sendSlot) is never overwritten in place.
__aicore__ inline void ApplyScanProductEOnlyCompose(const GatherForward& p, [[maybe_unused]] uint32_t worker,
                                                    uint32_t lane, uint32_t slot, uint32_t head)
{
    GM_ADDR earlier = p.Slot(slot) + uint64_t{head} * kState;
    GM_ADDR later = p.Slot(p.window.signals, head);
    ApplyAffineToCompactStateUb(earlier, later, p.State(head), lane, kDim);
}

// Compose full affine summary [M_later @ E_earlier + E_later | M_later @ M_earlier] -> dst.
// Safe when dst == earlier or dst == later because all inputs are loaded on-chip before any write.
__aicore__ inline void ComposeAffineSummary([[maybe_unused]] const GatherForward& p,
                                            [[maybe_unused]] uint32_t worker, uint32_t lane,
                                            GM_ADDR earlier, GM_ADDR later, GM_ADDR dst,
                                            [[maybe_unused]] GM_ADDR workerScratch = nullptr)
{
    ComposeAffineSummaryUb(earlier, later, dst, lane);
}

// Multi-Root 3-State single-GEMM E apply: dst.E = M(summary) @ stateIn + E(summary).
// Supports compact [128,128] or full-E [128,256] output and runtime D15 L2 bypass flags.
template<bool Cube = kIsCube>
__aicore__ __attribute__((noinline)) void ApplyAffine3StateUb(
    GM_ADDR stateIn, GM_ADDR summary, GM_ADDR stateOut, [[maybe_unused]] uint32_t lane,
    uint16_t rhsStride, bool outCompact, bool bypassIn, bool bypassSum, bool bypassOut)
{
#if defined(__DAV_C310_CUBE__)
    using Arch35::L0a;
    using Arch35::L0b;
    using Arch35::L0c;
    using Arch35::L1b;
    using Arch35::Ub;
    (void)outCompact;
    (void)bypassOut;

    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput + 16);

    GlobalTensor<float> lhsGm, rhsGm;
    lhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(summary + kDim * sizeof(float)));
    if (bypassSum) {
        lhsGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateIn));
    if (bypassIn) {
        rhsGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    const auto b1 = L1b<float>(0);
    const auto a10 = L1b<float>(64 * 1024);
    const auto a11 = L1b<float>(96 * 1024);
    const auto b2 = L0b<float>(0);
    const auto a20 = L0a<float>(0);
    const auto a21 = L0a<float>(32 * 1024);
    const auto c0 = L0c<float>(0);
    const auto c1 = L0c<float>(32 * 1024);

    DataCopy(b1, rhsGm, Nd2NzParams{1, kDim, kDim, 0, rhsStride, kDim, 1, 0});
    DataCopy(a10, lhsGm[0], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    DataCopy(a11, lhsGm[kRowsPerLane * 2 * kDim], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    LoadData(b2, b1, LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
    LoadData(a20, a10, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(a21, a11, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    MmadParams matmul{kRowsPerLane, kDim, kDim, 0, false, true};
    matmul.disableGemv = true;
    Mmad(c0, a20, b2, matmul);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(c1, a21, b2, matmul);
    SetFlag<HardEvent::M_FIX>(1);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fix;
    fix.nSize = kDim;
    fix.mSize = kRowsPerLane;
    fix.srcStride = kRowsPerLane;
    fix.dstStride = kDim;
    fix.params.ndNum = 1;
    fix.dualDstCtl = 0;

    WaitFlag<HardEvent::M_FIX>(0);
    fix.subBlockId = false;
    Fixpipe<float, float, KcpState::kFixRowMajorUb>(Ub<float>(0), c0, fix);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput);

    WaitFlag<HardEvent::M_FIX>(1);
    fix.subBlockId = true;
    Fixpipe<float, float, KcpState::kFixRowMajorUb>(Ub<float>(0), c1, fix);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductOutput + 16);
    PipeBarrier<PIPE_ALL>();
#else
    (void)rhsStride;
    (void)bypassIn;
    CrossCoreSetFlag<4, PIPE_MTE3>(kProductInput);
    constexpr uint32_t laneElems = kRowsPerLane * kDim;
    constexpr uint16_t blocks = kDim * sizeof(float) / 32;
    LocalTensor<float> prod(TPosition::VECCALC, 0, laneElems);
    LocalTensor<float> addE(TPosition::VECCALC, laneElems * sizeof(float), laneElems);
    GlobalTensor<float> eGm, dstGm;
    eGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(summary));
    if (bypassSum) {
        eGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateOut));
    if (bypassOut) {
        dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    const DataCopyParams loadE{static_cast<uint16_t>(kRowsPerLane), blocks, blocks, 0};
    DataCopy(addE, eGm[lane * kRowsPerLane * 2 * kDim], loadE);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    CrossCoreWaitFlag<4, PIPE_V>(kProductOutput);
    Add(prod, prod, addE, laneElems);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (outCompact) {
        DataCopy(dstGm[lane * laneElems], prod, laneElems);
    } else {
        const DataCopyParams storeE{static_cast<uint16_t>(kRowsPerLane), blocks, 0, blocks};
        DataCopy(dstGm[lane * kRowsPerLane * 2 * kDim], prod, storeE);
    }
    PipeBarrier<PIPE_ALL>();
#endif
}

// Multi-Root 3-State single-GEMM M compose: dst.M = M(later) @ M(earlier) (pure Cube, zero AIV UB).
template<bool Cube = kIsCube>
__aicore__ __attribute__((noinline)) void ComposeMOnly3StateUb(
    GM_ADDR earlier, GM_ADDR later, GM_ADDR dst,
    bool bypassEarlier, bool bypassLater, bool bypassDst)
{
#if defined(__DAV_C310_CUBE__)
    using Arch35::L0a;
    using Arch35::L0b;
    using Arch35::L0c;
    using Arch35::L1b;

    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductInput + 16);

    GlobalTensor<float> laterMGm, earlierMGm, dstMGm;
    laterMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(later + kDim * sizeof(float)));
    if (bypassLater) {
        laterMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    earlierMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(earlier + kDim * sizeof(float)));
    if (bypassEarlier) {
        earlierMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    dstMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst + kDim * sizeof(float)));
    if (bypassDst) {
        dstMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    const auto a10 = L1b<float>(0);
    const auto a11 = L1b<float>(32 * 1024);
    const auto b1M = L1b<float>(64 * 1024);
    const auto a20 = L0a<float>(0);
    const auto a21 = L0a<float>(32 * 1024);
    const auto b2 = L0b<float>(0);
    const auto cM0 = L0c<float>(0);
    const auto cM1 = L0c<float>(32 * 1024);

    DataCopy(a10, laterMGm[0], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    DataCopy(a11, laterMGm[kRowsPerLane * 2 * kDim], Nd2NzParams{1, kRowsPerLane, kDim, 0, 2 * kDim, kRowsPerLane, 1, 0});
    DataCopy(b1M, earlierMGm, Nd2NzParams{1, kDim, kDim, 0, 2 * kDim, kDim, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    LoadData(a20, a10, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(a21, a11, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(b2, b1M, LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    MmadParams matmul{kRowsPerLane, kDim, kDim, 0, false, true};
    matmul.disableGemv = true;
    Mmad(cM0, a20, b2, matmul);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(cM1, a21, b2, matmul);
    SetFlag<HardEvent::M_FIX>(1);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixGm;
    fixGm.nSize = kDim;
    fixGm.mSize = kRowsPerLane;
    fixGm.srcStride = kRowsPerLane;
    fixGm.dstStride = 2 * kDim;
    fixGm.params.ndNum = 1;

    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<float, float, CFG_ROW_MAJOR>(dstMGm[0], cM0, fixGm);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<float, float, CFG_ROW_MAJOR>(dstMGm[kRowsPerLane * 2 * kDim], cM1, fixGm);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductDone);
    CrossCoreSetFlag<4, PIPE_FIX>(kProductDone + 16);
    PipeBarrier<PIPE_ALL>();
#else
    (void)earlier; (void)later; (void)dst;
    (void)bypassEarlier; (void)bypassLater; (void)bypassDst;
    CrossCoreSetFlag<4, PIPE_MTE3>(kProductInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kProductDone);
    PipeBarrier<PIPE_ALL>();
#endif
}

// Apply affine summary [E | M] to compact stateIn [128, 128] -> stateOut = M @ stateIn + E.
__aicore__ inline void ApplyAffineToCompactState([[maybe_unused]] const GatherForward& p,
                                                 [[maybe_unused]] uint32_t worker, uint32_t lane,
                                                 GM_ADDR stateIn, GM_ADDR summary, GM_ADDR stateOut)
{
    ApplyAffineToCompactStateUb(stateIn, summary, stateOut, lane, kDim);
}

template<typename Policy, typename Save, typename Schedule>
class ForwardComputeArch35 {
    static constexpr bool SavedMultiRoot = Schedule::multiRoot && (Save::writeTrainingH0 || Save::writeChunkState);
    static constexpr bool AllowTraining = Save::writeTrainingH0;
    static constexpr bool AllowFullCache = Save::writeChunkState;
    static constexpr bool MergedRecompute = SavedMultiRoot && AllowTraining && !AllowFullCache;
    static constexpr bool FlatRecompute = Schedule::flat && AllowTraining && !AllowFullCache;
    static constexpr bool CachedRecompute = FlatRecompute || MergedRecompute;
    // Unified 23/23 V2.2 routing via single-source-of-truth op_kernel/v2_routing_policy.h:
    //   - 19 Cache3Zone/Rank0Ring keys (MR/FLAT INFER & RECOMPUTE, CP32 TwoWave Key 22 math==0);
    //   - 4 E||M BlockSummary64 keys (12, 15, 18, 21) on KcpCache32.
    static constexpr bool kV2StaticInfer = V2CompileTimeStaticInfer<Save, Schedule>();
    static constexpr uint32_t kV2PrepKey = V2PrepKeyForTraits<Policy, Schedule>(KcpV2::kPrepKeyFlex);
    static constexpr bool kV2WriteTrainAux = AllowTraining && !AllowFullCache;

    __aicore__ __attribute__((always_inline)) inline bool UseV2Rank0Ring(uint32_t waveHeads) const
    {
        if constexpr (kV2StaticInfer) {
            return V2DeviceAllowRank0Ring(p_.wavePlan, p_.segments, p_.firstSource == p_.rank, waveHeads, p_.workers);
        }
        return false;
    }

    __aicore__ __attribute__((always_inline)) inline void DispatchV2Prep(uint32_t headBegin, uint32_t headEnd, bool allowTailSplit, bool tailSlicesOnly)
    {
        if constexpr (kV2StaticInfer) {
            switch (p_.gateFlags & 3U) {
                case 0U: KcpV2::V2PrepStage<kIsCube, kV2PrepKey, false, false, kV2WriteTrainAux>(p_, workspace_, worker_, lane_, headBegin, headEnd, allowTailSplit, tailSlicesOnly); break;
                case 1U: KcpV2::V2PrepStage<kIsCube, kV2PrepKey, true,  false, kV2WriteTrainAux>(p_, workspace_, worker_, lane_, headBegin, headEnd, allowTailSplit, tailSlicesOnly); break;
                case 2U: KcpV2::V2PrepStage<kIsCube, kV2PrepKey, false, true,  kV2WriteTrainAux>(p_, workspace_, worker_, lane_, headBegin, headEnd, allowTailSplit, tailSlicesOnly); break;
                default: KcpV2::V2PrepStage<kIsCube, kV2PrepKey, true,  true,  kV2WriteTrainAux>(p_, workspace_, worker_, lane_, headBegin, headEnd, allowTailSplit, tailSlicesOnly); break;
            }
        }
    }

    __aicore__ __attribute__((always_inline)) inline void DispatchV2Rank0Ring(uint32_t sendSlot, uint32_t headBegin, uint32_t headEnd)
    {
        if constexpr (kV2StaticInfer) {
            GM_ADDR slotBase = p_.Slot(sendSlot);
            switch (p_.gateFlags & 3U) {
                case 0U: KcpV2::V2Rank0RingStage<kIsCube, kV2PrepKey, false, false, kV2WriteTrainAux>(p_, workspace_, slotBase, worker_, lane_, headBegin, headEnd); break;
                case 1U: KcpV2::V2Rank0RingStage<kIsCube, kV2PrepKey, true,  false, kV2WriteTrainAux>(p_, workspace_, slotBase, worker_, lane_, headBegin, headEnd); break;
                case 2U: KcpV2::V2Rank0RingStage<kIsCube, kV2PrepKey, false, true,  kV2WriteTrainAux>(p_, workspace_, slotBase, worker_, lane_, headBegin, headEnd); break;
                default: KcpV2::V2Rank0RingStage<kIsCube, kV2PrepKey, true,  true,  kV2WriteTrainAux>(p_, workspace_, slotBase, worker_, lane_, headBegin, headEnd); break;
            }
        }
    }

    // Centralized always_inline V2 dispatchers (compile-time folded to false when !kV2StaticInfer;
    // all KcpV2::V2*Stage<kIsCube> callees remain static __attribute__((noinline))).
    __aicore__ __attribute__((always_inline)) inline bool ComputeV2SameHeadMidpoint() const
    {
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t len0 = static_cast<uint32_t>(bounds[1] - bounds[0]);
        const uint32_t chunks = (len0 + 31U) / 32U;
        const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
        const uint32_t fullHeads = (pSplit > 1U) ? ((p_.heads / p_.workers) * p_.workers) : p_.heads;
        return (fullHeads > 0U) && (fullHeads <= p_.workers) &&
            KcpCache32::CanDualStreamSameHead(chunks, len0 / 32U);
    }

    __aicore__ __attribute__((always_inline)) inline bool TryV2Prep(uint32_t headBegin, uint32_t headEnd, bool allowTailSplit, bool tailSlicesOnly)
    {
        if constexpr (kV2StaticInfer) {
            if (UseV2Cache3Zone()) {
                DispatchV2Prep(headBegin, headEnd, allowTailSplit, tailSlicesOnly);
                return true;
            }
        }
        return false;
    }

    __aicore__ __attribute__((always_inline)) inline void DispatchV2Sum(GM_ADDR sendSlotBase, uint32_t headBegin, uint32_t headEnd,
                                    bool allowTailSplit, bool tailSlicesOnly, bool halfSubOnly, bool saveHalfMidpoint)
    {
        if constexpr (kV2StaticInfer) {
            KcpV2::V2SumStage<kIsCube>(p_, workspace_, sendSlotBase, worker_, lane_,
                              headBegin, headEnd, allowTailSplit, tailSlicesOnly, halfSubOnly, saveHalfMidpoint);
        }
    }

    __aicore__ __attribute__((always_inline)) inline void DispatchV2Fwd(bool initial, GM_ADDR outgoing, GM_ADDR initStateBase,
                                    uint32_t headBegin, uint32_t headEnd, bool allowTailSplit, bool tailSlicesOnly,
                                    bool midpointValid, uint32_t explicitSplitP, uint32_t halfSummaryBaseSlot)
    {
        if constexpr (kV2StaticInfer) {
            KcpV2::V2FwdStage<kIsCube>(p_, workspace_, worker_, lane_, initial, outgoing, initStateBase,
                              headBegin, headEnd, allowTailSplit, tailSlicesOnly, midpointValid, explicitSplitP, halfSummaryBaseSlot);
        }
    }

    __aicore__ __attribute__((always_inline)) inline bool TryV2Sum(GM_ADDR sendSlotBase, uint32_t headBegin, uint32_t headEnd,
                                    bool allowTailSplit, bool tailSlicesOnly, bool halfSubOnly, bool saveHalfMidpoint)
    {
        if constexpr (kV2StaticInfer) {
            if (UseV2Cache3Zone()) {
                DispatchV2Sum(sendSlotBase, headBegin, headEnd, allowTailSplit, tailSlicesOnly, halfSubOnly, saveHalfMidpoint);
                return true;
            }
        }
        return false;
    }

    __aicore__ __attribute__((always_inline)) inline bool TryV2SumAutoMidpoint(GM_ADDR sendSlotBase)
    {
        if constexpr (kV2StaticInfer) {
            if (UseV2Cache3Zone()) {
                DispatchV2Sum(sendSlotBase, 0U, p_.heads, true, false, false, ComputeV2SameHeadMidpoint());
                return true;
            }
        }
        return false;
    }

    __aicore__ __attribute__((always_inline)) inline bool TryV2Fwd(uint32_t segment, bool initial, GM_ADDR outgoing, GM_ADDR initStateBase,
                                    uint32_t headBegin, uint32_t headEnd, bool allowTailSplit, bool tailSlicesOnly,
                                    bool midpointValid, uint32_t explicitSplitP, uint32_t halfSummaryBaseSlot)
    {
        if constexpr (kV2StaticInfer) {
            if (segment == 0U && UseV2Cache3Zone()) {
                DispatchV2Fwd(initial, outgoing, initStateBase, headBegin, headEnd, allowTailSplit, tailSlicesOnly,
                              midpointValid, explicitSplitP, halfSummaryBaseSlot);
                return true;
            }
        }
        return false;
    }

    __aicore__ __attribute__((always_inline)) inline bool TryV2FwdFullOnly(uint32_t segment, bool initial, GM_ADDR outgoing, GM_ADDR initStateBase)
    {
        if constexpr (kV2StaticInfer) {
            if (segment == 0U && UseV2Cache3Zone()) {
                const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
                DispatchV2Fwd(initial, outgoing, initStateBase, 0U, hBase, false, false, false, 0U, 0U);
                return true;
            }
        }
        return false;
    }

    __aicore__ __attribute__((always_inline)) inline bool TryV2FwdAutoMidpoint(uint32_t segment, bool initial, GM_ADDR outgoing, GM_ADDR initStateBase)
    {
        if constexpr (kV2StaticInfer) {
            if (segment == 0U && UseV2Cache3Zone()) {
                DispatchV2Fwd(initial, outgoing, initStateBase, 0U, p_.heads, true, false,
                              initial && ComputeV2SameHeadMidpoint(), 0U, 0U);
                return true;
            }
        }
        return false;
    }

    __aicore__ __attribute__((always_inline)) inline bool TryV2Rank0Ring(uint32_t sendSlot, uint32_t headBegin, uint32_t headEnd, uint32_t segment = 0U)
    {
        if constexpr (kV2StaticInfer) {
            const uint32_t effEnd = (headEnd != 0U) ? headEnd : p_.heads;
            const uint32_t waveHeads = (effEnd > headBegin) ? (effEnd - headBegin) : 0U;
            if (segment == 0U && UseV2Rank0Ring(waveHeads)) {
                DispatchV2Rank0Ring(sendSlot, headBegin, effEnd);
                return true;
            }
        }
        return false;
    }

    __aicore__ __attribute__((always_inline)) inline bool TryV2ForwardZeroTailCache3Zone(uint32_t sendSlot)
    {
        if constexpr (kV2StaticInfer) {
            if (UseV2Cache3Zone()) {
                DispatchV2Prep(0U, p_.heads, true, false);
                const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
                const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
                if (KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks) > 1U) {
                    DispatchV2Sum(nullptr, 0U, p_.heads, true, true, false, false);
                }
                DispatchV2Fwd(false, p_.Slot(sendSlot), nullptr, 0U, p_.heads, true, false, false, 0U, 0U);
                return true;
            }
        }
        return false;
    }

public:
    static constexpr bool kPrepareReceiver = false;
    static constexpr bool kSavedMultiRoot = SavedMultiRoot;
    static constexpr bool kMergedRecompute = MergedRecompute;
    static constexpr bool kFlatRecompute = FlatRecompute;
    static constexpr bool kAllowMidpoint = !SavedMultiRoot || MergedRecompute;

    __aicore__ __attribute__((always_inline)) inline bool UseV2Cache3Zone() const
    {
        if constexpr (kV2StaticInfer) {
            return V2DeviceAllowCache3Zone(p_.wavePlan, p_.segments, p_.prepareCacheChunks, Schedule::multiRoot, p_.firstSource < p_.rank);
        }
        return false;
    }


    // Keys 13 and 14. Segment 0 fits in the rolling head cache and has at least one
    // 64-token pair (unlocking Packed segments > 1 seg0 as well as non-64-aligned lengths);
    // externally seeded roots retain the ordinary saved MR path.
    __aicore__ inline bool CanMergeRecompute(uint32_t headBegin, uint32_t headEnd) const
    {
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t seg0Len = static_cast<uint32_t>(bounds[1] - bounds[0]);
        const uint32_t width = (headEnd != 0U ? headEnd : p_.heads) - headBegin;
        const uint32_t chunks = (seg0Len + 31U) / 32U;
        return (!p_.hasInitialState || p_.rank != p_.firstSource) &&
            seg0Len >= 64U && p_.prepareCacheChunks >= chunks &&
            width > 0U && p_.CacheHeads() >= width;
    }

    __aicore__ inline ForwardComputeArch35(const GatherForward& p, GM_ADDR workspace, uint32_t worker, uint32_t lane)
        : p_(p), workspace_(workspace), worker_(worker), lane_(lane)
    {}

    __aicore__ inline void Summary(uint32_t sendSlot)
    {
        KCP_TRACE_COMPUTE(p_, kStageSum);
        RunSummaryImpl<false, false>(sendSlot, p_.segments - 1);
    }

    __aicore__ inline void SummaryCached(uint32_t sendSlot)
    {
        PrepareCacheOnly();
        KCP_TRACE_COMPUTE(p_, kStageSum);
        if (TryV2SumAutoMidpoint(p_.Slot(sendSlot))) return;
        GM_ADDR scratch = KcpCache32::SummaryScratchAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, worker_);
        if constexpr (AllowTraining && AllowFullCache) {
            if (p_.caches.h0 != nullptr) {
                KcpV2::V2Sum64EmStage<kIsCube>(p_, workspace_, p_.Slot(sendSlot), worker_, lane_);
                return;
            }
        }
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t len0 = static_cast<uint32_t>(bounds[1] - bounds[0]);
        const uint32_t chunks = (len0 + 31U) / 32U;
        const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
        const bool saveMid = (pSplit == 1U) && (p_.heads <= p_.workers) &&
            KcpCache32::CanDualStreamSameHead(chunks, len0 / 32U);
        KcpBlockSummary128::Run<kIsCube, false>(p_, workspace_, p_.Slot(sendSlot), scratch, worker_, lane_,
                                                false, 0U, 0U, saveMid);
        if (pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            SyncAll<true>();
#endif
            const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
            const uint32_t tailHeads = p_.heads - hBase;
            const uint32_t tailIdx = worker_ / pSplit;
            const uint32_t subId = worker_ % pSplit;
            if (subId == 0U && tailIdx < tailHeads) {
                const uint32_t head = hBase + tailIdx;
                GM_ADDR dst = p_.Slot(sendSlot, head);
                GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit);
                for (uint32_t s = 1U; s < pSplit; ++s) {
                    GM_ADDR earlier = (s == 1U) ? sub0 : dst;
                    GM_ADDR later = KcpCache32::TailSubSummaryAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit + s);
                    ComposeAffineSummary(p_, worker_, lane_, earlier, later, dst, scratch);
                }
            }
        }
    }

    __aicore__ inline void PrepareCacheOnly()
    {
        KCP_TRACE_COMPUTE(p_, kStagePrep);
        if (TryV2Prep(0U, p_.heads, true, false)) return;
        if constexpr (AllowTraining && AllowFullCache) {
            if (p_.caches.h0 != nullptr) {
                RunSummaryImpl<true, true, false, false>(0, 0);
                const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
                const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
                if (KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks) > 1U) {
#if defined(__DAV_C310_VEC__)
                    SyncAll<true>();
#endif
                }
                return;
            }
        }
        // Wave 9: Fused in-L1/UB PreMergeBlock64 inside KcpSummary32::CacheOnly (zero GM round-trip!).
        RunSummaryImpl<true, true, false, true>(0, 0);
    }

    __aicore__ inline void PrepareCacheWave(uint32_t headBegin, uint32_t headEnd)
    {
        KCP_TRACE_COMPUTE(p_, kStagePrep);
        if (TryV2Prep(headBegin, headEnd, false, false)) return;
        if constexpr (MergedRecompute) {
            if (CanMergeRecompute(headBegin, headEnd)) {
                // Merge adjacent chunks while retaining unscaled training auxiliaries.
                RunSummaryImpl<true, true, false, true, false>(0, 0, headBegin, headEnd);
                return;
            }
        }
        if constexpr (SavedMultiRoot || (Schedule::flat && AllowFullCache && !AllowTraining)) {
            // Saved MR and Flat inference with h: raw 32-token unmerged CacheOnly with unsplit head ownership (allowTailSplit=false).
            RunSummaryImpl<true, true, false, false, false>(0, 0, headBegin, headEnd);
            return;
        }
        if constexpr (AllowTraining && AllowFullCache) {
            if (p_.caches.h != nullptr) {
                RunSummaryImpl<true, true, false, false>(0, 0, headBegin, headEnd);
                return;
            }
        }
        RunSummaryImpl<true, true, false, true>(0, 0, headBegin, headEnd);
    }

    __aicore__ inline void SummaryWave(uint32_t sendSlot, uint32_t headBegin, uint32_t headEnd)
    {
        KCP_TRACE_COMPUTE(p_, kStageSum);
        if constexpr (SavedMultiRoot) {
            RunSummaryImpl<false, false, false, false, false>(sendSlot, 0U, headBegin, headEnd);
            return;
        }
        RunSummaryImpl<false, false, false, false>(sendSlot, 0U, headBegin, headEnd);
    }

    __aicore__ inline void RunSegmentWave(uint32_t segment, bool initial, uint32_t headBegin, uint32_t headEnd)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if constexpr (AllowTraining) {
            if (p_.caches.h0 != nullptr) {
                GatherRunSegment<Policy, true, AllowFullCache>(
                    p_, worker_, lane_, segment, initial, false, nullptr, false, headEnd, headBegin);
                return;
            }
        }
        GatherRunSegment<Policy, false, AllowFullCache>(p_, worker_, lane_, segment, initial, false, nullptr, false, headEnd, headBegin);
    }

    __aicore__ inline void BlockSummaryWave(uint32_t sendSlot, uint32_t headBegin, uint32_t headEnd,
                                            bool saveHalfMidpoint = false)
    {
        KCP_TRACE_COMPUTE(p_, kStageSum);
        if (TryV2Sum(p_.Slot(sendSlot), headBegin, headEnd, false, false, false, saveHalfMidpoint)) return;
        GM_ADDR scratch = KcpCache32::SummaryScratchAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, worker_);
        if constexpr (MergedRecompute) {
            if (CanMergeRecompute(headBegin, headEnd)) {
                KcpBlockSummary128::Run<kIsCube, false>(
                    p_, workspace_, p_.Slot(sendSlot), scratch, worker_, lane_, false, headBegin, headEnd, saveHalfMidpoint);
                return;
            }
        }
        if constexpr (SavedMultiRoot) {
            KcpV2::V2Sum64EmStage<kIsCube>(
                p_, workspace_, p_.Slot(sendSlot), worker_, lane_, headBegin, headEnd);
            return;
        }
        KcpBlockSummary128::Run<kIsCube, false>(
            p_, workspace_, p_.Slot(sendSlot), scratch, worker_, lane_, false, headBegin, headEnd, saveHalfMidpoint);
    }

    __aicore__ inline void BlockSummaryTail(uint32_t sendSlot)
    {
        KCP_TRACE_COMPUTE(p_, kStageSum);
        if (TryV2Sum(p_.Slot(sendSlot), 0U, p_.heads, true, true, false, false)) return;
        GM_ADDR scratch = KcpCache32::SummaryScratchAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, worker_);
        PrepareTailSummaries();
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
        const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
        if (pSplit > 1U) {
#if defined(__DAV_C310_VEC__)
            SyncAll<true>();
#endif
            const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
            const uint32_t tailHeads = p_.heads - hBase;
            const uint32_t tailIdx = worker_ / pSplit;
            const uint32_t subId = worker_ % pSplit;
            if (subId == 0U && tailIdx < tailHeads) {
                const uint32_t head = hBase + tailIdx;
                GM_ADDR dst = p_.Slot(sendSlot, head);
                GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit);
                for (uint32_t s = 1U; s < pSplit; ++s) {
                    GM_ADDR earlier = (s == 1U) ? sub0 : dst;
                    GM_ADDR later = KcpCache32::TailSubSummaryAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit + s);
                    ComposeAffineSummary(p_, worker_, lane_, earlier, later, dst, scratch);
                }
            }
        }
    }

    __aicore__ inline void PrepareHalfSubSummaries(uint32_t waveHeadBegin, uint32_t waveHeadEnd = 0U)
    {
        KCP_TRACE_COMPUTE(p_, kStageSum);
        if (TryV2Sum(nullptr, waveHeadBegin, waveHeadEnd, false, false, true, false)) return;
        GM_ADDR scratch = KcpCache32::SummaryScratchAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, worker_);
        KcpBlockSummary128::Run<kIsCube, false>(
            p_, workspace_, nullptr, scratch, worker_, lane_, true, waveHeadBegin, waveHeadEnd);
    }

    __aicore__ inline void RunCachedHalfWave(uint32_t segment, bool initial,
                                             uint32_t headBegin, uint32_t headEnd,
                                             uint32_t summaryBaseSlot,
                                             GM_ADDR outgoing = nullptr, GM_ADDR initStateBase = nullptr)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if (TryV2Fwd(segment, initial, outgoing, initStateBase, headBegin, headEnd, false, false, false, 2U, summaryBaseSlot)) return;
        constexpr uint32_t pSplit = 2U;
        const uint32_t tailHeads = headEnd - headBegin;
        const uint32_t tailIdx = worker_ / pSplit;
        const uint32_t subId = worker_ % pSplit;
        if (subId == 0U && tailIdx < tailHeads) {
            const uint32_t head = headBegin + tailIdx;
            GM_ADDR h0Src = initStateBase != nullptr
                ? (initStateBase + static_cast<uint64_t>(head) * kState)
                : p_.State(head);
            GM_ADDR init0 = KcpCache32::TailSubInitStateAddr(
                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit);
            GM_ADDR init1 = KcpCache32::TailSubInitStateAddr(
                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + 1U);
            GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(
                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, summaryBaseSlot + tailIdx);
#if defined(__DAV_C310_VEC__)
            MovePrefixRows<true>(init0, h0Src, lane_, kDim, kDim);
#endif
            ApplyAffineToCompactState(p_, worker_, lane_, init0, sub0, init1);
        }
#if defined(__DAV_C310_VEC__)
        SyncAll<true>();
#endif
        KcpCachedForward::Run<kIsCube, false, true>(
            p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase,
            headBegin, headEnd, pSplit);
    }

    __aicore__ inline void PrepareCacheTailOnlyNoSummary()
    {
        KCP_TRACE_COMPUTE(p_, kStagePrep);
        if (TryV2Prep(0U, p_.heads, true, true)) return;
        RunSummaryImpl<true, true, true, true>(0, 0);
    }

    __aicore__ inline void PrepareCacheTailWave()
    {
        if constexpr (kV2StaticInfer) {
            if (UseV2Cache3Zone()) {
                {
                    KCP_TRACE_COMPUTE(p_, kStagePrep);
                    DispatchV2Prep(0U, p_.heads, true, true);
                }
                PrepareTailSummaries();
                return;
            }
        }
        {
            KCP_TRACE_COMPUTE(p_, kStagePrep);
            RunSummaryImpl<true, true, true, true>(0, 0);
        }
        PrepareTailSummaries();
    }

    __aicore__ inline void RunCachedWave(uint32_t segment, bool initial,
                                         uint32_t headBegin, uint32_t headEnd,
                                         GM_ADDR outgoing = nullptr, GM_ADDR initStateBase = nullptr,
                                         bool midpointValid = false)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if (TryV2Fwd(segment, initial, outgoing, initStateBase, headBegin, headEnd, false, false, midpointValid, 0U, 0U)) return;
        if constexpr (MergedRecompute) {
            if (segment == 0U && CanMergeRecompute(headBegin, headEnd)) {
                const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
                const uint32_t segLen = static_cast<uint32_t>(bounds[1] - bounds[0]);
                const uint32_t chunks = (segLen + 31U) / 32U;
                const uint32_t waveHeads = ((headEnd != 0U) ? headEnd : p_.heads) - headBegin;
                if (waveHeads >= 2U * p_.workers && (waveHeads % (2U * p_.workers) == 0U) && (segLen % 64U == 0U)) {
                    KcpCachedForward::RunDualStreamDualHead<kIsCube, true>(
                        p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, headBegin, headEnd);
                    return;
                }
                if (midpointValid && initial && waveHeads > 0U && waveHeads <= p_.workers &&
                    KcpCache32::CanDualStreamSameHead(chunks, segLen / 32U)) {
                    uint32_t hc0 = 0U, hc1 = 0U;
                    KcpCache32::TailSplitChunkRange(chunks, 2U, 0U, hc0, hc1);
                    const uint32_t pairEnd = (segLen / 32U) & ~1U;
                    if (hc1 > 0U && hc1 <= pairEnd && (hc1 % 4U) == 0U) {
                        if (worker_ < waveHeads) {
                            const uint32_t head = headBegin + worker_;
                            GM_ADDR h0Src = initStateBase != nullptr
                                ? (initStateBase + static_cast<uint64_t>(head) * kState)
                                : p_.State(head);
                            GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(
                                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, worker_);
                            GM_ADDR init1 = KcpCache32::TailSubInitStateAddr(
                                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, worker_);
                            ApplyAffineToCompactState(p_, worker_, lane_, h0Src, sub0, init1);
                        }
                        KcpCachedForward::RunDualStreamSameHead<kIsCube, true>(
                            p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, headBegin, headEnd);
                        return;
                    }
                }
                // Merged 64-token single-stream fallback (e.g. T < 256 or workers < waveHeads < 2*workers);
                // SaveFullCache=false natively consumes merged pairs and saves p_.caches.h0 (cached_forward.h:1515-1545).
                KcpCachedForward::Run<kIsCube, false, false, false>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, headBegin, headEnd);
                return;
            }
        }
        if constexpr (SavedMultiRoot || (Schedule::flat && AllowFullCache && !AllowTraining)) {
            KcpCachedForward::Run<kIsCube, false, false, true>(
                p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, headBegin, headEnd);
            return;
        }
        if constexpr (AllowTraining && AllowFullCache) {
            if (p_.caches.h != nullptr) {
                KcpCachedForward::Run<kIsCube, false, false, true>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, headBegin, headEnd);
                return;
            }
        }
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t segLen = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
        const uint32_t chunks = (segLen + 31U) / 32U;
        const uint32_t waveHeads = (headEnd > headBegin) ? (headEnd - headBegin) : 0U;
        // Wave 31-A: Range-width DualHead dispatch (e.g. T=8K H=128 64+64 and H=96 64+32 batch 0).
        if (segment == 0U && p_.segments == 1U && p_.caches.h0 == nullptr &&
            waveHeads >= 2U * p_.workers && (waveHeads % (2U * p_.workers) == 0U) &&
            (segLen % 64U == 0U) && chunks >= 2U &&
            (p_.CacheHeads() >= 2U * p_.workers)) {
            KcpCachedForward::RunDualStreamDualHead<kIsCube>(
                p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, headBegin, headEnd);
            return;
        }
        // Wave 31-A: Range-aware SameHead dispatch reusing existing 14 MiB midpoint scratch (0 extra WS).
        // Strictly gated on midpointValid (false on tail rank when BlockSummaryWave was skipped!).
        if (midpointValid && segment == 0U && p_.segments == 1U && p_.caches.h0 == nullptr &&
            initial && waveHeads > 0U && waveHeads <= p_.workers &&
            KcpCache32::CanDualStreamSameHead(chunks, segLen / 32U)) {
            uint32_t hc0 = 0U, hc1 = 0U;
            KcpCache32::TailSplitChunkRange(chunks, 2U, 0U, hc0, hc1);
            const uint32_t pairEnd = (segLen / 32U) & ~1U;
            if (hc1 > 0U && hc1 <= pairEnd && (hc1 % 4U) == 0U) {
                if (worker_ < waveHeads) {
                    const uint32_t head = headBegin + worker_;
                    GM_ADDR h0Src = initStateBase != nullptr
                        ? (initStateBase + static_cast<uint64_t>(head) * kState)
                        : p_.State(head);
                    GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(
                        workspace_, p_.CacheHeads(), p_.prepareCacheChunks, worker_);
                    GM_ADDR init1 = KcpCache32::TailSubInitStateAddr(
                        workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, worker_);
                    ApplyAffineToCompactState(p_, worker_, lane_, h0Src, sub0, init1);
                }
                KcpCachedForward::RunDualStreamSameHead<kIsCube>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, headBegin, headEnd);
                return;
            }
        }
        KcpCachedForward::Run<kIsCube, false, false>(
            p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, headBegin, headEnd);
    }

    __aicore__ inline void PrepareTailSummaries()
    {
        KCP_TRACE_COMPUTE(p_, kStageSum);
        if (TryV2Sum(nullptr, 0U, p_.heads, true, true, false, false)) return;
        if constexpr (AllowTraining && AllowFullCache) {
            if (p_.caches.h != nullptr) {
                return;
            }
        }
        GM_ADDR scratch = KcpCache32::SummaryScratchAddr(workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, worker_);
        KcpBlockSummary128::Run<kIsCube, true>(p_, workspace_, nullptr, scratch, worker_, lane_);
    }

    __aicore__ inline void RunCachedFull(uint32_t segment, bool initial,
                                         GM_ADDR outgoing = nullptr, GM_ADDR initStateBase = nullptr)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if (TryV2FwdFullOnly(segment, initial, outgoing, initStateBase)) return;
        KcpCachedForward::Run<kIsCube, true, false>(
            p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase);
    }

    __aicore__ inline void RunCachedTail(uint32_t segment, bool initial,
                                         GM_ADDR outgoing = nullptr, GM_ADDR initStateBase = nullptr)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if (TryV2Fwd(segment, initial, outgoing, initStateBase, 0U, p_.heads, true, true, false, 0U, 0U)) return;
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t chunks = (static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]) + 31U) / 32U;
        const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
        const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
        const uint32_t tailHeads = p_.heads - hBase;
        const uint32_t tailIdx = worker_ / pSplit;
        const uint32_t subId = worker_ % pSplit;
        if (subId == 0U && tailIdx < tailHeads) {
            const uint32_t head = hBase + tailIdx;
            GM_ADDR h0Src = initStateBase != nullptr
                ? (initStateBase + static_cast<uint64_t>(head) * kState)
                : p_.State(head);
            GM_ADDR init0 = KcpCache32::TailSubInitStateAddr(
                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit);
#if defined(__DAV_C310_VEC__)
            MovePrefixRows<true>(init0, h0Src, lane_, kDim, kDim);
#endif
            for (uint32_t s = 0U; s + 1U < pSplit; ++s) {
                GM_ADDR stIn = KcpCache32::TailSubInitStateAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s);
                GM_ADDR subSum = KcpCache32::TailSubSummaryAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit + s);
                GM_ADDR stOut = KcpCache32::TailSubInitStateAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s + 1U);
                ApplyAffineToCompactState(p_, worker_, lane_, stIn, subSum, stOut);
            }
        }
#if defined(__DAV_C310_VEC__)
        SyncAll<true>();
#endif
        KcpCachedForward::Run<kIsCube, false, true>(
            p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase);
    }

    __aicore__ inline void RunCachedSegment(uint32_t segment, bool initial,
                                            GM_ADDR outgoing = nullptr, GM_ADDR initStateBase = nullptr,
                                            bool allowFullUbSkip = false)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if (TryV2FwdAutoMidpoint(segment, initial, outgoing, initStateBase)) return;
        if constexpr (AllowTraining && AllowFullCache) {
            if (p_.caches.h0 != nullptr) {
                KcpCachedForward::Run<kIsCube, false, false, true>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase);
                return;
            }
        }
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t segLen = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
        const uint32_t chunks = (segLen + 31U) / 32U;
        const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
        const bool allowDual = (p_.caches.h0 == nullptr) ||
            (CachedRecompute && p_.caches.h0 != nullptr && (!p_.hasInitialState || p_.rank != p_.firstSource));
        if (pSplit <= 1U && segment == 0U && p_.segments == 1U && allowDual && p_.heads <= p_.workers &&
            KcpCache32::CanDualStreamSameHead(chunks, segLen / 32U) && initial) {
            if (worker_ < p_.heads) {
                GM_ADDR h0Src = initStateBase != nullptr
                    ? (initStateBase + static_cast<uint64_t>(worker_) * kState)
                    : p_.State(worker_);
                GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, worker_);
                GM_ADDR init1 = KcpCache32::TailSubInitStateAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, worker_);
                ApplyAffineToCompactState(p_, worker_, lane_, h0Src, sub0, init1);
            }
            if constexpr (CachedRecompute) {
                KcpCachedForward::RunDualStreamSameHead<kIsCube, true>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase);
            } else {
                KcpCachedForward::RunDualStreamSameHead<kIsCube, false>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase);
            }
            return;
        }
        if (pSplit <= 1U && segment == 0U && p_.segments == 1U && allowDual &&
            p_.heads >= 2U * p_.workers && (p_.heads % (2U * p_.workers) == 0U) &&
            (segLen % 64U == 0U) && chunks >= 2U &&
            (p_.CacheHeads() == 0U || p_.CacheHeads() >= p_.heads)) {
            if constexpr (CachedRecompute) {
                KcpCachedForward::RunDualStreamDualHead<kIsCube, true>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, 0U, p_.heads);
            } else {
                KcpCachedForward::RunDualStreamDualHead<kIsCube, false>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, 0U, p_.heads);
            }
            return;
        }
        // W34-A+: both halves must contain whole Block64 pairs. The first three
        // strided heads share two streams, leaving an even number of full heads.
        if (pSplit == 1U && segment == 0U && p_.segments == 1U && p_.caches.h0 == nullptr &&
            p_.caches.h == nullptr && p_.caches.chunks == 0U &&
            p_.heads >= 3U * p_.workers && p_.heads % (2U * p_.workers) == p_.workers &&
            segLen % 128U == 0U && chunks >= 4U &&
            p_.prepareCacheChunks >= chunks && p_.CacheHeads() >= p_.heads) {
            KcpCachedForward::RunDualStreamThreeHead<kIsCube>(
                p_, workspace_, worker_, lane_, initial, outgoing, initStateBase);
            if (p_.heads > 3U * p_.workers) {
                KcpCachedForward::RunDualStreamDualHead<kIsCube>(
                    p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase, 3U * p_.workers, p_.heads);
            }
            return;
        }
        if (pSplit <= 1U || segment != 0U || !initial) {
            KcpCachedForward::Run<kIsCube, false, false>(p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase);
            return;
        }
        // Tail wave FIRST when hybridDirectUb (outgoing != nullptr && hBase == p_.workers),
        // so that Full wave runs SECOND and leaves H2[0..p_.workers-1] live in kHUb [0..32 KiB)!
        const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
        const uint32_t tailHeads = p_.heads - hBase;
        const bool keepFullInUb = (outgoing != nullptr) && (p_.caches.h0 == nullptr) && (hBase == p_.workers);
        if (hBase > 0U && !keepFullInUb) {
            KcpCachedForward::Run<kIsCube, true, false>(p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase);
        }
        // Tail wave: leaders propagate H0 across pSplit sub-summaries, then all pSplit * tailHeads workers run in parallel.
        const uint32_t tailIdx = worker_ / pSplit;
        const uint32_t subId = worker_ % pSplit;
        if (subId == 0U && tailIdx < tailHeads) {
            const uint32_t head = hBase + tailIdx;
            GM_ADDR h0Src = initStateBase != nullptr
                ? (initStateBase + static_cast<uint64_t>(head) * kState)
                : p_.State(head);
            GM_ADDR init0 = KcpCache32::TailSubInitStateAddr(
                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit);
#if defined(__DAV_C310_VEC__)
            MovePrefixRows<true>(init0, h0Src, lane_, kDim, kDim);
#endif
            for (uint32_t s = 0U; s + 1U < pSplit; ++s) {
                GM_ADDR stIn = KcpCache32::TailSubInitStateAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s);
                GM_ADDR subSum = KcpCache32::TailSubSummaryAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit + s);
                GM_ADDR stOut = KcpCache32::TailSubInitStateAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s + 1U);
                ApplyAffineToCompactState(p_, worker_, lane_, stIn, subSum, stOut);
            }
        }
#if defined(__DAV_C310_VEC__)
        SyncAll<true>();
#endif
        KcpCachedForward::Run<kIsCube, false, true>(p_, workspace_, worker_, lane_, segment, initial, outgoing, initStateBase);
        if (keepFullInUb) {
            // Only skip GM write when caller verified directUbMte; RDMA fallback must materialize full wave to outgoing!
            KcpCachedForward::Run<kIsCube, true, false>(
                p_, workspace_, worker_, lane_, segment, initial, allowFullUbSkip ? nullptr : outgoing, initStateBase);
        }
    }

#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
    __aicore__ inline void ForwardZeroTailWave(uint32_t sendSlot, uint32_t headBegin, uint32_t headEnd, uint32_t segment = 0U)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if (TryV2Rank0Ring(sendSlot, headBegin, headEnd, segment)) return;
        if constexpr (MergedRecompute) {
            const uint32_t waveHeads = ((headEnd != 0U) ? headEnd : p_.heads) - headBegin;
            if (p_.segments == 1U && segment == 0U && !p_.hasInitialState &&
                waveHeads >= 2U * p_.workers && (waveHeads % (2U * p_.workers) == 0U) &&
                (p_.tokens % 64U == 0U) &&
                CanMergeRecompute(headBegin, headEnd)) {
                RunSummaryImpl<true, true, false, true, false>(0, 0, headBegin, headEnd);
                KcpCachedForward::RunDualStreamDualHead<kIsCube, true>(
                    p_, workspace_, worker_, lane_, 0U, false, p_.Slot(sendSlot), nullptr, headBegin, headEnd);
                return;
            }
        }
        if constexpr (Save::writeChunkState) {
            const uint32_t waveHeads = (headEnd != 0U ? headEnd : p_.heads) - headBegin;
            if (p_.caches.h != nullptr && !p_.hasInitialState &&
                p_.prepareCacheChunks != 0U && segment == 0U &&
                p_.CacheHeads() >= waveHeads) {
                // Match the cached wave consumer's unsplit head ownership.
                RunSummaryImpl<true, true, false, false, false>(0, 0, headBegin, headEnd);
                KcpCachedForward::Run<kIsCube, false, false, true>(
                    p_, workspace_, worker_, lane_, 0, false, p_.Slot(sendSlot), nullptr, headBegin, headEnd);
                return;
            }
        }
        if constexpr (AllowTraining) {
            if (p_.caches.h0 != nullptr) {
                GatherRunSegment<Policy, true, AllowFullCache>(
                    p_, worker_, lane_, segment, false, false, p_.Slot(sendSlot), true, headEnd, headBegin);
                return;
            }
        }
        if constexpr (!kIsCube && Schedule::flat && Policy::isStatic && !AllowTraining && !AllowFullCache) {
            if (p_.gateFlags == 3U) {
                GatherRunSegment<Policy, false, false, kIsCube, true>(
                    p_, worker_, lane_, segment, false, false, p_.Slot(sendSlot), true, headEnd, headBegin);
                return;
            }
        }
        GatherRunSegment<Policy, false, AllowFullCache>(p_, worker_, lane_, segment, false, false, p_.Slot(sendSlot), true, headEnd, headBegin);
    }

    __aicore__ inline void ForwardZeroTailFull(uint32_t sendSlot)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
        if (hBase > 0U) {
            GatherRunSegment<Policy, false, AllowFullCache>(p_, worker_, lane_, 0, false, false, p_.Slot(sendSlot), true, hBase);
        }
    }

    __aicore__ inline void ForwardZeroTailTail(uint32_t sendSlot)
    {
        const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
        if (p_.hasInitialState) {
            // Preserve the original head range and compact send protocol.
            ForwardZeroTailWave(sendSlot, hBase, p_.heads, p_.segments - 1U);
            return;
        }
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
        const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        const uint32_t tailHeads = p_.heads - hBase;
        RunSummaryImpl<true, true, true, true>(0, 0);
        PrepareTailSummaries();
#if defined(__DAV_C310_VEC__)
        SyncAll<true>();
#endif
        const uint32_t tailIdx = worker_ / pSplit;
        const uint32_t subId = worker_ % pSplit;
        if (subId == 0U && tailIdx < tailHeads) {
            GM_ADDR init0 = KcpCache32::TailSubInitStateAddr(
                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit);
            GM_ADDR init1 = KcpCache32::TailSubInitStateAddr(
                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + 1U);
            GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(
                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit);
#if defined(__DAV_C310_VEC__)
            LocalTensor<float> zeroTile(TPosition::VECCALC, 0, (kDim / 2U) * kDim);
            Duplicate(zeroTile, 0.0f, (kDim / 2U) * kDim);
            GlobalTensor<float> dst0;
            dst0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init0) + lane_ * (kDim / 2U) * kDim);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dst0, zeroTile, (kDim / 2U) * kDim);
            PipeBarrier<PIPE_ALL>();
            MovePrefixRows(init1, sub0, lane_, kDim, 2U * kDim);
#endif
            for (uint32_t s = 1U; s + 1U < pSplit; ++s) {
                GM_ADDR stIn = KcpCache32::TailSubInitStateAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s);
                GM_ADDR subSum = KcpCache32::TailSubSummaryAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit + s);
                GM_ADDR stOut = KcpCache32::TailSubInitStateAddr(
                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s + 1U);
                ApplyAffineToCompactState(p_, worker_, lane_, stIn, subSum, stOut);
            }
        }
#if defined(__DAV_C310_VEC__)
        SyncAll<true>();
#endif
        KcpCachedForward::Run<kIsCube, false, true>(
            p_, workspace_, worker_, lane_, 0, true, p_.Slot(sendSlot), nullptr);
    }
#endif

    __aicore__ inline void ForwardZeroTail(uint32_t sendSlot, bool compactOutgoing = false)
    {
        // Keep one whole-head call site per save policy for both entry states.
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
        const bool useZeroCache = p_.prepareCacheChunks != 0U && p_.segments == 1U && !p_.hasInitialState;
#else
        constexpr bool useZeroCache = false;
#endif
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if (compactOutgoing && TryV2Rank0Ring(sendSlot, 0U, p_.heads)) return;
        if (compactOutgoing && useZeroCache && TryV2ForwardZeroTailCache3Zone(sendSlot)) return;
        if constexpr (AllowTraining) {
            if (p_.caches.h0 != nullptr) {
                if constexpr (AllowFullCache) {
                    if (compactOutgoing && useZeroCache) {
                        PrepareCacheOnly();
                        KcpCachedForward::Run<kIsCube, false, false, true>(
                            p_, workspace_, worker_, lane_, 0, false, p_.Slot(sendSlot), nullptr);
                        return;
                    }
                }
                if (useZeroCache) {
                    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
                    const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
                    const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
                    if (pSplit > 1U) {
                        const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
                        const uint32_t tailHeads = p_.heads - hBase;
                        if (hBase > 0U) {
                            GatherRunSegment<Policy, true, AllowFullCache>(
                                p_, worker_, lane_, 0, false, false, p_.Slot(sendSlot), compactOutgoing, hBase);
                        }
                        RunSummaryImpl<true, true, true, true>(0, 0);
                        PrepareTailSummaries();
#if defined(__DAV_C310_VEC__)
                        SyncAll<true>();
#endif
                        const uint32_t tailIdx = worker_ / pSplit;
                        const uint32_t subId = worker_ % pSplit;
                        if (subId == 0U && tailIdx < tailHeads) {
                            GM_ADDR init0 = KcpCache32::TailSubInitStateAddr(
                                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit);
                            GM_ADDR init1 = KcpCache32::TailSubInitStateAddr(
                                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + 1U);
                            GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(
                                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit);
#if defined(__DAV_C310_VEC__)
                            LocalTensor<float> zeroTile(TPosition::VECCALC, 0, (kDim / 2U) * kDim);
                            Duplicate(zeroTile, 0.0f, (kDim / 2U) * kDim);
                            GlobalTensor<float> dst0;
                            dst0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init0) + lane_ * (kDim / 2U) * kDim);
                            PipeBarrier<PIPE_ALL>();
                            DataCopy(dst0, zeroTile, (kDim / 2U) * kDim);
                            PipeBarrier<PIPE_ALL>();
                            MovePrefixRows(init1, sub0, lane_, kDim, 2U * kDim);
#endif
                            for (uint32_t s = 1U; s + 1U < pSplit; ++s) {
                                GM_ADDR stIn = KcpCache32::TailSubInitStateAddr(
                                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s);
                                GM_ADDR subSum = KcpCache32::TailSubSummaryAddr(
                                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit + s);
                                GM_ADDR stOut = KcpCache32::TailSubInitStateAddr(
                                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s + 1U);
                                ApplyAffineToCompactState(p_, worker_, lane_, stIn, subSum, stOut);
                            }
                        }
#if defined(__DAV_C310_VEC__)
                        SyncAll<true>();
#endif
                        if constexpr (CachedRecompute) {
                            if (compactOutgoing) {
                                KcpCachedForward::Run<kIsCube, false, true>(
                                    p_, workspace_, worker_, lane_, 0, true, p_.Slot(sendSlot), nullptr);
                                return;
                            }
                        }
                        GatherRunSegmentTailTrain<Policy, AllowFullCache, kIsCube>(
                            p_, workspace_, worker_, lane_, 0, p_.Slot(sendSlot), compactOutgoing);
                        return;
                    }
                    if constexpr (MergedRecompute) {
                        if (compactOutgoing && p_.tokens >= 64U && (p_.tokens % 64U == 0U) &&
                            p_.heads >= 2U * p_.workers && (p_.heads % (2U * p_.workers) == 0U) &&
                            p_.CacheHeads() >= p_.heads) {
                            RunSummaryImpl<true, true, false, true, false>(0, 0);
                            KcpCachedForward::RunDualStreamDualHead<kIsCube, true>(
                                p_, workspace_, worker_, lane_, 0U, false, p_.Slot(sendSlot), nullptr, 0U, p_.heads);
                            return;
                        }
                    }
                }
                GatherRunSegment<Policy, true, AllowFullCache>(
                    p_, worker_, lane_, p_.segments - 1, false, false, p_.Slot(sendSlot), compactOutgoing);
                return;
            }
        }
        if (compactOutgoing && useZeroCache) {
            const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
            const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
            const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
            if (pSplit > 1U) {
                const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
                const uint32_t tailHeads = p_.heads - hBase;
                // Wave 1..full: all workers process full heads < hBase via WindowForward.
                // Guard hBase > 0U (P1-06): when H < workers (e.g. H=16, W=32), hBase == 0U must NOT
                // invoke GatherRunSegment(maxHeads=0U) which would double-compute all H heads!
                if (hBase > 0U) {
                    GatherRunSegment<Policy, false, AllowFullCache>(p_, worker_, lane_, 0, false, false, p_.Slot(sendSlot), true, hBase);
                }
                // Tail wave: Split-T across all pSplit * tailHeads workers!
                RunSummaryImpl<true, true, true, true>(0, 0);
                PrepareTailSummaries();
#if defined(__DAV_C310_VEC__)
                SyncAll<true>();
#endif
                const uint32_t tailIdx = worker_ / pSplit;
                const uint32_t subId = worker_ % pSplit;
                if (subId == 0U && tailIdx < tailHeads) {
                    GM_ADDR init0 = KcpCache32::TailSubInitStateAddr(
                        workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit);
                    GM_ADDR init1 = KcpCache32::TailSubInitStateAddr(
                        workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + 1U);
                    GM_ADDR sub0 = KcpCache32::TailSubSummaryAddr(
                        workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit);
#if defined(__DAV_C310_VEC__)
                    // subInit[0] = 0 (zero initial state on r0), subInit[1] = E_sub[0].
                    LocalTensor<float> zeroTile(TPosition::VECCALC, 0, (kDim / 2U) * kDim);
                    Duplicate(zeroTile, 0.0f, (kDim / 2U) * kDim);
                    GlobalTensor<float> dst0;
                    dst0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init0) + lane_ * (kDim / 2U) * kDim);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(dst0, zeroTile, (kDim / 2U) * kDim);
                    PipeBarrier<PIPE_ALL>();
                    MovePrefixRows(init1, sub0, lane_, kDim, 2U * kDim);
#endif
                    for (uint32_t s = 1U; s + 1U < pSplit; ++s) {
                        GM_ADDR stIn = KcpCache32::TailSubInitStateAddr(
                            workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s);
                        GM_ADDR subSum = KcpCache32::TailSubSummaryAddr(
                            workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit + s);
                        GM_ADDR stOut = KcpCache32::TailSubInitStateAddr(
                            workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s + 1U);
                        ApplyAffineToCompactState(p_, worker_, lane_, stIn, subSum, stOut);
                    }
                }
#if defined(__DAV_C310_VEC__)
                SyncAll<true>();
#endif
                KcpCachedForward::Run<kIsCube, false, true>(
                    p_, workspace_, worker_, lane_, 0, true, p_.Slot(sendSlot), nullptr);
                return;
            }
        }
        GatherRunSegment<Policy, false, AllowFullCache>(p_, worker_, lane_, p_.segments - 1, false, false, p_.Slot(sendSlot), compactOutgoing);
    }

#if defined(KCP_SHMEM_SCAN_PREPARE_RECEIVER) && defined(__DAV_C310_VEC__)
    __aicore__ inline void PrepareScanFirstPair()
    {
        // This path owns one head. Its local qplus starts at byte 16384,
        // above the prefix product's 16 KiB scratch window.
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        const uint32_t length = bounds[1] - bounds[0];
        const uint32_t windows = (length + tokens_per_group - 1) / tokens_per_group;
        WindowForward<bfloat16_t, true, true, true, Policy> forward;
        BindGatherForwardVector(forward, p_, windows, 0, worker_);
        forward.PrepareBoundTaskFirstPair();
    }
#endif

    __aicore__ inline void RunSegment(uint32_t segment, bool initial, bool firstPairReady = false)
    {
        KCP_TRACE_COMPUTE(p_, kStageFwd);
        if constexpr (AllowTraining) {
            if (p_.caches.h0 != nullptr) {
                if (segment == 0U && p_.prepareCacheChunks != 0U && p_.segments == 1U &&
                    (initial || !p_.hasInitialState)) {
                    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
                    const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
                    const uint32_t pSplit = KcpCache32::TailSplitGroup(p_.heads, p_.workers, chunks);
                    if (pSplit > 1U) {
                        const uint32_t hBase = (p_.heads / p_.workers) * p_.workers;
                        const uint32_t tailHeads = p_.heads - hBase;
                        if (hBase > 0U) {
                            GatherRunSegment<Policy, true, AllowFullCache>(
                                p_, worker_, lane_, 0, initial, false, nullptr, false, hBase);
                        }
                        const uint32_t tailIdx = worker_ / pSplit;
                        const uint32_t subId = worker_ % pSplit;
                        if (subId == 0U && tailIdx < tailHeads) {
                            const uint32_t head = hBase + tailIdx;
                            GM_ADDR init0 = KcpCache32::TailSubInitStateAddr(
                                workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit);
#if defined(__DAV_C310_VEC__)
                            if (initial) {
                                MovePrefixRows(init0, p_.State(head), lane_, kDim, kDim);
                            } else {
                                LocalTensor<float> zeroTile(TPosition::VECCALC, 0, (kDim / 2U) * kDim);
                                Duplicate(zeroTile, 0.0f, (kDim / 2U) * kDim);
                                GlobalTensor<float> dst0;
                                dst0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init0) + lane_ * (kDim / 2U) * kDim);
                                PipeBarrier<PIPE_ALL>();
                                DataCopy(dst0, zeroTile, (kDim / 2U) * kDim);
                                PipeBarrier<PIPE_ALL>();
                            }
#endif
                            for (uint32_t s = 0U; s + 1U < pSplit; ++s) {
                                GM_ADDR stIn = KcpCache32::TailSubInitStateAddr(
                                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s);
                                GM_ADDR subSum = KcpCache32::TailSubSummaryAddr(
                                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, tailIdx * pSplit + s);
                                GM_ADDR stOut = KcpCache32::TailSubInitStateAddr(
                                    workspace_, p_.CacheHeads(), p_.prepareCacheChunks, p_.workers, tailIdx * pSplit + s + 1U);
                                ApplyAffineToCompactState(p_, worker_, lane_, stIn, subSum, stOut);
                            }
                        }
#if defined(__DAV_C310_VEC__)
                        SyncAll<true>();
#endif
                        GatherRunSegmentTailTrain<Policy, AllowFullCache, kIsCube>(
                            p_, workspace_, worker_, lane_, 0, nullptr, false);
                        return;
                    }
                }
                GatherRunSegment<Policy, true, AllowFullCache>(p_, worker_, lane_, segment, initial, false);
                return;
            }
        }
        GatherRunSegment<Policy, false, AllowFullCache>(p_, worker_, lane_, segment, initial, firstPairReady);
    }

    template<bool BypassL2 = false>
    __aicore__ inline void SeedState(uint32_t slot, uint32_t head)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
#if defined(__DAV_C310_VEC__)
        MovePrefixRows<BypassL2>(p_.State(head), p_.Slot(slot, head), lane_, kDim, 2 * kDim);
#endif
    }

    template<bool BypassL2 = false>
    __aicore__ inline void SeedStateCompact(uint32_t slot, uint32_t head)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
#if defined(__DAV_C310_VEC__)
        MovePrefixRows<BypassL2>(p_.State(head), p_.Slot(slot) + uint64_t{head} * kState, lane_, kDim, kDim);
#endif
    }

    template<bool Compose>
    __aicore__ inline void ScanApply(uint32_t slot, uint32_t head)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        ApplyScanProduct<Compose>(p_, worker_, lane_, slot, head);
    }

    __aicore__ inline void ApplyScanDirectFromCompactSlot(uint32_t compactSlot, uint32_t summarySlot, uint32_t head)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        GM_ADDR stateIn = p_.Slot(compactSlot) + uint64_t{head} * kState;
        ApplyAffineToCompactStateUb(stateIn, p_.Slot(summarySlot, head), p_.State(head), lane_, kDim);
    }

    __aicore__ inline void ScanApplyEOnlyCompose(uint32_t slot, uint32_t head)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        ApplyScanProductEOnlyCompose(p_, worker_, lane_, slot, head);
    }

    // Compose Slot(laterSlot) = Slot(laterSlot) o Slot(earlierSlot) in place (full [E | M]).
    __aicore__ inline void ComposeSlotPair(uint32_t earlierSlot, uint32_t laterSlot, uint32_t head)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        GM_ADDR earlier = p_.Slot(earlierSlot, head);
        GM_ADDR later = p_.Slot(laterSlot, head);
        ComposeAffineSummaryUb(earlier, later, later, lane_);
    }

    // Compute p_.State(head) = M_intra(Slot(0)) @ H_node_in(Slot(sendSlot) compact) + E_intra(Slot(0)).
    __aicore__ inline void ApplyIntraPrefixToNodeIn(uint32_t sendSlot, uint32_t head, uint32_t intraSlot = 0U)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        GM_ADDR hNodeIn = p_.Slot(sendSlot) + uint64_t{head} * kState;
        GM_ADDR intraPrefix = p_.Slot(intraSlot, head);
        ApplyAffineToCompactState(p_, worker_, lane_, hNodeIn, intraPrefix, p_.State(head));
    }

    // Wave 28B orthogonal compose: Multi-head L1+UB double-buffered compose across [hBegin + worker, hEnd) step p_.workers.
    __aicore__ inline void ScanApplyComposeBatch(uint32_t slot, uint32_t hBegin, uint32_t hEnd,
                                                 bool bypassLaterDstL2 = true)
    {
        if (hBegin + worker_ >= hEnd) {
            return;
        }
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        ComposeAffineSummaryBatchUb(
            p_.Slot(slot), p_.Slot(p_.window.signals), p_.Slot(p_.window.signals),
            hBegin + worker_, hEnd, p_.workers, lane_, bypassLaterDstL2);
    }

    // Node 0 tail: compute S_node(0) = E_tail + M_tail @ H0(K-1) compact into Slot(0).
    __aicore__ inline void ApplyNode0TailToSlot0(uint32_t sendSlot, uint32_t head)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        ApplyAffineToCompactState(p_, worker_, lane_, p_.State(head), p_.Slot(sendSlot, head),
                                  p_.Slot(0U) + uint64_t{head} * kState);
    }

    __aicore__ inline void ApplyAffine3State(
        GM_ADDR stateIn, GM_ADDR summary, GM_ADDR stateOut,
        uint16_t rhsStride, bool outCompact, bool bypassIn, bool bypassSum, bool bypassOut)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        ApplyAffine3StateUb(stateIn, summary, stateOut, lane_, rhsStride, outCompact, bypassIn, bypassSum, bypassOut);
    }

    __aicore__ inline void ComposeMOnly3State(
        GM_ADDR earlier, GM_ADDR later, GM_ADDR dst,
        bool bypassEarlier, bool bypassLater, bool bypassDst)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        ComposeMOnly3StateUb(earlier, later, dst, bypassEarlier, bypassLater, bypassDst);
    }

    __aicore__ inline void ComposeFull3State(
        GM_ADDR earlier, GM_ADDR later, GM_ADDR dst,
        bool bypassEarlier, bool bypassLater, bool bypassDst)
    {
        KCP_TRACE_COMPUTE(p_, kStageMerge);
        ComposeAffineSummary3StateUb(earlier, later, dst, lane_, bypassEarlier, bypassLater, bypassDst);
    }

private:
    template<bool SaveCache, bool CacheOnly, bool TailOnly = false, bool FusePreMerge64 = false,
             bool allowTailSplit = true, bool Cube = kIsCube>
    __aicore__ inline void RunSummaryImpl(
        uint32_t sendSlot, uint32_t segment, uint32_t headBegin = 0U, uint32_t headEnd = 0U)
    {
#if defined(KCP_SHMEM_SCAN_L1_SUMMARY)
        if constexpr (SaveCache && CacheOnly && !Cube) {
            if ((p_.gateFlags & 3U) == 3U) {
                RunSummaryImplCore<SaveCache, CacheOnly, TailOnly, FusePreMerge64, Cube, 3, allowTailSplit>(
                    sendSlot, segment, headBegin, headEnd);
                return;
            }
        }
#endif
        RunSummaryImplCore<SaveCache, CacheOnly, TailOnly, FusePreMerge64, Cube, -1, allowTailSplit>(
            sendSlot, segment, headBegin, headEnd);
    }

    template<bool SaveCache, bool CacheOnly, bool TailOnly = false, bool FusePreMerge64 = false,
             bool Cube = kIsCube, int FixedGateFlags = -1, bool allowTailSplit = true>
    __aicore__ __attribute__((noinline)) void RunSummaryImplCore(
        uint32_t sendSlot, uint32_t segment, uint32_t headBegin = 0U, uint32_t headEnd = 0U)
    {
        const uint32_t first = segment * p_.heads + headBegin;
        const uint32_t endTask = segment * p_.heads + (headEnd != 0U ? headEnd : p_.heads);
        KcpSummary32::Schedule schedule{p_.tokens, p_.heads, endTask, p_.workers, p_.offsets};
        schedule.firstTask = first;
        schedule.qkGroup = p_.qkGroup;
        schedule.payloadBase = segment * p_.heads;
        schedule.scratchStride = kPrefixWorker;
        schedule.gateFlags = p_.gateFlags;
        schedule.lowerBound = p_.lowerBound;
        schedule.inputStrides = p_.inputStrides;
        if constexpr (Policy::kGuard) {
            schedule.math = DecodeMath<Policy>(p_);
            schedule.repair = p_.repair;
        }
        schedule.queryScale = p_.queryScale;
#if defined(KCP_SHMEM_SCAN_L1_SUMMARY)
        schedule.cacheChunks = SaveCache ? p_.prepareCacheChunks : 0U;
        schedule.cacheHeads = SaveCache ? p_.CacheHeads() : 0U;
        GM_ADDR summaryScratch = WorkerScratchAddr(p_, workspace_, 0U);
        KcpSummary32::Inputs inputs{
            p_.k, p_.v, p_.gate, p_.beta, p_.alpha, p_.bias,
            CacheOnly ? nullptr : p_.Slot(sendSlot), summaryScratch, nullptr,
            (SaveCache || (Policy::kGuard && !schedule.math.norm)) ? p_.q : nullptr, SaveCache ? workspace_ : nullptr,
            (CacheOnly && AllowTraining && p_.caches.h0 != nullptr) ? &p_.caches : nullptr};
#if defined(KCP_SHMEM_SCAN_RELEASE_DELTA)
        constexpr bool kFoldQScale = SaveCache && Save::foldQueryScale && !Save::writeChunkState;
        KcpSummary32::Run<Policy, int32_t, true, true, true, SaveCache, CacheOnly, false, TailOnly, FusePreMerge64, kFoldQScale, FixedGateFlags, allowTailSplit>(inputs, schedule);
#elif defined(KCP_SHMEM_SCAN_SCORE_OVERLAP)
        constexpr bool kFoldQScale = SaveCache && Save::foldQueryScale && !Save::writeChunkState;
        KcpSummary32::Run<Policy, int32_t, true, true, false, SaveCache, CacheOnly, false, TailOnly, FusePreMerge64, kFoldQScale, FixedGateFlags, allowTailSplit>(inputs, schedule);
#else
        constexpr bool kFoldQScale = SaveCache && Save::foldQueryScale && !Save::writeChunkState;
        KcpSummary32::Run<Policy, int32_t, true, false, false, SaveCache, CacheOnly, false, TailOnly, FusePreMerge64, kFoldQScale, FixedGateFlags, allowTailSplit>(inputs, schedule);
#endif
#else
        KcpSummary32::Inputs inputs{
            p_.k, p_.v, p_.gate, p_.beta, p_.alpha, p_.bias,
            p_.Slot(sendSlot), WorkerScratchAddr(p_, workspace_, 0U), nullptr, p_.q};
        KcpSummary32::Run<Policy, int32_t, true>(inputs, schedule);
#endif
    }

    const GatherForward& p_;
    GM_ADDR workspace_;
    uint32_t worker_;
    uint32_t lane_;
};

template<class T>
__aicore__ inline void RunFamily(const GatherForward& input, GM_ADDR workspace)
{
#if defined(__DAV_C310_CUBE__)
    constexpr bool cube = true;
    const uint32_t worker = GetBlockIdx();
    constexpr uint32_t lane = 0;
#else
    constexpr bool cube = false;
    const uint32_t worker = GetBlockIdx() / GetSubBlockNum();
    const uint32_t lane = GetSubBlockIdx();
#endif
#if defined(KCP_STAGE_TRACE) && defined(__DAV_C310_VEC__)
    GatherForward p = input;
    StageTraceState traceState{};
    p.stageTrace = &traceState;
    traceState.Begin();
#else
    const auto& p = input;
#endif
    ForwardComputeArch35<typename T::Math, typename T::Save, typename T::Schedule> work(
        p, workspace, worker, lane);
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
    if constexpr (T::isMR) {
        RunMultiRoot<T, cube>(p, work, worker, lane);
    } else if constexpr (T::isFlat) {
        RunFlat<T, cube>(p, work, worker, lane);
    } else {
        static_assert(T::isCommFallback);
        RunCommFallback<T, cube>(p, work, worker, lane);
    }
#else
#error "KCP_SHMEM_REUSE_ZERO_TAIL required"
#endif
#if defined(KCP_STAGE_TRACE) && defined(__DAV_C310_VEC__)
    traceState.EndAndFlush(p.arena, p.window.latch, p.rank, p.workers,
                           p.heads, p.epoch, worker, lane, p.controlWorker);
#endif
}
} // namespace KcpShmem
#endif
