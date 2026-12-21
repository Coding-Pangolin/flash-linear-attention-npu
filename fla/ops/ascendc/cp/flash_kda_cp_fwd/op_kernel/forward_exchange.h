// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "kcp_shmem/forward_window.h"
#if defined(KCP_STAGE_TRACE) && defined(__DAV_C310_VEC__)
#include "arch35/stage_trace.h"
#endif
#include "kernel_operator.h"

#if defined(__DAV_C310_VEC__)
#include "slot_transport.h"
#elif defined(__DAV_C310_CUBE__)
namespace KcpShmem {
constexpr uint32_t kScanPayloadEmptyReset = 7U;
__aicore__ inline uint32_t ReadSignalKind(GM_ADDR addr, uint32_t expectedEpoch)
{
    AscendC::GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(flags);
    return flags.GetValue(0) == expectedEpoch ? flags.GetValue(1) : 0U;
}
__aicore__ inline bool ReadLatchedSnapshot32(GM_ADDR latchAddr, uint32_t count, uint32_t* outKinds)
{
    AscendC::GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(latchAddr));
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(flags);
    const bool ok = (flags.GetValue(0U) != 0U);
    for (uint32_t i = 0U; i < count; ++i) {
        outKinds[i] = flags.GetValue(1U + i);
    }
    return ok;
}
} // namespace KcpShmem
#endif

namespace KcpShmem {
using namespace AscendC;

struct ForwardCaches {
    GM_ADDR h0;
    GM_ADDR aqk;
    GM_ADDR akk;
    GM_ADDR gk;
    GM_ADDR w;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR vNew;
    GM_ADDR h;
    GM_ADDR qHat;
    GM_ADDR kHat;
    GM_ADDR qRstd;
    GM_ADDR kRstd;
    GM_ADDR betaEff;
    uint32_t chunks;
};

struct GatherForward {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR beta;
    GM_ADDR alpha;
    GM_ADDR bias;
    GM_ADDR offsets;
    GM_ADDR output;
    GM_ADDR finalState;
    GM_ADDR arena;
    __gm__ const int64_t* rankToPe;
    GatherWindow window;
    uint32_t rank, ranks, firstSource, tokens, segments, heads, workers, epoch, gateFlags, saveFinal;
    uint32_t qkGroup = 1;
    uint32_t controlWorker;
    uint32_t exchangeMode;
    uint32_t postNumRanks;
    uint32_t prepareCacheChunks;
    uint32_t scanFlags;
    uint32_t prepareCacheHeads;
    uint32_t wavePlan;
    float queryScale;
    float lowerBound;
    bool stateVFirst;
    bool relativeScores;
    bool useGateInKernel;
    bool useQkL2Norm;
    bool useBetaSigmoid;
    bool hasInitialState; // Uniform MIX scheduling flag from tiling.
    const uint64_t (*inputStrides)[3];
    ForwardCaches caches;
    GM_ADDR repair;
    GM_ADDR initialState; // global seed table rebased to local segment 0
#if defined(KCP_STAGE_TRACE) && defined(__DAV_C310_VEC__)
    StageTraceState* stageTrace = nullptr;
#endif

    __aicore__ inline GM_ADDR Slot(uint32_t source, uint32_t head = 0) const
    {
        return arena + source * window.payloadBytes + head * kSummary;
    }

    __aicore__ inline GM_ADDR State(uint32_t head) const
    {
        return arena + window.states + head * kState;
    }

    __aicore__ inline GM_ADDR SegmentSeed(uint32_t segment) const
    {
        // Only the first segment can continue a sequence from an earlier rank.
        if (initialState == nullptr || (segment == 0U && firstSource < rank)) {
            return nullptr;
        }
        return initialState + uint64_t{segment} * heads * kState;
    }

    __aicore__ inline uint32_t CacheHeads() const
    {
        return prepareCacheHeads != 0U ? prepareCacheHeads : heads;
    }
};

#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
// Scan and Multi-Root are mutually exclusive. Reuse worker 0's latch area
// below stage trace (224 KiB), one independent cache line per receive.
// At most four waves of 31 doubling rounds, including both hierarchy stages.
constexpr uint64_t kScanLatchOffset = 208ULL * 1024ULL;
static_assert(kScanLatchOffset + 4ULL * 31ULL * 64ULL <= 224ULL * 1024ULL);

__aicore__ inline __attribute__((always_inline)) GM_ADDR ScanLatch(const GatherForward& p, uint32_t index)
{
    return p.arena + p.window.scratch + kScanLatchOffset + uint64_t{index} * 64ULL;
}

#if defined(__DAV_C310_VEC__)
// Only the receive lane polls READY. Copy the successful poll itself before
// SyncAll and kSlotMetaReady. A late peer cannot rewrite the failure snapshot.
__aicore__ inline __attribute__((always_inline)) bool LatchScanRound(
    const GatherForward& p, uint32_t slot, uint32_t epoch, bool healthy, uint32_t index)
{
    if (healthy) {
        constexpr uint32_t words = kLine / sizeof(uint32_t);
        LocalTensor<uint32_t> line(TPosition::VECCALC, 0, words);
        GlobalTensor<uint32_t> ready;
        ready.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p.arena + p.window.ready + uint64_t{slot} * kLine));
        ready.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        const auto start = GetSystemCycle();
        do {
            DataCopy(line, ready, words);
            PipeBarrier<PIPE_ALL>();
            const uint32_t value = line.GetValue(0);
            const bool valid = value == epoch && line.GetValue(1) != 0U;
            SetFlag<HardEvent::S_MTE2>(0);
            WaitFlag<HardEvent::S_MTE2>(0);
            if (valid) {
                GlobalTensor<uint32_t> snapshot;
                snapshot.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ScanLatch(p, index)));
                snapshot.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                DataCopy(snapshot, line, words);
                PipeBarrier<PIPE_ALL>();
                return true;
            }
            if (value == kError || value == epoch) {
                break;
            }
        } while (GetSystemCycle() - start <= kWaitCycles);
    }
    Mark(ScanLatch(p, index), kError);
    Mark(p.arena + p.window.received, kError);
    return false;
}
#endif
#endif

#if defined(__DAV_C310_VEC__)
__aicore__ inline void TraceGather(uint32_t stage)
{
    (void)stage;
}

// Uniform across AIVs. Keep the original control-lane path for mixed transports.
__aicore__ inline bool CanGatherMte(const GatherForward& p)
{
    if (p.postNumRanks == 0U || p.workers < 2U || p.ranks > 8U) {
        return false;
    }
    for (uint32_t peer = 0; peer < p.ranks; ++peer) {
        if (peer != p.rank && !IsMtePeer(p.rankToPe[peer])) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void GatherSendMte(const GatherForward& p, uint32_t worker, uint32_t lane)
{
    const bool control = worker == p.controlWorker && lane == 0U;
    const bool direct = p.exchangeMode == kExchangeDirect;
    const uint32_t begin = direct ? p.rank + 1U : 0U;
    const uint32_t end = direct ? p.rank + p.postNumRanks + 1U : p.ranks;
    auto* sent = p.arena + p.window.sent;
    // Claim every credit, including signal-only peers, before touching remote slots.
    if (control && !IsErrorMarked(sent)) {
        for (uint32_t peer = begin; peer < end; ++peer) {
            if (peer == p.rank) {
                continue;
            }
            auto* credit = p.arena + p.window.free + uint64_t{peer} * kLine;
            if (!Wait(credit, 1U)) {
                Mark(sent, kError);
                break;
            }
            Mark(credit, 0U);
        }
    }
    SyncAll<true>();
    const bool healthy = !IsErrorMarked(sent);
    if (healthy) {
        const uint32_t first = p.exchangeMode == kExchangeAllGather ? 0U : p.rank + 1U;
        const uint32_t limit = p.exchangeMode == kExchangeAllGather ? p.ranks : p.rank + p.postNumRanks + 1U;
        for (uint32_t peer = first; peer < limit; ++peer) {
            if (peer != p.rank) {
                PutRangeMtePingPong(p.Slot(p.rank), p.Slot(p.rank), 0U, uint64_t{p.heads} * kSummary,
                                    worker, p.workers, lane, p.rankToPe[peer]);
            }
        }
    }
    // PutRange drains both MTE3 banks. READY must follow the last lane's write.
    SyncAll<true>();
    if (control && healthy) {
        for (uint32_t peer = begin; peer < end; ++peer) {
            if (peer != p.rank) {
                const bool payload = p.exchangeMode == kExchangeAllGather ||
                    (peer > p.rank && peer - p.rank <= p.postNumRanks);
                Publish(p.arena + p.window.ready + uint64_t{p.rank} * kLine,
                        p.arena + p.window.staging, p.epoch, p.rankToPe[peer], payload);
            }
        }
        Mark(sent, p.epoch);
    }
}

__aicore__ inline void GatherSend(const GatherForward& p)
{
    auto* sent = p.arena + p.window.sent;
    if (Wait(sent, kError)) {
        return;
    }
    bool healthy = true;
    if (p.postNumRanks != 0) {
        TraceGather(0);
    }
    const bool direct = p.exchangeMode == kExchangeDirect;
    const uint32_t begin = direct ? p.rank + 1 : 0;
    const uint32_t end = direct ? p.rank + p.postNumRanks + 1 : p.ranks;
    bool started = false;
    for (uint32_t peer = begin; peer < end && healthy; ++peer) {
        if (peer == p.rank) {
            continue;
        }
        auto* credit = p.arena + p.window.free + uint64_t{peer} * kLine;
        healthy = Wait(credit, 1U);
        if (healthy) {
            Mark(credit, 0U);
            const uint32_t pe = p.rankToPe[peer];
            if (!IsUdmaPeer(pe)) {
                aclshmem_quiet();
            }
            const bool needsSummary = peer > p.rank && peer - p.rank <= p.postNumRanks;
            const bool hasPayload = p.postNumRanks != 0 &&
                (p.exchangeMode == kExchangeAllGather || needsSummary);
            if (hasPayload) {
                if (!started) {
                    TraceGather(1);
                    started = true;
                }
                PutBytes(p.Slot(p.rank), p.Slot(p.rank), p.heads * kSummary, pe);
            }
            // Signal-only sends hold the same credit. The READY line itself
            // must not be overwritten before the receiver observes this epoch.
            Publish(p.arena + p.window.ready + uint64_t{p.rank} * kLine,
                    p.arena + p.window.staging, p.epoch, pe, hasPayload);
        }
    }
    Mark(sent, healthy ? p.epoch : kError);
}

__aicore__ inline void GatherReceive(const GatherForward& p)
{
    auto* received = p.arena + p.window.received;
    if (Wait(received, kError)) {
        return;
    }
    const bool direct = p.exchangeMode == kExchangeDirect;
    const uint32_t begin = direct ? p.firstSource : 0;
    const uint32_t end = direct ? p.rank : p.ranks;
    bool healthy = true;
    for (uint32_t source = begin; source < end && healthy; ++source) {
        if (source != p.rank) {
            const bool required = source >= p.firstSource && source < p.rank;
            healthy = Wait(p.arena + p.window.ready + uint64_t{source} * kLine, p.epoch, 1, required);
        }
    }
    Mark(received, healthy ? p.epoch : kError);
    if (healthy) {
        TraceGather(2);
    }
}

__aicore__ inline void GatherRelease(const GatherForward& p)
{
    const bool received = Wait(p.arena + p.window.received, p.epoch);
    if (received) {
        const bool direct = p.exchangeMode == kExchangeDirect;
        const uint32_t begin = direct ? p.firstSource : 0;
        const uint32_t end = direct ? p.rank : p.ranks;
        for (uint32_t source = begin; source < end; ++source) {
            if (source != p.rank) {
                const uint32_t releaseQp = UdmaQpCount(2U) >= 2U ? 1U : 0U;
                Publish(p.arena + p.window.free + uint64_t{p.rank} * kLine,
                        p.arena + p.window.staging + kLine, 1U, p.rankToPe[source], 0U, releaseQp);
            }
        }
    }
    const bool sent = Wait(p.arena + p.window.sent, p.epoch);
    Mark(p.arena + p.window.completed, received && sent ? p.epoch : kError);
}

__aicore__ inline bool ScanSendRound(const GatherForward& p, uint32_t distance, uint32_t slot)
{
    auto* credit = p.arena + p.window.free + uint64_t{slot} * kLine;
    if (Wait(p.arena + p.window.received, kError) || !Wait(credit, 1U)) {
        return false;
    }
    Mark(credit, 0);
    const uint32_t peer = p.rankToPe[p.rank + distance];
    PutBytes(p.Slot(slot), p.Slot(p.window.signals), p.heads * kSummary, peer);
    Publish(p.arena + p.window.ready + uint64_t{slot} * kLine,
            p.arena + p.window.staging, p.epoch, peer, 1);
    return true;
}

__aicore__ inline bool ScanReceiveRound(const GatherForward& p, uint32_t slot)
{
    const bool healthy = Wait(p.arena + p.window.ready + uint64_t{slot} * kLine, p.epoch, 1, true);
    if (!healthy) {
        Mark(p.arena + p.window.received, kError);
    }
    return healthy;
}

#if defined(KCP_SHMEM_SCAN_PREPARE_MTE_CONTROL) && defined(__DAV_C310_VEC__)
__aicore__ inline bool CanPrepareScanControl(const GatherForward& p, uint32_t pre)
{
    constexpr uint64_t prefixScratchBytes = 16 * 1024;
    const auto* state = aclshmemi_get_state();
    const uint64_t offset = state->mte_config.aclshmem_ub;
    const uint32_t bytes = state->mte_config.ub_size;
    // Both the prefix merge and the credit publication must stay below
    // the first pair's live Q/K/gate factors. Quiet can touch other engines.
    if (offset >= prefixScratchBytes || bytes < kLine || bytes > prefixScratchBytes - offset ||
        aclshmemi_filter_unsupported_quiet_transports(aclshmemi_get_quiet_transport_mask()) != 0) {
        return false;
    }
    for (uint32_t distance = 1; distance <= pre; distance <<= 1) {
        const int32_t peer = static_cast<int32_t>(p.rankToPe[p.rank - distance]);
        if ((state->topo_list[peer] & ACLSHMEM_TRANSPORT_MTE) == 0U) {
            return false;
        }
    }
    return true;
}
#endif

__aicore__ inline void ScanRelease(const GatherForward& p, uint32_t pre, bool healthy)
{
    // Wave 57-lite (expB): directRelay is disabled, so r0->r2 credit release MUST match.
    const bool skipR0ToR2 = false;
    if (healthy) {
        for (uint32_t distance = 1, slot = 0; distance <= pre; distance <<= 1, ++slot) {
            if (skipR0ToR2 && distance == 2U) {
                continue;
            }
            Publish(p.arena + p.window.free + uint64_t{slot} * kLine,
                    p.arena + p.window.staging + kLine, 1, p.rankToPe[p.rank - distance]);
        }
    }
    const bool sent = Wait(p.arena + p.window.sent, p.epoch);
    Mark(p.arena + p.window.completed, sent && healthy ? p.epoch : kError);
}
#endif
} // namespace KcpShmem
