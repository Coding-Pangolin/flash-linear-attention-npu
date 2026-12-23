// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "../forward_exchange.h"
#include "stage_trace.h"
#if defined(__DAV_C310_VEC__)
#include "../affine_rows.h"
#endif
#include "prepare_cache.h"

namespace KcpShmem {

constexpr uint32_t kScanPayloadFull = 1U;
constexpr uint32_t kScanPayloadEOnly = 2U;
constexpr uint32_t kScanPayloadFullFp16 = 3U;
constexpr uint32_t kScanPayloadEOnlyFp16 = 4U;
constexpr uint32_t kScanPayloadWave0EOnly = 5U;
constexpr uint32_t kScanPayloadEOnlyHalfWave = 6U;
constexpr uint16_t kSlotMetaReady = 10U;
// Carry the fold in the existing deferred summary word. Slots are <32, 32 means no merge.
constexpr uint32_t kScanFolded01 = 1U << 6U;

__aicore__ inline bool IsPayloadEOnly(uint32_t kind)
{
    return kind == kScanPayloadEOnly || kind == kScanPayloadEOnlyFp16 ||
           kind == kScanPayloadWave0EOnly || kind == kScanPayloadEOnlyHalfWave;
}

__aicore__ inline bool IsPayloadFp16(uint32_t kind)
{
    return kind == kScanPayloadFullFp16 || kind == kScanPayloadEOnlyFp16;
}

__aicore__ inline GM_ADDR ScanOutboundBase(const GatherForward& p, bool tailZeroReuse, bool localIsEOnly)
{
    if (!localIsEOnly || tailZeroReuse) {
        return p.Slot(p.window.signals);
    }
    // Middle ranks that transition from full [E|M] to E-only during doubling
    // write their compact E-only prefix into p.State(0..heads-1) to avoid
    // overlapping with Slot(sendSlot) while heads are read in parallel.
    return p.State(0);
}

#if defined(__DAV_C310_VEC__)
__aicore__ inline void SendScanRoundMteOrRdma(
    const GatherForward& p, uint32_t worker, uint32_t lane, bool compute,
    uint32_t distance, uint32_t slot, bool tailForwardReady, bool localIsEOnly, bool& healthy)
{
    KCP_TRACE_SEND_SCOPE(p);
    const uint32_t peer = p.rankToPe[p.rank + distance];
    const bool mte = IsMtePeer(peer);
    if (worker == p.controlWorker && lane == 0 && healthy) {
        auto* credit = p.arena + p.window.free + uint64_t{slot} * kLine;
        healthy = !Wait(p.arena + p.window.received, kError) && Wait(credit, 1U);
        if (healthy) {
            Mark(credit, 0U);
        } else {
            Mark(p.arena + p.window.sent, kError);
        }
    }
    SyncAll<true>();

    GM_ADDR srcBase = ScanOutboundBase(p, tailForwardReady, localIsEOnly);
    const uint32_t headStride = localIsEOnly ? kState : kSummary;
    if (mte) {
        const uint32_t payloadKind = localIsEOnly ? kScanPayloadEOnly : kScanPayloadFull;
        if (compute && !Wait(p.arena + p.window.sent, kError)) {
            PutHeadsMtePingPong(p.Slot(slot), srcBase, 0U, p.heads, headStride, worker, p.workers, lane, peer);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 0 && healthy) {
            Publish(p.arena + p.window.ready + uint64_t{slot} * kLine,
                    p.arena + p.window.staging, p.epoch, peer, payloadKind);
        }
    } else {
        const uint32_t payloadKind = localIsEOnly ? kScanPayloadEOnly : kScanPayloadFull;
        const bool sendOk = !Wait(p.arena + p.window.sent, kError);
        PutRangeNonMteAndPublish(
            p.Slot(slot), srcBase, uint64_t{p.heads} * headStride, peer,
            p.arena + p.window.ready + uint64_t{slot} * kLine,
            p.arena + p.window.staging, p.epoch, payloadKind,
            worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy);
    }
}

__aicore__ inline void UnpackReceivedSlotIfFp16(
    const GatherForward& p, uint32_t worker, uint32_t lane, bool compute,
    uint32_t slot, uint32_t payloadKind)
{
    if (!compute || !IsPayloadFp16(payloadKind)) {
        return;
    }
    const uint32_t headStride = IsPayloadEOnly(payloadKind) ? kState : kSummary;
    const uint32_t laneBytes = headStride / 2U;
    GM_ADDR slotBase = p.Slot(slot);
    for (uint32_t head = worker; head < p.heads; head += p.workers) {
        const uint64_t off = uint64_t{head} * headStride + uint64_t{lane} * laneBytes;
        UnpackSliceFp16InPlace(slotBase, off, laneBytes);
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

__aicore__ inline bool IsWavePipelinedTailSplit(const GatherForward& p)
{
    if (((p.scanFlags & 1U) == 0U) || p.caches.h0 != nullptr || p.segments != 1U ||
        p.heads <= p.workers || p.heads >= 2U * p.workers) {
        return false;
    }
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
    return KcpCache32::TailSplitGroup(p.heads, p.workers, chunks) > 1U;
}

// Wave 1C: r0 sends Full wave [0..workers) to r1 IMMEDIATELY after WindowForward (t ~ 330 us),
// then computes Tail wave [workers..H) overlapped with r1's KcpCachedForward(0..workers),
// and sends Tail wave [workers..H) with ready[window.signals] = epoch!
template<bool Cube, class Compute>
__aicore__ inline void RunWavePipelinedR0(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane, uint32_t sendSlot)
{
    KCP_TRACE_TAG(p, 6U);
    work.ForwardZeroTailFull(sendSlot);
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        bool healthy = true;
        const uint32_t peer = static_cast<uint32_t>(p.rankToPe[p.rank + 1U]);
        const bool mte = IsMtePeer(peer);
        if (worker == p.controlWorker && lane == 0) {
            healthy = !Wait(p.arena + p.window.sent, kError) &&
                      !Wait(p.arena + p.window.received, kError) &&
                      Wait(p.arena + p.window.free, 1U);
            if (healthy) {
                Mark(p.arena + p.window.free, 0U);
            } else {
                Mark(p.arena + p.window.sent, kError);
            }
        }
        SyncAll<true>();
        GM_ADDR srcBase = p.Slot(sendSlot);
        const bool ok = !Wait(p.arena + p.window.sent, kError);
        if (mte) {
            if (ok && worker < p.workers) {
                const uint32_t laneBytes = kState / 2U;
                const uint64_t off = uint64_t{worker} * kState + uint64_t{lane} * laneBytes;
                PutSliceMteParallel(p.Slot(0U) + off, srcBase + off, laneBytes, peer);
                PipeBarrier<PIPE_MTE3>();
            }
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0 && healthy) {
                Publish(p.arena + p.window.ready, p.arena + p.window.staging, p.epoch, peer, kScanPayloadWave0EOnly);
            }
        } else {
            PutRangeNonMteAndPublish(
                p.Slot(0U), srcBase, uint64_t{p.workers} * kState, peer,
                p.arena + p.window.ready, p.arena + p.window.staging, p.epoch, kScanPayloadWave0EOnly,
                worker, lane, p.workers, p.controlWorker, worker < p.workers, ok, healthy);
        }
    }
#endif
    work.ForwardZeroTailTail(sendSlot);
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        const uint32_t peer = static_cast<uint32_t>(p.rankToPe[p.rank + 1U]);
        const bool mte = IsMtePeer(peer);
        const bool ok = !Wait(p.arena + p.window.sent, kError);
        GM_ADDR srcBase = p.Slot(sendSlot);
        SyncAll<true>();
        if (mte) {
            if (ok && worker + p.workers < p.heads) {
                const uint32_t laneBytes = kState / 2U;
                const uint64_t off = uint64_t{worker + p.workers} * kState + uint64_t{lane} * laneBytes;
                PutSliceMteParallel(p.Slot(0U) + off, srcBase + off, laneBytes, peer);
                PipeBarrier<PIPE_MTE3>();
            }
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0 && ok) {
                Publish(p.arena + p.window.ready + uint64_t{p.window.signals} * kLine,
                        p.arena + p.window.staging, p.epoch, peer, kScanPayloadEOnly);
            }
        } else {
            const uint32_t tailHeads = p.heads - p.workers;
            PutRangeNonMteAndPublish(
                p.Slot(0U) + uint64_t{p.workers} * kState,
                srcBase + uint64_t{p.workers} * kState, uint64_t{tailHeads} * kState, peer,
                p.arena + p.window.ready + uint64_t{p.window.signals} * kLine,
                p.arena + p.window.staging, p.epoch, kScanPayloadEOnly,
                worker, lane, p.workers, p.controlWorker, worker < p.workers, ok, ok);
        }
    }
#endif
}

// Early-absorption direct relay for pre == 1 middle ranks (e.g. rank 1 in CP4/CP8/CP64/CP128):
// After PrepareCacheOnly, receives full IEEE FP32 E0 from firstSource (slot 0), runs
// KcpCachedForward(E0) to produce BOTH out AND compact E-only FP32 H2 directly (skipping
// BlockSummary completely!), then broadcasts full FP32 E-only H2 to all doubling targets
// farthest-first (one peer at a time across all 56 AIVs to avoid HCCS egress contention).
template<bool Cube, class Compute>
__aicore__ inline void RunDirectRelayForward(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    KCP_TRACE_TAG(p, 1U);
    const uint32_t post = p.postNumRanks;
    const bool compute = worker < p.workers;
    GM_ADDR directInitState = nullptr;
    GM_ADDR outgoingGm = p.Slot(p.window.signals);
    bool inboundOk = false;
    bool r0WavePiped = false;
#if defined(__DAV_C310_VEC__)
    bool healthy = true;
    bool releasedEarly = false;
    bool directUbMte = false;
    bool sendOk = true;
    constexpr uint32_t kMaxRelayTargets = 8U;
    uint32_t relayPeers[kMaxRelayTargets];
    uint32_t numTargets = 0;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
        // Check if all outgoing doubling targets are intra-node MTE and either:
        // - H <= workers (pure direct-from-UB MTE with zero GM round-trip), OR
        // - workers < H < 2 * workers with tail Split-T (hybrid: full wave [0..workers) direct from kHUb,
        //   tail wave [workers..H) from outgoingGm via UB 64 KiB).
        const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
        const uint32_t chunks = (static_cast<uint32_t>(bounds[1] - bounds[0]) + 31U) / 32U;
        const bool pureUb = (p.heads <= p.workers) && (KcpCache32::TailSplitGroup(p.heads, p.workers, chunks) == 1U);
        const bool hybridUb = (p.caches.h0 == nullptr) && (p.heads > p.workers) && (p.heads < 2U * p.workers) &&
            (KcpCache32::TailSplitGroup(p.heads, p.workers, chunks) > 1U);
        bool allMte = pureUb || hybridUb;
        for (uint32_t distance = 1; distance <= post; distance <<= 1) {
            if (numTargets >= kMaxRelayTargets) {
                allMte = false;
                break;
            }
            const uint32_t peer = static_cast<uint32_t>(p.rankToPe[p.rank + distance]);
            relayPeers[numTargets++] = peer;
            if (!IsMtePeer(peer)) {
                allMte = false;
            }
        }
        directUbMte = allMte && (numTargets > 0);
        if (directUbMte && pureUb) {
            outgoingGm = nullptr;  // Keep H2 resident in kHUb [0..32 KiB).
        }
        KCP_TRACE_WAIT_BEGIN(p, _tDrWait0);
        // Overlap outgoing credit acquisition on lane 0 with incoming E0 wait on lane 1.
        if (directUbMte && worker == p.controlWorker && lane == 0 && healthy) {
            for (uint32_t slot = 0; slot < numTargets && healthy; ++slot) {
                auto* credit = p.arena + p.window.free + uint64_t{slot} * kLine;
                healthy = !Wait(p.arena + p.window.received, kError) && Wait(credit, 1U);
                if (healthy) {
                    Mark(credit, 0U);
                } else {
                    Mark(p.arena + p.window.sent, kError);
                }
            }
        }
        if (worker == p.controlWorker && lane == 1) {
            healthy = LatchScanRound(p, 0U, p.epoch, healthy, 0U);
        }
        SyncAll<true>();
        KCP_TRACE_WAIT_END(p, _tDrWait0);
        sendOk = !Wait(p.arena + p.window.sent, kError);
        const uint32_t kind = ReadSignalKind(ScanLatch(p, 0U), p.epoch);
        inboundOk = (kind != 0U);
        r0WavePiped = (kind == kScanPayloadWave0EOnly) && IsWavePipelinedTailSplit(p);
        if (!inboundOk) {
            // Propagate inbound failure to lane 0 and all workers so no forward,
            // outbound payload, current-epoch READY, or normal credit release occurs.
            healthy = false;
            sendOk = false;
        }
        if (compute) {
            CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
        }
        if (inboundOk) {
            if (kind == kScanPayloadEOnly || kind == kScanPayloadWave0EOnly) {
                directInitState = p.Slot(0U);
            } else {
                UnpackReceivedSlotIfFp16(p, worker, lane, compute, 0U, kind);
                if (compute) {
                    for (uint32_t head = worker; head < p.heads; head += p.workers) {
                        if (IsPayloadEOnly(kind)) {
                            work.SeedStateCompact(0U, head);
                        } else {
                            work.SeedState(0U, head);
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                SyncAll<true>();
                if (worker == p.controlWorker && lane == 1 && healthy) {
                    Publish(p.arena + p.window.free,
                            p.arena + p.window.staging + kLine, 1U, p.rankToPe[p.rank - 1U]);
                }
                releasedEarly = true;
            }
        }
    }
#else
    if constexpr (Cube) {
        if (compute) {
            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
            PipeBarrier<PIPE_ALL>();
            const uint32_t kind = ReadSignalKind(ScanLatch(p, 0U), p.epoch);
            inboundOk = (kind != 0U);
            r0WavePiped = (kind == kScanPayloadWave0EOnly) && IsWavePipelinedTailSplit(p);
            if (inboundOk && (kind == kScanPayloadEOnly || kind == kScanPayloadWave0EOnly)) {
                directInitState = p.Slot(0U);
            }
        }
    }
#endif
    if (compute && inboundOk) {
        if (r0WavePiped) {
            // Wave 1C: Run Full wave [0..workers) immediately when ready[0] arrives,
            // overlapped with r0's Tail wave [workers..H)!
            work.RunCachedFull(0U, true, nullptr, directInitState);
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                KCP_TRACE_SEND_BEGIN(p, _tDrSendW0);
                if (directUbMte) {
                    // Wave 7A: Broadcast Full wave H2[0..workers) directly from kHUb AND publish
                    // ready[slot] with kScanPayloadWave0EOnly immediately so r2/r3 can stream Wave 0
                    // overlapped with r1's Wave 1!
                    const uint32_t laneBytes = kState / 2U;
                    const uint64_t off = uint64_t{worker} * kState + uint64_t{lane} * laneBytes;
                    for (int32_t s = static_cast<int32_t>(numTargets) - 1; s >= 0; --s) {
                        const uint32_t slot = static_cast<uint32_t>(s);
                        const uint32_t peer = relayPeers[slot];
                        if (sendOk && worker < p.workers) {
                            PutUbSliceMteDirect(p.Slot(slot) + off, 0U, laneBytes, peer);
                            PipeBarrier<PIPE_MTE3>();
                        }
                        SyncAll<true>();
                        if (worker == p.controlWorker && lane == 0 && healthy) {
                            PublishMteAtUb(p.arena + p.window.ready + uint64_t{slot} * kLine,
                                           p.epoch, peer, kScanPayloadWave0EOnly, 64 * 1024);
                        }
                    }
                } else {
                    // RDMA fallback: save full wave from kHUb to outgoingGm.
                    constexpr uint32_t d = KcpCache32::kDim;
                    GlobalTensor<float> outGm;
                    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outgoingGm) +
                                          uint64_t{worker} * d * d + lane * (d / 2U) * d);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(outGm, LocalTensor<float>(TPosition::VECCALC, 0, (d / 2U) * d), (d / 2U) * d);
                    PipeBarrier<PIPE_ALL>();
                }
                KCP_TRACE_SEND_END(p, _tDrSendW0);
                // Wait for r0's Tail wave ready[window.signals] == epoch (already arrived!).
                KCP_TRACE_WAIT_BEGIN(p, _tDrWaitW1);
                if (worker == p.controlWorker && lane == 1) {
                    healthy = LatchScanRound(p, p.window.signals, p.epoch, healthy, p.window.signals);
                }
                SyncAll<true>();
                KCP_TRACE_WAIT_END(p, _tDrWaitW1);
                const uint32_t tailKind = ReadSignalKind(ScanLatch(p, p.window.signals), p.epoch);
                if (tailKind == 0U) {
                    inboundOk = false;
                    healthy = false;
                    sendOk = false;
                }
                CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
            }
#else
            if constexpr (Cube) {
                CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                PipeBarrier<PIPE_ALL>();
                const uint32_t tailKind = ReadSignalKind(ScanLatch(p, p.window.signals), p.epoch);
                if (tailKind == 0U) {
                    inboundOk = false;
                }
            }
#endif
            if (inboundOk) {
                work.RunCachedTail(0U, true, outgoingGm, directInitState);
            }
        } else {
#if defined(__DAV_C310_VEC__)
            work.RunCachedSegment(0U, true, outgoingGm, directInitState, directUbMte);
#else
            work.RunCachedSegment(0U, true, outgoingGm, directInitState, false);
#endif
        }
    }
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        if (inboundOk) {
            if (directUbMte) {
                const bool wavePipe = r0WavePiped;
                // Broadcast farthest-first (e.g., r1->r3 then r1->r2) one peer at a time
                // across all 56 AIVs with full IEEE FP32 payload.
                const uint32_t laneBytes = kState / 2U;
                const bool activeHead = compute && (worker < p.heads);
                const uint64_t off = uint64_t{worker} * kState + uint64_t{lane} * laneBytes;
                const bool hasHybridTail = (p.heads > p.workers) && (worker + p.workers < p.heads);
                const uint64_t tailOff = uint64_t{worker + p.workers} * kState + uint64_t{lane} * laneBytes;
                if (p.heads > p.workers) {
                    // Ensure tail-wave workers (subId == pSplit - 1) have drained outgoingGm writes
                    // before workers 0..tailHeads-1 read them for MTE broadcast.
                    SyncAll<true>();
                }
                for (int32_t s = static_cast<int32_t>(numTargets) - 1; s >= 0; --s) {
                    const uint32_t slot = static_cast<uint32_t>(s);
                    const uint32_t peer = relayPeers[slot];
                    if (activeHead && sendOk) {
                        if (!wavePipe) {
                            PutUbSliceMteDirect(p.Slot(slot) + off, 0U, laneBytes, peer);
                        }
                        if (hasHybridTail) {
                            PutSliceMteAtUb(p.Slot(slot) + tailOff, outgoingGm + tailOff,
                                            64U * 1024U, laneBytes, peer);
                        }
                        // R08: PutUbSliceMteDirect drains MTE3_S; SyncAll + control-lane PublishMteAtUb
                        // performs the single quiet without 56x RoCE CQ polling amplification.
                        PipeBarrier<PIPE_MTE3>();
                    }
                    SyncAll<true>();
                    if (worker == p.controlWorker && lane == 0 && healthy) {
                        // Use UB offset 64 KiB so kHUb [0..32 KiB) stays intact for the next peer.
                        // When wavePipe is active, Wave 0 already published ready[slot] with kScanPayloadWave0EOnly;
                        // Wave 1 publishes ready[signals + slot] with kScanPayloadEOnly.
                        const uint32_t readySlot = wavePipe ? (p.window.signals + slot) : slot;
                        PublishMteAtUb(p.arena + p.window.ready + uint64_t{readySlot} * kLine,
                                       p.epoch, peer, kScanPayloadEOnly, 64 * 1024);
                    }
                }
            } else {
                // Farthest-first fallback (H > workers or cross-node RDMA).
                uint32_t maxSlot = 0;
                uint32_t maxDist = 1;
                while ((maxDist << 1U) <= post) {
                    maxDist <<= 1U;
                    ++maxSlot;
                }
                for (int32_t s = static_cast<int32_t>(maxSlot); s >= 0; --s) {
                    const uint32_t slot = static_cast<uint32_t>(s);
                    const uint32_t distance = 1U << slot;
                    SendScanRoundMteOrRdma(p, worker, lane, compute, distance, slot, true, true, healthy);
                }
            }
            if (!releasedEarly && worker == p.controlWorker && lane == 1 && healthy) {
                Publish(p.arena + p.window.free,
                        p.arena + p.window.staging + kLine, 1U, p.rankToPe[p.rank - 1U]);
                releasedEarly = true;
            }
        }
        if (worker == p.controlWorker && lane == 0) {
            Mark(p.arena + p.window.sent, (healthy && inboundOk) ? p.epoch : kError);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 1) {
            const bool sent = Wait(p.arena + p.window.sent, p.epoch);
            Mark(p.arena + p.window.completed, (sent && healthy && inboundOk) ? p.epoch : kError);
        }
    }
#endif
}

// Wave 14: Generalized Topology-Agnostic Multi-Wave Streaming for Single-Node CP2..CP8.
// Eliminates all hardcoded (ranks == 4, H <= 4*W, H >= W, chunks <= 128) restrictions:
// - Arbitrary single-node CP2..CP8 (groupSize = localRank + 1 + postNumRanks, 2 <= groupSize <= 8)
// - Arbitrary H = 1..128 (H < W SubWave pSplit, H == W L2 half-wave, W < H <= 4W, H > 4W via ready[w])
// - Arbitrary T via rolling PrepareCache (prepareCacheHeads <= heads)
// - Globally agreed protocol: IsMultiWaveStream depends ONLY on rank-invariant fields; half-wave split
//   is carried on the wire via kScanPayloadEOnlyHalfWave in ready[0] so packed r0/r_{K-1} NEVER deadlock!
__aicore__ inline bool IsMultiWaveStream(const GatherForward& p)
{
    // D14: Strictly limit O(P) linear wave streaming to P <= 4 (CP2/CP4); all P >= 8 use O(log P).
    if (p.relativeScores || ((p.scanFlags & 1U) == 0U) || ((p.wavePlan & 1U) == 0U)) {
        return false;
    }
    const uint32_t localRank = p.rank - p.firstSource;
    const uint32_t groupSize = localRank + 1U + p.postNumRanks;
    if (groupSize < 2U || groupSize > 4U || p.workers == 0U || p.heads == 0U) {
        return false;
    }
    if (localRank != 0U && p.postNumRanks != 0U && p.segments != 1U) {
        return false;
    }
    return true;
}

template<bool Cube, class Compute>
__aicore__ inline void RunMultiWaveStream(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    KCP_TRACE_TAG(p, 2U);
    const uint32_t W = p.workers;
    const uint32_t fullWaves = p.heads / W;
    const uint32_t hBase = fullWaves * W;
    const uint32_t tailHeads = p.heads - hBase;
    const uint32_t localRank = p.rank - p.firstSource;
    const bool hasPrev = (localRank > 0U);
    const bool hasNext = (p.postNumRanks > 0U);
    const uint32_t activeSeg = (!hasPrev) ? (p.segments - 1U) : 0U;
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t chunks = (static_cast<uint32_t>(bounds[activeSeg + 1U] - bounds[activeSeg]) + 31U) / 32U;
    const uint32_t pSplit = (p.segments == 1U && p.caches.h == nullptr)
        ? KcpCache32::TailSplitGroup(p.heads, W, chunks) : 1U;
    const bool tailSplit = (tailHeads > 0U) && (pSplit > 1U);
    const bool allowLookahead = ((p.wavePlan & 4U) != 0U);
    const bool fullCacheResides = (p.CacheHeads() == p.heads);

    const uint32_t signals = p.window.signals;
    const uint32_t sendSlot = signals;
    const uint32_t maxReadyWaves = 4U * signals;
    const uint32_t rawWaves = fullWaves + (tailHeads > 0U ? 1U : 0U);
    const uint32_t numWaves = (rawWaves <= maxReadyWaves) ? rawWaves : maxReadyWaves;

    // Protocol-driven L2-aware half-wave split (host wavePlan bit 1 sets L2 eligibility;
    // r0 decides r0Hybrid and tags ready[0] with kScanPayloadEOnlyHalfWave so all ranks agree!).
    const bool hostHalfWave = ((p.wavePlan & 2U) != 0U);
    const bool localCanHalfSplit = hostHalfWave && (p.segments == 1U) && (p.caches.h == nullptr) &&
        (!hasPrev || p.prepareCacheChunks != 0U) &&
        (chunks >= 16U) && ((W % 2U) == 0U) && (fullWaves == 1U) &&
        (maxReadyWaves >= (2U + (tailHeads > 0U ? 1U : 0U)));
    const bool r0Hybrid = localCanHalfSplit && (tailHeads == 0U || (tailSplit && p.prepareCacheChunks != 0U));
    const bool compute = worker < W;
    bool inboundOk = true;

#if defined(__DAV_C310_VEC__)
    bool healthy = true;
    bool sendOk = true;
    uint32_t nextPeer = 0U;
    bool nextIsMte = false;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
        if (hasNext) {
            nextPeer = static_cast<uint32_t>(p.rankToPe[p.rank + 1U]);
            nextIsMte = IsMtePeer(nextPeer);
        }
    }
#endif

    // First rank in group (localRank == 0): compute & stream each wave immediately to next rank!
    if (!hasPrev) {
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            KCP_TRACE_SEND_SCOPE(p);
            if (worker == p.controlWorker && lane == 0 && healthy) {
                healthy = !Wait(p.arena + p.window.received, kError) && Wait(p.arena + p.window.free, 1U);
                if (healthy) {
                    Mark(p.arena + p.window.free, 0U);
                } else {
                    Mark(p.arena + p.window.sent, kError);
                }
            }
            SyncAll<true>();
            sendOk = !Wait(p.arena + p.window.sent, kError);
        }
#endif
        if (r0Hybrid) {
            const uint32_t halfW = W / 2U;
            if (compute) {
                work.ForwardZeroTailWave(sendSlot, 0U, W, activeSeg);
            }
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                KCP_TRACE_SEND_SCOPE(p);
                GM_ADDR srcBase = p.Slot(sendSlot);
                const uint32_t laneBytes = kState / 2U;
                for (uint32_t hw = 0U; hw < 2U; ++hw) {
                    const uint32_t hBegin = hw * halfW;
                    const uint32_t kind = (hw == 0U) ? kScanPayloadEOnlyHalfWave : kScanPayloadEOnly;
                    if (nextIsMte) {
                        if (sendOk && compute && worker >= hBegin && worker < hBegin + halfW) {
                            const uint64_t off = uint64_t{worker} * kState + uint64_t{lane} * laneBytes;
                            PutSliceMteParallel(p.Slot(0U) + off, srcBase + off, laneBytes, nextPeer);
                            PipeBarrier<PIPE_MTE3>();
                        }
                        SyncAll<true>();
                        if (worker == p.controlWorker && lane == 0 && healthy) {
                            Publish(p.arena + p.window.ready + uint64_t{hw} * kLine,
                                    p.arena + p.window.staging, p.epoch, nextPeer, kind);
                        }
                    } else {
                        SyncAll<true>();
                        const uint64_t byteOff = uint64_t{hBegin} * kState;
                        PutRangeNonMteAndPublish(
                            p.Slot(0U) + byteOff, srcBase + byteOff, uint64_t{halfW} * kState, nextPeer,
                            p.arena + p.window.ready + uint64_t{hw} * kLine,
                            p.arena + p.window.staging, p.epoch, kind,
                            worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy);
                    }
                }
            }
#endif
            if (tailHeads > 0U) {
                if (compute) {
                    work.ForwardZeroTailTail(sendSlot);
                }
#if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    KCP_TRACE_SEND_SCOPE(p);
                    GM_ADDR srcBase = p.Slot(sendSlot);
                    SyncAll<true>();
                    if (nextIsMte) {
                        if (sendOk && compute && worker < tailHeads) {
                            const uint32_t laneBytes = kState / 2U;
                            const uint64_t off = uint64_t{W + worker} * kState + uint64_t{lane} * laneBytes;
                            PutSliceMteParallel(p.Slot(0U) + off, srcBase + off, laneBytes, nextPeer);
                            PipeBarrier<PIPE_MTE3>();
                        }
                        SyncAll<true>();
                        if (worker == p.controlWorker && lane == 0 && healthy) {
                            Publish(p.arena + p.window.ready + uint64_t{2U} * kLine,
                                    p.arena + p.window.staging, p.epoch, nextPeer, kScanPayloadEOnly);
                        }
                    } else {
                        const uint64_t byteOff = uint64_t{W} * kState;
                        PutRangeNonMteAndPublish(
                            p.Slot(0U) + byteOff, srcBase + byteOff, uint64_t{tailHeads} * kState, nextPeer,
                            p.arena + p.window.ready + uint64_t{2U} * kLine,
                            p.arena + p.window.staging, p.epoch, kScanPayloadEOnly,
                            worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy);
                    }
                }
#endif
            }
        } else for (uint32_t w = 0U; w < numWaves; ++w) {
            const bool isLast = (w + 1U == numWaves);
            const uint32_t hBegin = w * W;
            const uint32_t hEnd = isLast ? p.heads : (w + 1U) * W;
            const bool isPureTail = (hBegin == hBase) && (tailHeads > 0U);
            if (compute) {
                if (isPureTail && tailSplit && p.prepareCacheChunks != 0U) {
                    work.ForwardZeroTailTail(sendSlot);
                } else {
                    work.ForwardZeroTailWave(sendSlot, hBegin, hEnd, activeSeg);
                }
            }
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                KCP_TRACE_SEND_SCOPE(p);
                GM_ADDR srcBase = p.Slot(sendSlot);
                if (nextIsMte) {
                    if (isPureTail && tailSplit && p.prepareCacheChunks != 0U) {
                        SyncAll<true>();
                    }
                    if (sendOk && compute) {
                        const uint32_t laneBytes = kState / 2U;
                        for (uint32_t h = hBegin + worker; h < hEnd; h += W) {
                            const uint64_t off = uint64_t{h} * kState + uint64_t{lane} * laneBytes;
                            PutSliceMteParallel(p.Slot(0U) + off, srcBase + off, laneBytes, nextPeer);
                        }
                        PipeBarrier<PIPE_MTE3>();
                    }
                    SyncAll<true>();
                    if (worker == p.controlWorker && lane == 0 && healthy) {
                        Publish(p.arena + p.window.ready + uint64_t{w} * kLine,
                                p.arena + p.window.staging, p.epoch, nextPeer, kScanPayloadEOnly);
                    }
                } else {
                    SyncAll<true>();
                    const uint64_t byteOff = uint64_t{hBegin} * kState;
                    PutRangeNonMteAndPublish(
                        p.Slot(0U) + byteOff, srcBase + byteOff, uint64_t{hEnd - hBegin} * kState, nextPeer,
                        p.arena + p.window.ready + uint64_t{w} * kLine,
                        p.arena + p.window.staging, p.epoch, kScanPayloadEOnly,
                        worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy);
                }
            }
#endif
        }
        if (compute && p.segments > 1U) {
            for (uint32_t seg = 0U; seg + 1U < p.segments; ++seg) {
                work.RunSegment(seg, false);
            }
        }
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            if (worker == p.controlWorker && lane == 0) {
                Mark(p.arena + p.window.sent, healthy ? p.epoch : kError);
            }
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 1) {
                const bool sent = Wait(p.arena + p.window.sent, p.epoch);
                Mark(p.arena + p.window.completed, (sent && healthy) ? p.epoch : kError);
            }
        }
#endif
        return;
    }

    // Downstream ranks (localRank >= 1): run purely-local trailing segments on last rank upfront,
    // then overlap wave 0 PrepareCache (and optional lookahead / half-sub-summaries) with upstream!
    if (compute && !hasNext && p.segments > 1U) {
        for (uint32_t seg = 1U; seg < p.segments; ++seg) {
            work.RunSegment(seg, false);
        }
    }
    bool hybridTailCachePrepped = false;
    bool tailPrepared = false;
    if (compute) {
        if (fullWaves > 0U) {
            const uint32_t w0End = (numWaves == 1U) ? p.heads : W;
            work.PrepareCacheWave(0U, w0End);
            if (localCanHalfSplit) {
                work.PrepareHalfSubSummaries(0U);
                if (localRank >= 2U && tailSplit && fullCacheResides) {
                    work.PrepareCacheTailOnlyNoSummary();
                    hybridTailCachePrepped = true;
                }
            }
        } else {
            // H < W (e.g. TP4/TP8): fullWaves == 0, single wave of tailHeads == H using pSplit cores/head!
            if (tailSplit) {
                work.PrepareCacheTailWave();
            } else {
                work.PrepareCacheWave(0U, p.heads);
            }
            tailPrepared = true;
        }
    }
    const bool lastLookahead = !localCanHalfSplit && (!hasNext || localRank >= 1U) && allowLookahead && (numWaves >= 2U) && (fullWaves >= 2U);
    uint32_t nextPrepWave = 1U;
    if (lastLookahead) {
        if (compute) {
            const uint32_t w1End = (numWaves == 2U) ? p.heads : (2U * W);
            work.PrepareCacheWave(W, w1End);
        }
        nextPrepWave = 2U;
    } else if (!localCanHalfSplit && fullCacheResides && localRank >= 2U && fullWaves > 0U && tailHeads > 0U && numWaves == rawWaves) {
        if (compute) {
            if (tailSplit) {
                work.PrepareCacheTailWave();
            } else {
                work.PrepareCacheWave(hBase, p.heads);
            }
        }
        tailPrepared = true;
    }

    bool wireHalfWave = false;
    uint32_t execWaves = numWaves;
    const uint32_t halfW = W / 2U;
    for (uint32_t w = 0U; w < execWaves; ++w) {
        if (w > 0U && compute) {
            const bool isTailPre = wireHalfWave ? (tailHeads > 0U && w == 2U) : (w == fullWaves && w + 1U == numWaves && tailHeads > 0U);
            if (!lastLookahead && !(isTailPre && tailPrepared)) {
                if (wireHalfWave) {
                    if (isTailPre) {
                        if (tailSplit) {
                            if (hybridTailCachePrepped) {
                                work.PrepareTailSummaries();
                            } else {
                                work.PrepareCacheTailWave();
                            }
                        } else {
                            work.PrepareCacheWave(hBase, p.heads);
                        }
                    }
                } else {
                    if (isTailPre && tailSplit) {
                        if (hybridTailCachePrepped) {
                            work.PrepareTailSummaries();
                        } else {
                            work.PrepareCacheTailWave();
                        }
                    } else {
                        const uint32_t pBegin = w * W;
                        const uint32_t pEnd = (w + 1U == numWaves) ? p.heads : (w + 1U) * W;
                        work.PrepareCacheWave(pBegin, pEnd);
                    }
                }
            }
        }

        uint32_t recvKind = 0U;
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            KCP_TRACE_WAIT_BEGIN(p, _tMwWait);
            if (w == 0U && hasNext && worker == p.controlWorker && lane == 0 && healthy) {
                healthy = !Wait(p.arena + p.window.received, kError) && Wait(p.arena + p.window.free, 1U);
                if (healthy) {
                    Mark(p.arena + p.window.free, 0U);
                } else {
                    Mark(p.arena + p.window.sent, kError);
                }
            }
            if (worker == p.controlWorker && lane == 1) {
                healthy = LatchScanRound(p, w, p.epoch, healthy, w);
            }
            SyncAll<true>();
            KCP_TRACE_WAIT_END(p, _tMwWait);
            if (w == 0U) {
                sendOk = !Wait(p.arena + p.window.sent, kError);
            }
            recvKind = ReadSignalKind(ScanLatch(p, w), p.epoch);
            if (recvKind == 0U) {
                inboundOk = false;
                healthy = false;
                sendOk = false;
            }
            if (compute) {
                CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
            }
        }
#else
        if constexpr (Cube) {
            if (compute) {
                CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                PipeBarrier<PIPE_ALL>();
                recvKind = ReadSignalKind(ScanLatch(p, w), p.epoch);
                if (recvKind == 0U) {
                    inboundOk = false;
                }
            }
        }
#endif
        if (!inboundOk) {
            break;
        }
        if (w == 0U) {
            wireHalfWave = (recvKind == kScanPayloadEOnlyHalfWave);
            execWaves = wireHalfWave ? (2U + (tailHeads > 0U ? 1U : 0U)) : numWaves;
        }

        const bool isLastWave = (w + 1U == execWaves);
        const bool isPureTail = wireHalfWave
            ? (tailHeads > 0U && w == 2U)
            : (w == fullWaves && isLastWave && tailHeads > 0U);
        const uint32_t hBegin = wireHalfWave ? (isPureTail ? W : w * halfW) : (w * W);
        const uint32_t hEnd = wireHalfWave ? (isPureTail ? p.heads : (w + 1U) * halfW) : (isLastWave ? p.heads : (w + 1U) * W);
        const bool useHalfSplit = wireHalfWave && !isPureTail && localCanHalfSplit;
        const bool directUbRelay = (hEnd - hBegin) <= W;

        if (compute) {
            if (isPureTail && tailSplit) {
                work.RunCachedTail(0U, true, hasNext ? p.Slot(sendSlot) : nullptr, p.Slot(0U));
            } else if (useHalfSplit) {
#if defined(__DAV_C310_VEC__)
                GM_ADDR waveOut = (!hasNext || nextIsMte) ? nullptr : p.Slot(sendSlot);
#else
                GM_ADDR waveOut = nullptr;
#endif
                work.RunCachedHalfWave(0U, true, hBegin, hEnd, hBegin, waveOut, p.Slot(0U));
            } else {
#if defined(__DAV_C310_VEC__)
                GM_ADDR waveOut = (!hasNext || (nextIsMte && directUbRelay)) ? nullptr : p.Slot(sendSlot);
#else
                GM_ADDR waveOut = nullptr;
#endif
                work.RunCachedWave(0U, true, hBegin, hEnd, waveOut, p.Slot(0U));
            }
        }

#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            if (hasNext) {
                KCP_TRACE_SEND_SCOPE(p);
                const uint32_t fwdKind = (w == 0U && wireHalfWave) ? kScanPayloadEOnlyHalfWave : kScanPayloadEOnly;
                const uint32_t laneBytes = kState / 2U;
                if (nextIsMte) {
                    if (isPureTail && tailSplit) {
                        SyncAll<true>();
                        if (sendOk && compute && worker < tailHeads) {
                            const uint64_t off = uint64_t{hBegin + worker} * kState + uint64_t{lane} * laneBytes;
                            PutSliceMteAtUb(p.Slot(0U) + off, p.Slot(sendSlot) + off,
                                            64U * 1024U, laneBytes, nextPeer);
                            PipeBarrier<PIPE_MTE3>();
                        }
                    } else if (useHalfSplit) {
                        const uint32_t tailIdx = worker / 2U;
                        const uint32_t subId = worker & 1U;
                        if (sendOk && compute && tailIdx < (hEnd - hBegin) && subId == 1U) {
                            const uint64_t subOff = uint64_t{hBegin + tailIdx} * kState + uint64_t{lane} * laneBytes;
                            PutUbSliceMteDirect(p.Slot(0U) + subOff, 0U, laneBytes, nextPeer);
                            PipeBarrier<PIPE_MTE3>();
                        }
                    } else if (directUbRelay) {
                        if (sendOk && compute && worker < (hEnd - hBegin)) {
                            const uint64_t off = uint64_t{hBegin + worker} * kState + uint64_t{lane} * laneBytes;
                            PutUbSliceMteDirect(p.Slot(0U) + off, 0U, laneBytes, nextPeer);
                            PipeBarrier<PIPE_MTE3>();
                        }
                    } else {
                        SyncAll<true>();
                        if (sendOk && compute) {
                            for (uint32_t h = hBegin + worker; h < hEnd; h += W) {
                                const uint64_t off = uint64_t{h} * kState + uint64_t{lane} * laneBytes;
                                PutSliceMteAtUb(p.Slot(0U) + off, p.Slot(sendSlot) + off,
                                                64U * 1024U, laneBytes, nextPeer);
                            }
                            PipeBarrier<PIPE_MTE3>();
                        }
                    }
                    SyncAll<true>();
                    if (worker == p.controlWorker && lane == 0 && healthy) {
                        PublishMteAtUb(p.arena + p.window.ready + uint64_t{w} * kLine,
                                       p.epoch, nextPeer, fwdKind, 64 * 1024);
                    }
                } else {
                    SyncAll<true>();
                    const uint64_t byteOff = uint64_t{hBegin} * kState;
                    PutRangeNonMteAndPublish(
                        p.Slot(0U) + byteOff, p.Slot(sendSlot) + byteOff, uint64_t{hEnd - hBegin} * kState, nextPeer,
                        p.arena + p.window.ready + uint64_t{w} * kLine,
                        p.arena + p.window.staging, p.epoch, fwdKind,
                        worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy);
                }
            }
        }
#endif
        if (compute && lastLookahead && !wireHalfWave && nextPrepWave < numWaves) {
            const uint32_t pw = nextPrepWave++;
            const bool pIsPureTail = (pw == fullWaves) && (pw + 1U == numWaves) && (tailHeads > 0U);
            if (pIsPureTail && tailSplit) {
                work.PrepareCacheTailWave();
            } else {
                const uint32_t pBegin = pw * W;
                const uint32_t pEnd = (pw + 1U == numWaves) ? p.heads : (pw + 1U) * W;
                work.PrepareCacheWave(pBegin, pEnd);
            }
        }
    }

#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        if (worker == p.controlWorker && lane == 0) {
            Mark(p.arena + p.window.sent, (healthy && inboundOk) ? p.epoch : kError);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 1) {
            if (healthy && inboundOk) {
                Publish(p.arena + p.window.free,
                        p.arena + p.window.staging + kLine, 1U, p.rankToPe[p.rank - 1U]);
            }
            const bool sent = Wait(p.arena + p.window.sent, p.epoch);
            Mark(p.arena + p.window.completed, (sent && healthy && inboundOk) ? p.epoch : kError);
        }
    }
#endif
}

// High-throughput O(log R) doubling scan for Ascend 950PR pure inference:
// 1. All active AIVs (up to 56 on 950PR) push their own head slices in parallel
//    over SHMEM MTE using full IEEE FP32 payloads (kScanPayloadFull = 1 for [E|M],
//    kScanPayloadEOnly = 2 for compact E-only), with automatic FP32 RDMA fallback
//    for cross-node peers up to CP128.
// 2. Dynamic E-only absorption via ready[slot] payloadKind word (word0 == epoch,
//    word1 == payloadKind): whenever any slot arrives E-only (including early-absorbed
//    H2 from pre==1 directRelay), downstream ranks stop composing/seeding at the
//    earliest E-only slot automatically. Protocol state localIsEOnly is updated
//    uniformly on both compute and dedicated control workers.
template<bool Cube, class Compute>
__aicore__ inline GM_ADDR RunFastScanForward(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane,
    bool tailForwardReady, bool allowDirectInit, bool& deferredRelease, bool& healthyOut,
    bool& ranPackedMiddleOut, bool& preparedSeg0Out,
    uint32_t& wave0SlotOut, uint32_t& wave0SummarySlotOut)
{
    KCP_TRACE_TAG(p, 3U);
    const uint32_t pre = p.rank - p.firstSource;
    const uint32_t post = p.postNumRanks;
    const uint32_t limit = pre > post ? pre : post;
    const bool compute = worker < p.workers;

    bool localIsEOnly = tailForwardReady;
    bool inboundOk = true;
    uint32_t receivedRounds = 0;
    uint32_t firstEOnlySlot = 32U;
    uint32_t wave0StreamSlot = 32U;
    deferredRelease = false;
    ranPackedMiddleOut = false;
    preparedSeg0Out = false;
    wave0SlotOut = 32U;
    wave0SummarySlotOut = 32U;
    GM_ADDR directInitState = nullptr;

#if defined(__DAV_C310_VEC__)
    bool healthy = true;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
    }
#endif

    // Wave 3 (Packed middle-segment async overlap):
    // On a packed seam rank (segments > 1, pre > 0, post > 0), outgoing E_tail from segment S-1
    // never depends on incoming pre states. Send all outbound rounds immediately, then overlap
    // independent middle segments 1..S-2 and segment 0 PrepareCache (if seg0 >= 64 tokens)
    // with the upstream pre wait before draining incoming slots.
    const bool packedSeamOverlap = (p.segments > 1U) && (pre > 0U) && (post > 0U) && tailForwardReady;
    if (packedSeamOverlap) {
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            for (uint32_t distance = 1, slot = 0; distance <= post; distance <<= 1, ++slot) {
                SendScanRoundMteOrRdma(p, worker, lane, compute, distance, slot,
                                       true, true, healthy);
            }
        }
#endif
        if (compute) {
            for (uint32_t seg = 1U; seg + 1U < p.segments; ++seg) {
                work.RunSegment(seg, false);
            }
            const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
            const uint32_t seg0Len = static_cast<uint32_t>(bounds[1] - bounds[0]);
            if (p.prepareCacheChunks != 0U && p.caches.h0 == nullptr && seg0Len >= 64U) {
                work.PrepareCacheOnly();
                work.PrepareTailSummaries();
                preparedSeg0Out = true;
            }
        }
        ranPackedMiddleOut = true;
    }

    // Wave 57-lite (expB): directRelay is disabled, so r0->r2 MUST NOT be skipped.
    const bool skipR0ToR2 = false;
    const bool skipR0Round0 = (pre == 0U) && tailForwardReady && IsWavePipelinedTailSplit(p);
    bool preComposed01 = false;
    for (uint32_t distance = 1, slot = 0; distance <= limit; distance <<= 1, ++slot) {
        const bool doSend = !packedSeamOverlap && (distance <= post) &&
            !(skipR0Round0 && distance == 1U) &&
            !(skipR0ToR2 && pre == 0U && distance == 2U);
        const bool doRecv = (distance <= pre) && !(skipR0ToR2 && pre == 2U && distance == 2U);
        // Decouple protocol state transition from compute gating so a dedicated
        // control worker group (worker >= p.workers) stays in lockstep with compute workers.
        const bool protocolCompose = doRecv && (p.segments == 1) && (distance <= post / 2U);

#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            if (doSend) {
                SendScanRoundMteOrRdma(p, worker, lane, compute, distance, slot,
                                       tailForwardReady, localIsEOnly, healthy);
                if (doRecv) {
                    KCP_TRACE_WAIT_SCOPE(p);
                    if (worker == p.controlWorker && lane == 1) {
                        healthy = LatchScanRound(p, slot, p.epoch, healthy, slot);
                    }
                    SyncAll<true>();
                }
            } else if (doRecv) {
                KCP_TRACE_WAIT_SCOPE(p);
                if (worker == p.controlWorker && lane == 1) {
                    healthy = LatchScanRound(p, slot, p.epoch, healthy, slot);
                }
                SyncAll<true>();
            }
        }
#endif

        uint32_t recvKind = 0U;
        if (doRecv) {
            ++receivedRounds;
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                recvKind = ReadSignalKind(ScanLatch(p, slot), p.epoch);
                if (recvKind == 0U) {
                    inboundOk = false;
                    healthy = false;
                } else if (firstEOnlySlot >= slot) {
                    UnpackReceivedSlotIfFp16(p, worker, lane, compute, slot, recvKind);
                }
                if (compute) {
                    CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
                }
            }
#else
            if constexpr (Cube) {
                if (compute) {
                    CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                    CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                    PipeBarrier<PIPE_ALL>();
                    recvKind = ReadSignalKind(ScanLatch(p, slot), p.epoch);
                    if (recvKind == 0U) {
                        inboundOk = false;
                    }
                }
            }
#endif
        }

        const bool slotEOnly = doRecv && inboundOk && IsPayloadEOnly(recvKind);
        if (doRecv && inboundOk && recvKind == kScanPayloadWave0EOnly) {
            // Self-describing 2-wave protocol (Wave 7A):
            // Stream Wave 0 immediately if this slot is the active E-only boundary and does not
            // need full-head protocolCompose; otherwise drain Wave 1 ready[signals + slot] right now
            // so credit release never races with sender's Wave 1 write.
            const bool canStreamThisSlot = allowDirectInit && !protocolCompose &&
                (firstEOnlySlot >= slot) && IsWavePipelinedTailSplit(p);
            if (canStreamThisSlot) {
                wave0StreamSlot = slot;
            } else {
#if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    KCP_TRACE_WAIT_BEGIN(p, _tFsWaitTail);
                    if (worker == p.controlWorker && lane == 1) {
                        healthy = LatchScanRound(p, p.window.signals + slot, p.epoch, healthy, p.window.signals + slot);
                    }
                    SyncAll<true>();
                    KCP_TRACE_WAIT_END(p, _tFsWaitTail);
                    const uint32_t tailKind = ReadSignalKind(ScanLatch(p, p.window.signals + slot), p.epoch);
                    if (tailKind == 0U) {
                        inboundOk = false;
                        healthy = false;
                    }
                    if (compute) {
                        CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
                    }
                }
#else
                if constexpr (Cube) {
                    if (compute) {
                        CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                        CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                        PipeBarrier<PIPE_ALL>();
                        const uint32_t tailKind = ReadSignalKind(ScanLatch(p, p.window.signals + slot), p.epoch);
                        if (tailKind == 0U) {
                            inboundOk = false;
                        }
                    }
                }
#endif
            }
        }
        if (slotEOnly && inboundOk && slot < firstEOnlySlot) {
            firstEOnlySlot = slot;
        }
        if (protocolCompose && !localIsEOnly && inboundOk) {
            if (slotEOnly) {
                if (compute) {
                    for (uint32_t head = worker; head < p.heads; head += p.workers) {
                        work.ScanApplyEOnlyCompose(slot, head);
                    }
                }
                localIsEOnly = true;
            } else if (compute) {
                work.ScanApplyComposeBatch(slot, 0U, p.heads);
            }
        } else if (doRecv && inboundOk && !protocolCompose && slot == 1U &&
                   firstEOnlySlot > 1U && (4U <= pre) && (p.segments == 1U) && (post <= 1U)) {
            // Hide Slot(0) = Slot(0) o Slot(1) (e.g. S_6 o S_45 on r7, S_5 o S_34 on r6)
            // during the dead wait before dist=4 arrives from upstream!
            if (compute) {
                for (uint32_t head = worker; head < p.heads; head += p.workers) {
                    work.ComposeSlotPair(1U, 0U, head);
                }
            }
            preComposed01 = true;
        }
    }

    const bool useDirectSlot0 = allowDirectInit && inboundOk && receivedRounds != 0 && firstEOnlySlot == 0U;
    const bool useWave0StreamMerge = allowDirectInit && inboundOk && receivedRounds != 0 &&
        firstEOnlySlot > 0U && firstEOnlySlot < receivedRounds && wave0StreamSlot == firstEOnlySlot;
    if (useDirectSlot0) {
        // Slot 0 already holds exact compact FP32 H0 (e.g., H2 from r1 on r2):
        // skip SeedStateCompact and read Slot(0) directly in KcpCachedForward,
        // then release credits right after KcpCachedForward finishes.
        directInitState = p.Slot(0U);
        deferredRelease = true;
        if (wave0StreamSlot == 0U) {
            wave0SlotOut = 0U;
        }
    } else if (useWave0StreamMerge) {
        // Wave 7A (r3 on CP4 / r5 on CP8): merge Wave 0 [0..hBase) immediately while Wave 1
        // is still in flight, deferring Wave 1 merge + credit release until after RunCachedFull!
        const uint32_t hBase = (p.heads / p.workers) * p.workers;
        // Slot 0 already includes slot 1 after precomposition. Use the same start for both waves.
        const uint32_t summarySlot = firstEOnlySlot - 1U - uint32_t{preComposed01 && firstEOnlySlot == 2U};
        if (compute) {
            for (uint32_t head = worker; head < hBase; head += p.workers) {
                work.ApplyScanDirectFromCompactSlot(firstEOnlySlot, summarySlot, head);
                for (uint32_t s = summarySlot; s > 0U; --s) {
                    if (preComposed01 && (s - 1U) == 1U) {
                        continue;
                    }
                    work.template ScanApply<false>(s - 1U, head);
                }
            }
        }
        deferredRelease = true;
        wave0SlotOut = firstEOnlySlot;
        wave0SummarySlotOut = summarySlot | (preComposed01 ? kScanFolded01 : 0U);
    } else if (compute && inboundOk && receivedRounds != 0) {
        const uint32_t seedSlot = firstEOnlySlot < receivedRounds ? firstEOnlySlot : (receivedRounds - 1U);
        const bool seedCompact = firstEOnlySlot < receivedRounds;
        for (uint32_t head = worker; head < p.heads; head += p.workers) {
            if (preComposed01 && seedCompact && seedSlot == 2U) {
                work.ApplyScanDirectFromCompactSlot(2U, 0U, head);
            } else if (seedCompact && seedSlot >= 1U) {
                work.ApplyScanDirectFromCompactSlot(seedSlot, seedSlot - 1U, head);
                for (uint32_t s = seedSlot - 1U; s > 0U; --s) {
                    if (preComposed01 && (s - 1U) == 1U) {
                        continue;
                    }
                    work.template ScanApply<false>(s - 1U, head);
                }
            } else {
                if (seedCompact) {
                    work.template SeedStateCompact<true>(seedSlot, head);
                } else {
                    work.template SeedState<true>(seedSlot, head);
                }
                for (uint32_t s = seedSlot; s > 0; --s) {
                    if (preComposed01 && (s - 1U) == 1U) {
                        continue;
                    }
                    work.template ScanApply<false>(s - 1U, head);
                }
            }
        }
    }

#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        if (worker == p.controlWorker && lane == 0) {
            Mark(p.arena + p.window.sent, (healthy && inboundOk) ? p.epoch : kError);
        }
        // A lane-local send error is reported through sent, never a MIX branch.
        healthyOut = inboundOk;
        if (!deferredRelease) {
            KCP_TRACE_SEND_SCOPE(p);
            // All readers have finished with received slots before returning credits.
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 1) {
                ScanRelease(p, pre, healthy && inboundOk);
            }
        }
    }
#else
    healthyOut = inboundOk;
#endif
    return directInitState;
}

// Wave 4 (CP64/CP128 Hierarchical Striped Inter-Node RoCE):
// Check whether the current batch satisfies the 3-stage Striped Hierarchical Scan preconditions.
__aicore__ inline bool CanRunHierarchicalScan(const GatherForward& p)
{
    if (p.exchangeMode != kExchangeHierarchicalScan) {
        return false;
    }
    const uint32_t pre = p.rank - p.firstSource;
    if (pre + 1U + p.postNumRanks != p.ranks) {
        return false;
    }
    if (pre != 0U && p.postNumRanks != 0U && p.segments != 1U) {
        return false;
    }
    uint32_t localWorld = (p.scanFlags >> 8U) & 0xFFU;
    if (localWorld == 0U && p.ranks >= 16U) {
        localWorld = 8U;
    }
    if (localWorld < 2U || (localWorld & (localWorld - 1U)) != 0U) {
        return false;
    }
    if (p.ranks < 2U * localWorld || (p.ranks % localWorld) != 0U || p.heads == 0U) {
        return false;
    }
    const uint32_t numNodes = p.ranks / localWorld;
    return numNodes >= 2U && (numNodes & (numNodes - 1U)) == 0U;
}

#if defined(__DAV_C310_VEC__)
// Push a contiguous byte range [byteStart, byteStart + totalBytes) across all active AIVs
// via MTE (intra-node) or single control-lane RDMA (inter-node), then publish ready[slot].
__aicore__ inline void SendStripedBytesMteOrRdma(
    const GatherForward& p, uint32_t worker, uint32_t lane, bool compute,
    uint32_t targetRank, uint32_t slot, uint64_t byteStart, uint64_t totalBytes,
    bool srcCompact, bool& healthy, GM_ADDR srcOverride = nullptr,
    uint32_t readySlotOverride = 0xFFFFFFFFU, uint32_t epochOverride = 0U,
    bool consumeCredit = true, bool asyncUdma = false,
    bool* pendingUdmaQuietOut = nullptr, uint32_t* pendingUdmaPeerOut = nullptr)
{
    KCP_TRACE_SEND_SCOPE(p);
    const uint32_t peer = p.rankToPe[targetRank];
    const uint32_t sendSlot = p.window.signals;
    GM_ADDR srcBase = (srcOverride != nullptr) ? srcOverride : p.Slot(sendSlot);
    GM_ADDR dstBase = p.Slot(slot);
    const uint32_t rdySlot = (readySlotOverride != 0xFFFFFFFFU) ? readySlotOverride : slot;
    const uint32_t sigEpoch = (epochOverride != 0U) ? epochOverride : p.epoch;
    if (consumeCredit) {
        if (worker == p.controlWorker && lane == 0) {
            if (!healthy || IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent)) {
                healthy = false;
                Mark(p.arena + p.window.sent, kError);
            } else {
                auto* credit = p.arena + p.window.free + uint64_t{slot} * kLine;
                healthy = Wait(credit, 1U);
                if (healthy) {
                    Mark(credit, 0U);
                } else {
                    Mark(p.arena + p.window.sent, kError);
                }
            }
        }
        SyncAll<true>();
    }
    const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
    const bool peerMte = IsMtePeer(peer);
    if (peerMte) {
        if (compute && sendOk && totalBytes > 0ULL) {
            PutRangeMtePingPong(dstBase, srcBase, byteStart, totalBytes, worker, p.workers, lane, peer);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
            Publish(p.arena + p.window.ready + uint64_t{rdySlot} * kLine,
                    p.arena + p.window.staging, sigEpoch, peer,
                    srcCompact ? kScanPayloadEOnly : kScanPayloadFull);
        }
    } else {
        if (asyncUdma && pendingUdmaQuietOut != nullptr && pendingUdmaPeerOut != nullptr) {
            PutRangeNonMteAndPublishAsync(
                dstBase + byteStart, srcBase + byteStart, totalBytes, peer,
                p.arena + p.window.ready + uint64_t{rdySlot} * kLine,
                p.arena + p.window.staging, sigEpoch,
                srcCompact ? kScanPayloadEOnly : kScanPayloadFull,
                worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy,
                *pendingUdmaQuietOut, *pendingUdmaPeerOut);
        } else {
            PutRangeNonMteAndPublish(
                dstBase + byteStart, srcBase + byteStart, totalBytes, peer,
                p.arena + p.window.ready + uint64_t{rdySlot} * kLine,
                p.arena + p.window.staging, sigEpoch,
                srcCompact ? kScanPayloadEOnly : kScanPayloadFull,
                worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy);
        }
    }
}

__aicore__ inline void SendScanRoundWaveMteOrRdma(
    const GatherForward& p, uint32_t worker, uint32_t lane, bool compute,
    uint32_t distance, uint32_t slot, uint32_t rdySlot, uint32_t hBegin, uint32_t hEnd,
    uint32_t waveEpoch, bool tailForwardReady, bool localIsEOnly, bool consumeCredit, bool& healthy)
{
    KCP_TRACE_SEND_SCOPE(p);
    const uint32_t peer = p.rankToPe[p.rank + distance];
    const bool mte = IsMtePeer(peer);
    if (consumeCredit) {
        if (worker == p.controlWorker && lane == 0) {
            if (!healthy || IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent)) {
                healthy = false;
                Mark(p.arena + p.window.sent, kError);
            } else {
                auto* credit = p.arena + p.window.free + uint64_t{slot} * kLine;
                healthy = Wait(credit, 1U);
                if (healthy) {
                    Mark(credit, 0U);
                } else {
                    Mark(p.arena + p.window.sent, kError);
                }
            }
        }
        SyncAll<true>();
    }
    const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
    GM_ADDR srcBase = ScanOutboundBase(p, tailForwardReady, localIsEOnly);
    const uint32_t headStride = localIsEOnly ? kState : kSummary;
    const uint32_t payloadKind = localIsEOnly ? kScanPayloadEOnly : kScanPayloadFull;
    if (mte) {
        if (compute && sendOk) {
            PutHeadsMtePingPong(p.Slot(slot), srcBase, hBegin, hEnd, headStride, worker, p.workers, lane, peer);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
            Publish(p.arena + p.window.ready + uint64_t{rdySlot} * kLine,
                    p.arena + p.window.staging, waveEpoch, peer, payloadKind);
        }
    } else {
        // Codex 3B B1: Drain all producer workers before non-MTE send even when consumeCredit == false!
        if (!consumeCredit) {
            SyncAll<true>();
        }
        const uint64_t byteOff = uint64_t{hBegin} * headStride;
        const uint64_t totalBytes = uint64_t{hEnd - hBegin} * headStride;
        PutRangeNonMteAndPublish(
            p.Slot(slot) + byteOff, srcBase + byteOff, totalBytes, peer,
            p.arena + p.window.ready + uint64_t{rdySlot} * kLine,
            p.arena + p.window.staging, waveEpoch, payloadKind,
            worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy);
    }
}
#endif

// 3-Stage Striped Hierarchical Scan for CP64/CP128 (and virtual 2x4 on 8-card 950PR):
// Stage A: Intra-node MTE doubling scan (log2(K) rounds) -> P_intra(r) in Slot(0), S_node in Slot(sendSlot) on nodeTail.
// Stage B: Striped inter-node RoCE doubling scan (log2(N) rounds) -> each card handles H/K heads over its own NIC (K* BW).
// Stage C: Intra-node recursive-doubling MTE All-Gather of H_node_in -> final affine merge H0 = M_intra @ H_node_in + E_intra.
#if defined(__DAV_C310_VEC__)
// B0 is a pull. Preserve data-before-ack ordering without pushing into a
// peer's send slot while that peer may still be using it for Stage A.
__aicore__ inline __attribute__((always_inline)) void HierPullStripe(
    const GatherForward& p, GM_ADDR dst, GM_ADDR src, uint64_t offset, uint64_t bytes,
    uint32_t worker, uint32_t lane, uint32_t peer)
{
    if (IsMtePeer(peer)) {
        GetRangeMtePingPong<true>(dst, src, offset, bytes, worker, p.workers, lane, peer);
    } else if (worker == p.controlWorker && lane == 0U) {
        if (IsUdmaPeer(peer)) {
            UdmaFlushQpCtx(peer, 0U);
        }
        aclshmem_getmem_nbi(dst + offset, src + offset, static_cast<uint32_t>(bytes), peer);
        aclshmem_quiet();
    }
}

// Stage C publishes READY only after the existing all-lane barrier.
__aicore__ inline __attribute__((always_inline)) void HierPushStripe(
    const GatherForward& p, GM_ADDR base, uint64_t offset, uint64_t bytes, uint32_t peer,
    uint32_t worker, uint32_t lane, bool compute, bool sendOk)
{
    if (bytes == 0ULL) {
        return;
    }
    if (IsMtePeer(peer)) {
        if (compute && sendOk) {
            PutRangeMtePingPong(base, base, offset, bytes, worker, p.workers, lane, peer);
        }
    } else if (IsUdmaPeer(peer)) {
        PutRangeUdmaParallel(base + offset, base + offset, bytes, peer,
                             worker, lane, p.workers, p.controlWorker, compute, sendOk);
    } else if (worker == p.controlWorker && lane == 0U && sendOk) {
        PutBytes(base + offset, base + offset, static_cast<uint32_t>(bytes), peer);
    }
}

__aicore__ inline void HierB0AckTree(
    const GatherForward& p, uint32_t worker, uint32_t lane,
    uint32_t kBits, uint32_t nodeBase, uint32_t localRank,
    uint32_t ackRdyBase, uint32_t ackEpoch, bool& healthy)
{
    // A2: Lane 0 runs all kBits 8-byte MTE hops in a tight register loop (0 inner SyncAll, 1 exit SyncAll)!
    if (worker == p.controlWorker && lane == 0) {
        if (healthy && (IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent))) {
            healthy = false;
        }
        for (uint32_t s = 0U; s < kBits && healthy; ++s) {
            const uint32_t step = 1U << s;
            const uint32_t mask = (step << 1U) - 1U;
            const uint32_t rem = localRank & mask;
            if (rem == (step - 1U)) {
                Publish(p.arena + p.window.ready + uint64_t{ackRdyBase + s} * kLine,
                        p.arena + p.window.staging, ackEpoch,
                        p.rankToPe[nodeBase + localRank + step], kScanPayloadEOnly);
            } else if (rem == mask) {
                healthy = Wait(p.arena + p.window.ready + uint64_t{ackRdyBase + s} * kLine, ackEpoch);
                if (!healthy) {
                    Mark(p.arena + p.window.received, kError);
                }
            }
        }
    }
    SyncAll<true>();
    if (worker == p.controlWorker && lane == 1 && healthy && IsErrorMarked(p.arena + p.window.received)) {
        healthy = false;
    }
}

__aicore__ inline void HierIntraNodeXorBarrier(
    const GatherForward& p, uint32_t worker, uint32_t lane,
    uint32_t kBits, uint32_t nodeBase, uint32_t localRank,
    uint32_t rdyBase, uint32_t sigEpoch, bool& healthy)
{
    // A2: Lane 0 runs all kBits XOR rounds without inner 64-core SyncAll (7.5x faster: ~6 us vs ~45 us)!
    if (worker == p.controlWorker && lane == 0) {
        if (healthy && (IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent))) {
            healthy = false;
        }
        for (uint32_t b = 0U; b < kBits && healthy; ++b) {
            const uint32_t partnerRank = nodeBase + (localRank ^ (1U << b));
            const uint32_t partnerPe = p.rankToPe[partnerRank];
            const uint32_t rdyIdx = rdyBase + b;
            Publish(p.arena + p.window.ready + uint64_t{rdyIdx} * kLine,
                    p.arena + p.window.staging, sigEpoch, partnerPe, kScanPayloadEOnly);
            healthy = Wait(p.arena + p.window.ready + uint64_t{rdyIdx} * kLine, sigEpoch);
            if (!healthy) {
                Mark(p.arena + p.window.received, kError);
            }
        }
    }
    SyncAll<true>();
    if (worker == p.controlWorker && lane == 1 && healthy && IsErrorMarked(p.arena + p.window.received)) {
        healthy = false;
    }
}
#endif

template<bool Cube, class Compute>
__aicore__ inline void RunHierarchicalScanForward(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane,
    bool tailForwardReady, bool& healthyOut,
    bool& deferredUdmaOut, bool& deferredUdmaSubmittedOut, uint32_t& deferredUdmaPeerOut)
{
    KCP_TRACE_TAG(p, 4U);
    uint32_t K = (p.scanFlags >> 8U) & 0xFFU;
    if (K == 0U) {
        K = 8U;
    }
    const uint32_t N = p.ranks / K;
    const uint32_t nodeRank = p.rank / K;
    const uint32_t localRank = p.rank % K;
    const uint32_t nodeBase = nodeRank * K;
    const uint32_t nodeTailRank = nodeBase + K - 1U;
    const bool compute = worker < p.workers;
    const uint32_t sendSlot = p.window.signals;

    uint32_t kBits = 0U;
    for (uint32_t d = 1U; d < K; d <<= 1U) {
        ++kBits;
    }
    uint32_t nBits = 0U;
    for (uint32_t d = 1U; d < N; d <<= 1U) {
        ++nBits;
    }

    const uint32_t localPre = localRank;
    const uint32_t localPost = K - 1U - localRank;
    const uint32_t localLimit = localPre > localPost ? localPre : localPost;
    bool localIsEOnly = tailForwardReady;
    bool inboundOk = true;
    uint32_t intraReceived = 0U;
    deferredUdmaOut = false;
    deferredUdmaSubmittedOut = false;
    deferredUdmaPeerOut = 0U;

#if defined(__DAV_C310_VEC__)
    bool healthy = true;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
    }
#endif

    // === STAGE A: Intra-node MTE doubling scan (slots 0 .. kBits - 1) ===
    for (uint32_t dist = 1U, slot = 0U; dist <= localLimit; dist <<= 1U, ++slot) {
        const bool doSend = dist <= localPost;
        const bool doRecv = dist <= localPre;
        const bool protocolCompose = doRecv && (dist <= localPost / 2U);
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            if (doSend) {
                SendScanRoundMteOrRdma(p, worker, lane, compute, dist, slot,
                                       tailForwardReady, localIsEOnly, healthy);
            }
            if (doRecv) {
                KCP_TRACE_WAIT_SCOPE(p);
                if (worker == p.controlWorker && lane == 1) {
                    healthy = LatchScanRound(p, slot, p.epoch, healthy, slot);
                }
                SyncAll<true>();
            }
        }
#endif
        uint32_t recvKind = 0U;
        if (doRecv) {
            ++intraReceived;
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                recvKind = ReadSignalKind(ScanLatch(p, slot), p.epoch);
                if (recvKind == 0U) {
                    inboundOk = false;
                    healthy = false;
                }
                if (compute) {
                    CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
                }
            }
#else
            if constexpr (Cube) {
                if (compute) {
                    CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                    CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                    PipeBarrier<PIPE_ALL>();
                    recvKind = ReadSignalKind(ScanLatch(p, slot), p.epoch);
                    if (recvKind == 0U) {
                        inboundOk = false;
                    }
                }
            }
#endif
        }
        const bool slotEOnly = doRecv && inboundOk && IsPayloadEOnly(recvKind);
        if (protocolCompose && !localIsEOnly && inboundOk) {
            if (slotEOnly) {
                if (compute) {
                    for (uint32_t head = worker; head < p.heads; head += p.workers) {
                        work.ScanApplyEOnlyCompose(slot, head);
                    }
                }
                localIsEOnly = true;
            } else if (compute) {
                work.ScanApplyComposeBatch(slot, 0U, p.heads);
            }
        }
    }

    // Finalize Stage A results:
    // - Node 0: H0 into p.State(head) for localRank > 0; nodeTail produces compact S_node(0) in Slot(sendSlot).
    // - Node m > 0: P_intra(r) into Slot(0) for localRank > 0; nodeTail produces full S_node(m) in Slot(sendSlot).
    if (compute && inboundOk && intraReceived != 0U) {
        if (nodeRank == 0U) {
            for (uint32_t head = worker; head < p.heads; head += p.workers) {
                work.template SeedStateCompact<true>(intraReceived - 1U, head);
                for (uint32_t s = intraReceived - 1U; s > 0U; --s) {
                    work.template ScanApply<false>(s - 1U, head);
                }
            }
            if (localRank == K - 1U) {
                // P0-04 Site 1: SyncAll before writing compact state into Slot(0) while peers read full Slot(0).
#if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    SyncAll<true>();
                }
#endif
                // Node 0 tail: S_node(0) = E_tail + M_tail @ H0(K-1) directly into Slot(0) (CACHE_MODE_DISABLE);
                // r0..r_{K-2} pull their stripes directly from Slot(0), and r_{K-1} sends its own stripe from Slot(0)!
                for (uint32_t head = worker; head < p.heads; head += p.workers) {
                    work.ApplyNode0TailToSlot0(sendSlot, head);
                }
            }
        } else if (localRank == K - 1U && nodeRank + 1U < N) {
            // Only middle-node tail (N >= 4) needs ComposeSlotPair to build S_node(m) in Slot(sendSlot);
            // all other nonzero-node ranks apply Slot(intraReceived-1..0) directly to compact H_node_in (-40% GEMMs!).
            for (uint32_t head = worker; head < p.heads; head += p.workers) {
                for (uint32_t s = 1U; s < intraReceived; ++s) {
                    work.ComposeSlotPair(s, 0U, head);
                }
                work.template ScanApply<true>(0U, head);
            }
        }
    }
    if (nodeRank == 0U && localRank == K - 1U) {
        localIsEOnly = true;
    }
    // P0-01: Stage A credit release is strictly deferred until after B0 ack / Post-Merge barrier at end!

    // === STAGE B: Striped Inter-Node RoCE Doubling Scan (slots kBits .. kBits + nBits - 1) ===
    const uint32_t hStart = (localRank * p.heads) / K;
    const uint32_t hEnd = ((localRank + 1U) * p.heads) / K;
    const uint32_t stripeHeads = hEnd - hStart;
    bool nodeIsEOnly = (nodeRank == 0U);

    // Step B0: On nodes 0 .. N-2, nodeTail signals ready[signals + 0] to l = 0..K-2,
    // and each l MTE-pulls its disjoint head stripe [hStart .. hEnd) from nodeTail's Slot(sendSlot).
    if (nodeRank + 1U < N) {
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            if (localRank == K - 1U) {
                KCP_TRACE_SEND_SCOPE(p);
                SyncAll<true>();
                if (worker == p.controlWorker && lane == 0 && healthy) {
                    PublishMteBatch(p.arena + p.window.ready + uint64_t{sendSlot} * kLine,
                                    p.arena + p.window.staging, p.epoch,
                                    nodeIsEOnly ? kScanPayloadEOnly : kScanPayloadFull,
                                    p.rankToPe, nodeBase, K - 1U);
                }
            } else {
                KCP_TRACE_WAIT_BEGIN(p, _tHierB0Wait);
                if (worker == p.controlWorker && lane == 1 && healthy) {
                    healthy = Wait(p.arena + p.window.ready + uint64_t{sendSlot} * kLine, p.epoch);
                    if (!healthy) {
                        Mark(p.arena + p.window.received, kError);
                    }
                }
                SyncAll<true>();
                if (worker == p.controlWorker && lane == 0 && healthy && IsErrorMarked(p.arena + p.window.received)) {
                    healthy = false;
                }
                KCP_TRACE_WAIT_END(p, _tHierB0Wait);
                KCP_TRACE_SEND_SCOPE(p);
                if (healthy && inboundOk && compute && stripeHeads > 0U) {
                    const uint64_t headBytes = nodeIsEOnly ? kState : kSummary;
                    const uint64_t bStart = uint64_t{hStart} * headBytes;
                    const uint64_t bTotal = uint64_t{stripeHeads} * headBytes;
                    const uint32_t tailPe = p.rankToPe[nodeTailRank];
                    GM_ADDR tailSrcSlot = (nodeRank == 0U) ? p.Slot(0U) : p.Slot(sendSlot);
                    HierPullStripe(p, p.Slot(sendSlot), tailSrcSlot, bStart, bTotal, worker, lane, tailPe);
                }
                SyncAll<true>();
            }
            // P0-02 (middle nodes N >= 4): wait for all K-1 peers to finish pulling from tail Slot(sendSlot)
            // BEFORE tail can overwrite Slot(sendSlot) in Stage B1/B2! (Node 0 runs B0 ack AFTER async B1 send!)
            // Fix #3: use Stage C signal slot set (sendSlot + 1U = kBits + nBits + 1U), strictly isolated
            // from Stage C by Pre-C XOR barrier on 2*kBits + nBits + 1U (zero ready[] collision on 4x8 CP32!).
            if (nodeRank > 0U) {
                HierB0AckTree(p, worker, lane, kBits, nodeBase, localRank,
                              sendSlot + 1U, p.epoch ^ 0x40000000U, healthy);
            }
        }
#endif
    }

    // Step B1: nBits striped inter-node doubling rounds.
    uint32_t interReceived = 0U;
    uint32_t interFirstEOnly = 32U;
    const uint32_t nodePre = nodeRank;
    const uint32_t nodePost = N - 1U - nodeRank;
    const uint32_t nodeLimit = nodePre > nodePost ? nodePre : nodePost;
    for (uint32_t r = 0U; r < nBits; ++r) {
        const uint32_t nodeDist = 1U << r;
        if (nodeDist > nodeLimit) {
            break;
        }
        const uint32_t slot = kBits + r;
        const bool doSend = nodeDist <= nodePost;
        const bool doRecv = nodeDist <= nodePre;
        const bool protocolCompose = doRecv && (nodeDist <= nodePost / 2U);
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            if (doSend) {
                const uint64_t headBytes = nodeIsEOnly ? kState : kSummary;
                // Fix #1: node0 tail always reads compact S_node(0) from Slot(0U) across ALL rounds r >= 0 (4x8 CP32!).
                GM_ADDR stageBSrc = (nodeRank == 0U && localRank == K - 1U) ? p.Slot(0U) : nullptr;
                const uint32_t targetRank = p.rank + nodeDist * K;
                const uint32_t targetPe = p.rankToPe[targetRank];
                // Fix #2: derive deferredUdmaOut UNIFORMLY across ALL AIV workers & lanes (zero lane divergence / deadlock!).
                const bool deferNode0Udma = (nodeRank == 0U && N == 2U && localRank > 0U &&
                                             stripeHeads > 0U && !IsMtePeer(targetPe) && IsUdmaPeer(targetPe));
                if (deferNode0Udma) {
                    deferredUdmaOut = true;
                    deferredUdmaPeerOut = targetPe;
                }
                SendStripedBytesMteOrRdma(p, worker, lane, compute,
                                          targetRank, slot,
                                          uint64_t{hStart} * headBytes,
                                          uint64_t{stripeHeads} * headBytes,
                                          nodeIsEOnly, healthy, stageBSrc,
                                          0xFFFFFFFFU, 0U, true, deferNode0Udma,
                                          &deferredUdmaSubmittedOut, &deferredUdmaPeerOut);
            }
            if (doRecv) {
                KCP_TRACE_WAIT_SCOPE(p);
                if (worker == p.controlWorker && lane == 1) {
                    healthy = LatchScanRound(p, slot, p.epoch, healthy, slot);
                }
                SyncAll<true>();
            }
        }
#endif
        uint32_t recvKind = 0U;
        if (doRecv) {
            ++interReceived;
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                recvKind = ReadSignalKind(ScanLatch(p, slot), p.epoch);
                if (recvKind == 0U) {
                    inboundOk = false;
                    healthy = false;
                }
                if (compute) {
                    CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
                }
            }
#else
            if constexpr (Cube) {
                if (compute) {
                    CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                    CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                    PipeBarrier<PIPE_ALL>();
                    recvKind = ReadSignalKind(ScanLatch(p, slot), p.epoch);
                    if (recvKind == 0U) {
                        inboundOk = false;
                    }
                }
            }
#endif
        }
        const bool slotEOnly = doRecv && inboundOk && IsPayloadEOnly(recvKind);
        if (slotEOnly && r < interFirstEOnly) {
            interFirstEOnly = r;
        }
        if (protocolCompose && !nodeIsEOnly && inboundOk) {
            if (slotEOnly) {
                if (compute) {
                    for (uint32_t idx = worker; idx < stripeHeads; idx += p.workers) {
                        work.ScanApplyEOnlyCompose(slot, hStart + idx);
                    }
#if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        SyncAll<true>();
                        for (uint32_t idx = worker; idx < stripeHeads; idx += p.workers) {
                            const uint32_t head = hStart + idx;
                            MovePrefixRows<true>(p.Slot(sendSlot) + uint64_t{head} * kState,
                                                 p.State(head), lane, 128U, 128U);
                        }
                    }
#endif
                }
                nodeIsEOnly = true;
            } else if (compute) {
                for (uint32_t idx = worker; idx < stripeHeads; idx += p.workers) {
                    work.template ScanApply<true>(slot, hStart + idx);
                }
            }
        }
    }

    // Step B2 & STAGE C (on nodeRank > 0):
    if (nodeRank > 0U) {
        if (compute && inboundOk && interReceived != 0U) {
            const uint32_t seedR = interFirstEOnly < interReceived ? interFirstEOnly : (interReceived - 1U);
            const bool seedCompact = interFirstEOnly < interReceived;
            for (uint32_t idx = worker; idx < stripeHeads; idx += p.workers) {
                const uint32_t head = hStart + idx;
                if (seedCompact) {
                    work.template SeedStateCompact<true>(kBits + seedR, head);
                } else {
                    work.template SeedState<true>(kBits + seedR, head);
                }
                for (uint32_t r = seedR; r > 0U; --r) {
                    work.template ScanApply<false>(kBits + r - 1U, head);
                }
#if defined(__DAV_C310_VEC__)
                // A1: BypassL2=true so own stripe is coherent with Stage C remote MTE & ApplyAffineToCompactStateUb!
                MovePrefixRows<true>(p.Slot(sendSlot) + uint64_t{head} * kState, p.State(head), lane, 128U, 128U);
#endif
            }
        }
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            SyncAll<true>();
            // P0-03 Phase 1 (Pre-C barrier on Set 1: 2*kBits+nBits+1): proves every peer finished Stage A/B0/B1/B2!
            HierIntraNodeXorBarrier(p, worker, lane, kBits, nodeBase, localRank,
                                    2U * kBits + nBits + 1U, p.epoch ^ 0x20000000U, healthy);
            // P0-03 Phase 2 (Stage C on Set 2: kBits+nBits+1): double-buffered MTE ping-pong all-gather!
            for (uint32_t b = 0U; b < kBits; ++b) {
                const uint32_t partnerLocal = localRank ^ (1U << b);
                const uint32_t partnerPe = p.rankToPe[nodeBase + partnerLocal];
                const uint32_t blockStart = (localRank >> b) << b;
                const uint32_t sHStart = (blockStart * p.heads) / K;
                const uint32_t sHEnd = ((blockStart + (1U << b)) * p.heads) / K;
                const uint64_t bStart = uint64_t{sHStart} * kState;
                const uint64_t bTotal = uint64_t{sHEnd - sHStart} * kState;
                KCP_TRACE_SEND_BEGIN(p, _tHierCSend);
                HierPushStripe(p, p.Slot(sendSlot), bStart, bTotal, partnerPe,
                               worker, lane, compute, healthy && inboundOk);
                SyncAll<true>();
                const uint32_t readyIdx = sendSlot + 1U + b;
                if (worker == p.controlWorker && lane == 0 && healthy) {
                    Publish(p.arena + p.window.ready + uint64_t{readyIdx} * kLine,
                            p.arena + p.window.staging, p.epoch, partnerPe, kScanPayloadEOnly);
                }
                KCP_TRACE_SEND_END(p, _tHierCSend);
                KCP_TRACE_WAIT_BEGIN(p, _tHierCWait);
                if (worker == p.controlWorker && lane == 1 && healthy) {
                    healthy = Wait(p.arena + p.window.ready + uint64_t{readyIdx} * kLine, p.epoch);
                    if (!healthy) {
                        Mark(p.arena + p.window.received, kError);
                    }
                }
                SyncAll<true>();
                if (worker == p.controlWorker && lane == 0 && healthy && IsErrorMarked(p.arena + p.window.received)) {
                    healthy = false;
                }
                KCP_TRACE_WAIT_END(p, _tHierCWait);
            }
        }
#endif
        // Final Affine Merge: H0 = P_intra(r) @ H_node_in + E_intra(r) (zero-ComposeSlotPair on non-tail ranks!).
        if (compute && inboundOk) {
            if (localRank == 0U) {
#if defined(__DAV_C310_VEC__)
                for (uint32_t head = worker; head < p.heads; head += p.workers) {
                    // A1: BypassL2=true to read Stage C remote-MTE-written Slot(sendSlot) cleanly (fixes H=96/128 det_o!)
                    MovePrefixRows<true>(p.State(head), p.Slot(sendSlot) + uint64_t{head} * kState, lane, 128U, 128U);
                }
#endif
            } else if (localRank == K - 1U && nodeRank + 1U < N) {
                for (uint32_t head = worker; head < p.heads; head += p.workers) {
                    work.ApplyIntraPrefixToNodeIn(sendSlot, head, 0U);
                }
            } else {
                for (uint32_t head = worker; head < p.heads; head += p.workers) {
                    work.ApplyIntraPrefixToNodeIn(sendSlot, head, intraReceived - 1U);
                    for (uint32_t s = intraReceived - 1U; s > 0U; --s) {
                        work.template ScanApply<false>(s - 1U, head);
                    }
                }
            }
        }
    }
    // P0-01/P0-02/P0-03 final barrier & deferred Stage A credit release (runs BEFORE deferredUdmaOut early return!):
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        SyncAll<true>();
        if (nodeRank > 0U && K > 1U) {
            // P0-03 Phase 3 (Post-Merge barrier on Set 3: 3*kBits+nBits+1): proves ALL peers finished reading Slot(0..kBits-1) & Slot(sendSlot)!
            HierIntraNodeXorBarrier(p, worker, lane, kBits, nodeBase, localRank,
                                    3U * kBits + nBits + 1U, p.epoch ^ 0x40000000U, healthy);
        } else if (nodeRank == 0U && nodeRank + 1U < N && K > 1U) {
            // P0-02 on Node 0: complete pull-ack AFTER launching async Stage B1 UDMA (zero delay to RoCE!)
            HierB0AckTree(p, worker, lane, kBits, nodeBase, localRank,
                          sendSlot + 1U, p.epoch ^ 0x40000000U, healthy);
        }
        // Fix #5: when deferredUdmaOut is true (Node 0 async UDMA), withhold Stage A credits (0..kBits-1)
        // until AFTER UdmaQpQuiet + SyncAll in forward_schedule.h! Otherwise release now (after B0 ack / Post-Merge).
        if (!deferredUdmaOut && worker == p.controlWorker && lane == 1 && healthy && inboundOk &&
            !IsErrorMarked(p.arena + p.window.received) && !IsErrorMarked(p.arena + p.window.sent)) {
            for (uint32_t dist = 1U, slot = 0U; dist <= localPre; dist <<= 1U, ++slot) {
                Publish(p.arena + p.window.free + uint64_t{slot} * kLine,
                        p.arena + p.window.staging + kLine, 1U,
                        p.rankToPe[p.rank - dist]);
            }
        }
    }
#endif

    // Release Stage B inter-node credits & mark sent/completed (deferred on Node 0 async UDMA until after CachedForward!).
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        if (worker == p.controlWorker && healthy &&
            (IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent))) {
            healthy = false;
        }
        // Codex 3B B2 (P0-11): Keep healthyOut == inboundOk uniformly across Cube & ALL AIVs so
        // RunCachedSegment never deadlocks if an AIV-only barrier times out; comm failure is still reported via Mark(kError)!
        healthyOut = inboundOk;
        const bool commOk = healthy && inboundOk;
        if (deferredUdmaOut) {
            return;
        }
        KCP_TRACE_SEND_SCOPE(p);
        if (worker == p.controlWorker && lane == 0) {
            Mark(p.arena + p.window.sent, commOk ? p.epoch : kError);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 1) {
            if (commOk && !IsErrorMarked(p.arena + p.window.sent)) {
                for (uint32_t r = 0U; r < nBits; ++r) {
                    const uint32_t nodeDist = 1U << r;
                    if (nodeDist <= nodePre) {
                        Publish(p.arena + p.window.free + uint64_t{kBits + r} * kLine,
                                p.arena + p.window.staging + kLine, 1U,
                                p.rankToPe[p.rank - nodeDist * K]);
                    }
                }
            }
            const bool sent = Wait(p.arena + p.window.sent, p.epoch);
            Mark(p.arena + p.window.completed, (sent && commOk) ? p.epoch : kError);
        }
    }
#else
    healthyOut = inboundOk;
#endif
}

// Wave 27A-R: True O(log P) Wave-Overlapped Hierarchical Doubling Scan (N >= 2, power-of-two K >= 2, H > W, H <= 128).
// - Preserves O(log K) intra-node + O(log N) striped inter-node hop count (4 hops on CP16, 6 hops on CP64).
// - Overlaps cross-node UDMA RoCE flight of Wave w 100% behind Wave w+1 SummaryCached / Wave w-1 CachedForward.
// - Ping-pong rolling-cache safe (cacheHeads >= 2*W or full H) for H = 48, 64, 96, 128.
// - Dedicated per-wave Stage B1 ready lines [2*kBits+1 + w*nBits + r] < 4*signals (zero ABI change!).
__aicore__ inline uint32_t HierWaveEpoch(uint32_t epoch, uint32_t w)
{
    return (w == 0U) ? epoch : (0x80000000U | ((epoch & 0x0FFFFFFFU) << 2U) | (w & 3U));
}

__aicore__ inline bool IsHierWaveOverlap(const GatherForward& p)
{
    if (p.exchangeMode != kExchangeHierarchicalScan || ((p.wavePlan & 8U) == 0U) ||
        p.caches.h0 != nullptr || p.caches.h != nullptr || p.caches.chunks != 0U || p.relativeScores) {
        return false;
    }
    uint32_t K = (p.scanFlags >> 8U) & 0xFFU;
    if (K == 0U) {
        K = 8U;
    }
    if (p.ranks != 2U * K || K < 2U || p.workers == 0U || p.heads <= p.workers) {
        return false;
    }
    const uint32_t rawWaves = (p.heads + p.workers - 1U) / p.workers;
    return rawWaves >= 2U && rawWaves <= 4U;
}

template<bool Cube, class Compute>
__aicore__ inline void RunHierWaveOverlap(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    KCP_TRACE_TAG(p, 4U);
    uint32_t K = (p.scanFlags >> 8U) & 0xFFU;
    if (K == 0U) {
        K = 8U;
    }
    const uint32_t N = p.ranks / K;
    const uint32_t nodeRank = p.rank / K;
    const uint32_t localRank = p.rank % K;
    const uint32_t nodeBase = nodeRank * K;
    const uint32_t nodeTailRank = nodeBase + K - 1U;
    const uint32_t W = p.workers;
    const uint32_t fullWaves = p.heads / W;
    const uint32_t hBase = fullWaves * W;
    const uint32_t tailHeads = p.heads - hBase;
    const uint32_t numWaves = fullWaves + (tailHeads > 0U ? 1U : 0U);
    const bool compute = worker < W;
    const uint32_t sendSlot = p.window.signals;
    const uint32_t activeSeg = (p.rank == 0U) ? (p.segments - 1U) : 0U;
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t chunks = (static_cast<uint32_t>(bounds[activeSeg + 1U] - bounds[activeSeg]) + 31U) / 32U;
    const uint32_t pSplit = (p.segments == 1U) ? KcpCache32::TailSplitGroup(p.heads, W, chunks) : 1U;
    const bool tailSplit = (tailHeads > 0U) && (pSplit > 1U);

    uint32_t kBits = 0U;
    for (uint32_t d = 1U; d < K; d <<= 1U) {
        ++kBits;
    }
    uint32_t nBits = 0U;
    for (uint32_t d = 1U; d < N; d <<= 1U) {
        ++nBits;
    }
    const uint32_t localPre = localRank;
    const uint32_t localPost = K - 1U - localRank;
    const uint32_t localLimit = localPre > localPost ? localPre : localPost;
    const uint32_t nodePre = nodeRank;
    const uint32_t nodePost = N - 1U - nodeRank;
    const uint32_t nodeLimit = nodePre > nodePost ? nodePre : nodePost;
    const bool isGlobalFirst = (p.rank == 0U);
    const bool isGlobalLast = (p.rank + 1U == p.ranks);
    const bool asyncInterNode = (N == 2U);

    bool inboundOk = true;
#if defined(__DAV_C310_VEC__)
    bool healthy = true;
    bool pendingUdmaQuiet = false;
    uint32_t pendingUdmaPeer = 0U;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
    }
#endif

    // Upfront purely-local segments on packed boundary ranks (r0: seg 0..S-2, r_{P-1}: seg 1..S-1).
    if (compute && p.segments > 1U) {
        if (isGlobalFirst) {
            for (uint32_t seg = 0U; seg + 1U < p.segments; ++seg) {
                work.RunSegment(seg, false);
            }
        } else if (isGlobalLast) {
            for (uint32_t seg = 1U; seg < p.segments; ++seg) {
                work.RunSegment(seg, false);
            }
        }
    }

    for (uint32_t w = 0U; w <= numWaves; ++w) {
        if (w < numWaves) {
            const uint32_t hBegin = w * W;
            const uint32_t hEnd = (w + 1U == numWaves) ? p.heads : (w + 1U) * W;
            const bool isTail = (hBegin == hBase) && (tailHeads > 0U);
            const uint32_t wHeads = hEnd - hBegin;
            const uint32_t wEpoch = HierWaveEpoch(p.epoch, w);
            const bool consumeCredit = (w == 0U);

            // Step 1: Wave w local compute (ForwardZeroTail on r0; PrepareCache on r_{P-1}; SummaryCached on interior ranks).
            if (compute) {
                if (isGlobalFirst) {
                    if (isTail && tailSplit && p.prepareCacheChunks != 0U) {
                        work.ForwardZeroTailTail(sendSlot);
                    } else {
                        work.ForwardZeroTailWave(sendSlot, hBegin, hEnd, activeSeg);
                    }
                } else if (isGlobalLast) {
                    if (isTail && tailSplit) {
                        work.PrepareCacheTailWave();
                    } else {
                        work.PrepareCacheWave(hBegin, hEnd);
                    }
                } else {
                    if (isTail && tailSplit) {
                        work.PrepareCacheTailOnlyNoSummary();
                        work.BlockSummaryTail(sendSlot);
                    } else {
                        work.PrepareCacheWave(hBegin, hEnd);
                        work.BlockSummaryWave(sendSlot, hBegin, hEnd, false);
                    }
                }
            }

            // Fix #4: For split-tail wave (isTail && tailSplit), producer worker (tailIdx*pSplit + pSplit-1)
            // differs from PutHeadsMtePingPong sender worker (head % W); drain with SyncAll before Stage A!
    #if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                if (isTail && tailSplit) {
                    SyncAll<true>();
                }
            }
    #endif
            // Step 2: Stage A for wave w (kBits intra-node MTE doubling rounds on [hBegin, hEnd)).
            bool localIsEOnly = isGlobalFirst;
            uint32_t intraReceived = 0U;
            for (uint32_t dist = 1U, slot = 0U; dist <= localLimit; dist <<= 1U, ++slot) {
                const uint32_t aRdySlot = (w & 1U) * kBits + slot;
                const bool doSend = (dist <= localPost);
                const bool doRecv = (dist <= localPre);
                const bool protocolCompose = doRecv && (dist <= localPost / 2U);
    #if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    if (doSend) {
                        SendScanRoundWaveMteOrRdma(p, worker, lane, compute, dist, slot, aRdySlot, hBegin, hEnd,
                                                   wEpoch, isGlobalFirst, localIsEOnly, consumeCredit, healthy);
                    }
                    if (doRecv) {
                        KCP_TRACE_WAIT_SCOPE(p);
                        if (worker == p.controlWorker && lane == 1) {
                            healthy = LatchScanRound(p, aRdySlot, wEpoch, healthy, w * kBits + slot);
                        }
                        SyncAll<true>();
                    }
                }
    #endif
                uint32_t recvKind = 0U;
                if (doRecv) {
                    ++intraReceived;
    #if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        recvKind = ReadSignalKind(ScanLatch(p, w * kBits + slot), wEpoch);
                        if (recvKind == 0U) {
                            inboundOk = false;
                            healthy = false;
                        }
                        if (compute) {
                            CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
                        }
                    }
    #else
                    if constexpr (Cube) {
                        if (compute) {
                            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                            PipeBarrier<PIPE_ALL>();
                            recvKind = ReadSignalKind(ScanLatch(p, w * kBits + slot), wEpoch);
                            if (recvKind == 0U) {
                                inboundOk = false;
                            }
                        }
                    }
    #endif
                }
                const bool slotEOnly = doRecv && inboundOk && IsPayloadEOnly(recvKind);
                if (protocolCompose && !localIsEOnly && inboundOk) {
                    if (slotEOnly) {
                        if (compute) {
                            for (uint32_t head = hBegin + worker; head < hEnd; head += W) {
                                work.ScanApplyEOnlyCompose(slot, head);
                            }
                        }
                        localIsEOnly = true;
                    } else if (compute) {
                        for (uint32_t head = hBegin + worker; head < hEnd; head += W) {
                            work.template ScanApply<true>(slot, head);
                        }
                    }
                }
            }

            // Finalize Stage A for wave w:
            // - Node 0: H0 into p.State(head), P0-04 SyncAll, then node0 tail writes Slot(0).
            // - Node 1 (N == 2): skip ComposeSlotPair completely (apply Slot(intraReceived-1..0) in consumeWave: -40% GEMMs!).
            if (compute && inboundOk && intraReceived != 0U && nodeRank == 0U) {
                for (uint32_t head = hBegin + worker; head < hEnd; head += W) {
                    work.template SeedStateCompact<true>(intraReceived - 1U, head);
                    for (uint32_t s = intraReceived - 1U; s > 0U; --s) {
                        work.template ScanApply<false>(s - 1U, head);
                    }
                }
                if (localRank == K - 1U) {
#if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        SyncAll<true>();
                    }
#endif
                    for (uint32_t head = hBegin + worker; head < hEnd; head += W) {
                        work.ApplyNode0TailToSlot0(sendSlot, head);
                    }
                }
            }

            // Step 3: Stage B0 + Stage B1 for wave w (N==2 launches async non-blocking UDMA and immediately overlaps!).
            const uint32_t shStart = hBegin + (localRank * wHeads) / K;
            const uint32_t shEnd = hBegin + ((localRank + 1U) * wHeads) / K;
            const uint32_t stripeHeads = shEnd - shStart;
            bool nodeIsEOnly = (nodeRank == 0U);
            const uint32_t stageBReadyBase = 4U * kBits + w;

            if (nodeRank + 1U < N) {
    #if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    if (localRank == K - 1U) {
                        KCP_TRACE_SEND_SCOPE(p);
                        SyncAll<true>();
                        if (worker == p.controlWorker && lane == 0 && healthy) {
                            PublishMteBatch(p.arena + p.window.ready + uint64_t{2U * kBits} * kLine,
                                            p.arena + p.window.staging, wEpoch,
                                            nodeIsEOnly ? kScanPayloadEOnly : kScanPayloadFull,
                                            p.rankToPe, nodeBase, K - 1U);
                        }
                    } else {
                        KCP_TRACE_WAIT_BEGIN(p, _tHwB0Wait);
                        if (worker == p.controlWorker && lane == 1 && healthy) {
                            healthy = Wait(p.arena + p.window.ready + uint64_t{2U * kBits} * kLine, wEpoch);
                            if (!healthy) {
                                Mark(p.arena + p.window.received, kError);
                            }
                        }
                        SyncAll<true>();
                        if (worker == p.controlWorker && lane == 0 && healthy && IsErrorMarked(p.arena + p.window.received)) {
                            healthy = false;
                        }
                        KCP_TRACE_WAIT_END(p, _tHwB0Wait);
                        KCP_TRACE_SEND_SCOPE(p);
                        if (healthy && inboundOk && compute && stripeHeads > 0U) {
                            const uint64_t headBytes = nodeIsEOnly ? kState : kSummary;
                            const uint64_t bStart = uint64_t{shStart} * headBytes;
                            const uint64_t bTotal = uint64_t{stripeHeads} * headBytes;
                            const uint32_t tailPe = p.rankToPe[nodeTailRank];
                            GM_ADDR tailSrcSlot = (nodeRank == 0U) ? p.Slot(0U) : p.Slot(sendSlot);
                            HierPullStripe(p, p.Slot(sendSlot), tailSrcSlot, bStart, bTotal, worker, lane, tailPe);
                        }
                        SyncAll<true>();
                    }
                }
    #endif
            }

            if (asyncInterNode) {
    #if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    if (nodeRank == 0U) {
                        const uint64_t bStart = uint64_t{shStart} * kState;
                        const uint64_t bTotal = uint64_t{stripeHeads} * kState;
                        GM_ADDR stageBSrc = (localRank == K - 1U) ? p.Slot(0U) : nullptr;
                        SendStripedBytesMteOrRdma(
                            p, worker, lane, compute, p.rank + K, kBits, bStart, bTotal,
                            true, healthy, stageBSrc, stageBReadyBase, wEpoch, consumeCredit, true,
                            &pendingUdmaQuiet, &pendingUdmaPeer);
                        // A2: Node 0 B0 pull-ack moved to once-per-call epilogue (disjoint Slot(0) waves 0..3 -> 0 us RoCE delay!)
                    }
                }
#endif
            } else {
                // General N >= 4: synchronous nBits striped inter-node doubling rounds on ready[stageBReadyBase + r].
                for (uint32_t r = 0U; r < nBits; ++r) {
                    const uint32_t nodeDist = 1U << r;
                    if (nodeDist > nodeLimit) {
                        break;
                    }
                    const uint32_t slot = kBits + r;
                    const uint32_t rdySlot = stageBReadyBase + r;
                    const bool doSend = nodeDist <= nodePost;
                    const bool doRecv = nodeDist <= nodePre;
                    const bool protocolCompose = doRecv && (nodeDist <= nodePost / 2U);
    #if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        if (doSend) {
                            const uint64_t headBytes = nodeIsEOnly ? kState : kSummary;
                            GM_ADDR stageBSrc = (nodeRank == 0U && localRank == K - 1U && r == 0U) ? p.Slot(0U) : nullptr;
                            SendStripedBytesMteOrRdma(
                                p, worker, lane, compute, p.rank + nodeDist * K, slot,
                                uint64_t{shStart} * headBytes, uint64_t{stripeHeads} * headBytes,
                                nodeIsEOnly, healthy, stageBSrc, rdySlot, wEpoch, consumeCredit, false);
                        }
                        if (doRecv) {
                            KCP_TRACE_WAIT_SCOPE(p);
                            if (worker == p.controlWorker && lane == 1) {
                                healthy = LatchScanRound(p, rdySlot, wEpoch, healthy, 4U * kBits + w * nBits + r);
                            }
                            SyncAll<true>();
                        }
                    }
    #endif
                    uint32_t recvKind = 0U;
                    if (doRecv) {
    #if defined(__DAV_C310_VEC__)
                        if constexpr (!Cube) {
                            recvKind = ReadSignalKind(ScanLatch(p, 4U * kBits + w * nBits + r), wEpoch);
                            if (recvKind == 0U) {
                                inboundOk = false;
                                healthy = false;
                            }
                            if (compute) {
                                CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
                            }
                        }
    #else
                        if constexpr (Cube) {
                            if (compute) {
                                CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                                CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                                PipeBarrier<PIPE_ALL>();
                                recvKind = ReadSignalKind(ScanLatch(p, 4U * kBits + w * nBits + r), wEpoch);
                                if (recvKind == 0U) {
                                    inboundOk = false;
                                }
                            }
                        }
    #endif
                    }
                    const bool slotEOnly = doRecv && inboundOk && IsPayloadEOnly(recvKind);
                    if (protocolCompose && !nodeIsEOnly && inboundOk) {
                        if (slotEOnly) {
                            if (compute) {
                                for (uint32_t idx = worker; idx < stripeHeads; idx += W) {
                                    const uint32_t head = shStart + idx;
                                    work.ScanApplyEOnlyCompose(slot, head);
    #if defined(__DAV_C310_VEC__)
                                    MovePrefixRows<true>(p.Slot(sendSlot) + uint64_t{head} * kState, p.State(head), lane, 128U, 128U);
    #endif
                                }
                            }
                            nodeIsEOnly = true;
                        } else if (compute) {
                            for (uint32_t idx = worker; idx < stripeHeads; idx += W) {
                                work.template ScanApply<true>(slot, shStart + idx);
                            }
                        }
                    }
                }
            }

        }
        // Step 4: Rolling-cache safe overlap — after launching wave w >= 1 (and drain w == numWaves),
        // consume wave cw = w - 1 while wave w RoCE flight is overlapped!
        if (w >= 1U) {
            const uint32_t cw = w - 1U;
            const uint32_t chBegin = cw * W;
            const uint32_t chEnd = (cw + 1U == numWaves) ? p.heads : (cw + 1U) * W;
            const bool cIsTail = (chBegin == hBase) && (tailHeads > 0U);
            const uint32_t cwHeads = chEnd - chBegin;
            const uint32_t cEpoch = HierWaveEpoch(p.epoch, cw);
            const uint32_t stageBReadyBase = 4U * kBits + cw;

            if (nodeRank == 0U) {
                if (compute && !isGlobalFirst && inboundOk) {
                    if (cIsTail && tailSplit) {
                        work.RunCachedTail(0U, true, nullptr, nullptr);
                    } else {
                        work.RunCachedWave(0U, true, chBegin, chEnd, nullptr, nullptr);
                    }
                }
            } else {

                const uint32_t shStart = chBegin + (localRank * cwHeads) / K;
                const uint32_t shEnd = chBegin + ((localRank + 1U) * cwHeads) / K;
                const uint32_t stripeHeads = shEnd - shStart;

                uint32_t interReceived = 0U;
                uint32_t interFirstEOnly = 32U;
                if (asyncInterNode) {
                    // N == 2 (nBits == 1): wait for async Stage B1 ready[stageBReadyBase + 0] launched by Node 0!
                    const uint32_t rdySlot = stageBReadyBase;
        #if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        KCP_TRACE_WAIT_SCOPE(p);
                        if (worker == p.controlWorker && lane == 1) {
                            healthy = LatchScanRound(p, rdySlot, cEpoch, healthy, stageBReadyBase);
                        }
                        SyncAll<true>();
                        const uint32_t rk = ReadSignalKind(ScanLatch(p, stageBReadyBase), cEpoch);
                        if (rk == 0U) {
                            inboundOk = false;
                            healthy = false;
                        }
                        if (compute) {
                            CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
                        }
                    }
        #else
                    if constexpr (Cube) {
                        if (compute) {
                            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
                            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
                            PipeBarrier<PIPE_ALL>();
                            const uint32_t rk = ReadSignalKind(ScanLatch(p, stageBReadyBase), cEpoch);
                            if (rk == 0U) {
                                inboundOk = false;
                            }
                        }
                    }
        #endif
                    interReceived = 1U;
                    interFirstEOnly = 0U;
                    if (compute && inboundOk) {
                        for (uint32_t idx = worker; idx < stripeHeads; idx += W) {
                            const uint32_t head = shStart + idx;
                            work.template SeedStateCompact<true>(kBits, head);
        #if defined(__DAV_C310_VEC__)
                            MovePrefixRows<true>(p.Slot(sendSlot) + uint64_t{head} * kState, p.State(head), lane, 128U, 128U);
        #endif
                        }
                    }
                } else {
                    // General N >= 4: Stage B1 already completed synchronously in the wave loop; seed from Slot(kBits..).
                    // Reuse the Stage B1 snapshot even if the peer has advanced READY.
                    for (uint32_t r = 0U; r < nBits; ++r) {
                        const uint32_t nodeDist = 1U << r;
                        if (nodeDist > nodePre) {
                            break;
                        }
                        ++interReceived;
                        const uint32_t rk = ReadSignalKind(ScanLatch(p, 4U * kBits + cw * nBits + r), cEpoch);
                        if (rk == 0U) {
                            inboundOk = false;
                        } else if (IsPayloadEOnly(rk) && r < interFirstEOnly) {
                            interFirstEOnly = r;
                        }
                    }
                    if (compute && inboundOk && interReceived != 0U) {
                        const uint32_t seedR = interFirstEOnly < interReceived ? interFirstEOnly : (interReceived - 1U);
                        const bool seedCompact = interFirstEOnly < interReceived;
                        for (uint32_t idx = worker; idx < stripeHeads; idx += W) {
                            const uint32_t head = shStart + idx;
                            if (seedCompact) {
                                work.template SeedStateCompact<true>(kBits + seedR, head);
                            } else {
                                work.template SeedState<true>(kBits + seedR, head);
                            }
                            for (uint32_t r = seedR; r > 0U; --r) {
                                work.template ScanApply<false>(kBits + r - 1U, head);
                            }
        #if defined(__DAV_C310_VEC__)
                            MovePrefixRows<true>(p.Slot(sendSlot) + uint64_t{head} * kState, p.State(head), lane, 128U, 128U);
        #endif
                        }
                    }
                }

            // Stage C for wave cw: Pre-C XOR barrier (Set 3) -> kBits MTE ping-pong all-gather (Set 2).
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                SyncAll<true>();
                HierIntraNodeXorBarrier(p, worker, lane, kBits, nodeBase, localRank,
                                        3U * kBits, cEpoch ^ 0x20000000U, healthy);
                for (uint32_t b = 0U; b < kBits; ++b) {
                        const uint32_t partnerLocal = localRank ^ (1U << b);
                        const uint32_t partnerPe = p.rankToPe[nodeBase + partnerLocal];
                        const uint32_t blockStart = (localRank >> b) << b;
                        const uint32_t sHStart = chBegin + (blockStart * cwHeads) / K;
                        const uint32_t sHEnd = chBegin + ((blockStart + (1U << b)) * cwHeads) / K;
                        const uint64_t bStart = uint64_t{sHStart} * kState;
                        const uint64_t bTotal = uint64_t{sHEnd - sHStart} * kState;
                        KCP_TRACE_SEND_BEGIN(p, _tHwCSend);
                        HierPushStripe(p, p.Slot(sendSlot), bStart, bTotal, partnerPe,
                                       worker, lane, compute, healthy && inboundOk);
                        SyncAll<true>();
                        const uint32_t readyIdx = 2U * kBits + b;
                        if (worker == p.controlWorker && lane == 0 && healthy) {
                            Publish(p.arena + p.window.ready + uint64_t{readyIdx} * kLine,
                                    p.arena + p.window.staging, cEpoch, partnerPe, kScanPayloadEOnly);
                        }
                        KCP_TRACE_SEND_END(p, _tHwCSend);
                        KCP_TRACE_WAIT_BEGIN(p, _tHwCWait);
                        if (worker == p.controlWorker && lane == 1 && healthy) {
                            healthy = Wait(p.arena + p.window.ready + uint64_t{readyIdx} * kLine, cEpoch);
                            if (!healthy) {
                                Mark(p.arena + p.window.received, kError);
                            }
                        }
                        SyncAll<true>();
                        if (worker == p.controlWorker && lane == 0 && healthy && IsErrorMarked(p.arena + p.window.received)) {
                            healthy = false;
                        }
                        KCP_TRACE_WAIT_END(p, _tHwCWait);
                    }
                }
        #endif
            // Final Affine Merge (zero-ComposeSlotPair!) + P0-03 Post-Merge XOR barrier + CachedForward for wave cw!
            if (compute && inboundOk) {
                if (localRank == 0U) {
#if defined(__DAV_C310_VEC__)
                    for (uint32_t head = chBegin + worker; head < chEnd; head += W) {
                        MovePrefixRows<true>(p.State(head), p.Slot(sendSlot) + uint64_t{head} * kState, lane, 128U, 128U);
                    }
#endif
                } else {
                    uint32_t cwIntraRecv = 0U;
                    for (uint32_t d = 1U; d <= localPre; d <<= 1U) {
                        ++cwIntraRecv;
                    }
                    for (uint32_t head = chBegin + worker; head < chEnd; head += W) {
                        work.ApplyIntraPrefixToNodeIn(sendSlot, head, cwIntraRecv - 1U);
                        for (uint32_t s = cwIntraRecv - 1U; s > 0U; --s) {
                            work.template ScanApply<false>(s - 1U, head);
                        }
                    }
                }
            }
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                SyncAll<true>();
                const uint32_t postSet = (cw + 1U == numWaves) ? 1U : ((cw & 1U) ^ 1U);
                HierIntraNodeXorBarrier(p, worker, lane, kBits, nodeBase, localRank,
                                        postSet * kBits, cEpoch ^ 0x40000000U, healthy);
            }
#endif
            if (compute && inboundOk) {
                if (cIsTail && tailSplit) {
        #if defined(__DAV_C310_VEC__)
                        SyncAll<true>();
        #endif
                        work.RunCachedTail(0U, true, nullptr, nullptr);
                    } else {
                        work.RunCachedWave(0U, true, chBegin, chEnd, nullptr, nullptr);
                    }
                }
            }
        }
    }

    // Deferred single UdmaQpQuiet + release all Stage A & Stage B credits cleanly.
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        SyncAll<true>();
        // A2: Once-per-call Node 0 B0 pull-completion ack (off RoCE critical path, protects Slot(0) before free[0] release!).
        if (nodeRank == 0U && K > 1U) {
            HierB0AckTree(p, worker, lane, kBits, nodeBase, localRank,
                          3U * kBits, p.epoch ^ 0x40000000U, healthy);
        }
        if (worker == p.controlWorker && healthy &&
            (IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent))) {
            healthy = false;
        }
        const bool ok = healthy && inboundOk;
        if (worker == p.controlWorker && lane == 0) {
            if (pendingUdmaQuiet) {
                UdmaQpQuiet(pendingUdmaPeer, 0U);
            }
            Mark(p.arena + p.window.sent, ok ? p.epoch : kError);
        }
        // Fix #5 (Site 2): strictly serialize UdmaQpQuiet BEFORE lane 1 releases Stage A Slot(0) credits!
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 1) {
            const bool sent = Wait(p.arena + p.window.sent, p.epoch);
            if (sent && ok) {
                for (uint32_t dist = 1U, slot = 0U; dist <= localPre; dist <<= 1U, ++slot) {
                    Publish(p.arena + p.window.free + uint64_t{slot} * kLine,
                            p.arena + p.window.staging + kLine, 1U,
                            p.rankToPe[p.rank - dist]);
                }
                for (uint32_t r = 0U; r < nBits; ++r) {
                    const uint32_t nodeDist = 1U << r;
                    if (nodeDist <= nodePre) {
                        Publish(p.arena + p.window.free + uint64_t{kBits + r} * kLine,
                                p.arena + p.window.staging + kLine, 1U,
                                p.rankToPe[p.rank - nodeDist * K]);
                    }
                }
            }
            Mark(p.arena + p.window.completed, (sent && ok) ? p.epoch : kError);
        }
    }
#endif
}

} // namespace KcpShmem
#include "multiroot_striped_tree.h"
