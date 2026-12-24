// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "forward_exchange.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && (defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__))
#include "arch35/scan_parallel_exchange.h"
#endif

namespace KcpShmem {

template<bool Cube, class Compute>
__aicore__ inline void RunLocal(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    const bool compute = worker < p.workers;
    if (compute) {
        for (uint32_t segment = 0; segment < p.segments; ++segment) {
            work.RunSegment(segment, false);
        }
    }
#if !defined(__DAV_C310_CUBE__)
    if constexpr (!Cube) {
        // The host drains the stream before reading the completion word.
        if (worker == 0 && lane == 0 && !Wait(p.arena + p.window.completed, kError)) {
            Mark(p.arena + p.window.completed, p.epoch);
        }
    }
#endif
}

#if defined(KCP_SHMEM_REUSE_ZERO_TAIL) && (defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__))

template<class T, bool Cube, class Compute>
__aicore__ inline void RunMultiRoot(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    static_assert(T::isMR);
    RunMultiRootStripedTree<Cube>(p, work, worker, lane);
}

// Both fast schedules may overlap independent packed segments with the receive.
template<bool Cube, bool Flat, class Compute>
__aicore__ inline void PrepareScan(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane,
    bool reuseTail, bool directRelay, bool& ranTrailingLocalSegments, bool& seg0CacheReady)
{
    const bool compute = worker < p.workers;
    const bool incoming = p.firstSource < p.rank;
    const bool usePrepareCache = p.prepareCacheChunks != 0 && incoming &&
        (p.segments == 1 || p.postNumRanks == 0);
    const bool wavePipelinedR0 = Flat && reuseTail && !incoming && (p.segments == 1U) &&
        (p.caches.h0 == nullptr) && ((p.scanFlags & 1U) != 0U) && (p.prepareCacheChunks != 0U) &&
        IsWavePipelinedTailSplit(p);
    if (p.postNumRanks != 0) {
        if (compute) {
            const uint32_t sendSlot = p.window.signals;
            if (wavePipelinedR0) {
                RunWavePipelinedR0<Cube>(p, work, worker, lane, sendSlot);
            } else if (reuseTail) {
                work.ForwardZeroTail(sendSlot, true);
            } else if (directRelay) {
                work.PrepareCacheOnly();
                const auto* b0 = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
                const uint32_t len0 = static_cast<uint32_t>(b0[1] - b0[0]);
                const uint32_t c0 = (len0 + 31U) / 32U;
                const uint32_t pSplit0 = KcpCache32::TailSplitGroup(p.heads, p.workers, c0);
                const uint32_t fullH0 = (pSplit0 > 1U) ? ((p.heads / p.workers) * p.workers) : p.heads;
                if (p.segments == 1U && (p.caches.h0 == nullptr || Compute::kFlatRecompute) &&
                    KcpCache32::CanDualStreamSameHead(c0, len0 / 32U)) {
                    if (pSplit0 == 1U && p.heads <= p.workers) {
                        work.PrepareHalfSubSummaries(0U, p.heads);
                    } else if (pSplit0 > 1U) {
                        if (work.UseV2Cache3Zone() && fullH0 > 0U && fullH0 <= p.workers) {
                            work.PrepareHalfSubSummaries(0U, fullH0);
                        }
                        work.PrepareTailSummaries();
                    } else {
                        work.PrepareTailSummaries();
                    }
                } else {
                    work.PrepareTailSummaries();
                }
            } else if (usePrepareCache) {
                work.SummaryCached(sendSlot);
                seg0CacheReady = true;
            } else
            {
                work.Summary(sendSlot);
            }
        }
    } else if (usePrepareCache) {
        if (compute) {
            // Phase 3 (Packed async overlap): on receive-only packed ranks (post == 0, segments > 1),
            // execute local independent segments 1..S-1 during the upstream comm wait before waiting
            // for incoming H0, then prepare segment 0's cache (bypassing PrepareCache if seg0 < 64 tokens).
            for (uint32_t segment = 1; segment < p.segments; ++segment) {
                work.RunSegment(segment, false);
            }
            const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
            const uint32_t seg0Len = static_cast<uint32_t>(bounds[1] - bounds[0]);
            if (p.segments == 1U || seg0Len >= 64U) {
                work.PrepareCacheOnly();
                const uint32_t c0 = (seg0Len + 31U) / 32U;
                const uint32_t pSplit1 = KcpCache32::TailSplitGroup(p.heads, p.workers, c0);
                const uint32_t fullH1 = (pSplit1 > 1U) ? ((p.heads / p.workers) * p.workers) : p.heads;
                if (p.segments == 1U && (p.caches.h0 == nullptr || Compute::kFlatRecompute) &&
                    KcpCache32::CanDualStreamSameHead(c0, seg0Len / 32U)) {
                    if (pSplit1 == 1U && p.heads <= p.workers) {
                        work.PrepareHalfSubSummaries(0U, p.heads);
                    } else if (pSplit1 > 1U) {
                        if (work.UseV2Cache3Zone() && fullH1 > 0U && fullH1 <= p.workers) {
                            work.PrepareHalfSubSummaries(0U, fullH1);
                        }
                        work.PrepareTailSummaries();
                    } else {
                        work.PrepareTailSummaries();
                    }
                } else {
                    work.PrepareTailSummaries();
                }
                seg0CacheReady = true;
            }
        }
        ranTrailingLocalSegments = (p.segments > 1U);
    }
}

template<class T, bool Cube, class Compute>
__aicore__ inline void RunFlat(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    static_assert(T::isFlat);
    const bool compute = worker < p.workers;
    if (p.exchangeMode == kExchangeNone) {
        RunLocal<Cube>(p, work, worker, lane);
        return;
    }
    if ((p.wavePlan & 1U) != 0U) {
        RunMultiWaveStream<Cube>(p, work, worker, lane);
        return;
    }
    const bool incoming = p.firstSource < p.rank;
    // A packed rank can receive for its first sequence and start a different
    // sequence in its tail. Its seeded or zero-start forward already produces E.
    const bool reuseTail = !p.relativeScores && p.postNumRanks != 0 && (!incoming || p.segments > 1);
    // Wave 57-lite (expB): disable r1 serial directRelay so all ranks run O(log P) doubling.
    const bool directRelay = false;
    bool ranTrailingLocalSegments = false;
    bool seg0CacheReady = false;
    PrepareScan<Cube, true>(p, work, worker, lane, reuseTail, directRelay, ranTrailingLocalSegments, seg0CacheReady);
    bool deferredRelease = false;
    bool scanHealthy = true;
    bool ranPackedMiddle = false;
    bool preparedSeg0InScan = false;
    uint32_t wave0Slot = 32U;
    uint32_t wave0SummarySlot = 32U;
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t seg0Len = static_cast<uint32_t>(bounds[1] - bounds[0]);
    const bool allowSeg0DirectInit = seg0CacheReady ||
        (p.segments > 1U && p.prepareCacheChunks != 0U && p.caches.h0 == nullptr && seg0Len >= 64U);
    GM_ADDR directInit = RunFastScanForward<Cube>(
        p, work, worker, lane, reuseTail, allowSeg0DirectInit, deferredRelease, scanHealthy,
        ranPackedMiddle, preparedSeg0InScan, wave0Slot, wave0SummarySlot);
    const bool useCachedSeg0 = seg0CacheReady || preparedSeg0InScan;
    if (wave0Slot < 32U && useCachedSeg0 && scanHealthy) {
        // Wave 7A: Run Wave 0 [0..workers) immediately while sender's Wave 1 is in flight!
        if (compute) {
            work.RunCachedFull(0, incoming, nullptr, directInit);
        }
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            KCP_TRACE_WAIT_BEGIN(p, _tSchedWaitW1);
            if (worker == p.controlWorker && lane == 1) {
                scanHealthy = LatchScanRound(p, p.window.signals + wave0Slot, p.epoch, scanHealthy, p.window.signals + wave0Slot);
            }
            SyncAll<true>();
            KCP_TRACE_WAIT_END(p, _tSchedWaitW1);
            const uint32_t tailKind = ReadSignalKind(ScanLatch(p, p.window.signals + wave0Slot), p.epoch);
            if (tailKind == 0U) {
                scanHealthy = false;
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
                const uint32_t tailKind = ReadSignalKind(ScanLatch(p, p.window.signals + wave0Slot), p.epoch);
                if (tailKind == 0U) {
                    scanHealthy = false;
                }
            }
        }
#endif
        if (scanHealthy) {
            if (wave0SummarySlot != 32U) {
                const bool preComposed01 = (wave0SummarySlot & kScanFolded01) != 0U;
                wave0SummarySlot &= ~kScanFolded01;
                if (compute) {
                    const uint32_t hBase = (p.heads / p.workers) * p.workers;
                    for (uint32_t head = hBase + worker; head < p.heads; head += p.workers) {
                        work.ApplyScanDirectFromCompactSlot(wave0Slot, wave0SummarySlot, head);
                        for (uint32_t s = wave0SummarySlot; s > 0U; --s) {
                            if (preComposed01 && (s - 1U) == 1U) {
                                continue;
                            }
                            work.template ScanApply<false>(s - 1U, head);
                        }
                    }
                }
#if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    SyncAll<true>();
                }
#endif
            }
            if (compute) {
                work.RunCachedTail(0, incoming, nullptr, directInit);
            }
        }
    } else if (compute) {
        const uint32_t remainingSegments = (ranTrailingLocalSegments || ranPackedMiddle)
            ? 1U
            : (p.segments - static_cast<uint32_t>(reuseTail));
        for (uint32_t segment = 0; segment < remainingSegments; ++segment) {
            if (segment == 0 && useCachedSeg0) {
                work.RunCachedSegment(0, incoming, nullptr, directInit);
            } else {
                work.RunSegment(segment, segment == 0 && incoming);
            }
        }
    }
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        if (deferredRelease) {
            KCP_TRACE_SEND_SCOPE(p);
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 1) {
                ScanRelease(p, p.rank - p.firstSource, scanHealthy);
            }
        }
    }
#endif
}

template<class T, bool Cube, class Compute>
__aicore__ inline void RunCommFallback(const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    static_assert(T::isCommFallback);
    if ((p.scanFlags & kScanFlagMultiRoot2Wave) != 0U) {
        const uint32_t K = (p.scanFlags >> 8U) & 0xffU;
        const uint32_t N = p.ranks / K;
        const bool r4 = (p.scanFlags & kScanFlagStageBRadix4) != 0U;
        const uint32_t slots = MultiRootStageBSlots(N, r4);
        RunMultiRoot2Wave<Cube>(p, work, worker, lane, K, K == 8 ? 3 : K == 4 ? 2 : 1, N, r4, slots);
        return;
    }
    if ((p.wavePlan & 8U) != 0U) {
        RunHierWaveOverlap<Cube>(p, work, worker, lane);
        return;
    }
    const bool compute = worker < p.workers;
    const bool incoming = p.firstSource < p.rank;
    const bool reuseTail = !p.relativeScores && p.postNumRanks != 0 && (!incoming || p.segments > 1);
    bool ranTrailingLocalSegments = false;
    bool seg0CacheReady = false;
    PrepareScan<Cube, false>(p, work, worker, lane, reuseTail, false, ranTrailingLocalSegments, seg0CacheReady);
    bool hierHealthy = true;
    bool hierDeferredUdma = false;
    bool hierUdmaSubmitted = false;
    uint32_t hierUdmaPeer = 0U;
    RunHierarchicalScanForward<Cube>(
        p, work, worker, lane, reuseTail, hierHealthy,
        hierDeferredUdma, hierUdmaSubmitted, hierUdmaPeer);
    if (compute && hierHealthy) {
        const uint32_t remainingSegments = p.segments - static_cast<uint32_t>(reuseTail);
        for (uint32_t segment = 0; segment < remainingSegments; ++segment) {
            if (segment == 0 && seg0CacheReady) {
                work.RunCachedSegment(0, incoming, nullptr, nullptr);
            } else if (!(ranTrailingLocalSegments && segment >= 1U)) {
                work.RunSegment(segment, segment == 0 && incoming);
            }
        }
    }
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        if (hierDeferredUdma) {
            KCP_TRACE_SEND_SCOPE(p);
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0) {
                if (hierUdmaSubmitted) {
                    UdmaQpQuiet(hierUdmaPeer, 0U);
                }
                const bool l0Ok = hierHealthy && !IsErrorMarked(p.arena + p.window.received) &&
                    !IsErrorMarked(p.arena + p.window.sent);
                Mark(p.arena + p.window.sent, l0Ok ? p.epoch : kError);
            }
            // Fix #5: strictly serialize UdmaQpQuiet BEFORE lane 1 releases Stage A credits (Slot(0))!
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 1) {
                const bool sent = Wait(p.arena + p.window.sent, p.epoch);
                const bool l1Ok = sent && hierHealthy && !IsErrorMarked(p.arena + p.window.received);
                if (l1Ok) {
                    uint32_t K = (p.scanFlags >> 8U) & 0xFFU;
                    if (K == 0U && p.ranks >= 16U) {
                        K = 8U;
                    }
                    const uint32_t localPre = (K > 0U) ? (p.rank % K) : 0U;
                    for (uint32_t dist = 1U, slot = 0U; dist <= localPre; dist <<= 1U, ++slot) {
                        Publish(p.arena + p.window.free + uint64_t{slot} * kLine,
                                p.arena + p.window.staging + kLine, 1U,
                                p.rankToPe[p.rank - dist]);
                    }
                }
                Mark(p.arena + p.window.completed, l1Ok ? p.epoch : kError);
            }
        }
    }
#endif
}
#endif


} // namespace KcpShmem
