// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Ascend 950 (A5) SuperPoD 3-State Multi-Root Striped Tree (Phase 1 + Phase 2:
//   - 4-slot UB pipelined 1-Hop shifted MTE Scatter & Gather
//   - 3D-flattened 32-AIC local Hillis-Steele prefix + native 3-state Packed anti-straggler
//   - Unified Radix-2 / Radix-4 1-WQE async UDMA Stage B (QP=1, arbitrary N >= 2)
//   - Adaptive 2-Wave overlap for H >= 32, N >= 2 with physically split pools (0 ABI))
#pragma once

namespace KcpShmem {

// L1 Multi-Card Comm Optimization Switches (all default ON; individually ablatable via -D...=0).
#ifndef KCP_L1_OPT1_STAGEB_FOLD
#define KCP_L1_OPT1_STAGEB_FOLD 1
#endif
#ifndef KCP_L1_OPT2_MTE_BCAST
#define KCP_L1_OPT2_MTE_BCAST 1
#endif
#ifndef KCP_L1_OPT4_UDMA_MQP_BATCH
// Disabled while shmem_session_common.cpp locks UDMA QP=1U (until SHMEM 1.7.0 sparse-peer
// multi-QP is available), eliminating 5 unreachable unsanitized codegen sites.
#define KCP_L1_OPT4_UDMA_MQP_BATCH 0
#endif

constexpr uint32_t kScanFlagMultiRootTree = (1U << 16);
constexpr uint32_t kScanFlagStageBRadix4 = (1U << 17);
constexpr uint32_t kScanFlagMultiRoot2Wave = (1U << 18);
constexpr uint32_t kScanFlagMrBatchHeadsShift = 20U;
constexpr uint32_t kScanFlagMrBatchHeadsMask = 0xFFU;
constexpr uint32_t kWavePlanMrMaxNodeSpanShift = 8U;
constexpr uint32_t kWavePlanMrMaxNodeSpanMask = 0xFFU;
constexpr uint32_t kWavePlanMrDualChassisBridge = (1U << 16);

__aicore__ inline uint32_t MultiRootEffectiveNodeSpan(const GatherForward& p, uint32_t N)
{
    const uint32_t encoded = (p.wavePlan >> kWavePlanMrMaxNodeSpanShift) & kWavePlanMrMaxNodeSpanMask;
    return (encoded != 0U && encoded < N) ? encoded : N;
}
constexpr uint32_t kMrDim = 128U;
constexpr uint16_t kMrBatchCubeDone = 11U;
constexpr uint64_t kMrLatchScratchOffset = 0ULL;
constexpr uint64_t kMrLatchSlotBytes = 64ULL;
constexpr uint32_t kMrMaxLatchSlots = 256U;
constexpr uint32_t kMrLatchSlotsPerBatch = 16U;
constexpr uint32_t kMrMaxStageBRounds = 8U;
static_assert(kMrLatchSlotBytes >= 64ULL && (kMrLatchSlotBytes % kLine) == 0ULL,
              "LatchReadySnapshot32 writes 64 bytes per slot");
static_assert((kMrLatchScratchOffset % kMrLatchSlotBytes) == 0ULL,
              "MR latch scratch offset must be 64-byte aligned");
static_assert(kMrLatchSlotsPerBatch >= 1U + kMrMaxStageBRounds + 2U,
              "Each rolling batch needs scatter(0) + up to 8 Stage B rounds(1..8) + gather(9) + bridge(10)");
static_assert(kMrMaxPhases * kMrLatchSlotsPerBatch <= kMrMaxLatchSlots,
              "All rolling batch latch slots must fit within kMrMaxLatchSlots");
static_assert(kMrLatchScratchOffset + uint64_t{kMrMaxLatchSlots} * kMrLatchSlotBytes <= 16ULL * 1024ULL,
              "MR latch scratch must fit within 16 KiB window.latch region");

__aicore__ inline GM_ADDR MultiRootLatchAddr(const GatherForward& p, uint32_t slotIdx)
{
    return p.arena + p.window.latch + kMrLatchScratchOffset + uint64_t{slotIdx} * kMrLatchSlotBytes;
}

template<bool Cube>
__aicore__ inline void MultiRootAivToCubeBarrier(bool compute)
{
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        SyncAll<true>();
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
        }
    }
#endif
}

// Full MIX (AIC + AIV) barrier between rolling batches so all cache consumers retire
// before any worker overwrites modulo PrepareCache slots in the next batch.
template<bool Cube>
__aicore__ inline void MultiRootMixBatchBarrier(bool compute)
{
#if defined(__DAV_C310_CUBE__)
    if constexpr (Cube) {
        if (compute) {
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<4, PIPE_FIX>(kMrBatchCubeDone);
            CrossCoreSetFlag<4, PIPE_FIX>(kMrBatchCubeDone + 16);
            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
            PipeBarrier<PIPE_ALL>();
        }
    }
#else
    if constexpr (!Cube) {
        if (compute) {
            PipeBarrier<PIPE_ALL>();
            CrossCoreWaitFlag<4, PIPE_MTE2>(kMrBatchCubeDone);
        }
        SyncAll<true>();
        if (compute) {
            CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
        }
    }
#endif
}

__aicore__ inline uint32_t MultiRootBatchEpoch(
    uint32_t hostEpoch, uint32_t batch, uint32_t wave, uint32_t wavesPerBatch)
{
    const uint32_t phase = batch * wavesPerBatch + wave;
    return (hostEpoch << kMrPhaseBits) | phase;
}

__aicore__ inline uint32_t MultiRootWaveEpoch(uint32_t epoch, uint32_t w)
{
    return MultiRootBatchEpoch(epoch, 0U, w, 2U);
}

__aicore__ inline uint32_t CompactPeerIndex(uint32_t peer, uint32_t self)
{
    return (peer < self) ? peer : (peer - 1U);
}

__aicore__ inline uint32_t Compose3StateKind(uint32_t leftKind, uint32_t rightKind)
{
    if (rightKind == kScanPayloadEmptyReset) {
        return kScanPayloadEmptyReset;
    }
    if (rightKind == kScanPayloadEOnly) {
        return kScanPayloadEOnly;
    }
    if (leftKind == kScanPayloadEmptyReset || leftKind == kScanPayloadEOnly) {
        return kScanPayloadEOnly;
    }
    return kScanPayloadFull;
}

__aicore__ inline uint32_t MultiRootStripeStart(uint32_t localRank, uint32_t heads, uint32_t K)
{
    return (localRank * heads) / K;
}

__aicore__ inline uint32_t MultiRootStripeEnd(uint32_t localRank, uint32_t heads, uint32_t K)
{
    return ((localRank + 1U) * heads) / K;
}

__aicore__ inline uint32_t MultiRootStageBRoundFanout(uint32_t N, uint32_t stride, uint32_t radix)
{
    if (N <= stride) {
        return 0U;
    }
    const uint32_t maxJ = (N - 1U) / stride;
    const uint32_t cap = radix - 1U;
    return (maxJ < cap) ? maxJ : cap;
}

__aicore__ inline uint32_t MultiRootStageBSlots(uint32_t N, bool useRadix4)
{
    if (N < 2U) {
        return 0U;
    }
    const uint32_t radix = (useRadix4 && N >= 4U) ? 4U : 2U;
    uint32_t bSlots = 0U;
    for (uint32_t stride = 1U; stride < N; stride *= radix) {
        bSlots += MultiRootStageBRoundFanout(N, stride, radix);
    }
    return bSlots;
}

// W32-3: reuse the first spare full-tree slot for the boundary state.
// Both the payload and its ready/free lines must fit the original window.
__aicore__ inline uint32_t MultiRootStageBNodes(
    const GatherForward& p, uint32_t N, bool useRadix4, uint32_t bSlots)
{
    if ((p.wavePlan & kWavePlanMrDualChassisBridge) != 0U && N >= 4U && (N & 1U) == 0U &&
        MultiRootStageBSlots(N / 2U, useRadix4) < bSlots) {
        return N / 2U;
    }
    return N;
}

__aicore__ inline bool MultiRootFitsConfig(
    const GatherForward& p, uint32_t K, uint32_t N, bool useRadix4, uint32_t& outBSlots)
{
    const uint32_t bSlots = MultiRootStageBSlots(N, useRadix4);
    if (bSlots > 8U) {
        return false;
    }
    const uint32_t maxStripe = (p.heads + K - 1U) / K;
    const uint64_t needStripes = uint64_t{2U * K - 1U + bSlots} * maxStripe;
    const uint64_t availStripes = uint64_t{p.window.signals} * p.heads;
    if (needStripes > availStripes) {
        return false;
    }
    if (N >= 2U && bSlots > p.window.signals) {
        return false;
    }
    if (uint64_t{K + 1U} * maxStripe * kState > p.window.payloadBytes) {
        return false;
    }
    if (N > 2U && uint64_t{2U} * maxStripe * kSummary > p.window.payloadBytes) {
        return false;
    }
    outBSlots = bSlots;
    return true;
}

template<bool SavedMultiRoot = false>
__aicore__ inline bool CanRunMultiRootStripedTree(const GatherForward& p)
{
    if ((p.scanFlags & kScanFlagMultiRootTree) == 0U || p.exchangeMode != kExchangeHierarchicalScan) {
        return false;
    }
    if constexpr (SavedMultiRoot) {
        const bool training = p.caches.h0 != nullptr;
        const bool states = p.caches.h != nullptr;
        if (p.relativeScores || (!training && !states) || states != (p.caches.chunks != 0U) ||
            (p.caches.vNew != nullptr && !(training && states))) {
            return false;
        }
    } else if (p.relativeScores || p.caches.h0 != nullptr || p.caches.h != nullptr || p.caches.chunks != 0U) {
        return false;
    }
    uint32_t K = (p.scanFlags >> 8U) & 0xFFU;
    if (K == 0U) {
        K = (p.ranks >= 8U) ? 8U : p.ranks;
    }
    if (K < 2U || K > 8U || (K & (K - 1U)) != 0U || (p.ranks % K) != 0U || p.heads < K || p.workers == 0U) {
        return false;
    }
    const uint32_t N = p.ranks / K;
    const bool r4 = (p.scanFlags & kScanFlagStageBRadix4) != 0U;
    uint32_t slots = 0U;
    return (!r4 || N >= 4U) && MultiRootFitsConfig(p, K, N, r4, slots);
}

__aicore__ inline bool CanRunMultiRoot2Wave(const GatherForward& p, uint32_t K, uint32_t N, uint32_t bSlots)
{
    // Strictly globally identical across ALL ranks 0..P-1 (kScanFlagMultiRoot2Wave is only set
    // by host/context when len(global_cu_seqlens) == 2 so every rank agrees on segments == 1).
    if ((p.scanFlags & kScanFlagMultiRoot2Wave) == 0U || N < 4U || p.segments != 1U) {
        return false;
    }
    return FitsTwoWave(p.heads, p.workers, K, bSlots, p.window.signals);
}

#if defined(__DAV_C310_VEC__)
__aicore__ inline void MultiRootReleaseStageBCredits(
    const GatherForward& p, uint32_t N, uint32_t K, uint32_t radix, uint32_t interRecvMask)
{
    uint32_t slotBase = 0U;
    for (uint32_t stride = 1U; stride < N; stride *= radix) {
        const uint32_t rf = MultiRootStageBRoundFanout(N, stride, radix);
        for (uint32_t j = 1U; j <= rf; ++j) {
            const uint32_t bSlot = slotBase + j - 1U;
            if ((interRecvMask & (1U << bSlot)) != 0U) {
                Publish(p.arena + p.window.free + uint64_t{bSlot} * kLine,
                        p.arena + p.window.staging + kLine, 1U,
                        p.rankToPe[p.rank - j * stride * K]);
            }
        }
        slotBase += rf;
    }
    // Only B0 consumes a separate credit from A_{M-1}. Each broadcast
    // edge reuses its intra-chassis Stage B credit until gather completes.
    if (p.rank / K == N && (interRecvMask & (1U << slotBase)) != 0U) {
        Publish(p.arena + p.window.free + uint64_t{slotBase} * kLine,
                p.arena + p.window.staging + kLine, 1U, p.rankToPe[p.rank - K]);
    }
}
#endif

__aicore__ inline void MultiRootAddDeferUdmaPeer(uint32_t* peers, uint32_t& cnt, uint32_t tPe)
{
    for (uint32_t i = 0U; i < cnt; ++i) {
        if (peers[i] == tPe) {
            return;
        }
    }
    if (cnt < 8U) {
        peers[cnt++] = tPe;
    }
}

// Local 3-state entry address resolver inside a pool starting at poolBase.
// bufId: 0 = BufA (K entries), 1 = BufB (K-1 entries for k=1..K-1),
//        2 = LocalSend (p.Slot(sendSlot) + (waveHOff + myHStart) * headStride).
__aicore__ inline GM_ADDR MultiRootEntryAddrPool(
    const GatherForward& p, GM_ADDR poolBase, uint32_t bufId, uint32_t k, uint32_t kind,
    uint32_t waveHOff, uint32_t myHStart, uint64_t entryStride, uint32_t K, uint32_t sendSlot, uint32_t localHead)
{
    const uint64_t headStride = (kind == kScanPayloadFull) ? kSummary : kState;
    if (bufId == 2U) {
        return p.Slot(sendSlot) + uint64_t{waveHOff + myHStart + localHead} * headStride;
    }
    GM_ADDR base = (bufId == 0U)
        ? (poolBase + uint64_t{k} * entryStride)
        : (poolBase + uint64_t{K + (k - 1U)} * entryStride);
    return base + uint64_t{localHead} * headStride;
}

template<bool Cube, class Compute>
__aicore__ inline void MultiRootCopyEntryE(
    [[maybe_unused]] Compute& work, GM_ADDR dst, GM_ADDR src, uint32_t srcKind,
    [[maybe_unused]] uint32_t lane, bool bypassSrc, bool bypassDst)
{
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        const uint32_t srcCols = (srcKind == kScanPayloadFull) ? (2U * kMrDim) : kMrDim;
        MovePrefixRowsHint(dst, src, lane, kMrDim, srcCols, bypassSrc, bypassDst);
    }
#else
    (void)dst; (void)src; (void)srcKind; (void)bypassSrc; (void)bypassDst;
#endif
}

// Compose (leftKind @ leftBase) followed by (rightKind @ rightBase) -> (outKind @ dstBase)
// for myStripe heads, splitting (E, M) across 32 AICs when both are kFull.
template<bool Cube, class Compute>
__aicore__ inline void MultiRootComposeStripe(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane, bool compute,
    GM_ADDR leftBase, uint32_t leftKind, GM_ADDR rightBase, uint32_t rightKind,
    GM_ADDR dstBase, uint32_t myStripe, bool bypassLeft, bool bypassRight, bool bypassDst)
{
    const uint32_t outKind = Compose3StateKind(leftKind, rightKind);
    if (compute && outKind != kScanPayloadEmptyReset) {
        const uint64_t leftStride = (leftKind == kScanPayloadFull) ? kSummary : kState;
        const uint64_t rightStride = (rightKind == kScanPayloadFull) ? kSummary : kState;
        const uint64_t dstStride = (outKind == kScanPayloadFull) ? kSummary : kState;
        if (rightKind == kScanPayloadEOnly || leftKind == kScanPayloadEmptyReset) {
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                    MultiRootCopyEntryE<Cube>(
                        work, dstBase + uint64_t{lh} * kState,
                        rightBase + uint64_t{lh} * rightStride, rightKind, lane, bypassRight, bypassDst);
                }
            }
#endif
        } else if (leftKind == kScanPayloadEOnly) {
            for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                work.ApplyAffine3State(
                    leftBase + uint64_t{lh} * leftStride,
                    rightBase + uint64_t{lh} * rightStride,
                    dstBase + uint64_t{lh} * dstStride,
                    static_cast<uint16_t>(kMrDim), true, bypassLeft, bypassRight, bypassDst);
            }
        } else {
            const uint32_t totalTasks = 2U * myStripe;
            for (uint32_t t = worker; t < totalTasks; t += p.workers) {
                const uint32_t lh = t / 2U;
                const bool isM = ((t & 1U) != 0U);
                GM_ADDR lA = leftBase + uint64_t{lh} * kSummary;
                GM_ADDR rA = rightBase + uint64_t{lh} * kSummary;
                GM_ADDR dA = dstBase + uint64_t{lh} * kSummary;
                if (isM) {
                    work.ComposeMOnly3State(lA, rA, dA, bypassLeft, bypassRight, bypassDst);
                } else {
                    work.ApplyAffine3State(lA, rA, dA, static_cast<uint16_t>(2U * kMrDim),
                                           false, bypassLeft, bypassRight, bypassDst);
                }
            }
        }
    }
    MultiRootAivToCubeBarrier<Cube>(compute);
}

// L1-Opt 1: Stage B fold helper eliminating dead M-matrix GEMMs on EOnly-seeded Radix-4 nodes
// (CP64 node 2 & node 3) and collapsing CP64 node 3 from 3 -> 2 sequential MIX barriers via
// Beat-1 parallel (E_0 o S_1 -> hNodeInWork) || (S_2 o S_3 -> pingSlots[workPing]),
// Beat-2 (hNodeInWork o pingSlots[workPing] -> pingSlots[workPing ^ 1]).
// Buffer safety: hNodeInWork = Slot(sendSlot) + K * myStripe * kState (myStripe * kState bytes) is
// disjoint from LocalSend, stageBRecvBase, and pingSlots[0..1], and dead until Step 3 Finalize.
template<bool Cube, class Compute>
__aicore__ inline void MultiRootStageBFoldReceived(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane, bool compute,
    GM_ADDR stageBRecvBase, uint64_t entryStride, uint32_t slotBase, uint32_t recvCnt,
    const uint32_t* recvKindArr, GM_ADDR pingSlots[2], [[maybe_unused]] GM_ADDR hNodeInWork, uint32_t myStripe,
    uint32_t& nodeKind, GM_ADDR& curNodeBase, bool& curNodeBypass, uint32_t& workPing)
{
    if (nodeKind == kScanPayloadEOnly || nodeKind == kScanPayloadEmptyReset) {
        return;
    }
#if KCP_L1_OPT1_STAGEB_FOLD
    // Fast-path A (Dense CP64 Radix-4 node 3): recvCnt==3 with slot[2]==EOnly, slot[1]==Full, slot[0]==Full.
    if (recvCnt == 3U &&
        recvKindArr[slotBase + 2U] == kScanPayloadEOnly &&
        recvKindArr[slotBase + 1U] == kScanPayloadFull &&
        recvKindArr[slotBase + 0U] == kScanPayloadFull) {
        GM_ADDR slot2Base = stageBRecvBase + uint64_t{slotBase + 2U} * entryStride;
        GM_ADDR slot1Base = stageBRecvBase + uint64_t{slotBase + 1U} * entryStride;
        GM_ADDR slot0Base = stageBRecvBase + uint64_t{slotBase + 0U} * entryStride;
        GM_ADDR rDst = pingSlots[workPing];
        GM_ADDR finalDst = pingSlots[workPing ^ 1U];
        if (compute) {
            if (3U * myStripe <= p.workers) {
                const uint32_t totalTasks = 3U * myStripe;
                for (uint32_t t = worker; t < totalTasks; t += p.workers) {
                    if (t < myStripe) {
                        const uint32_t lh = t;
                        work.ApplyAffine3State(
                            slot2Base + uint64_t{lh} * kState,
                            slot1Base + uint64_t{lh} * kSummary,
                            hNodeInWork + uint64_t{lh} * kState,
                            static_cast<uint16_t>(kMrDim), true, true, true, false);
                    } else {
                        const uint32_t rt = t - myStripe;
                        const uint32_t lh = rt >> 1U;
                        const bool isM = ((rt & 1U) != 0U);
                        GM_ADDR lA = slot0Base + uint64_t{lh} * kSummary;
                        GM_ADDR rA = curNodeBase + uint64_t{lh} * kSummary;
                        GM_ADDR dA = rDst + uint64_t{lh} * kSummary;
                        if (isM) {
                            work.ComposeMOnly3State(lA, rA, dA, true, curNodeBypass, true);
                        } else {
                            work.ApplyAffine3State(lA, rA, dA, static_cast<uint16_t>(2U * kMrDim),
                                                   false, true, curNodeBypass, true);
                        }
                    }
                }
            } else {
                const uint32_t totalTasks = 2U * myStripe;
                for (uint32_t t = worker; t < totalTasks; t += p.workers) {
                    if (t < myStripe) {
                        const uint32_t lh = t;
                        work.ApplyAffine3State(
                            slot2Base + uint64_t{lh} * kState,
                            slot1Base + uint64_t{lh} * kSummary,
                            hNodeInWork + uint64_t{lh} * kState,
                            static_cast<uint16_t>(kMrDim), true, true, true, false);
                    } else {
                        const uint32_t lh = t - myStripe;
                        work.ComposeFull3State(
                            slot0Base + uint64_t{lh} * kSummary,
                            curNodeBase + uint64_t{lh} * kSummary,
                            rDst + uint64_t{lh} * kSummary,
                            true, curNodeBypass, true);
                    }
                }
            }
        }
        MultiRootAivToCubeBarrier<Cube>(compute);
        if (compute) {
            for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                work.ApplyAffine3State(
                    hNodeInWork + uint64_t{lh} * kState,
                    rDst + uint64_t{lh} * kSummary,
                    finalDst + uint64_t{lh} * kState,
                    static_cast<uint16_t>(kMrDim), true, false, true, true);
            }
        }
        MultiRootAivToCubeBarrier<Cube>(compute);
        nodeKind = kScanPayloadEOnly;
        curNodeBase = finalDst;
        curNodeBypass = true;
        workPing = (finalDst == pingSlots[0]) ? 1U : 0U;
        return;
    }
    // Fast-path B (Dense CP64 Radix-4 node 2 & Packed EOnly-seeded nodes):
    // Find newest (smallest index) EOnly/EmptyReset slot; if eIdx >= 1 and EOnly, fold left-to-right
    // using {hNodeInWork, pingSlots[workPing]} (neither aliases curNodeBase!), zero dead M GEMMs.
    if (recvCnt >= 2U) {
        uint32_t eIdx = recvCnt;
        for (uint32_t s = 0U; s < recvCnt; ++s) {
            const uint32_t k = recvKindArr[slotBase + s];
            if (k == kScanPayloadEOnly || k == kScanPayloadEmptyReset) {
                eIdx = s;
                break;
            }
        }
        if (eIdx >= 1U && eIdx < recvCnt && recvKindArr[slotBase + eIdx] == kScanPayloadEOnly) {
            GM_ADDR accBase = stageBRecvBase + uint64_t{slotBase + eIdx} * entryStride;
            bool accBypass = true;
            GM_ADDR freePing = pingSlots[workPing];
            bool writeToHWork = ((eIdx & 1U) != 0U);
            for (uint32_t step = eIdx; step > 0U; --step) {
                const uint32_t s = step - 1U;
                GM_ADDR rhsBase = stageBRecvBase + uint64_t{slotBase + s} * entryStride;
                GM_ADDR dstBuf = writeToHWork ? hNodeInWork : freePing;
                const bool dstBypass = !writeToHWork;
                if (compute) {
                    for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                        work.ApplyAffine3State(
                            accBase + uint64_t{lh} * kState,
                            rhsBase + uint64_t{lh} * kSummary,
                            dstBuf + uint64_t{lh} * kState,
                            static_cast<uint16_t>(kMrDim), true, accBypass, true, dstBypass);
                    }
                }
                MultiRootAivToCubeBarrier<Cube>(compute);
                accBase = dstBuf;
                accBypass = dstBypass;
                writeToHWork = !writeToHWork;
            }
            // By parity of writeToHWork, accBase == hNodeInWork (accBypass == false) -> write final result into freePing.
            if (compute) {
                for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                    work.ApplyAffine3State(
                        accBase + uint64_t{lh} * kState,
                        curNodeBase + uint64_t{lh} * kSummary,
                        freePing + uint64_t{lh} * kState,
                        static_cast<uint16_t>(kMrDim), true, accBypass, curNodeBypass, true);
                }
            }
            MultiRootAivToCubeBarrier<Cube>(compute);
            nodeKind = kScanPayloadEOnly;
            curNodeBase = freePing;
            curNodeBypass = true;
            workPing ^= 1U;
            return;
        }
    }
#endif
    // Default right-to-left fold into Pure-Bypass pingSlots[workPing] (all-Full, recvCnt==1, or EmptyReset).
    for (uint32_t j = 0U; j < recvCnt; ++j) {
        if (nodeKind == kScanPayloadEOnly || nodeKind == kScanPayloadEmptyReset) {
            break;
        }
        GM_ADDR lhsBase = stageBRecvBase + uint64_t{slotBase + j} * entryStride;
        const uint32_t lhsKind = recvKindArr[slotBase + j];
        GM_ADDR dstW = pingSlots[workPing];
        workPing ^= 1U;
        MultiRootComposeStripe<Cube>(
            p, work, worker, lane, compute, lhsBase, lhsKind, curNodeBase, nodeKind,
            dstW, myStripe, true, curNodeBypass, true);
        nodeKind = Compose3StateKind(lhsKind, nodeKind);
        curNodeBase = dstW;
        curNodeBypass = true;
    }
}

// Local kBits-round Work-Efficient Sklansky prefix + Occupancy-Aware Fused FullxFull (0 comm).
// Preserves strict D15 CACHE_MODE_DISABLE on BufA (dstBuf==0, future remote Scatter target)
// and Stage B tail slot (N>=2 && k==K-1), while leaving untouched Sklansky entries in place.
template<bool Cube, class Compute>
__aicore__ inline void MultiRootLocalHillisSteele(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane, bool compute,
    GM_ADDR poolBase, uint32_t K, uint32_t kBits, uint32_t N, uint32_t localRank,
    uint32_t waveHOff, uint32_t myHStart, uint32_t myStripe, uint64_t entryStride, uint32_t sendSlot,
    uint32_t curKind[8], uint32_t curBuf[8], bool remoteOrigin[8])
{
    for (uint32_t s = 0U; s < K; ++s) {
        remoteOrigin[s] = (s != localRank);
    }
    for (uint32_t r = 0U; r < kBits; ++r) {
        const uint32_t d = 1U << r;
        uint32_t fullPairK[8];
        uint32_t fullPairLeft[8];
        uint32_t fullPairDstBuf[8];
        uint32_t fullPairCount = 0U;
        uint32_t eOnlyPairK[8];
        uint32_t eOnlyPairLeft[8];
        uint32_t eOnlyPairDstBuf[8];
        uint32_t eOnlyPairCount = 0U;
        uint32_t copyTaskK[8];
        uint32_t copyTaskDstBuf[8];
        uint32_t copyPairCount = 0U;
        uint32_t nextKind[8];
        uint32_t nextBuf[8];
        bool nextRemote[8];
        for (uint32_t k = 0U; k < K; ++k) {
            nextKind[k] = curKind[k];
            nextBuf[k] = curBuf[k];
            nextRemote[k] = remoteOrigin[k];
        }
        for (uint32_t k = 0U; k < K; ++k) {
            if ((k & d) == 0U) {
                continue;
            }
            // Single-node N == 1 never reads P[K - 1] as a left operand nor in Stage B/Gather.
            if (N == 1U && k == K - 1U) {
                continue;
            }
            const uint32_t left = (k & ~(2U * d - 1U)) + d - 1U;
            const uint32_t lk = curKind[left];
            const uint32_t rk = curKind[k];
            const uint32_t nk = Compose3StateKind(lk, rk);
            const uint32_t dstBufK = (curBuf[k] == 1U) ? 0U : 1U;
            const bool bypassDstK = (dstBufK == 0U) || (N >= 2U && k == K - 1U);
            nextKind[k] = nk;
            if (nk == kScanPayloadEmptyReset) {
                nextBuf[k] = dstBufK;
                nextRemote[k] = bypassDstK;
                continue;
            }
            if (rk == kScanPayloadEOnly || lk == kScanPayloadEmptyReset) {
                // Keep untouched unless currently in Slot(sendSlot) or final Stage B tail needs pure-bypass slot.
                if (curBuf[k] == 2U || (N >= 2U && k == K - 1U && !remoteOrigin[k])) {
                    copyTaskK[copyPairCount] = k;
                    copyTaskDstBuf[copyPairCount] = dstBufK;
                    ++copyPairCount;
                    nextBuf[k] = dstBufK;
                    nextRemote[k] = bypassDstK;
                }
            } else if (lk == kScanPayloadEOnly) {
                eOnlyPairK[eOnlyPairCount] = k;
                eOnlyPairLeft[eOnlyPairCount] = left;
                eOnlyPairDstBuf[eOnlyPairCount] = dstBufK;
                ++eOnlyPairCount;
                nextBuf[k] = dstBufK;
                nextRemote[k] = bypassDstK;
            } else {
                fullPairK[fullPairCount] = k;
                fullPairLeft[fullPairCount] = left;
                fullPairDstBuf[fullPairCount] = dstBufK;
                ++fullPairCount;
                nextBuf[k] = dstBufK;
                nextRemote[k] = bypassDstK;
            }
        }
        if (compute) {
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                // Preserve P[0] on localRank == 0 into unused BufA[0] so Slot(sendSlot) is 100% free after Round 0.
                if (r == 0U && localRank == 0U && curKind[0] != kScanPayloadEmptyReset) {
                    const bool full0 = (curKind[0] == kScanPayloadFull);
                    const uint32_t cols0 = full0 ? (2U * kMrDim) : kMrDim;
                    const uint64_t stride0 = full0 ? kSummary : kState;
                    for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                        GM_ADDR src0 = p.Slot(sendSlot) + uint64_t{waveHOff + myHStart + lh} * stride0;
                        GM_ADDR dst0 = poolBase + uint64_t{lh} * stride0;
                        // BufA[0] is a remote-MTE Scatter target in future epochs -> pure HBM-direct (zero dirty L2!).
                        MovePrefixRowsHint(dst0, src0, lane, cols0, cols0, false, true);
                        if (full0) {
                            MovePrefixRowsHint(dst0 + kMrDim * sizeof(float), src0 + kMrDim * sizeof(float),
                                               lane, cols0, cols0, false, true);
                        }
                    }
                }
                const uint32_t totalCopies = copyPairCount * myStripe;
                for (uint32_t t = worker; t < totalCopies; t += p.workers) {
                    const uint32_t cIdx = t / myStripe;
                    const uint32_t lh = t % myStripe;
                    const uint32_t k = copyTaskK[cIdx];
                    const uint32_t dstBufK = copyTaskDstBuf[cIdx];
                    const bool bypassSrc = remoteOrigin[k];
                    const bool bypassDst = (dstBufK == 0U) || (N >= 2U && k == K - 1U);
                    GM_ADDR srcAddr = MultiRootEntryAddrPool(
                        p, poolBase, curBuf[k], k, curKind[k], waveHOff, myHStart, entryStride, K, sendSlot, lh);
                    GM_ADDR dstAddr = MultiRootEntryAddrPool(
                        p, poolBase, dstBufK, k, nextKind[k], waveHOff, myHStart, entryStride, K, sendSlot, lh);
                    MultiRootCopyEntryE<Cube>(work, dstAddr, srcAddr, curKind[k], lane, bypassSrc, bypassDst);
                }
            }
#endif
            const uint32_t fullTasks = fullPairCount * myStripe;
            const uint32_t eOnlyTasks = eOnlyPairCount * myStripe;
            // Occupancy-aware B1 fusion: fuse FullxFull pairs via ComposeFull3State (1 M_right load)
            // whenever it never adds an extra GEMM wave on the slowest worker.
            uint32_t fusedFullTasks = 0U;
            if (fullTasks > 0U && fullTasks + eOnlyTasks <= p.workers && 2U * fullTasks + eOnlyTasks > p.workers) {
                fusedFullTasks = fullTasks;
            } else if (fullTasks >= p.workers) {
                const uint32_t rem = fullTasks % p.workers;
                fusedFullTasks = (rem > 0U && rem + eOnlyTasks <= p.workers && 2U * rem + eOnlyTasks > p.workers)
                    ? fullTasks
                    : ((fullTasks / p.workers) * p.workers);
            }
            if (fusedFullTasks == fullTasks && fullTasks > 0U && fullTasks + eOnlyTasks <= p.workers) {
                const uint32_t totalTasks = fullTasks + eOnlyTasks;
                for (uint32_t t = worker; t < totalTasks; t += p.workers) {
                    if (t < fullTasks) {
                        const uint32_t pIdx = t / myStripe;
                        const uint32_t lh = t % myStripe;
                        const uint32_t k = fullPairK[pIdx];
                        const uint32_t left = fullPairLeft[pIdx];
                        const uint32_t dstBufK = fullPairDstBuf[pIdx];
                        const bool bypassLeft = remoteOrigin[left];
                        const bool bypassRight = remoteOrigin[k];
                        const bool bypassDst = (dstBufK == 0U) || (N >= 2U && k == K - 1U);
                        GM_ADDR leftAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[left], left, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        GM_ADDR rightAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[k], k, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        GM_ADDR dstAddr = MultiRootEntryAddrPool(
                            p, poolBase, dstBufK, k, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        work.ComposeFull3State(leftAddr, rightAddr, dstAddr, bypassLeft, bypassRight, bypassDst);
                    } else {
                        const uint32_t eT = t - fullTasks;
                        const uint32_t eIdx = eT / myStripe;
                        const uint32_t lh = eT % myStripe;
                        const uint32_t k = eOnlyPairK[eIdx];
                        const uint32_t left = eOnlyPairLeft[eIdx];
                        const uint32_t dstBufK = eOnlyPairDstBuf[eIdx];
                        const bool bypassLeft = remoteOrigin[left];
                        const bool bypassRight = remoteOrigin[k];
                        const bool bypassDst = (dstBufK == 0U) || (N >= 2U && k == K - 1U);
                        GM_ADDR leftAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[left], left, kScanPayloadEOnly, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        GM_ADDR rightAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[k], k, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        GM_ADDR dstAddr = MultiRootEntryAddrPool(
                            p, poolBase, dstBufK, k, kScanPayloadEOnly, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        work.ApplyAffine3State(leftAddr, rightAddr, dstAddr, static_cast<uint16_t>(kMrDim), true,
                                               bypassLeft, bypassRight, bypassDst);
                    }
                }
            } else {
                for (uint32_t t = worker; t < fusedFullTasks; t += p.workers) {
                    const uint32_t pIdx = t / myStripe;
                    const uint32_t lh = t % myStripe;
                    const uint32_t k = fullPairK[pIdx];
                    const uint32_t left = fullPairLeft[pIdx];
                    const uint32_t dstBufK = fullPairDstBuf[pIdx];
                    const bool bypassLeft = remoteOrigin[left];
                    const bool bypassRight = remoteOrigin[k];
                    const bool bypassDst = (dstBufK == 0U) || (N >= 2U && k == K - 1U);
                    GM_ADDR leftAddr = MultiRootEntryAddrPool(
                        p, poolBase, curBuf[left], left, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                    GM_ADDR rightAddr = MultiRootEntryAddrPool(
                        p, poolBase, curBuf[k], k, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                    GM_ADDR dstAddr = MultiRootEntryAddrPool(
                        p, poolBase, dstBufK, k, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                    work.ComposeFull3State(leftAddr, rightAddr, dstAddr, bypassLeft, bypassRight, bypassDst);
                }
                const uint32_t remFull = fullTasks - fusedFullTasks;
                const uint32_t remSingleGemms = 2U * remFull + eOnlyTasks;
                for (uint32_t t = worker; t < remSingleGemms; t += p.workers) {
                    if (t < 2U * remFull) {
                        const uint32_t fT = fusedFullTasks + (t >> 1U);
                        const bool isM = ((t & 1U) != 0U);
                        const uint32_t pIdx = fT / myStripe;
                        const uint32_t lh = fT % myStripe;
                        const uint32_t k = fullPairK[pIdx];
                        const uint32_t left = fullPairLeft[pIdx];
                        const uint32_t dstBufK = fullPairDstBuf[pIdx];
                        const bool bypassLeft = remoteOrigin[left];
                        const bool bypassRight = remoteOrigin[k];
                        const bool bypassDst = (dstBufK == 0U) || (N >= 2U && k == K - 1U);
                        GM_ADDR leftAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[left], left, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        GM_ADDR rightAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[k], k, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        GM_ADDR dstAddr = MultiRootEntryAddrPool(
                            p, poolBase, dstBufK, k, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        if (isM) {
                            work.ComposeMOnly3State(leftAddr, rightAddr, dstAddr, bypassLeft, bypassRight, bypassDst);
                        } else {
                            work.ApplyAffine3State(leftAddr, rightAddr, dstAddr, static_cast<uint16_t>(2U * kMrDim), false,
                                                   bypassLeft, bypassRight, bypassDst);
                        }
                    } else {
                        const uint32_t eT = t - 2U * remFull;
                        const uint32_t eIdx = eT / myStripe;
                        const uint32_t lh = eT % myStripe;
                        const uint32_t k = eOnlyPairK[eIdx];
                        const uint32_t left = eOnlyPairLeft[eIdx];
                        const uint32_t dstBufK = eOnlyPairDstBuf[eIdx];
                        const bool bypassLeft = remoteOrigin[left];
                        const bool bypassRight = remoteOrigin[k];
                        const bool bypassDst = (dstBufK == 0U) || (N >= 2U && k == K - 1U);
                        GM_ADDR leftAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[left], left, kScanPayloadEOnly, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        GM_ADDR rightAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[k], k, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        GM_ADDR dstAddr = MultiRootEntryAddrPool(
                            p, poolBase, dstBufK, k, kScanPayloadEOnly, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        work.ApplyAffine3State(leftAddr, rightAddr, dstAddr, static_cast<uint16_t>(kMrDim), true,
                                               bypassLeft, bypassRight, bypassDst);
                    }
                }
            }
        }
        if (r == 0U && localRank == 0U) {
            nextBuf[0] = 0U;
            nextRemote[0] = true;
        }
        for (uint32_t k = 0U; k < K; ++k) {
            curKind[k] = nextKind[k];
            curBuf[k] = nextBuf[k];
            remoteOrigin[k] = nextRemote[k];
        }
        MultiRootAivToCubeBarrier<Cube>(compute);
    }
}

// Local 1-round parallel Final Apply + 4-slot pipelined 1-Hop shifted E-only Gather into p.State!
// Drains deferred UDMA QPs BEFORE Gather publishes ready signals (fixing P0-04 cross-epoch overwrite!).
template<bool Cube, class Compute>
__aicore__ inline void MultiRootFinalApplyAndGather(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane, bool compute,
    GM_ADDR poolBase, uint32_t K, uint32_t kBits, uint32_t nodeBase, uint32_t localRank,
    uint32_t waveHOff, uint32_t myHStart, uint32_t myStripe, uint64_t entryStride, uint32_t sendSlot,
    const uint32_t curKind[8], const uint32_t curBuf[8], const bool remoteOrigin[8],
    uint32_t hNodeInKind, GM_ADDR hNodeInAddr, GM_ADDR hNodeInWork,
    bool directGatherReady, uint32_t gatherRdyBase, uint32_t waveEpoch,
    bool drainDeferBeforePublish, const uint32_t* deferUdmaPeers, uint32_t& deferUdmaCnt,
    uint32_t gatherLatchSlot, bool& inboundOk, bool& healthy)
{
    uint32_t hInKind[8];
    GM_ADDR gatherSrc[8];
    GM_ADDR gatherStageBase = p.Slot(sendSlot);
    for (uint32_t k = 0U; k < K; ++k) {
        hInKind[k] = kScanPayloadEmptyReset;
        gatherSrc[k] = gatherStageBase + uint64_t{k} * myStripe * kState;
    }

    if (inboundOk) {
        uint32_t applyK[8];
        uint32_t applyCount = 0U;
        uint32_t copyK[8];
        uint32_t copyCount = 0U;
        for (uint32_t k = 0U; k < K; ++k) {
            if (k == 0U) {
                hInKind[0] = hNodeInKind;
                if (hNodeInKind == kScanPayloadEOnly) {
                    if (localRank == 0U) {
                        copyK[copyCount++] = 0U;
                    } else {
                        gatherSrc[0] = hNodeInAddr;
                    }
                }
            } else {
                const uint32_t pk = curKind[k - 1U];
                const uint32_t hk = Compose3StateKind(hNodeInKind, pk);
                hInKind[k] = (hk == kScanPayloadEmptyReset) ? kScanPayloadEmptyReset : kScanPayloadEOnly;
                if (hk == kScanPayloadEmptyReset) {
                    continue;
                }
                if (pk == kScanPayloadFull && hNodeInKind == kScanPayloadEOnly) {
                    applyK[applyCount++] = k;
                } else {
                    if (k == localRank) {
                        copyK[copyCount++] = k;
                    } else if (pk == kScanPayloadEOnly) {
                        gatherSrc[k] = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[k - 1U], k - 1U, pk, waveHOff, myHStart, entryStride, K, sendSlot, 0U);
                    } else {
                        copyK[copyCount++] = k;
                    }
                }
            }
        }

        const bool hNodeInRemoteBypass = (hNodeInAddr != hNodeInWork);
        if (compute) {
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                const uint32_t totalCopies = copyCount * myStripe;
                for (uint32_t t = worker; t < totalCopies; t += p.workers) {
                    const uint32_t cIdx = t / myStripe;
                    const uint32_t lh = t % myStripe;
                    const uint32_t k = copyK[cIdx];
                    GM_ADDR dstAddr = (k == localRank)
                        ? p.State(waveHOff + myHStart + lh)
                        : (gatherStageBase + (uint64_t{k} * myStripe + lh) * kState);
                    const bool bypassDst = (k == localRank);
                    if (k == 0U) {
                        MultiRootCopyEntryE<Cube>(work, dstAddr, hNodeInAddr + uint64_t{lh} * kState,
                                                  kScanPayloadEOnly, lane, hNodeInRemoteBypass, bypassDst);
                    } else {
                        const uint32_t pk = curKind[k - 1U];
                        const bool bypassSrc = remoteOrigin[k - 1U];
                        GM_ADDR srcAddr = MultiRootEntryAddrPool(
                            p, poolBase, curBuf[k - 1U], k - 1U, pk, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                        MultiRootCopyEntryE<Cube>(work, dstAddr, srcAddr, pk, lane, bypassSrc, bypassDst);
                    }
                }
            }
#endif
            const uint32_t totalApply = applyCount * myStripe;
            for (uint32_t t = worker; t < totalApply; t += p.workers) {
                const uint32_t aIdx = t / myStripe;
                const uint32_t lh = t % myStripe;
                const uint32_t k = applyK[aIdx];
                const bool bypassSum = remoteOrigin[k - 1U];
                const bool bypassDst = (k == localRank);
                GM_ADDR dstAddr = (k == localRank)
                    ? p.State(waveHOff + myHStart + lh)
                    : (gatherStageBase + (uint64_t{k} * myStripe + lh) * kState);
                GM_ADDR sumAddr = MultiRootEntryAddrPool(
                    p, poolBase, curBuf[k - 1U], k - 1U, kScanPayloadFull, waveHOff, myHStart, entryStride, K, sendSlot, lh);
                work.ApplyAffine3State(
                    hNodeInAddr + uint64_t{lh} * kState, sumAddr, dstAddr,
                    static_cast<uint16_t>(kMrDim), true, hNodeInRemoteBypass, bypassSum, bypassDst);
            }
        }
    }

#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        SyncAll<true>();
        KCP_TRACE_SEND_BEGIN(p, _tMrGathSend);
        const bool sendOk = healthy && inboundOk && !IsErrorMarked(p.arena + p.window.sent);
        if (sendOk) {
            const uint64_t gatherBytes = uint64_t{myStripe} * kState;
            GM_ADDR mteDsts[8];
            GM_ADDR mteSrcs[8];
            uint64_t mteBytes[8];
            uint32_t mtePeers[8];
            uint8_t mteBypass[8];
            uint32_t mteCnt = 0U;
            for (uint32_t step = 1U; step < K; ++step) {
                const uint32_t dst = (localRank + step) % K;
                if (hInKind[dst] == kScanPayloadEmptyReset) {
                    continue;
                }
                const uint32_t dstPe = static_cast<uint32_t>(p.rankToPe[nodeBase + dst]);
                GM_ADDR srcAddr = gatherSrc[dst];
                GM_ADDR dstAddr = p.State(waveHOff + myHStart);
                const bool bypassSrc = (dst == 0U && gatherSrc[0] != hNodeInWork) ||
                                       (dst > 0U && remoteOrigin[dst - 1U] &&
                                        gatherSrc[dst] != gatherStageBase + uint64_t{dst} * myStripe * kState);
                if (IsMtePeer(dstPe)) {
                    mteDsts[mteCnt] = dstAddr;
                    mteSrcs[mteCnt] = srcAddr;
                    mteBytes[mteCnt] = gatherBytes;
                    mtePeers[mteCnt] = dstPe;
                    mteBypass[mteCnt] = bypassSrc ? 1U : 0U;
                    ++mteCnt;
                } else if (IsUdmaPeer(dstPe)) {
                    PutRangeUdmaParallel(dstAddr, srcAddr, gatherBytes, dstPe, worker, lane, p.workers,
                                         p.controlWorker, compute, sendOk);
                } else {
                    if (worker == p.controlWorker && lane == 0 && healthy) {
                        PutBytes(dstAddr, srcAddr, static_cast<uint32_t>(gatherBytes), dstPe, 0U);
                    }
                }
            }
            if (compute && mteCnt > 0U) {
                PutMultiPeerShiftMtePipelined(
                    mteDsts, mteSrcs, mteBytes, mtePeers, mteBypass, mteCnt, worker, p.workers, lane);
            }
        }
        SyncAll<true>();
        // P0-04: Drain deferred async UDMA QPs BEFORE Gather publishes ready signals so no intra-node
        // peer can advance to epoch e+1 Scatter and overwrite local poolW[0] while UDMA still reads it!
        if (drainDeferBeforePublish) {
            if (worker == p.controlWorker && lane == 0) {
                for (uint32_t q = 0U; q < deferUdmaCnt; ++q) {
                    UdmaQpQuiet(deferUdmaPeers[q], 0U);
                }
                deferUdmaCnt = 0U;
            }
            SyncAll<true>();
        }
        KCP_TRACE_SEND_END(p, _tMrGathSend);
        KCP_TRACE_WAIT_BEGIN(p, _tMrGathWait);
        if (directGatherReady) {
            if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                PublishMultiPeerShiftMte(p.arena + p.window.ready, p.arena + p.window.staging,
                                         waveEpoch, kScanPayloadEOnly, p.rankToPe, nodeBase, localRank, K,
                                         gatherRdyBase);
            }
            if (worker == p.controlWorker && lane == 1 && healthy) {
                healthy = WaitMonotonic(p.arena + p.window.ready + uint64_t{gatherRdyBase} * kLine,
                                        waveEpoch, K - 1U, true);
                if (!healthy) {
                    Mark(p.arena + p.window.received, kError);
                }
            }
            SyncAll<true>();
        } else {
            HierIntraNodeXorBarrier(p, worker, lane, kBits, nodeBase, localRank, gatherRdyBase, waveEpoch, healthy);
        }
        KCP_TRACE_WAIT_END(p, _tMrGathWait);
        if (worker == p.controlWorker && healthy &&
            (IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent))) {
            healthy = false;
        }
        // P0-12 FIX: Latch Gather health into disjoint scratch slot so BOTH AIV and Cube
        // observe timeout/error via inboundOk and skip post-Gather CachedForward on dirty H0.
        GM_ADDR gatherLatch = MultiRootLatchAddr(p, gatherLatchSlot);
        if (worker == p.controlWorker && lane == 1) {
            LatchReadySnapshot32(gatherLatch, nullptr, 0U, 0U, healthy && inboundOk);
        }
        SyncAll<true>();
        if (!ReadLatchedSnapshot32(gatherLatch, 0U, nullptr)) {
            inboundOk = false;
            healthy = false;
        }
        if (compute) {
            CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
        }
    }
#else
    (void)healthy; (void)nodeBase; (void)kBits; (void)directGatherReady; (void)gatherRdyBase; (void)waveEpoch;
    (void)drainDeferBeforePublish; (void)deferUdmaPeers; (void)deferUdmaCnt;
    if constexpr (Cube) {
        if (compute) {
            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
            PipeBarrier<PIPE_ALL>();
            if (!ReadLatchedSnapshot32(MultiRootLatchAddr(p, gatherLatchSlot), 0U, nullptr)) {
                inboundOk = false;
            }
        }
    }
#endif
}

// Phase 2 Adaptive 2-Wave Multi-Root Striped Tree (H >= 32, N >= 2, segments == 1):
// Overlaps Wave 0 cross-node Stage B 100% behind Wave 1 PrepareCache + BlockSummary + Scatter + LocalPrefix,
// and overlaps Wave 1 Stage B 100% behind Wave 0 FinalApply + Gather + CachedForward!
template<bool Cube, class Compute>
__aicore__ __attribute__((noinline)) void RunMultiRoot2Wave(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane,
    uint32_t K, uint32_t kBits, uint32_t N, bool useRadix4, uint32_t bSlots)
{
    KCP_TRACE_TAG(p, 5U);
    const uint32_t nodeRank = p.rank / K;
    const uint32_t localRank = p.rank % K;
    const uint32_t nodeBase = nodeRank * K;
    const bool compute = worker < p.workers;
    const uint32_t sendSlot = p.window.signals;
    const uint32_t pre = p.rank - p.firstSource;
    const uint32_t post = p.postNumRanks;
    const bool incoming = pre > 0U;
    const uint32_t myKind = (post == 0U)
        ? kScanPayloadEmptyReset
        : ((pre == 0U) ? kScanPayloadEOnly : kScanPayloadFull);

    const uint32_t hWave = p.heads / 2U;
    const uint32_t myHStart = MultiRootStripeStart(localRank, hWave, K);
    const uint32_t myStripe = MultiRootStripeEnd(localRank, hWave, K) - myHStart;
    const uint64_t entryStride = uint64_t{myStripe} * kSummary;
    const uint32_t maxStripeW = (hWave + K - 1U) / K;
    const uint64_t halfPoolBytes = uint64_t{2U * K - 1U + bSlots} * maxStripeW * kSummary;
    GM_ADDR poolW[2] = {p.Slot(0U), p.Slot(0U) + halfPoolBytes};
    GM_ADDR stageBRecvW[2] = {
        poolW[0] + uint64_t{2U * K - 1U} * entryStride,
        poolW[1] + uint64_t{2U * K - 1U} * entryStride,
    };

    const uint32_t gatherRdyBase = K - 1U;
    const uint32_t stageBRdyBaseW[2] = {2U * (K - 1U), 2U * (K - 1U) + bSlots};
    const uint32_t waveEpochW[2] = {MultiRootWaveEpoch(p.epoch, 0U), MultiRootWaveEpoch(p.epoch, 1U)};

    const uint32_t radix = (useRadix4 && N >= 4U) ? 4U : 2U;
    const uint32_t fanout = radix - 1U;

    bool inboundOk = true;
    uint32_t curKindW[2][8];
    uint32_t curBufW[2][8];
    bool remoteOriginW[2][8];
    uint32_t nodeKindW[2] = {kScanPayloadEmptyReset, kScanPayloadEmptyReset};
    GM_ADDR nodeBaseAddrW[2] = {nullptr, nullptr};
    uint32_t interRecvMask = 0U;
    uint32_t recvKindW[2][8];
    for (uint32_t w = 0U; w < 2U; ++w) {
        for (uint32_t i = 0U; i < 8U; ++i) {
            recvKindW[w][i] = 0U;
            remoteOriginW[w][i] = false;
        }
    }

    uint32_t deferUdmaPeers[8];
    uint32_t deferUdmaCnt = 0U;
    bool anyDeferUdma = false;

#if defined(__DAV_C310_VEC__)
    bool healthy = true;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
    }
#else
    bool healthy = true;
#endif

    // === Phase A: Wave 0 & Wave 1 Compute -> Scatter -> Hillis-Steele -> Async Stage B Launch ===
    for (uint32_t w = 0U; w < 2U; ++w) {
        const uint32_t hBeg = w * hWave;
        const uint32_t hEnd = hBeg + hWave;
        if (compute) {
            if (post == 0U) {
                // myKind == kEmptyReset: send Scatter first, PrepareCacheWave in wait window!
            } else if (pre == 0U) {
                work.ForwardZeroTailWave(sendSlot, hBeg, hEnd, 0U);
            } else {
                work.PrepareCacheWave(hBeg, hEnd);
                work.BlockSummaryWave(sendSlot, hBeg, hEnd, false);
            }
        }
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            KCP_TRACE_SEND_SCOPE(p);
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0) {
                if (!healthy || IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent)) {
                    healthy = false;
                    Mark(p.arena + p.window.sent, kError);
                }
            }
            const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
                if (myKind != kScanPayloadEmptyReset && sendOk) {
                    const uint64_t headBytes = (myKind == kScanPayloadFull) ? kSummary : kState;
                    GM_ADDR mteDsts[8];
                    GM_ADDR mteSrcs[8];
                    uint64_t mteBytes[8];
                    uint32_t mtePeers[8];
                    uint8_t mteBypass[8];
                    uint32_t mteCnt = 0U;
                    for (uint32_t step = 1U; step < K; ++step) {
                        const uint32_t dst = (localRank + step) % K;
                        const uint32_t dstHStart = MultiRootStripeStart(dst, hWave, K);
                        const uint32_t dstStripe = MultiRootStripeEnd(dst, hWave, K) - dstHStart;
                        const uint64_t bytes = uint64_t{dstStripe} * headBytes;
                        const uint32_t dstPe = static_cast<uint32_t>(p.rankToPe[nodeBase + dst]);
                        GM_ADDR srcAddr = p.Slot(sendSlot) + uint64_t{hBeg + dstHStart} * headBytes;
                        GM_ADDR dstAddr = poolW[w] + uint64_t{localRank} * uint64_t{dstStripe} * kSummary;
                        if (IsMtePeer(dstPe)) {
                            mteDsts[mteCnt] = dstAddr;
                            mteSrcs[mteCnt] = srcAddr;
                            mteBytes[mteCnt] = bytes;
                            mtePeers[mteCnt] = dstPe;
                            mteBypass[mteCnt] = 0U;
                            ++mteCnt;
                        } else if (IsUdmaPeer(dstPe)) {
                            PutRangeUdmaParallel(dstAddr, srcAddr, bytes, dstPe, worker, lane, p.workers,
                                                 p.controlWorker, compute, sendOk);
                        } else {
                            if (worker == p.controlWorker && lane == 0 && healthy) {
                                PutBytes(dstAddr, srcAddr, static_cast<uint32_t>(bytes), dstPe, 0U);
                            }
                        }
                    }
                    if (compute && mteCnt > 0U) {
                        PutMultiPeerShiftMtePipelined(
                            mteDsts, mteSrcs, mteBytes, mtePeers, mteBypass, mteCnt, worker, p.workers, lane);
                    }
                }
                SyncAll<true>();
                if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                    PublishMultiPeerShiftMte(p.arena + p.window.ready, p.arena + p.window.staging,
                                             waveEpochW[w], myKind, p.rankToPe, nodeBase, localRank, K, 0U);
                }
            }
#endif
        if (compute && post == 0U && incoming) {
            work.PrepareCacheWave(hBeg, hEnd);
        }
        GM_ADDR scatterLatch = MultiRootLatchAddr(p, w);
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            KCP_TRACE_WAIT_SCOPE(p);
            if (worker == p.controlWorker && lane == 1) {
                if (healthy) {
                    healthy = WaitMonotonic(p.arena + p.window.ready, waveEpochW[w], K - 1U, true);
                }
                LatchReadySnapshot32(scatterLatch, p.arena + p.window.ready, waveEpochW[w], K - 1U, healthy);
                if (!healthy) {
                    Mark(p.arena + p.window.received, kError);
                }
            }
            SyncAll<true>();
            uint32_t snapKinds[8];
            const bool snapOk = ReadLatchedSnapshot32(scatterLatch, K - 1U, snapKinds);
            if (!snapOk) {
                inboundOk = false;
                healthy = false;
            }
            for (uint32_t s = 0U; s < K; ++s) {
                if (s == localRank) {
                    curKindW[w][s] = myKind;
                    curBufW[w][s] = 2U;
                } else {
                    const uint32_t idx = CompactPeerIndex(s, localRank);
                    curKindW[w][s] = snapKinds[idx];
                    curBufW[w][s] = 0U;
                }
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
                uint32_t snapKinds[8];
                const bool snapOk = ReadLatchedSnapshot32(scatterLatch, K - 1U, snapKinds);
                if (!snapOk) {
                    inboundOk = false;
                }
                for (uint32_t s = 0U; s < K; ++s) {
                    if (s == localRank) {
                        curKindW[w][s] = myKind;
                        curBufW[w][s] = 2U;
                    } else {
                        const uint32_t idx = CompactPeerIndex(s, localRank);
                        curKindW[w][s] = snapKinds[idx];
                        curBufW[w][s] = 0U;
                    }
                }
            }
        }
#endif
        if (inboundOk) {
            MultiRootLocalHillisSteele<Cube>(
                p, work, worker, lane, compute, poolW[w], K, kBits, N, localRank,
                hBeg, myHStart, myStripe, entryStride, sendSlot, curKindW[w], curBufW[w], remoteOriginW[w]);
            nodeKindW[w] = curKindW[w][K - 1U];
            nodeBaseAddrW[w] = MultiRootEntryAddrPool(
                p, poolW[w], curBufW[w][K - 1U], K - 1U, nodeKindW[w], hBeg, myHStart, entryStride, K, sendSlot, 0U);
        }

        // Launch Stage B Round 0 asynchronously right after Wave w's LocalPrefix!
        // For N == 2 (or N <= 4 Radix-4), Round 0 IS the ENTIRE Stage B -> 100% hidden behind Wave 1 compute!
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            if (inboundOk) {
                KCP_TRACE_SEND_SCOPE(p);
                // Consume epoch-level Stage B free[0..fanout-1] credits ONCE on Wave 0!
                if (w == 0U) {
                    if (worker == p.controlWorker && lane == 0) {
                        for (uint32_t j = 1U; j <= fanout && healthy; ++j) {
                            if (nodeRank + j < N) {
                                auto* credit = p.arena + p.window.free + uint64_t{j - 1U} * kLine;
                                healthy = Wait(credit, 1U);
                                if (healthy) {
                                    Mark(credit, 0U);
                                } else {
                                    Mark(p.arena + p.window.sent, kError);
                                }
                            }
                        }
                    }
                    SyncAll<true>();
                }
                const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
                const uint64_t sendBytes = (nodeKindW[w] == kScanPayloadEmptyReset)
                    ? 0ULL
                    : (uint64_t{myStripe} * ((nodeKindW[w] == kScanPayloadFull) ? kSummary : kState));
                // Check if all Round 0 peers are MTE or UDMA
                bool anyMte = false;
                for (uint32_t j = 1U; j <= fanout; ++j) {
                    if (nodeRank + j < N && IsMtePeer(static_cast<uint32_t>(p.rankToPe[p.rank + j * K]))) {
                        anyMte = true;
                    }
                }
                if (anyMte) {
                    GM_ADDR mD[4]; GM_ADDR mS[4]; GM_ADDR mRdy[4]; uint64_t mB[4]; uint32_t mP[4]; uint8_t mBy[4];
                    uint32_t mC = 0U;
                    for (uint32_t j = 1U; j <= fanout; ++j) {
                        if (nodeRank + j < N) {
                            const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * K]);
                            if (IsMtePeer(tPe)) {
                                mD[mC] = stageBRecvW[w] + uint64_t{j - 1U} * entryStride;
                                mS[mC] = nodeBaseAddrW[w];
                                mRdy[mC] = p.arena + p.window.ready + uint64_t{stageBRdyBaseW[w] + j - 1U} * kLine;
                                mB[mC] = sendBytes;
                                mP[mC] = tPe;
                                mBy[mC] = 1U;
                                ++mC;
                            }
                        }
                    }
                    if (compute && sendOk && sendBytes > 0ULL && mC > 0U) {
#if KCP_L1_OPT2_MTE_BCAST
                        if (mC >= 2U) {
                            PutBroadcastMtePipelined(mD, nodeBaseAddrW[w], sendBytes, mP, mC, true,
                                                     worker, p.workers, lane);
                        } else {
                            PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
                        }
#else
                        PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
#endif
                    }
                    SyncAll<true>();
                    if (worker == p.controlWorker && lane == 0 && healthy && sendOk && mC > 0U) {
#if KCP_L1_OPT2_MTE_BCAST
                        PublishMtePeersBatch(mRdy, mP, mC, waveEpochW[w], nodeKindW[w]);
#else
                        for (uint32_t i = 0U; i < mC; ++i) {
                            Publish(mRdy[i], p.arena + p.window.staging, waveEpochW[w], mP[i], nodeKindW[w]);
                        }
#endif
                    }
                }
                // Non-MTE (UDMA QP=1 1-WQE async, or L1-Opt 4 batched Multi-QP UDMA with 1 SyncAll!)
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                GM_ADDR mqpDst[4];
                GM_ADDR mqpRdy[4];
                uint32_t mqpPeers[4];
                uint32_t mqpCnt = 0U;
#endif
                const uint32_t activeQps = UdmaQpCount(p.workers * 2U);
                for (uint32_t j = 1U; j <= fanout; ++j) {
                    if (nodeRank + j >= N) {
                        continue;
                    }
                    const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * K]);
                    if (IsMtePeer(tPe)) {
                        continue;
                    }
                    GM_ADDR dstSlot = stageBRecvW[w] + uint64_t{j - 1U} * entryStride;
                    GM_ADDR rdyAddr = p.arena + p.window.ready + uint64_t{stageBRdyBaseW[w] + j - 1U} * kLine;
                    if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps == 1U) {
                        anyDeferUdma = true;
                        if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                            UdmaQpPutSignalNbi(dstSlot, nodeBaseAddrW[w], static_cast<uint32_t>(sendBytes),
                                               rdyAddr, waveEpochW[w], nodeKindW[w], tPe, 0U);
                            MultiRootAddDeferUdmaPeer(deferUdmaPeers, deferUdmaCnt, tPe);
                        }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                    } else if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps > 1U) {
                        mqpDst[mqpCnt] = dstSlot;
                        mqpRdy[mqpCnt] = rdyAddr;
                        mqpPeers[mqpCnt++] = tPe;
#endif
                    } else {
                        PutRangeNonMteAndPublish(
                            dstSlot, nodeBaseAddrW[w], sendBytes, tPe, rdyAddr, p.arena + p.window.staging,
                            waveEpochW[w], nodeKindW[w], worker, lane, p.workers, p.controlWorker,
                            compute, sendOk, healthy);
                    }
                }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                if (mqpCnt > 0U) {
                    PutBatchUdmaParallelAndPublish(
                        mqpDst, nodeBaseAddrW[w], sendBytes, mqpPeers, mqpRdy, p.arena + p.window.staging,
                        mqpCnt, waveEpochW[w], nodeKindW[w], worker, lane, p.workers, p.controlWorker,
                        compute, sendOk, healthy);
                }
#endif
            }
        }
#endif
    }

    // === Phase B: Wave 0 & Wave 1 Stage B Wait + (Multi-Round if N > radix) + FinalApply + Gather + CachedForward ===
    for (uint32_t w = 0U; w < 2U; ++w) {
        const uint32_t hBeg = w * hWave;
        const uint32_t hEnd = hBeg + hWave;
        GM_ADDR hNodeInWork = p.Slot(sendSlot) + uint64_t{K} * myStripe * kState;
        GM_ADDR hNodeInAddr = hNodeInWork;
        uint32_t hNodeInKind = kScanPayloadEmptyReset;

        if (inboundOk) {
            uint32_t curNodeKind = nodeKindW[w];
            GM_ADDR curNodeBase = nodeBaseAddrW[w];
            bool curNodeBypass = true;
            // P0-11 FIX: Stage B multi-round ping-pong uses dead Pure-Bypass {BufA[K-1], BufB[K-1]}
            GM_ADDR pingSlots[2] = {
                poolW[w] + uint64_t{K - 1U} * entryStride,
                poolW[w] + uint64_t{2U * K - 2U} * entryStride,
            };
            uint32_t workPing = (curNodeBase == pingSlots[0]) ? 1U : 0U;
            // Round 0 already sent; wait Round 0 receive and run any higher rounds r >= 1 (CP64/CP128)!
            uint32_t slotBase = 0U;
            for (uint32_t r = 0U, stride = 1U; stride < N && inboundOk; ++r, stride *= radix) {
                const uint32_t rf = MultiRootStageBRoundFanout(N, stride, radix);
                if (r >= 1U) {
#if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        KCP_TRACE_SEND_SCOPE(p);
                        if (w == 0U) {
                            if (worker == p.controlWorker && lane == 0) {
                                for (uint32_t j = 1U; j <= rf && healthy; ++j) {
                                    if (nodeRank + j * stride < N) {
                                        auto* credit = p.arena + p.window.free + uint64_t{slotBase + j - 1U} * kLine;
                                        healthy = Wait(credit, 1U);
                                        if (healthy) {
                                            Mark(credit, 0U);
                                        } else {
                                            Mark(p.arena + p.window.sent, kError);
                                        }
                                    }
                                }
                            }
                            SyncAll<true>();
                        }
                        const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
                        const uint64_t sendBytes = (curNodeKind == kScanPayloadEmptyReset)
                            ? 0ULL
                            : (uint64_t{myStripe} * ((curNodeKind == kScanPayloadFull) ? kSummary : kState));
                        bool anyMte = false;
                        for (uint32_t j = 1U; j <= rf; ++j) {
                            if (nodeRank + j * stride < N &&
                                IsMtePeer(static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]))) {
                                anyMte = true;
                            }
                        }
                        if (anyMte) {
                            GM_ADDR mD[4]; GM_ADDR mS[4]; GM_ADDR mRdy[4]; uint64_t mB[4]; uint32_t mP[4]; uint8_t mBy[4];
                            uint32_t mC = 0U;
                            for (uint32_t j = 1U; j <= rf; ++j) {
                                if (nodeRank + j * stride < N) {
                                    const uint32_t bSlot = slotBase + j - 1U;
                                    const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]);
                                    if (IsMtePeer(tPe)) {
                                        mD[mC] = stageBRecvW[w] + uint64_t{bSlot} * entryStride;
                                        mS[mC] = curNodeBase;
                                        mRdy[mC] = p.arena + p.window.ready + uint64_t{stageBRdyBaseW[w] + bSlot} * kLine;
                                        mB[mC] = sendBytes;
                                        mP[mC] = tPe;
                                        mBy[mC] = curNodeBypass ? 1U : 0U;
                                        ++mC;
                                    }
                                }
                            }
                            if (compute && sendOk && sendBytes > 0ULL && mC > 0U) {
#if KCP_L1_OPT2_MTE_BCAST
                                if (mC >= 2U) {
                                    PutBroadcastMtePipelined(mD, curNodeBase, sendBytes, mP, mC, curNodeBypass,
                                                             worker, p.workers, lane);
                                } else {
                                    PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
                                }
#else
                                PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
#endif
                            }
                            SyncAll<true>();
                            if (worker == p.controlWorker && lane == 0 && healthy && sendOk && mC > 0U) {
#if KCP_L1_OPT2_MTE_BCAST
                                PublishMtePeersBatch(mRdy, mP, mC, waveEpochW[w], curNodeKind);
#else
                                for (uint32_t i = 0U; i < mC; ++i) {
                                    Publish(mRdy[i], p.arena + p.window.staging, waveEpochW[w], mP[i], curNodeKind);
                                }
#endif
                            }
                        }
                        uint32_t rdUdmaPeers[4];
                        uint32_t rdUdmaCnt = 0U;
                        bool anyRdUdma = false;
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                        GM_ADDR mqpDst[4];
                        GM_ADDR mqpRdy[4];
                        uint32_t mqpPeers[4];
                        uint32_t mqpCnt = 0U;
#endif
                        const uint32_t activeQps = UdmaQpCount(p.workers * 2U);
                        for (uint32_t j = 1U; j <= rf; ++j) {
                            if (nodeRank + j * stride >= N) {
                                continue;
                            }
                            const uint32_t bSlot = slotBase + j - 1U;
                            const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]);
                            if (IsMtePeer(tPe)) {
                                continue;
                            }
                            GM_ADDR dstSlot = stageBRecvW[w] + uint64_t{bSlot} * entryStride;
                            GM_ADDR rdyAddr = p.arena + p.window.ready + uint64_t{stageBRdyBaseW[w] + bSlot} * kLine;
                            if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps == 1U) {
                                anyRdUdma = true;
                                if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                                    UdmaQpPutSignalNbi(dstSlot, curNodeBase, static_cast<uint32_t>(sendBytes),
                                                       rdyAddr, waveEpochW[w], curNodeKind, tPe, 0U);
                                    rdUdmaPeers[rdUdmaCnt++] = tPe;
                                }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                            } else if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps > 1U) {
                                mqpDst[mqpCnt] = dstSlot;
                                mqpRdy[mqpCnt] = rdyAddr;
                                mqpPeers[mqpCnt++] = tPe;
#endif
                            } else {
                                PutRangeNonMteAndPublish(
                                    dstSlot, curNodeBase, sendBytes, tPe, rdyAddr, p.arena + p.window.staging,
                                    waveEpochW[w], curNodeKind, worker, lane, p.workers, p.controlWorker,
                                    compute, sendOk, healthy);
                            }
                        }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                        if (mqpCnt > 0U) {
                            PutBatchUdmaParallelAndPublish(
                                mqpDst, curNodeBase, sendBytes, mqpPeers, mqpRdy, p.arena + p.window.staging,
                                mqpCnt, waveEpochW[w], curNodeKind, worker, lane, p.workers, p.controlWorker,
                                compute, sendOk, healthy);
                        }
#endif
                        if (anyRdUdma) {
                            if (worker == p.controlWorker && lane == 0) {
                                for (uint32_t q = 0U; q < rdUdmaCnt; ++q) {
                                    UdmaQpQuiet(rdUdmaPeers[q], 0U);
                                }
                            }
                            SyncAll<true>();
                        }
                    }
#endif
                }

                uint32_t recvCnt = 0U;
                for (uint32_t j = 1U; j <= rf; ++j) {
                    if (nodeRank >= j * stride) {
                        ++recvCnt;
                        if (w == 0U) {
                            interRecvMask |= (1U << (slotBase + j - 1U));
                        }
                    }
                }
                if (recvCnt > 0U) {
                    GM_ADDR stageBLatch = MultiRootLatchAddr(p, 2U + w * 8U + r);
#if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        KCP_TRACE_WAIT_SCOPE(p);
                        if (worker == p.controlWorker && lane == 1) {
                            if (healthy) {
                                healthy = WaitMonotonic(
                                    p.arena + p.window.ready + uint64_t{stageBRdyBaseW[w] + slotBase} * kLine,
                                    waveEpochW[w], recvCnt, true);
                            }
                            LatchReadySnapshot32(
                                stageBLatch,
                                p.arena + p.window.ready + uint64_t{stageBRdyBaseW[w] + slotBase} * kLine,
                                waveEpochW[w], recvCnt, healthy);
                            if (!healthy) {
                                Mark(p.arena + p.window.received, kError);
                            }
                        }
                        SyncAll<true>();
                        uint32_t snapKinds[8];
                        const bool snapOk = ReadLatchedSnapshot32(stageBLatch, recvCnt, snapKinds);
                        if (!snapOk) {
                            inboundOk = false;
                            healthy = false;
                        }
                        for (uint32_t j = 0U; j < recvCnt; ++j) {
                            recvKindW[w][slotBase + j] = snapKinds[j];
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
                            uint32_t snapKinds[8];
                            const bool snapOk = ReadLatchedSnapshot32(stageBLatch, recvCnt, snapKinds);
                            if (!snapOk) {
                                inboundOk = false;
                            }
                            for (uint32_t j = 0U; j < recvCnt; ++j) {
                                recvKindW[w][slotBase + j] = snapKinds[j];
                            }
                        }
                    }
#endif
                }
                if (recvCnt > 0U && nodeRank + stride * radix < N && inboundOk) {
#if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        if (r == 0U) {
                            if (worker == p.controlWorker && lane == 0) {
                                for (uint32_t q = 0U; q < deferUdmaCnt; ++q) {
                                    UdmaQpQuiet(deferUdmaPeers[q], 0U);
                                }
                                deferUdmaCnt = 0U;
                            }
                            SyncAll<true>();
                        }
                    }
#endif
                    MultiRootStageBFoldReceived<Cube>(
                        p, work, worker, lane, compute, stageBRecvW[w], entryStride, slotBase, recvCnt,
                        recvKindW[w], pingSlots, hNodeInWork, myStripe,
                        curNodeKind, curNodeBase, curNodeBypass, workPing);
                }
                slotBase += rf;
            }

            // Finalize H_node_in for Wave w
            if (nodeRank > 0U && inboundOk && interRecvMask != 0U) {
                uint32_t startS = bSlots;
                for (uint32_t s = 0U; s < bSlots; ++s) {
                    if ((interRecvMask & (1U << s)) == 0U) {
                        continue;
                    }
                    if (recvKindW[w][s] == kScanPayloadEmptyReset || recvKindW[w][s] == kScanPayloadEOnly) {
                        startS = s;
                        break;
                    }
                }
                if (startS == bSlots) {
                    for (uint32_t s = bSlots; s > 0U; --s) {
                        if ((interRecvMask & (1U << (s - 1U))) != 0U) {
                            startS = s - 1U;
                            break;
                        }
                    }
                }
                const uint32_t seedKind = recvKindW[w][startS];
                if (seedKind != kScanPayloadEmptyReset) {
                    hNodeInKind = kScanPayloadEOnly;
                    GM_ADDR seedBase = stageBRecvW[w] + uint64_t{startS} * entryStride;
                    bool hasLater = false;
                    for (uint32_t s = startS; s > 0U; --s) {
                        if ((interRecvMask & (1U << (s - 1U))) != 0U) {
                            hasLater = true;
                            break;
                        }
                    }
                    if (!hasLater && seedKind == kScanPayloadEOnly) {
                        hNodeInAddr = seedBase;
                    } else if (!hasLater) {
                        if (compute) {
#if defined(__DAV_C310_VEC__)
                            if constexpr (!Cube) {
                                for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                                    MultiRootCopyEntryE<Cube>(
                                        work, hNodeInWork + uint64_t{lh} * kState,
                                        seedBase + uint64_t{lh} * kSummary, kScanPayloadFull, lane, true, false);
                                }
                            }
#endif
                        }
                        MultiRootAivToCubeBarrier<Cube>(compute);
                    } else {
                        bool firstApply = true;
                        const uint64_t seedStride = (seedKind == kScanPayloadFull) ? kSummary : kState;
                        const uint16_t seedRhsStride = (seedKind == kScanPayloadFull)
                            ? static_cast<uint16_t>(2U * kMrDim)
                            : static_cast<uint16_t>(kMrDim);
                        for (uint32_t s = startS; s > 0U; --s) {
                            const uint32_t idx = s - 1U;
                            if ((interRecvMask & (1U << idx)) == 0U) {
                                continue;
                            }
                            GM_ADDR slotBase = stageBRecvW[w] + uint64_t{idx} * entryStride;
                            GM_ADDR inBase = firstApply ? seedBase : hNodeInWork;
                            const uint64_t inStride = firstApply ? seedStride : kState;
                            const uint16_t inRhsStride = firstApply ? seedRhsStride : static_cast<uint16_t>(kMrDim);
                            const bool inBypass = firstApply;
                            if (compute) {
                                for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                                    work.ApplyAffine3State(
                                        inBase + uint64_t{lh} * inStride,
                                        slotBase + uint64_t{lh} * kSummary,
                                        hNodeInWork + uint64_t{lh} * kState,
                                        inRhsStride, true, inBypass, true, false);
                                }
                            }
                            MultiRootAivToCubeBarrier<Cube>(compute);
                            firstApply = false;
                        }
                    }
                }
            }
        }

        // Wave w Final Apply + Gather -> p.State(hBeg..hEnd)
        // P0-04: Drain all deferred Round-0 UDMA QPs BEFORE Wave 1 Gather publishes ready!
        MultiRootFinalApplyAndGather<Cube>(
            p, work, worker, lane, compute, poolW[w], K, kBits, nodeBase, localRank,
            hBeg, myHStart, myStripe, entryStride, sendSlot, curKindW[w], curBufW[w], remoteOriginW[w],
            hNodeInKind, hNodeInAddr, hNodeInWork,
            true, gatherRdyBase, waveEpochW[w],
            ((w == 1U) && anyDeferUdma), deferUdmaPeers, deferUdmaCnt, 18U + w, inboundOk, healthy);

        // Wave w CachedForward (for Wave 0, this overlaps 100% with Wave 1 Stage B flight!)
        if (compute && inboundOk && incoming) {
            work.RunCachedWave(0U, true, hBeg, hEnd, nullptr, nullptr);
        }
    }

    // === Phase C: Release Stage B Credits, Mark Completed ===
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 0) {
            for (uint32_t q = 0U; q < deferUdmaCnt; ++q) {
                UdmaQpQuiet(deferUdmaPeers[q], 0U);
            }
            const bool l0Ok = healthy && inboundOk &&
                !IsErrorMarked(p.arena + p.window.received) && !IsErrorMarked(p.arena + p.window.sent);
            Mark(p.arena + p.window.sent, l0Ok ? p.epoch : kError);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 1) {
            const bool sent = Wait(p.arena + p.window.sent, p.epoch);
            const bool commOk = sent && healthy && inboundOk && !IsErrorMarked(p.arena + p.window.received);
            if (commOk) {
                MultiRootReleaseStageBCredits(p, N, K, radix, interRecvMask);
            }
            Mark(p.arena + p.window.completed, commOk ? p.epoch : kError);
        }
    }
#endif
}

template<class Compute>
__aicore__ inline void MultiRootRunPackedMiddleAndCache(
    const GatherForward& p, Compute& work, bool compute,
    uint32_t post, bool incoming, bool usePrepareCache, uint32_t seg0Len,
    bool& seg0Done, bool& seg0CacheReady)
{
    if (!compute) {
        return;
    }
    if (post == 0U) {
        if (!incoming) {
            for (uint32_t seg = 0U; seg < p.segments; ++seg) {
                work.RunSegment(seg, false);
            }
            seg0Done = true;
        } else {
            for (uint32_t seg = 1U; seg < p.segments; ++seg) {
                work.RunSegment(seg, false);
            }
            if (usePrepareCache && (p.segments == 1U || seg0Len >= 64U)) {
                work.PrepareCacheOnly();
                const uint32_t c0 = (seg0Len + 31U) / 32U;
                const uint32_t pSplit = KcpCache32::TailSplitGroup(p.heads, p.workers, c0);
                const uint32_t fullHeads = (pSplit > 1U) ? ((p.heads / p.workers) * p.workers) : p.heads;
                if (p.segments == 1U && (p.caches.h0 == nullptr || Compute::kMergedRecompute) &&
                    KcpCache32::CanDualStreamSameHead(c0, seg0Len / 32U)) {
                    if (pSplit == 1U && p.heads <= p.workers) {
                        work.PrepareHalfSubSummaries(0U, p.heads);
                    } else if (pSplit > 1U) {
                        if (work.UseV2Cache3Zone() && fullHeads > 0U && fullHeads <= p.workers) {
                            work.PrepareHalfSubSummaries(0U, fullHeads);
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
    } else if (p.segments > 1U) {
        if (!incoming) {
            for (uint32_t seg = 0U; seg + 1U < p.segments; ++seg) {
                work.RunSegment(seg, false);
            }
            seg0Done = true;
        } else {
            for (uint32_t seg = 1U; seg + 1U < p.segments; ++seg) {
                work.RunSegment(seg, false);
            }
            if (usePrepareCache && seg0Len >= 64U) {
                work.PrepareCacheOnly();
                work.PrepareTailSummaries();
                seg0CacheReady = true;
            }
        }
    }
}

template<class Compute>
__aicore__ inline void MultiRootRunPackedMiddleAndCacheRange(
    const GatherForward& p, Compute& work, bool compute,
    uint32_t post, bool incoming, bool usePrepareCache, uint32_t seg0Len,
    uint32_t headBegin, uint32_t headEnd,
    bool& seg0Done, bool& seg0CacheReady)
{
    if (!compute) {
        return;
    }
    if (post == 0U) {
        if (!incoming) {
            for (uint32_t seg = 0U; seg < p.segments; ++seg) {
                work.RunSegmentWave(seg, false, headBegin, headEnd);
            }
            seg0Done = true;
        } else {
            for (uint32_t seg = 1U; seg < p.segments; ++seg) {
                work.RunSegmentWave(seg, false, headBegin, headEnd);
            }
            if (usePrepareCache && (p.segments == 1U || seg0Len >= 64U)) {
                work.PrepareCacheWave(headBegin, headEnd);
                seg0CacheReady = true;
            }
        }
    } else if (p.segments > 1U) {
        if (!incoming) {
            for (uint32_t seg = 0U; seg + 1U < p.segments; ++seg) {
                work.RunSegmentWave(seg, false, headBegin, headEnd);
            }
            seg0Done = true;
        } else {
            for (uint32_t seg = 1U; seg + 1U < p.segments; ++seg) {
                work.RunSegmentWave(seg, false, headBegin, headEnd);
            }
            if (usePrepareCache && seg0Len >= 64U) {
                work.PrepareCacheWave(headBegin, headEnd);
                seg0CacheReady = true;
            }
        }
    }
}

// A_{M-1} sends one compact E stripe per local rank (4 MiB total at H=64).
// Its own input stays live for gather. The last node never folds for a
// subsequent round, so curNodeBase still names its original local summary.
template<bool Cube, class Compute>
__aicore__ inline void MultiRootSendBridge(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane, bool compute,
    uint32_t K, uint32_t myStripe, GM_ADDR stageBRecvBase, uint64_t entryStride,
    uint32_t stageBRdyBase, uint32_t bridgeSlot, uint32_t waveEpoch,
    GM_ADDR curNodeBase, uint32_t nodeKind, GM_ADDR hNodeInAddr, uint32_t hNodeInKind,
    GM_ADDR hNodeInWork, bool& healthy)
{
    GM_ADDR bridgeOutBase = stageBRecvBase + uint64_t{bridgeSlot} * entryStride;
    if (nodeKind == kScanPayloadFull) {
        // Compose handles both a reset (extract E with the Full row stride)
        // and an incoming state (E + M applied to that state).
        MultiRootComposeStripe<Cube>(
            p, work, worker, lane, compute, hNodeInAddr, hNodeInKind, curNodeBase, nodeKind,
            bridgeOutBase, myStripe, hNodeInAddr != hNodeInWork, true, true);
    }
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        const uint32_t bridgeOutKind = (nodeKind == kScanPayloadEmptyReset)
            ? kScanPayloadEmptyReset : kScanPayloadEOnly;
        GM_ADDR bridgeSendSrc = (nodeKind == kScanPayloadFull) ? bridgeOutBase : curNodeBase;
        KCP_TRACE_SEND_SCOPE(p);
        const uint32_t b0Pe = static_cast<uint32_t>(p.rankToPe[p.rank + K]);
        if (worker == p.controlWorker && lane == 0) {
            if (!healthy || IsErrorMarked(p.arena + p.window.received) ||
                IsErrorMarked(p.arena + p.window.sent)) {
                healthy = false;
                Mark(p.arena + p.window.sent, kError);
            } else {
                auto* credit = p.arena + p.window.free + uint64_t{bridgeSlot} * kLine;
                healthy = Wait(credit, 1U);
                if (healthy) {
                    Mark(credit, 0U);
                } else {
                    Mark(p.arena + p.window.sent, kError);
                }
            }
        }
        SyncAll<true>();
        const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
        const uint64_t sendBytes = (bridgeOutKind == kScanPayloadEmptyReset)
            ? 0ULL : (uint64_t{myStripe} * kState);
        GM_ADDR dstSlot = bridgeOutBase;
        GM_ADDR rdyAddr = p.arena + p.window.ready + uint64_t{stageBRdyBase + bridgeSlot} * kLine;
        if (IsMtePeer(b0Pe)) {
            if (compute && sendOk && sendBytes > 0ULL) {
                GM_ADDR mD[1] = {dstSlot};
                GM_ADDR mS[1] = {bridgeSendSrc};
                uint64_t mB[1] = {sendBytes};
                uint32_t mP[1] = {b0Pe};
                uint8_t mBy[1] = {1U};
                PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, 1U, worker, p.workers, lane);
            }
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                Publish(rdyAddr, p.arena + p.window.staging, waveEpoch, b0Pe, bridgeOutKind);
            }
        } else if (IsUdmaPeer(b0Pe) && sendBytes > 0ULL && UdmaQpCount(p.workers * 2U) == 1U) {
            // A_{M-1} must quiet this QP before the source slot can be reused.
            if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                UdmaQpPutSignalNbi(dstSlot, bridgeSendSrc, static_cast<uint32_t>(sendBytes),
                                   rdyAddr, waveEpoch, bridgeOutKind, b0Pe, 0U);
                UdmaQpQuiet(b0Pe, 0U);
            }
            SyncAll<true>();
        } else {
            PutRangeNonMteAndPublish(
                dstSlot, bridgeSendSrc, sendBytes, b0Pe, rdyAddr, p.arena + p.window.staging,
                waveEpoch, bridgeOutKind, worker, lane, p.workers, p.controlWorker,
                compute, sendOk, healthy);
        }
    }
#endif
}

#if defined(__DAV_C310_VEC__)
// One parent per destination. Stage B already acquired every edge used here.
__aicore__ inline void MultiRootBroadcastBridge(
    const GatherForward& p, uint32_t worker, uint32_t lane, bool compute,
    uint32_t K, uint32_t myStripe, uint32_t cNode, uint32_t recipients, uint32_t radix,
    GM_ADDR bSrc, GM_ADDR rdyAddr, uint32_t waveEpoch, uint32_t bKind, bool healthy)
{
    KCP_TRACE_SEND_SCOPE(p);
    const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
    const uint64_t sendBytes = (bKind == kScanPayloadEmptyReset) ? 0ULL : uint64_t{myStripe} * kState;
    for (uint32_t stride = 1U; stride < recipients; stride *= radix) {
        if (cNode >= stride || cNode + stride >= recipients) {
            continue;
        }
        const uint32_t rf = MultiRootStageBRoundFanout(recipients - cNode, stride, radix);
        GM_ADDR mD[4];
        GM_ADDR mS[4];
        uint64_t mB[4];
        uint32_t mP[4];
        uint8_t mBy[4];
        uint32_t mC = 0U;
        for (uint32_t j = 1U; j <= rf; ++j) {
            const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]);
            if (IsMtePeer(tPe)) {
                mD[mC] = bSrc;
                mS[mC] = bSrc;
                mB[mC] = sendBytes;
                mP[mC] = tPe;
                mBy[mC] = 1U;
                ++mC;
            }
        }
        if (mC > 0U) {
            if (compute && sendOk && sendBytes > 0ULL) {
#if KCP_L1_OPT2_MTE_BCAST
                if (mC >= 2U) {
                    PutBroadcastMtePipelined(mD, bSrc, sendBytes, mP, mC, true, worker, p.workers, lane);
                } else {
                    PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
                }
#else
                PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
#endif
            }
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
#if KCP_L1_OPT2_MTE_BCAST
                GM_ADDR mRdy[4] = {rdyAddr, rdyAddr, rdyAddr, rdyAddr};
                PublishMtePeersBatch(mRdy, mP, mC, waveEpoch, bKind);
#else
                for (uint32_t i = 0U; i < mC; ++i) {
                    Publish(rdyAddr, p.arena + p.window.staging, waveEpoch, mP[i], bKind);
                }
#endif
            }
        }
        uint32_t rdUdmaPeers[4];
        uint32_t rdUdmaCnt = 0U;
        bool anyRdUdma = false;
#if KCP_L1_OPT4_UDMA_MQP_BATCH
        GM_ADDR mqpDst[4];
        GM_ADDR mqpRdy[4];
        uint32_t mqpPeers[4];
        uint32_t mqpCnt = 0U;
#endif
        const uint32_t activeQps = UdmaQpCount(p.workers * 2U);
        for (uint32_t j = 1U; j <= rf; ++j) {
            const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]);
            if (IsMtePeer(tPe)) {
                continue;
            }
            if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps == 1U) {
                anyRdUdma = true;
                if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                    UdmaQpPutSignalNbi(bSrc, bSrc, static_cast<uint32_t>(sendBytes),
                                       rdyAddr, waveEpoch, bKind, tPe, 0U);
                    rdUdmaPeers[rdUdmaCnt++] = tPe;
                }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
            } else if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps > 1U) {
                mqpDst[mqpCnt] = bSrc;
                mqpRdy[mqpCnt] = rdyAddr;
                mqpPeers[mqpCnt++] = tPe;
#endif
            } else {
                PutRangeNonMteAndPublish(
                    bSrc, bSrc, sendBytes, tPe, rdyAddr, p.arena + p.window.staging,
                    waveEpoch, bKind, worker, lane, p.workers, p.controlWorker, compute, sendOk, healthy);
            }
        }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
        if (mqpCnt > 0U) {
            PutBatchUdmaParallelAndPublish(
                mqpDst, bSrc, sendBytes, mqpPeers, mqpRdy, p.arena + p.window.staging,
                mqpCnt, waveEpoch, bKind, worker, lane, p.workers, p.controlWorker,
                compute, sendOk, healthy);
        }
#endif
        if (anyRdUdma) {
            if (worker == p.controlWorker && lane == 0) {
                for (uint32_t q = 0U; q < rdUdmaCnt; ++q) {
                    UdmaQpQuiet(rdUdmaPeers[q], 0U);
                }
            }
            SyncAll<true>();
        }
    }
}
#endif

// B0 waits for A_{M-1}, and every other participating B node waits for its
// broadcast parent. The same immutable latch feeds the AIV and Cube paths.
template<bool Cube>
__aicore__ inline void MultiRootReceiveBridge(
    const GatherForward& p, uint32_t worker, uint32_t lane, bool compute,
    uint32_t K, uint32_t myStripe, uint32_t cNode, uint32_t recipients, uint32_t radix,
    GM_ADDR bridgeBase, GM_ADDR bridgeReady, uint32_t waveEpoch, GM_ADDR bridgeLatch,
    uint32_t& bridgeKind, bool& inboundOk, bool& healthy)
{
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        {
            KCP_TRACE_WAIT_SCOPE(p);
            if (worker == p.controlWorker && lane == 1) {
                healthy = healthy && WaitMonotonic(bridgeReady, waveEpoch, 1U, true);
                LatchReadySnapshot32(bridgeLatch, bridgeReady, waveEpoch, 1U, healthy);
                if (!healthy) {
                    Mark(p.arena + p.window.received, kError);
                }
            }
            SyncAll<true>();
            inboundOk = ReadLatchedSnapshot32(bridgeLatch, 1U, &bridgeKind);
            healthy = healthy && inboundOk;
            if (compute) {
                CrossCoreSetFlag<4, PIPE_MTE3>(kSlotMetaReady);
            }
        }
        if (inboundOk) {
            MultiRootBroadcastBridge(p, worker, lane, compute, K, myStripe, cNode, recipients, radix,
                                     bridgeBase, bridgeReady, waveEpoch, bridgeKind, healthy);
        }
    }
#else
    if constexpr (Cube) {
        if (compute) {
            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady);
            CrossCoreWaitFlag<4, PIPE_MTE2>(kSlotMetaReady + 16);
            PipeBarrier<PIPE_ALL>();
            inboundOk = ReadLatchedSnapshot32(bridgeLatch, 1U, &bridgeKind);
        }
    }
#endif
}

// Pure Track B: Bounded Rolling Multi-Root Striped Tree (<= 768 MiB total workspace for T=2K..32K, H=16..128).
// - Globally agreed batchHeads (P0-07) with balanced head partitioning (P0-08)
// - Unified 4-bit phase epoch encoding (P0-06): MultiRootBatchEpoch(p.epoch, batch, 0, 1)
// - Fixed physical pool stride entryStride = CeilDiv(batchHeads, K) * kSummary across all batches (P0-05)
// - Per-batch Stage B credit acquisition + release after Gather + MIX barrier before cache slot reuse
template<bool Cube, class Compute>
__aicore__ __attribute__((noinline)) void RunMultiRootChunked(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane,
    uint32_t K, uint32_t kBits, uint32_t N, bool useRadix4, uint32_t bSlots, uint32_t batchHeads)
{
    KCP_TRACE_TAG(p, 6U);
    const uint32_t globalNode = p.rank / K;
    const uint32_t localRank = p.rank % K;
    const uint32_t nodeBase = globalNode * K;
    const bool compute = worker < p.workers;
    const uint32_t sendSlot = p.window.signals;
    const uint32_t stageNodes = MultiRootStageBNodes(p, N, useRadix4, bSlots);
    const bool useDualChassisBridge = stageNodes != N;
    const uint32_t nodeRank = globalNode >= stageNodes ? globalNode - stageNodes : globalNode;
    const uint32_t radix = (useRadix4 && stageNodes >= 4U) ? 4U : 2U;

    const uint32_t pre = p.rank - p.firstSource;
    const uint32_t post = p.postNumRanks;
    const bool incoming = pre > 0U;
    const uint32_t myKind = (post == 0U)
        ? kScanPayloadEmptyReset
        : ((p.segments > 1U || pre == 0U) ? kScanPayloadEOnly : kScanPayloadFull);

    const uint32_t numBatches = (p.heads + batchHeads - 1U) / batchHeads;
    const uint32_t stripeCapacity = (batchHeads + K - 1U) / K;
    const uint64_t entryStride = uint64_t{stripeCapacity} * kSummary;
    GM_ADDR poolBase = p.Slot(0U);
    GM_ADDR stageBRecvBase = poolBase + uint64_t{2U * K - 1U} * entryStride;

    const uint32_t readyCap = 4U * p.window.signals;
    const bool directGatherReady = (readyCap >= 2U * (K - 1U) + bSlots);
    const uint32_t gatherRdyBase = K - 1U;
    const uint32_t stageBRdyBase = directGatherReady ? (2U * (K - 1U)) : (K - 1U + kBits);

    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t seg0Len = static_cast<uint32_t>(bounds[1] - bounds[0]);
    const uint32_t seg0Chunks = (seg0Len + 31U) / 32U;
    uint32_t seg0Hc0 = 0U, seg0Hc1 = 0U;
    KcpCache32::TailSplitChunkRange(seg0Chunks, 2U, 0U, seg0Hc0, seg0Hc1);
    constexpr bool allowSavedMidpoint = Compute::kAllowMidpoint;
    const bool seg0CanSameHead = allowSavedMidpoint && (p.segments == 1U) &&
        (p.caches.h0 == nullptr || Compute::kMergedRecompute) &&
        KcpCache32::CanDualStreamSameHead(seg0Chunks, seg0Len / 32U) &&
        (seg0Hc1 > 0U) && ((seg0Hc1 % 4U) == 0U) && (seg0Hc1 <= ((seg0Len / 32U) & ~1U));
    // Wave 31-A: Prefer deterministic 64+rem split (e.g. H=96 T=8K -> [0,64) DualHead + [64,96) SameHead)
    // Use only agreed geometry for batch boundaries; RunCachedWave handles local worker counts.
    const bool useDualHeadPlusSameHeadSplit =
        (numBatches == 2U) && (batchHeads == 2U * p.workers) &&
        (p.heads > batchHeads) && ((p.heads - batchHeads) >= K);
    // Local cache residency check ONLY determines PrepareCache usage on this rank, never collective batch count!
    const bool usePrepareCache = (p.prepareCacheChunks != 0U) && incoming && (p.CacheHeads() >= batchHeads);

#if defined(__DAV_C310_VEC__)
    bool healthy = true;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
    }
#else
    bool healthy = true;
#endif
    bool inboundOk = true;

    for (uint32_t batch = 0U; batch < numBatches; ++batch) {
        const uint32_t headBegin = useDualHeadPlusSameHeadSplit
            ? ((batch == 0U) ? 0U : batchHeads)
            : static_cast<uint32_t>((uint64_t{batch} * p.heads) / numBatches);
        const uint32_t headEnd = useDualHeadPlusSameHeadSplit
            ? ((batch == 0U) ? batchHeads : p.heads)
            : static_cast<uint32_t>((uint64_t{batch + 1U} * p.heads) / numBatches);
        const uint32_t batchW = headEnd - headBegin;
        const uint32_t myHStart = MultiRootStripeStart(localRank, batchW, K);
        const uint32_t myStripe = MultiRootStripeEnd(localRank, batchW, K) - myHStart;
        const uint32_t batchEpoch = MultiRootBatchEpoch(p.epoch, batch, 0U, 1U);
        const uint32_t latchBase = batch * kMrLatchSlotsPerBatch;

        // 1. Reset batch-local state
        bool seg0Done = false;
        bool seg0CacheReady = false;
        bool seg0MidpointValid = false;
        uint32_t curKind[8];
        uint32_t curBuf[8];
        bool remoteOrigin[8];
        for (uint32_t s = 0U; s < 8U; ++s) {
            curKind[s] = 0U;
            curBuf[s] = 0U;
            remoteOrigin[s] = false;
        }
        uint32_t hNodeInKind = kScanPayloadEmptyReset;
        GM_ADDR hNodeInWork = p.Slot(sendSlot) + uint64_t{K} * myStripe * kState;
        GM_ADDR hNodeInAddr = hNodeInWork;
        uint32_t deferUdmaPeers[8];
        uint32_t deferUdmaCnt = 0U;
        bool anyDeferUdma = false;
        uint32_t interRecvMask = 0U;

        // Pre-Scatter compute for [headBegin, headEnd)
        if (compute) {
            if (post == 0U) {
                // EmptyReset: scatter immediately, hide PrepareCache/packed work in wait window.
            } else if (p.segments > 1U) {
                work.ForwardZeroTailWave(sendSlot, headBegin, headEnd, p.segments - 1U);
            } else if (pre == 0U) {
                work.ForwardZeroTailWave(sendSlot, headBegin, headEnd, 0U);
                seg0Done = true;
            } else {
                if (usePrepareCache) {
                    const bool saveMid = seg0CanSameHead && (batchW <= p.workers) &&
                        (!Compute::kMergedRecompute || work.CanMergeRecompute(headBegin, headEnd));
                    work.PrepareCacheWave(headBegin, headEnd);
                    work.BlockSummaryWave(sendSlot, headBegin, headEnd, saveMid);
                    seg0CacheReady = true;
                    seg0MidpointValid = saveMid;
                } else {
                    work.SummaryWave(sendSlot, headBegin, headEnd);
                }
            }
        }

        // Scatter Send for [headBegin, headEnd) using constant physical entryStride
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            KCP_TRACE_SEND_SCOPE(p);
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0) {
                if (!healthy || IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent)) {
                    healthy = false;
                    Mark(p.arena + p.window.sent, kError);
                }
            }
            const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
            if (myKind != kScanPayloadEmptyReset && sendOk) {
                const uint64_t headBytes = (myKind == kScanPayloadFull) ? kSummary : kState;
                GM_ADDR mteDsts[8];
                GM_ADDR mteSrcs[8];
                uint64_t mteBytes[8];
                uint32_t mtePeers[8];
                uint8_t mteBypass[8];
                uint32_t mteCnt = 0U;
                for (uint32_t step = 1U; step < K; ++step) {
                    const uint32_t dst = (localRank + step) % K;
                    const uint32_t dstHStart = MultiRootStripeStart(dst, batchW, K);
                    const uint32_t dstStripe = MultiRootStripeEnd(dst, batchW, K) - dstHStart;
                    const uint64_t bytes = uint64_t{dstStripe} * headBytes;
                    const uint32_t dstPe = static_cast<uint32_t>(p.rankToPe[nodeBase + dst]);
                    GM_ADDR srcAddr = p.Slot(sendSlot) + uint64_t{headBegin + dstHStart} * headBytes;
                    GM_ADDR dstAddr = poolBase + uint64_t{localRank} * entryStride;
                    if (IsMtePeer(dstPe)) {
                        mteDsts[mteCnt] = dstAddr;
                        mteSrcs[mteCnt] = srcAddr;
                        mteBytes[mteCnt] = bytes;
                        mtePeers[mteCnt] = dstPe;
                        mteBypass[mteCnt] = 0U;
                        ++mteCnt;
                    } else if (IsUdmaPeer(dstPe)) {
                        PutRangeUdmaParallel(dstAddr, srcAddr, bytes, dstPe, worker, lane, p.workers,
                                             p.controlWorker, compute, sendOk);
                    } else {
                        if (worker == p.controlWorker && lane == 0 && healthy) {
                            PutBytes(dstAddr, srcAddr, static_cast<uint32_t>(bytes), dstPe, 0U);
                        }
                    }
                }
                if (compute && mteCnt > 0U) {
                    PutMultiPeerShiftMtePipelined(
                        mteDsts, mteSrcs, mteBytes, mtePeers, mteBypass, mteCnt, worker, p.workers, lane);
                }
            }
            SyncAll<true>();
            if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                PublishMultiPeerShiftMte(p.arena + p.window.ready, p.arena + p.window.staging,
                                         batchEpoch, myKind, p.rankToPe, nodeBase, localRank, K, 0U);
            }
        }
#endif

        // Range-aware packed middle segments & post==0 PrepareCacheWave [headBegin, headEnd)
        MultiRootRunPackedMiddleAndCacheRange(
            p, work, compute, post, incoming, usePrepareCache, seg0Len, headBegin, headEnd,
            seg0Done, seg0CacheReady);

        // Wave 33-B: half summaries cover exactly one head per worker on the terminal rank.
        if constexpr (allowSavedMidpoint) {
            if (compute && post == 0U && incoming && seg0CacheReady && seg0CanSameHead &&
                batchW > 0U && batchW <= p.workers &&
                (!Compute::kMergedRecompute || work.CanMergeRecompute(headBegin, headEnd))) {
                work.PrepareHalfSubSummaries(headBegin, headEnd);
                seg0MidpointValid = true;
            }
        }

        // Scatter Wait + Latch
        GM_ADDR scatterLatch = MultiRootLatchAddr(p, latchBase);
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            KCP_TRACE_WAIT_BEGIN(p, _tMrScatWait);
            if (worker == p.controlWorker && lane == 1) {
                if (healthy) {
                    healthy = WaitMonotonic(p.arena + p.window.ready, batchEpoch, K - 1U, true);
                }
                LatchReadySnapshot32(scatterLatch, p.arena + p.window.ready, batchEpoch, K - 1U, healthy);
                if (!healthy) {
                    Mark(p.arena + p.window.received, kError);
                }
            }
            SyncAll<true>();
            KCP_TRACE_WAIT_END(p, _tMrScatWait);
            uint32_t snapKinds[8];
            const bool snapOk = ReadLatchedSnapshot32(scatterLatch, K - 1U, snapKinds);
            if (!snapOk) {
                inboundOk = false;
                healthy = false;
            }
            for (uint32_t s = 0U; s < K; ++s) {
                if (s == localRank) {
                    curKind[s] = myKind;
                    curBuf[s] = 2U;
                } else {
                    const uint32_t idx = CompactPeerIndex(s, localRank);
                    curKind[s] = snapKinds[idx];
                    curBuf[s] = 0U;
                }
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
                uint32_t snapKinds[8];
                const bool snapOk = ReadLatchedSnapshot32(scatterLatch, K - 1U, snapKinds);
                if (!snapOk) {
                    inboundOk = false;
                }
                for (uint32_t s = 0U; s < K; ++s) {
                    if (s == localRank) {
                        curKind[s] = myKind;
                        curBuf[s] = 2U;
                    } else {
                        const uint32_t idx = CompactPeerIndex(s, localRank);
                        curKind[s] = snapKinds[idx];
                        curBuf[s] = 0U;
                    }
                }
            }
        }
#endif

        // Local Hillis-Steele prefix with fixed entryStride
        if (inboundOk) {
            MultiRootLocalHillisSteele<Cube>(
                p, work, worker, lane, compute, poolBase, K, kBits, N, localRank,
                headBegin, myHStart, myStripe, entryStride, sendSlot, curKind, curBuf, remoteOrigin);
        }

        // Per-batch Stage B with per-round credit acquisition (Wait(free[b], 1) -> Mark(0)) & batchEpoch
        if (N >= 2U && inboundOk) {
            uint32_t nodeKind = curKind[K - 1U];
            GM_ADDR curNodeBase = MultiRootEntryAddrPool(
                p, poolBase, curBuf[K - 1U], K - 1U, nodeKind, headBegin, myHStart, entryStride, K, sendSlot, 0U);
            bool curNodeBypass = true;
            GM_ADDR pingSlots[2] = {
                poolBase + uint64_t{K - 1U} * entryStride,
                poolBase + uint64_t{2U * K - 2U} * entryStride,
            };
            uint32_t workPing = (curNodeBase == pingSlots[0]) ? 1U : 0U;
            uint32_t recvKindArr[8];
            for (uint32_t s = 0U; s < bSlots; ++s) {
                recvKindArr[s] = 0U;
            }
            const uint32_t effSpan = MultiRootEffectiveNodeSpan(p, N);
            uint32_t slotBase = 0U;
            for (uint32_t r = 0U, stride = 1U; stride < stageNodes; ++r, stride *= radix) {
                const uint32_t rf = MultiRootStageBRoundFanout(stageNodes, stride, radix);
                const bool canDeferRound = !useDualChassisBridge &&
                    (r == 0U && nodeRank == 0U && stride * radix >= effSpan);
#if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    bool anySend = false;
                    for (uint32_t j = 1U; j <= rf; ++j) {
                        if (j * stride < effSpan && nodeRank + j * stride < stageNodes) {
                            anySend = true;
                        }
                    }
                    if (anySend) {
                        KCP_TRACE_SEND_SCOPE(p);
                        if (worker == p.controlWorker && lane == 0) {
                            if (!healthy || IsErrorMarked(p.arena + p.window.received) ||
                                IsErrorMarked(p.arena + p.window.sent)) {
                                healthy = false;
                                Mark(p.arena + p.window.sent, kError);
                            } else {
                                for (uint32_t j = 1U; j <= rf && healthy; ++j) {
                                    if (j * stride < effSpan && nodeRank + j * stride < stageNodes) {
                                        auto* credit = p.arena + p.window.free + uint64_t{slotBase + j - 1U} * kLine;
                                        healthy = Wait(credit, 1U);
                                        if (healthy) {
                                            Mark(credit, 0U);
                                        } else {
                                            Mark(p.arena + p.window.sent, kError);
                                        }
                                    }
                                }
                            }
                        }
                        SyncAll<true>();
                        const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
                        const uint64_t sendBytes = (nodeKind == kScanPayloadEmptyReset)
                            ? 0ULL
                            : (uint64_t{myStripe} * ((nodeKind == kScanPayloadFull) ? kSummary : kState));

                        bool anyMte = false;
                        for (uint32_t j = 1U; j <= rf; ++j) {
                            if (j * stride < effSpan && nodeRank + j * stride < stageNodes &&
                                IsMtePeer(static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]))) {
                                anyMte = true;
                            }
                        }
                        if (anyMte) {
                            GM_ADDR mD[4]; GM_ADDR mS[4]; GM_ADDR mRdy[4]; uint64_t mB[4]; uint32_t mP[4]; uint8_t mBy[4];
                            uint32_t mC = 0U;
                            for (uint32_t sIdx = 0U; sIdx < rf; ++sIdx) {
                                const uint32_t j = 1U + ((sIdx + nodeRank) % rf);
                                if (j * stride < effSpan && nodeRank + j * stride < stageNodes) {
                                    const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]);
                                    if (IsMtePeer(tPe)) {
                                        mD[mC] = stageBRecvBase + uint64_t{slotBase + j - 1U} * entryStride;
                                        mS[mC] = curNodeBase;
                                        mRdy[mC] = p.arena + p.window.ready + uint64_t{stageBRdyBase + slotBase + j - 1U} * kLine;
                                        mB[mC] = sendBytes;
                                        mP[mC] = tPe;
                                        mBy[mC] = curNodeBypass ? 1U : 0U;
                                        ++mC;
                                    }
                                }
                            }
                            if (compute && sendOk && sendBytes > 0ULL && mC > 0U) {
#if KCP_L1_OPT2_MTE_BCAST
                                if (mC >= 2U) {
                                    PutBroadcastMtePipelined(mD, curNodeBase, sendBytes, mP, mC, curNodeBypass,
                                                             worker, p.workers, lane);
                                } else {
                                    PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
                                }
#else
                                PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
#endif
                            }
                            SyncAll<true>();
                            if (worker == p.controlWorker && lane == 0 && healthy && sendOk && mC > 0U) {
#if KCP_L1_OPT2_MTE_BCAST
                                PublishMtePeersBatch(mRdy, mP, mC, batchEpoch, nodeKind);
#else
                                for (uint32_t i = 0U; i < mC; ++i) {
                                    Publish(mRdy[i], p.arena + p.window.staging, batchEpoch, mP[i], nodeKind);
                                }
#endif
                            }
                        }

                        uint32_t rdUdmaPeers[4];
                        uint32_t rdUdmaCnt = 0U;
                        bool anyRdUdma = false;
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                        GM_ADDR mqpDst[4];
                        GM_ADDR mqpRdy[4];
                        uint32_t mqpPeers[4];
                        uint32_t mqpCnt = 0U;
#endif
                        const uint32_t activeQps = UdmaQpCount(p.workers * 2U);
                        for (uint32_t sIdx = 0U; sIdx < rf; ++sIdx) {
                            const uint32_t j = 1U + ((sIdx + nodeRank) % rf);
                            if (j * stride >= effSpan || nodeRank + j * stride >= stageNodes) {
                                continue;
                            }
                            const uint32_t bSlot = slotBase + j - 1U;
                            const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]);
                            if (IsMtePeer(tPe)) {
                                continue;
                            }
                            GM_ADDR dstSlot = stageBRecvBase + uint64_t{bSlot} * entryStride;
                            GM_ADDR rdyAddr = p.arena + p.window.ready + uint64_t{stageBRdyBase + bSlot} * kLine;
                            if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps == 1U) {
                                if (!canDeferRound) {
                                    anyRdUdma = true;
                                } else {
                                    anyDeferUdma = true;
                                }
                                if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                                    UdmaQpPutSignalNbi(dstSlot, curNodeBase, static_cast<uint32_t>(sendBytes),
                                                       rdyAddr, batchEpoch, nodeKind, tPe, 0U);
                                    if (canDeferRound) {
                                        MultiRootAddDeferUdmaPeer(deferUdmaPeers, deferUdmaCnt, tPe);
                                    } else {
                                        rdUdmaPeers[rdUdmaCnt++] = tPe;
                                    }
                                }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                            } else if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps > 1U) {
                                mqpDst[mqpCnt] = dstSlot;
                                mqpRdy[mqpCnt] = rdyAddr;
                                mqpPeers[mqpCnt++] = tPe;
#endif
                            } else {
                                PutRangeNonMteAndPublish(
                                    dstSlot, curNodeBase, sendBytes, tPe, rdyAddr, p.arena + p.window.staging,
                                    batchEpoch, nodeKind, worker, lane, p.workers, p.controlWorker,
                                    compute, sendOk, healthy);
                            }
                        }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                        if (mqpCnt > 0U) {
                            PutBatchUdmaParallelAndPublish(
                                mqpDst, curNodeBase, sendBytes, mqpPeers, mqpRdy, p.arena + p.window.staging,
                                mqpCnt, batchEpoch, nodeKind, worker, lane, p.workers, p.controlWorker,
                                compute, sendOk, healthy);
                        }
#endif
                        if (!canDeferRound && anyRdUdma) {
                            if (worker == p.controlWorker && lane == 0) {
                                for (uint32_t q = 0U; q < rdUdmaCnt; ++q) {
                                    UdmaQpQuiet(rdUdmaPeers[q], 0U);
                                }
                            }
                            SyncAll<true>();
                        }
                    }
                }
#endif
                uint32_t recvCnt = 0U;
                for (uint32_t j = 1U; j <= rf; ++j) {
                    if (j * stride < effSpan && nodeRank >= j * stride) {
                        ++recvCnt;
                        interRecvMask |= (1U << (slotBase + j - 1U));
                    }
                }
                if (recvCnt > 0U) {
                    GM_ADDR stageBLatch = MultiRootLatchAddr(p, latchBase + 1U + r);
#if defined(__DAV_C310_VEC__)
                    if constexpr (!Cube) {
                        KCP_TRACE_WAIT_SCOPE(p);
                        if (worker == p.controlWorker && lane == 1) {
                            if (healthy) {
                                healthy = WaitMonotonic(
                                    p.arena + p.window.ready + uint64_t{stageBRdyBase + slotBase} * kLine,
                                    batchEpoch, recvCnt, true);
                            }
                            LatchReadySnapshot32(
                                stageBLatch,
                                p.arena + p.window.ready + uint64_t{stageBRdyBase + slotBase} * kLine,
                                batchEpoch, recvCnt, healthy);
                            if (!healthy) {
                                Mark(p.arena + p.window.received, kError);
                            }
                        }
                        SyncAll<true>();
                        uint32_t snapKinds[8];
                        const bool snapOk = ReadLatchedSnapshot32(stageBLatch, recvCnt, snapKinds);
                        if (!snapOk) {
                            inboundOk = false;
                            healthy = false;
                        }
                        for (uint32_t j = 0U; j < recvCnt; ++j) {
                            recvKindArr[slotBase + j] = snapKinds[j];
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
                            uint32_t snapKinds[8];
                            const bool snapOk = ReadLatchedSnapshot32(stageBLatch, recvCnt, snapKinds);
                            if (!snapOk) {
                                inboundOk = false;
                            }
                            for (uint32_t j = 0U; j < recvCnt; ++j) {
                                recvKindArr[slotBase + j] = snapKinds[j];
                            }
                        }
                    }
#endif
                }
                if (recvCnt > 0U && stride * radix < effSpan && nodeRank + stride * radix < stageNodes && inboundOk) {
                    MultiRootStageBFoldReceived<Cube>(
                        p, work, worker, lane, compute, stageBRecvBase, entryStride, slotBase, recvCnt,
                        recvKindArr, pingSlots, hNodeInWork, myStripe,
                        nodeKind, curNodeBase, curNodeBypass, workPing);
                }
                slotBase += rf;
            }

            // Distance from A_{M-1} to B_i is i+1. Prune the broadcast to
            // the same S as the intra-chassis scans, including the S=1 case.
            const uint32_t bridgeSlot = slotBase;
            const uint32_t recipients = (effSpan <= stageNodes) ? effSpan - 1U : stageNodes;
            if (useDualChassisBridge && globalNode >= stageNodes && nodeRank < recipients && inboundOk) {
                interRecvMask |= (1U << bridgeSlot);
                MultiRootReceiveBridge<Cube>(
                    p, worker, lane, compute, K, myStripe, nodeRank, recipients, radix,
                    stageBRecvBase + uint64_t{bridgeSlot} * entryStride,
                    p.arena + p.window.ready + uint64_t{stageBRdyBase + bridgeSlot} * kLine,
                    batchEpoch, MultiRootLatchAddr(p, latchBase + 2U + kMrMaxStageBRounds),
                    recvKindArr[bridgeSlot], inboundOk, healthy);
            }

            // The bridge is the oldest slot. Seed B0 with A's state and apply
            // every newer Full summary (including B0's M) in chronological order.
            if (inboundOk && interRecvMask != 0U) {
                uint32_t startS = bSlots;
                for (uint32_t s = 0U; s < bSlots; ++s) {
                    if ((interRecvMask & (1U << s)) == 0U) {
                        continue;
                    }
                    if (recvKindArr[s] == kScanPayloadEmptyReset || recvKindArr[s] == kScanPayloadEOnly) {
                        startS = s;
                        break;
                    }
                }
                if (startS == bSlots) {
                    for (uint32_t s = bSlots; s > 0U; --s) {
                        if ((interRecvMask & (1U << (s - 1U))) != 0U) {
                            startS = s - 1U;
                            break;
                        }
                    }
                }
                const uint32_t seedKind = recvKindArr[startS];
                if (seedKind != kScanPayloadEmptyReset) {
                    hNodeInKind = kScanPayloadEOnly;
                    GM_ADDR seedBase = stageBRecvBase + uint64_t{startS} * entryStride;
                    bool hasLater = false;
                    for (uint32_t s = startS; s > 0U; --s) {
                        if ((interRecvMask & (1U << (s - 1U))) != 0U) {
                            hasLater = true;
                            break;
                        }
                    }
                    if (!hasLater && seedKind == kScanPayloadEOnly) {
                        hNodeInAddr = seedBase;
                    } else if (!hasLater) {
                        if (compute) {
#if defined(__DAV_C310_VEC__)
                            if constexpr (!Cube) {
                                for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                                    MultiRootCopyEntryE<Cube>(
                                        work, hNodeInWork + uint64_t{lh} * kState,
                                        seedBase + uint64_t{lh} * kSummary, kScanPayloadFull, lane, true, false);
                                }
                            }
#endif
                        }
                        MultiRootAivToCubeBarrier<Cube>(compute);
                    } else {
                        bool firstApply = true;
                        const uint64_t seedStride = (seedKind == kScanPayloadFull) ? kSummary : kState;
                        const uint16_t seedRhsStride = (seedKind == kScanPayloadFull)
                            ? static_cast<uint16_t>(2U * kMrDim)
                            : static_cast<uint16_t>(kMrDim);
                        for (uint32_t s = startS; s > 0U; --s) {
                            const uint32_t idx = s - 1U;
                            if ((interRecvMask & (1U << idx)) == 0U) {
                                continue;
                            }
                            GM_ADDR slotAddr = stageBRecvBase + uint64_t{idx} * entryStride;
                            GM_ADDR inBase = firstApply ? seedBase : hNodeInWork;
                            const uint64_t inStride = firstApply ? seedStride : kState;
                            const uint16_t inRhsStride = firstApply ? seedRhsStride : static_cast<uint16_t>(kMrDim);
                            const bool inBypass = firstApply;
                            if (compute) {
                                for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                                    work.ApplyAffine3State(
                                        inBase + uint64_t{lh} * inStride,
                                        slotAddr + uint64_t{lh} * kSummary,
                                        hNodeInWork + uint64_t{lh} * kState,
                                        inRhsStride, true, inBypass, true, false);
                                }
                            }
                            MultiRootAivToCubeBarrier<Cube>(compute);
                            firstApply = false;
                        }
                    }
                }
            }
            if (useDualChassisBridge && globalNode + 1U == stageNodes && recipients > 0U && inboundOk) {
                MultiRootSendBridge<Cube>(
                    p, work, worker, lane, compute, K, myStripe, stageBRecvBase, entryStride,
                    stageBRdyBase, bridgeSlot, batchEpoch, curNodeBase, nodeKind,
                    hNodeInAddr, hNodeInKind, hNodeInWork, healthy);
            }
        }

        // Final Apply + Gather -> p.State(headBegin..headEnd), draining deferred UDMA before Gather publish
        MultiRootFinalApplyAndGather<Cube>(
            p, work, worker, lane, compute, poolBase, K, kBits, nodeBase, localRank,
            headBegin, myHStart, myStripe, entryStride, sendSlot, curKind, curBuf, remoteOrigin,
            hNodeInKind, hNodeInAddr, hNodeInWork,
            directGatherReady, gatherRdyBase, batchEpoch,
            anyDeferUdma, deferUdmaPeers, deferUdmaCnt, latchBase + 1U + kMrMaxStageBRounds, inboundOk, healthy);

        // Return all consumed incoming Stage B credits for this batch AFTER Gather transport has quiesced
#if defined(__DAV_C310_VEC__)
        if constexpr (!Cube) {
            if (N >= 2U && inboundOk && healthy && interRecvMask != 0U) {
                KCP_TRACE_SEND_SCOPE(p);
                if (worker == p.controlWorker && lane == 1) {
                    MultiRootReleaseStageBCredits(p, stageNodes, K, radix, interRecvMask);
                }
            }
        }
#endif

        // Post-Gather Seg 0 Forward for [headBegin, headEnd)
        if (compute && inboundOk && !seg0Done) {
            if (seg0CacheReady) {
                work.RunCachedWave(0U, incoming, headBegin, headEnd, nullptr, nullptr, seg0MidpointValid);
            } else {
                work.RunSegmentWave(0U, incoming, headBegin, headEnd);
            }
        }

        // Propagate immutable gather-failure decision identically on AIC and AIV
        if (!inboundOk) {
            break;
        }

        // Complete all cache consumers and MIX sync before next batch reuses modulo PrepareCache slots
        if (batch + 1U < numBatches) {
            MultiRootMixBatchBarrier<Cube>(compute);
        }
    }

    // Publish host-facing sent and completed with original p.epoch only after the final batch
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 0) {
            const bool l0Ok = healthy && inboundOk &&
                !IsErrorMarked(p.arena + p.window.received) && !IsErrorMarked(p.arena + p.window.sent);
            Mark(p.arena + p.window.sent, l0Ok ? p.epoch : kError);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 1) {
            const bool sent = Wait(p.arena + p.window.sent, p.epoch);
            const bool commOk = sent && healthy && inboundOk && !IsErrorMarked(p.arena + p.window.received);
            Mark(p.arena + p.window.completed, commOk ? p.epoch : kError);
        }
    }
#endif
}

// Wave 69 Phase B2: Single-Node (N==1, udma_peers==0) 4K 2-Wave Early-Emit Multi-Root Striped Tree.
// Overlaps Wave 0 Scatter MTE + cross-rank arrival skew 100% behind Wave 1 Prep+Sum/r0Ring,
// and overlaps Wave 1 Scatter MTE 100% behind Wave 0 CachedForward (0 ABI change, 0 extra SHMEM/ready slots).
// Strictly gated on N == 1U (CP4/CP8 intra-node only; never runs on CP16/CP32 multi-node!).
template<bool Cube, class Compute>
__aicore__ __attribute__((noinline)) void RunMultiRootStripedTree(
    const GatherForward& p, Compute& work, uint32_t worker, uint32_t lane)
{
    uint32_t K = (p.scanFlags >> 8U) & 0xFFU;
    if (K == 0U) {
        K = (p.ranks >= 8U) ? 8U : p.ranks;
    }
    const uint32_t N = p.ranks / K;
    const bool useRadix4 = (p.scanFlags & kScanFlagStageBRadix4) != 0U;
    const uint32_t bSlots = MultiRootStageBSlots(N, useRadix4);
    uint32_t kBits = 0U;
    for (uint32_t d = 1U; d < K; d <<= 1U) {
        ++kBits;
    }

    const uint32_t agreedBatchHeads = (p.scanFlags >> kScanFlagMrBatchHeadsShift) & kScanFlagMrBatchHeadsMask;
    if constexpr (Compute::kSavedMultiRoot && !Compute::kMergedRecompute) {
        // Keys 12 and 15 keep range operations even for a single batch or an uncached rank.
        const uint32_t batchHeads = agreedBatchHeads != 0U ? agreedBatchHeads : p.heads;
        RunMultiRootChunked<Cube>(p, work, worker, lane, K, kBits, N, useRadix4, bSlots, batchHeads);
        return;
    }
    if (agreedBatchHeads != 0U && agreedBatchHeads < p.heads) {
        RunMultiRootChunked<Cube>(p, work, worker, lane, K, kBits, N, useRadix4, bSlots, agreedBatchHeads);
        return;
    }
    KCP_TRACE_TAG(p, 5U);
    const uint32_t globalNode = p.rank / K;
    const uint32_t localRank = p.rank % K;
    const uint32_t nodeBase = globalNode * K;
    const bool compute = worker < p.workers;
    const uint32_t sendSlot = p.window.signals;
    const uint32_t stageNodes = MultiRootStageBNodes(p, N, useRadix4, bSlots);
    const bool useDualChassisBridge = stageNodes != N;
    const uint32_t nodeRank = globalNode >= stageNodes ? globalNode - stageNodes : globalNode;
    const uint32_t radix = (useRadix4 && stageNodes >= 4U) ? 4U : 2U;

    const uint32_t pre = p.rank - p.firstSource;
    const uint32_t post = p.postNumRanks;
    const bool incoming = pre > 0U;
    const uint32_t myKind = (post == 0U)
        ? kScanPayloadEmptyReset
        : ((p.segments > 1U || pre == 0U) ? kScanPayloadEOnly : kScanPayloadFull);
    const uint32_t myHStart = MultiRootStripeStart(localRank, p.heads, K);
    const uint32_t myStripe = MultiRootStripeEnd(localRank, p.heads, K) - myHStart;
    const uint32_t waveEpoch = MultiRootWaveEpoch(p.epoch, 0U);
    const uint32_t readyCap = 4U * p.window.signals;
    const bool directGatherReady = (readyCap >= 2U * (K - 1U) + bSlots);
    const uint32_t gatherRdyBase = K - 1U;
    const uint32_t stageBRdyBase = directGatherReady ? (2U * (K - 1U)) : (K - 1U + kBits);

    GM_ADDR poolBase = p.Slot(0U);
    const uint64_t entryStride = uint64_t{myStripe} * kSummary;
    GM_ADDR stageBRecvBase = poolBase + uint64_t{2U * K - 1U} * entryStride;

    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t seg0Len = static_cast<uint32_t>(bounds[1] - bounds[0]);
    // P0-03: Never use a partial rolling PrepareCache (0 < CacheHeads < heads) in single-wave MR!
    const bool usePrepareCache = (p.prepareCacheChunks != 0U) && incoming && (p.CacheHeads() >= p.heads);

#if defined(__DAV_C310_VEC__)
    bool healthy = true;
    if constexpr (!Cube) {
        if (worker == p.controlWorker) {
            healthy = !Wait(p.arena + (lane == 0 ? p.window.sent : p.window.received), kError);
        }
    }
#else
    bool healthy = true;
#endif

    // === Step 0: Unified 3-State Pre-Scatter Compute & Packed Boundary Anti-Straggler (ADR-006) ===
    bool seg0Done = false;
    bool seg0CacheReady = false;
    if (compute) {
        if (post == 0U) {
            // myKind == kEmptyReset: send Scatter immediately BEFORE local work!
        } else if (p.segments > 1U) {
            work.ForwardZeroTail(sendSlot, true);
        } else if (pre == 0U) {
            work.ForwardZeroTail(sendSlot, true);
            seg0Done = true;
        } else {
            if (usePrepareCache) {
                work.SummaryCached(sendSlot);
                seg0CacheReady = true;
            } else {
                work.Summary(sendSlot);
            }
        }
    }

    // === Step 1A: L0 4-Slot Pipelined 1-Hop Shifted Scatter Send (MTE, L2-hot local source) ===
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 0) {
            if (!healthy || IsErrorMarked(p.arena + p.window.received) || IsErrorMarked(p.arena + p.window.sent)) {
                healthy = false;
                Mark(p.arena + p.window.sent, kError);
            }
        }
        const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
        if (myKind != kScanPayloadEmptyReset && sendOk) {
            const uint64_t headBytes = (myKind == kScanPayloadFull) ? kSummary : kState;
            GM_ADDR mteDsts[8];
            GM_ADDR mteSrcs[8];
            uint64_t mteBytes[8];
            uint32_t mtePeers[8];
            uint8_t mteBypass[8];
            uint32_t mteCnt = 0U;
            for (uint32_t step = 1U; step < K; ++step) {
                const uint32_t dst = (localRank + step) % K;
                const uint32_t dstHStart = MultiRootStripeStart(dst, p.heads, K);
                const uint32_t dstStripe = MultiRootStripeEnd(dst, p.heads, K) - dstHStart;
                const uint64_t bytes = uint64_t{dstStripe} * headBytes;
                const uint32_t dstPe = static_cast<uint32_t>(p.rankToPe[nodeBase + dst]);
                GM_ADDR srcAddr = p.Slot(sendSlot) + uint64_t{dstHStart} * headBytes;
                GM_ADDR dstAddr = poolBase + uint64_t{localRank} * uint64_t{dstStripe} * kSummary;
                if (IsMtePeer(dstPe)) {
                    mteDsts[mteCnt] = dstAddr;
                    mteSrcs[mteCnt] = srcAddr;
                    mteBytes[mteCnt] = bytes;
                    mtePeers[mteCnt] = dstPe;
                    mteBypass[mteCnt] = 0U;  // Local Slot(sendSlot) stays L2-hot!
                    ++mteCnt;
                } else if (IsUdmaPeer(dstPe)) {
                    PutRangeUdmaParallel(dstAddr, srcAddr, bytes, dstPe, worker, lane, p.workers,
                                         p.controlWorker, compute, sendOk);
                } else {
                    if (worker == p.controlWorker && lane == 0 && healthy) {
                        PutBytes(dstAddr, srcAddr, static_cast<uint32_t>(bytes), dstPe, 0U);
                    }
                }
            }
            if (compute && mteCnt > 0U) {
                PutMultiPeerShiftMtePipelined(
                    mteDsts, mteSrcs, mteBytes, mtePeers, mteBypass, mteCnt, worker, p.workers, lane);
            }
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
            PublishMultiPeerShiftMte(p.arena + p.window.ready, p.arena + p.window.staging,
                                     waveEpoch, myKind, p.rankToPe, nodeBase, localRank, K, 0U);
        }
    }
#endif

    // === Step 1B: Hide Packed Middle & Seg 0 / rank-(P-1) PrepareCache in Step 0 / Scatter Wait Window ===
    // Running immediately after Step 1A Scatter Send overlaps post==0 PrepareCacheOnly(T) and boundary middle
    // segments 100% with full-segment peers' Step 0 SummaryCached(T), eliminating linear-in-T Gather stalls!
    MultiRootRunPackedMiddleAndCache(
        p, work, compute, post, incoming, usePrepareCache, seg0Len, seg0Done, seg0CacheReady);

    // === Step 1C: Wait for all K-1 peers' Scatter signals (WaitMonotonic + P0-07 Latched Snapshot) ===
    bool inboundOk = true;
    uint32_t curKind[8];
    uint32_t curBuf[8];
    bool remoteOrigin[8];
    for (uint32_t s = 0U; s < 8U; ++s) {
        remoteOrigin[s] = false;
    }
    GM_ADDR scatterLatch = MultiRootLatchAddr(p, 0U);
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_WAIT_BEGIN(p, _tMrScatWait);
        if (worker == p.controlWorker && lane == 1) {
            if (healthy) {
                healthy = WaitMonotonic(p.arena + p.window.ready, waveEpoch, K - 1U, true);
            }
            LatchReadySnapshot32(scatterLatch, p.arena + p.window.ready, waveEpoch, K - 1U, healthy);
            if (!healthy) {
                Mark(p.arena + p.window.received, kError);
            }
        }
        SyncAll<true>();
        KCP_TRACE_WAIT_END(p, _tMrScatWait);
        uint32_t snapKinds[8];
        const bool snapOk = ReadLatchedSnapshot32(scatterLatch, K - 1U, snapKinds);
        if (!snapOk) {
            inboundOk = false;
            healthy = false;
        }
        for (uint32_t s = 0U; s < K; ++s) {
            if (s == localRank) {
                curKind[s] = myKind;
                curBuf[s] = 2U;
            } else {
                const uint32_t idx = CompactPeerIndex(s, localRank);
                curKind[s] = snapKinds[idx];
                curBuf[s] = 0U;
            }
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
            uint32_t snapKinds[8];
            const bool snapOk = ReadLatchedSnapshot32(scatterLatch, K - 1U, snapKinds);
            if (!snapOk) {
                inboundOk = false;
            }
            for (uint32_t s = 0U; s < K; ++s) {
                if (s == localRank) {
                    curKind[s] = myKind;
                    curBuf[s] = 2U;
                } else {
                    const uint32_t idx = CompactPeerIndex(s, localRank);
                    curKind[s] = snapKinds[idx];
                    curBuf[s] = 0U;
                }
            }
        }
    }
#endif

    // === Step 2: Local kBits-Round Parallel Hillis-Steele Prefix ===
    if (inboundOk) {
        MultiRootLocalHillisSteele<Cube>(
            p, work, worker, lane, compute, poolBase, K, kBits, N, localRank,
            0U, myHStart, myStripe, entryStride, sendSlot, curKind, curBuf, remoteOrigin);
    }

    // === Step 3: Stage B Unified Radix-2 / Radix-4 1-WQE Async UDMA (Arbitrary N >= 2, QP=1) ===
    uint32_t hNodeInKind = kScanPayloadEmptyReset;
    GM_ADDR hNodeInWork = p.Slot(sendSlot) + uint64_t{K} * myStripe * kState;
    GM_ADDR hNodeInAddr = hNodeInWork;
    uint32_t deferUdmaPeers[8];
    uint32_t deferUdmaCnt = 0U;
    bool anyDeferUdma = false;
    uint32_t interRecvMask = 0U;

    if (N >= 2U && inboundOk) {
        uint32_t nodeKind = curKind[K - 1U];
        GM_ADDR curNodeBase = MultiRootEntryAddrPool(
            p, poolBase, curBuf[K - 1U], K - 1U, nodeKind, 0U, myHStart, entryStride, K, sendSlot, 0U);
        bool curNodeBypass = true;
        // P0-11 FIX: Stage B multi-round ping-pong uses dead Pure-Bypass {BufA[K-1], BufB[K-1]}
        GM_ADDR pingSlots[2] = {
            poolBase + uint64_t{K - 1U} * entryStride,
            poolBase + uint64_t{2U * K - 2U} * entryStride,
        };
        uint32_t workPing = (curNodeBase == pingSlots[0]) ? 1U : 0U;
        uint32_t recvKindArr[8];
        for (uint32_t s = 0U; s < bSlots; ++s) {
            recvKindArr[s] = 0U;
        }
        const uint32_t effSpan = MultiRootEffectiveNodeSpan(p, N);
        uint32_t slotBase = 0U;
        for (uint32_t r = 0U, stride = 1U; stride < stageNodes; ++r, stride *= radix) {
            const uint32_t rf = MultiRootStageBRoundFanout(stageNodes, stride, radix);
            const bool canDeferRound = !useDualChassisBridge &&
                (r == 0U && nodeRank == 0U && stride * radix >= effSpan);
#if defined(__DAV_C310_VEC__)
            if constexpr (!Cube) {
                bool anySend = false;
                for (uint32_t j = 1U; j <= rf; ++j) {
                    if (j * stride < effSpan && nodeRank + j * stride < stageNodes) {
                        anySend = true;
                    }
                }
                if (anySend) {
                    KCP_TRACE_SEND_SCOPE(p);
                    if (worker == p.controlWorker && lane == 0) {
                        if (!healthy || IsErrorMarked(p.arena + p.window.received) ||
                            IsErrorMarked(p.arena + p.window.sent)) {
                            healthy = false;
                            Mark(p.arena + p.window.sent, kError);
                        } else {
                            for (uint32_t j = 1U; j <= rf && healthy; ++j) {
                                if (j * stride < effSpan && nodeRank + j * stride < stageNodes) {
                                    auto* credit = p.arena + p.window.free + uint64_t{slotBase + j - 1U} * kLine;
                                    healthy = Wait(credit, 1U);
                                    if (healthy) {
                                        Mark(credit, 0U);
                                    } else {
                                        Mark(p.arena + p.window.sent, kError);
                                    }
                                }
                            }
                        }
                    }
                    SyncAll<true>();
                    const bool sendOk = !IsErrorMarked(p.arena + p.window.sent);
                    const uint64_t sendBytes = (nodeKind == kScanPayloadEmptyReset)
                        ? 0ULL
                        : (uint64_t{myStripe} * ((nodeKind == kScanPayloadFull) ? kSummary : kState));

                    // Batch all MTE peers first (pipelined 4-slot UB MTE + 1 SyncAll + batched Publish)
                    bool anyMte = false;
                    for (uint32_t j = 1U; j <= rf; ++j) {
                        if (j * stride < effSpan && nodeRank + j * stride < stageNodes &&
                            IsMtePeer(static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]))) {
                            anyMte = true;
                        }
                    }
                    if (anyMte) {
                        GM_ADDR mD[4]; GM_ADDR mS[4]; GM_ADDR mRdy[4]; uint64_t mB[4]; uint32_t mP[4]; uint8_t mBy[4];
                        uint32_t mC = 0U;
                        for (uint32_t sIdx = 0U; sIdx < rf; ++sIdx) {
                            const uint32_t j = 1U + ((sIdx + nodeRank) % rf);
                            if (j * stride < effSpan && nodeRank + j * stride < stageNodes) {
                                const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]);
                                if (IsMtePeer(tPe)) {
                                    mD[mC] = stageBRecvBase + uint64_t{slotBase + j - 1U} * entryStride;
                                    mS[mC] = curNodeBase;
                                    mRdy[mC] = p.arena + p.window.ready + uint64_t{stageBRdyBase + slotBase + j - 1U} * kLine;
                                    mB[mC] = sendBytes;
                                    mP[mC] = tPe;
                                    mBy[mC] = curNodeBypass ? 1U : 0U;
                                    ++mC;
                                }
                            }
                        }
                        if (compute && sendOk && sendBytes > 0ULL && mC > 0U) {
#if KCP_L1_OPT2_MTE_BCAST
                            if (mC >= 2U) {
                                PutBroadcastMtePipelined(mD, curNodeBase, sendBytes, mP, mC, curNodeBypass,
                                                         worker, p.workers, lane);
                            } else {
                                PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
                            }
#else
                            PutMultiPeerShiftMtePipelined(mD, mS, mB, mP, mBy, mC, worker, p.workers, lane);
#endif
                        }
                        SyncAll<true>();
                        if (worker == p.controlWorker && lane == 0 && healthy && sendOk && mC > 0U) {
#if KCP_L1_OPT2_MTE_BCAST
                            PublishMtePeersBatch(mRdy, mP, mC, waveEpoch, nodeKind);
#else
                            for (uint32_t i = 0U; i < mC; ++i) {
                                Publish(mRdy[i], p.arena + p.window.staging, waveEpoch, mP[i], nodeKind);
                            }
#endif
                        }
                    }

                    // Non-MTE (UDMA QP=1 1-WQE async, or L1-Opt 4 batched Multi-QP UDMA with 1 SyncAll!)
                    // P0-01 FIX: compute anyRdUdma/mqpCnt UNIFORMLY across all AIVs so SyncAll<true>() NEVER diverges!
                    uint32_t rdUdmaPeers[4];
                    uint32_t rdUdmaCnt = 0U;
                    bool anyRdUdma = false;
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                    GM_ADDR mqpDst[4];
                    GM_ADDR mqpRdy[4];
                    uint32_t mqpPeers[4];
                    uint32_t mqpCnt = 0U;
#endif
                    const uint32_t activeQps = UdmaQpCount(p.workers * 2U);
                    for (uint32_t sIdx = 0U; sIdx < rf; ++sIdx) {
                        const uint32_t j = 1U + ((sIdx + nodeRank) % rf);
                        if (j * stride >= effSpan || nodeRank + j * stride >= stageNodes) {
                            continue;
                        }
                        const uint32_t bSlot = slotBase + j - 1U;
                        const uint32_t tPe = static_cast<uint32_t>(p.rankToPe[p.rank + j * stride * K]);
                        if (IsMtePeer(tPe)) {
                            continue;
                        }
                        GM_ADDR dstSlot = stageBRecvBase + uint64_t{bSlot} * entryStride;
                        GM_ADDR rdyAddr = p.arena + p.window.ready + uint64_t{stageBRdyBase + bSlot} * kLine;
                        if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps == 1U) {
                            if (!canDeferRound) {
                                anyRdUdma = true;
                            } else {
                                anyDeferUdma = true;
                            }
                            if (worker == p.controlWorker && lane == 0 && healthy && sendOk) {
                                UdmaQpPutSignalNbi(dstSlot, curNodeBase, static_cast<uint32_t>(sendBytes),
                                                   rdyAddr, waveEpoch, nodeKind, tPe, 0U);
                                if (canDeferRound) {
                                    MultiRootAddDeferUdmaPeer(deferUdmaPeers, deferUdmaCnt, tPe);
                                } else {
                                    rdUdmaPeers[rdUdmaCnt++] = tPe;
                                }
                            }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                        } else if (IsUdmaPeer(tPe) && sendBytes > 0ULL && activeQps > 1U) {
                            mqpDst[mqpCnt] = dstSlot;
                            mqpRdy[mqpCnt] = rdyAddr;
                            mqpPeers[mqpCnt++] = tPe;
#endif
                        } else {
                            PutRangeNonMteAndPublish(
                                dstSlot, curNodeBase, sendBytes, tPe, rdyAddr, p.arena + p.window.staging,
                                waveEpoch, nodeKind, worker, lane, p.workers, p.controlWorker,
                                compute, sendOk, healthy);
                        }
                    }
#if KCP_L1_OPT4_UDMA_MQP_BATCH
                    if (mqpCnt > 0U) {
                        PutBatchUdmaParallelAndPublish(
                            mqpDst, curNodeBase, sendBytes, mqpPeers, mqpRdy, p.arena + p.window.staging,
                            mqpCnt, waveEpoch, nodeKind, worker, lane, p.workers, p.controlWorker,
                            compute, sendOk, healthy);
                    }
#endif
                    if (!canDeferRound && anyRdUdma) {
                        if (worker == p.controlWorker && lane == 0) {
                            for (uint32_t q = 0U; q < rdUdmaCnt; ++q) {
                                UdmaQpQuiet(rdUdmaPeers[q], 0U);
                            }
                        }
                        SyncAll<true>();
                    }
                }
            }
#endif
            uint32_t recvCnt = 0U;
            for (uint32_t j = 1U; j <= rf; ++j) {
                if (j * stride < effSpan && nodeRank >= j * stride) {
                    ++recvCnt;
                    interRecvMask |= (1U << (slotBase + j - 1U));
                }
            }
            if (recvCnt > 0U) {
                GM_ADDR stageBLatch = MultiRootLatchAddr(p, 2U + r);
#if defined(__DAV_C310_VEC__)
                if constexpr (!Cube) {
                    KCP_TRACE_WAIT_SCOPE(p);
                    if (worker == p.controlWorker && lane == 1) {
                        if (healthy) {
                            healthy = WaitMonotonic(
                                p.arena + p.window.ready + uint64_t{stageBRdyBase + slotBase} * kLine,
                                waveEpoch, recvCnt, true);
                        }
                        LatchReadySnapshot32(
                            stageBLatch,
                            p.arena + p.window.ready + uint64_t{stageBRdyBase + slotBase} * kLine,
                            waveEpoch, recvCnt, healthy);
                        if (!healthy) {
                            Mark(p.arena + p.window.received, kError);
                        }
                    }
                    SyncAll<true>();
                    uint32_t snapKinds[8];
                    const bool snapOk = ReadLatchedSnapshot32(stageBLatch, recvCnt, snapKinds);
                    if (!snapOk) {
                        inboundOk = false;
                        healthy = false;
                    }
                    for (uint32_t j = 0U; j < recvCnt; ++j) {
                        recvKindArr[slotBase + j] = snapKinds[j];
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
                        uint32_t snapKinds[8];
                        const bool snapOk = ReadLatchedSnapshot32(stageBLatch, recvCnt, snapKinds);
                        if (!snapOk) {
                            inboundOk = false;
                        }
                        for (uint32_t j = 0U; j < recvCnt; ++j) {
                            recvKindArr[slotBase + j] = snapKinds[j];
                        }
                    }
                }
#endif
            }
            if (recvCnt > 0U && stride * radix < effSpan && nodeRank + stride * radix < stageNodes && inboundOk) {
                MultiRootStageBFoldReceived<Cube>(
                    p, work, worker, lane, compute, stageBRecvBase, entryStride, slotBase, recvCnt,
                    recvKindArr, pingSlots, hNodeInWork, myStripe,
                    nodeKind, curNodeBase, curNodeBypass, workPing);
            }
            slotBase += rf;
        }

        // Distance from A_{M-1} to B_i is i+1. Prune the broadcast to
        // the same S as the intra-chassis scans, including the S=1 case.
        const uint32_t bridgeSlot = slotBase;
        const uint32_t recipients = (effSpan <= stageNodes) ? effSpan - 1U : stageNodes;
        if (useDualChassisBridge && globalNode >= stageNodes && nodeRank < recipients && inboundOk) {
            interRecvMask |= (1U << bridgeSlot);
            MultiRootReceiveBridge<Cube>(
                p, worker, lane, compute, K, myStripe, nodeRank, recipients, radix,
                stageBRecvBase + uint64_t{bridgeSlot} * entryStride,
                p.arena + p.window.ready + uint64_t{stageBRdyBase + bridgeSlot} * kLine,
                waveEpoch, MultiRootLatchAddr(p, 2U + kMrMaxStageBRounds),
                recvKindArr[bridgeSlot], inboundOk, healthy);
        }

        // The bridge is the oldest slot. Seed B0 with A's state and apply
        // every newer Full summary (including B0's M) in chronological order.
        if (inboundOk && interRecvMask != 0U) {
            uint32_t startS = bSlots;
            for (uint32_t s = 0U; s < bSlots; ++s) {
                if ((interRecvMask & (1U << s)) == 0U) {
                    continue;
                }
                if (recvKindArr[s] == kScanPayloadEmptyReset || recvKindArr[s] == kScanPayloadEOnly) {
                    startS = s;
                    break;
                }
            }
            if (startS == bSlots) {
                for (uint32_t s = bSlots; s > 0U; --s) {
                    if ((interRecvMask & (1U << (s - 1U))) != 0U) {
                        startS = s - 1U;
                        break;
                    }
                }
            }
            const uint32_t seedKind = recvKindArr[startS];
            if (seedKind != kScanPayloadEmptyReset) {
                hNodeInKind = kScanPayloadEOnly;
                GM_ADDR seedBase = stageBRecvBase + uint64_t{startS} * entryStride;
                bool hasLater = false;
                for (uint32_t s = startS; s > 0U; --s) {
                    if ((interRecvMask & (1U << (s - 1U))) != 0U) {
                        hasLater = true;
                        break;
                    }
                }
                if (!hasLater && seedKind == kScanPayloadEOnly) {
                    hNodeInAddr = seedBase;
                } else if (!hasLater) {
                    if (compute) {
#if defined(__DAV_C310_VEC__)
                        if constexpr (!Cube) {
                            for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                                MultiRootCopyEntryE<Cube>(
                                    work, hNodeInWork + uint64_t{lh} * kState,
                                    seedBase + uint64_t{lh} * kSummary, kScanPayloadFull, lane, true, false);
                            }
                        }
#endif
                    }
                    MultiRootAivToCubeBarrier<Cube>(compute);
                } else {
                    bool firstApply = true;
                    const uint64_t seedStride = (seedKind == kScanPayloadFull) ? kSummary : kState;
                    const uint16_t seedRhsStride = (seedKind == kScanPayloadFull)
                        ? static_cast<uint16_t>(2U * kMrDim)
                        : static_cast<uint16_t>(kMrDim);
                    for (uint32_t s = startS; s > 0U; --s) {
                        const uint32_t idx = s - 1U;
                        if ((interRecvMask & (1U << idx)) == 0U) {
                            continue;
                        }
                        GM_ADDR slotBase = stageBRecvBase + uint64_t{idx} * entryStride;
                        GM_ADDR inBase = firstApply ? seedBase : hNodeInWork;
                        const uint64_t inStride = firstApply ? seedStride : kState;
                        const uint16_t inRhsStride = firstApply ? seedRhsStride : static_cast<uint16_t>(kMrDim);
                        const bool inBypass = firstApply;
                        if (compute) {
                            for (uint32_t lh = worker; lh < myStripe; lh += p.workers) {
                                work.ApplyAffine3State(
                                    inBase + uint64_t{lh} * inStride,
                                    slotBase + uint64_t{lh} * kSummary,
                                    hNodeInWork + uint64_t{lh} * kState,
                                    inRhsStride, true, inBypass, true, false);
                            }
                        }
                        MultiRootAivToCubeBarrier<Cube>(compute);
                        firstApply = false;
                    }
                }
            }
        }
        if (useDualChassisBridge && globalNode + 1U == stageNodes && recipients > 0U && inboundOk) {
            MultiRootSendBridge<Cube>(
                p, work, worker, lane, compute, K, myStripe, stageBRecvBase, entryStride,
                stageBRdyBase, bridgeSlot, waveEpoch, curNodeBase, nodeKind,
                hNodeInAddr, hNodeInKind, hNodeInWork, healthy);
        }
    }

    // === Step 4: Local 1-Round Final Apply + 4-Slot Pipelined E-Only Gather -> p.State ===
    // P0-04: Drain deferred UDMA QPs BEFORE Gather publishes ready signals!
    MultiRootFinalApplyAndGather<Cube>(
        p, work, worker, lane, compute, poolBase, K, kBits, nodeBase, localRank,
        0U, myHStart, myStripe, entryStride, sendSlot, curKind, curBuf, remoteOrigin,
        hNodeInKind, hNodeInAddr, hNodeInWork,
        directGatherReady, gatherRdyBase, waveEpoch,
        anyDeferUdma, deferUdmaPeers, deferUdmaCnt, 18U, inboundOk, healthy);

    // === Step 5: Post-Gather Seg 0 Forward ===
    if (compute && inboundOk && !seg0Done) {
        if (seg0CacheReady) {
            work.RunCachedSegment(0U, incoming, nullptr, nullptr);
        } else {
            work.RunSegment(0U, incoming);
        }
    }

    // === Step 6: Release Stage B Credits, Mark Completed ===
#if defined(__DAV_C310_VEC__)
    if constexpr (!Cube) {
        KCP_TRACE_SEND_SCOPE(p);
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 0) {
            for (uint32_t q = 0U; q < deferUdmaCnt; ++q) {
                UdmaQpQuiet(deferUdmaPeers[q], 0U);
            }
            const bool l0Ok = healthy && inboundOk &&
                !IsErrorMarked(p.arena + p.window.received) && !IsErrorMarked(p.arena + p.window.sent);
            Mark(p.arena + p.window.sent, l0Ok ? p.epoch : kError);
        }
        SyncAll<true>();
        if (worker == p.controlWorker && lane == 1) {
            const bool sent = Wait(p.arena + p.window.sent, p.epoch);
            const bool commOk = sent && healthy && inboundOk && !IsErrorMarked(p.arena + p.window.received);
            if (commOk && N >= 2U) {
                MultiRootReleaseStageBCredits(p, stageNodes, K, radix, interRecvMask);
            }
            Mark(p.arena + p.window.completed, commOk ? p.epoch : kError);
        }
    }
#endif
}

} // namespace KcpShmem
