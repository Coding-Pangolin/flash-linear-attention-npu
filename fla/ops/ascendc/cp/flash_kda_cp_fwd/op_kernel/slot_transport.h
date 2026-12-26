// Copying summaries and publishing slot signals share the same SHMEM transport.
#pragma once

#include "kcp_shmem/kcp_shmem_context.h"

#include "kernel_operator.h"
#include "shmem.h"

namespace KcpShmem {
using namespace AscendC;

constexpr uint64_t kWaitCycles = 4'000'000'000;
constexpr uint32_t kError = kShmemForwardError;
constexpr uint32_t kScanPayloadEmptyReset = 7U;

__aicore__ inline void Mark(GM_ADDR addr, uint32_t value, uint32_t payloadPresent = 0)
{
    LocalTensor<uint32_t> line(TPosition::VECCALC, 0, kLine / sizeof(uint32_t));
    GlobalTensor<uint32_t> flag;
    flag.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    flag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    Duplicate(line, uint32_t{0}, kLine / sizeof(uint32_t));
    PipeBarrier<PIPE_ALL>();
    line.SetValue(0, value);
    line.SetValue(1, payloadPresent);
    PipeBarrier<PIPE_ALL>();
    DataCopy(flag, line, kLine / sizeof(uint32_t));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline bool IsErrorMarked(GM_ADDR addr)
{
    LocalTensor<uint32_t> local(TPosition::VECCALC, 0, kLine / sizeof(uint32_t));
    GlobalTensor<uint32_t> flag;
    flag.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    flag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(local, flag, kLine / sizeof(uint32_t));
    PipeBarrier<PIPE_ALL>();
    const uint32_t value = local.GetValue(0);
    SetFlag<HardEvent::S_MTE2>(0);
    WaitFlag<HardEvent::S_MTE2>(0);
    return value == kError;
}

__aicore__ inline bool Wait(GM_ADDR addr, uint32_t epoch, uint32_t lines = 1, bool requirePayload = false)
{
    const uint32_t words = lines * kLine / sizeof(uint32_t);
    LocalTensor<uint32_t> local(TPosition::VECCALC, 0, words);
    GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    flags.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const auto start = GetSystemCycle();
    do {
        DataCopy(local, flags, words);
        PipeBarrier<PIPE_ALL>();
        uint32_t ready = 0;
        bool failed = false;
        for (uint32_t i = 0; i < words; i += kLine / sizeof(uint32_t)) {
            const auto value = local.GetValue(i);
            if (value == kError && epoch != kError) {
                failed = true;
                break;
            }
            if (value == epoch && requirePayload && local.GetValue(i + 1) == 0U) {
                failed = true;
                break;
            }
            ready += value == epoch;
        }
        SetFlag<HardEvent::S_MTE2>(0);
        WaitFlag<HardEvent::S_MTE2>(0);
        if (failed) {
            return false;
        }
        if (ready == lines) {
            return true;
        }
    } while (epoch != kError && GetSystemCycle() - start <= kWaitCycles);
    return false;
}

__aicore__ inline bool WaitMonotonic(
    GM_ADDR addr, uint32_t expectedEpoch, uint32_t lines = 1, bool requirePayload = false)
{
    const uint32_t words = lines * kLine / sizeof(uint32_t);
    LocalTensor<uint32_t> local(TPosition::VECCALC, 0, words);
    GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    flags.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const auto start = GetSystemCycle();
    do {
        DataCopy(local, flags, words);
        PipeBarrier<PIPE_ALL>();
        uint32_t ready = 0;
        bool failed = false;
        for (uint32_t i = 0; i < words; i += kLine / sizeof(uint32_t)) {
            const auto value = local.GetValue(i);
            if (value == kError && expectedEpoch != kError) {
                failed = true;
                break;
            }
            if (value >= expectedEpoch) {
                if (requirePayload && local.GetValue(i + 1) == 0U) {
                    failed = true;
                    break;
                }
                ++ready;
            }
        }
        SetFlag<HardEvent::S_MTE2>(0);
        WaitFlag<HardEvent::S_MTE2>(0);
        if (failed) {
            return false;
        }
        if (ready == lines) {
            return true;
        }
    } while (expectedEpoch != kError && GetSystemCycle() - start <= kWaitCycles);
    return false;
}

constexpr uint32_t kLatchSnapshotWords = 16U;
constexpr uint32_t kLatchSnapshotBytes = kLatchSnapshotWords * sizeof(uint32_t);
static_assert(kLatchSnapshotBytes == 64U && (kLatchSnapshotBytes % kLine) == 0U,
              "LatchReadySnapshot32 uses 64-byte (16 uint32_t) slots");

__aicore__ inline bool IsValidMrPayloadKind(uint32_t kind)
{
    return kind == 1U || kind == 2U || kind == kScanPayloadEmptyReset;
}

// P0-07: Latch (ok, kind[0..count-1]) into a 64-byte (16 uint32_t) GM slot so every AIV and Cube
// observes the exact same immutable snapshot across timeout boundaries (count <= 15).
__aicore__ inline void LatchReadySnapshot32(
    GM_ADDR latchAddr, GM_ADDR readyStart, uint32_t expectedEpoch, uint32_t count, bool waitOk)
{
    constexpr uint32_t kSnapWords = kLatchSnapshotWords;
    LocalTensor<uint32_t> snap(TPosition::VECCALC, 0, kSnapWords);
    Duplicate(snap, uint32_t{0}, kSnapWords);
    PipeBarrier<PIPE_ALL>();
    bool ok = waitOk && (count < kSnapWords);
    if (ok && count > 0U) {
        const uint32_t rdyWords = count * (kLine / sizeof(uint32_t));
        LocalTensor<uint32_t> buf(TPosition::VECCALC, kLatchSnapshotBytes, rdyWords);
        GlobalTensor<uint32_t> flags;
        flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(readyStart));
        flags.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(buf, flags, rdyWords);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t base = i * (kLine / sizeof(uint32_t));
            const uint32_t val = buf.GetValue(base);
            const uint32_t kind = (val >= expectedEpoch && val != kError) ? buf.GetValue(base + 1U) : 0U;
            if (!IsValidMrPayloadKind(kind)) {
                ok = false;
            }
            snap.SetValue(1U + i, kind);
        }
        PipeBarrier<PIPE_ALL>();
    }
    snap.SetValue(0U, ok ? 1U : 0U);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<uint32_t> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(latchAddr));
    outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(outGm, snap, kSnapWords);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline bool ReadLatchedSnapshot32(GM_ADDR latchAddr, uint32_t count, uint32_t* outKinds)
{
    constexpr uint32_t kSnapWords = 16U;
    LocalTensor<uint32_t> local(TPosition::VECCALC, 0, kSnapWords);
    GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(latchAddr));
    flags.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(local, flags, kSnapWords);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    const bool ok = (local.GetValue(0U) != 0U);
    for (uint32_t i = 0U; i < count; ++i) {
        outKinds[i] = local.GetValue(1U + i);
    }
    SetFlag<HardEvent::S_MTE2>(0);
    WaitFlag<HardEvent::S_MTE2>(0);
    return ok;
}

__aicore__ inline uint32_t ReadSignalKind(GM_ADDR addr, uint32_t expectedEpoch)
{
#if defined(__DAV_C310_CUBE__)
    GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flags);
    return flags.GetValue(0) == expectedEpoch ? flags.GetValue(1) : 0U;
#else
    const uint32_t words = kLine / sizeof(uint32_t);
    LocalTensor<uint32_t> local(TPosition::VECCALC, 0, words);
    GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addr));
    flags.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(local, flags, words);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    const uint32_t kind = local.GetValue(0) == expectedEpoch ? local.GetValue(1) : 0U;
    SetFlag<HardEvent::S_MTE2>(0);
    WaitFlag<HardEvent::S_MTE2>(0);
    return kind;
#endif
}

__aicore__ inline bool IsUdmaPeer(uint32_t peer)
{
#if defined(__DAV_C310_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    const auto* state = aclshmemi_get_state();
    return state != nullptr && ((state->topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA) != 0U);
#else
    (void)peer;
    return false;
#endif
}

__aicore__ inline uint32_t UdmaQpCount(uint32_t maxLanes)
{
#if defined(__DAV_C310_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    __gm__ aclshmemi_aiv_udma_info_t* udmaInfo = aclshmemi_udma_qp_info_fetch();
    uint32_t qps = (udmaInfo != nullptr) ? udmaInfo->qp_num : 1U;
    if (qps == 0U) {
        qps = 1U;
    }
    return qps > maxLanes ? maxLanes : qps;
#else
    (void)maxLanes;
    return 1U;
#endif
}

// Bijective core-to-QP mapping: (controlWorker, 0) ALWAYS owns qp_idx=0,
// (controlWorker, 1) ALWAYS owns qp_idx=1, and other compute lanes map to 2..2*workers-1.
__aicore__ inline uint32_t UdmaLaneId(uint32_t worker, uint32_t lane, uint32_t controlWorker)
{
    if (worker == controlWorker) {
        return lane;
    }
    const uint32_t idx = (worker < controlWorker) ? worker : (worker - 1U);
    return 2U + idx * 2U + lane;
}

// Clean & invalidate the single 64B SQ/SCQ context lines for (peer, qpIdx) so cross-kernel
// or cross-head-count core remapping never observes stale scalar D-cache head/cqe_cnt/tail.
__aicore__ inline void UdmaFlushQpCtx(uint32_t peer, uint32_t qpIdx)
{
#if defined(__DAV_C310_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    __gm__ aclshmemi_aiv_udma_info_t* udmaInfo = aclshmemi_udma_qp_info_fetch();
    if (udmaInfo != nullptr) {
        __gm__ aclshmemi_udma_qp_table_t* tbl = aclshmemi_udma_active_table(udmaInfo);
        const uint32_t idx = peer * udmaInfo->qp_num + qpIdx;
        dcci_cachelines(
            reinterpret_cast<__gm__ uint8_t*>(tbl->sq_ptr + idx * sizeof(aclshmemi_udma_wq_ctx_t)),
            sizeof(aclshmemi_udma_wq_ctx_t));
        dcci_cachelines(
            reinterpret_cast<__gm__ uint8_t*>(tbl->scq_ptr + idx * sizeof(aclshmemi_udma_cq_ctx_t)),
            sizeof(aclshmemi_udma_cq_ctx_t));
    }
#else
    (void)peer;
    (void)qpIdx;
#endif
}

__aicore__ inline void UdmaQpPutNbi(GM_ADDR dst, GM_ADDR src, uint32_t bytes, uint32_t peer, uint32_t qpIdx)
{
#if defined(__DAV_C310_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    UdmaFlushQpCtx(peer, qpIdx);
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(
        reinterpret_cast<__gm__ uint8_t*>(dst),
        reinterpret_cast<__gm__ uint8_t*>(src),
        nullptr, bytes, static_cast<int>(peer), qpIdx, 0U);
#else
    (void)dst; (void)src; (void)bytes; (void)peer; (void)qpIdx;
#endif
}

__aicore__ inline void UdmaQpPutSignalNbi(
    GM_ADDR dst, GM_ADDR src, uint32_t bytes, GM_ADDR sigAddr,
    uint32_t epoch, uint32_t payloadKind, uint32_t peer, uint32_t qpIdx)
{
#if defined(__DAV_C310_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    UdmaFlushQpCtx(peer, qpIdx);
    const uint64_t sigVal = static_cast<uint64_t>(epoch) | (static_cast<uint64_t>(payloadKind) << 32U);
    aclshmemx_udma_qp_put_signal_nbi<uint8_t>(
        reinterpret_cast<__gm__ uint8_t*>(dst),
        reinterpret_cast<__gm__ uint8_t*>(src),
        bytes,
        reinterpret_cast<__gm__ uint64_t*>(sigAddr),
        sigVal,
        static_cast<int>(peer),
        qpIdx);
#else
    (void)dst; (void)src; (void)bytes; (void)sigAddr; (void)epoch; (void)payloadKind; (void)peer; (void)qpIdx;
#endif
}

__aicore__ inline void UdmaQpQuiet(uint32_t peer, uint32_t qpIdx)
{
#if defined(__DAV_C310_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    aclshmemx_udma_qp_quiet(static_cast<int>(peer), qpIdx);
    UdmaFlushQpCtx(peer, qpIdx);
#else
    (void)peer; (void)qpIdx;
#endif
}

__aicore__ inline void UdmaQpPutAndQuiet(GM_ADDR dst, GM_ADDR src, uint32_t bytes, uint32_t peer, uint32_t qpIdx)
{
    UdmaQpPutNbi(dst, src, bytes, peer, qpIdx);
    UdmaQpQuiet(peer, qpIdx);
}

// A control worker owns one staging line. Both payload and notifications
// use the same PE-dispatched put and complete before staging is reused.
__aicore__ inline void PutBytes(GM_ADDR dst, GM_ADDR src, uint32_t bytes, uint32_t peer, uint32_t qpIdx = 0U)
{
#if defined(__DAV_C310_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (IsUdmaPeer(peer)) {
        UdmaQpPutAndQuiet(dst, src, bytes, peer, qpIdx);
        return;
    }
#else
    (void)qpIdx;
#endif
    aclshmem_putmem_nbi(dst, src, bytes, peer);
    aclshmem_quiet();
}

__aicore__ inline void Publish(GM_ADDR dst, GM_ADDR staging, uint32_t value, uint32_t peer,
                               uint32_t payloadPresent = 0, uint32_t qpIdx = 0U)
{
#if defined(__DAV_C310_VEC__)
    const auto* state = aclshmemi_get_state();
    if (state != nullptr && ((state->topo_list[peer] & ACLSHMEM_TRANSPORT_MTE) != 0U)) {
        LocalTensor<uint32_t> line(TPosition::VECCALC, 0, kLine / sizeof(uint32_t));
        GlobalTensor<uint32_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
            aclshmem_ptr(dst, static_cast<int32_t>(peer))));
        remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        Duplicate(line, uint32_t{0}, kLine / sizeof(uint32_t));
        PipeBarrier<PIPE_ALL>();
        line.SetValue(0, value);
        line.SetValue(1, payloadPresent);
        PipeBarrier<PIPE_ALL>();
        DataCopy(remote, line, kLine / sizeof(uint32_t));
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        return;
    }
#endif
    Mark(staging, value, payloadPresent);
    PutBytes(dst, staging, kLine, peer, qpIdx);
}

#if defined(__DAV_C310_VEC__)
__aicore__ inline bool IsMtePeer(uint32_t peer)
{
    const auto* state = aclshmemi_get_state();
    return state != nullptr && ((state->topo_list[peer] & ACLSHMEM_TRANSPORT_MTE) != 0U);
}

// Each AIV unpacks its own FP16 slice from [off + fp32Bytes/2, off + fp32Bytes)
// into FP32 at [off, off + fp32Bytes) strictly inside its own disjoint region.
__aicore__ inline void UnpackSliceFp16InPlace(GM_ADDR slotBase, uint64_t off, uint32_t fp32Bytes)
{
    const uint32_t elems = fp32Bytes / sizeof(float);
    const uint32_t fp16Bytes = fp32Bytes / 2U;
    LocalTensor<float> f32Buf(TPosition::VECCALC, 0, elems);
    LocalTensor<half> f16Buf(TPosition::VECCALC, 64 * 1024, elems);
    GlobalTensor<half> srcGm;
    GlobalTensor<float> dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(slotBase + off + fp16Bytes));
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slotBase + off));
    DataCopy(f16Buf, srcGm, elems);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(f32Buf, f16Buf, RoundMode::CAST_NONE, elems);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dstGm, f32Buf, elems);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
}

__aicore__ inline void PutSliceMteParallel(GM_ADDR localDstSlot, GM_ADDR localSrc, uint32_t bytes, uint32_t peer)
{
    auto* remoteDst = reinterpret_cast<__gm__ float*>(
        aclshmem_ptr(localDstSlot, static_cast<int32_t>(peer)));
    auto* srcPtr = reinterpret_cast<__gm__ float*>(localSrc);
    const uint32_t elems = bytes / sizeof(float);
    LocalTensor<float> buf(TPosition::VECCALC, 0, elems);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer(srcPtr);
    dstGm.SetGlobalBuffer(remoteDst);
    dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(buf, srcGm, elems);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopy(dstGm, buf, elems);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
}

// Double-buffered (2x64 KiB ping-pong in UB [0..128K)) L2-hot MTE push across a head range [hBegin, hEnd).
__aicore__ inline void PutHeadsMtePingPong(
    GM_ADDR dstBase, GM_ADDR srcBase, uint32_t hBegin, uint32_t hEnd,
    uint32_t headStride, uint32_t worker, uint32_t workers, uint32_t lane, uint32_t peer)
{
    const uint32_t laneBytes = headStride / 2U;
    const uint32_t elems = laneBytes / sizeof(float);
    auto* remoteBase = reinterpret_cast<__gm__ float*>(aclshmem_ptr(dstBase, static_cast<int32_t>(peer)));
    auto* localBase = reinterpret_cast<__gm__ float*>(srcBase);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer(localBase);
    srcGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dstGm.SetGlobalBuffer(remoteBase);
    dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<float> buf0(TPosition::VECCALC, 0U, elems);
    LocalTensor<float> buf1(TPosition::VECCALC, 64U * 1024U, elems);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    uint32_t idx = 0U;
    for (uint32_t h = hBegin + worker; h < hEnd; h += workers, ++idx) {
        const uint64_t elemOff = (uint64_t{h} * headStride + uint64_t{lane} * laneBytes) / sizeof(float);
        if ((idx & 1U) == 0U) {
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(buf0, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(dstGm[elemOff], buf0, elems);
            SetFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(1);
            DataCopy(buf1, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(1);
            WaitFlag<HardEvent::MTE2_MTE3>(1);
            DataCopy(dstGm[elemOff], buf1, elems);
            SetFlag<HardEvent::MTE3_MTE2>(1);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    PipeBarrier<PIPE_MTE3>();
}

// Double-buffered (2x64 KiB ping-pong) MTE push of a contiguous byte range [byteStart, byteStart + totalBytes).
__aicore__ inline void PutRangeMtePingPong(
    GM_ADDR dstBase, GM_ADDR srcBase, uint64_t byteStart, uint64_t totalBytes,
    uint32_t worker, uint32_t workers, uint32_t lane, uint32_t peer)
{
    const uint32_t totalLanes = workers * 2U;
    const uint32_t myLane = worker * 2U + lane;
    if (totalBytes == 0ULL || myLane >= totalLanes) {
        return;
    }
    constexpr uint64_t kAlign = 256ULL;
    const uint64_t units = totalBytes / kAlign;
    const uint64_t uStart = (units * myLane) / totalLanes;
    const uint64_t uEnd = (units * (myLane + 1U)) / totalLanes;
    if (uEnd <= uStart) {
        return;
    }
    auto* remoteBase = reinterpret_cast<__gm__ float*>(aclshmem_ptr(dstBase, static_cast<int32_t>(peer)));
    auto* localBase = reinterpret_cast<__gm__ float*>(srcBase);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer(localBase);
    srcGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dstGm.SetGlobalBuffer(remoteBase);
    dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    uint64_t cur = byteStart + uStart * kAlign;
    uint64_t rem = (uEnd - uStart) * kAlign;
    uint32_t idx = 0U;
    while (rem > 0ULL) {
        const uint32_t chunk = rem > 65536ULL ? 65536U : static_cast<uint32_t>(rem);
        const uint32_t elems = chunk / sizeof(float);
        const uint64_t elemOff = cur / sizeof(float);
        if ((idx & 1U) == 0U) {
            LocalTensor<float> buf0(TPosition::VECCALC, 0U, elems);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(buf0, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(dstGm[elemOff], buf0, elems);
            SetFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            LocalTensor<float> buf1(TPosition::VECCALC, 64U * 1024U, elems);
            WaitFlag<HardEvent::MTE3_MTE2>(1);
            DataCopy(buf1, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(1);
            WaitFlag<HardEvent::MTE2_MTE3>(1);
            DataCopy(dstGm[elemOff], buf1, elems);
            SetFlag<HardEvent::MTE3_MTE2>(1);
        }
        cur += chunk;
        rem -= chunk;
        ++idx;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    PipeBarrier<PIPE_MTE3>();
}

// Pull a slice from a remote intra-node peer's symmetric HBM directly into local GM via MTE.
__aicore__ inline void GetSliceMteParallel(GM_ADDR localDst, GM_ADDR remoteSrcSlot, uint32_t bytes, uint32_t peer)
{
    auto* remoteSrc = reinterpret_cast<__gm__ float*>(
        aclshmem_ptr(remoteSrcSlot, static_cast<int32_t>(peer)));
    auto* dstPtr = reinterpret_cast<__gm__ float*>(localDst);
    const uint32_t elems = bytes / sizeof(float);
    LocalTensor<float> buf(TPosition::VECCALC, 0, elems);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer(remoteSrc);
    srcGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dstGm.SetGlobalBuffer(dstPtr);
    dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(buf, srcGm, elems);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopy(dstGm, buf, elems);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
}

// Double-buffered (2x64 KiB ping-pong) MTE pull of [byteStart, byteStart + totalBytes) from remoteSrcBase to localDstBase.
template<bool BypassDstL2 = true>
__aicore__ inline void GetRangeMtePingPong(
    GM_ADDR localDstBase, GM_ADDR remoteSrcBase, uint64_t byteStart, uint64_t totalBytes,
    uint32_t worker, uint32_t workers, uint32_t lane, uint32_t peer)
{
    const uint32_t totalLanes = workers * 2U;
    const uint32_t myLane = worker * 2U + lane;
    if (totalBytes == 0ULL || myLane >= totalLanes) {
        return;
    }
    constexpr uint64_t kAlign = 256ULL;
    const uint64_t units = totalBytes / kAlign;
    const uint64_t uStart = (units * myLane) / totalLanes;
    const uint64_t uEnd = (units * (myLane + 1U)) / totalLanes;
    if (uEnd <= uStart) {
        return;
    }
    auto* remoteSrc = reinterpret_cast<__gm__ float*>(aclshmem_ptr(remoteSrcBase, static_cast<int32_t>(peer)));
    auto* dstPtr = reinterpret_cast<__gm__ float*>(localDstBase);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer(remoteSrc);
    srcGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dstGm.SetGlobalBuffer(dstPtr);
    if constexpr (BypassDstL2) {
        dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    uint64_t cur = byteStart + uStart * kAlign;
    uint64_t rem = (uEnd - uStart) * kAlign;
    uint32_t idx = 0U;
    while (rem > 0ULL) {
        const uint32_t chunk = rem > 65536ULL ? 65536U : static_cast<uint32_t>(rem);
        const uint32_t elems = chunk / sizeof(float);
        const uint64_t elemOff = cur / sizeof(float);
        if ((idx & 1U) == 0U) {
            LocalTensor<float> buf0(TPosition::VECCALC, 0U, elems);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(buf0, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(dstGm[elemOff], buf0, elems);
            SetFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            LocalTensor<float> buf1(TPosition::VECCALC, 64U * 1024U, elems);
            WaitFlag<HardEvent::MTE3_MTE2>(1);
            DataCopy(buf1, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(1);
            WaitFlag<HardEvent::MTE2_MTE3>(1);
            DataCopy(dstGm[elemOff], buf1, elems);
            SetFlag<HardEvent::MTE3_MTE2>(1);
        }
        cur += chunk;
        rem -= chunk;
        ++idx;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    PipeBarrier<PIPE_MTE3>();
}

// Double-buffered (2x64 KiB ping-pong) MTE push of totalBytes from srcAddr to remote dstAddr
// WITHOUT trailing PipeBarrier<PIPE_MTE3>(), enabling shifted multi-peer push + single aggregated barrier.
template<bool BypassSrcL2 = false>
__aicore__ inline void PutSliceRangeMteNoBarrier(
    GM_ADDR dstAddr, GM_ADDR srcAddr, uint64_t totalBytes,
    uint32_t worker, uint32_t workers, uint32_t lane, uint32_t peer)
{
    const uint32_t totalLanes = workers * 2U;
    const uint32_t myLane = worker * 2U + lane;
    if (totalBytes == 0ULL || myLane >= totalLanes) {
        return;
    }
    constexpr uint64_t kAlign = 256ULL;
    const uint64_t units = totalBytes / kAlign;
    const uint64_t uStart = (units * myLane) / totalLanes;
    const uint64_t uEnd = (units * (myLane + 1U)) / totalLanes;
    if (uEnd <= uStart) {
        return;
    }
    auto* remoteBase = reinterpret_cast<__gm__ float*>(aclshmem_ptr(dstAddr, static_cast<int32_t>(peer)));
    auto* localBase = reinterpret_cast<__gm__ float*>(srcAddr);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer(localBase);
    if constexpr (BypassSrcL2) {
        srcGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    dstGm.SetGlobalBuffer(remoteBase);
    dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    uint64_t cur = uStart * kAlign;
    uint64_t rem = (uEnd - uStart) * kAlign;
    uint32_t idx = 0U;
    while (rem > 0ULL) {
        const uint32_t chunk = rem > 65536ULL ? 65536U : static_cast<uint32_t>(rem);
        const uint32_t elems = chunk / sizeof(float);
        const uint64_t elemOff = cur / sizeof(float);
        if ((idx & 1U) == 0U) {
            LocalTensor<float> buf0(TPosition::VECCALC, 0U, elems);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(buf0, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(dstGm[elemOff], buf0, elems);
            SetFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            LocalTensor<float> buf1(TPosition::VECCALC, 64U * 1024U, elems);
            WaitFlag<HardEvent::MTE3_MTE2>(1);
            DataCopy(buf1, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(1);
            WaitFlag<HardEvent::MTE2_MTE3>(1);
            DataCopy(dstGm[elemOff], buf1, elems);
            SetFlag<HardEvent::MTE3_MTE2>(1);
        }
        cur += chunk;
        rem -= chunk;
        ++idx;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
}

// 4-slot UB (4x32 KiB = 128 KiB) cross-peer pipelined MTE push across count peers.
// Eliminates per-peer MTE3_MTE2 stalls so all K-1 shifted peers overlap 4-deep in hardware!
__aicore__ inline void PutMultiPeerShiftMtePipelined(
    GM_ADDR* dstAddrs, GM_ADDR* srcAddrs, const uint64_t* byteLens,
    const uint32_t* peerPes, const uint8_t* bypassSrcFlags, uint32_t count,
    uint32_t worker, uint32_t workers, uint32_t lane)
{
    const uint32_t totalLanes = workers * 2U;
    const uint32_t myLane = worker * 2U + lane;
    if (count == 0U || myLane >= totalLanes) {
        return;
    }
    constexpr uint64_t kAlign = 256ULL;
    constexpr uint64_t kSlotBytes = 32768ULL;
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    SetFlag<HardEvent::MTE3_MTE2>(2);
    SetFlag<HardEvent::MTE3_MTE2>(3);
    // P1-1B: Partition AIV lanes across active peers so all K-1 / Radix-4 UB links are
    // driven concurrently with larger contiguous bursts instead of 64-lane 1-peer bursts.
    uint32_t idx = 0U;
    const bool splitPeers = (count >= 2U) && (totalLanes >= count);
    const uint32_t pBeg = splitPeers ? (myLane % count) : 0U;
    const uint32_t pEnd = splitPeers ? (pBeg + 1U) : count;
    const uint32_t peerLane = splitPeers ? (myLane / count) : myLane;
    const uint32_t peerLanes = splitPeers ? ((totalLanes - pBeg + count - 1U) / count) : totalLanes;
    for (uint32_t pIdx = pBeg; pIdx < pEnd; ++pIdx) {
        const uint64_t totalBytes = byteLens[pIdx];
        if (totalBytes == 0ULL) {
            continue;
        }
        const uint64_t units = totalBytes / kAlign;
        const uint64_t uStart = (units * peerLane) / peerLanes;
        const uint64_t uEnd = (units * (peerLane + 1U)) / peerLanes;
        if (uEnd <= uStart) {
            continue;
        }
        auto* remoteBase = reinterpret_cast<__gm__ float*>(
            aclshmem_ptr(dstAddrs[pIdx], static_cast<int32_t>(peerPes[pIdx])));
        auto* localBase = reinterpret_cast<__gm__ float*>(srcAddrs[pIdx]);
        GlobalTensor<float> srcGm, dstGm;
        srcGm.SetGlobalBuffer(localBase);
        if (bypassSrcFlags[pIdx] != 0U) {
            srcGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        dstGm.SetGlobalBuffer(remoteBase);
        dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        uint64_t cur = uStart * kAlign;
        uint64_t rem = (uEnd - uStart) * kAlign;
        while (rem > 0ULL) {
            const uint32_t chunk = rem > kSlotBytes ? static_cast<uint32_t>(kSlotBytes) : static_cast<uint32_t>(rem);
            const uint32_t elems = chunk / sizeof(float);
            const uint64_t elemOff = cur / sizeof(float);
            const uint32_t slot = idx & 3U;
            LocalTensor<float> buf(TPosition::VECCALC, slot * static_cast<uint32_t>(kSlotBytes), elems);
            if (slot == 0U) {
                WaitFlag<HardEvent::MTE3_MTE2>(0);
                DataCopy(buf, srcGm[elemOff], elems);
                SetFlag<HardEvent::MTE2_MTE3>(0);
                WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopy(dstGm[elemOff], buf, elems);
                SetFlag<HardEvent::MTE3_MTE2>(0);
            } else if (slot == 1U) {
                WaitFlag<HardEvent::MTE3_MTE2>(1);
                DataCopy(buf, srcGm[elemOff], elems);
                SetFlag<HardEvent::MTE2_MTE3>(1);
                WaitFlag<HardEvent::MTE2_MTE3>(1);
                DataCopy(dstGm[elemOff], buf, elems);
                SetFlag<HardEvent::MTE3_MTE2>(1);
            } else if (slot == 2U) {
                WaitFlag<HardEvent::MTE3_MTE2>(2);
                DataCopy(buf, srcGm[elemOff], elems);
                SetFlag<HardEvent::MTE2_MTE3>(2);
                WaitFlag<HardEvent::MTE2_MTE3>(2);
                DataCopy(dstGm[elemOff], buf, elems);
                SetFlag<HardEvent::MTE3_MTE2>(2);
            } else {
                WaitFlag<HardEvent::MTE3_MTE2>(3);
                DataCopy(buf, srcGm[elemOff], elems);
                SetFlag<HardEvent::MTE2_MTE3>(3);
                WaitFlag<HardEvent::MTE2_MTE3>(3);
                DataCopy(dstGm[elemOff], buf, elems);
                SetFlag<HardEvent::MTE3_MTE2>(3);
            }
            cur += chunk;
            rem -= chunk;
            ++idx;
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    WaitFlag<HardEvent::MTE3_MTE2>(2);
    WaitFlag<HardEvent::MTE3_MTE2>(3);
    PipeBarrier<PIPE_MTE3>();
}

// L1-Opt 2: Read-once 4-slot UB pipelined MTE broadcast to count (2..4) peers sharing identical srcAddr.
// Eliminates count-x redundant local HBM reads and drives full 64-lane contiguous bursts with peer rotation.
__aicore__ inline void PutBroadcastMtePipelined(
    GM_ADDR const* dstAddrs, GM_ADDR srcAddr, uint64_t totalBytes,
    const uint32_t* peerPes, uint32_t count, bool bypassSrc,
    uint32_t worker, uint32_t workers, uint32_t lane)
{
    const uint32_t totalLanes = workers * 2U;
    const uint32_t myLane = worker * 2U + lane;
    if (count == 0U || count > 4U || totalBytes == 0ULL || myLane >= totalLanes) {
        return;
    }
    constexpr uint64_t kAlign = 256ULL;
    constexpr uint64_t kSlotBytes = 32768ULL;
    const uint64_t units = totalBytes / kAlign;
    const uint64_t uStart = (units * myLane) / totalLanes;
    const uint64_t uEnd = (units * (myLane + 1U)) / totalLanes;
    if (uEnd <= uStart) {
        return;
    }
    __gm__ float* remotePtrs[4];
    for (uint32_t p = 0U; p < count; ++p) {
        remotePtrs[p] = reinterpret_cast<__gm__ float*>(
            aclshmem_ptr(dstAddrs[p], static_cast<int32_t>(peerPes[p])));
    }
    GlobalTensor<float> srcGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(srcAddr));
    if (bypassSrc) {
        srcGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    SetFlag<HardEvent::MTE3_MTE2>(2);
    SetFlag<HardEvent::MTE3_MTE2>(3);
    const uint32_t laneRot = myLane % count;
    uint64_t cur = uStart * kAlign;
    uint64_t rem = (uEnd - uStart) * kAlign;
    uint32_t idx = 0U;
    while (rem > 0ULL) {
        const uint32_t chunk = rem > kSlotBytes ? static_cast<uint32_t>(kSlotBytes) : static_cast<uint32_t>(rem);
        const uint32_t elems = chunk / sizeof(float);
        const uint64_t elemOff = cur / sizeof(float);
        const uint32_t slot = idx & 3U;
        LocalTensor<float> buf(TPosition::VECCALC, slot * static_cast<uint32_t>(kSlotBytes), elems);
        if (slot == 0U) {
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(buf, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
        } else if (slot == 1U) {
            WaitFlag<HardEvent::MTE3_MTE2>(1);
            DataCopy(buf, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(1);
            WaitFlag<HardEvent::MTE2_MTE3>(1);
        } else if (slot == 2U) {
            WaitFlag<HardEvent::MTE3_MTE2>(2);
            DataCopy(buf, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(2);
            WaitFlag<HardEvent::MTE2_MTE3>(2);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(3);
            DataCopy(buf, srcGm[elemOff], elems);
            SetFlag<HardEvent::MTE2_MTE3>(3);
            WaitFlag<HardEvent::MTE2_MTE3>(3);
        }
        for (uint32_t p = 0U; p < count; ++p) {
            const uint32_t pi = (p + laneRot) % count;
            GlobalTensor<float> dstGm;
            dstGm.SetGlobalBuffer(remotePtrs[pi]);
            dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(dstGm[elemOff], buf, elems);
        }
        if (slot == 0U) {
            SetFlag<HardEvent::MTE3_MTE2>(0);
        } else if (slot == 1U) {
            SetFlag<HardEvent::MTE3_MTE2>(1);
        } else if (slot == 2U) {
            SetFlag<HardEvent::MTE3_MTE2>(2);
        } else {
            SetFlag<HardEvent::MTE3_MTE2>(3);
        }
        cur += chunk;
        rem -= chunk;
        ++idx;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    WaitFlag<HardEvent::MTE3_MTE2>(2);
    WaitFlag<HardEvent::MTE3_MTE2>(3);
    PipeBarrier<PIPE_MTE3>();
}

// L1-Opt 2: Batched MTE signal publish to count distinct (dstAddr, peerPe) targets with one MTE3_S drain.
__aicore__ inline void PublishMtePeersBatch(
    GM_ADDR const* dstAddrs, const uint32_t* peerPes, uint32_t count,
    uint32_t value, uint32_t payloadPresent)
{
    if (count == 0U) {
        return;
    }
    LocalTensor<uint32_t> line(TPosition::VECCALC, 0, kLine / sizeof(uint32_t));
    Duplicate(line, uint32_t{0}, kLine / sizeof(uint32_t));
    PipeBarrier<PIPE_ALL>();
    line.SetValue(0, value);
    line.SetValue(1, payloadPresent);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0U; i < count; ++i) {
        GlobalTensor<uint32_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
            aclshmem_ptr(dstAddrs[i], static_cast<int32_t>(peerPes[i]))));
        remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(remote, line, kLine / sizeof(uint32_t));
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

// 1-Hop shifted batched MTE signal publish to dst=(localRank+step)%K, ready[rdyOffset + compactPeer(localRank, dst)].
__aicore__ inline void PublishMultiPeerShiftMte(
    GM_ADDR readyBase, GM_ADDR staging, uint32_t value, uint32_t payloadKind,
    __gm__ const int64_t* rankToPe, uint32_t nodeBase, uint32_t localRank, uint32_t K, uint32_t rdyOffset)
{
    bool allMte = true;
    for (uint32_t step = 1U; step < K; ++step) {
        const uint32_t dst = (localRank + step) % K;
        if (!IsMtePeer(static_cast<uint32_t>(rankToPe[nodeBase + dst]))) {
            allMte = false;
            break;
        }
    }
    if (allMte) {
        LocalTensor<uint32_t> line(TPosition::VECCALC, 0, kLine / sizeof(uint32_t));
        Duplicate(line, uint32_t{0}, kLine / sizeof(uint32_t));
        PipeBarrier<PIPE_ALL>();
        line.SetValue(0, value);
        line.SetValue(1, payloadKind);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t step = 1U; step < K; ++step) {
            const uint32_t dst = (localRank + step) % K;
            const uint32_t peer = static_cast<uint32_t>(rankToPe[nodeBase + dst]);
            const uint32_t rdyIdx = rdyOffset + ((localRank < dst) ? localRank : (localRank - 1U));
            GlobalTensor<uint32_t> remote;
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
                aclshmem_ptr(readyBase + uint64_t{rdyIdx} * kLine, static_cast<int32_t>(peer))));
            remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(remote, line, kLine / sizeof(uint32_t));
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        return;
    }
    for (uint32_t step = 1U; step < K; ++step) {
        const uint32_t dst = (localRank + step) % K;
        const uint32_t peer = static_cast<uint32_t>(rankToPe[nodeBase + dst]);
        const uint32_t rdyIdx = rdyOffset + ((localRank < dst) ? localRank : (localRank - 1U));
        Publish(readyBase + uint64_t{rdyIdx} * kLine, staging, value, peer, payloadKind);
    }
}

// Batched intra-node MTE signal publish to peers[0..count-1] with one single MTE3_S drain.
__aicore__ inline void PublishMteBatch(
    GM_ADDR dst, GM_ADDR staging, uint32_t value, uint32_t payloadPresent,
    __gm__ const int64_t* rankToPe, uint32_t nodeBase, uint32_t count)
{
    bool allMte = true;
    for (uint32_t l = 0U; l < count; ++l) {
        if (!IsMtePeer(static_cast<uint32_t>(rankToPe[nodeBase + l]))) {
            allMte = false;
            break;
        }
    }
    if (allMte) {
        LocalTensor<uint32_t> line(TPosition::VECCALC, 0, kLine / sizeof(uint32_t));
        Duplicate(line, uint32_t{0}, kLine / sizeof(uint32_t));
        PipeBarrier<PIPE_ALL>();
        line.SetValue(0, value);
        line.SetValue(1, payloadPresent);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t l = 0U; l < count; ++l) {
            const uint32_t peer = static_cast<uint32_t>(rankToPe[nodeBase + l]);
            GlobalTensor<uint32_t> remote;
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
                aclshmem_ptr(dst, static_cast<int32_t>(peer))));
            remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(remote, line, kLine / sizeof(uint32_t));
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        return;
    }
    for (uint32_t l = 0U; l < count; ++l) {
        Publish(dst, staging, value, static_cast<uint32_t>(rankToPe[nodeBase + l]), payloadPresent);
    }
}

// Push a slice already resident in UB [ubOff, ubOff + bytes) directly to a remote MTE peer
// without any local GM round-trip!
__aicore__ inline void PutUbSliceMteDirect(GM_ADDR localDstSlot, uint32_t ubOff, uint32_t bytes, uint32_t peer)
{
    auto* remoteDst = reinterpret_cast<__gm__ float*>(
        aclshmem_ptr(localDstSlot, static_cast<int32_t>(peer)));
    const uint32_t elems = bytes / sizeof(float);
    LocalTensor<float> buf(TPosition::VECCALC, ubOff, elems);
    GlobalTensor<float> dstGm;
    dstGm.SetGlobalBuffer(remoteDst);
    dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(dstGm, buf, elems);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

// Copy a slice from local GM to remote peer HBM via MTE using UB at ubOff (disjoint from live kHUb at UB 0).
__aicore__ inline void PutSliceMteAtUb(GM_ADDR localDstSlot, GM_ADDR localSrc, uint32_t ubOff,
                                       uint32_t bytes, uint32_t peer)
{
    auto* remoteDst = reinterpret_cast<__gm__ float*>(
        aclshmem_ptr(localDstSlot, static_cast<int32_t>(peer)));
    const uint32_t elems = bytes / sizeof(float);
    LocalTensor<float> buf(TPosition::VECCALC, ubOff, elems);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(localSrc));
    srcGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dstGm.SetGlobalBuffer(remoteDst);
    dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(buf, srcGm, elems);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopy(dstGm, buf, elems);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

// Publish a 32B ready/credit signal over MTE using UB at ubOff (disjoint from live data at UB 0).
__aicore__ inline void PublishMteAtUb(GM_ADDR dst, uint32_t value, uint32_t peer,
                                      uint32_t payloadPresent, uint32_t ubOff)
{
    LocalTensor<uint32_t> line(TPosition::VECCALC, ubOff, kLine / sizeof(uint32_t));
    GlobalTensor<uint32_t> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
        aclshmem_ptr(dst, static_cast<int32_t>(peer))));
    remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    Duplicate(line, uint32_t{0}, kLine / sizeof(uint32_t));
    PipeBarrier<PIPE_ALL>();
    line.SetValue(0, value);
    line.SetValue(1, payloadPresent);
    PipeBarrier<PIPE_ALL>();
    DataCopy(remote, line, kLine / sizeof(uint32_t));
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

// Multi-QP parallel UDMA transfer: assigns 1 AIV lane per hardware QP (lock-free, zero UB).
// Uses UdmaLaneId so (controlWorker, 0) permanently owns qp_idx=0 (matching Publish).
// Caller must ensure GM source is globally visible before calling and SyncAll<true>() after.
__aicore__ inline void PutRangeUdmaParallel(
    GM_ADDR dst, GM_ADDR src, uint64_t totalBytes, uint32_t peer,
    uint32_t worker, uint32_t lane, uint32_t workers, uint32_t controlWorker, bool compute, bool sendOk)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    const uint32_t totalLanes = workers * 2U;
    const uint32_t myLane = UdmaLaneId(worker, lane, controlWorker);
    uint32_t activeQps = UdmaQpCount(totalLanes);
    constexpr uint64_t kMinSlice = 4096ULL;
    const uint64_t maxUsefulQps = (totalBytes + kMinSlice - 1ULL) / kMinSlice;
    if (maxUsefulQps < activeQps) {
        activeQps = maxUsefulQps > 0ULL ? static_cast<uint32_t>(maxUsefulQps) : 1U;
    }
    if ((compute || worker == controlWorker) && sendOk && totalBytes > 0ULL && myLane < activeQps) {
        constexpr uint64_t kAlign = 64ULL;
        const uint64_t units = totalBytes / kAlign;
        const uint64_t remTail = totalBytes - units * kAlign;
        const uint64_t uStart = (units * myLane) / activeQps;
        const uint64_t uEnd = (units * (myLane + 1U)) / activeQps;
        const uint64_t sliceOff = uStart * kAlign;
        const uint64_t sliceLen =
            (uEnd - uStart) * kAlign + (myLane + 1U == activeQps ? remTail : 0ULL);
        if (sliceLen > 0ULL) {
            UdmaQpPutAndQuiet(dst + sliceOff, src + sliceOff, static_cast<uint32_t>(sliceLen), peer, myLane);
        }
    }
#else
    (void)dst; (void)src; (void)totalBytes; (void)peer;
    (void)worker; (void)lane; (void)workers; (void)controlWorker; (void)compute; (void)sendOk;
#endif
}

// L1-Opt 4: Multi-peer Multi-QP UDMA batch send + single SyncAll + batched Publish.
// Submits all count peers' per-QP WQEs non-blocking in parallel, quiets all peers,
// drains with ONE SyncAll<true>() (replacing 2*count SyncAlls), then publishes signals.
// All AIVs must enter uniformly with identical count (count <= 4).
__aicore__ inline void PutBatchUdmaParallelAndPublish(
    GM_ADDR const* dstAddrs, GM_ADDR srcAddr, uint64_t totalBytes,
    const uint32_t* peerPes, GM_ADDR const* rdyAddrs, GM_ADDR stagingAddr,
    uint32_t count, uint32_t epoch, uint32_t payloadKind,
    uint32_t worker, uint32_t lane, uint32_t workers, uint32_t controlWorker,
    bool compute, bool sendOk, bool healthy)
{
    if (count == 0U) {
        return;
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    const uint32_t totalLanes = workers * 2U;
    const uint32_t myLane = UdmaLaneId(worker, lane, controlWorker);
    uint32_t activeQps = UdmaQpCount(totalLanes);
    constexpr uint64_t kMinSlice = 4096ULL;
    const uint64_t maxUsefulQps = (totalBytes + kMinSlice - 1ULL) / kMinSlice;
    if (maxUsefulQps < activeQps) {
        activeQps = maxUsefulQps > 0ULL ? static_cast<uint32_t>(maxUsefulQps) : 1U;
    }
    if ((compute || worker == controlWorker) && sendOk && totalBytes > 0ULL && myLane < activeQps) {
        constexpr uint64_t kAlign = 64ULL;
        const uint64_t units = totalBytes / kAlign;
        const uint64_t remTail = totalBytes - units * kAlign;
        const uint64_t uStart = (units * myLane) / activeQps;
        const uint64_t uEnd = (units * (myLane + 1U)) / activeQps;
        const uint64_t sliceOff = uStart * kAlign;
        const uint64_t sliceLen =
            (uEnd - uStart) * kAlign + (myLane + 1U == activeQps ? remTail : 0ULL);
        if (sliceLen > 0ULL) {
            for (uint32_t q = 0U; q < count; ++q) {
                UdmaQpPutNbi(dstAddrs[q] + sliceOff, srcAddr + sliceOff,
                             static_cast<uint32_t>(sliceLen), peerPes[q], myLane);
            }
            for (uint32_t q = 0U; q < count; ++q) {
                UdmaQpQuiet(peerPes[q], myLane);
            }
        }
    }
    SyncAll<true>();
    if (worker == controlWorker && lane == 0 && healthy && sendOk) {
        Mark(stagingAddr, epoch, payloadKind);
        for (uint32_t q = 0U; q < count; ++q) {
            UdmaQpPutNbi(rdyAddrs[q], stagingAddr, kLine, peerPes[q], 0U);
        }
        for (uint32_t q = 0U; q < count; ++q) {
            UdmaQpQuiet(peerPes[q], 0U);
        }
    }
#else
    (void)dstAddrs; (void)srcAddr; (void)totalBytes; (void)peerPes; (void)rdyAddrs; (void)stagingAddr;
    (void)epoch; (void)payloadKind; (void)worker; (void)lane; (void)workers; (void)controlWorker;
    (void)compute; (void)sendOk; (void)healthy;
    SyncAll<true>();
#endif
}

// Collective non-MTE send + ready signal publish. All AIVs must enter uniformly.
// Guarantees strict data-before-flag ordering via per-QP CQE quiet + SyncAll before Publish.
__aicore__ inline void PutRangeNonMteAndPublish(
    GM_ADDR dst, GM_ADDR src, uint64_t totalBytes, uint32_t peer,
    GM_ADDR readyAddr, GM_ADDR stagingAddr, uint32_t epoch, uint32_t payloadKind,
    uint32_t worker, uint32_t lane, uint32_t workers, uint32_t controlWorker,
    bool compute, bool sendOk, bool healthy)
{
    if (IsUdmaPeer(peer)) {
        const uint32_t activeQps = UdmaQpCount(workers * 2U);
        if (totalBytes > 0ULL && activeQps == 1U) {
            if (worker == controlWorker && lane == 0 && healthy && sendOk) {
                UdmaQpPutSignalNbi(dst, src, static_cast<uint32_t>(totalBytes),
                                   readyAddr, epoch, payloadKind, peer, 0U);
                UdmaQpQuiet(peer, 0U);
            }
            SyncAll<true>();
            return;
        }
        if (totalBytes > 0ULL) {
            PutRangeUdmaParallel(dst, src, totalBytes, peer, worker, lane, workers, controlWorker, compute, sendOk);
            SyncAll<true>();
        }
        if (worker == controlWorker && lane == 0 && healthy && sendOk) {
            Publish(readyAddr, stagingAddr, epoch, peer, payloadKind, 0U);
        }
        SyncAll<true>();
    } else {
        if (worker == controlWorker && lane == 0 && healthy && sendOk) {
            if (totalBytes > 0ULL) {
                PutBytes(dst, src, static_cast<uint32_t>(totalBytes), peer, 0U);
            }
            Publish(readyAddr, stagingAddr, epoch, peer, payloadKind, 0U);
        }
        SyncAll<true>();
    }
}

__aicore__ inline void PutRangeNonMteAndPublishAsync(
    GM_ADDR dst, GM_ADDR src, uint64_t totalBytes, uint32_t peer,
    GM_ADDR readyAddr, GM_ADDR stagingAddr, uint32_t epoch, uint32_t payloadKind,
    uint32_t worker, uint32_t lane, uint32_t workers, uint32_t controlWorker,
    bool compute, bool sendOk, bool healthy, bool& pendingUdmaQuiet, uint32_t& pendingUdmaPeer)
{
    if (IsUdmaPeer(peer) && totalBytes > 0ULL && UdmaQpCount(workers * 2U) == 1U) {
        if (worker == controlWorker && lane == 0 && healthy && sendOk) {
            UdmaQpPutSignalNbi(dst, src, static_cast<uint32_t>(totalBytes),
                               readyAddr, epoch, payloadKind, peer, 0U);
            pendingUdmaQuiet = true;
            pendingUdmaPeer = peer;
        }
        return;
    }
    PutRangeNonMteAndPublish(
        dst, src, totalBytes, peer, readyAddr, stagingAddr, epoch, payloadKind,
        worker, lane, workers, controlWorker, compute, sendOk, healthy);
}
#endif

} // namespace KcpShmem
