// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "flash_kda_cp_fwd_tiling.h"
#include "forward_exchange.h"
#if defined(__DAV_C310_VEC__) || defined(__DAV_C220_VEC__)
#include "slot_transport.h"
#endif

namespace KcpShmem {

// Dedicated intra-block AIV->AIC cross-core flag drained strictly before RunFamily<T>.
constexpr uint32_t kSwitchPrologueReady = 15U;

#if defined(__DAV_C310_VEC__) || defined(__DAV_C220_VEC__)
// Read word 0 of a GM control line bypassing L2/D-cache (consistent with slot_transport.h).
__aicore__ inline uint32_t ReadControlWord0(GM_ADDR addr)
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
    return value;
}

// Hensgen-Finkel-Manber O(log2 P) Dissemination Barrier over slot_transport.h.
// Transport-agnostic: MTE, UDMA (QP=0 + UdmaFlushQpCtx), RoCE, SDMA, A3.
// Never clears barrier slots; uses monotonic gen with WaitMonotonic (>=) and
// in-band kError propagation (<5 us abort across all P ranks).
__aicore__ inline bool RunDisseminationBarrier(
    const GatherForward& p, GM_ADDR barrierBase, uint32_t gen, bool localOk)
{
    const uint32_t P = p.ranks;
    const uint32_t L = p.window.barrierRounds;
    GM_ADDR staging = p.arena + p.window.staging;
    bool ok = localOk;
    for (uint32_t r = 0U; r < L; ++r) {
        const uint32_t step = 1U << r;
        const uint32_t dstRank = (p.rank + step) % P;
        const uint32_t dstPe = static_cast<uint32_t>(p.rankToPe[dstRank]);
        GM_ADDR slotAddr = barrierBase + uint64_t{r} * kBarrierStride;
        Publish(slotAddr, staging, ok ? gen : kError, dstPe, 1U, 0U);
        if (ok) {
            if (!WaitMonotonic(slotAddr, gen, 1U, false)) {
                ok = false;
            }
        }
    }
    return ok;
}

// Local control-plane reset (CACHE_MODE_DISABLE).
// Preserves window.completed, window.barrierA, and window.barrierB!
__aicore__ inline void ResetLocalControlPlane(const GatherForward& p)
{
    const uint32_t readyLines = static_cast<uint32_t>((p.window.free - p.window.ready) / kLine);
    for (uint32_t i = 0U; i < readyLines; ++i) {
        Mark(p.arena + p.window.ready + uint64_t{i} * kLine, 0U, 0U);
    }
    for (uint32_t i = 0U; i < p.window.signals; ++i) {
        Mark(p.arena + p.window.free + uint64_t{i} * kLine, 1U, 0U);
    }
    Mark(p.arena + p.window.staging, 0U, 0U);
    Mark(p.arena + p.window.staging + kLine, 0U, 0U);
    Mark(p.arena + p.window.received, 0U, 0U);
    Mark(p.arena + p.window.sent, 0U, 0U);
    PipeBarrier<PIPE_ALL>();
}

// Cold noinline error propagator used when local validation fails on a switch epoch.
static __aicore__ __attribute__((noinline)) void PropagateSwitchResetError(const GatherForward& p)
{
    if (p.window.barrierRounds > 0U && p.ranks > 1U) {
        (void)RunDisseminationBarrier(p, p.arena + p.window.barrierA, p.epoch, false);
    }
}
#endif

// Marked noinline so ZERO register pressure leaks into RunFamily<T> / 24 TilingKeys (0-spill).
// Must be entered uniformly by ALL AIC and AIV cores when (p.wavePlan & kFlagSwitchReset) != 0.
// Returns true iff switch succeeded cleanly; on false, both AIC and AIV exit in lockstep.
static __aicore__ __attribute__((noinline)) bool RunSwitchResetPrologue(const GatherForward& p)
{
#if defined(__DAV_C310_VEC__) || defined(__DAV_C220_VEC__)
    const uint32_t worker = GetBlockIdx() / GetSubBlockNum();
    const uint32_t lane = GetSubBlockIdx();
    const bool compute = worker < p.workers;
    const uint32_t syncWorker = (p.controlWorker < p.workers) ? p.controlWorker : 0U;
    GM_ADDR latchAddr = p.arena + p.window.switchLatch;

    if (worker == syncWorker && lane == 0U) {
        const uint32_t prevCompleted = ReadControlWord0(p.arena + p.window.completed);
        bool ok = (prevCompleted == p.epoch - 1U) &&
                  !IsErrorMarked(p.arena + p.window.received) &&
                  !IsErrorMarked(p.arena + p.window.sent);

        ok = RunDisseminationBarrier(p, p.arena + p.window.barrierA, p.epoch, ok);
        if (ok) {
            ResetLocalControlPlane(p);
        }
        ok = RunDisseminationBarrier(p, p.arena + p.window.barrierB, p.epoch, ok);

        if (!ok) {
            Mark(p.arena + p.window.sent, kError, 0U);
            Mark(p.arena + p.window.received, kError, 0U);
            Mark(p.arena + p.window.completed, kError, 0U);
        }
        Mark(latchAddr, ok ? p.epoch : 0U, 0U);
    }

    SyncAll<true>();
    const bool resetOk = (ReadControlWord0(latchAddr) == p.epoch);
    if (compute) {
        CrossCoreSetFlag<4, PIPE_MTE3>(kSwitchPrologueReady);
    }
    return resetOk;
#elif defined(__DAV_C310_CUBE__) || defined(__DAV_C220_CUBE__)
    const uint32_t worker = GetBlockIdx();
    if (worker >= p.workers) {
        // Out-of-bounds AIC participates in no work and matches AIV !compute return.
        return true;
    }
    CrossCoreWaitFlag<4, PIPE_MTE2>(kSwitchPrologueReady);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kSwitchPrologueReady + 16U);
    PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<uint32_t> latch;
    latch.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p.arena + p.window.switchLatch));
    AscendC::DataCacheCleanAndInvalid<
        uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(latch);
    return latch.GetValue(0U) == p.epoch;
#else
    (void)p;
    return true;
#endif
}

} // namespace KcpShmem
