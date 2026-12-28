// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
#include "flash_kda_cp_fwd_tiling.h"

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#define KCP_V2_DEVICE_QUAL __aicore__ __attribute__((always_inline))
#else
#define KCP_V2_DEVICE_QUAL
#endif

namespace KcpShmem {

// Authoritative 23-Key [0..22] V1 <-> V2 routing table (Host + Device single source of truth):
//   - Cache3ZoneOrRing (19 keys): 0..11, 13, 14, 16, 17, 19, 20, 22 (TwoWave math==0)
//   - Sum64Em           (4 keys): 12, 15, 18, 21 (E||M BlockSummary64 on KcpCache32)
//   - None             (invalid): kernelId >= 23
enum class V2RouteKind : uint8_t {
    None = 0,
    Cache3ZoneOrRing = 1,
    Sum64Em = 2,
};

constexpr V2RouteKind V2RouteForKey(uint32_t kernelId)
{
    if (kernelId >= 23U) {
        return V2RouteKind::None;
    }
    if (kernelId == 12U || kernelId == 15U || kernelId == 18U || kernelId == 21U) {
        return V2RouteKind::Sum64Em;
    }
    return V2RouteKind::Cache3ZoneOrRing;
}

constexpr bool V2KeyAllowed(uint32_t kernelId)
{
    return V2RouteForKey(kernelId) == V2RouteKind::Cache3ZoneOrRing;
}

constexpr bool V2KeyUsesSum64Em(uint32_t kernelId)
{
    return V2RouteForKey(kernelId) == V2RouteKind::Sum64Em;
}

// Automatic saved-state MR (TRAIN_SAVED / INFER_H) uses kSavedMrAutoMb (2,560 MiB) unless
// overridden by an explicit user max_cache_mb budget; RECOMPUTE shares kFullMrMb (5,120 MiB)
// with INFER. Mirrors `saved_state_mr` / `saved = full or intermediate` in fla_npu/cp/session.py.
constexpr bool IsSavedStateMrPolicy(SavePolicy save)
{
    return (save == SavePolicy::TRAIN_SAVED) || (save == SavePolicy::INFER_H);
}

// Host-side key eligibility for Clean-Sheet V2 3-Zone / Rank0Ring.
constexpr bool V2HostEligibleFor3Zone(
    ScheduleFamily family, SavePolicy save, uint32_t math, bool legacyTwo)
{
    const uint32_t id = SelectKernelId(family, save, math);
    if (!V2KeyAllowed(id)) {
        return false;
    }
    // Key 22 (COMM_FALLBACK) hosts runtime save/math; restrict its V2 fast path strictly
    // to CP32 TwoWave MR INFER with StaticMath<0> (math == 0).
    if (family == ScheduleFamily::COMM_FALLBACK) {
        return legacyTwo && (save == SavePolicy::INFER) && (math == 0U);
    }
    return true;
}

// Device compile-time eligibility for Clean-Sheet V2 3-Zone / Rank0Ring.
template <typename Save, typename Schedule>
constexpr bool V2CompileTimeStaticInfer()
{
    return Schedule::hierarchical ||
        ((Schedule::multiRoot || Schedule::flat) && !Save::writeChunkState);
}

// Device compile-time PrepTile key mapping (0..11 static, flexKey for FlexMath, 0 for Key 22).
template <typename Policy, typename Schedule>
constexpr uint32_t V2PrepKeyForTraits(uint32_t flexKey)
{
    return Schedule::hierarchical ? 0U : (Policy::isStatic ? Policy::kMathId : flexKey);
}

// Rank 0 HBM reclamation: when Rank0 L2 Ring covers every head cleanly with no TailSplit/Stream,
// Rank 0 never touches PrepareCache and shrinks workspace to r0Bytes (~75 MiB vs ~2.33 GiB at 32K).
constexpr bool V2CanReclaimRank0PrepCache(
    uint32_t segments, bool hasTailSplit, bool stream, uint32_t heads, uint32_t r0WaveHeads)
{
    return (segments == 1U) && !hasTailSplit && !stream &&
        (r0WaveHeads != 0U) && ((heads % r0WaveHeads) == 0U);
}

// Shared P0-1 guard (Host + Device): Rank 0 Cache3Zone is restricted strictly to MR
// so FLAT Fast wavePipelinedR0 never mixes V1 ForwardZeroTailTail with V2 PrepareTailSummaries.
KCP_V2_DEVICE_QUAL constexpr bool V2AllowCache3ZoneForRank(bool isMultiRoot, bool hasIncomingPreRanks)
{
    return isMultiRoot || hasIncomingPreRanks;
}

// Shared Rank0 L2 Ring head-alignment guard (Host + Device).
KCP_V2_DEVICE_QUAL constexpr bool V2WaveHeadsFitRank0Ring(uint32_t waveHeads, uint32_t workers)
{
    return (workers != 0U) && (waveHeads * 2U > workers) && ((waveHeads % workers) == 0U);
}

// Non-power-of-2 +17 pair stride to eliminate multi-core 16 MiB L2 set-associativity aliasing.
KCP_V2_DEVICE_QUAL constexpr uint32_t V2CacheHeadStridePairs(uint32_t totalPairs)
{
    return (totalPairs >= 16U && (totalPairs & 7U) == 0U) ? (totalPairs + 17U) : totalPairs;
}

#if !defined(__DAV_C310_CUBE__) && !defined(__DAV_C310_VEC__)
// Host-side Rank0Ring & Cache3Zone predicates (allowRank0 is mandatory; no silent `= true` default).
constexpr bool V2CanUseRank0Ring(
    bool v2Common, uint32_t preNumRanks, uint32_t postNumRanks,
    bool stream, bool usePrepareCache, bool isMultiRoot, uint32_t r0WaveHeads, uint32_t workers)
{
    return v2Common && (preNumRanks == 0U) && (postNumRanks > 0U) &&
        !stream && (!usePrepareCache || isMultiRoot) &&
        V2WaveHeadsFitRank0Ring(r0WaveHeads, workers);
}

constexpr bool V2CanUseCache3Zone(
    bool v2Common, bool usePrepareCache, bool v2TryR0Ring,
    uint32_t preNumRanks, uint32_t postNumRanks, bool stream,
    uint32_t heads, uint32_t workers, uint32_t tokens, bool allowRank0)
{
    (void)tokens;
    return v2Common && usePrepareCache && !v2TryR0Ring &&
        V2AllowCache3ZoneForRank(allowRank0, preNumRanks > 0U) &&
        !(stream && postNumRanks > 0U) &&
        (heads * 2U > workers);
}
#endif

// Device-side runtime predicates sharing the exact same P0-1 & Rank0Ring guards.
KCP_V2_DEVICE_QUAL constexpr bool V2DeviceAllowCache3Zone(
    uint32_t wavePlan, uint32_t segments, uint32_t prepareCacheChunks,
    bool isMultiRoot, bool hasIncomingPreRanks)
{
    return ((wavePlan & kFlagV2Cache3Zone) != 0U) && (segments == 1U) &&
        (prepareCacheChunks != 0U) &&
        V2AllowCache3ZoneForRank(isMultiRoot, hasIncomingPreRanks);
}

KCP_V2_DEVICE_QUAL constexpr bool V2DeviceAllowRank0Ring(
    uint32_t wavePlan, uint32_t segments, bool isFirstSourceRank,
    uint32_t waveHeads, uint32_t workers)
{
    return ((wavePlan & kFlagV2Rank0Ring) != 0U) && (segments == 1U) &&
        isFirstSourceRank && V2WaveHeadsFitRank0Ring(waveHeads, workers);
}

// Compile-time lock proving Host 23-Key table == Device KeyTraits<Id> eligibility for all Id in [0..22].
namespace detail {
template <uint32_t Id>
constexpr bool CheckV2KeyParity()
{
    using T = KeyTraits<Id>;
    constexpr bool dev3Zone = V2CompileTimeStaticInfer<typename T::Save, typename T::Schedule>();
    constexpr bool tbl3Zone = (V2RouteForKey(Id) == V2RouteKind::Cache3ZoneOrRing);
    constexpr bool devSum64 = !T::isCommFallback && T::Save::writeChunkState;
    constexpr bool tblSum64 = (V2RouteForKey(Id) == V2RouteKind::Sum64Em);
    return (dev3Zone == tbl3Zone) && (devSum64 == tblSum64);
}
template <uint32_t... Ids>
constexpr bool CheckAllV2KeyParity()
{
    return (CheckV2KeyParity<Ids>() && ...);
}
static_assert(CheckAllV2KeyParity<
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22>(),
    "Host V2RouteForKey table and Device KeyTraits<Id> V2 eligibility diverged!");
} // namespace detail

} // namespace KcpShmem

#undef KCP_V2_DEVICE_QUAL
