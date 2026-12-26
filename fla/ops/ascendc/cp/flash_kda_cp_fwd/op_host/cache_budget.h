// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <algorithm>
#include <cstdint>

namespace KcpShmem {
constexpr uint64_t kTailScratchPerWorkerBytes = 448ULL << 10;
constexpr uint32_t kFullMrMb = 5120U;
constexpr uint32_t kSavedMrMb = 768;
constexpr uint32_t kAutoCacheMb = 5120U;

constexpr uint64_t PrepareBytesPerHead(uint32_t chunks)
{
    return uint64_t{chunks} * 35328 + uint64_t{chunks / 2} * 2048;
}

struct CacheBudget {
    uint64_t limit;
    bool automatic;

    uint32_t fitHeads(uint64_t fixed, uint64_t perHead, uint32_t heads, uint32_t workers, bool mr) const
    {
        if (fixed > limit || !perHead) return 0;
        const auto fit = std::min<uint64_t>(heads, (limit - fixed) / perHead);
        if (automatic && mr && fixed + heads * perHead > (uint64_t{kFullMrMb} << 20)) {
            return std::min<uint32_t>(workers, fit);
        }
        return static_cast<uint32_t>(fit);
    }
};

// WirePlan validates explicit limits. Only code zero enables automatic sizing.
// kSavedMrMb (768 MiB) caps strictly saved-state MR (TRAIN_SAVED / INFER_H); RECOMPUTE shares 5,120 MiB with INFER.
constexpr CacheBudget ResolveCacheBudget(uint32_t mb, bool savedStateMr)
{
    if (!mb) return {uint64_t{kAutoCacheMb} << 20, true};
    return {uint64_t{savedStateMr ? std::min(mb, kSavedMrMb) : mb} << 20, false};
}

// Partial caches are safe only for wave schedules with enough ready slots.
constexpr uint32_t ScanCacheHeads(uint32_t heads, uint32_t workers, uint32_t fit, bool hierWave, bool stream)
{
    if (fit >= heads) return heads;
    if ((hierWave || stream) && fit >= 2 * workers) return 2 * workers;
    return stream && fit >= workers ? workers : 0;
}

// Clean-Sheet V2.1 3-Zone Cache (70.5 KiB/Pair64 + non-pow2 +17 stride) & Rank0 L2 Ring (S=16) budgets.
constexpr uint64_t kV2PairBytes = 72192ULL; // 32.0 KiB H-Cube + 16.5 KiB H-AIV + 22.0 KiB C-Fwd
// Per-worker V2.1 Cache3Zone scratch: 128K tailSubSum + 64K tailInit + 128K halfSubSum + 64K halfInit + 528K sumScratch(aliased by 128K fwdScratch) + 4K prep + 4K args
constexpr uint64_t kV2WorkerScratchBytes = 920ULL << 10;
constexpr uint32_t kV2Rank0RingPairs = 16U;
// Per-worker Rank0 L2 Ring scratch without TailSplit: 128K fwdScratch + 4K prep + 4K args = 136 KiB
constexpr uint64_t kV2Rank0RingTailScratchBytes = 728ULL << 10;
constexpr uint64_t kV2Rank0RingLightScratchBytes = 136ULL << 10;

constexpr uint32_t V2CacheHeadStridePairs(uint32_t totalPairs)
{
    return (totalPairs >= 16U && (totalPairs & 7U) == 0U) ? (totalPairs + 17U) : totalPairs;
}

constexpr uint64_t V2PrepareCacheBytes(uint32_t cacheHeads, uint32_t maxChunksPerHead)
{
    const uint32_t totalPairs = (maxChunksPerHead + 1U) / 2U;
    const uint32_t maxPairs = V2CacheHeadStridePairs(totalPairs);
    return uint64_t{cacheHeads} * uint64_t{maxPairs} * kV2PairBytes;
}

constexpr uint64_t V2Cache3ZoneWorkspaceBytes(uint32_t cacheHeads, uint32_t maxChunksPerHead, uint32_t workers)
{
    return V2PrepareCacheBytes(cacheHeads, maxChunksPerHead) + uint64_t{workers} * kV2WorkerScratchBytes;
}

constexpr uint64_t V2Rank0RingWorkspaceBytes(uint32_t heads, uint32_t workers)
{
    const uint64_t ringCache = uint64_t{workers} * (2ULL * kV2Rank0RingPairs) * kV2PairBytes;
    const bool hasTailHeads = (workers != 0U) && ((heads % workers) != 0U);
    const uint64_t scratch = uint64_t{workers} * (hasTailHeads ? kV2Rank0RingTailScratchBytes : kV2Rank0RingLightScratchBytes);
    return ringCache + scratch;
}

constexpr bool V2StridesSupported(const uint64_t strides[5][3], uint32_t gateFlags)
{
    for (uint32_t i = 0U; i < 5U; ++i) {
        const uint64_t width = (i == 4U) ? 1ULL : 128ULL;
        const uint64_t elemBytes = ((i == 3U && (gateFlags & 1U) != 0U) || (i == 4U && (gateFlags & 2U) != 0U)) ? 4ULL : 2ULL;
        const uint64_t tokStride = strides[i][1];
        const uint64_t dimStride = strides[i][2];
        if (dimStride != 1ULL || tokStride < width) return false;
        if ((tokStride - width) > (0xFFFFFFFFULL / elemBytes)) return false;
    }
    return true;
}

constexpr bool V2KeyAllowed(uint32_t kernelId)
{
    // Wave 70: Full-fleet 19-Key Clean-Sheet V2.2-B5 (Keys 0..11, 13, 14, 16, 17, 19, 20, 22[math==0])
    //   + 4-Key E||M BlockSummary64 (Keys 12, 15, 18, 21) = 23/23 full fleet.
    return (kernelId <= 11U) || (kernelId == 13U) || (kernelId == 14U) ||
        (kernelId == 16U) || (kernelId == 17U) || (kernelId == 19U) ||
        (kernelId == 20U) || (kernelId == 22U);
}

constexpr bool V2CanUseRank0Ring(bool v2Common, uint32_t preNumRanks, uint32_t postNumRanks,
    bool stream, bool usePrepareCache, bool mr, uint32_t r0WaveHeads, uint32_t workers)
{
    return v2Common && (preNumRanks == 0U) && (postNumRanks > 0U) &&
        !stream && (!usePrepareCache || mr) && (workers != 0U) &&
        (r0WaveHeads * 2U > workers) && ((r0WaveHeads % workers) == 0U);
}

constexpr bool V2CanUseCache3Zone(bool v2Common, bool usePrepareCache, bool v2TryR0Ring,
    uint32_t preNumRanks, uint32_t postNumRanks, bool stream,
    uint32_t heads, uint32_t workers, uint32_t tokens, bool allowRank0 = true)
{
    (void)tokens;
    return v2Common && usePrepareCache && !v2TryR0Ring &&
        (preNumRanks > 0U || allowRank0) &&
        !(stream && postNumRanks > 0U) &&
        (heads * 2U > workers);
}
} // namespace KcpShmem
