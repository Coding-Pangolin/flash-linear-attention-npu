// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <algorithm>
#include <cstdint>

namespace KcpShmem {
constexpr uint64_t kTailScratchPerWorkerBytes = 448ULL << 10;
constexpr uint32_t kFullMrMb = 768;
constexpr uint32_t kAutoCacheMb = 2560;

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
constexpr CacheBudget ResolveCacheBudget(uint32_t mb, bool savedMr)
{
    if (!mb) return {uint64_t{kAutoCacheMb} << 20, true};
    return {uint64_t{savedMr ? std::min(mb, kFullMrMb) : mb} << 20, false};
}

// Partial caches are safe only for wave schedules with enough ready slots.
constexpr uint32_t ScanCacheHeads(uint32_t heads, uint32_t workers, uint32_t fit, bool hierWave, bool stream)
{
    if (fit >= heads) return heads;
    if ((hierWave || stream) && fit >= 2 * workers) return 2 * workers;
    return stream && fit >= workers ? workers : 0;
}
} // namespace KcpShmem
