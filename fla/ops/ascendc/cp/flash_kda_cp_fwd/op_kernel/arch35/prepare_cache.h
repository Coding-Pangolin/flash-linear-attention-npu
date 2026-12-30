// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include <cstdint>

namespace KcpCache32 {
constexpr uint32_t kRows = 32;
constexpr uint32_t kDim = 128;
constexpr uint32_t kOffW = 0;                                         // [32, 128] BF16 ND  (8192 B)
constexpr uint32_t kOffU = kOffW + kRows * kDim * 2;                  // [32, 128] BF16 ND  (8192 B)
constexpr uint32_t kOffKbar = kOffU + kRows * kDim * 2;               // [32, 128] BF16 NZ  (8192 B)
constexpr uint32_t kOffQbar = kOffKbar + kRows * kDim * 2;            // [32, 128] BF16 NZ  (8192 B)
constexpr uint32_t kOffAqk = kOffQbar + kRows * kDim * 2;             // [32, 32]  BF16 NZ  (2048 B)
constexpr uint32_t kOffDecay = kOffAqk + kRows * kRows * 2;           // [128]     FP32     (512 B)
constexpr uint32_t kChunkBytes = kOffDecay + kDim * 4;                // 35328 B (512-B aligned)
constexpr uint32_t kPairB10Bytes = kRows * kRows * 2;                  // [32, 32]  BF16 ND (2048 B)
constexpr uint64_t kTailSummaryBytes = 2ULL * 128ULL * 128ULL * 4ULL;  // 128 KiB per sub-slice
constexpr uint64_t kTailStateBytes = 128ULL * 128ULL * 4ULL;           // 64 KiB per sub-slice

static_assert(kChunkBytes == 35328U);
static_assert(kChunkBytes % 512U == 0U);

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__
#endif
inline uint32_t TailSplitGroup(uint32_t heads, uint32_t workers, uint32_t chunks)
{
    if (workers == 0U || heads == 0U) {
        return 1U;
    }
    const uint32_t tailHeads = heads % workers;
    if (tailHeads == 0U) {
        return 1U;
    }
    const uint32_t p = workers / tailHeads;
    if (p < 2U || chunks < p * 4U) {
        return 1U;
    }
    return p;
}

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__
#endif
inline void TailSplitChunkRange(uint32_t chunks, uint32_t p, uint32_t subId,
                                uint32_t& chunkBegin, uint32_t& chunkEnd)
{
    // Align internal split points to 4-chunk (128-token) quads so PrepareCacheOnly (pairs),
    // BlockSummary128 (quads), and KcpCachedForward share identical sub-range boundaries.
    const uint32_t quads = chunks / 4U;
    const uint32_t qBegin = (quads * subId) / p;
    const uint32_t qEnd = (quads * (subId + 1U)) / p;
    chunkBegin = qBegin * 4U;
    chunkEnd = (subId + 1U == p) ? chunks : (qEnd * 4U);
}

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__
#endif
inline bool CanDualStreamSameHead(uint32_t chunks, uint32_t fullChunks)
{
    if (chunks < 8U) {
        return false;
    }
    uint32_t c0 = 0U, c1 = 0U;
    TailSplitChunkRange(chunks, 2U, 0U, c0, c1);
    return fullChunks >= 2U * c1;
}

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__
#endif
inline uint64_t PairB10Bytes(uint32_t heads, uint32_t maxChunksPerHead)
{
    return static_cast<uint64_t>(heads) * (maxChunksPerHead / 2U) * kPairB10Bytes;
}

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__
#endif
constexpr uint64_t kSummaryScratchBytes = 256ULL * 1024ULL;          // 256 KiB per worker (mirrors kPrefixWorker)

inline uint64_t TailScratchBytes(uint32_t workers)
{
    return static_cast<uint64_t>(workers) * (kTailSummaryBytes + kTailStateBytes + kSummaryScratchBytes);
}

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__ inline uint32_t CacheHeadSlot(uint32_t head, uint32_t cacheHeads)
{
    return (cacheHeads != 0U && head >= cacheHeads) ? (head % cacheHeads) : head;
}

__aicore__ inline GM_ADDR ChunkBase(GM_ADDR cacheBase, uint32_t head, uint32_t maxChunksPerHead, uint32_t chunk)
{
    return cacheBase + (static_cast<uint64_t>(head) * maxChunksPerHead + chunk) * kChunkBytes;
}

__aicore__ inline GM_ADDR PairB10Addr(GM_ADDR cacheBase, uint32_t cacheHeads, uint32_t maxChunksPerHead,
                                      uint32_t head, uint32_t pairIdx)
{
    const uint64_t base = static_cast<uint64_t>(cacheHeads) * maxChunksPerHead * kChunkBytes;
    const uint64_t pairsPerHead = maxChunksPerHead / 2U;
    const uint32_t slotHead = CacheHeadSlot(head, cacheHeads);
    return cacheBase + base + (static_cast<uint64_t>(slotHead) * pairsPerHead + pairIdx) * kPairB10Bytes;
}

__aicore__ inline GM_ADDR TailSubSummaryAddr(GM_ADDR cacheBase, uint32_t cacheHeads, uint32_t maxChunksPerHead,
                                             uint32_t slotIdx)
{
    const uint64_t base = static_cast<uint64_t>(cacheHeads) * maxChunksPerHead * kChunkBytes +
                          PairB10Bytes(cacheHeads, maxChunksPerHead);
    return cacheBase + base + static_cast<uint64_t>(slotIdx) * kTailSummaryBytes;
}

__aicore__ inline GM_ADDR TailSubInitStateAddr(GM_ADDR cacheBase, uint32_t cacheHeads, uint32_t maxChunksPerHead,
                                               uint32_t workers, uint32_t slotIdx)
{
    const uint64_t base = static_cast<uint64_t>(cacheHeads) * maxChunksPerHead * kChunkBytes +
                          PairB10Bytes(cacheHeads, maxChunksPerHead) +
                          static_cast<uint64_t>(workers) * kTailSummaryBytes;
    return cacheBase + base + static_cast<uint64_t>(slotIdx) * kTailStateBytes;
}

__aicore__ inline GM_ADDR SummaryScratchAddr(GM_ADDR cacheBase, uint32_t cacheHeads, uint32_t maxChunksPerHead,
                                             uint32_t workers, uint32_t workerIdx)
{
    const uint64_t base = static_cast<uint64_t>(cacheHeads) * maxChunksPerHead * kChunkBytes +
                          PairB10Bytes(cacheHeads, maxChunksPerHead) +
                          static_cast<uint64_t>(workers) * (kTailSummaryBytes + kTailStateBytes);
    return cacheBase + base + static_cast<uint64_t>(workerIdx) * kSummaryScratchBytes;
}
#endif
} // namespace KcpCache32
