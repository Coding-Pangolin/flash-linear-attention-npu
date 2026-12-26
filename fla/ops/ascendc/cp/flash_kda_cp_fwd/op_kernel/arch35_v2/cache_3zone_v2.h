// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Clean-Sheet V2.1 3-Zone Contiguous Block64 Cache Layout (70.5 KiB / Pair64)
#pragma once

#include <cstdint>
#include "../v2_routing_policy.h"
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "kernel_operator.h"
#endif

namespace KcpV2 {

// Fundamental KDA V2.1 geometry constants (locked BT=32, Pair64=64, D=128)
constexpr uint32_t kChunkRows = 32U;
constexpr uint32_t kHalfChunkRows = 16U;
constexpr uint32_t kPairRows = 64U;
constexpr uint32_t kDim = 128U;
constexpr uint32_t kWidth = 256U;
constexpr uint32_t kRank0RingMaxPairs     = 16U;

// Non-power-of-2 per-head pair stride to eliminate 28-core L2 set-associativity conflicts
// (e.g. 512 pairs x 32 KiB = 16 MiB = 2^24 maps all 28 cores into the same L2 sets!).
// +17 pairs (544 KiB/head > 512 KiB S=16 Super-Tile) lifts AIC L2 Hit from 85.0% -> 99.96% (S=16) / 99.04% (S=32).
#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__
#endif
constexpr uint32_t CacheHeadStridePairsV2(uint32_t totalPairs)
{
    return KcpShmem::V2CacheHeadStridePairs(totalPairs);
}

// ============================================================================
// 3-Zone Contiguous Block64 Cache Layout (Exact 70.5 KiB = 72,192 B / Pair64)
// ============================================================================
// Partitioned by Consumer x Cacheability (V2.1 Locked Spec Section 2.2):
//
// 1. Zone H-Cube (Hot-L2, Write-Allocate, 32.0 KiB / Pair64):
//    [0  .. 8K):  W_0     [32, 128] BF16 ND  (Cube Fixpipe exclusive)
//    [8  .. 16K): W_1'    [32, 128] BF16 ND  (Cube Fixpipe exclusive)
//    [16 .. 24K): Kbar_0' [32, 128] BF16 NZ  (AIV0 contiguous 8K)
//    [24 .. 32K): Kbar_1  [32, 128] BF16 NZ  (AIV1 contiguous 8K)
//
// 2. Zone H-AIV (Hot-L2, Write-Allocate, 16.5 KiB / Pair64):
//    Sub-area U_64 (16.0 KiB / Pair64):
//      [0 .. 8K):  U_0    [32, 128] BF16 ND  (Cube Fixpipe exclusive)
//      [8 .. 16K): U_1'   [32, 128] BF16 ND  (Cube Fixpipe exclusive)
//    Sub-area d_pack (0.5 KiB / Pair64, packed contiguously across pairs so
//      an 8-Pair Super-Tile reads all 8 x 512 B = 4 KiB in a single DMA):
//      [pair * 512 .. +512): d_64 [128] FP32 (AIV0 exclusive)
//
// 3. Zone C-Fwd (Cold, CACHE_MODE_DISABLE; L2-WA in Rank 0 sliding window,
//                22.0 KiB / Pair64):
//    [0  .. 8K):  Qbar_0  [32, 128] BF16 NZ  (AIV0 contiguous 8K)
//    [8  .. 16K): Qbar_1' [32, 128] BF16 NZ  (AIV1 contiguous 8K)
//    [16 .. 18K): A_qk0   [32, 32]  BF16 NZ  (AIV0 contiguous 2K)
//    [18 .. 20K): B_10    [32, 32]  BF16 NZ  (Cube Fixpipe exclusive 2K)
//    [20 .. 22K): A_qk1   [32, 32]  BF16 NZ  (AIV1 contiguous 2K)
// ============================================================================

constexpr uint32_t kMat32x128Bf16Bytes = kChunkRows * kDim * 2U;        // 8,192 B
constexpr uint32_t kMat32x32Bf16Bytes  = kChunkRows * kChunkRows * 2U;  // 2,048 B
constexpr uint32_t kDecay128Fp32Bytes  = kDim * 4U;                     //   512 B

// Zone H-Cube offsets within a Pair64 slot
constexpr uint32_t kHCubeOffW0       = 0U;
constexpr uint32_t kHCubeOffW1       = kHCubeOffW0 + kMat32x128Bf16Bytes;       //  8,192 B
constexpr uint32_t kHCubeOffKbar0    = kHCubeOffW1 + kMat32x128Bf16Bytes;       // 16,384 B
constexpr uint32_t kHCubeOffKbar1    = kHCubeOffKbar0 + kMat32x128Bf16Bytes;    // 24,576 B
constexpr uint32_t kHCubePairBytes   = kHCubeOffKbar1 + kMat32x128Bf16Bytes;    // 32,768 B (32.0 KiB)

// Zone H-AIV offsets
constexpr uint32_t kHAivOffU0        = 0U;
constexpr uint32_t kHAivOffU1        = kHAivOffU0 + kMat32x128Bf16Bytes;        //  8,192 B
constexpr uint32_t kHAivUPairBytes   = kHAivOffU1 + kMat32x128Bf16Bytes;        // 16,384 B (16.0 KiB)
constexpr uint32_t kHAivDPairBytes   = kDecay128Fp32Bytes;                      //    512 B ( 0.5 KiB)
constexpr uint32_t kHAivPairBytes    = kHAivUPairBytes + kHAivDPairBytes;       // 16,896 B (16.5 KiB)

// Zone C-Fwd offsets within a Pair64 slot
constexpr uint32_t kCFwdOffQbar0     = 0U;
constexpr uint32_t kCFwdOffQbar1     = kCFwdOffQbar0 + kMat32x128Bf16Bytes;     //  8,192 B
constexpr uint32_t kCFwdOffAqk0      = kCFwdOffQbar1 + kMat32x128Bf16Bytes;     // 16,384 B
constexpr uint32_t kCFwdOffB10       = kCFwdOffAqk0 + kMat32x32Bf16Bytes;       // 18,432 B
constexpr uint32_t kCFwdOffAqk1      = kCFwdOffB10 + kMat32x32Bf16Bytes;        // 20,480 B
constexpr uint32_t kCFwdPairBytes    = kCFwdOffAqk1 + kMat32x32Bf16Bytes;       // 22,528 B (22.0 KiB)

constexpr uint32_t kTotalPairBytes   = kHCubePairBytes + kHAivPairBytes + kCFwdPairBytes; // 72,192 B (70.5 KiB)

static_assert(kHCubePairBytes == 32768U, "Zone H-Cube must be 32.0 KiB/Pair64");
static_assert(kHAivPairBytes  == 16896U, "Zone H-AIV must be 16.5 KiB/Pair64");
static_assert(kCFwdPairBytes  == 22528U, "Zone C-Fwd must be 22.0 KiB/Pair64");
static_assert(kTotalPairBytes == 72192U, "Total 3-Zone layout must be exactly 70.5 KiB/Pair64");
static_assert(kHCubePairBytes % 512U == 0U);
static_assert(kHAivUPairBytes % 512U == 0U);
static_assert(kHAivDPairBytes % 512U == 0U);
static_assert(kCFwdPairBytes  % 512U == 0U);

// Per-core cross-lane decay exchange scratch for PrepTile:
// 2 ping-pong slots x 2 pairs/batch x 2 lanes x 512 B = 4 KiB / core.
constexpr uint32_t kPrepCoreScratchBytes = 2U * 2U * 2U * kDecay128Fp32Bytes; // 4,096 B
static_assert(kPrepCoreScratchBytes == 4096U);

// Phase 1 State / Affine Summary & Per-Core L2 Scratch Geometry
constexpr uint32_t kStateBytes           = kDim * kDim * sizeof(float);       //  65,536 B ( 64 KiB: [128, 128] FP32)
constexpr uint32_t kSummaryBytes         = kDim * kWidth * sizeof(float);     // 131,072 B (128 KiB: [128, 256] FP32 = [E | M])
// Per-core Sum128 E||M & Rank0Ring KV-transpose L2-resident scratch (528 KiB / core,
// +16 KiB non-power-of-2 anti-conflict stride; aliased by FwdTile 128 KiB scratch).
constexpr uint32_t kSumCoreSaOff         = 0U;
constexpr uint32_t kSumCoreScratchBytes  = 4U * kSummaryBytes + 16U * 1024U;  // 528 KiB / core
// FwdTile per-core L2-resident state spill for Rank0 L2 Ring:
//   [0 .. 64 KiB):   H_A (2 lanes x 32 KiB FP32 NZ)
//   [64 .. 128 KiB): H_B (2 lanes x 32 KiB FP32 NZ)
constexpr uint32_t kFwdCoreHaOff         = 0U;
constexpr uint32_t kFwdCoreHbOff         = kStateBytes;                       //  64 KiB
constexpr uint32_t kFwdCoreScratchBytes  = 2U * kStateBytes;                  // 128 KiB / core

static_assert(kStateBytes == 65536U);
static_assert(kSummaryBytes == 131072U);
static_assert(kSumCoreScratchBytes == 540672U);
static_assert(kFwdCoreScratchBytes == 131072U);

// ============================================================================
// Intra-Core 3-Way Fence (AIC + AIV0 + AIV1 within same MIX core, ZERO SyncAll)
// Obeys Wave 59 Law #2: Cube waits on PIPE_MTE1 (F0), sets on PIPE_FIX (F1);
// AIV sets on PIPE_MTE3 (F0), waits on PIPE_V (F1). Guarantees all prior
// Cube FIX and AIV MTE3 L2/GM writes are visible to subsequent Cube/AIV MTE2.
// ============================================================================
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__ inline __attribute__((always_inline)) void IntraCoreFenceV2()
{
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C310_CUBE__)
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(0U);
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(16U);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(1U);
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(17U);
    AscendC::PipeBarrier<PIPE_ALL>();
#elif defined(__DAV_C310_VEC__)
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(0U);
    AscendC::CrossCoreWaitFlag<4, PIPE_V>(1U);
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}
#endif

struct Cache3ZoneLayout {
    uint32_t heads;
    uint32_t maxPairsPerHead;

    // Global zone byte offsets from cacheBase (512-B aligned).
    // Zone H-Cube: [0 .. heads * maxPairsPerHead * 32 KiB)
    // Zone H-AIV U: contiguous after Zone H-Cube
    // Zone H-AIV d_pack: contiguous after U (per-head [maxPairsPerHead][128] FP32)
    // Zone C-Fwd: contiguous after d_pack
#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    __aicore__
#endif
    inline uint64_t ZoneHCubeBytes() const
    {
        return static_cast<uint64_t>(heads) * maxPairsPerHead * kHCubePairBytes;
    }

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    __aicore__
#endif
    inline uint64_t ZoneHAivUBytes() const
    {
        return static_cast<uint64_t>(heads) * maxPairsPerHead * kHAivUPairBytes;
    }

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    __aicore__
#endif
    inline uint64_t ZoneHAivDBytes() const
    {
        return static_cast<uint64_t>(heads) * maxPairsPerHead * kHAivDPairBytes;
    }

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    __aicore__
#endif
    inline uint64_t ZoneCFwdBytes() const
    {
        return static_cast<uint64_t>(heads) * maxPairsPerHead * kCFwdPairBytes;
    }

#if defined(__CCE_KT_TEST__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    __aicore__
#endif
    inline uint64_t TotalBytes() const
    {
        return ZoneHCubeBytes() + ZoneHAivUBytes() + ZoneHAivDBytes() + ZoneCFwdBytes();
    }

};

} // namespace KcpV2
