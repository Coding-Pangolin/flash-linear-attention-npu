// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Clean-Sheet V2.1 Contract #3: 3-Zone Block64 Contiguous-Read DualStream FwdTile
//   - Reuses V1 246.0 / 248 KiB DualStream AIV UB + 352 / 512 KiB Cube L1 + 256 / 256 KiB L0C
//   - Strictly 4+4 Hardware Mode-4 Flags (F0..F3 Stream A, F4..F7 Stream B), Wave 59 Law #2 compliant
//   - Consumes 3-Zone Block64 Cache directly:
//       * Zone H-Cube: W_64 in 1 single 16K ND->NZ DMA + contiguous 16K Kbar_64 NZ
//       * Zone H-AIV:  U_64 8K/lane contiguous + d_pack 256B/lane
//       * Zone C-Fwd:  Qbar_64 contiguous 16K NZ + [Aqk0 | B10 | Aqk1] contiguous 6K all-NZ
//   - Supports:
//       * Template <bool kBypassCacheReadL2>: true for Mid HBM read, false for Rank0 L2 Ring!
//       * Resumable Super-Tile execution (L2 state spill) for Rank0 Zero-HBM-Cache L2 Ring
//       * RECOMPUTE (saves h0 [H, 128, 128] FP32 ND guarded on pairBegin == 0), O + S_final
//       * Non-64-aligned tails (T=65, 8224, arbitrary validRows) & layout-agnostic output strides
#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "cache_3zone_v2.h"

namespace KcpV2 {

// ============================================================================
// FwdTile V2.1 Strict Byte-Budget Tables (verified by static_assert)
// ============================================================================
struct FwdUbMap {
    static constexpr uint32_t kKiB = 1024U;
    static constexpr uint32_t kLaneRows = kDim / 2U;                         // 64

    static constexpr uint32_t kDsHUbB           = 0U;                        //  32 KiB ([64, 128] FP32 NZ)
    static constexpr uint32_t kDsHUbA           = 32U * kKiB;                //  32 KiB ([64, 128] FP32 NZ)
    static constexpr uint32_t kDsDhUbA          = 64U * kKiB;                //  32 KiB ([64, 128] FP32 NZ)
    static constexpr uint32_t kDsDhUbB          = 96U * kKiB;                //  32 KiB ([64, 128] FP32 NZ)
    static constexpr uint32_t kDsWhUbA          = 128U * kKiB;               //  16 KiB ([32, 128] FP32 ND)
    static constexpr uint32_t kDsWhUbB          = 144U * kKiB;               //  16 KiB ([32, 128] FP32 ND)
    static constexpr uint32_t kDsHPackUbA       = 160U * kKiB;               //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kDsZPackUbA       = 176U * kKiB;               //   9 KiB ([33, 128] BF16 NZ padded)
    static constexpr uint32_t kDsPrefetchBaseUb = 185U * kKiB;               //  36 KiB (4 banks x 9 KiB)
    static constexpr uint32_t kDsPrefetchStride = 9U * kKiB;
    static constexpr uint32_t kPrefOffU         = 0U;                        //   8 KiB ([32, 128] BF16 ND)
    static constexpr uint32_t kPrefOffD         = 8U * kKiB;                 // 256 B   ([64] FP32)
    static constexpr uint32_t kDsHPackUbB       = 221U * kKiB;               //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kDsZPackUbB       = 237U * kKiB;               //   9 KiB ([33, 128] BF16 NZ padded)
    static constexpr uint32_t kEnd              = 246U * kKiB;               // 246.0 / 248 KiB

    static_assert(kDsPrefetchBaseUb + 4U * kDsPrefetchStride == kDsHPackUbB);
    static_assert(kPrefOffD + kLaneRows * sizeof(float) <= kDsPrefetchStride);
    static_assert(kEnd == 246U * 1024U, "FwdTile DualStream UB must be 246.0 KiB");
    static_assert(kEnd <= 248U * 1024U, "FwdTile UB exceeds 248 KiB limit");
};

// V-ColSplit Single-Head FwdTile Maps (H_L [128,64] || H_R [128,64], shared W/Q/K/Aqk):
//   - [0..32K) contiguous H = [H_L (16K) | H_R (16K)] FP32 NZ (exact layout match for H0/Final/Spill!)
//   - [32..64K) contiguous DH = [DH_L (16K) | DH_R (16K)] FP32 NZ (doubles as 32K ND scratch outside loop)
struct FwdVColUbMap {
    static constexpr uint32_t kKiB              = 1024U;
    static constexpr uint32_t kLaneRows         = kDim / 2U;        // 64
    static constexpr uint32_t kHalfV            = kDim / 2U;        // 64
    static constexpr uint32_t kVcHUbL           = 0U;               // 16 KiB ([4, 64, 16] FP32 NZ)
    static constexpr uint32_t kVcHUbR           = 16U * kKiB;       // 16 KiB ([4, 64, 16] FP32 NZ)
    static constexpr uint32_t kVcDhUbL          = 32U * kKiB;       // 16 KiB ([4, 64, 16] FP32 NZ)
    static constexpr uint32_t kVcDhUbR          = 48U * kKiB;       // 16 KiB ([4, 64, 16] FP32 NZ)
    static constexpr uint32_t kVcWhUbL          = 64U * kKiB;       //  8 KiB ([32, 64] FP32 ND)
    static constexpr uint32_t kVcWhUbR          = 72U * kKiB;       //  8 KiB ([32, 64] FP32 ND)
    static constexpr uint32_t kVcHPackUbL       = 80U * kKiB;       //  8 KiB ([4, 64, 16] BF16 NZ)
    static constexpr uint32_t kVcHPackUbR       = 88U * kKiB;       //  8 KiB ([4, 64, 16] BF16 NZ)
    static constexpr uint32_t kVcZPackUbL       = 96U * kKiB;       //  5 KiB ([4, 33, 16] BF16 NZ = 4224B)
    static constexpr uint32_t kVcZPackUbR       = 101U * kKiB;      //  5 KiB ([4, 33, 16] BF16 NZ = 4224B)
    static constexpr uint32_t kVcZTmpUb         = 106U * kKiB;      //  5 KiB ([32, 64] BF16 ND + 256B pad)
    static constexpr uint32_t kVcPrefetchBaseUb = 112U * kKiB;      // 18 KiB (2 banks x 9 KiB)
    static constexpr uint32_t kVcPrefetchStride = 9U * kKiB;
    static constexpr uint32_t kPrefOffUL        = 0U;               //  4 KiB ([32, 64] BF16 ND)
    static constexpr uint32_t kPrefOffUR        = 4U * kKiB;        //  4 KiB ([32, 64] BF16 ND)
    static constexpr uint32_t kPrefOffD         = 8U * kKiB;        // 256 B  ([64] FP32)
    static constexpr uint32_t kEnd              = 130U * kKiB;      // 130 / 248 KiB!

    static_assert(kVcHUbR == kVcHUbL + 16U * 1024U);
    static_assert(kVcDhUbR == kVcDhUbL + 16U * 1024U);
    static_assert(kVcPrefetchBaseUb + 2U * kVcPrefetchStride == kEnd);
    static_assert(kEnd <= 248U * 1024U, "FwdTile V-ColSplit UB exceeds 248 KiB limit");
};

struct FwdVColL1Map {
    static constexpr uint32_t kKiB    = 1024U;
    static constexpr uint32_t kVcHL1L = 0U;         // 16 KiB ([4, 128, 16] BF16 NZ)
    static constexpr uint32_t kVcHL1R = 16U * kKiB; // 16 KiB ([4, 128, 16] BF16 NZ)
    static constexpr uint32_t kVcZL1L = 32U * kKiB; //  8 KiB ([4, 64, 16] BF16 NZ)
    static constexpr uint32_t kVcZL1R = 40U * kKiB; //  8 KiB ([4, 64, 16] BF16 NZ)
    // Reuses FwdL1Map::kDsBankBaseL1 (96 KiB) banks 0 & 1 (128 KiB) -> total 224 / 512 KiB!
    static_assert(kVcZL1R + 8U * kKiB <= 96U * kKiB);
};

struct FwdVColL0CMap {
    static constexpr uint32_t kKiB = 1024U;
    static constexpr uint32_t kWhL = 0U;            // 16 KiB ([64, 64] FP32)
    static constexpr uint32_t kOL  = 16U * kKiB;    // 16 KiB ([64, 64] FP32)
    static constexpr uint32_t kDhL = 32U * kKiB;    // 32 KiB ([128, 64] FP32)
    static constexpr uint32_t kWhR = 64U * kKiB;    // 16 KiB ([64, 64] FP32)
    static constexpr uint32_t kOR  = 80U * kKiB;    // 16 KiB ([64, 64] FP32)
    static constexpr uint32_t kDhR = 96U * kKiB;    // 32 KiB ([128, 64] FP32)
    static_assert(kDhR + 32U * kKiB <= 256U * kKiB);
};

struct FwdL1Map {
    static constexpr uint32_t kKiB = 1024U;
    static constexpr uint32_t kDsHL1A       = 0U;                            //  32 KiB ([128, 128] BF16 NZ)
    static constexpr uint32_t kDsHL1B       = 32U * kKiB;                    //  32 KiB ([128, 128] BF16 NZ)
    static constexpr uint32_t kDsZL1A       = 64U * kKiB;                    //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kDsZL1B       = 80U * kKiB;                    //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kDsBankBaseL1 = 96U * kKiB;                    // 256 KiB (4 banks x 64 KiB)
    static constexpr uint32_t kBankStrideL1 = 64U * kKiB;
    static constexpr uint32_t kOffW64       = 0U;                            //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kOffQbar64    = 16U * kKiB;                    //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kOffKbar64    = 32U * kKiB;                    //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kOffAqk64     = 48U * kKiB;                    //   8 KiB ([64, 64]  BF16 NZ)
    static constexpr uint32_t kEnd          = kDsBankBaseL1 + 4U * kBankStrideL1; // 352 KiB / 512 KiB

    static_assert(kOffAqk64 + 8U * kKiB <= kBankStrideL1);
    static_assert(kEnd == 352U * 1024U, "FwdTile L1 must be 352 KiB");
    static_assert(kEnd <= 512U * 1024U, "FwdTile L1 exceeds 512 KiB limit");
};

struct FwdL0Map {
    static constexpr uint32_t kKiB = 1024U;
    // L0A (56 / 64 KiB, all 4 operands disjoint)
    static constexpr uint32_t kAW64   = 0U;                                  //  16 KiB ([64, 128] BF16)
    static constexpr uint32_t kAQ64   = 16U * kKiB;                          //  16 KiB ([64, 128] BF16)
    static constexpr uint32_t kAAqk64 = 32U * kKiB;                          //   8 KiB ([64, 64]  BF16)
    static constexpr uint32_t kAK64   = 40U * kKiB;                          //  16 KiB ([128, 64] BF16)
    static constexpr uint32_t kL0aEnd = 56U * kKiB;
    // L0B (48 / 64 KiB, H and Z disjoint)
    static constexpr uint32_t kBH     = 0U;                                  //  32 KiB ([128, 128] BF16)
    static constexpr uint32_t kBZ     = 32U * kKiB;                          //  16 KiB ([64, 128] BF16)
    static constexpr uint32_t kL0bEnd = 48U * kKiB;
    // L0C (256 / 256 KiB)
    static constexpr uint32_t kWhA    = 0U;                                  //  32 KiB ([64, 128] FP32)
    static constexpr uint32_t kOA     = 32U * kKiB;                          //  32 KiB ([64, 128] FP32)
    static constexpr uint32_t kDhA    = 64U * kKiB;                          //  64 KiB ([128, 128] FP32)
    static constexpr uint32_t kWhB    = 128U * kKiB;                         //  32 KiB ([64, 128] FP32)
    static constexpr uint32_t kOB     = 160U * kKiB;                         //  32 KiB ([64, 128] FP32)
    static constexpr uint32_t kDhB    = 192U * kKiB;                         //  64 KiB ([128, 128] FP32)
    static constexpr uint32_t kL0cEnd = 256U * kKiB;

    static_assert(kL0aEnd <= 64U * 1024U);
    static_assert(kL0bEnd <= 64U * 1024U);
    static_assert(kL0cEnd == 256U * 1024U);
};

// Strictly 4+4 Hardware Mode-4 Flags (Wave 59 Law #2: Cube MTE1 != FIX!)
struct FwdFlags {
    static constexpr uint16_t kHReadyA  = 0U; // AIV MTE3 -> Cube MTE1
    static constexpr uint16_t kWhReadyA = 1U; // Cube FIX -> AIV V
    static constexpr uint16_t kZReadyA  = 2U; // AIV MTE3 -> Cube MTE1
    static constexpr uint16_t kDhReadyA = 3U; // Cube FIX -> AIV V
    static constexpr uint16_t kHReadyB  = 4U; // AIV MTE3 -> Cube MTE1
    static constexpr uint16_t kWhReadyB = 5U; // Cube FIX -> AIV V
    static constexpr uint16_t kZReadyB  = 6U; // AIV MTE3 -> Cube MTE1
    static constexpr uint16_t kDhReadyB = 7U; // Cube FIX -> AIV V
};

struct alignas(64) FwdTileArgs {
    uint64_t zoneHCubeBase;    // 3-Zone H-Cube base (32 KiB / Pair64)
    uint64_t zoneHAivUBase;    // 3-Zone H-AIV U base (16 KiB / Pair64)
    uint64_t zoneHAivDBase;    // 3-Zone H-AIV d_pack base (512 B / Pair64)
    uint64_t zoneCFwdBase;     // 3-Zone C-Fwd base (22 KiB / Pair64)
    uint64_t outputBase;       // O output [H, T, 128] BF16 (or strided via outHeadStride / outRowStride)
    uint64_t initStateBase;    // Optional incoming h0 [H, 128, 128] FP32 ND (0 for zero init)
    uint64_t finalStateBase;   // Optional S_final [H, 128, 128] FP32 ND (0 to skip)
    uint64_t recomputeH0Base;  // Optional RECOMPUTE h0 save [H, 128, 128] FP32 ND (0 to skip)
    uint64_t fwdScratchBase;   // Per-core L2 ring state spill (numCores * 128 KiB: H_A 64K | H_B 64K)
    uint64_t outHeadStride;    // Element stride between heads in outputBase (BNSD: seqLen * 128; TND: 128)
    uint32_t outRowStride;     // Element stride between rows in outputBase (BNSD: 128; TND: heads * 128)
    uint32_t heads;
    uint32_t seqLen;
    uint32_t maxPairs;
    uint32_t totalChunks;
    uint32_t numCores;
    uint32_t stateVFirst;      // 0 = [K=128, V=128] row-major, 1 = [V=128, K=128] transposed external state
    uint32_t reserved0;
};

namespace DetailFwd {

#if defined(__DAV_C310_CUBE__)
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> L1(uint32_t off)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::A1, off, (512U * 1024U - off) / sizeof(T));
}
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> L0a(uint32_t off)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::A2, off, (64U * 1024U - off) / sizeof(T));
}
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> L0b(uint32_t off)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::B2, off, (64U * 1024U - off) / sizeof(T));
}
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> L0c(uint32_t off)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::CO1, off, (256U * 1024U - off) / sizeof(T));
}
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbDst(uint32_t off, uint32_t elems)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::VECCALC, off, elems);
}

static constexpr AscendC::FixpipeConfig kFixRowMajorUb{AscendC::CO2Layout::ROW_MAJOR, true};
static constexpr AscendC::FixpipeConfig kFixNzUb{AscendC::CO2Layout::NZ, true};

__aicore__ inline void InitCubeSprFwd()
{
    uint64_t quant_pre = (((uint64_t)127 << 10) << 13);
    set_quant_pre(quant_pre);
    set_loop3_para(1ULL);
    uint64_t ctrl = get_ctrl();
    ctrl = ctrl & (~(1ULL << 45));
    ctrl = ctrl | (1ULL << 48);
    ctrl = ctrl | (1ULL << 51);
    set_ctrl(ctrl);
}

template <uint16_t FlagId>
__aicore__ inline void WaitLanesMte1()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(FlagId);
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(static_cast<uint16_t>(FlagId + 16U));
}

template <uint16_t FlagId>
__aicore__ inline void SendLanesFix()
{
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(FlagId);
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(static_cast<uint16_t>(FlagId + 16U));
}

// 3-Zone Contiguous Block64 Prefetch into L1 bank (replaces V1's 9 scattered DMAs!):
//   - Zone H-Cube: W_64 [64, 128] ND->NZ (1 DMA!) + Kbar_64 [K0'|K1] contiguous 16K NZ
//   - Zone C-Fwd:  Qbar_64 [Q0|Q1'] contiguous 16K NZ + [Aqk0|B10|Aqk1] contiguous 6K all-NZ!
template <bool kBypassCacheReadL2>
__aicore__ inline void PrefetchPairL1(const __gm__ FwdTileArgs* args, uint64_t pairLin, uint32_t bank)
{
    using namespace AscendC;
    const uint32_t base      = FwdL1Map::kDsBankBaseL1 + bank * FwdL1Map::kBankStrideL1;
    const uint64_t hCubeAddr = args->zoneHCubeBase + pairLin * kHCubePairBytes;
    const uint64_t cFwdAddr  = args->zoneCFwdBase  + pairLin * kCFwdPairBytes;

    GlobalTensor<bfloat16_t> w64Gm, k0Gm, k1Gm, q0Gm, q1Gm, aqk0Gm, b10Gm, aqk1Gm;
    w64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffW0));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffKbar0));
    k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffKbar1));
    q0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cFwdAddr + kCFwdOffQbar0));
    q1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cFwdAddr + kCFwdOffQbar1));
    aqk0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cFwdAddr + kCFwdOffAqk0));
    b10Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cFwdAddr + kCFwdOffB10));
    aqk1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cFwdAddr + kCFwdOffAqk1));

    if constexpr (kBypassCacheReadL2) {
        w64Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        k0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        k1Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        q0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        q1Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        aqk0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        b10Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        aqk1Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    constexpr uint32_t kBotHalfOff = kChunkRows * 16U * sizeof(bfloat16_t); // 1,024 B
    const Nd2NzParams nd64{1, static_cast<uint16_t>(kPairRows), static_cast<uint16_t>(kDim), 0,
                           static_cast<uint16_t>(kDim), static_cast<uint16_t>(kPairRows), 1, 0};
    const DataCopyParams nz32Into64{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows),
                                    0, static_cast<uint16_t>(kChunkRows)};
    const DataCopyParams nzAqkInto64{2U, static_cast<uint16_t>(kChunkRows), 0, static_cast<uint16_t>(kChunkRows)};

    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffW64), w64Gm, nd64);

    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffQbar64), q0Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffQbar64 + kBotHalfOff), q1Gm, nz32Into64);

    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffKbar64), k0Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffKbar64 + kBotHalfOff), k1Gm, nz32Into64);

    // [64, 64] NZ Aqk64: top-left=Aqk0 (NZ), bot-left=B10 (NZ in V2.1!), top-right=0 (pre-zeroed), bot-right=Aqk1 (NZ)
    const uint32_t aqkBase = base + FwdL1Map::kOffAqk64;
    DataCopy(L1<bfloat16_t>(aqkBase), aqk0Gm, nzAqkInto64);
    DataCopy(L1<bfloat16_t>(aqkBase + kBotHalfOff), b10Gm, nzAqkInto64);
    DataCopy(L1<bfloat16_t>(aqkBase + 2U * kPairRows * 16U * sizeof(bfloat16_t) + kBotHalfOff), aqk1Gm, nzAqkInto64);
}

template <bool kBypassCacheReadL2>
__aicore__ inline void PrefetchChunk32L1(const __gm__ FwdTileArgs* args, uint64_t pairLin, uint32_t bank)
{
    using namespace AscendC;
    const uint32_t base      = FwdL1Map::kDsBankBaseL1 + bank * FwdL1Map::kBankStrideL1;
    const uint64_t hCubeAddr = args->zoneHCubeBase + pairLin * kHCubePairBytes;
    const uint64_t cFwdAddr  = args->zoneCFwdBase  + pairLin * kCFwdPairBytes;

    GlobalTensor<bfloat16_t> w0Gm, k0Gm, q0Gm, aqk0Gm;
    w0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffW0));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffKbar0));
    q0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cFwdAddr + kCFwdOffQbar0));
    aqk0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cFwdAddr + kCFwdOffAqk0));
    if constexpr (kBypassCacheReadL2) {
        w0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        k0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        q0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        aqk0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    const Nd2NzParams nd32{1, static_cast<uint16_t>(kChunkRows), static_cast<uint16_t>(kDim), 0,
                           static_cast<uint16_t>(kDim), static_cast<uint16_t>(kChunkRows), 1, 0};
    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffW64), w0Gm, nd32);
    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffQbar64), q0Gm, kChunkRows * kDim);
    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffKbar64), k0Gm, kChunkRows * kDim);
    DataCopy(L1<bfloat16_t>(base + FwdL1Map::kOffAqk64), aqk0Gm, kChunkRows * kChunkRows);
}
#endif // __DAV_C310_CUBE__

#if defined(__DAV_C310_VEC__)
constexpr static AscendC::MicroAPI::CastTrait kBf2fZero = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr static AscendC::MicroAPI::CastTrait kBf2fOne = {
    AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr static AscendC::MicroAPI::CastTrait kF2bfZero = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr static AscendC::MicroAPI::CastTrait kF2bfOne = {
    AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbT(uint32_t off, uint32_t elems)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::VECCALC, off, elems);
}
template <typename T>
__aicore__ inline __ubuf__ T* UbPtr(uint32_t off)
{
    return reinterpret_cast<__ubuf__ T*>(UbT<T>(off, 16U).GetPhyAddr());
}
__aicore__ inline AscendC::LocalTensor<bfloat16_t> L1Bf16(uint32_t off)
{
    return AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A1, off, (512U * 1024U - off) / 2U);
}

template <uint16_t FlagId>
__aicore__ inline void SendCubeMte3()
{
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(FlagId);
}

template <uint16_t FlagId>
__aicore__ inline void WaitCubeV()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_V>(FlagId);
}

// Vectorized [K=64, V=128] -> [V=128, K=64] FP32 ND transpose (reuses dead 32 KiB UB scratch, 0 B overhead).
__aicore__ inline void TransposeHalfStateNdFp32(uint32_t dstOff, uint32_t srcOff)
{
    using namespace AscendC::MicroAPI;
    auto* dst = UbPtr<float>(dstOff);
    auto* src = UbPtr<float>(srcOff);
    __VEC_SCOPE__ {
        MaskReg all32 = CreateMask<uint32_t, MaskPattern::ALL>();
        RegTensor<int32_t> seq;
        RegTensor<uint32_t> idx;
        RegTensor<float> vals;
        Arange(seq, static_cast<int32_t>(0));
        ShiftLefts(idx, reinterpret_cast<RegTensor<uint32_t>&>(seq), static_cast<int16_t>(7), all32);
        for (uint16_t v = 0U; v < 128U; ++v) {
            Gather(vals, src, idx, all32);
            DataCopy(dst + static_cast<uint32_t>(v) * 64U, vals, all32);
            Adds(idx, idx, 1U, all32);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Inverse [V=128, K=64] -> [K=64, V=128] FP32 ND transpose (0 B UB overhead).
__aicore__ inline void LoadVkHalfStateNdFp32(uint32_t dstOff, uint32_t srcOff)
{
    using namespace AscendC::MicroAPI;
    auto* dst = UbPtr<float>(dstOff);
    auto* src = UbPtr<float>(srcOff);
    __VEC_SCOPE__ {
        MaskReg all32 = CreateMask<uint32_t, MaskPattern::ALL>();
        RegTensor<int32_t> seq;
        RegTensor<uint32_t> idx;
        RegTensor<float> lo, hi;
        Arange(seq, static_cast<int32_t>(0));
        ShiftLefts(idx, reinterpret_cast<RegTensor<uint32_t>&>(seq), static_cast<int16_t>(6), all32);
        for (uint16_t k = 0U; k < 64U; ++k) {
            Gather(lo, src, idx, all32);
            Gather(hi, src + 64U * 64U, idx, all32);
            DataCopy(dst + static_cast<uint32_t>(k) * 128U, lo, all32);
            DataCopy(dst + static_cast<uint32_t>(k) * 128U + 64U, hi, all32);
            Adds(idx, idx, 1U, all32);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Load [64, 128] FP32 ND state into dstNdOff (handling stateVFirst [V,K] via dead scratchOff).
__aicore__ inline void LoadInitStateNd(
    GM_ADDR h0Src, uint32_t dstNdOff, uint32_t scratchOff, uint32_t lane, bool isVFirst)
{
    using namespace AscendC;
    constexpr uint32_t kLaneRows  = FwdUbMap::kLaneRows;
    constexpr uint32_t kLaneElems = kLaneRows * kDim;
    GlobalTensor<float> gH;
    if (!isVFirst) {
        gH.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h0Src) + lane * kLaneElems);
        DataCopy(UbT<float>(dstNdOff, kLaneElems), gH, kLaneElems);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    gH.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h0Src) + lane * kLaneRows);
    const DataCopyParams vkLoad{static_cast<uint16_t>(kDim), static_cast<uint16_t>(kLaneRows * sizeof(float) / 32U),
                                static_cast<uint16_t>(kLaneRows * sizeof(float) / 32U), 0U};
    DataCopy(UbT<float>(scratchOff, kLaneElems), gH, vkLoad);
    PipeBarrier<PIPE_ALL>();
    LoadVkHalfStateNdFp32(dstNdOff, scratchOff);
    PipeBarrier<PIPE_ALL>();
}

// Store [64, 128] FP32 ND state from srcNdOff to dstGm (handling stateVFirst [V,K] via dead scratchOff).
__aicore__ inline void StoreStateNd(
    GM_ADDR dstGmAddr, uint32_t srcNdOff, uint32_t scratchOff, uint32_t lane, bool isVFirst)
{
    using namespace AscendC;
    constexpr uint32_t kLaneRows  = FwdUbMap::kLaneRows;
    constexpr uint32_t kLaneElems = kLaneRows * kDim;
    GlobalTensor<float> outGm;
    outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    if (!isVFirst) {
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstGmAddr) + lane * kLaneElems);
        PipeBarrier<PIPE_ALL>();
        DataCopy(outGm, UbT<float>(srcNdOff, kLaneElems), kLaneElems);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstGmAddr) + lane * kLaneRows);
    PipeBarrier<PIPE_ALL>();
    TransposeHalfStateNdFp32(scratchOff, srcNdOff);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    const DataCopyParams vkStore{static_cast<uint16_t>(kDim), static_cast<uint16_t>(kLaneRows * sizeof(float) / 32U),
                                 0U, static_cast<uint16_t>(kLaneRows * sizeof(float) / 32U)};
    DataCopy(outGm, UbT<float>(scratchOff, kLaneElems), vkStore);
    PipeBarrier<PIPE_ALL>();
}

// Convert FP32 ND [64, 128] at ndOff -> FP32 NZ [8, 64, 16] at nzOff.
__aicore__ inline void ConvertStateNdToNz(uint32_t nzOff, uint32_t ndOff)
{
    using namespace AscendC::MicroAPI;
    constexpr uint32_t kLaneRows = FwdUbMap::kLaneRows;
    auto* src = UbPtr<float>(ndOff);
    auto* dst = UbPtr<float>(nzOff);
    __VEC_SCOPE__ {
        uint32_t cnt = 16U;
        MaskReg m16 = UpdateMask<float>(cnt);
        for (uint16_t st = 0U; st < static_cast<uint16_t>(kDim / 16U); ++st) {
            const uint32_t stBase  = static_cast<uint32_t>(st) * kLaneRows * 16U;
            const uint32_t colBase = static_cast<uint32_t>(st) * 16U;
            for (uint16_t row = 0U; row < static_cast<uint16_t>(kLaneRows); ++row) {
                RegTensor<float> v;
                DataCopy(v, src + row * kDim + colBase);
                DataCopy(dst + stBase + row * 16U, v, m16);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Convert FP32 NZ [8, 64, 16] at nzOff -> FP32 ND [64, 128] at ndOff.
__aicore__ inline void ConvertStateNzToNd(uint32_t ndOff, uint32_t nzOff)
{
    using namespace AscendC::MicroAPI;
    constexpr uint32_t kLaneRows = FwdUbMap::kLaneRows;
    auto* src = UbPtr<float>(nzOff);
    auto* dst = UbPtr<float>(ndOff);
    __VEC_SCOPE__ {
        uint32_t cnt = 16U;
        MaskReg m16 = UpdateMask<float>(cnt);
        for (uint16_t st = 0U; st < static_cast<uint16_t>(kDim / 16U); ++st) {
            const uint32_t stBase  = static_cast<uint32_t>(st) * kLaneRows * 16U;
            const uint32_t colBase = static_cast<uint32_t>(st) * 16U;
            for (uint16_t row = 0U; row < static_cast<uint16_t>(kLaneRows); ++row) {
                RegTensor<float> v;
                DataCopy(v, src + stBase + row * 16U);
                DataCopy(dst + row * kDim + colBase, v, m16);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Pack FP32 NZ [8, 64, 16] state at hUbOff -> BF16 NZ at hPackOff -> L1 at hL1Off.
__aicore__ inline void PackStateNzToL1(uint32_t hUbOff, uint32_t hPackOff, uint32_t hL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;
    constexpr uint32_t kLaneRows = FwdUbMap::kLaneRows;
    auto* src = UbPtr<float>(hUbOff);
    auto* dst = UbPtr<bfloat16_t>(hPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t blk = 0U; blk < static_cast<uint16_t>((kLaneRows * kDim) / 128U); ++blk) {
            RegTensor<float> even, odd;
            RegTensor<bfloat16_t> lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, src + blk * 128U);
            Cast<bfloat16_t, float, kF2bfZero>(lo, even, fp32);
            Cast<bfloat16_t, float, kF2bfOne>(hi, odd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy(dst + blk * 128U, lo, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    PipeBarrier<PIPE_MTE3>();
    auto nz = L1Bf16(hL1Off);
    const DataCopyParams move{kDim / stripe, kLaneRows, 0, kLaneRows};
    DataCopy(nz[lane * kLaneRows * stripe], UbT<bfloat16_t>(hPackOff, kLaneRows * kDim), move);
}

template <bool kBypassCacheReadL2>
__aicore__ inline void PrefetchPairUb(const __gm__ FwdTileArgs* args, uint64_t pairLin, uint32_t bank, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t base  = FwdUbMap::kDsPrefetchBaseUb + bank * FwdUbMap::kDsPrefetchStride;
    const uint64_t uAddr = args->zoneHAivUBase + pairLin * kHAivUPairBytes +
                           (lane == 0U ? kHAivOffU0 : kHAivOffU1);
    const uint64_t dAddr = args->zoneHAivDBase + pairLin * kHAivDPairBytes +
                           lane * FwdUbMap::kLaneRows * sizeof(float);
    GlobalTensor<bfloat16_t> uGm;
    GlobalTensor<float> dGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(uAddr));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dAddr));
    if constexpr (kBypassCacheReadL2) {
        uGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        dGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopy(UbT<bfloat16_t>(base + FwdUbMap::kPrefOffU, kChunkRows * kDim), uGm, kChunkRows * kDim);
    DataCopy(UbT<float>(base + FwdUbMap::kPrefOffD, FwdUbMap::kLaneRows), dGm, FwdUbMap::kLaneRows);
}

template <bool kBypassCacheReadL2>
__aicore__ inline void PrefetchChunk32Ub(const __gm__ FwdTileArgs* args, uint64_t pairLin, uint32_t bank, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t base  = FwdUbMap::kDsPrefetchBaseUb + bank * FwdUbMap::kDsPrefetchStride;
    const uint64_t uAddr = args->zoneHAivUBase + pairLin * kHAivUPairBytes + kHAivOffU0 +
                           lane * kHalfChunkRows * kDim * sizeof(bfloat16_t);
    const uint64_t dAddr = args->zoneHAivDBase + pairLin * kHAivDPairBytes +
                           lane * FwdUbMap::kLaneRows * sizeof(float);
    GlobalTensor<bfloat16_t> uGm;
    GlobalTensor<float> dGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(uAddr));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dAddr));
    if constexpr (kBypassCacheReadL2) {
        uGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        dGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopy(UbT<bfloat16_t>(base + FwdUbMap::kPrefOffU, kHalfChunkRows * kDim), uGm, kHalfChunkRows * kDim);
    DataCopy(UbT<float>(base + FwdUbMap::kPrefOffD, FwdUbMap::kLaneRows), dGm, FwdUbMap::kLaneRows);
}

// Computes Z = U - WH -> BF16 NZ padded -> L1 (count=2: 32 rows/lane; count=1: 16 rows/lane)
__aicore__ inline void ComputeZAndPublish(
    uint32_t whUbOff, uint32_t uUbOff, uint32_t zPackOff, uint32_t zL1Off, uint32_t count, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;
    const uint16_t nRows   = static_cast<uint16_t>(count == 2U ? kChunkRows : kHalfChunkRows);
    const uint16_t padRows = static_cast<uint16_t>(nRows + 1U);
    const uint16_t zStride = static_cast<uint16_t>(count == 2U ? kPairRows : kChunkRows);

    auto* whUb  = UbPtr<float>(whUbOff);
    auto* uUb   = UbPtr<bfloat16_t>(uUbOff);
    auto* dstUb = UbPtr<bfloat16_t>(zPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0U; row < nRows; ++row) {
            RegTensor<float> whEven, whOdd, uEven, uOdd;
            RegTensor<bfloat16_t> uVec, lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(whEven, whOdd, whUb + row * kDim);
            DataCopy(uVec, uUb + row * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, kBf2fOne>(uOdd, uVec, bf16);
            Sub(uEven, uEven, whEven, fp32);
            Sub(uOdd, uOdd, whOdd, fp32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, kF2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                dstUb + row * stripe, lo, padRows, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    PipeBarrier<PIPE_MTE3>();
    auto l1 = L1Bf16(zL1Off);
    const DataCopyParams write{kDim / stripe, nRows, 1, static_cast<uint16_t>(zStride - nRows)};
    DataCopy(l1[lane * nRows * stripe], UbT<bfloat16_t>(zPackOff, static_cast<uint32_t>(padRows) * kDim), write);
}

// Update FP32 NZ state H = d * H + dH and optionally pack BF16 NZ to L1.
template <bool PublishNext>
__aicore__ inline void UpdateStateNzAndMaybePack(
    uint32_t hUbOff, uint32_t dhUbOff, uint32_t dUbOff, uint32_t hPackOff, uint32_t hL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;
    constexpr uint32_t kLaneRows = FwdUbMap::kLaneRows;

    auto* hUb  = UbPtr<float>(hUbOff);
    auto* dhUb = UbPtr<float>(dhUbOff);
    auto* dUb  = UbPtr<float>(dUbOff);
    auto* nzUb = UbPtr<bfloat16_t>(hPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> g0, g1, g2, g3, g4, g5, g6, g7;
        DataCopy<float, LoadDist::DIST_E2B_B32>(g0, dUb + 0U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g1, dUb + 8U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g2, dUb + 16U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g3, dUb + 24U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g4, dUb + 32U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g5, dUb + 40U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g6, dUb + 48U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g7, dUb + 56U);

        for (uint16_t st = 0U; st < static_cast<uint16_t>(kDim / stripe); ++st) {
            const uint32_t stOff = static_cast<uint32_t>(st) * (kLaneRows * stripe);
            RegTensor<float> even, odd, dEven, dOdd;
            RegTensor<bfloat16_t> lo, hi;
#define KCP_FWD_STEP_H(OFF_ADD, GREG)                                                              \
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, hUb + stOff + (OFF_ADD));        \
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dhUb + stOff + (OFF_ADD));     \
            AscendC::Reg::MulAddDst(dEven, even, (GREG), fp32);                                    \
            AscendC::Reg::MulAddDst(dOdd, odd, (GREG), fp32);                                      \
            DataCopy<float, StoreDist::DIST_INTLV_B32>(hUb + stOff + (OFF_ADD), dEven, dOdd, fp32);\
            if constexpr (PublishNext) {                                                           \
                Cast<bfloat16_t, float, kF2bfZero>(lo, dEven, fp32);                               \
                Cast<bfloat16_t, float, kF2bfOne>(hi, dOdd, fp32);                                 \
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),                                     \
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),                                     \
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);                              \
                DataCopy(nzUb + stOff + (OFF_ADD), lo, bf16);                                      \
            }
            KCP_FWD_STEP_H(0U,   g0); KCP_FWD_STEP_H(128U, g1);
            KCP_FWD_STEP_H(256U, g2); KCP_FWD_STEP_H(384U, g3);
            KCP_FWD_STEP_H(512U, g4); KCP_FWD_STEP_H(640U, g5);
            KCP_FWD_STEP_H(768U, g6); KCP_FWD_STEP_H(896U, g7);
#undef KCP_FWD_STEP_H
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        PipeBarrier<PIPE_MTE3>();
        auto nz = L1Bf16(hL1Off);
        const DataCopyParams move{kDim / stripe, kLaneRows, 0, kLaneRows};
        DataCopy(nz[lane * kLaneRows * stripe], UbT<bfloat16_t>(hPackOff, kLaneRows * kDim), move);
    }
}

template <bool kBypassCacheReadL2>
__aicore__ inline void PrefetchPairUbV64(const __gm__ FwdTileArgs* args, uint64_t pairLin, uint32_t bank, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t base  = FwdVColUbMap::kVcPrefetchBaseUb + bank * FwdVColUbMap::kVcPrefetchStride;
    const uint64_t uAddr = args->zoneHAivUBase + pairLin * kHAivUPairBytes +
                           (lane == 0U ? kHAivOffU0 : kHAivOffU1);
    const uint64_t dAddr = args->zoneHAivDBase + pairLin * kHAivDPairBytes +
                           lane * FwdVColUbMap::kLaneRows * sizeof(float);
    GlobalTensor<bfloat16_t> uGmL, uGmR;
    GlobalTensor<float> dGm;
    uGmL.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(uAddr));
    uGmR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(uAddr) + FwdVColUbMap::kHalfV);
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dAddr));
    if constexpr (kBypassCacheReadL2) {
        uGmL.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        uGmR.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        dGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    // Split [32, 128] BF16 ND into contiguous U_L [32, 64] (4 KiB) and U_R [32, 64] (4 KiB)
    const DataCopyParams uHalfCopy{static_cast<uint16_t>(kChunkRows), 4U, 4U, 0U};
    DataCopy(UbT<bfloat16_t>(base + FwdVColUbMap::kPrefOffUL, kChunkRows * FwdVColUbMap::kHalfV), uGmL, uHalfCopy);
    DataCopy(UbT<bfloat16_t>(base + FwdVColUbMap::kPrefOffUR, kChunkRows * FwdVColUbMap::kHalfV), uGmR, uHalfCopy);
    DataCopy(UbT<float>(base + FwdVColUbMap::kPrefOffD, FwdVColUbMap::kLaneRows), dGm, FwdVColUbMap::kLaneRows);
}

// Computes V-half Z_s = U_s - WH_s ([32, 64] per lane) -> BF16 NZ [4, 33, 16] -> L1 [4, 64, 16].
__aicore__ inline void ComputeZAndPublishV64(
    uint32_t whUbOff, uint32_t uUbOff, uint32_t zTmpOff, uint32_t zPackOff, uint32_t zL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe  = 16U;
    constexpr uint16_t nRows   = static_cast<uint16_t>(kChunkRows); // 32
    constexpr uint16_t padRows = nRows + 1U;                        // 33
    constexpr uint16_t zStride = static_cast<uint16_t>(kPairRows);  // 64

    auto* whUb  = UbPtr<float>(whUbOff);
    auto* uUb   = UbPtr<bfloat16_t>(uUbOff);
    auto* tmpUb = UbPtr<bfloat16_t>(zTmpOff);
    auto* dstUb = UbPtr<bfloat16_t>(zPackOff);

    // Pass 1: 2 rows per iter (128 contiguous elems -> 100% full 256B vector width!)
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t r2 = 0U; r2 < static_cast<uint16_t>(nRows / 2U); ++r2) {
            RegTensor<float> whEven, whOdd, uEven, uOdd;
            RegTensor<bfloat16_t> uVec, lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(whEven, whOdd, whUb + r2 * 128U);
            DataCopy(uVec, uUb + r2 * 128U);
            Cast<float, bfloat16_t, kBf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, kBf2fOne>(uOdd, uVec, bf16);
            Sub(uEven, uEven, whEven, fp32);
            Sub(uOdd, uOdd, whOdd, fp32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, kF2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy(tmpUb + r2 * 128U, lo, bf16);
        }
    }
    PipeBarrier<PIPE_V>();
    // Pass 2: ND [32, 64] -> padded NZ [4, 33, 16] (trailing 256B pad of tmpUb pre-zeroed)
    __VEC_SCOPE__ {
        uint32_t cnt = 64U;
        MaskReg m64 = UpdateMask<bfloat16_t>(cnt);
        for (uint16_t row = 0U; row < nRows; ++row) {
            RegTensor<bfloat16_t> v;
            DataCopy(v, tmpUb + row * 64U);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                dstUb + row * stripe, v, padRows, m64);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    PipeBarrier<PIPE_MTE3>();
    auto l1 = L1Bf16(zL1Off);
    const DataCopyParams write{4U, nRows, 1U, static_cast<uint16_t>(zStride - nRows)};
    DataCopy(l1[lane * nRows * stripe], UbT<bfloat16_t>(zPackOff, static_cast<uint32_t>(padRows) * FwdVColUbMap::kHalfV), write);
}

// Pack 4 stripes ([4, 64, 16] FP32 NZ = 16 KiB) -> BF16 NZ [4, 64, 16] -> L1 [4, 128, 16].
__aicore__ inline void PackStateNzHalfToL1(uint32_t hUbOff, uint32_t hPackOff, uint32_t hL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint32_t kLaneRows = FwdVColUbMap::kLaneRows;
    auto* hUb  = UbPtr<float>(hUbOff);
    auto* nzUb = UbPtr<bfloat16_t>(hPackOff);
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t st = 0U; st < 4U; ++st) {
            const uint32_t stOff = static_cast<uint32_t>(st) * (kLaneRows * stripe);
            for (uint16_t blk = 0U; blk < 8U; ++blk) {
                const uint32_t o = static_cast<uint32_t>(blk) * 128U;
                RegTensor<float> even, odd;
                RegTensor<bfloat16_t> lo, hi;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, hUb + stOff + o);
                Cast<bfloat16_t, float, kF2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, kF2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy(nzUb + stOff + o, lo, bf16);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    PipeBarrier<PIPE_MTE3>();
    auto nz = L1Bf16(hL1Off);
    const DataCopyParams move{4U, kLaneRows, 0U, kLaneRows};
    DataCopy(nz[lane * kLaneRows * stripe], UbT<bfloat16_t>(hPackOff, kLaneRows * FwdVColUbMap::kHalfV), move);
}

// Update 4-stripe FP32 NZ state H_s = d * H_s + dH_s and optionally pack BF16 NZ to L1.
template <bool PublishNext>
__aicore__ inline void UpdateStateNzAndMaybePackV64(
    uint32_t hUbOff, uint32_t dhUbOff, uint32_t dUbOff, uint32_t hPackOff, uint32_t hL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint32_t kLaneRows = FwdVColUbMap::kLaneRows;

    auto* hUb  = UbPtr<float>(hUbOff);
    auto* dhUb = UbPtr<float>(dhUbOff);
    auto* dUb  = UbPtr<float>(dUbOff);
    auto* nzUb = UbPtr<bfloat16_t>(hPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> g0, g1, g2, g3, g4, g5, g6, g7;
        DataCopy<float, LoadDist::DIST_E2B_B32>(g0, dUb + 0U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g1, dUb + 8U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g2, dUb + 16U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g3, dUb + 24U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g4, dUb + 32U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g5, dUb + 40U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g6, dUb + 48U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g7, dUb + 56U);

        for (uint16_t st = 0U; st < 4U; ++st) {
            const uint32_t stOff = static_cast<uint32_t>(st) * (kLaneRows * stripe);
            RegTensor<float> even, odd, dEven, dOdd;
            RegTensor<bfloat16_t> lo, hi;
#define KCP_FWD_VC_STEP_H(OFF_ADD, GREG)                                                           \
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, hUb + stOff + (OFF_ADD));        \
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dhUb + stOff + (OFF_ADD));     \
            AscendC::Reg::MulAddDst(dEven, even, (GREG), fp32);                                    \
            AscendC::Reg::MulAddDst(dOdd, odd, (GREG), fp32);                                      \
            DataCopy<float, StoreDist::DIST_INTLV_B32>(hUb + stOff + (OFF_ADD), dEven, dOdd, fp32);\
            if constexpr (PublishNext) {                                                           \
                Cast<bfloat16_t, float, kF2bfZero>(lo, dEven, fp32);                               \
                Cast<bfloat16_t, float, kF2bfOne>(hi, dOdd, fp32);                                 \
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),                                     \
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),                                     \
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);                              \
                DataCopy(nzUb + stOff + (OFF_ADD), lo, bf16);                                      \
            }
            KCP_FWD_VC_STEP_H(0U,   g0); KCP_FWD_VC_STEP_H(128U, g1);
            KCP_FWD_VC_STEP_H(256U, g2); KCP_FWD_VC_STEP_H(384U, g3);
            KCP_FWD_VC_STEP_H(512U, g4); KCP_FWD_VC_STEP_H(640U, g5);
            KCP_FWD_VC_STEP_H(768U, g6); KCP_FWD_VC_STEP_H(896U, g7);
#undef KCP_FWD_VC_STEP_H
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        PipeBarrier<PIPE_MTE3>();
        auto nz = L1Bf16(hL1Off);
        const DataCopyParams move{4U, kLaneRows, 0U, kLaneRows};
        DataCopy(nz[lane * kLaneRows * stripe], UbT<bfloat16_t>(hPackOff, kLaneRows * FwdVColUbMap::kHalfV), move);
    }
}

__aicore__ inline void ZeroAqk64TopRightL1(uint32_t zeroTmpUbOff, uint32_t numBanks)
{
    using namespace AscendC;
    Duplicate(UbT<uint16_t>(zeroTmpUbOff, kChunkRows * kChunkRows), static_cast<uint16_t>(0U), kChunkRows * kChunkRows);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    const DataCopyParams zeroTopRight{2U, static_cast<uint16_t>(kChunkRows), 0U, static_cast<uint16_t>(kChunkRows)};
    for (uint32_t b = 0U; b < numBanks; ++b) {
        const uint32_t aqkTopRight = FwdL1Map::kDsBankBaseL1 + b * FwdL1Map::kBankStrideL1 +
                                     FwdL1Map::kOffAqk64 + 2U * kPairRows * 16U * sizeof(bfloat16_t);
        DataCopy(L1Bf16(aqkTopRight), UbT<bfloat16_t>(zeroTmpUbOff, kChunkRows * kChunkRows), zeroTopRight);
    }
}
#endif // __DAV_C310_VEC__

} // namespace DetailFwd

// ============================================================================
// Core Primitive 3A: Resumable 3-Zone DualStream FwdTile Step
//   - Works identically for full-sequence Mid FwdTile (kBypassCacheReadL2=true)
//     AND Super-Tile Rank0 L2 Ring (kBypassCacheReadL2=false, saveStateForResume=true)!
// ============================================================================
template <bool kBypassCacheReadL2>
__aicore__ inline __attribute__((always_inline)) void RunFwdTileDualStreamStep(
    const __gm__ FwdTileArgs* args,
    uint32_t coreId,
    uint32_t lane,
    uint32_t headA, uint32_t pairBeginA, uint64_t cacheBaseA, GM_ADDR h0SrcA, GM_ADDR finalOutA,
    uint32_t headB, uint32_t pairBeginB, uint64_t cacheBaseB, GM_ADDR h0SrcB, GM_ADDR finalOutB,
    uint32_t numPairs,
    bool isFirstTile,
    bool saveStateForResume,
    bool h0AIsExternal = true,
    bool h0BIsExternal = true,
    GM_ADDR outgoingA = nullptr,
    GM_ADDR outgoingB = nullptr)
{
    if (numPairs == 0U) {
        return;
    }

#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)h0SrcA; (void)finalOutA; (void)h0SrcB; (void)finalOutB;
    (void)isFirstTile; (void)saveStateForResume; (void)h0AIsExternal; (void)h0BIsExternal;
    (void)outgoingA; (void)outgoingB;
    using namespace AscendC;
    using namespace DetailFwd;

    InitCubeSprFwd();
    const auto aW64   = L0a<bfloat16_t>(FwdL0Map::kAW64);
    const auto aQ64   = L0a<bfloat16_t>(FwdL0Map::kAQ64);
    const auto aAqk64 = L0a<bfloat16_t>(FwdL0Map::kAAqk64);
    const auto aK64   = L0a<bfloat16_t>(FwdL0Map::kAK64);
    const auto bH     = L0b<bfloat16_t>(FwdL0Map::kBH);
    const auto bZ     = L0b<bfloat16_t>(FwdL0Map::kBZ);

    const auto whA = L0c<float>(FwdL0Map::kWhA);
    const auto oA  = L0c<float>(FwdL0Map::kOA);
    const auto dhA = L0c<float>(FwdL0Map::kDhA);
    const auto whB = L0c<float>(FwdL0Map::kWhB);
    const auto oB  = L0c<float>(FwdL0Map::kOB);
    const auto dhB = L0c<float>(FwdL0Map::kDhB);

    const auto hL1A = L1<bfloat16_t>(FwdL1Map::kDsHL1A);
    const auto hL1B = L1<bfloat16_t>(FwdL1Map::kDsHL1B);
    const auto zL1A = L1<bfloat16_t>(FwdL1Map::kDsZL1A);
    const auto zL1B = L1<bfloat16_t>(FwdL1Map::kDsZL1B);

    MmadParams mmWh64{kPairRows, kDim, kDim, 0, false, true}; mmWh64.disableGemv = true;
    MmadParams mmO64Init{kPairRows, kDim, kDim, 0, false, true}; mmO64Init.disableGemv = true;
    MmadParams mmDh64{kDim, kDim, kPairRows, 0, false, true}; mmDh64.disableGemv = true;
    MmadParams mmO64Acc{kPairRows, kDim, kPairRows, 0, false, false}; mmO64Acc.disableGemv = true;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWh64;
    fixWh64.nSize = kDim; fixWh64.mSize = kPairRows;
    fixWh64.srcStride = kPairRows; fixWh64.dstStride = kDim;
    fixWh64.params.ndNum = 1; fixWh64.dualDstCtl = 1; fixWh64.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDh;
    fixDh.nSize = kDim; fixDh.mSize = kDim;
    fixDh.srcStride = kDim; fixDh.dstStride = kDim << 3;
    fixDh.quantPre = QuantMode_t::NoQuant; fixDh.dualDstCtl = 1; fixDh.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOut64;
    fixOut64.nSize = kDim; fixOut64.mSize = kPairRows;
    fixOut64.srcStride = kPairRows; fixOut64.dstStride = args->outRowStride;
    fixOut64.params.ndNum = 1; fixOut64.quantPre = QuantMode_t::F322BF16;

    const uint32_t seqLen = args->seqLen;
    const uint64_t outHeadStride = args->outHeadStride;
    const uint64_t outRowStride  = args->outRowStride;

    SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_MTE2>(2); SetFlag<HardEvent::MTE1_MTE2>(3);
    SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(2);
    SetFlag<HardEvent::FIX_M>(3); SetFlag<HardEvent::FIX_M>(4); SetFlag<HardEvent::FIX_M>(5);
    SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_MTE1>(1);

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    PrefetchPairL1<kBypassCacheReadL2>(args, cacheBaseA, 0U);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    WaitFlag<HardEvent::MTE1_MTE2>(2);
    PrefetchPairL1<kBypassCacheReadL2>(args, cacheBaseB, 2U);
    SetFlag<HardEvent::MTE2_MTE1>(2);

    for (uint32_t pi = 0U; pi < numPairs; ++pi) {
        const uint32_t bA = pi & 1U;
        const uint32_t bB = 2U + (pi & 1U);
        const uint32_t baseA = FwdL1Map::kDsBankBaseL1 + bA * FwdL1Map::kBankStrideL1;
        const uint32_t baseB = FwdL1Map::kDsBankBaseL1 + bB * FwdL1Map::kBankStrideL1;

        // --- Phase 1A: WH_A & O_A_init ---
        WaitFlag<HardEvent::MTE2_MTE1>(bA);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadData(aW64, L1<bfloat16_t>(baseA + FwdL1Map::kOffW64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        LoadData(aQ64, L1<bfloat16_t>(baseA + FwdL1Map::kOffQbar64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        WaitLanesMte1<FwdFlags::kHReadyA>();
        LoadData(bH, hL1A, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(0);
        Mmad(whA, aW64, bH, mmWh64);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(FwdUbMap::kDsWhUbA, kChunkRows * kDim), whA, fixWh64);
        SetFlag<HardEvent::FIX_M>(0);
        SendLanesFix<FwdFlags::kWhReadyA>();

        WaitFlag<HardEvent::FIX_M>(1);
        Mmad(oA, aQ64, bH, mmO64Init);
        SetFlag<HardEvent::M_MTE1>(0);

        // --- Phase 1B: WH_B & O_B_init (overlaps AIV ComputeZ_A!) ---
        WaitFlag<HardEvent::MTE2_MTE1>(bB);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadData(aW64, L1<bfloat16_t>(baseB + FwdL1Map::kOffW64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        LoadData(aQ64, L1<bfloat16_t>(baseB + FwdL1Map::kOffQbar64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        WaitLanesMte1<FwdFlags::kHReadyB>();
        LoadData(bH, hL1B, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(3);
        Mmad(whB, aW64, bH, mmWh64);
        SetFlag<HardEvent::M_FIX>(3);
        WaitFlag<HardEvent::M_FIX>(3);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(FwdUbMap::kDsWhUbB, kChunkRows * kDim), whB, fixWh64);
        SetFlag<HardEvent::FIX_M>(3);
        SendLanesFix<FwdFlags::kWhReadyB>();

        WaitFlag<HardEvent::FIX_M>(4);
        Mmad(oB, aQ64, bH, mmO64Init);
        SetFlag<HardEvent::M_MTE1>(0);

        // --- Phase 2A: DH_A & O_A_acc & Out_A (overlaps AIV ComputeZ_B!) ---
        WaitFlag<HardEvent::M_MTE1>(1);
        LoadData(aK64, L1<bfloat16_t>(baseA + FwdL1Map::kOffKbar64), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        LoadData(aAqk64, L1<bfloat16_t>(baseA + FwdL1Map::kOffAqk64), LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(bA);
        if (pi + 1U < numPairs) {
            const uint32_t nbA = 1U - bA;
            WaitFlag<HardEvent::MTE1_MTE2>(nbA);
            PrefetchPairL1<kBypassCacheReadL2>(args, cacheBaseA + pi + 1U, nbA);
            SetFlag<HardEvent::MTE2_MTE1>(nbA);
        }
        WaitLanesMte1<FwdFlags::kZReadyA>();
        LoadData(bZ, zL1A, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(2);
        Mmad(dhA, aK64, bZ, mmDh64);
        SetFlag<HardEvent::M_FIX>(2);
        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(FwdUbMap::kDsDhUbA, FwdUbMap::kLaneRows * kDim), dhA, fixDh);
        SetFlag<HardEvent::FIX_M>(2);
        SendLanesFix<FwdFlags::kDhReadyA>();

        Mmad(oA, aAqk64, bZ, mmO64Acc);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(1);
        WaitFlag<HardEvent::M_FIX>(1);
        {
            const uint32_t rowA = (pairBeginA + pi) * kPairRows;
            const uint32_t remA = (rowA < seqLen) ? (seqLen - rowA) : 0U;
            const uint32_t valA = (remA < kPairRows) ? remA : kPairRows;
            if (valA > 0U) {
                fixOut64.mSize = static_cast<uint16_t>(valA);
                GlobalTensor<bfloat16_t> outGmA;
                const uint64_t outOffA = static_cast<uint64_t>(headA) * outHeadStride +
                                         static_cast<uint64_t>(rowA) * outRowStride;
                outGmA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->outputBase) + outOffA);
                outGmA.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGmA, oA, fixOut64);
            }
        }
        SetFlag<HardEvent::FIX_M>(1);

        // --- Phase 2B: DH_B & O_B_acc & Out_B (overlaps AIV UpdateState_A!) ---
        WaitFlag<HardEvent::M_MTE1>(1);
        LoadData(aK64, L1<bfloat16_t>(baseB + FwdL1Map::kOffKbar64), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        LoadData(aAqk64, L1<bfloat16_t>(baseB + FwdL1Map::kOffAqk64), LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(bB);
        if (pi + 1U < numPairs) {
            const uint32_t nbB = 2U + (1U - (pi & 1U));
            WaitFlag<HardEvent::MTE1_MTE2>(nbB);
            PrefetchPairL1<kBypassCacheReadL2>(args, cacheBaseB + pi + 1U, nbB);
            SetFlag<HardEvent::MTE2_MTE1>(nbB);
        }
        WaitLanesMte1<FwdFlags::kZReadyB>();
        LoadData(bZ, zL1B, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(5);
        Mmad(dhB, aK64, bZ, mmDh64);
        SetFlag<HardEvent::M_FIX>(5);
        WaitFlag<HardEvent::M_FIX>(5);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(FwdUbMap::kDsDhUbB, FwdUbMap::kLaneRows * kDim), dhB, fixDh);
        SetFlag<HardEvent::FIX_M>(5);
        SendLanesFix<FwdFlags::kDhReadyB>();

        Mmad(oB, aAqk64, bZ, mmO64Acc);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(4);
        WaitFlag<HardEvent::M_FIX>(4);
        {
            const uint32_t rowB = (pairBeginB + pi) * kPairRows;
            const uint32_t remB = (rowB < seqLen) ? (seqLen - rowB) : 0U;
            const uint32_t valB = (remB < kPairRows) ? remB : kPairRows;
            if (valB > 0U) {
                fixOut64.mSize = static_cast<uint16_t>(valB);
                GlobalTensor<bfloat16_t> outGmB;
                const uint64_t outOffB = static_cast<uint64_t>(headB) * outHeadStride +
                                         static_cast<uint64_t>(rowB) * outRowStride;
                outGmB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->outputBase) + outOffB);
                outGmB.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGmB, oB, fixOut64);
            }
        }
        SetFlag<HardEvent::FIX_M>(4);
    }

    WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(2); WaitFlag<HardEvent::MTE1_MTE2>(3);
    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::FIX_M>(3); WaitFlag<HardEvent::FIX_M>(4); WaitFlag<HardEvent::FIX_M>(5);
    WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(1);
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailFwd;
    constexpr uint32_t kLaneElems = FwdUbMap::kLaneRows * kDim; // 8,192 FP32 = 32 KiB

    const uint64_t coreScratch = args->fwdScratchBase + static_cast<uint64_t>(coreId) * kFwdCoreScratchBytes;
    GM_ADDR haScratchLane = reinterpret_cast<GM_ADDR>(coreScratch + kFwdCoreHaOff + lane * kLaneElems * sizeof(float));
    GM_ADDR hbScratchLane = reinterpret_cast<GM_ADDR>(coreScratch + kFwdCoreHbOff + lane * kLaneElems * sizeof(float));

    const bool vFirst = (args->stateVFirst != 0U);
    // Initialize or reload H_A and H_B (dead kDsWhUbA..kDsWhUbB+16K = 32 KiB serves as stateVFirst scratch!)
    if (isFirstTile) {
        if (h0SrcA != nullptr) {
            LoadInitStateNd(h0SrcA, FwdUbMap::kDsDhUbA, FwdUbMap::kDsWhUbA, lane, vFirst && h0AIsExternal);
        } else {
            Duplicate(UbT<float>(FwdUbMap::kDsHUbA, kLaneElems), 0.0f, kLaneElems);
            PipeBarrier<PIPE_ALL>();
        }
        if (h0SrcB != nullptr) {
            LoadInitStateNd(h0SrcB, FwdUbMap::kDsDhUbB, FwdUbMap::kDsWhUbA, lane, vFirst && h0BIsExternal);
        } else {
            Duplicate(UbT<float>(FwdUbMap::kDsHUbB, kLaneElems), 0.0f, kLaneElems);
            PipeBarrier<PIPE_ALL>();
        }
        // RECOMPUTE: save incoming ND h0[head] guarded on pairBegin == 0 (respecting stateVFirst!)
        if (args->recomputeH0Base != 0ULL) {
            if (pairBeginA == 0U) {
                StoreStateNd(reinterpret_cast<GM_ADDR>(args->recomputeH0Base + static_cast<uint64_t>(headA) * kStateBytes),
                             h0SrcA != nullptr ? FwdUbMap::kDsDhUbA : FwdUbMap::kDsHUbA,
                             FwdUbMap::kDsWhUbA, lane, vFirst);
            }
            if (pairBeginB == 0U) {
                StoreStateNd(reinterpret_cast<GM_ADDR>(args->recomputeH0Base + static_cast<uint64_t>(headB) * kStateBytes),
                             h0SrcB != nullptr ? FwdUbMap::kDsDhUbB : FwdUbMap::kDsHUbB,
                             FwdUbMap::kDsWhUbA, lane, vFirst);
            }
        }
        if (h0SrcA != nullptr) {
            ConvertStateNdToNz(FwdUbMap::kDsHUbA, FwdUbMap::kDsDhUbA);
        }
        if (h0SrcB != nullptr) {
            ConvertStateNdToNz(FwdUbMap::kDsHUbB, FwdUbMap::kDsDhUbB);
        }
    } else {
        GlobalTensor<float> gHa, gHb;
        gHa.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(haScratchLane));
        gHb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hbScratchLane));
        DataCopy(UbT<float>(FwdUbMap::kDsHUbA, kLaneElems), gHa, kLaneElems);
        DataCopy(UbT<float>(FwdUbMap::kDsHUbB, kLaneElems), gHb, kLaneElems);
        PipeBarrier<PIPE_ALL>();
    }

    // Lane 0 pre-zeroes top-right [32, 32] of Aqk_64 in all 4 L1 banks before SendCube<kHReadyA>()!
    if (lane == 0U) {
        ZeroAqk64TopRightL1(FwdUbMap::kDsWhUbA, 4U);
    }

    PackStateNzToL1(FwdUbMap::kDsHUbA, FwdUbMap::kDsHPackUbA, FwdL1Map::kDsHL1A, lane);
    SendCubeMte3<FwdFlags::kHReadyA>();
    PackStateNzToL1(FwdUbMap::kDsHUbB, FwdUbMap::kDsHPackUbB, FwdL1Map::kDsHL1B, lane);
    SendCubeMte3<FwdFlags::kHReadyB>();

    SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::V_MTE2>(2); SetFlag<HardEvent::V_MTE2>(3);

    WaitFlag<HardEvent::V_MTE2>(0);
    PrefetchPairUb<kBypassCacheReadL2>(args, cacheBaseA, 0U, lane);
    SetFlag<HardEvent::MTE2_V>(0);

    WaitFlag<HardEvent::V_MTE2>(2);
    PrefetchPairUb<kBypassCacheReadL2>(args, cacheBaseB, 2U, lane);
    SetFlag<HardEvent::MTE2_V>(2);

    for (uint32_t pi = 0U; pi < numPairs; ++pi) {
        const uint32_t bA = pi & 1U;
        const uint32_t bB = 2U + (pi & 1U);
        const uint32_t prefBaseA = FwdUbMap::kDsPrefetchBaseUb + bA * FwdUbMap::kDsPrefetchStride;
        const uint32_t prefBaseB = FwdUbMap::kDsPrefetchBaseUb + bB * FwdUbMap::kDsPrefetchStride;
        const bool isLast = (pi + 1U == numPairs);

        // Prefetch next pair into alternate banks while Cube runs Phase 1A/1B
        if (!isLast) {
            const uint32_t nbA = 1U - bA;
            WaitFlag<HardEvent::V_MTE2>(nbA);
            PrefetchPairUb<kBypassCacheReadL2>(args, cacheBaseA + pi + 1U, nbA, lane);
            SetFlag<HardEvent::MTE2_V>(nbA);

            const uint32_t nbB = 2U + (1U - (pi & 1U));
            WaitFlag<HardEvent::V_MTE2>(nbB);
            PrefetchPairUb<kBypassCacheReadL2>(args, cacheBaseB + pi + 1U, nbB, lane);
            SetFlag<HardEvent::MTE2_V>(nbB);
        }

        // Phase 1A -> ComputeZ_A
        WaitFlag<HardEvent::MTE2_V>(bA);
        WaitCubeV<FwdFlags::kWhReadyA>();
        ComputeZAndPublish(FwdUbMap::kDsWhUbA, prefBaseA + FwdUbMap::kPrefOffU,
                           FwdUbMap::kDsZPackUbA, FwdL1Map::kDsZL1A, 2U, lane);
        SendCubeMte3<FwdFlags::kZReadyA>();

        // Phase 1B -> ComputeZ_B
        WaitFlag<HardEvent::MTE2_V>(bB);
        WaitCubeV<FwdFlags::kWhReadyB>();
        ComputeZAndPublish(FwdUbMap::kDsWhUbB, prefBaseB + FwdUbMap::kPrefOffU,
                           FwdUbMap::kDsZPackUbB, FwdL1Map::kDsZL1B, 2U, lane);
        SendCubeMte3<FwdFlags::kZReadyB>();

        // Phase 2A -> UpdateState_A
        WaitCubeV<FwdFlags::kDhReadyA>();
        if (!isLast) {
            UpdateStateNzAndMaybePack<true>(FwdUbMap::kDsHUbA, FwdUbMap::kDsDhUbA,
                                            prefBaseA + FwdUbMap::kPrefOffD,
                                            FwdUbMap::kDsHPackUbA, FwdL1Map::kDsHL1A, lane);
            SetFlag<HardEvent::V_MTE2>(bA);
            SendCubeMte3<FwdFlags::kHReadyA>();
        } else {
            UpdateStateNzAndMaybePack<false>(FwdUbMap::kDsHUbA, FwdUbMap::kDsDhUbA,
                                             prefBaseA + FwdUbMap::kPrefOffD,
                                             FwdUbMap::kDsHPackUbA, FwdL1Map::kDsHL1A, lane);
            SetFlag<HardEvent::V_MTE2>(bA);
        }

        // Phase 2B -> UpdateState_B
        WaitCubeV<FwdFlags::kDhReadyB>();
        if (!isLast) {
            UpdateStateNzAndMaybePack<true>(FwdUbMap::kDsHUbB, FwdUbMap::kDsDhUbB,
                                            prefBaseB + FwdUbMap::kPrefOffD,
                                            FwdUbMap::kDsHPackUbB, FwdL1Map::kDsHL1B, lane);
            SetFlag<HardEvent::V_MTE2>(bB);
            SendCubeMte3<FwdFlags::kHReadyB>();
        } else {
            UpdateStateNzAndMaybePack<false>(FwdUbMap::kDsHUbB, FwdUbMap::kDsDhUbB,
                                             prefBaseB + FwdUbMap::kPrefOffD,
                                             FwdUbMap::kDsHPackUbB, FwdL1Map::kDsHL1B, lane);
            SetFlag<HardEvent::V_MTE2>(bB);
        }
    }

    WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::V_MTE2>(2); WaitFlag<HardEvent::V_MTE2>(3);
    PipeBarrier<PIPE_ALL>();

    if (finalOutA != nullptr || outgoingA != nullptr) {
        ConvertStateNzToNd(FwdUbMap::kDsDhUbA, FwdUbMap::kDsHUbA);
        if (finalOutA != nullptr) {
            StoreStateNd(finalOutA, FwdUbMap::kDsDhUbA, FwdUbMap::kDsWhUbA, lane, vFirst);
        }
        if (outgoingA != nullptr) {
            StoreStateNd(outgoingA, FwdUbMap::kDsDhUbA, FwdUbMap::kDsWhUbA, lane, false);
        }
    } else if (saveStateForResume) {
        GlobalTensor<float> gHa;
        gHa.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(haScratchLane));
        DataCopy(gHa, UbT<float>(FwdUbMap::kDsHUbA, kLaneElems), kLaneElems);
    }

    if (finalOutB != nullptr || outgoingB != nullptr) {
        ConvertStateNzToNd(FwdUbMap::kDsDhUbB, FwdUbMap::kDsHUbB);
        if (finalOutB != nullptr) {
            StoreStateNd(finalOutB, FwdUbMap::kDsDhUbB, FwdUbMap::kDsWhUbA, lane, vFirst);
        }
        if (outgoingB != nullptr) {
            StoreStateNd(outgoingB, FwdUbMap::kDsDhUbB, FwdUbMap::kDsWhUbA, lane, false);
        }
    } else if (saveStateForResume) {
        GlobalTensor<float> gHb;
        gHb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hbScratchLane));
        DataCopy(gHb, UbT<float>(FwdUbMap::kDsHUbB, kLaneElems), kLaneElems);
    }
    IntraCoreFenceV2();
#else
    (void)args; (void)coreId; (void)lane;
    (void)headA; (void)pairBeginA; (void)cacheBaseA; (void)h0SrcA; (void)finalOutA;
    (void)headB; (void)pairBeginB; (void)cacheBaseB; (void)h0SrcB; (void)finalOutB;
    (void)numPairs; (void)isFirstTile; (void)saveStateForResume;
    (void)h0AIsExternal; (void)h0BIsExternal; (void)outgoingA; (void)outgoingB;
#endif
}

// ============================================================================
// Core Primitive 3C: V-ColSplit Single-Head 3-Zone FwdTile Step (H_L[128,64] || H_R[128,64])
//   - Breaks the single-head 133-tick recurrence lock -> MIN_II = 96 (-27.8% faster)!
//   - Shared W/Q/K/Aqk loaded ONCE into L1/L0A per Pair64; 130/248 KiB UB, 224/512 KiB L1, 128/256 KiB L0C.
//   - Contiguous [0..32K) UB state [H_L | H_R] is 100% layout-compatible with RunFwdTileSingleRange odd tails!
// ============================================================================
template <bool kBypassCacheReadL2>
__aicore__ inline __attribute__((always_inline)) void RunFwdTileVColSplitStep(
    const __gm__ FwdTileArgs* args,
    uint32_t coreId,
    uint32_t lane,
    uint32_t head,
    uint32_t pairBegin,
    uint64_t cacheBase,
    uint32_t numPairs,
    bool isFirstTile,
    bool saveStateForResume,
    uint32_t scratchSlot,
    GM_ADDR h0Src,
    GM_ADDR finalOut,
    bool h0IsExternal = true,
    GM_ADDR outgoing = nullptr)
{
    if (numPairs == 0U) {
        return;
    }
#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)isFirstTile; (void)saveStateForResume; (void)scratchSlot;
    (void)h0Src; (void)finalOut; (void)h0IsExternal; (void)outgoing;
    using namespace AscendC;
    using namespace DetailFwd;

    InitCubeSprFwd();

    const uint32_t seqLen        = args->seqLen;
    const uint64_t outHeadStride = args->outHeadStride;
    const uint32_t outRowStride  = args->outRowStride;

    const auto hL1L   = L1<bfloat16_t>(FwdVColL1Map::kVcHL1L);
    const auto hL1R   = L1<bfloat16_t>(FwdVColL1Map::kVcHL1R);
    const auto zL1L   = L1<bfloat16_t>(FwdVColL1Map::kVcZL1L);
    const auto zL1R   = L1<bfloat16_t>(FwdVColL1Map::kVcZL1R);
    const auto aW64   = L0a<bfloat16_t>(0U);
    const auto aQ64   = L0a<bfloat16_t>(16U * 1024U);
    const auto aK64   = L0a<bfloat16_t>(32U * 1024U);
    const auto aAqk64 = L0a<bfloat16_t>(48U * 1024U);
    const auto bHL    = L0b<bfloat16_t>(0U);
    const auto bHR    = L0b<bfloat16_t>(16U * 1024U);
    const auto bZL    = L0b<bfloat16_t>(32U * 1024U);
    const auto bZR    = L0b<bfloat16_t>(40U * 1024U);
    const auto whL    = L0c<float>(FwdVColL0CMap::kWhL);
    const auto oL     = L0c<float>(FwdVColL0CMap::kOL);
    const auto dhL    = L0c<float>(FwdVColL0CMap::kDhL);
    const auto whR    = L0c<float>(FwdVColL0CMap::kWhR);
    const auto oR     = L0c<float>(FwdVColL0CMap::kOR);
    const auto dhR    = L0c<float>(FwdVColL0CMap::kDhR);

    MmadParams mmWhV64{kPairRows, 64U, kDim, 0, false, true};       mmWhV64.disableGemv = true;
    MmadParams mmOV64Init{kPairRows, 64U, kDim, 0, false, true};    mmOV64Init.disableGemv = true;
    MmadParams mmDhV64{kDim, 64U, kPairRows, 0, false, true};       mmDhV64.disableGemv = true;
    MmadParams mmOV64Acc{kPairRows, 64U, kPairRows, 0, false, false}; mmOV64Acc.disableGemv = true;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWhV64;
    fixWhV64.nSize = 64U; fixWhV64.mSize = kPairRows;
    fixWhV64.srcStride = kPairRows; fixWhV64.dstStride = 64U;
    fixWhV64.params.ndNum = 1; fixWhV64.dualDstCtl = 1; fixWhV64.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDhV64;
    fixDhV64.nSize = 64U; fixDhV64.mSize = kDim;
    fixDhV64.srcStride = kDim; fixDhV64.dstStride = kDim << 3;
    fixDhV64.quantPre = QuantMode_t::NoQuant; fixDhV64.dualDstCtl = 1; fixDhV64.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOutV64;
    fixOutV64.nSize = 64U; fixOutV64.mSize = kPairRows;
    fixOutV64.srcStride = kPairRows; fixOutV64.dstStride = outRowStride;
    fixOutV64.quantPre = QuantMode_t::F322BF16; fixOutV64.params.ndNum = 1;

    SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(2);
    SetFlag<HardEvent::FIX_M>(3); SetFlag<HardEvent::FIX_M>(4); SetFlag<HardEvent::FIX_M>(5);
    SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_MTE1>(1);

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    PrefetchPairL1<kBypassCacheReadL2>(args, cacheBase, 0U);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    for (uint32_t pi = 0U; pi < numPairs; ++pi) {
        const uint32_t b    = pi & 1U;
        const uint32_t base = FwdL1Map::kDsBankBaseL1 + b * FwdL1Map::kBankStrideL1;

        // --- Phase 1L: load shared W/Q once + H_L -> WH_L & O_L_init ---
        WaitFlag<HardEvent::MTE2_MTE1>(b);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadData(aW64, L1<bfloat16_t>(base + FwdL1Map::kOffW64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        LoadData(aQ64, L1<bfloat16_t>(base + FwdL1Map::kOffQbar64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        WaitLanesMte1<FwdFlags::kHReadyA>();
        LoadData(bHL, hL1L, LoadData2DParamsV2{0, 0, 8, 4, 8, 4, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(0);
        Mmad(whL, aW64, bHL, mmWhV64);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(FwdVColUbMap::kVcWhUbL, kChunkRows * 64U), whL, fixWhV64);
        SetFlag<HardEvent::FIX_M>(0);
        SendLanesFix<FwdFlags::kWhReadyA>();

        WaitFlag<HardEvent::FIX_M>(1);
        Mmad(oL, aQ64, bHL, mmOV64Init);

        // --- Phase 1R: reuse W/Q in L0A + H_R -> WH_R & O_R_init (overlaps AIV ComputeZ_L!) ---
        WaitLanesMte1<FwdFlags::kHReadyB>();
        LoadData(bHR, hL1R, LoadData2DParamsV2{0, 0, 8, 4, 8, 4, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(3);
        Mmad(whR, aW64, bHR, mmWhV64);
        SetFlag<HardEvent::M_FIX>(3);
        WaitFlag<HardEvent::M_FIX>(3);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(FwdVColUbMap::kVcWhUbR, kChunkRows * 64U), whR, fixWhV64);
        SetFlag<HardEvent::FIX_M>(3);
        SendLanesFix<FwdFlags::kWhReadyB>();

        WaitFlag<HardEvent::FIX_M>(4);
        Mmad(oR, aQ64, bHR, mmOV64Init);
        SetFlag<HardEvent::M_MTE1>(0);

        // --- Phase 2L: load shared K/Aqk once, prefetch pi+1, Z_L -> DH_L & O_L_acc & Out_L ---
        WaitFlag<HardEvent::M_MTE1>(1);
        LoadData(aK64, L1<bfloat16_t>(base + FwdL1Map::kOffKbar64), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        LoadData(aAqk64, L1<bfloat16_t>(base + FwdL1Map::kOffAqk64), LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(b);
        if (pi + 1U < numPairs) {
            const uint32_t nb = 1U - b;
            WaitFlag<HardEvent::MTE1_MTE2>(nb);
            PrefetchPairL1<kBypassCacheReadL2>(args, cacheBase + pi + 1U, nb);
            SetFlag<HardEvent::MTE2_MTE1>(nb);
        }
        WaitLanesMte1<FwdFlags::kZReadyA>();
        LoadData(bZL, zL1L, LoadData2DParamsV2{0, 0, 4, 4, 4, 4, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(2);
        Mmad(dhL, aK64, bZL, mmDhV64);
        SetFlag<HardEvent::M_FIX>(2);
        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(FwdVColUbMap::kVcDhUbL, FwdVColUbMap::kLaneRows * 64U), dhL, fixDhV64);
        SetFlag<HardEvent::FIX_M>(2);
        SendLanesFix<FwdFlags::kDhReadyA>();

        Mmad(oL, aAqk64, bZL, mmOV64Acc);
        SetFlag<HardEvent::M_FIX>(1);
        WaitFlag<HardEvent::M_FIX>(1);
        const uint32_t row = (pairBegin + pi) * kPairRows;
        const uint32_t rem = (row < seqLen) ? (seqLen - row) : 0U;
        const uint32_t val = (rem < kPairRows) ? rem : kPairRows;
        if (val > 0U) {
            fixOutV64.mSize = static_cast<uint16_t>(val);
            GlobalTensor<bfloat16_t> outGmL;
            const uint64_t outOff = static_cast<uint64_t>(head) * outHeadStride +
                                    static_cast<uint64_t>(row) * outRowStride;
            outGmL.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->outputBase) + outOff);
            outGmL.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGmL, oL, fixOutV64);
        }
        SetFlag<HardEvent::FIX_M>(1);

        // --- Phase 2R: reuse K/Aqk in L0A + Z_R -> DH_R & O_R_acc & Out_R (overlaps AIV UpdateState_L!) ---
        WaitLanesMte1<FwdFlags::kZReadyB>();
        LoadData(bZR, zL1R, LoadData2DParamsV2{0, 0, 4, 4, 4, 4, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(5);
        Mmad(dhR, aK64, bZR, mmDhV64);
        SetFlag<HardEvent::M_FIX>(5);
        WaitFlag<HardEvent::M_FIX>(5);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(FwdVColUbMap::kVcDhUbR, FwdVColUbMap::kLaneRows * 64U), dhR, fixDhV64);
        SetFlag<HardEvent::FIX_M>(5);
        SendLanesFix<FwdFlags::kDhReadyB>();

        Mmad(oR, aAqk64, bZR, mmOV64Acc);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(4);
        WaitFlag<HardEvent::M_FIX>(4);
        if (val > 0U) {
            fixOutV64.mSize = static_cast<uint16_t>(val);
            GlobalTensor<bfloat16_t> outGmR;
            const uint64_t outOff = static_cast<uint64_t>(head) * outHeadStride +
                                    static_cast<uint64_t>(row) * outRowStride + 64ULL;
            outGmR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->outputBase) + outOff);
            outGmR.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGmR, oR, fixOutV64);
        }
        SetFlag<HardEvent::FIX_M>(4);
    }

    WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::FIX_M>(3); WaitFlag<HardEvent::FIX_M>(4); WaitFlag<HardEvent::FIX_M>(5);
    WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(1);
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailFwd;
    constexpr uint32_t kLaneElems = FwdVColUbMap::kLaneRows * kDim; // 8,192 FP32 = 32 KiB ([H_L | H_R])

    const uint64_t coreScratch = args->fwdScratchBase + static_cast<uint64_t>(coreId) * kFwdCoreScratchBytes;
    const uint64_t slotOff     = (scratchSlot == 0U) ? kFwdCoreHaOff : kFwdCoreHbOff;
    GM_ADDR hScratchLane = reinterpret_cast<GM_ADDR>(coreScratch + slotOff + lane * kLaneElems * sizeof(float));
    const bool vFirst = (args->stateVFirst != 0U);

    // Initialize or reload contiguous [0..32K) H = [H_L (0..16K) | H_R (16..32K)] FP32 NZ
    if (isFirstTile) {
        if (h0Src != nullptr) {
            LoadInitStateNd(h0Src, FwdVColUbMap::kVcDhUbL, FwdVColUbMap::kVcWhUbL, lane, vFirst && h0IsExternal);
            if (args->recomputeH0Base != 0ULL && pairBegin == 0U) {
                GM_ADDR h0Save = reinterpret_cast<GM_ADDR>(args->recomputeH0Base + static_cast<uint64_t>(head) * kStateBytes);
                StoreStateNd(h0Save, FwdVColUbMap::kVcDhUbL, FwdVColUbMap::kVcWhUbL, lane, vFirst);
            }
            ConvertStateNdToNz(FwdVColUbMap::kVcHUbL, FwdVColUbMap::kVcDhUbL);
        } else {
            Duplicate(UbT<float>(FwdVColUbMap::kVcHUbL, kLaneElems), 0.0f, kLaneElems);
            PipeBarrier<PIPE_ALL>();
            if (args->recomputeH0Base != 0ULL && pairBegin == 0U) {
                GM_ADDR h0Save = reinterpret_cast<GM_ADDR>(args->recomputeH0Base + static_cast<uint64_t>(head) * kStateBytes);
                StoreStateNd(h0Save, FwdVColUbMap::kVcHUbL, FwdVColUbMap::kVcWhUbL, lane, vFirst);
            }
        }
    } else {
        GlobalTensor<float> gH;
        gH.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hScratchLane));
        DataCopy(UbT<float>(FwdVColUbMap::kVcHUbL, kLaneElems), gH, kLaneElems);
        PipeBarrier<PIPE_ALL>();
    }

    // Zero top-right [32,32] of Aqk64 in L1 banks 0..1 on lane 0, and trailing 256B pad of zTmpNd
    if (lane == 0U) {
        ZeroAqk64TopRightL1(FwdVColUbMap::kVcWhUbL, 2U);
    }
    Duplicate(UbT<uint16_t>(FwdVColUbMap::kVcZTmpUb + kChunkRows * 64U * sizeof(bfloat16_t), 128U),
              static_cast<uint16_t>(0U), 128U);
    PipeBarrier<PIPE_ALL>();

    PackStateNzHalfToL1(FwdVColUbMap::kVcHUbL, FwdVColUbMap::kVcHPackUbL, FwdVColL1Map::kVcHL1L, lane);
    SendCubeMte3<FwdFlags::kHReadyA>();
    PackStateNzHalfToL1(FwdVColUbMap::kVcHUbR, FwdVColUbMap::kVcHPackUbR, FwdVColL1Map::kVcHL1R, lane);
    SendCubeMte3<FwdFlags::kHReadyB>();

    SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::V_MTE2>(0);
    PrefetchPairUbV64<kBypassCacheReadL2>(args, cacheBase, 0U, lane);
    SetFlag<HardEvent::MTE2_V>(0);

    for (uint32_t pi = 0U; pi < numPairs; ++pi) {
        const uint32_t b        = pi & 1U;
        const uint32_t prefBase = FwdVColUbMap::kVcPrefetchBaseUb + b * FwdVColUbMap::kVcPrefetchStride;
        const bool isLast       = (pi + 1U == numPairs);

        if (!isLast) {
            const uint32_t nb = 1U - b;
            WaitFlag<HardEvent::V_MTE2>(nb);
            PrefetchPairUbV64<kBypassCacheReadL2>(args, cacheBase + pi + 1U, nb, lane);
            SetFlag<HardEvent::MTE2_V>(nb);
        }

        // Phase 1L -> ComputeZ_L
        WaitFlag<HardEvent::MTE2_V>(b);
        WaitCubeV<FwdFlags::kWhReadyA>();
        ComputeZAndPublishV64(FwdVColUbMap::kVcWhUbL, prefBase + FwdVColUbMap::kPrefOffUL,
                              FwdVColUbMap::kVcZTmpUb, FwdVColUbMap::kVcZPackUbL, FwdVColL1Map::kVcZL1L, lane);
        SendCubeMte3<FwdFlags::kZReadyA>();

        // Phase 1R -> ComputeZ_R
        WaitCubeV<FwdFlags::kWhReadyB>();
        ComputeZAndPublishV64(FwdVColUbMap::kVcWhUbR, prefBase + FwdVColUbMap::kPrefOffUR,
                              FwdVColUbMap::kVcZTmpUb, FwdVColUbMap::kVcZPackUbR, FwdVColL1Map::kVcZL1R, lane);
        SendCubeMte3<FwdFlags::kZReadyB>();

        // Phase 2L -> UpdateState_L (keep bank b live for R decay d_64)
        WaitCubeV<FwdFlags::kDhReadyA>();
        if (!isLast) {
            UpdateStateNzAndMaybePackV64<true>(FwdVColUbMap::kVcHUbL, FwdVColUbMap::kVcDhUbL,
                                               prefBase + FwdVColUbMap::kPrefOffD,
                                               FwdVColUbMap::kVcHPackUbL, FwdVColL1Map::kVcHL1L, lane);
            SendCubeMte3<FwdFlags::kHReadyA>();
        } else {
            UpdateStateNzAndMaybePackV64<false>(FwdVColUbMap::kVcHUbL, FwdVColUbMap::kVcDhUbL,
                                                prefBase + FwdVColUbMap::kPrefOffD,
                                                FwdVColUbMap::kVcHPackUbL, FwdVColL1Map::kVcHL1L, lane);
        }

        // Phase 2R -> UpdateState_R & release bank b
        WaitCubeV<FwdFlags::kDhReadyB>();
        if (!isLast) {
            UpdateStateNzAndMaybePackV64<true>(FwdVColUbMap::kVcHUbR, FwdVColUbMap::kVcDhUbR,
                                               prefBase + FwdVColUbMap::kPrefOffD,
                                               FwdVColUbMap::kVcHPackUbR, FwdVColL1Map::kVcHL1R, lane);
            SetFlag<HardEvent::V_MTE2>(b);
            SendCubeMte3<FwdFlags::kHReadyB>();
        } else {
            UpdateStateNzAndMaybePackV64<false>(FwdVColUbMap::kVcHUbR, FwdVColUbMap::kVcDhUbR,
                                                prefBase + FwdVColUbMap::kPrefOffD,
                                                FwdVColUbMap::kVcHPackUbR, FwdVColL1Map::kVcHL1R, lane);
            SetFlag<HardEvent::V_MTE2>(b);
        }
    }

    WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
    PipeBarrier<PIPE_ALL>();

    if (finalOut != nullptr || outgoing != nullptr) {
        ConvertStateNzToNd(FwdVColUbMap::kVcDhUbL, FwdVColUbMap::kVcHUbL);
        if (finalOut != nullptr) {
            StoreStateNd(finalOut, FwdVColUbMap::kVcDhUbL, FwdVColUbMap::kVcWhUbL, lane, vFirst);
        }
        if (outgoing != nullptr) {
            StoreStateNd(outgoing, FwdVColUbMap::kVcDhUbL, FwdVColUbMap::kVcWhUbL, lane, false);
        }
    } else if (saveStateForResume) {
        GlobalTensor<float> gH;
        gH.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hScratchLane));
        DataCopy(gH, UbT<float>(FwdVColUbMap::kVcHUbL, kLaneElems), kLaneElems);
    }
    IntraCoreFenceV2();
#else
    (void)args; (void)coreId; (void)lane; (void)head; (void)pairBegin; (void)cacheBase;
    (void)numPairs; (void)isFirstTile; (void)saveStateForResume; (void)scratchSlot;
    (void)h0Src; (void)finalOut; (void)h0IsExternal; (void)outgoing;
#endif
}

// ============================================================================
// Core Primitive 3B: Single-Stream 3-Zone FwdTile Range (Full Pairs + Optional Odd Chunk32 Tail)
//   - Handles single heads (e.g. odd H, tail waves, Rank0 single-head ring)
//     and trailing odd Chunk32 (T=65, 8224, arbitrary validRows 1..32).
//   - scratchSlot: 0 -> H_A slot, 1 -> H_B slot in core L2 state spill.
// ============================================================================
template <bool kBypassCacheReadL2>
__aicore__ inline __attribute__((always_inline)) void RunFwdTileSingleRange(
    const __gm__ FwdTileArgs* args,
    uint32_t coreId,
    uint32_t lane,
    uint32_t head,
    uint32_t pairBegin,
    uint64_t cacheBase,
    uint32_t numFullPairs,
    bool hasOddTailChunk,
    bool isFirstTile,
    bool saveStateForResume,
    uint32_t scratchSlot,
    GM_ADDR h0Src,
    GM_ADDR finalOut,
    bool h0IsExternal = true,
    bool finalIsExternal = true,
    GM_ADDR outgoing = nullptr)
{
    if (numFullPairs == 0U && !hasOddTailChunk) {
        return;
    }

#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)isFirstTile; (void)saveStateForResume;
    (void)scratchSlot; (void)h0Src; (void)finalOut; (void)h0IsExternal; (void)finalIsExternal; (void)outgoing;
    using namespace AscendC;
    using namespace DetailFwd;

    InitCubeSprFwd();
    const auto aW64   = L0a<bfloat16_t>(FwdL0Map::kAW64);
    const auto aQ64   = L0a<bfloat16_t>(FwdL0Map::kAQ64);
    const auto aAqk64 = L0a<bfloat16_t>(FwdL0Map::kAAqk64);
    const auto aK64   = L0a<bfloat16_t>(FwdL0Map::kAK64);
    const auto bH     = L0b<bfloat16_t>(FwdL0Map::kBH);
    const auto bZ     = L0b<bfloat16_t>(FwdL0Map::kBZ);

    const auto whA = L0c<float>(FwdL0Map::kWhA);
    const auto oA  = L0c<float>(FwdL0Map::kOA);
    const auto dhA = L0c<float>(FwdL0Map::kDhA);
    const auto hL1A = L1<bfloat16_t>(FwdL1Map::kDsHL1A);
    const auto zL1A = L1<bfloat16_t>(FwdL1Map::kDsZL1A);

    const uint32_t seqLen        = args->seqLen;
    const uint64_t outHeadStride = args->outHeadStride;
    const uint64_t outRowStride  = args->outRowStride;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDh;
    fixDh.nSize = kDim; fixDh.mSize = kDim;
    fixDh.srcStride = kDim; fixDh.dstStride = kDim << 3;
    fixDh.quantPre = QuantMode_t::NoQuant; fixDh.dualDstCtl = 1; fixDh.subBlockId = false;

    // Part 1: Full Pair64 loop
    if (numFullPairs > 0U) {
        MmadParams mmWh64{kPairRows, kDim, kDim, 0, false, true}; mmWh64.disableGemv = true;
        MmadParams mmO64Init{kPairRows, kDim, kDim, 0, false, true}; mmO64Init.disableGemv = true;
        MmadParams mmDh64{kDim, kDim, kPairRows, 0, false, true}; mmDh64.disableGemv = true;
        MmadParams mmO64Acc{kPairRows, kDim, kPairRows, 0, false, false}; mmO64Acc.disableGemv = true;

        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWh64;
        fixWh64.nSize = kDim; fixWh64.mSize = kPairRows;
        fixWh64.srcStride = kPairRows; fixWh64.dstStride = kDim;
        fixWh64.params.ndNum = 1; fixWh64.dualDstCtl = 1; fixWh64.subBlockId = false;

        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOut64;
        fixOut64.nSize = kDim; fixOut64.mSize = kPairRows;
        fixOut64.srcStride = kPairRows; fixOut64.dstStride = args->outRowStride;
        fixOut64.params.ndNum = 1; fixOut64.quantPre = QuantMode_t::F322BF16;

        SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(2);
        SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_MTE1>(1);

        WaitFlag<HardEvent::MTE1_MTE2>(0);
        PrefetchPairL1<kBypassCacheReadL2>(args, cacheBase, 0U);
        SetFlag<HardEvent::MTE2_MTE1>(0);

        for (uint32_t pi = 0U; pi < numFullPairs; ++pi) {
            const uint32_t b    = pi & 1U;
            const uint32_t base = FwdL1Map::kDsBankBaseL1 + b * FwdL1Map::kBankStrideL1;

            WaitFlag<HardEvent::MTE2_MTE1>(b);
            WaitFlag<HardEvent::M_MTE1>(0);
            LoadData(aW64, L1<bfloat16_t>(base + FwdL1Map::kOffW64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
            LoadData(aQ64, L1<bfloat16_t>(base + FwdL1Map::kOffQbar64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
            WaitLanesMte1<FwdFlags::kHReadyA>();
            LoadData(bH, hL1A, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(0);
            Mmad(whA, aW64, bH, mmWh64);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(FwdUbMap::kDsWhUbA, kChunkRows * kDim), whA, fixWh64);
            SetFlag<HardEvent::FIX_M>(0);
            SendLanesFix<FwdFlags::kWhReadyA>();

            WaitFlag<HardEvent::FIX_M>(1);
            Mmad(oA, aQ64, bH, mmO64Init);
            SetFlag<HardEvent::M_MTE1>(0);

            WaitFlag<HardEvent::M_MTE1>(1);
            LoadData(aK64, L1<bfloat16_t>(base + FwdL1Map::kOffKbar64), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            LoadData(aAqk64, L1<bfloat16_t>(base + FwdL1Map::kOffAqk64), LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
            SetFlag<HardEvent::MTE1_MTE2>(b);
            if (pi + 1U < numFullPairs) {
                const uint32_t nb = 1U - b;
                WaitFlag<HardEvent::MTE1_MTE2>(nb);
                PrefetchPairL1<kBypassCacheReadL2>(args, cacheBase + pi + 1U, nb);
                SetFlag<HardEvent::MTE2_MTE1>(nb);
            }
            WaitLanesMte1<FwdFlags::kZReadyA>();
            LoadData(bZ, zL1A, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::MTE1_M>(1);

            WaitFlag<HardEvent::FIX_M>(2);
            Mmad(dhA, aK64, bZ, mmDh64);
            SetFlag<HardEvent::M_FIX>(2);
            WaitFlag<HardEvent::M_FIX>(2);
            Fixpipe<float, float, kFixNzUb>(UbDst<float>(FwdUbMap::kDsDhUbA, FwdUbMap::kLaneRows * kDim), dhA, fixDh);
            SetFlag<HardEvent::FIX_M>(2);
            SendLanesFix<FwdFlags::kDhReadyA>();

            Mmad(oA, aAqk64, bZ, mmO64Acc);
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_FIX>(1);
            WaitFlag<HardEvent::M_FIX>(1);
            {
                const uint32_t row = (pairBegin + pi) * kPairRows;
                const uint32_t rem = (row < seqLen) ? (seqLen - row) : 0U;
                const uint32_t val = (rem < kPairRows) ? rem : kPairRows;
                if (val > 0U) {
                    fixOut64.mSize = static_cast<uint16_t>(val);
                    GlobalTensor<bfloat16_t> outGm;
                    const uint64_t outOff = static_cast<uint64_t>(head) * outHeadStride +
                                            static_cast<uint64_t>(row) * outRowStride;
                    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->outputBase) + outOff);
                    outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGm, oA, fixOut64);
                }
            }
            SetFlag<HardEvent::FIX_M>(1);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::FIX_M>(2);
        WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(1);
    }

    // Part 2: Optional trailing odd Chunk32 (validRows in 1..32, e.g., T=65, 8224)
    if (hasOddTailChunk) {
        const uint32_t base = FwdL1Map::kDsBankBaseL1;
        PrefetchChunk32L1<kBypassCacheReadL2>(args, cacheBase + numFullPairs, 0U);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);

        LoadData(aW64, L1<bfloat16_t>(base + FwdL1Map::kOffW64), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
        LoadData(aQ64, L1<bfloat16_t>(base + FwdL1Map::kOffQbar64), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
        LoadData(aAqk64, L1<bfloat16_t>(base + FwdL1Map::kOffAqk64), LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
        LoadData(aK64, L1<bfloat16_t>(base + FwdL1Map::kOffKbar64), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
        WaitLanesMte1<FwdFlags::kHReadyA>();
        LoadData(bH, hL1A, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        MmadParams mmWh32{kChunkRows, kDim, kDim, 0, false, true}; mmWh32.disableGemv = true;
        MmadParams mmO32Init{kChunkRows, kDim, kDim, 0, false, true}; mmO32Init.disableGemv = true;
        MmadParams mmDh32{kDim, kDim, kChunkRows, 0, false, true}; mmDh32.disableGemv = true;
        MmadParams mmO32Acc{kChunkRows, kDim, kChunkRows, 0, false, false}; mmO32Acc.disableGemv = true;

        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWh32;
        fixWh32.nSize = kDim; fixWh32.mSize = kChunkRows;
        fixWh32.srcStride = kChunkRows; fixWh32.dstStride = kDim;
        fixWh32.params.ndNum = 1; fixWh32.dualDstCtl = 1; fixWh32.subBlockId = false;

        Mmad(whA, aW64, bH, mmWh32);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(FwdUbMap::kDsWhUbA, kHalfChunkRows * kDim), whA, fixWh32);
        SendLanesFix<FwdFlags::kWhReadyA>();

        Mmad(oA, aQ64, bH, mmO32Init);
        WaitLanesMte1<FwdFlags::kZReadyA>();
        LoadData(bZ, zL1A, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        Mmad(dhA, aK64, bZ, mmDh32);
        SetFlag<HardEvent::M_FIX>(2);
        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(FwdUbMap::kDsDhUbA, FwdUbMap::kLaneRows * kDim), dhA, fixDh);
        SendLanesFix<FwdFlags::kDhReadyA>();

        PipeBarrier<PIPE_M>();
        Mmad(oA, aAqk64, bZ, mmO32Acc);
        SetFlag<HardEvent::M_FIX>(1);
        WaitFlag<HardEvent::M_FIX>(1);
        const uint32_t row = (pairBegin + numFullPairs) * kPairRows;
        const uint32_t rem = (row < seqLen) ? (seqLen - row) : 0U;
        const uint32_t val = (rem < kChunkRows) ? rem : kChunkRows;
        if (val > 0U) {
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOut32;
            fixOut32.nSize = kDim; fixOut32.mSize = static_cast<uint16_t>(val);
            fixOut32.srcStride = kChunkRows; fixOut32.dstStride = args->outRowStride;
            fixOut32.params.ndNum = 1; fixOut32.quantPre = QuantMode_t::F322BF16;
            GlobalTensor<bfloat16_t> outGm;
            const uint64_t outOff = static_cast<uint64_t>(head) * outHeadStride +
                                    static_cast<uint64_t>(row) * outRowStride;
            outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->outputBase) + outOff);
            outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGm, oA, fixOut32);
        }
    }
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailFwd;
    constexpr uint32_t kLaneElems = FwdUbMap::kLaneRows * kDim;
    const uint64_t coreScratch = args->fwdScratchBase + static_cast<uint64_t>(coreId) * kFwdCoreScratchBytes;
    const uint32_t slotOff     = (scratchSlot == 0U) ? kFwdCoreHaOff : kFwdCoreHbOff;
    GM_ADDR hScratchLane = reinterpret_cast<GM_ADDR>(coreScratch + slotOff + lane * kLaneElems * sizeof(float));

    const bool vFirst = (args->stateVFirst != 0U);
    if (isFirstTile) {
        if (h0Src != nullptr) {
            LoadInitStateNd(h0Src, FwdUbMap::kDsDhUbA, FwdUbMap::kDsWhUbA, lane, vFirst && h0IsExternal);
        } else {
            Duplicate(UbT<float>(FwdUbMap::kDsHUbA, kLaneElems), 0.0f, kLaneElems);
            PipeBarrier<PIPE_ALL>();
        }
        if (args->recomputeH0Base != 0ULL && pairBegin == 0U) {
            StoreStateNd(reinterpret_cast<GM_ADDR>(args->recomputeH0Base + static_cast<uint64_t>(head) * kStateBytes),
                         h0Src != nullptr ? FwdUbMap::kDsDhUbA : FwdUbMap::kDsHUbA,
                         FwdUbMap::kDsWhUbA, lane, vFirst);
        }
        if (h0Src != nullptr) {
            ConvertStateNdToNz(FwdUbMap::kDsHUbA, FwdUbMap::kDsDhUbA);
        }
    } else {
        GlobalTensor<float> gH;
        gH.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hScratchLane));
        DataCopy(UbT<float>(FwdUbMap::kDsHUbA, kLaneElems), gH, kLaneElems);
        PipeBarrier<PIPE_ALL>();
    }

    if (lane == 0U && numFullPairs > 0U) {
        ZeroAqk64TopRightL1(FwdUbMap::kDsWhUbA, 2U);
    }

    PackStateNzToL1(FwdUbMap::kDsHUbA, FwdUbMap::kDsHPackUbA, FwdL1Map::kDsHL1A, lane);
    SendCubeMte3<FwdFlags::kHReadyA>();

    // Part 1: Full Pair64 loop
    if (numFullPairs > 0U) {
        SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(0);
        PrefetchPairUb<kBypassCacheReadL2>(args, cacheBase, 0U, lane);
        SetFlag<HardEvent::MTE2_V>(0);

        for (uint32_t pi = 0U; pi < numFullPairs; ++pi) {
            const uint32_t b = pi & 1U;
            const uint32_t prefBase = FwdUbMap::kDsPrefetchBaseUb + b * FwdUbMap::kDsPrefetchStride;
            const bool needPublishNext = (pi + 1U < numFullPairs) || hasOddTailChunk;

            if (pi + 1U < numFullPairs) {
                const uint32_t nb = 1U - b;
                WaitFlag<HardEvent::V_MTE2>(nb);
                PrefetchPairUb<kBypassCacheReadL2>(args, cacheBase + pi + 1U, nb, lane);
                SetFlag<HardEvent::MTE2_V>(nb);
            }

            WaitFlag<HardEvent::MTE2_V>(b);
            WaitCubeV<FwdFlags::kWhReadyA>();
            ComputeZAndPublish(FwdUbMap::kDsWhUbA, prefBase + FwdUbMap::kPrefOffU,
                               FwdUbMap::kDsZPackUbA, FwdL1Map::kDsZL1A, 2U, lane);
            SendCubeMte3<FwdFlags::kZReadyA>();

            WaitCubeV<FwdFlags::kDhReadyA>();
            if (needPublishNext) {
                UpdateStateNzAndMaybePack<true>(FwdUbMap::kDsHUbA, FwdUbMap::kDsDhUbA,
                                                prefBase + FwdUbMap::kPrefOffD,
                                                FwdUbMap::kDsHPackUbA, FwdL1Map::kDsHL1A, lane);
                SetFlag<HardEvent::V_MTE2>(b);
                SendCubeMte3<FwdFlags::kHReadyA>();
            } else {
                UpdateStateNzAndMaybePack<false>(FwdUbMap::kDsHUbA, FwdUbMap::kDsDhUbA,
                                                 prefBase + FwdUbMap::kPrefOffD,
                                                 FwdUbMap::kDsHPackUbA, FwdL1Map::kDsHL1A, lane);
                SetFlag<HardEvent::V_MTE2>(b);
            }
        }
        WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
    }

    // Part 2: Optional trailing odd Chunk32
    if (hasOddTailChunk) {
        const uint32_t prefBase = FwdUbMap::kDsPrefetchBaseUb;
        PrefetchChunk32Ub<kBypassCacheReadL2>(args, cacheBase + numFullPairs, 0U, lane);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        WaitCubeV<FwdFlags::kWhReadyA>();
        ComputeZAndPublish(FwdUbMap::kDsWhUbA, prefBase + FwdUbMap::kPrefOffU,
                           FwdUbMap::kDsZPackUbA, FwdL1Map::kDsZL1A, 1U, lane);
        SendCubeMte3<FwdFlags::kZReadyA>();

        WaitCubeV<FwdFlags::kDhReadyA>();
        UpdateStateNzAndMaybePack<false>(FwdUbMap::kDsHUbA, FwdUbMap::kDsDhUbA,
                                         prefBase + FwdUbMap::kPrefOffD,
                                         FwdUbMap::kDsHPackUbA, FwdL1Map::kDsHL1A, lane);
    }

    PipeBarrier<PIPE_ALL>();
    if (finalOut != nullptr || outgoing != nullptr) {
        ConvertStateNzToNd(FwdUbMap::kDsDhUbA, FwdUbMap::kDsHUbA);
        if (finalOut != nullptr) {
            StoreStateNd(finalOut, FwdUbMap::kDsDhUbA, FwdUbMap::kDsWhUbA, lane, vFirst && finalIsExternal);
        }
        if (outgoing != nullptr) {
            StoreStateNd(outgoing, FwdUbMap::kDsDhUbA, FwdUbMap::kDsWhUbA, lane, false);
        }
    } else if (saveStateForResume) {
        GlobalTensor<float> gH;
        gH.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hScratchLane));
        DataCopy(gH, UbT<float>(FwdUbMap::kDsHUbA, kLaneElems), kLaneElems);
    }
    IntraCoreFenceV2();
#else
    (void)args; (void)coreId; (void)lane; (void)head; (void)pairBegin;
    (void)cacheBase; (void)numFullPairs; (void)hasOddTailChunk; (void)isFirstTile;
    (void)saveStateForResume; (void)scratchSlot; (void)h0Src; (void)finalOut; (void)h0IsExternal; (void)finalIsExternal; (void)outgoing;
#endif
}

} // namespace KcpV2
