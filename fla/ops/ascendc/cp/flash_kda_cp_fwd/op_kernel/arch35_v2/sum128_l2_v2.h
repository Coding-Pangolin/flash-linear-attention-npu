// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Clean-Sheet V2.1 Phase 1.5: Fused 3-Zone Sum128 (Hot-L2 Quad State Summary)
//   - Replaces Asymmetric Sum64 (2x8K) with 128-token Quad (Pair 2q + Pair 2q+1) recurrence:
//       * State S ([64, 256] FP32 NZ = 64 KiB/lane) 100% UB-resident inside Super-Tile (0 S_B L2 traffic!)
//       * 2x fewer Fixpipe(dS) and UpdateState passes vs Sum64
//       * Contiguous 3-Zone H-Cube / H-AIV DMAs (7 Cube DMAs, 6 AIV DMAs / Quad, 80 KiB/Quad L1 bank)
//       * Wave 39-A Bubble A early P_B drain + Wave 58 Opt #1 (hoisted dS_1_init) +
//         Wave 58 Opt #2 (split MergeLevel2WB / MergeLevel2UBAndKA) + hoisted g0..g7 broadcasts
//   - Locked Byte Budgets (verified by static_assert):
//       * AIV UB:  213.0 / 248 KiB (<= 216 KiB target, 35 KiB headroom)
//       * Cube L1: 296.0 / 512 KiB (2 x 80 KiB double-buffered Quad banks)
//       * Cube L0A: 64.0 / 64 KiB, L0B: 64.0 / 64 KiB, L0C: 256.0 / 256 KiB
//   - Strictly 4 Hardware Mode-4 Flags (F0..F3), Wave 59 Law #2 compliant:
//       * Even {F0, F2}: ONLY AIV PIPE_MTE3 sets -> Cube PIPE_MTE1 waits
//       * Odd  {F1, F3}: ONLY Cube PIPE_FIX sets -> AIV PIPE_V waits
//   - Full feature coverage: Dual/Single heads, odd Pair64, odd Chunk32 (T=65, 8224),
//     midpoint export (SameHeadSplit2 FwdTile), halfSubOnly, GVA, stateVFirst, RECOMPUTE.
#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "cache_3zone_v2.h"

namespace KcpV2 {

// ============================================================================
// Sum128 V2.1 Strict Byte-Budget Tables (verified by static_assert)
// ============================================================================
struct Sum128UbMap {
    static constexpr uint32_t kKiB              = 1024U;
    static constexpr uint32_t kLaneRows         = kDim / 2U;                         // 64
    static constexpr uint32_t kLaneElems        = kLaneRows * kWidth;                // 16,384 FP32 (64 KiB)
    static constexpr uint32_t kLaneHalfElems    = kLaneRows * kDim;                  //  8,192 FP32 (32 KiB)
    static constexpr uint32_t kLaneHalfBytes    = kLaneHalfElems * sizeof(float);    // 32 KiB

    // [0 .. 64K): S ([16, 64, 16] FP32 NZ) — 100% UB resident across all Quads!
    static constexpr uint32_t kSUb              = 0U;
    // [64 .. 128K): Shared Cube->AIV receive / in-place BF16 staging buffer:
    //   * Init/LoadState: S_BF16 [64..96K) (32K) before kSReady
    //   * MergeLevel2WB:  W_B'   [96..105K) (9K) before kBlockReady (kWsBUb dead until kBlockReady!)
    //   * WS phase:       WS_A   [64..96K) (32K), WS_B [96..128K) (32K)
    //   * ComputeZ_B:     Z_B    [64..81K) (17K) after ComputeZ_A read WS_A, before kZBReady -> dS_0
    //   * dS phase:       dS_0   [64..96K) (32K) -> S_lo_BF16 [64..80K) in-place ascending
    //                     dS_1   [96..128K)(32K) -> S_hi_BF16 [96..112K) in-place ascending
    static constexpr uint32_t kDsUb             = 64U * kKiB;
    static constexpr uint32_t kWsAUb            = 64U * kKiB;                        // [32, 256] FP32 (32 KiB)
    static constexpr uint32_t kWsBUb            = 96U * kKiB;                        // [32, 256] FP32 (32 KiB)
    static constexpr uint32_t kWPackUb          = 96U * kKiB;                        // [33, 128] BF16 NZ padded (9 KiB)
    static constexpr uint32_t kZBPackUb         = 64U * kKiB;                        // [33, 256] BF16 NZ padded (17 KiB)
    // [128 .. 145K): Dedicated Z_A staging ([33, 256] BF16 NZ padded = 16.5 -> 17 KiB)
    static constexpr uint32_t kZAPackUb         = 128U * kKiB;
    // [145 .. 147K): Decay scratch (d_128 512 B, d_0 512 B, dTiles 512 B -> 1 KiB)
    static constexpr uint32_t kD128Ub           = 145U * kKiB;                       // [128] FP32 (512 B)
    static constexpr uint32_t kD0Ub             = 145U * kKiB + 512U;                // [128] FP32 (512 B; tail chunk/pair)
    static constexpr uint32_t kDTileUb          = 146U * kKiB;                       // [128] FP32 (deinterleaved d_B, 512 B -> 1 KiB)
    // [147 .. 213K): 2 x 33 KiB Double-Buffered Quad Banks (alternate bank also receives early P_B 32 KiB!)
    static constexpr uint32_t kQuadBankBaseUb   = 147U * kKiB;
    static constexpr uint32_t kQuadBankStrideUb = 33U * kKiB;
    static constexpr uint32_t kQOffUA           = 0U;                                // [32, 128] BF16 ND (8 KiB)
    static constexpr uint32_t kQOffUB           = 8U * kKiB;                         // [32, 128] BF16 ND (8 KiB)
    static constexpr uint32_t kQOffWB           = 16U * kKiB;                        // [32, 128] BF16 ND (8 KiB)
    static constexpr uint32_t kQOffK0           = 24U * kKiB;                        // [32, 64]  BF16 NZ (4 KiB)
    static constexpr uint32_t kQOffK1           = 28U * kKiB;                        // [32, 64]  BF16 NZ (4 KiB)
    static constexpr uint32_t kQOffDA           = 32U * kKiB;                        // [128]     FP32    (512 B)
    static constexpr uint32_t kQOffDB           = 32U * kKiB + 512U;                 // [128]     FP32    (512 B; adjacent to d_A!)
    static constexpr uint32_t kEnd              = kQuadBankBaseUb + 2U * kQuadBankStrideUb; // 213.0 KiB!

    static_assert(kDsUb == kSUb + 64U * kKiB);
    static_assert(kWsAUb == kDsUb && kWsBUb == kDsUb + 32U * kKiB);
    static_assert(kWPackUb + 33U * kDim * 2U <= kDsUb + 64U * kKiB);
    static_assert(kZBPackUb + 33U * kWidth * 2U <= kWsBUb);
    static_assert(kZAPackUb + 33U * kWidth * 2U <= kD128Ub);
    static_assert(kQOffDB == kQOffDA + kDim * sizeof(float));
    static_assert(kQOffDB + kDim * sizeof(float) == kQuadBankStrideUb);
    static_assert(kQuadBankStrideUb >= kChunkRows * kWidth * sizeof(float), "Quad bank must fit P_B (32 KiB)");
    static_assert(kEnd == 213U * 1024U, "Sum128 AIV UB must be strictly 213.0 KiB");
    static_assert(kEnd <= 216U * 1024U, "Sum128 AIV UB exceeds 216 KiB target");
};

struct Sum128L1Map {
    static constexpr uint32_t kKiB        = 1024U;
    static constexpr uint32_t kPairBytes  = kPairRows * kDim * sizeof(bfloat16_t);   // 16 KiB
    static constexpr uint32_t kWideBytes  = kPairRows * kWidth * sizeof(bfloat16_t); // 32 KiB
    static constexpr uint32_t kMergeBytes = kPairRows * kPairRows * sizeof(bfloat16_t); // 8 KiB

    static constexpr uint32_t kSL1        = 0U;                                      //  64 KiB ([128, 256] BF16 NZ)
    static constexpr uint32_t kZAL1       = 64U * kKiB;                              //  32 KiB ([64, 256]  BF16 NZ)
    static constexpr uint32_t kZBL1       = 96U * kKiB;                              //  32 KiB ([64, 256]  BF16 NZ)
    static constexpr uint32_t kMbaL1      = 128U * kKiB;                             //   8 KiB ([64, 64]   BF16 NZ)
    static constexpr uint32_t kBankBase   = 136U * kKiB;                             // 160 KiB (2 banks x 80 KiB)
    static constexpr uint32_t kBankStride = 80U * kKiB;
    static constexpr uint32_t kOffWUA     = 0U;                                      //  32 KiB ([64, 256] BF16 NZ: W_A | U_A)
    static constexpr uint32_t kOffWA      = 0U;                                      //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kOffUA      = 16U * kKiB;                              //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kOffKA      = 32U * kKiB;                              //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kOffWB      = 48U * kKiB;                              //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kOffKB      = 64U * kKiB;                              //  16 KiB ([64, 128] BF16 NZ)
    // Tail single Chunk32 slots (alias kOffWA / kOffUA inside bank 0)
    static constexpr uint32_t kOffW0      = 0U;                                      //   8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kOffK0      = 16U * kKiB;                              //   8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kEnd        = kBankBase + 2U * kBankStride;            // 296 KiB / 512 KiB

    static_assert(kOffWUA == kOffWA && kOffWA + kPairBytes == kOffUA);
    static_assert(kOffUA + kPairBytes == kOffKA && kOffKA + kPairBytes == kOffWB);
    static_assert(kOffWB + kPairBytes == kOffKB && kOffKB + kPairBytes == kBankStride);
    static_assert(kEnd == 296U * 1024U, "Sum128 L1 must be 296 KiB");
    static_assert(kEnd <= 512U * 1024U, "Sum128 L1 exceeds 512 KiB limit");
};

struct Sum128L0Map {
    static constexpr uint32_t kKiB        = 1024U;
    static constexpr uint32_t kPairBytes  = kPairRows * kDim * sizeof(bfloat16_t);   // 16 KiB
    static constexpr uint32_t kWideBytes  = kPairRows * kWidth * sizeof(bfloat16_t); // 32 KiB
    static constexpr uint32_t kDsHalfBytes = kDim * kDim * sizeof(float);            // 64 KiB
    // L0A (64 / 64 KiB): WB & M_BA are dead by kBlockReady when WB' & KA' take their slots
    static constexpr uint32_t kWBL0a      = 0U;
    static constexpr uint32_t kML0a       = 16U * kKiB;
    static constexpr uint32_t kKAL0a      = 16U * kKiB;
    static constexpr uint32_t kWAL0a      = 32U * kKiB;
    static constexpr uint32_t kKBL0a      = 48U * kKiB;
    // L0B (64 / 64 KiB)
    static constexpr uint32_t kLoL0b      = 0U;
    static constexpr uint32_t kHiL0b      = 32U * kKiB;
    // L0C (256 / 256 KiB)
    static constexpr uint32_t kML0c       = 0U;                                      //  16 KiB ([64, 64]   FP32)
    static constexpr uint32_t kPL0c       = 16U * kKiB;                              //  64 KiB ([64, 256]  FP32)
    static constexpr uint32_t kWsAL0c     = 0U;                                      //  64 KiB ([64, 256]  FP32)
    static constexpr uint32_t kWsBL0c     = 64U * kKiB;                              //  64 KiB ([64, 256]  FP32)
    static constexpr uint32_t kDsL0c      = 128U * kKiB;                             // 128 KiB ([128, 256] FP32)

    static_assert(kKBL0a + kPairBytes == 64U * kKiB);
    static_assert(kHiL0b + kWideBytes == 64U * kKiB);
    static_assert(kDsL0c + 2U * kDsHalfBytes == 256U * kKiB);
};

// Strictly 4 Hardware Mode-4 Flags (F0..F3), obeying Wave 59 Law #2:
//   Even {0, 2}: ONLY AIV PIPE_MTE3 sets -> Cube PIPE_MTE1 waits
//   Odd  {1, 3}: ONLY Cube PIPE_FIX sets -> AIV PIPE_V waits
struct Sum128Flags {
    static constexpr uint16_t kSReady     = 0U; // AIV MTE3 -> Cube MTE1 (S in kSL1 ready)
    static constexpr uint16_t kZAReady    = 0U; // AIV MTE3 -> Cube MTE1 (reused strictly after kWsAReady)
    static constexpr uint16_t kMergeReady = 1U; // Cube FIX -> AIV V    (P_B ready in alt bank)
    static constexpr uint16_t kWsBReady   = 1U; // Cube FIX -> AIV V    (reused strictly after kBlockReady)
    static constexpr uint16_t kDs1Ready   = 1U; // Cube FIX -> AIV V    (reused strictly after kZBReady; full dS on tails)
    static constexpr uint16_t kBlockReady = 2U; // AIV MTE3 -> Cube MTE1 (W_B' ready in L1)
    static constexpr uint16_t kZBReady    = 2U; // AIV MTE3 -> Cube MTE1 (reused strictly after kWsBReady)
    static constexpr uint16_t kWsAReady   = 3U; // Cube FIX -> AIV V    (WS_A ready in kWsAUb)
    static constexpr uint16_t kDs0Ready   = 3U; // Cube FIX -> AIV V    (reused strictly after kZAReady)
};

// Runtime arguments (ABI-compatible with Sum64Args!)
struct alignas(64) Sum128Args {
    uint64_t zoneHCubeBase;   // 3-Zone H-Cube base (32 KiB / Pair64)
    uint64_t zoneHAivUBase;   // 3-Zone H-AIV U base (16 KiB / Pair64)
    uint64_t zoneHAivDBase;   // 3-Zone H-AIV d_pack base (512 B / Pair64)
    uint64_t sumScratchBase;  // Per-core L2 scratch (numCores * 528 KiB: SA 128K | SB 128K | tmpEarly 128K | tmpLate 128K)
    uint32_t heads;
    uint32_t maxPairs;
    uint32_t totalChunks;
    uint32_t numCores;
};
using Sum64Args = Sum128Args;

namespace DetailSum128 {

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

__aicore__ inline void InitCubeSprSum128()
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

// Contiguous 3-Zone Quad L1 prefetch: ONLY 7 DMAs (80 KiB/Quad, 100% L2-hot!)
//   W_A (16K ND->NZ), U_A (16K ND->NZ), K_A (2x8K NZ->NZ), W_B (16K ND->NZ), K_B (2x8K NZ->NZ)
__aicore__ inline void PrefetchQuadL1(const __gm__ Sum128Args* args, uint64_t pairLinA, uint32_t bank)
{
    using namespace AscendC;
    const uint32_t base   = Sum128L1Map::kBankBase + bank * Sum128L1Map::kBankStride;
    const uint64_t hCubeA = args->zoneHCubeBase + pairLinA * kHCubePairBytes;
    const uint64_t hCubeB = hCubeA + kHCubePairBytes;
    const uint64_t hAivUA = args->zoneHAivUBase + pairLinA * kHAivUPairBytes;

    GlobalTensor<bfloat16_t> wAGm, uAGm, kA0Gm, kA1Gm, wBGm, kB0Gm, kB1Gm;
    wAGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeA + kHCubeOffW0));
    uAGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hAivUA + kHAivOffU0));
    kA0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeA + kHCubeOffKbar0));
    kA1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeA + kHCubeOffKbar1));
    wBGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeB + kHCubeOffW0));
    kB0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeB + kHCubeOffKbar0));
    kB1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeB + kHCubeOffKbar1));

    const Nd2NzParams nd64{1, static_cast<uint16_t>(kPairRows), static_cast<uint16_t>(kDim), 0,
                           static_cast<uint16_t>(kDim), static_cast<uint16_t>(kPairRows), 1, 0};
    const DataCopyParams nz32Into64{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows),
                                    0, static_cast<uint16_t>(kChunkRows)};
    constexpr uint32_t kBotHalfOff = kChunkRows * 16U * sizeof(bfloat16_t);

    DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffWA), wAGm, nd64);
    DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffUA), uAGm, nd64);
    DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffKA), kA0Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffKA + kBotHalfOff), kA1Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffWB), wBGm, nd64);
    DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffKB), kB0Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffKB + kBotHalfOff), kB1Gm, nz32Into64);
}

__aicore__ inline void PrefetchTailL1(const __gm__ Sum128Args* args, uint64_t pairLin, uint32_t count)
{
    using namespace AscendC;
    const uint32_t base  = Sum128L1Map::kBankBase;
    const uint64_t hCube = args->zoneHCubeBase + pairLin * kHCubePairBytes;

    GlobalTensor<bfloat16_t> wGm, k0Gm;
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCube + kHCubeOffW0));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCube + kHCubeOffKbar0));

    if (count == 2U) {
        GlobalTensor<bfloat16_t> k1Gm;
        k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCube + kHCubeOffKbar1));
        const Nd2NzParams nd64{1, static_cast<uint16_t>(kPairRows), static_cast<uint16_t>(kDim), 0,
                               static_cast<uint16_t>(kDim), static_cast<uint16_t>(kPairRows), 1, 0};
        const DataCopyParams nz32Into64{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows),
                                        0, static_cast<uint16_t>(kChunkRows)};
        constexpr uint32_t kBotHalfOff = kChunkRows * 16U * sizeof(bfloat16_t);
        DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffWA), wGm, nd64);
        DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffKA), k0Gm, nz32Into64);
        DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffKA + kBotHalfOff), k1Gm, nz32Into64);
    } else {
        const Nd2NzParams nd32{1, static_cast<uint16_t>(kChunkRows), static_cast<uint16_t>(kDim), 0,
                               static_cast<uint16_t>(kDim), static_cast<uint16_t>(kChunkRows), 1, 0};
        DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffW0), wGm, nd32);
        DataCopy(L1<bfloat16_t>(base + Sum128L1Map::kOffK0), k0Gm, kChunkRows * kDim);
    }
}

// Run ahead of kSReady during AIV state load/pack (Wave 39-A Bubble A).
__aicore__ inline __attribute__((always_inline)) void ComputeMerge64CubeOnly(
    uint32_t base,
    const AscendC::LocalTensor<bfloat16_t>& a0, const AscendC::LocalTensor<bfloat16_t>& b0,
    const AscendC::LocalTensor<bfloat16_t>& mL1,
    const AscendC::LocalTensor<float>& mL0c, const AscendC::LocalTensor<float>& pL0c,
    const AscendC::MmadParams& mmM64, const AscendC::MmadParams& mmP64,
    const AscendC::DataCopyCO12DstParams& fixM64)
{
    using namespace AscendC;
    WaitFlag<HardEvent::M_MTE1>(1);
    PipeBarrier<PIPE_MTE1>();
    LoadData(a0, L1<bfloat16_t>(base + Sum128L1Map::kOffWB), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
    LoadData(b0, L1<bfloat16_t>(base + Sum128L1Map::kOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(mL0c, a0, b0, mmM64);
    SetFlag<HardEvent::M_FIX>(0);

    WaitFlag<HardEvent::M_MTE1>(0);
    PipeBarrier<PIPE_MTE1>();
    const auto wua = L0b<bfloat16_t>(Sum128L0Map::kHiL0b);
    LoadData(wua, L1<bfloat16_t>(base + Sum128L1Map::kOffWUA), LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});

    WaitFlag<HardEvent::M_FIX>(0);
    DataCopy(mL1, mL0c, fixM64);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_MTE1>(0);

    WaitFlag<HardEvent::FIX_MTE1>(0);
    PipeBarrier<PIPE_MTE1>();
    const auto m = L0a<bfloat16_t>(Sum128L0Map::kML0a);
    LoadData(m, mL1, LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(3);
    Mmad(pL0c, m, wua, mmP64);
    SetFlag<HardEvent::M_MTE1>(2);
    SetFlag<HardEvent::M_FIX>(1);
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

// Contiguous 3-Zone Quad AIV prefetch: ONLY 6 DMAs (33 KiB/lane, d_A + d_B merged into 1x1K DMA!)
__aicore__ inline void PrefetchQuadUb(const __gm__ Sum128Args* args, uint64_t pairLinA, uint32_t bank, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t qBase  = Sum128UbMap::kQuadBankBaseUb + bank * Sum128UbMap::kQuadBankStrideUb;
    const uint64_t hCubeA = args->zoneHCubeBase + pairLinA * kHCubePairBytes;
    const uint64_t hCubeB = hCubeA + kHCubePairBytes;
    const uint64_t hAivUA = args->zoneHAivUBase + pairLinA * kHAivUPairBytes;
    const uint64_t hAivUB = hAivUA + kHAivUPairBytes;
    const uint64_t hAivDA = args->zoneHAivDBase + pairLinA * kHAivDPairBytes;

    const uint32_t uLaneOff = (lane == 0U) ? kHAivOffU0 : kHAivOffU1;
    const uint32_t wLaneOff = (lane == 0U) ? kHCubeOffW0 : kHCubeOffW1;
    const uint32_t kLaneEl  = lane * kChunkRows * Sum128UbMap::kLaneRows;

    GlobalTensor<bfloat16_t> uAGm, uBGm, wBGm, k0Gm, k1Gm;
    GlobalTensor<float> dABGm;
    uAGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hAivUA + uLaneOff));
    uBGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hAivUB + uLaneOff));
    wBGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeB + wLaneOff));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeA + kHCubeOffKbar0));
    k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeA + kHCubeOffKbar1));
    dABGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hAivDA));

    DataCopy(UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffUA, kChunkRows * kDim), uAGm, kChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffUB, kChunkRows * kDim), uBGm, kChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffWB, kChunkRows * kDim), wBGm, kChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffK0, kChunkRows * Sum128UbMap::kLaneRows),
             k0Gm[kLaneEl], kChunkRows * Sum128UbMap::kLaneRows);
    DataCopy(UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffK1, kChunkRows * Sum128UbMap::kLaneRows),
             k1Gm[kLaneEl], kChunkRows * Sum128UbMap::kLaneRows);
    // Single 1 KiB contiguous DMA loads both d_A [128] and d_B [128] (kQOffDB == kQOffDA + 512 B)!
    DataCopy(UbT<float>(qBase + Sum128UbMap::kQOffDA, 2U * kDim), dABGm, 2U * kDim);
}

__aicore__ inline void PrefetchTailUb(const __gm__ Sum128Args* args, uint64_t pairLin, uint32_t count, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t qBase = Sum128UbMap::kQuadBankBaseUb;
    const uint64_t hAivU = args->zoneHAivUBase + pairLin * kHAivUPairBytes;
    const uint64_t hAivD = args->zoneHAivDBase + pairLin * kHAivDPairBytes;

    GlobalTensor<float> dGm;
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hAivD));
    DataCopy(UbT<float>(Sum128UbMap::kD0Ub, kDim), dGm, kDim);

    GlobalTensor<bfloat16_t> uGm;
    if (count == 2U) {
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hAivU + (lane == 0U ? kHAivOffU0 : kHAivOffU1)));
        DataCopy(UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffUA, kChunkRows * kDim), uGm, kChunkRows * kDim);
    } else {
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
            hAivU + kHAivOffU0 + lane * kHalfChunkRows * kDim * sizeof(bfloat16_t)));
        DataCopy(UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffUA, kHalfChunkRows * kDim), uGm, kHalfChunkRows * kDim);
    }
}

__aicore__ inline void PackStateNzToL1(uint32_t srcUbOff, uint32_t dstPackUbOff, uint32_t dstL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint32_t kLaneRows = Sum128UbMap::kLaneRows;
    auto* src = UbPtr<float>(srcUbOff);
    auto* dst = UbPtr<bfloat16_t>(dstPackUbOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t blk = 0U; blk < static_cast<uint16_t>((kLaneRows * kWidth) / 128U); ++blk) {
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
    auto nz = L1Bf16(dstL1Off);
    const DataCopyParams move{kWidth / stripe, kLaneRows, 0, kLaneRows};
    DataCopy(nz[lane * kLaneRows * stripe], UbT<bfloat16_t>(dstPackUbOff, kLaneRows * kWidth), move);
}

__aicore__ inline void InitStateNzUb(uint32_t stateUbOff, uint32_t lane)
{
    using namespace AscendC;
    constexpr uint32_t kLaneRows = Sum128UbMap::kLaneRows;
    auto data = UbT<float>(stateUbOff, kLaneRows * kWidth);
    Duplicate(data, 0.0f, kLaneRows * kWidth);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t row = 0U; row < kLaneRows; ++row) {
        const uint32_t col = kDim + lane * kLaneRows + row;
        const uint32_t st  = col >> 4U;
        const uint32_t ci  = col & 15U;
        data.SetValue(st * (kLaneRows * 16U) + row * 16U + ci, 1.0f);
    }
    PipeBarrier<PIPE_ALL>();
}

// Wave 58 Opt #2 Stage 2a: d_128 + dTiles + W_B' -> L1 (uses kWPackUb = kWsBUb [96..105K) before kBlockReady!)
__aicore__ inline void MergeLevel2WB(uint32_t bank, uint32_t qBase, uint32_t pOff, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;

    auto* wBUb    = UbPtr<bfloat16_t>(qBase + Sum128UbMap::kQOffWB);
    auto* pBUb    = UbPtr<float>(pOff);
    auto* wPackUb = UbPtr<bfloat16_t>(Sum128UbMap::kWPackUb);
    auto* dAUb    = UbPtr<float>(qBase + Sum128UbMap::kQOffDA);
    auto* dBUb    = UbPtr<float>(qBase + Sum128UbMap::kQOffDB);
    auto* d128Ub  = UbPtr<float>(Sum128UbMap::kD128Ub);
    auto* dTileUb = UbPtr<float>(Sum128UbMap::kDTileUb);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> dAEven, dAOdd, dBEven, dBOdd, d128Even, d128Odd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(dAEven, dAOdd, dAUb);
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(dBEven, dBOdd, dBUb);
        Mul(d128Even, dAEven, dBEven, fp32);
        Mul(d128Odd, dAOdd, dBOdd, fp32);
        DataCopy<float, StoreDist::DIST_INTLV_B32>(d128Ub, d128Even, d128Odd, fp32);
        DataCopy(dTileUb, dBEven, fp32);
        DataCopy(dTileUb + 64U, dBOdd, fp32);
    }
    PipeBarrier<PIPE_V>();

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> dAEven, dAOdd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(dAEven, dAOdd, dAUb);

        for (uint16_t row = 0U; row < static_cast<uint16_t>(kChunkRows); ++row) {
            RegTensor<bfloat16_t> wVec, lo, hi;
            RegTensor<float> wEven, wOdd, pEven, pOdd;

            DataCopy(wVec, wBUb + row * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(wEven, wVec, bf16);
            Cast<float, bfloat16_t, kBf2fOne>(wOdd, wVec, bf16);
            Mul(wEven, wEven, dAEven, fp32);
            Mul(wOdd, wOdd, dAOdd, fp32);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, pBUb + row * kWidth);
            Sub(wEven, wEven, pEven, fp32);
            Sub(wOdd, wOdd, pOdd, fp32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, wEven, fp32);
            Cast<bfloat16_t, float, kF2bfOne>(hi, wOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                wPackUb + row * stripe, lo, kChunkRows + 1U, bf16);
        }
    }

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    const uint32_t base = Sum128L1Map::kBankBase + bank * Sum128L1Map::kBankStride;
    const DataCopyParams pack32{kDim / stripe, static_cast<uint16_t>(kChunkRows), 1U,
                                static_cast<uint16_t>(kPairRows - kChunkRows)};
    auto wbL1 = L1Bf16(base + Sum128L1Map::kOffWB);
    DataCopy(wbL1[(lane * kChunkRows) * stripe], UbT<bfloat16_t>(Sum128UbMap::kWPackUb, (kChunkRows + 1U) * kDim), pack32);
}

// Wave 58 Opt #2 Stage 2b: U_B' in-place + scale/publish K_A' overlapped with Cube WS_B.
__aicore__ inline void MergeLevel2UBAndKA(uint32_t bank, uint32_t qBase, uint32_t pOff, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;

    auto* uBUb    = UbPtr<bfloat16_t>(qBase + Sum128UbMap::kQOffUB);
    auto* pBUb    = UbPtr<float>(pOff);
    auto* k0Ub    = UbPtr<bfloat16_t>(qBase + Sum128UbMap::kQOffK0);
    auto* k1Ub    = UbPtr<bfloat16_t>(qBase + Sum128UbMap::kQOffK1);
    auto* dTileUb = UbPtr<float>(Sum128UbMap::kDTileUb);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();

        for (uint16_t row = 0U; row < static_cast<uint16_t>(kChunkRows); ++row) {
            RegTensor<bfloat16_t> uVec, lo, hi;
            RegTensor<float> uEven, uOdd, pEven, pOdd;

            DataCopy(uVec, uBUb + row * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, kBf2fOne>(uOdd, uVec, bf16);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, pBUb + row * kWidth + kDim);
            Sub(uEven, uEven, pEven, fp32);
            Sub(uOdd, uOdd, pOdd, fp32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, kF2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy(uBUb + row * kDim, lo, bf16);
        }

        const uint32_t laneBlkOff = lane * 32U;
        for (uint16_t s = 0U; s < 4U; ++s) {
            RegTensor<float> scEven, scOdd;
            DataCopy<float, LoadDist::DIST_BLK>(scEven, dTileUb + laneBlkOff + s * 8U);
            DataCopy<float, LoadDist::DIST_BLK>(scOdd, dTileUb + 64U + laneBlkOff + s * 8U);
            for (uint16_t blk = 0U; blk < 4U; ++blk) {
                const uint32_t off = s * kChunkRows * stripe + blk * 128U;
                RegTensor<bfloat16_t> x0, x1, lo, hi;
                RegTensor<float> even, odd;

                DataCopy(x0, k0Ub + off);
                Cast<float, bfloat16_t, kBf2fZero>(even, x0, bf16);
                Cast<float, bfloat16_t, kBf2fOne>(odd, x0, bf16);
                Mul(even, even, scEven, fp32);
                Mul(odd, odd, scOdd, fp32);
                Cast<bfloat16_t, float, kF2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, kF2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy(k0Ub + off, lo, bf16);

                DataCopy(x1, k1Ub + off);
                Cast<float, bfloat16_t, kBf2fZero>(even, x1, bf16);
                Cast<float, bfloat16_t, kBf2fOne>(odd, x1, bf16);
                Mul(even, even, scEven, fp32);
                Mul(odd, odd, scOdd, fp32);
                Cast<bfloat16_t, float, kF2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, kF2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy(k1Ub + off, lo, bf16);
            }
        }
    }

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    const uint32_t base = Sum128L1Map::kBankBase + bank * Sum128L1Map::kBankStride;
    auto kaL1 = L1Bf16(base + Sum128L1Map::kOffKA);
    DataCopy(kaL1[lane * 4U * kPairRows * stripe],
             UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffK0, kChunkRows * Sum128UbMap::kLaneRows),
             DataCopyParams{4U, static_cast<uint16_t>(kChunkRows), 0U, static_cast<uint16_t>(kChunkRows)});
    DataCopy(kaL1[(lane * 4U * kPairRows + kChunkRows) * stripe],
             UbT<bfloat16_t>(qBase + Sum128UbMap::kQOffK1, kChunkRows * Sum128UbMap::kLaneRows),
             DataCopyParams{4U, static_cast<uint16_t>(kChunkRows), 0U, static_cast<uint16_t>(kChunkRows)});
}

__aicore__ inline void ComputeZAndPublish(
    uint32_t wsOff, uint32_t uOff, uint32_t zPackOff, uint32_t zDstL1, uint32_t count, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe     = 16U;
    constexpr uint16_t bf16PerReg = 128U;
    const uint16_t nRows   = static_cast<uint16_t>(count == 2U ? kChunkRows : kHalfChunkRows);
    const uint16_t padRows = static_cast<uint16_t>(nRows + 1U);
    const uint16_t zStride = static_cast<uint16_t>(count == 2U ? kPairRows : kChunkRows);

    auto* wsUb  = UbPtr<float>(wsOff);
    auto* uUb   = UbPtr<bfloat16_t>(uOff);
    auto* dstUb = UbPtr<bfloat16_t>(zPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> zero;
        Duplicate(zero, 0.0f);
        for (uint16_t row = 0U; row < nRows; ++row) {
            {
                RegTensor<float> wsEven, wsOdd, uEven, uOdd;
                RegTensor<bfloat16_t> uVec, lo, hi;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * kWidth);
                DataCopy(uVec, uUb + row * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(uEven, uVec, bf16);
                Cast<float, bfloat16_t, kBf2fOne>(uOdd, uVec, bf16);
                Sub(wsEven, uEven, wsEven, fp32);
                Sub(wsOdd, uOdd, wsOdd, fp32);
                Cast<bfloat16_t, float, kF2bfZero>(lo, wsEven, fp32);
                Cast<bfloat16_t, float, kF2bfOne>(hi, wsOdd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    dstUb + row * stripe, lo, padRows, bf16);
            }
            {
                RegTensor<float> wsEven, wsOdd;
                RegTensor<bfloat16_t> lo, hi;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * kWidth + bf16PerReg);
                Sub(wsEven, zero, wsEven, fp32);
                Sub(wsOdd, zero, wsOdd, fp32);
                Cast<bfloat16_t, float, kF2bfZero>(lo, wsEven, fp32);
                Cast<bfloat16_t, float, kF2bfOne>(hi, wsOdd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    dstUb + padRows * bf16PerReg + row * stripe, lo, padRows, bf16);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    auto zL1 = L1Bf16(zDstL1);
    const DataCopyParams write{kWidth / stripe, nRows, 1U, static_cast<uint16_t>(zStride - nRows)};
    DataCopy(zL1[(lane * nRows) * stripe], UbT<bfloat16_t>(zPackOff, static_cast<uint32_t>(padRows) * kWidth), write);
}

// Hoisted g0..g7 broadcasts + strictly ascending stripe scan!
// When PublishNext == true, writes S_BF16 in-place into kDsUb + Col*64*4 (write byte <= 0.5x read byte -> 0 race!).
template <bool PublishNext, uint32_t Col = 0U, uint32_t Width = kWidth>
__aicore__ inline void UpdateStateAndMaybePack(uint32_t dUbOff, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint32_t kLaneRows = Sum128UbMap::kLaneRows;
    static_assert(Col % stripe == 0U && Width % stripe == 0U && Col + Width <= kWidth);

    const uint32_t sOff  = Sum128UbMap::kSUb  + Col * kLaneRows * sizeof(float);
    const uint32_t dsOff = Sum128UbMap::kDsUb + Col * kLaneRows * sizeof(float);
    auto* sUb  = UbPtr<float>(sOff);
    auto* dsUb = UbPtr<float>(dsOff);
    auto* nzUb = UbPtr<bfloat16_t>(dsOff);
    auto* dUb  = UbPtr<float>(dUbOff + lane * kLaneRows * sizeof(float));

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

        for (uint16_t st = 0U; st < static_cast<uint16_t>(Width / stripe); ++st) {
            const uint32_t stOff = static_cast<uint32_t>(st) * (kLaneRows * stripe);
            RegTensor<float> even, odd, dEven, dOdd;
            RegTensor<bfloat16_t> lo, hi;
#define KCP_SUM128_STEP(OFF_ADD, GREG)                                                              \
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, sUb + stOff + (OFF_ADD));         \
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dsUb + stOff + (OFF_ADD));      \
            AscendC::Reg::MulAddDst(dEven, even, (GREG), fp32);                                     \
            AscendC::Reg::MulAddDst(dOdd, odd, (GREG), fp32);                                       \
            DataCopy<float, StoreDist::DIST_INTLV_B32>(sUb + stOff + (OFF_ADD), dEven, dOdd, fp32); \
            if constexpr (PublishNext) {                                                            \
                Cast<bfloat16_t, float, kF2bfZero>(lo, dEven, fp32);                                \
                Cast<bfloat16_t, float, kF2bfOne>(hi, dOdd, fp32);                                  \
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),                                      \
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),                                      \
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);                               \
                DataCopy(nzUb + stOff + (OFF_ADD), lo, bf16);                                       \
            }
            KCP_SUM128_STEP(0U,   g0);
            KCP_SUM128_STEP(128U, g1);
            KCP_SUM128_STEP(256U, g2);
            KCP_SUM128_STEP(384U, g3);
            KCP_SUM128_STEP(512U, g4);
            KCP_SUM128_STEP(640U, g5);
            KCP_SUM128_STEP(768U, g6);
            KCP_SUM128_STEP(896U, g7);
#undef KCP_SUM128_STEP
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1Bf16(Sum128L1Map::kSL1);
        const DataCopyParams move{Width / stripe, kLaneRows, 0U, kLaneRows};
        DataCopy(nz[Col * kDim + lane * kLaneRows * stripe], UbT<bfloat16_t>(dsOff, kLaneRows * Width), move);
    }
}

template <bool BypassL2 = false>
__aicore__ inline void ExportSummaryNzToNd(uint32_t nzUbOff, uint32_t ndUbOff, GM_ADDR dstGm, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint32_t kLaneRows = Sum128UbMap::kLaneRows;
    auto* src = UbPtr<float>(nzUbOff);
    auto* dst = UbPtr<float>(ndUbOff);
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__ {
        uint32_t cnt = 16U;
        MaskReg m16 = UpdateMask<float>(cnt);
        for (uint16_t st = 0U; st < static_cast<uint16_t>(kWidth / 16U); ++st) {
            const uint32_t stBase  = static_cast<uint32_t>(st) * kLaneRows * 16U;
            const uint32_t colBase = static_cast<uint32_t>(st) * 16U;
            for (uint16_t row = 0U; row < static_cast<uint16_t>(kLaneRows); ++row) {
                RegTensor<float> v;
                DataCopy(v, src + stBase + row * 16U);
                DataCopy(dst + row * kWidth + colBase, v, m16);
            }
        }
    }
    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstGm));
    if constexpr (BypassL2) {
        outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outGm[lane * kLaneRows * kWidth], UbT<float>(ndUbOff, kLaneRows * kWidth), kLaneRows * kWidth);
    PipeBarrier<PIPE_ALL>();
}
#endif // __DAV_C310_VEC__

} // namespace DetailSum128

// ============================================================================
// Core Primitive 2A: Fused 3-Zone Sum128 Super-Tile / Tail Executor
//   - Processes numFullPairs (as numFullPairs/2 Quads + optional 1 TailPair)
//     followed by optional 1 trailing odd Chunk32 (T=65, 8224).
//   - State S stays 100% UB-resident across all Quads (0 S_B L2 round-trips!).
//   - On non-final Super-Tiles, skips BF16 repack on the final Quad and overlaps
//     half of the FP32 NZ L2 state spill with Cube dS_1!
// ============================================================================
template <bool BypassExportL2 = false>
__aicore__ inline __attribute__((always_inline)) void RunSum128RangeV2(
    const __gm__ Sum128Args* args,
    uint32_t coreId,
    uint32_t lane,
    uint64_t cachePairBase,
    uint32_t numFullPairs,
    bool hasOddChunk32,
    bool isFirstTile,
    bool saveStateForNext,
    GM_ADDR exportOut)
{
    const uint32_t quads        = numFullPairs / 2U;
    const uint32_t hasTailPair  = numFullPairs & 1U;
    const uint32_t tailSteps    = hasTailPair + (hasOddChunk32 ? 1U : 0U);
    if (quads == 0U && tailSteps == 0U) {
        return;
    }

#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)isFirstTile; (void)saveStateForNext; (void)exportOut;
    using namespace AscendC;
    using namespace DetailSum128;

    InitCubeSprSum128();
    const auto a0     = L0a<bfloat16_t>(Sum128L0Map::kWBL0a);
    const auto b0     = L0b<bfloat16_t>(Sum128L0Map::kLoL0b);
    const auto mL1    = L1<bfloat16_t>(Sum128L1Map::kMbaL1);
    const auto sL1    = L1<bfloat16_t>(Sum128L1Map::kSL1);
    const auto zAL1   = L1<bfloat16_t>(Sum128L1Map::kZAL1);
    const auto zBL1   = L1<bfloat16_t>(Sum128L1Map::kZBL1);
    const auto mL0c   = L0c<float>(Sum128L0Map::kML0c);
    const auto pL0c   = L0c<float>(Sum128L0Map::kPL0c);
    const auto wsAL0c = L0c<float>(Sum128L0Map::kWsAL0c);
    const auto wsBL0c = L0c<float>(Sum128L0Map::kWsBL0c);
    const auto dsL0c  = L0c<float>(Sum128L0Map::kDsL0c);

    DataCopyCO12DstParams fixM64;
    fixM64.quantPre  = QuantMode_t::F322BF16;
    fixM64.nz2ndEn   = false;
    fixM64.nSize     = kPairRows; fixM64.mSize     = kPairRows;
    fixM64.dstStride = kPairRows; fixM64.srcStride = kPairRows;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixP32, fix64;
    fixP32.nSize = kWidth; fixP32.mSize = kChunkRows;
    fixP32.srcStride = kChunkRows; fixP32.dstStride = kWidth;
    fixP32.params.ndNum = 1; fixP32.dualDstCtl = 1; fixP32.subBlockId = false;

    fix64 = fixP32; fix64.mSize = kPairRows; fix64.srcStride = kPairRows;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDs;
    fixDs.nSize = kWidth; fixDs.mSize = kDim;
    fixDs.srcStride = kDim; fixDs.dstStride = kDim << 3;
    fixDs.quantPre = QuantMode_t::NoQuant; fixDs.dualDstCtl = 1; fixDs.subBlockId = false;

    auto fixHalf = fixDs;
    fixHalf.nSize = kDim;

    MmadParams mmM64{kPairRows, kPairRows, kDim, 0, false, true}; mmM64.disableGemv = true;
    MmadParams mmP64{kPairRows, kWidth, kPairRows, 0, false, true}; mmP64.disableGemv = true;
    MmadParams mmWs64{kPairRows, kWidth, kDim, 0, false, true}; mmWs64.disableGemv = true;
    MmadParams mmWs32{kChunkRows, kWidth, kDim, 0, false, true}; mmWs32.disableGemv = true;
    MmadParams mmHalfInit{kDim, kDim, kPairRows, 0, false, true}; mmHalfInit.disableGemv = true;
    MmadParams mmHalfAcc{kDim, kDim, kPairRows, 0, false, false}; mmHalfAcc.disableGemv = true;
    MmadParams mmDs64Init{kDim, kWidth, kPairRows, 0, false, true}; mmDs64Init.disableGemv = true;
    MmadParams mmDs32Init{kDim, kWidth, kChunkRows, 0, false, true}; mmDs32Init.disableGemv = true;

    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);
    SetFlag<HardEvent::FIX_M>(2);
    SetFlag<HardEvent::FIX_M>(3);
    SetFlag<HardEvent::FIX_M>(4);

    if (quads > 0U) {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        PrefetchQuadL1(args, cachePairBase, 0U);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        if (quads > 1U) {
            WaitFlag<HardEvent::MTE1_MTE2>(1);
            PrefetchQuadL1(args, cachePairBase + 2ULL, 1U);
            SetFlag<HardEvent::MTE2_MTE1>(1);
        }
    }

    #pragma nounroll
    for (uint32_t q = 0U; q < quads; ++q) {
        const uint32_t b    = q & 1U;
        const uint32_t base = Sum128L1Map::kBankBase + b * Sum128L1Map::kBankStride;

        WaitFlag<HardEvent::MTE2_MTE1>(b);
        ComputeMerge64CubeOnly(base, a0, b0, mL1, mL0c, pL0c, mmM64, mmP64, fixM64);

        const auto wa = L0a<bfloat16_t>(Sum128L0Map::kWAL0a);
        const auto kb = L0a<bfloat16_t>(Sum128L0Map::kKBL0a);
        LoadData(wa, L1<bfloat16_t>(base + Sum128L1Map::kOffWA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        LoadData(kb, L1<bfloat16_t>(base + Sum128L1Map::kOffKB), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});

        // Wave 39-A Bubble A: Drain P_B into alternate bank (1-b) BEFORE WaitLanesMte1<kSReady>()!
        const uint32_t pOff = Sum128UbMap::kQuadBankBaseUb + (1U - b) * Sum128UbMap::kQuadBankStrideUb;
        WaitFlag<HardEvent::M_FIX>(1);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(pOff, kChunkRows * kWidth), pL0c, fix64);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::FIX_M>(3);
        SendLanesFix<Sum128Flags::kMergeReady>();

        WaitLanesMte1<Sum128Flags::kSReady>();
        WaitFlag<HardEvent::M_MTE1>(2);
        PipeBarrier<PIPE_MTE1>();
        LoadData(b0, sL1, LoadData2DParamsV2{0, 0, 8, 16, 8, 16, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(2);
        Mmad(wsAL0c, wa, b0, mmWs64);
        SetFlag<HardEvent::M_FIX>(2);

        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum128UbMap::kWsAUb, kChunkRows * kWidth), wsAL0c, fix64);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::FIX_M>(2);
        SendLanesFix<Sum128Flags::kWsAReady>();

        WaitLanesMte1<Sum128Flags::kBlockReady>();
        PipeBarrier<PIPE_MTE1>();
        LoadData(a0, L1<bfloat16_t>(base + Sum128L1Map::kOffWB), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(3);
        Mmad(wsBL0c, a0, b0, mmWs64);
        SetFlag<HardEvent::M_MTE1>(3);
        SetFlag<HardEvent::M_FIX>(3);

        WaitFlag<HardEvent::M_FIX>(3);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum128UbMap::kWsBUb, kChunkRows * kWidth), wsBL0c, fix64);
        SetFlag<HardEvent::FIX_M>(3);
        SendLanesFix<Sum128Flags::kWsBReady>();

        WaitLanesMte1<Sum128Flags::kZAReady>();
        PipeBarrier<PIPE_MTE1>();
        const auto ka = L0a<bfloat16_t>(Sum128L0Map::kKAL0a);
        LoadData(ka, L1<bfloat16_t>(base + Sum128L1Map::kOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_MTE2>(b);
        WaitFlag<HardEvent::M_MTE1>(3);
        PipeBarrier<PIPE_MTE1>();

        const auto za1 = L0b<bfloat16_t>(Sum128L0Map::kPairBytes);
        const auto zb  = L0b<bfloat16_t>(Sum128L0Map::kHiL0b);
        const auto zb1 = L0b<bfloat16_t>(Sum128L0Map::kHiL0b + Sum128L0Map::kPairBytes);
        const auto ds1 = L0c<float>(Sum128L0Map::kDsL0c + Sum128L0Map::kDsHalfBytes);

        LoadData(b0, zAL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(4);
        Mmad(dsL0c, ka, b0, mmHalfInit);

        // Wave 58 Opt #1: hoist dS_1_init ahead of WaitLanesMte1<kZBReady>()!
        LoadData(za1, zAL1[kPairRows * kDim], LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        Mmad(ds1, ka, za1, mmHalfInit);
        SetFlag<HardEvent::M_MTE1>(1);

        WaitLanesMte1<Sum128Flags::kZBReady>();
        PipeBarrier<PIPE_MTE1>();
        LoadData(zb, zBL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);
        PipeBarrier<PIPE_M>();
        Mmad(dsL0c, kb, zb, mmHalfAcc);
        SetFlag<HardEvent::M_FIX>(4);

        LoadData(zb1, zBL1[kPairRows * kDim], LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::M_FIX>(4);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum128UbMap::kDsUb, Sum128UbMap::kLaneHalfElems), dsL0c, fixHalf);
        SendLanesFix<Sum128Flags::kDs0Ready>();

        WaitFlag<HardEvent::MTE1_M>(1);
        PipeBarrier<PIPE_M>();
        Mmad(ds1, kb, zb1, mmHalfAcc);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(4);

        if (q + 2U < quads) {
            WaitFlag<HardEvent::MTE1_MTE2>(b);
            PrefetchQuadL1(args, cachePairBase + static_cast<uint64_t>(q + 2U) * 2ULL, b);
            SetFlag<HardEvent::MTE2_MTE1>(b);
        }

        WaitFlag<HardEvent::M_FIX>(4);
        Fixpipe<float, float, kFixNzUb>(
            UbDst<float>(Sum128UbMap::kDsUb + Sum128UbMap::kLaneHalfBytes, Sum128UbMap::kLaneHalfElems), ds1, fixHalf);
        SetFlag<HardEvent::FIX_M>(4);
        SendLanesFix<Sum128Flags::kDs1Ready>();
    }
    WaitFlag<HardEvent::M_MTE1>(1);

    // Optional tail steps: 0..1 odd Pair64 + 0..1 trailing odd Chunk32 (T=65, 192, 320, 8224)
    #pragma nounroll
    for (uint32_t ts = 0U; ts < tailSteps; ++ts) {
        const bool isPair    = (ts == 0U && hasTailPair != 0U);
        const uint64_t pLin  = cachePairBase + static_cast<uint64_t>(quads) * 2ULL + (isPair ? 0ULL : static_cast<uint64_t>(hasTailPair));
        const uint32_t count = isPair ? 2U : 1U;
        const uint32_t base  = Sum128L1Map::kBankBase;

        WaitFlag<HardEvent::MTE1_MTE2>(0);
        PrefetchTailL1(args, pLin, count);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);

        WaitLanesMte1<Sum128Flags::kSReady>();
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        if (count == 2U) {
            LoadData(a0, L1<bfloat16_t>(base + Sum128L1Map::kOffWA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        } else {
            LoadData(a0, L1<bfloat16_t>(base + Sum128L1Map::kOffW0), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
        }
        LoadData(b0, sL1, LoadData2DParamsV2{0, 0, 8, 16, 8, 16, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(2);
        Mmad(wsAL0c, a0, b0, count == 2U ? mmWs64 : mmWs32);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(2);

        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, kFixRowMajorUb>(
            UbDst<float>(Sum128UbMap::kWsAUb, (count == 2U ? kChunkRows : kHalfChunkRows) * kWidth),
            wsAL0c, count == 2U ? fix64 : fixP32);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::FIX_M>(2);
        SendLanesFix<Sum128Flags::kWsAReady>();

        WaitLanesMte1<Sum128Flags::kZAReady>();
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        if (count == 2U) {
            LoadData(a0, L1<bfloat16_t>(base + Sum128L1Map::kOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            LoadData(b0, zAL1, LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});
        } else {
            LoadData(a0, L1<bfloat16_t>(base + Sum128L1Map::kOffK0), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
            LoadData(b0, zAL1, LoadData2DParamsV2{0, 0, 2, 16, 2, 16, true, 0});
        }
        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(4);
        Mmad(dsL0c, a0, b0, count == 2U ? mmDs64Init : mmDs32Init);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(4);

        WaitFlag<HardEvent::M_FIX>(4);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum128UbMap::kDsUb, Sum128UbMap::kLaneElems), dsL0c, fixDs);
        SetFlag<HardEvent::FIX_M>(4);
        SendLanesFix<Sum128Flags::kDs1Ready>();
    }

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::FIX_M>(3);
    WaitFlag<HardEvent::FIX_M>(4);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailSum128;

    const uint64_t coreScratch = args->sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes;
    GM_ADDR saLaneGm = reinterpret_cast<GM_ADDR>(
        coreScratch + kSumCoreSaOff + static_cast<uint64_t>(lane) * Sum128UbMap::kLaneElems * sizeof(float));
    GlobalTensor<float> saGm;
    saGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(saLaneGm));

    // Prologue: Init or reload S (64 KiB/lane FP32 NZ) -> pack BF16 to kSL1 -> kSReady!
    // Fully overlapped with Cube PrefetchQuadL1(0,1) + M_BA(0) + P_B(0) -> alt bank!
    if (isFirstTile) {
        InitStateNzUb(Sum128UbMap::kSUb, lane);
    } else {
        DataCopy(UbT<float>(Sum128UbMap::kSUb, Sum128UbMap::kLaneElems), saGm, Sum128UbMap::kLaneElems);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
    }
    PackStateNzToL1(Sum128UbMap::kSUb, Sum128UbMap::kDsUb, Sum128L1Map::kSL1, lane);
    SendCubeMte3<Sum128Flags::kSReady>();

    SetFlag<HardEvent::MTE3_V>(0);    // kZAPackUb free
    SetFlag<HardEvent::MTE3_V>(1);    // kWPackUb / S_hi staging [96..112K) free
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_MTE2>(1);

    if (quads > 0U) {
        PrefetchQuadUb(args, cachePairBase, 0U, lane);
        SetFlag<HardEvent::MTE2_V>(0);
    } else {
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(0);
    }

    bool spilledInLoop = false;

    #pragma nounroll
    for (uint32_t q = 0U; q < quads; ++q) {
        const uint32_t b     = q & 1U;
        const uint32_t nb    = 1U - b;
        const uint32_t qBase = Sum128UbMap::kQuadBankBaseUb + b * Sum128UbMap::kQuadBankStrideUb;
        const uint32_t pOff  = Sum128UbMap::kQuadBankBaseUb + nb * Sum128UbMap::kQuadBankStrideUb;
        const bool isLastStep = (q + 1U == quads) && (tailSteps == 0U);

        WaitFlag<HardEvent::MTE2_V>(b);

        // Wave 39-A Bubble A + Wave 58 Opt #2: MergeLevel2WB reads P_B from alt bank nb BEFORE prefetching q+1.
        WaitCubeV<Sum128Flags::kMergeReady>();
        WaitFlag<HardEvent::MTE3_V>(1);
        MergeLevel2WB(b, qBase, pOff, lane);
        SendCubeMte3<Sum128Flags::kBlockReady>();

        MergeLevel2UBAndKA(b, qBase, pOff, lane);
        SetFlag<HardEvent::MTE3_MTE2>(b);

        if (q + 1U < quads) {
            SetFlag<HardEvent::V_MTE2>(2);
            WaitFlag<HardEvent::V_MTE2>(nb);
            WaitFlag<HardEvent::MTE3_MTE2>(nb);
            WaitFlag<HardEvent::V_MTE2>(2);
            PrefetchQuadUb(args, cachePairBase + static_cast<uint64_t>(q + 1U) * 2ULL, nb, lane);
            SetFlag<HardEvent::MTE2_V>(nb);
        }

        WaitCubeV<Sum128Flags::kWsAReady>();
        WaitFlag<HardEvent::MTE3_V>(0);
        ComputeZAndPublish(Sum128UbMap::kWsAUb, qBase + Sum128UbMap::kQOffUA,
                           Sum128UbMap::kZAPackUb, Sum128L1Map::kZAL1, 2U, lane);
        SetFlag<HardEvent::MTE3_V>(0);
        SendCubeMte3<Sum128Flags::kZAReady>();

        WaitCubeV<Sum128Flags::kWsBReady>();
        PipeBarrier<PIPE_V>();
        ComputeZAndPublish(Sum128UbMap::kWsBUb, qBase + Sum128UbMap::kQOffUB,
                           Sum128UbMap::kZBPackUb, Sum128L1Map::kZBL1, 2U, lane);
        SetFlag<HardEvent::V_MTE2>(b);
        SendCubeMte3<Sum128Flags::kZBReady>();

        WaitCubeV<Sum128Flags::kDs0Ready>();
        if (isLastStep) {
            UpdateStateAndMaybePack<false, 0U, kDim>(Sum128UbMap::kD128Ub, lane);
            if (saveStateForNext && exportOut == nullptr) {
                // Hide first half of FP32 NZ state L2 spill behind Cube dS_1!
                SetFlag<HardEvent::V_MTE3>(1);
                WaitFlag<HardEvent::V_MTE3>(1);
                DataCopy(saGm, UbT<float>(Sum128UbMap::kSUb, Sum128UbMap::kLaneHalfElems), Sum128UbMap::kLaneHalfElems);
            }
            WaitCubeV<Sum128Flags::kDs1Ready>();
            UpdateStateAndMaybePack<false, kDim, kDim>(Sum128UbMap::kD128Ub, lane);
            if (saveStateForNext && exportOut == nullptr) {
                SetFlag<HardEvent::V_MTE3>(1);
                WaitFlag<HardEvent::V_MTE3>(1);
                DataCopy(saGm[Sum128UbMap::kLaneHalfElems],
                         UbT<float>(Sum128UbMap::kSUb + Sum128UbMap::kLaneHalfBytes, Sum128UbMap::kLaneHalfElems),
                         Sum128UbMap::kLaneHalfElems);
                spilledInLoop = true;
            }
            SetFlag<HardEvent::MTE3_V>(1);
        } else {
            UpdateStateAndMaybePack<true, 0U, kDim>(Sum128UbMap::kD128Ub, lane);
            WaitCubeV<Sum128Flags::kDs1Ready>();
            UpdateStateAndMaybePack<true, kDim, kDim>(Sum128UbMap::kD128Ub, lane);
            SetFlag<HardEvent::MTE3_V>(1);
            SendCubeMte3<Sum128Flags::kSReady>();
        }
    }

    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);

    // Optional tail steps: 0..1 odd Pair64 + 0..1 trailing odd Chunk32
    #pragma nounroll
    for (uint32_t ts = 0U; ts < tailSteps; ++ts) {
        const bool isPair    = (ts == 0U && hasTailPair != 0U);
        const uint64_t pLin  = cachePairBase + static_cast<uint64_t>(quads) * 2ULL + (isPair ? 0ULL : static_cast<uint64_t>(hasTailPair));
        const uint32_t count = isPair ? 2U : 1U;
        const bool isLast    = (ts + 1U == tailSteps);

        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        PrefetchTailUb(args, pLin, count, lane);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        WaitCubeV<Sum128Flags::kWsAReady>();
        ComputeZAndPublish(Sum128UbMap::kWsAUb, Sum128UbMap::kQuadBankBaseUb + Sum128UbMap::kQOffUA,
                           Sum128UbMap::kZAPackUb, Sum128L1Map::kZAL1, count, lane);
        SendCubeMte3<Sum128Flags::kZAReady>();

        WaitCubeV<Sum128Flags::kDs1Ready>();
        if (isLast) {
            UpdateStateAndMaybePack<false, 0U, kWidth>(Sum128UbMap::kD0Ub, lane);
        } else {
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            UpdateStateAndMaybePack<true, 0U, kWidth>(Sum128UbMap::kD0Ub, lane);
            SendCubeMte3<Sum128Flags::kSReady>();
        }
    }

    if (saveStateForNext && !spilledInLoop) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(saGm, UbT<float>(Sum128UbMap::kSUb, Sum128UbMap::kLaneElems), Sum128UbMap::kLaneElems);
    }
    if (exportOut != nullptr) {
        ExportSummaryNzToNd<BypassExportL2>(Sum128UbMap::kSUb, Sum128UbMap::kDsUb, exportOut, lane);
    }
    IntraCoreFenceV2();
#else
    (void)args; (void)coreId; (void)lane; (void)cachePairBase;
    (void)numFullPairs; (void)hasOddChunk32; (void)isFirstTile;
    (void)saveStateForNext; (void)exportOut;
#endif
}

// ============================================================================
// Core Primitive 2C: Exact IEEE-FP32 Affine Summary Composition (R2 locked)
//   dst = later o earlier = [M_later @ E_earlier + E_later | M_later @ M_earlier]
//   Each summary is row-major [128, 256] FP32 ([E (128x128) | M (128x128)]).
//   Obeys Wave 59 Law #2: Cube waits on PIPE_MTE2 (F0), sets on PIPE_FIX (F1, F2).
// ============================================================================
template <bool BypassDstL2 = false>
__aicore__ inline __attribute__((always_inline)) void ComposeAffineSummaryV2(
    GM_ADDR earlier, GM_ADDR later, GM_ADDR dst, [[maybe_unused]] uint32_t lane)
{
    constexpr uint32_t kRowsPerLane = kDim / 2U; // 64
    constexpr uint16_t kInFlag   = 0U;
    constexpr uint16_t kOutFlag  = 1U;
    constexpr uint16_t kDoneFlag = 2U;

#if defined(__DAV_C310_CUBE__)
    using namespace AscendC;
    using namespace DetailSum128;

    CrossCoreWaitFlag<4, PIPE_MTE2>(kInFlag);
    CrossCoreWaitFlag<4, PIPE_MTE2>(static_cast<uint16_t>(kInFlag + 16U));

    GlobalTensor<float> laterMGm, earlierEGm, earlierMGm, dstMGm;
    laterMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(later + kDim * sizeof(float)));
    earlierEGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(earlier));
    earlierMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(earlier + kDim * sizeof(float)));
    dstMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst + kDim * sizeof(float)));
    if constexpr (BypassDstL2) {
        dstMGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    const auto a10 = L1<float>(0U);
    const auto a11 = L1<float>(32U * 1024U);
    const auto b1E = L1<float>(64U * 1024U);
    const auto b1M = L1<float>(128U * 1024U);
    const auto a20 = L0a<float>(0U);
    const auto a21 = L0a<float>(32U * 1024U);
    const auto b2  = L0b<float>(0U);
    const auto cE0 = L0c<float>(0U);
    const auto cE1 = L0c<float>(32U * 1024U);
    const auto cM0 = L0c<float>(64U * 1024U);
    const auto cM1 = L0c<float>(96U * 1024U);

    DataCopy(a10, laterMGm[0], Nd2NzParams{1, kRowsPerLane, kDim, 0, kWidth, kRowsPerLane, 1, 0});
    DataCopy(a11, laterMGm[kRowsPerLane * kWidth], Nd2NzParams{1, kRowsPerLane, kDim, 0, kWidth, kRowsPerLane, 1, 0});
    DataCopy(b1E, earlierEGm, Nd2NzParams{1, kDim, kDim, 0, kWidth, kDim, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(0);
    DataCopy(b1M, earlierMGm, Nd2NzParams{1, kDim, kDim, 0, kWidth, kDim, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(1);

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadData(a20, a10, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(a21, a11, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(b2, b1E, LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    MmadParams matmul{kRowsPerLane, kDim, kDim, 0, false, true};
    matmul.disableGemv = true;
    Mmad(cE0, a20, b2, matmul);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(cE1, a21, b2, matmul);
    SetFlag<HardEvent::M_FIX>(1);
    SetFlag<HardEvent::M_MTE1>(0);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixUb;
    fixUb.nSize = kDim; fixUb.mSize = kRowsPerLane;
    fixUb.srcStride = kRowsPerLane; fixUb.dstStride = kDim;
    fixUb.params.ndNum = 1; fixUb.dualDstCtl = 0;

    WaitFlag<HardEvent::M_FIX>(0);
    fixUb.subBlockId = false;
    Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(0U, kRowsPerLane * kDim), cE0, fixUb);
    CrossCoreSetFlag<4, PIPE_FIX>(kOutFlag);

    WaitFlag<HardEvent::M_FIX>(1);
    fixUb.subBlockId = true;
    Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(0U, kRowsPerLane * kDim), cE1, fixUb);
    CrossCoreSetFlag<4, PIPE_FIX>(static_cast<uint16_t>(kOutFlag + 16U));

    WaitFlag<HardEvent::MTE2_MTE1>(1);
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadData(b2, b1M, LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
    SetFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::MTE1_M>(1);

    Mmad(cM0, a20, b2, matmul);
    SetFlag<HardEvent::M_FIX>(2);
    Mmad(cM1, a21, b2, matmul);
    SetFlag<HardEvent::M_FIX>(3);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixGm;
    fixGm.nSize = kDim; fixGm.mSize = kRowsPerLane;
    fixGm.srcStride = kRowsPerLane; fixGm.dstStride = kWidth;
    fixGm.params.ndNum = 1;

    WaitFlag<HardEvent::M_FIX>(2);
    Fixpipe<float, float, CFG_ROW_MAJOR>(dstMGm[0], cM0, fixGm);
    WaitFlag<HardEvent::M_FIX>(3);
    Fixpipe<float, float, CFG_ROW_MAJOR>(dstMGm[kRowsPerLane * kWidth], cM1, fixGm);
    CrossCoreSetFlag<4, PIPE_FIX>(kDoneFlag);
    CrossCoreSetFlag<4, PIPE_FIX>(static_cast<uint16_t>(kDoneFlag + 16U));
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailSum128;

    CrossCoreSetFlag<4, PIPE_MTE3>(kInFlag);
    constexpr uint32_t laneElems = kRowsPerLane * kDim;
    constexpr uint16_t blocks    = kDim * sizeof(float) / 32U;
    auto prod = UbT<float>(0U, laneElems);
    auto addE = UbT<float>(laneElems * sizeof(float), laneElems);

    GlobalTensor<float> eGm, dstGm;
    eGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(later));
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
    if constexpr (BypassDstL2) {
        dstGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    const DataCopyParams loadE{static_cast<uint16_t>(kRowsPerLane), blocks, blocks, 0};
    const DataCopyParams storeE{static_cast<uint16_t>(kRowsPerLane), blocks, 0, blocks};
    DataCopy(addE, eGm[lane * kRowsPerLane * kWidth], loadE);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    CrossCoreWaitFlag<4, PIPE_V>(kOutFlag);
    Add(prod, prod, addE, laneElems);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dstGm[lane * kRowsPerLane * kWidth], prod, storeE);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kDoneFlag);
    IntraCoreFenceV2();
#else
    (void)earlier; (void)later; (void)dst; (void)lane;
#endif
}

// ============================================================================
// Core Primitive 2D: Apply Affine Summary to Incoming State (R2 locked)
//   hOut [128, 128] FP32 [K,V] = M [128, 128] @ hIn [128, 128] + E [128, 128]
//   - If hIn == nullptr, simply copies E -> hOut!
//   - If hInIsVFirst == true and hIn != nullptr, AIV transposes [V, K] -> [K, V]
//     into kvScratch (64 KiB) before Cube reads it.
// ============================================================================
__aicore__ inline __attribute__((always_inline)) void ApplySummaryToStateV2(
    GM_ADDR summary, GM_ADDR hIn, GM_ADDR hOut, [[maybe_unused]] uint32_t lane,
    bool hInIsVFirst = false, GM_ADDR kvScratch = nullptr)
{
    constexpr uint32_t kRowsPerLane = kDim / 2U;
    constexpr uint16_t kInFlag   = 0U;
    constexpr uint16_t kOutFlag  = 1U;

#if defined(__DAV_C310_CUBE__)
    using namespace AscendC;
    using namespace DetailSum128;

    if (hIn == nullptr) {
        IntraCoreFenceV2();
        return;
    }
    CrossCoreWaitFlag<4, PIPE_MTE2>(kInFlag);
    CrossCoreWaitFlag<4, PIPE_MTE2>(static_cast<uint16_t>(kInFlag + 16U));

    GM_ADDR effectiveHIn = (hInIsVFirst && kvScratch != nullptr) ? kvScratch : hIn;
    GlobalTensor<float> mGm, hInGm;
    mGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(summary + kDim * sizeof(float)));
    hInGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(effectiveHIn));

    const auto a10 = L1<float>(0U);
    const auto a11 = L1<float>(32U * 1024U);
    const auto b1H = L1<float>(64U * 1024U);
    const auto a20 = L0a<float>(0U);
    const auto a21 = L0a<float>(32U * 1024U);
    const auto b2  = L0b<float>(0U);
    const auto c0  = L0c<float>(0U);
    const auto c1  = L0c<float>(32U * 1024U);

    DataCopy(a10, mGm[0], Nd2NzParams{1, kRowsPerLane, kDim, 0, kWidth, kRowsPerLane, 1, 0});
    DataCopy(a11, mGm[kRowsPerLane * kWidth], Nd2NzParams{1, kRowsPerLane, kDim, 0, kWidth, kRowsPerLane, 1, 0});
    DataCopy(b1H, hInGm, Nd2NzParams{1, kDim, kDim, 0, kDim, kDim, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    LoadData(a20, a10, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(a21, a11, LoadData2DParamsV2{0, 0, 4, 16, 4, 4, false, 0});
    LoadData(b2, b1H, LoadData2DParamsV2{0, 0, 8, 16, 8, 8, true, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    MmadParams matmul{kRowsPerLane, kDim, kDim, 0, false, true};
    matmul.disableGemv = true;
    Mmad(c0, a20, b2, matmul);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(c1, a21, b2, matmul);
    SetFlag<HardEvent::M_FIX>(1);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixUb;
    fixUb.nSize = kDim; fixUb.mSize = kRowsPerLane;
    fixUb.srcStride = kRowsPerLane; fixUb.dstStride = kDim;
    fixUb.params.ndNum = 1; fixUb.dualDstCtl = 0;

    WaitFlag<HardEvent::M_FIX>(0);
    fixUb.subBlockId = false;
    Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(0U, kRowsPerLane * kDim), c0, fixUb);
    CrossCoreSetFlag<4, PIPE_FIX>(kOutFlag);

    WaitFlag<HardEvent::M_FIX>(1);
    fixUb.subBlockId = true;
    Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(0U, kRowsPerLane * kDim), c1, fixUb);
    CrossCoreSetFlag<4, PIPE_FIX>(static_cast<uint16_t>(kOutFlag + 16U));
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailSum128;
    constexpr uint32_t laneElems = kRowsPerLane * kDim;
    constexpr uint16_t blocks    = kDim * sizeof(float) / 32U;
    const DataCopyParams loadE{static_cast<uint16_t>(kRowsPerLane), blocks, blocks, 0};

    GlobalTensor<float> eGm, outGm;
    eGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(summary));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hOut));

    if (hIn == nullptr) {
        auto buf = UbT<float>(0U, laneElems);
        DataCopy(buf, eGm[lane * kRowsPerLane * kWidth], loadE);
        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopy(outGm[lane * laneElems], buf, laneElems);
        IntraCoreFenceV2();
        return;
    }

    if (hInIsVFirst && kvScratch != nullptr) {
        using namespace AscendC::MicroAPI;
        GlobalTensor<float> vkGm, kvGm;
        vkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hIn) + lane * kRowsPerLane);
        kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kvScratch) + lane * laneElems);
        const DataCopyParams vkLoad{static_cast<uint16_t>(kDim), static_cast<uint16_t>(kRowsPerLane * sizeof(float) / 32U),
                                    static_cast<uint16_t>(kRowsPerLane * sizeof(float) / 32U), 0U};
        DataCopy(UbT<float>(0U, laneElems), vkGm, vkLoad);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        auto* src = UbPtr<float>(0U);
        auto* dst = UbPtr<float>(laneElems * sizeof(float));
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
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(kvGm, UbT<float>(laneElems * sizeof(float), laneElems), laneElems);
        PipeBarrier<PIPE_ALL>();
    }

    CrossCoreSetFlag<4, PIPE_MTE3>(kInFlag);
    auto prod = UbT<float>(0U, laneElems);
    auto addE = UbT<float>(laneElems * sizeof(float), laneElems);
    DataCopy(addE, eGm[lane * kRowsPerLane * kWidth], loadE);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    CrossCoreWaitFlag<4, PIPE_V>(kOutFlag);
    Add(prod, prod, addE, laneElems);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outGm[lane * laneElems], prod, laneElems);
    IntraCoreFenceV2();
#else
    (void)summary; (void)hIn; (void)hOut; (void)lane; (void)hInIsVFirst; (void)kvScratch;
#endif
}

} // namespace KcpV2
