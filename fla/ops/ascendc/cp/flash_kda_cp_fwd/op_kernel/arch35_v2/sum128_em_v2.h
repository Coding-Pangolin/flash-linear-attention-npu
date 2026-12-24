// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Clean-Sheet V2.1 Phase 1.7: Same-Head E || M Column-Split Zero-Spill Dual-Stream Sum128
//   - Red-Team-audited Basic 5-Beat architecture (NO §4.2 Hoisted 5-Beat!):
//       * Splits [128, 256] FP32 affine summary S = [E | M] along N-columns into two independent
//         128x128 streams (Leading homogeneous M cols [128..255], Trailing affine E cols [0..127]):
//           - 100% UB-resident S = [E (32K) | M (32K)] -> 0.00 GB S_B L2 round-trip traffic!
//           - Full 2 x 33 KiB double-buffered kQuadBank[0..1] preserved (never shrunk to 1 bank!)
//           - Ping-pong kD128Ub[0..1] (2 x 512 B) inside existing 2 KiB kDecayUb isolates
//             MergeLevel2WB(q) from UpdateE(q-1) with zero extra UB!
//           - Separate L1 kBlockBank[0..1] (2 x 32K for W_B' + K_A') frees kQuadBankL1[b] right in
//             Beat 0 so PrefetchQuadL1(q+2, b) overlaps the ENTIRE Quad!
//           - All 4 paired GEMMs (WM_A/WM_B, WE_A/WE_B, dM_0/dM_1, dE_0/dE_1) run back-to-back!
//   - Locked Byte Budgets (verified by static_assert):
//       * AIV UB:  214.0 / 248.0 KiB (+34.0 KiB headroom!)
//       * Cube L1: 360.0 / 512.0 KiB (+152.0 KiB headroom!)
//       * Cube L0A: 64.0 / 64 KiB, L0B: 64.0 / 64 KiB, L0C: 256.0 / 256 KiB
//   - Strictly 8 Hardware Mode-4 Flags (F0..F7), Wave 59 Law #2 compliant:
//       * Even {F0, F2, F4, F6}: ONLY AIV PIPE_MTE3 sets -> Cube PIPE_MTE1 waits
//       * Odd  {F1, F3, F5, F7}: ONLY Cube PIPE_FIX sets -> AIV PIPE_V waits
//   - Full feature coverage: quads=0/1/>=2, odd Pair64 & odd Chunk32 (T=65, 192, 8224),
//     midpoint export, halfSubOnly, stateVFirst=T/F, GVA 16->64, RECOMPUTE.
#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "cache_3zone_v2.h"

namespace KcpV2 {

// ============================================================================
// Sum128 E||M Strict Byte-Budget Tables (verified by static_assert)
// ============================================================================
struct Sum128EmUbMap {
    static constexpr uint32_t kKiB              = 1024U;
    static constexpr uint32_t kLaneRows         = kDim / 2U;                         // 64
    static constexpr uint32_t kLaneElems        = kLaneRows * kWidth;                // 16,384 FP32 (64 KiB)
    static constexpr uint32_t kLaneHalfElems    = kLaneRows * kDim;                  //  8,192 FP32 (32 KiB)
    static constexpr uint32_t kLaneHalfBytes    = kLaneHalfElems * sizeof(float);    // 32 KiB
    static constexpr uint32_t kWsHalfElems      = kChunkRows * kDim;                 //  4,096 FP32 (16 KiB)
    static constexpr uint32_t kWsHalfBytes      = kWsHalfElems * sizeof(float);      // 16 KiB

    // [0 .. 64K): Contiguous S = [E (32K) | M (32K)] FP32 NZ — 100% UB resident!
    //   Isomorphic to Sum128UbMap::kSUb so Init/Spill/Export/Tail work zero-copy!
    static constexpr uint32_t kSUb              = 0U;
    static constexpr uint32_t kEUb              = 0U;                                // [8, 64, 16] FP32 NZ (32 KiB)
    static constexpr uint32_t kMUb              = 32U * kKiB;                        // [8, 64, 16] FP32 NZ (32 KiB)

    // [64 .. 96K): kRecvE (WE_A 16K + WE_B 16K / dE 32K -> in-place ascending E_BF16 16K)
    static constexpr uint32_t kRecvE            = 64U * kKiB;
    static constexpr uint32_t kWeAUb            = 64U * kKiB;                        // [32, 128] FP32 (16 KiB)
    static constexpr uint32_t kWeBUb            = 80U * kKiB;                        // [32, 128] FP32 (16 KiB)

    // [96 .. 128K): kRecvM (WM_A 16K + WM_B 16K / dM 32K -> in-place ascending M_BF16 16K)
    static constexpr uint32_t kRecvM            = 96U * kKiB;
    static constexpr uint32_t kWmAUb            = 96U * kKiB;                        // [32, 128] FP32 (16 KiB)
    static constexpr uint32_t kWmBUb            = 112U * kKiB;                       // [32, 128] FP32 (16 KiB)

    // Tail aliases sharing [64..128K) when Quad loop is finished / skipped
    static constexpr uint32_t kDsUb             = 64U * kKiB;                        // [16, 64, 16] FP32 NZ (64 KiB)
    static constexpr uint32_t kWsAUb            = 64U * kKiB;                        // [32, 256] FP32 (32 KiB)

    // [128 .. 146K): 2 x 9 KiB Ping-Pong [33, 128] BF16 NZ pack slots (explicit MTE3_V(0/1)!)
    static constexpr uint32_t kZPack0           = 128U * kKiB;                       // W_B' / Z_MB / Z_EB (9 KiB)
    static constexpr uint32_t kZPack1           = 137U * kKiB;                       // Z_MA / Z_EA        (9 KiB)
    static constexpr uint32_t kTailZAPackUb     = 128U * kKiB;                       // [33, 256] BF16 NZ (16.5 KiB <= 18 KiB)

    // [146 .. 148K): Decay scratch (2 KiB: ping-pong d_128[0..1] + dTile + d_0!)
    static constexpr uint32_t kD128Ub0          = 146U * kKiB;                       // [128] FP32 (512 B, bank 0)
    static constexpr uint32_t kD128Ub1          = 146U * kKiB + 512U;                // [128] FP32 (512 B, bank 1)
    static constexpr uint32_t kDTileUb          = 147U * kKiB;                       // [128] FP32 (512 B, deinterleaved d_B)
    static constexpr uint32_t kD0Ub             = 147U * kKiB + 512U;                // [128] FP32 (512 B, tail)

    // [148 .. 214K): Full 2 x 33 KiB Double-Buffered Quad Banks (alt bank receives P_B 32 KiB!)
    static constexpr uint32_t kQuadBankBaseUb   = 148U * kKiB;
    static constexpr uint32_t kQuadBankStrideUb = 33U * kKiB;
    static constexpr uint32_t kQOffUA           = 0U;                                // [32, 128] BF16 ND (8 KiB)
    static constexpr uint32_t kQOffUB           = 8U * kKiB;                         // [32, 128] BF16 ND (8 KiB)
    static constexpr uint32_t kQOffWB           = 16U * kKiB;                        // [32, 128] BF16 ND (8 KiB)
    static constexpr uint32_t kQOffK0           = 24U * kKiB;                        // [32, 64]  BF16 NZ (4 KiB)
    static constexpr uint32_t kQOffK1           = 28U * kKiB;                        // [32, 64]  BF16 NZ (4 KiB)
    static constexpr uint32_t kQOffDA           = 32U * kKiB;                        // [128]     FP32    (512 B)
    static constexpr uint32_t kQOffDB           = 32U * kKiB + 512U;                 // [128]     FP32    (512 B)
    static constexpr uint32_t kEnd              = kQuadBankBaseUb + 2U * kQuadBankStrideUb; // 214.0 KiB!

    static_assert(kEUb == 0U && kMUb == 32U * kKiB);
    static_assert(kRecvE == 64U * kKiB && kRecvM == 96U * kKiB);
    static_assert(kWeAUb + kWsHalfBytes == kWeBUb && kWeBUb + kWsHalfBytes == kRecvM);
    static_assert(kWmAUb + kWsHalfBytes == kWmBUb && kWmBUb + kWsHalfBytes == kZPack0);
    static_assert(kZPack0 + 33U * kDim * 2U <= kZPack1);
    static_assert(kZPack1 + 33U * kDim * 2U <= kD128Ub0);
    static_assert(kTailZAPackUb + 33U * kWidth * 2U <= kD128Ub0);
    static_assert(kD0Ub + kDim * sizeof(float) == kQuadBankBaseUb);
    static_assert(kQOffDB == kQOffDA + kDim * sizeof(float));
    static_assert(kQOffDB + kDim * sizeof(float) == kQuadBankStrideUb);
    static_assert(kQuadBankStrideUb >= kChunkRows * kWidth * sizeof(float), "Quad bank must fit P_B (32 KiB)");
    static_assert(kEnd == 214U * 1024U, "Sum128 E||M AIV UB must be strictly 214.0 KiB");
    static_assert(kEnd <= 248U * 1024U, "Sum128 E||M AIV UB exceeds 248 KiB limit");
};

struct Sum128EmL1Map {
    static constexpr uint32_t kKiB        = 1024U;
    static constexpr uint32_t kPairBytes  = kPairRows * kDim * sizeof(bfloat16_t);   // 16 KiB
    static constexpr uint32_t kHalfSBytes = kDim * kDim * sizeof(bfloat16_t);        // 32 KiB

    static constexpr uint32_t kSL1         = 0U;                                     // 64 KiB ([128, 256] BF16 NZ: E | M)
    static constexpr uint32_t kEL1         = 0U;                                     // 32 KiB ([128, 128] BF16 NZ)
    static constexpr uint32_t kML1         = 32U * kKiB;                             // 32 KiB ([128, 128] BF16 NZ)
    static constexpr uint32_t kZAL1        = 64U * kKiB;                             // 32 KiB tail alias (Z_EA | Z_MA)
    static constexpr uint32_t kZEAL1       = 64U * kKiB;                             // 16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kZMAL1       = 80U * kKiB;                             // 16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kZEBL1       = 96U * kKiB;                             // 16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kZMBL1       = 112U * kKiB;                            // 16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kMbaL1       = 128U * kKiB;                            //  8 KiB ([64, 64]  BF16 NZ)
    // Separate Block banks (2 x 32 KiB = 64 KiB) for W_B' + K_A' -> frees kQuadBankL1 in Beat 0 for full-Quad prefetch!
    static constexpr uint32_t kBlockBase   = 136U * kKiB;
    static constexpr uint32_t kBlockStride = 32U * kKiB;
    static constexpr uint32_t kBlkOffWB    = 0U;                                     // 16 KiB (W_B' [64, 128] BF16 NZ)
    static constexpr uint32_t kBlkOffKA    = 16U * kKiB;                             // 16 KiB (K_A' [64, 128] BF16 NZ)
    // Double-buffered raw Quad banks (2 x 80 KiB = 160 KiB)
    static constexpr uint32_t kBankBase    = 200U * kKiB;
    static constexpr uint32_t kBankStride  = 80U * kKiB;
    static constexpr uint32_t kOffWUA      = 0U;                                     // 32 KiB ([64, 256] BF16 NZ: W_A | U_A)
    static constexpr uint32_t kOffWA       = 0U;                                     // 16 KiB
    static constexpr uint32_t kOffUA       = 16U * kKiB;                             // 16 KiB
    static constexpr uint32_t kOffKA       = 32U * kKiB;                             // 16 KiB
    static constexpr uint32_t kOffWB       = 48U * kKiB;                             // 16 KiB
    static constexpr uint32_t kOffKB       = 64U * kKiB;                             // 16 KiB
    static constexpr uint32_t kOffW0       = 0U;                                     //  8 KiB (tail)
    static constexpr uint32_t kOffK0       = 16U * kKiB;                             //  8 KiB (tail)
    static constexpr uint32_t kEnd         = kBankBase + 2U * kBankStride;           // 360 KiB / 512 KiB

    static_assert(kEL1 + kHalfSBytes == kML1 && kML1 + kHalfSBytes == kZEAL1);
    static_assert(kBlockBase + 2U * kBlockStride == kBankBase);
    static_assert(kEnd == 360U * 1024U, "Sum128 E||M L1 must be 360 KiB");
    static_assert(kEnd <= 512U * 1024U, "Sum128 E||M L1 exceeds 512 KiB limit");
};

struct Sum128EmL0Map {
    static constexpr uint32_t kKiB        = 1024U;
    static constexpr uint32_t kPairBytes  = kPairRows * kDim * sizeof(bfloat16_t);   // 16 KiB
    static constexpr uint32_t kDsHalfBytes = kDim * kDim * sizeof(float);            // 64 KiB

    // L0A (64 / 64 KiB): 100% resident across Quad, zero re-reads!
    static constexpr uint32_t kWBL0a      = 0U;                                      // W_B -> W_B' (16 KiB)
    static constexpr uint32_t kML0a       = 16U * kKiB;                              // M_BA (8 KiB)
    static constexpr uint32_t kKAL0a      = 16U * kKiB;                              // K_A' (16 KiB, after P_B)
    static constexpr uint32_t kWAL0a      = 32U * kKiB;                              // W_A  (16 KiB, resident Beat 0..2)
    static constexpr uint32_t kKBL0a      = 48U * kKiB;                              // K_B  (16 KiB, resident Beat 0..4)

    // L0B (64 / 64 KiB): M & E resident simultaneously, then Z_MA/Z_MB/Z_EA/Z_EB (4 x 16K)!
    static constexpr uint32_t kLoL0b      = 0U;                                      // K_A (16K) -> M (32K)
    static constexpr uint32_t kHiL0b      = 32U * kKiB;                              // WUA (32K) -> E (32K)
    static constexpr uint32_t kZmaL0b     = 0U;                                      // 16 KiB
    static constexpr uint32_t kZmbL0b     = 16U * kKiB;                              // 16 KiB
    static constexpr uint32_t kZeaL0b     = 32U * kKiB;                              // 16 KiB
    static constexpr uint32_t kZebL0b     = 48U * kKiB;                              // 16 KiB

    // L0C (256 / 256 KiB): 4 disjoint W*S slots + isolated dM (64K) + isolated dE (64K)!
    static constexpr uint32_t kML0c       = 0U;                                      //  16 KiB ([64, 64]   FP32)
    static constexpr uint32_t kPL0c       = 16U * kKiB;                              //  64 KiB ([64, 256]  FP32)
    static constexpr uint32_t kWeAL0c     = 0U;                                      //  32 KiB ([64, 128]  FP32)
    static constexpr uint32_t kWmBL0c     = 32U * kKiB;                              //  32 KiB ([64, 128]  FP32)
    static constexpr uint32_t kWeBL0c     = 64U * kKiB;                              //  32 KiB ([64, 128]  FP32)
    static constexpr uint32_t kWmAL0c     = 96U * kKiB;                              //  32 KiB ([64, 128]  FP32)
    static constexpr uint32_t kDmL0c      = 128U * kKiB;                             //  64 KiB ([128, 128] FP32)
    static constexpr uint32_t kDeL0c      = 192U * kKiB;                             //  64 KiB ([128, 128] FP32)
    static constexpr uint32_t kTailWsL0c  = 0U;
    static constexpr uint32_t kTailDsL0c  = 128U * kKiB;

    static_assert(kKBL0a + kPairBytes == 64U * kKiB);
    static_assert(kZebL0b + kPairBytes == 64U * kKiB);
    static_assert(kWmAL0c >= kPL0c + 64U * kKiB, "WM_A must not overlap P_B in L0C");
    static_assert(kWmAL0c + 32U * kKiB == kDmL0c);
    static_assert(kDmL0c + kDsHalfBytes == kDeL0c && kDeL0c + kDsHalfBytes == 256U * kKiB);
};

// Strictly 8 Hardware Mode-4 Flags (F0..F7), Wave 59 Law #2 compliant:
//   Even {0, 2, 4, 6}: ONLY AIV PIPE_MTE3 sets -> Cube PIPE_MTE1 waits
//   Odd  {1, 3, 5, 7}: ONLY Cube PIPE_FIX sets -> AIV PIPE_V waits
struct Sum128EmFlags {
    static constexpr uint16_t kMReady     = 0U; // AIV MTE3 -> Cube MTE1 (M in kML1; also tail kSReady)
    static constexpr uint16_t kZmaReady   = 0U; // AIV MTE3 -> Cube MTE1 (K_A' & Z_MA in L1, strictly after kWmAReady)
    static constexpr uint16_t kMergeReady = 1U; // Cube FIX -> AIV V    (P_B in alt bank; also tail kDs1Ready)
    static constexpr uint16_t kWmBReady   = 1U; // Cube FIX -> AIV V    (WM_B in kWmBUb, strictly after kBlockReady)
    static constexpr uint16_t kBlockReady = 2U; // AIV MTE3 -> Cube MTE1 (W_B' in kBlockBank[b])
    static constexpr uint16_t kZmbReady   = 2U; // AIV MTE3 -> Cube MTE1 (Z_MB in kZMBL1, strictly after kWmBReady)
    static constexpr uint16_t kWmAReady   = 3U; // Cube FIX -> AIV V    (WM_A in kWmAUb; also tail kWsAReady)
    static constexpr uint16_t kDmReady    = 3U; // Cube FIX -> AIV V    (dM in kRecvM, strictly after kZmaReady)
    static constexpr uint16_t kEReady     = 4U; // AIV MTE3 -> Cube MTE1 (E in kEL1)
    static constexpr uint16_t kZeaReady   = 4U; // AIV MTE3 -> Cube MTE1 (Z_EA in kZEAL1, strictly after kWeAReady)
    static constexpr uint16_t kWeAReady   = 5U; // Cube FIX -> AIV V    (WE_A in kWeAUb)
    static constexpr uint16_t kDeReady    = 5U; // Cube FIX -> AIV V    (dE in kRecvE, strictly after kZeaReady)
    static constexpr uint16_t kZebReady   = 6U; // AIV MTE3 -> Cube MTE1 (Z_EB in kZEBL1, single role)
    static constexpr uint16_t kWeBReady   = 7U; // Cube FIX -> AIV V    (WE_B in kWeBUb, single role)

    static constexpr uint16_t kTailSReady   = 0U;
    static constexpr uint16_t kTailZAReady  = 0U;
    static constexpr uint16_t kTailDsReady  = 1U;
    static constexpr uint16_t kTailWsAReady = 3U;
};

struct alignas(64) Sum128Args {
    uint64_t zoneHCubeBase;
    uint64_t zoneHAivUBase;
    uint64_t zoneHAivDBase;
    uint64_t sumScratchBase;
    uint32_t heads;
    uint32_t maxPairs;
    uint32_t totalChunks;
    uint32_t numCores;
};
using Sum64Args = Sum128Args;

namespace DetailSum128Em {

#if defined(__DAV_C310_CUBE__)
template <typename T>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<T> L1(uint32_t off)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::A1, off, (512U * 1024U - off) / sizeof(T));
}
template <typename T>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<T> L0a(uint32_t off)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::A2, off, (64U * 1024U - off) / sizeof(T));
}
template <typename T>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<T> L0b(uint32_t off)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::B2, off, (64U * 1024U - off) / sizeof(T));
}
template <typename T>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<T> L0c(uint32_t off)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::CO1, off, (256U * 1024U - off) / sizeof(T));
}
template <typename T>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<T> UbDst(uint32_t off, uint32_t elems)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::VECCALC, off, elems);
}

static constexpr AscendC::FixpipeConfig kFixRowMajorUb{AscendC::CO2Layout::ROW_MAJOR, true};
static constexpr AscendC::FixpipeConfig kFixNzUb{AscendC::CO2Layout::NZ, true};

__aicore__ inline __attribute__((always_inline)) void InitCubeSprSum128Em()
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
__aicore__ inline __attribute__((always_inline)) void WaitLanesMte1()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(FlagId);
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(static_cast<uint16_t>(FlagId + 16U));
}

template <uint16_t FlagId>
__aicore__ inline __attribute__((always_inline)) void SendLanesFix()
{
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(FlagId);
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(static_cast<uint16_t>(FlagId + 16U));
}

__aicore__ inline __attribute__((always_inline)) void PrefetchQuadL1(
    const __gm__ Sum128Args* args, uint64_t pairLinA, uint32_t bank)
{
    using namespace AscendC;
    const uint32_t base   = Sum128EmL1Map::kBankBase + bank * Sum128EmL1Map::kBankStride;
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

    DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffWA), wAGm, nd64);
    DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffUA), uAGm, nd64);
    DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffKA), kA0Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffKA + kBotHalfOff), kA1Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffWB), wBGm, nd64);
    DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffKB), kB0Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffKB + kBotHalfOff), kB1Gm, nz32Into64);
}

__aicore__ inline __attribute__((always_inline)) void PrefetchTailL1(
    const __gm__ Sum128Args* args, uint64_t pairLin, uint32_t count)
{
    using namespace AscendC;
    const uint32_t base  = Sum128EmL1Map::kBankBase;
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
        DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffWA), wGm, nd64);
        DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffKA), k0Gm, nz32Into64);
        DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffKA + kBotHalfOff), k1Gm, nz32Into64);
    } else {
        const Nd2NzParams nd32{1, static_cast<uint16_t>(kChunkRows), static_cast<uint16_t>(kDim), 0,
                               static_cast<uint16_t>(kDim), static_cast<uint16_t>(kChunkRows), 1, 0};
        DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffW0), wGm, nd32);
        DataCopy(L1<bfloat16_t>(base + Sum128EmL1Map::kOffK0), k0Gm, kChunkRows * kDim);
    }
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
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<T> UbT(uint32_t off, uint32_t elems)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::VECCALC, off, elems);
}
template <typename T>
__aicore__ inline __attribute__((always_inline)) __ubuf__ T* UbPtr(uint32_t off)
{
    return reinterpret_cast<__ubuf__ T*>(UbT<T>(off, 16U).GetPhyAddr());
}
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<bfloat16_t> L1Bf16(uint32_t off)
{
    return AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A1, off, (512U * 1024U - off) / 2U);
}

template <uint16_t FlagId>
__aicore__ inline __attribute__((always_inline)) void SendCubeMte3()
{
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(FlagId);
}

template <uint16_t FlagId>
__aicore__ inline __attribute__((always_inline)) void WaitCubeV()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_V>(FlagId);
}

__aicore__ inline __attribute__((always_inline)) void PrefetchQuadUb(
    const __gm__ Sum128Args* args, uint64_t pairLinA, uint32_t bank, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t qBase  = Sum128EmUbMap::kQuadBankBaseUb + bank * Sum128EmUbMap::kQuadBankStrideUb;
    const uint64_t hCubeA = args->zoneHCubeBase + pairLinA * kHCubePairBytes;
    const uint64_t hCubeB = hCubeA + kHCubePairBytes;
    const uint64_t hAivUA = args->zoneHAivUBase + pairLinA * kHAivUPairBytes;
    const uint64_t hAivUB = hAivUA + kHAivUPairBytes;
    const uint64_t hAivDA = args->zoneHAivDBase + pairLinA * kHAivDPairBytes;

    const uint32_t uLaneOff = (lane == 0U) ? kHAivOffU0 : kHAivOffU1;
    const uint32_t wLaneOff = (lane == 0U) ? kHCubeOffW0 : kHCubeOffW1;
    const uint32_t kLaneEl  = lane * kChunkRows * Sum128EmUbMap::kLaneRows;

    GlobalTensor<bfloat16_t> uAGm, uBGm, wBGm, k0Gm, k1Gm;
    GlobalTensor<float> dABGm;
    uAGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hAivUA + uLaneOff));
    uBGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hAivUB + uLaneOff));
    wBGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeB + wLaneOff));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeA + kHCubeOffKbar0));
    k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeA + kHCubeOffKbar1));
    dABGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hAivDA));

    DataCopy(UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffUA, kChunkRows * kDim), uAGm, kChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffUB, kChunkRows * kDim), uBGm, kChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffWB, kChunkRows * kDim), wBGm, kChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffK0, kChunkRows * Sum128EmUbMap::kLaneRows),
             k0Gm[kLaneEl], kChunkRows * Sum128EmUbMap::kLaneRows);
    DataCopy(UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffK1, kChunkRows * Sum128EmUbMap::kLaneRows),
             k1Gm[kLaneEl], kChunkRows * Sum128EmUbMap::kLaneRows);
    DataCopy(UbT<float>(qBase + Sum128EmUbMap::kQOffDA, 2U * kDim), dABGm, 2U * kDim);
}

__aicore__ inline __attribute__((always_inline)) void PrefetchTailUb(
    const __gm__ Sum128Args* args, uint64_t pairLin, uint32_t count, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t qBase = Sum128EmUbMap::kQuadBankBaseUb;
    const uint64_t hAivU = args->zoneHAivUBase + pairLin * kHAivUPairBytes;
    const uint64_t hAivD = args->zoneHAivDBase + pairLin * kHAivDPairBytes;

    GlobalTensor<float> dGm;
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hAivD));
    DataCopy(UbT<float>(Sum128EmUbMap::kD0Ub, kDim), dGm, kDim);

    GlobalTensor<bfloat16_t> uGm;
    if (count == 2U) {
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hAivU + (lane == 0U ? kHAivOffU0 : kHAivOffU1)));
        DataCopy(UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffUA, kChunkRows * kDim), uGm, kChunkRows * kDim);
    } else {
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
            hAivU + kHAivOffU0 + lane * kHalfChunkRows * kDim * sizeof(bfloat16_t)));
        DataCopy(UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffUA, kHalfChunkRows * kDim), uGm, kHalfChunkRows * kDim);
    }
}

template <uint32_t Width>
__aicore__ inline __attribute__((always_inline)) void PackStateNzToL1(
    uint32_t srcUbOff, uint32_t dstPackUbOff, uint32_t dstL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint32_t kLaneRows = Sum128EmUbMap::kLaneRows;
    auto* src = UbPtr<float>(srcUbOff);
    auto* dst = UbPtr<bfloat16_t>(dstPackUbOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t blk = 0U; blk < static_cast<uint16_t>((kLaneRows * Width) / 128U); ++blk) {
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
    const DataCopyParams move{static_cast<uint16_t>(Width / stripe), static_cast<uint16_t>(kLaneRows),
                              0U, static_cast<uint16_t>(kLaneRows)};
    DataCopy(nz[lane * kLaneRows * stripe], UbT<bfloat16_t>(dstPackUbOff, kLaneRows * Width), move);
}

__aicore__ inline __attribute__((always_inline)) void InitStateNzUb(uint32_t stateUbOff, uint32_t lane)
{
    using namespace AscendC;
    constexpr uint32_t kLaneRows = Sum128EmUbMap::kLaneRows;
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

// MergeLevel2 Part 1: d_128 -> kD128Ub[bank] + dTiles + W_B' -> kBlockBank[bank].WB
__aicore__ inline __attribute__((always_inline)) void MergeLevel2WB(
    uint32_t bank, uint32_t qBase, uint32_t pOff, uint32_t d128Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;

    auto* wBUb    = UbPtr<bfloat16_t>(qBase + Sum128EmUbMap::kQOffWB);
    auto* pBUb    = UbPtr<float>(pOff);
    auto* wPackUb = UbPtr<bfloat16_t>(Sum128EmUbMap::kZPack0);
    auto* dAUb    = UbPtr<float>(qBase + Sum128EmUbMap::kQOffDA);
    auto* dBUb    = UbPtr<float>(qBase + Sum128EmUbMap::kQOffDB);
    auto* d128Ub  = UbPtr<float>(d128Off);
    auto* dTileUb = UbPtr<float>(Sum128EmUbMap::kDTileUb);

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

    const uint32_t blkBase = Sum128EmL1Map::kBlockBase + bank * Sum128EmL1Map::kBlockStride;
    const DataCopyParams pack32{kDim / stripe, static_cast<uint16_t>(kChunkRows), 1U,
                                static_cast<uint16_t>(kPairRows - kChunkRows)};
    auto wbL1 = L1Bf16(blkBase + Sum128EmL1Map::kBlkOffWB);
    DataCopy(wbL1[(lane * kChunkRows) * stripe], UbT<bfloat16_t>(Sum128EmUbMap::kZPack0, (kChunkRows + 1U) * kDim), pack32);
}

// MergeLevel2 Part 2a: scale K_A' -> kBlockBank[bank].KA (guaranteed in L1 before F0(Zma)!)
__aicore__ inline __attribute__((always_inline)) void MergeLevel2KA(
    uint32_t bank, uint32_t qBase, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;

    auto* k0Ub    = UbPtr<bfloat16_t>(qBase + Sum128EmUbMap::kQOffK0);
    auto* k1Ub    = UbPtr<bfloat16_t>(qBase + Sum128EmUbMap::kQOffK1);
    auto* dTileUb = UbPtr<float>(Sum128EmUbMap::kDTileUb);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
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

    const uint32_t blkBase = Sum128EmL1Map::kBlockBase + bank * Sum128EmL1Map::kBlockStride;
    auto kaL1 = L1Bf16(blkBase + Sum128EmL1Map::kBlkOffKA);
    DataCopy(kaL1[lane * 4U * kPairRows * stripe],
             UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffK0, kChunkRows * Sum128EmUbMap::kLaneRows),
             DataCopyParams{4U, static_cast<uint16_t>(kChunkRows), 0U, static_cast<uint16_t>(kChunkRows)});
    DataCopy(kaL1[(lane * 4U * kPairRows + kChunkRows) * stripe],
             UbT<bfloat16_t>(qBase + Sum128EmUbMap::kQOffK1, kChunkRows * Sum128EmUbMap::kLaneRows),
             DataCopyParams{4U, static_cast<uint16_t>(kChunkRows), 0U, static_cast<uint16_t>(kChunkRows)});
}

// Fused ComputeZ_EB: Z_EB = (U_B - P_B[:, 128:256]) - WE_B -> [64, 128] BF16 NZ (eliminates MergeLevel2UB!)
__aicore__ inline __attribute__((always_inline)) void ComputeZEBFusedAndPublish(
    uint32_t wsOff, uint32_t uOff, uint32_t pOff, uint32_t zPackOff, uint32_t zDstL1, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe  = 16U;
    constexpr uint16_t nRows   = static_cast<uint16_t>(kChunkRows);
    constexpr uint16_t padRows = static_cast<uint16_t>(kChunkRows + 1U);

    auto* wsUb  = UbPtr<float>(wsOff);
    auto* uUb   = UbPtr<bfloat16_t>(uOff);
    auto* pBUb  = UbPtr<float>(pOff);
    auto* dstUb = UbPtr<bfloat16_t>(zPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0U; row < nRows; ++row) {
            RegTensor<float> wsEven, wsOdd, uEven, uOdd, pEven, pOdd;
            RegTensor<bfloat16_t> uVec, lo, hi;
            DataCopy(uVec, uUb + row * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, kBf2fOne>(uOdd, uVec, bf16);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, pBUb + row * kWidth + kDim);
            Sub(uEven, uEven, pEven, fp32);
            Sub(uOdd, uOdd, pOdd, fp32);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * kDim);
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
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    auto zL1 = L1Bf16(zDstL1);
    const DataCopyParams write{kDim / stripe, nRows, 1U, static_cast<uint16_t>(kPairRows - nRows)};
    DataCopy(zL1[(lane * nRows) * stripe], UbT<bfloat16_t>(zPackOff, static_cast<uint32_t>(padRows) * kDim), write);
}

template <bool HasU>
__aicore__ inline __attribute__((always_inline)) void ComputeZ128AndPublish(
    uint32_t wsOff, uint32_t uOff, uint32_t zPackOff, uint32_t zDstL1, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe  = 16U;
    constexpr uint16_t nRows   = static_cast<uint16_t>(kChunkRows);
    constexpr uint16_t padRows = static_cast<uint16_t>(kChunkRows + 1U);

    auto* wsUb  = UbPtr<float>(wsOff);
    auto* uUb   = UbPtr<bfloat16_t>(uOff);
    auto* dstUb = UbPtr<bfloat16_t>(zPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> zero;
        if constexpr (!HasU) {
            Duplicate(zero, 0.0f);
        }
        for (uint16_t row = 0U; row < nRows; ++row) {
            RegTensor<float> wsEven, wsOdd;
            RegTensor<bfloat16_t> lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * kDim);
            if constexpr (HasU) {
                RegTensor<bfloat16_t> uVec;
                RegTensor<float> uEven, uOdd;
                DataCopy(uVec, uUb + row * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(uEven, uVec, bf16);
                Cast<float, bfloat16_t, kBf2fOne>(uOdd, uVec, bf16);
                Sub(wsEven, uEven, wsEven, fp32);
                Sub(wsOdd, uOdd, wsOdd, fp32);
            } else {
                Sub(wsEven, zero, wsEven, fp32);
                Sub(wsOdd, zero, wsOdd, fp32);
            }
            Cast<bfloat16_t, float, kF2bfZero>(lo, wsEven, fp32);
            Cast<bfloat16_t, float, kF2bfOne>(hi, wsOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                dstUb + row * stripe, lo, padRows, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    auto zL1 = L1Bf16(zDstL1);
    const DataCopyParams write{kDim / stripe, nRows, 1U, static_cast<uint16_t>(kPairRows - nRows)};
    DataCopy(zL1[(lane * nRows) * stripe], UbT<bfloat16_t>(zPackOff, static_cast<uint32_t>(padRows) * kDim), write);
}

__aicore__ inline __attribute__((always_inline)) void ComputeZ256TailAndPublish(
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

template <bool PublishNext, uint32_t Width>
__aicore__ inline __attribute__((always_inline)) void UpdateStateAndMaybePack(
    uint32_t sUbOff, uint32_t dsUbOff, uint32_t dstL1Off, uint32_t dUbOff, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint32_t kLaneRows = Sum128EmUbMap::kLaneRows;
    static_assert(Width == kDim || Width == kWidth);

    auto* sUb  = UbPtr<float>(sUbOff);
    auto* dsUb = UbPtr<float>(dsUbOff);
    auto* nzUb = UbPtr<bfloat16_t>(dsUbOff);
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
#define KCP_SUM128EM_STEP(OFF_ADD, GREG)                                                            \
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
            KCP_SUM128EM_STEP(0U,   g0);
            KCP_SUM128EM_STEP(128U, g1);
            KCP_SUM128EM_STEP(256U, g2);
            KCP_SUM128EM_STEP(384U, g3);
            KCP_SUM128EM_STEP(512U, g4);
            KCP_SUM128EM_STEP(640U, g5);
            KCP_SUM128EM_STEP(768U, g6);
            KCP_SUM128EM_STEP(896U, g7);
#undef KCP_SUM128EM_STEP
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1Bf16(dstL1Off);
        const DataCopyParams move{static_cast<uint16_t>(Width / stripe), static_cast<uint16_t>(kLaneRows),
                                  0U, static_cast<uint16_t>(kLaneRows)};
        DataCopy(nz[lane * kLaneRows * stripe], UbT<bfloat16_t>(dsUbOff, kLaneRows * Width), move);
    }
}

template <bool BypassL2 = false>
__aicore__ inline __attribute__((always_inline)) void ExportSummaryNzToNd(
    uint32_t nzUbOff, uint32_t ndUbOff, GM_ADDR dstGm, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint32_t kLaneRows = Sum128EmUbMap::kLaneRows;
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

} // namespace DetailSum128Em

namespace DetailSum128 {
#if defined(__DAV_C310_VEC__)
using DetailSum128Em::UbT;
#endif
} // namespace DetailSum128

// ============================================================================
// Core Primitive 2A: Same-Head E || M Column-Split Dual-Stream Sum128 Executor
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
    const uint32_t quads       = numFullPairs / 2U;
    const uint32_t hasTailPair = numFullPairs & 1U;
    const uint32_t tailSteps   = hasTailPair + (hasOddChunk32 ? 1U : 0U);
    if (quads == 0U && tailSteps == 0U) {
        return;
    }

#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)isFirstTile; (void)saveStateForNext; (void)exportOut;
    using namespace AscendC;
    using namespace DetailSum128Em;

    InitCubeSprSum128Em();

    const auto eL1    = L1<bfloat16_t>(Sum128EmL1Map::kEL1);
    const auto mSL1   = L1<bfloat16_t>(Sum128EmL1Map::kML1);
    const auto sL1    = L1<bfloat16_t>(Sum128EmL1Map::kSL1);
    const auto zEaL1  = L1<bfloat16_t>(Sum128EmL1Map::kZEAL1);
    const auto zMaL1  = L1<bfloat16_t>(Sum128EmL1Map::kZMAL1);
    const auto zEbL1  = L1<bfloat16_t>(Sum128EmL1Map::kZEBL1);
    const auto zMbL1  = L1<bfloat16_t>(Sum128EmL1Map::kZMBL1);
    const auto mbaL1  = L1<bfloat16_t>(Sum128EmL1Map::kMbaL1);
    const auto wbL0a  = L0a<bfloat16_t>(Sum128EmL0Map::kWBL0a);
    const auto mbaL0a = L0a<bfloat16_t>(Sum128EmL0Map::kML0a);
    const auto kaL0a  = L0a<bfloat16_t>(Sum128EmL0Map::kKAL0a);
    const auto waL0a  = L0a<bfloat16_t>(Sum128EmL0Map::kWAL0a);
    const auto kbL0a  = L0a<bfloat16_t>(Sum128EmL0Map::kKBL0a);
    const auto loL0b  = L0b<bfloat16_t>(Sum128EmL0Map::kLoL0b);
    const auto hiL0b  = L0b<bfloat16_t>(Sum128EmL0Map::kHiL0b);
    const auto zmaL0b = L0b<bfloat16_t>(Sum128EmL0Map::kZmaL0b);
    const auto zmbL0b = L0b<bfloat16_t>(Sum128EmL0Map::kZmbL0b);
    const auto zeaL0b = L0b<bfloat16_t>(Sum128EmL0Map::kZeaL0b);
    const auto zebL0b = L0b<bfloat16_t>(Sum128EmL0Map::kZebL0b);
    const auto mL0c      = L0c<float>(Sum128EmL0Map::kML0c);
    const auto pL0c      = L0c<float>(Sum128EmL0Map::kPL0c);
    const auto weAL0c    = L0c<float>(Sum128EmL0Map::kWeAL0c);
    const auto wmBL0c    = L0c<float>(Sum128EmL0Map::kWmBL0c);
    const auto weBL0c    = L0c<float>(Sum128EmL0Map::kWeBL0c);
    const auto wmAL0c    = L0c<float>(Sum128EmL0Map::kWmAL0c);
    const auto dmL0c     = L0c<float>(Sum128EmL0Map::kDmL0c);
    const auto deL0c     = L0c<float>(Sum128EmL0Map::kDeL0c);
    const auto tailWsL0c = L0c<float>(Sum128EmL0Map::kTailWsL0c);
    const auto tailDsL0c = L0c<float>(Sum128EmL0Map::kTailDsL0c);

    DataCopyCO12DstParams fixM64;
    fixM64.quantPre  = QuantMode_t::F322BF16;
    fixM64.nz2ndEn   = false;
    fixM64.nSize     = kPairRows; fixM64.mSize     = kPairRows;
    fixM64.dstStride = kPairRows; fixM64.srcStride = kPairRows;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixP64, fixW64, fixTail64, fixTail32;
    fixP64.nSize = kWidth; fixP64.mSize = kPairRows;
    fixP64.srcStride = kPairRows; fixP64.dstStride = kWidth;
    fixP64.params.ndNum = 1; fixP64.dualDstCtl = 1; fixP64.subBlockId = false;

    fixW64 = fixP64;
    fixW64.nSize = kDim; fixW64.dstStride = kDim;

    fixTail64 = fixP64;
    fixTail32 = fixP64;
    fixTail32.mSize = kChunkRows; fixTail32.srcStride = kChunkRows;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDsFull, fixDsHalf;
    fixDsFull.nSize = kWidth; fixDsFull.mSize = kDim;
    fixDsFull.srcStride = kDim; fixDsFull.dstStride = kDim << 3;
    fixDsFull.quantPre = QuantMode_t::NoQuant; fixDsFull.dualDstCtl = 1; fixDsFull.subBlockId = false;

    fixDsHalf = fixDsFull;
    fixDsHalf.nSize = kDim;

    MmadParams mmM64{kPairRows, kPairRows, kDim, 0, false, true}; mmM64.disableGemv = true;
    MmadParams mmP64{kPairRows, kWidth, kPairRows, 0, false, true}; mmP64.disableGemv = true;
    MmadParams mmW128{kPairRows, kDim, kDim, 0, false, true}; mmW128.disableGemv = true;
    MmadParams mmHalfInit{kDim, kDim, kPairRows, 0, false, true}; mmHalfInit.disableGemv = true;
    MmadParams mmHalfAcc{kDim, kDim, kPairRows, 0, false, false}; mmHalfAcc.disableGemv = true;
    MmadParams mmTailWs64{kPairRows, kWidth, kDim, 0, false, true}; mmTailWs64.disableGemv = true;
    MmadParams mmTailWs32{kChunkRows, kWidth, kDim, 0, false, true}; mmTailWs32.disableGemv = true;
    MmadParams mmTailDs64{kDim, kWidth, kPairRows, 0, false, true}; mmTailDs64.disableGemv = true;
    MmadParams mmTailDs32{kDim, kWidth, kChunkRows, 0, false, true}; mmTailDs32.disableGemv = true;

    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::M_MTE1>(0); // L0B[0..32K) free
    SetFlag<HardEvent::M_MTE1>(1); // L0B[32..64K) free
    SetFlag<HardEvent::M_MTE1>(2); // L0A[0..16K) & L0A[32..48K) free
    SetFlag<HardEvent::M_MTE1>(3); // L0A[16..32K) & L0A[48..64K) free
    SetFlag<HardEvent::FIX_M>(0);  // L0C[0..32K) free (M_BA / WE_A)
    SetFlag<HardEvent::FIX_M>(2);  // L0C[32..96K) free (WM_B / WE_B -> next P_B)
    SetFlag<HardEvent::FIX_M>(3);  // L0C[96..128K) free (WM_A)
    SetFlag<HardEvent::FIX_M>(4);  // L0C[128..192K) free (dM)
    SetFlag<HardEvent::FIX_M>(5);  // L0C[192..256K) free (dE)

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
        const uint32_t b       = q & 1U;
        const uint32_t base    = Sum128EmL1Map::kBankBase + b * Sum128EmL1Map::kBankStride;
        const uint32_t blkBase = Sum128EmL1Map::kBlockBase + b * Sum128EmL1Map::kBlockStride;
        const uint32_t pOff    = Sum128EmUbMap::kQuadBankBaseUb + (1U - b) * Sum128EmUbMap::kQuadBankStrideUb;

        // ====================================================================
        // BEAT 0: M_BA + P_B -> F1(Merge) + Beat-0 full-Quad L1 prefetch(q+2)!
        // ====================================================================
        WaitFlag<HardEvent::MTE2_MTE1>(b);

        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(2);
        PipeBarrier<PIPE_MTE1>();
        LoadData(wbL0a, L1<bfloat16_t>(base + Sum128EmL1Map::kOffWB), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        LoadData(waL0a, L1<bfloat16_t>(base + Sum128EmL1Map::kOffWA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        LoadData(loL0b, L1<bfloat16_t>(base + Sum128EmL1Map::kOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(0);
        Mmad(mL0c, wbL0a, loL0b, mmM64);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(2);
        SetFlag<HardEvent::M_FIX>(0);

        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::M_MTE1>(3);
        PipeBarrier<PIPE_MTE1>();
        LoadData(hiL0b, L1<bfloat16_t>(base + Sum128EmL1Map::kOffWUA), LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});
        LoadData(kbL0a, L1<bfloat16_t>(base + Sum128EmL1Map::kOffKB), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        // All 5 tensors read from kQuadBankL1[b] -> release bank b IMMEDIATELY for full-Quad Prefetch(q+2)!
        SetFlag<HardEvent::MTE1_MTE2>(b);
        if (q + 2U < quads) {
            WaitFlag<HardEvent::MTE1_MTE2>(b);
            PrefetchQuadL1(args, cachePairBase + static_cast<uint64_t>(q + 2U) * 2ULL, b);
            SetFlag<HardEvent::MTE2_MTE1>(b);
        }

        WaitFlag<HardEvent::M_FIX>(0);
        DataCopy(mbaL1, mL0c, fixM64);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_MTE1>(0);

        WaitFlag<HardEvent::FIX_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        LoadData(mbaL0a, mbaL1, LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(2);
        Mmad(pL0c, mbaL0a, hiL0b, mmP64);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_MTE1>(3);
        SetFlag<HardEvent::M_FIX>(1);

        WaitFlag<HardEvent::M_FIX>(1);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(pOff, kChunkRows * kWidth), pL0c, fixP64);
        SetFlag<HardEvent::FIX_M>(1);
        SendLanesFix<Sum128EmFlags::kMergeReady>();

        // WM_A = W_A @ M -> L0C[96..128K) (disjoint from P_B -> starts before P_B Fixpipe completes!)
        WaitLanesMte1<Sum128EmFlags::kMReady>();
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        LoadData(loL0b, mSL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(3);
        Mmad(wmAL0c, waL0a, loL0b, mmW128);
        SetFlag<HardEvent::M_FIX>(2);

        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum128EmUbMap::kWmAUb, Sum128EmUbMap::kWsHalfElems), wmAL0c, fixW64);
        SetFlag<HardEvent::FIX_M>(3);
        SendLanesFix<Sum128EmFlags::kWmAReady>();

        // ====================================================================
        // BEAT 1-2: WE_A(wait F4) -> F5, then WM_B+WE_B(wait F2) -> F1/F7!
        // ====================================================================
        WaitLanesMte1<Sum128EmFlags::kEReady>();
        WaitFlag<HardEvent::M_MTE1>(1);
        PipeBarrier<PIPE_MTE1>();
        LoadData(hiL0b, eL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        Mmad(weAL0c, waL0a, hiL0b, mmW128);
        SetFlag<HardEvent::M_FIX>(3);

        WaitFlag<HardEvent::M_FIX>(3);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum128EmUbMap::kWeAUb, Sum128EmUbMap::kWsHalfElems), weAL0c, fixW64);
        SetFlag<HardEvent::FIX_M>(0);
        SendLanesFix<Sum128EmFlags::kWeAReady>();

        WaitLanesMte1<Sum128EmFlags::kBlockReady>();
        WaitFlag<HardEvent::M_MTE1>(2);
        PipeBarrier<PIPE_MTE1>();
        LoadData(wbL0a, L1<bfloat16_t>(blkBase + Sum128EmL1Map::kBlkOffWB), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        Mmad(wmBL0c, wbL0a, loL0b, mmW128);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(4);

        Mmad(weBL0c, wbL0a, hiL0b, mmW128);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_MTE1>(2);
        SetFlag<HardEvent::M_FIX>(5);

        WaitFlag<HardEvent::M_FIX>(4);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum128EmUbMap::kWmBUb, Sum128EmUbMap::kWsHalfElems), wmBL0c, fixW64);
        SendLanesFix<Sum128EmFlags::kWmBReady>();

        WaitFlag<HardEvent::M_FIX>(5);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum128EmUbMap::kWeBUb, Sum128EmUbMap::kWsHalfElems), weBL0c, fixW64);
        SetFlag<HardEvent::FIX_M>(2);
        SendLanesFix<Sum128EmFlags::kWeBReady>();

        // ====================================================================
        // BEAT 3: dM_0(wait F0) + dE_0(wait F4) BACK-TO-BACK (both already in L1!)
        // ====================================================================
        WaitLanesMte1<Sum128EmFlags::kZmaReady>();
        WaitFlag<HardEvent::M_MTE1>(3);
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        LoadData(kaL0a, L1<bfloat16_t>(blkBase + Sum128EmL1Map::kBlkOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        LoadData(zmaL0b, zMaL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(4);
        Mmad(dmL0c, kaL0a, zmaL0b, mmHalfInit);

        WaitLanesMte1<Sum128EmFlags::kZeaReady>();
        WaitFlag<HardEvent::M_MTE1>(1);
        PipeBarrier<PIPE_MTE1>();
        LoadData(zeaL0b, zEaL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(5);
        Mmad(deL0c, kaL0a, zeaL0b, mmHalfInit);

        // ====================================================================
        // BEAT 4: dM_1(wait F2)->F3(Dm) + dE_1(wait F6)->F5(De) (hidden behind dM0+dE0!)
        // ====================================================================
        WaitLanesMte1<Sum128EmFlags::kZmbReady>();
        PipeBarrier<PIPE_MTE1>();
        LoadData(zmbL0b, zMbL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        PipeBarrier<PIPE_M>();
        Mmad(dmL0c, kbL0a, zmbL0b, mmHalfAcc);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(4);

        WaitFlag<HardEvent::M_FIX>(4);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum128EmUbMap::kRecvM, Sum128EmUbMap::kLaneHalfElems), dmL0c, fixDsHalf);
        SetFlag<HardEvent::FIX_M>(4);
        SendLanesFix<Sum128EmFlags::kDmReady>();

        WaitLanesMte1<Sum128EmFlags::kZebReady>();
        PipeBarrier<PIPE_MTE1>();
        LoadData(zebL0b, zEbL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        PipeBarrier<PIPE_M>();
        Mmad(deL0c, kbL0a, zebL0b, mmHalfAcc);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_MTE1>(3);
        SetFlag<HardEvent::M_FIX>(5);

        WaitFlag<HardEvent::M_FIX>(5);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum128EmUbMap::kRecvE, Sum128EmUbMap::kLaneHalfElems), deL0c, fixDsHalf);
        SetFlag<HardEvent::FIX_M>(5);
        SendLanesFix<Sum128EmFlags::kDeReady>();
    }

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::M_MTE1>(2);
    WaitFlag<HardEvent::M_MTE1>(3);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::FIX_M>(3);
    WaitFlag<HardEvent::FIX_M>(4);
    WaitFlag<HardEvent::FIX_M>(5);

    if (tailSteps > 0U) {
        const auto zAL1 = L1<bfloat16_t>(Sum128EmL1Map::kZAL1);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(4);

        #pragma nounroll
        for (uint32_t ts = 0U; ts < tailSteps; ++ts) {
            const bool isPair    = (ts == 0U && hasTailPair != 0U);
            const uint64_t pLin  = cachePairBase + static_cast<uint64_t>(quads) * 2ULL + (isPair ? 0ULL : static_cast<uint64_t>(hasTailPair));
            const uint32_t count = isPair ? 2U : 1U;
            const uint32_t base  = Sum128EmL1Map::kBankBase;

            WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchTailL1(args, pLin, count);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE2_MTE1>(0);

            WaitLanesMte1<Sum128EmFlags::kTailSReady>();
            WaitFlag<HardEvent::M_MTE1>(0);
            PipeBarrier<PIPE_MTE1>();
            if (count == 2U) {
                LoadData(wbL0a, L1<bfloat16_t>(base + Sum128EmL1Map::kOffWA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
            } else {
                LoadData(wbL0a, L1<bfloat16_t>(base + Sum128EmL1Map::kOffW0), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
            }
            LoadData(loL0b, sL1, LoadData2DParamsV2{0, 0, 8, 16, 8, 16, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(0);
            Mmad(tailWsL0c, wbL0a, loL0b, count == 2U ? mmTailWs64 : mmTailWs32);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);

            WaitFlag<HardEvent::M_FIX>(0);
            Fixpipe<float, float, kFixRowMajorUb>(
                UbDst<float>(Sum128EmUbMap::kWsAUb, (count == 2U ? kChunkRows : kHalfChunkRows) * kWidth),
                tailWsL0c, count == 2U ? fixTail64 : fixTail32);
            SetFlag<HardEvent::FIX_M>(0);
            SendLanesFix<Sum128EmFlags::kTailWsAReady>();

            WaitLanesMte1<Sum128EmFlags::kTailZAReady>();
            WaitFlag<HardEvent::M_MTE1>(0);
            PipeBarrier<PIPE_MTE1>();
            if (count == 2U) {
                LoadData(wbL0a, L1<bfloat16_t>(base + Sum128EmL1Map::kOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
                LoadData(loL0b, zAL1, LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});
            } else {
                LoadData(wbL0a, L1<bfloat16_t>(base + Sum128EmL1Map::kOffK0), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                LoadData(loL0b, zAL1, LoadData2DParamsV2{0, 0, 2, 16, 2, 16, true, 0});
            }
            SetFlag<HardEvent::MTE1_MTE2>(0);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(4);
            Mmad(tailDsL0c, wbL0a, loL0b, count == 2U ? mmTailDs64 : mmTailDs32);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(4);

            WaitFlag<HardEvent::M_FIX>(4);
            Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum128EmUbMap::kDsUb, Sum128EmUbMap::kLaneElems), tailDsL0c, fixDsFull);
            SetFlag<HardEvent::FIX_M>(4);
            SendLanesFix<Sum128EmFlags::kTailDsReady>();
        }

        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(4);
    }

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailSum128Em;

    const uint64_t coreScratch = args->sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes;
    GM_ADDR saLaneGm = reinterpret_cast<GM_ADDR>(
        coreScratch + kSumCoreSaOff + static_cast<uint64_t>(lane) * Sum128EmUbMap::kLaneElems * sizeof(float));
    GlobalTensor<float> saGm;
    saGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(saLaneGm));

    if (isFirstTile) {
        InitStateNzUb(Sum128EmUbMap::kSUb, lane);
    } else {
        DataCopy(UbT<float>(Sum128EmUbMap::kSUb, Sum128EmUbMap::kLaneElems), saGm, Sum128EmUbMap::kLaneElems);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
    }

    if (quads > 0U) {
        PackStateNzToL1<kDim>(Sum128EmUbMap::kMUb, Sum128EmUbMap::kRecvM, Sum128EmL1Map::kML1, lane);
        SendCubeMte3<Sum128EmFlags::kMReady>();
        PackStateNzToL1<kDim>(Sum128EmUbMap::kEUb, Sum128EmUbMap::kRecvE, Sum128EmL1Map::kEL1, lane);
        SendCubeMte3<Sum128EmFlags::kEReady>();
    } else {
        PackStateNzToL1<kWidth>(Sum128EmUbMap::kSUb, Sum128EmUbMap::kDsUb, Sum128EmL1Map::kSL1, lane);
        SendCubeMte3<Sum128EmFlags::kTailSReady>();
    }

    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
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
        const uint32_t b        = q & 1U;
        const uint32_t nb       = 1U - b;
        const uint32_t qBase    = Sum128EmUbMap::kQuadBankBaseUb + b * Sum128EmUbMap::kQuadBankStrideUb;
        const uint32_t pOff     = Sum128EmUbMap::kQuadBankBaseUb + nb * Sum128EmUbMap::kQuadBankStrideUb;
        const uint32_t d128Cur  = Sum128EmUbMap::kD128Ub0 + b * 512U;
        const uint32_t d128Prev = Sum128EmUbMap::kD128Ub0 + nb * 512U;
        const bool hasNextQuad  = (q + 1U < quads);

        if (q > 0U) {
            WaitCubeV<Sum128EmFlags::kDeReady>();
            UpdateStateAndMaybePack<true, kDim>(
                Sum128EmUbMap::kEUb, Sum128EmUbMap::kRecvE, Sum128EmL1Map::kEL1, d128Prev, lane);
            SendCubeMte3<Sum128EmFlags::kEReady>();
        }

        WaitFlag<HardEvent::MTE2_V>(b);
        WaitCubeV<Sum128EmFlags::kMergeReady>();
        WaitFlag<HardEvent::MTE3_V>(0);
        MergeLevel2WB(b, qBase, pOff, d128Cur, lane);
        SetFlag<HardEvent::MTE3_V>(0);
        SendCubeMte3<Sum128EmFlags::kBlockReady>();

        // Scale K_A' -> kBlockBank[b].KA, then fire Z_MA & Z_EA IMMEDIATELY (both WM_A & WE_A ready!)
        MergeLevel2KA(b, qBase, lane);
        SetFlag<HardEvent::MTE3_MTE2>(b);

        WaitCubeV<Sum128EmFlags::kWmAReady>();
        WaitFlag<HardEvent::MTE3_V>(1);
        ComputeZ128AndPublish<false>(
            Sum128EmUbMap::kWmAUb, 0U, Sum128EmUbMap::kZPack1, Sum128EmL1Map::kZMAL1, lane);
        SetFlag<HardEvent::MTE3_V>(1);
        SendCubeMte3<Sum128EmFlags::kZmaReady>(); // Guarantees BOTH K_A' and Z_MA in L1!

        WaitCubeV<Sum128EmFlags::kWeAReady>();
        WaitFlag<HardEvent::MTE3_V>(0);
        ComputeZ128AndPublish<true>(
            Sum128EmUbMap::kWeAUb, qBase + Sum128EmUbMap::kQOffUA, Sum128EmUbMap::kZPack0, Sum128EmL1Map::kZEAL1, lane);
        SetFlag<HardEvent::MTE3_V>(0);
        SendCubeMte3<Sum128EmFlags::kZeaReady>();

        WaitCubeV<Sum128EmFlags::kWmBReady>();
        WaitFlag<HardEvent::MTE3_V>(1);
        ComputeZ128AndPublish<false>(
            Sum128EmUbMap::kWmBUb, 0U, Sum128EmUbMap::kZPack1, Sum128EmL1Map::kZMBL1, lane);
        SetFlag<HardEvent::MTE3_V>(1);
        SendCubeMte3<Sum128EmFlags::kZmbReady>();

        // Fused Z_EB = (U_B - P_B[:, 128:256]) - WE_B (eliminates entire MergeLevel2UB loop!)
        WaitCubeV<Sum128EmFlags::kWeBReady>();
        WaitFlag<HardEvent::MTE3_V>(0);
        ComputeZEBFusedAndPublish(
            Sum128EmUbMap::kWeBUb, qBase + Sum128EmUbMap::kQOffUB, pOff,
            Sum128EmUbMap::kZPack0, Sum128EmL1Map::kZEBL1, lane);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::V_MTE2>(b);
        SendCubeMte3<Sum128EmFlags::kZebReady>();

        if (hasNextQuad) {
            SetFlag<HardEvent::V_MTE2>(2);
            WaitFlag<HardEvent::V_MTE2>(nb);
            WaitFlag<HardEvent::MTE3_MTE2>(nb);
            WaitFlag<HardEvent::V_MTE2>(2);
            PrefetchQuadUb(args, cachePairBase + static_cast<uint64_t>(q + 1U) * 2ULL, nb, lane);
            SetFlag<HardEvent::MTE2_V>(nb);
        }

        WaitCubeV<Sum128EmFlags::kDmReady>();
        if (hasNextQuad) {
            UpdateStateAndMaybePack<true, kDim>(
                Sum128EmUbMap::kMUb, Sum128EmUbMap::kRecvM, Sum128EmL1Map::kML1, d128Cur, lane);
            SendCubeMte3<Sum128EmFlags::kMReady>();
        } else if (tailSteps > 0U) {
            UpdateStateAndMaybePack<true, kDim>(
                Sum128EmUbMap::kMUb, Sum128EmUbMap::kRecvM, Sum128EmL1Map::kML1, d128Cur, lane);
        } else {
            UpdateStateAndMaybePack<false, kDim>(
                Sum128EmUbMap::kMUb, Sum128EmUbMap::kRecvM, Sum128EmL1Map::kML1, d128Cur, lane);
            if (saveStateForNext && exportOut == nullptr) {
                SetFlag<HardEvent::V_MTE3>(1);
                WaitFlag<HardEvent::V_MTE3>(1);
                DataCopy(saGm[Sum128EmUbMap::kLaneHalfElems],
                         UbT<float>(Sum128EmUbMap::kMUb, Sum128EmUbMap::kLaneHalfElems),
                         Sum128EmUbMap::kLaneHalfElems);
            }
        }
    }

    if (quads > 0U) {
        const uint32_t d128Last = Sum128EmUbMap::kD128Ub0 + ((quads - 1U) & 1U) * 512U;
        WaitCubeV<Sum128EmFlags::kDeReady>();
        if (tailSteps > 0U) {
            UpdateStateAndMaybePack<true, kDim>(
                Sum128EmUbMap::kEUb, Sum128EmUbMap::kRecvE, Sum128EmL1Map::kEL1, d128Last, lane);
            SendCubeMte3<Sum128EmFlags::kTailSReady>();
        } else {
            UpdateStateAndMaybePack<false, kDim>(
                Sum128EmUbMap::kEUb, Sum128EmUbMap::kRecvE, Sum128EmL1Map::kEL1, d128Last, lane);
            if (saveStateForNext && exportOut == nullptr) {
                SetFlag<HardEvent::V_MTE3>(1);
                WaitFlag<HardEvent::V_MTE3>(1);
                DataCopy(saGm, UbT<float>(Sum128EmUbMap::kEUb, Sum128EmUbMap::kLaneHalfElems),
                         Sum128EmUbMap::kLaneHalfElems);
                spilledInLoop = true;
            }
        }
    }

    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);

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

        WaitCubeV<Sum128EmFlags::kTailWsAReady>();
        ComputeZ256TailAndPublish(Sum128EmUbMap::kWsAUb, Sum128EmUbMap::kQuadBankBaseUb + Sum128EmUbMap::kQOffUA,
                                  Sum128EmUbMap::kTailZAPackUb, Sum128EmL1Map::kZAL1, count, lane);
        SendCubeMte3<Sum128EmFlags::kTailZAReady>();

        WaitCubeV<Sum128EmFlags::kTailDsReady>();
        if (isLast) {
            UpdateStateAndMaybePack<false, kWidth>(
                Sum128EmUbMap::kSUb, Sum128EmUbMap::kDsUb, Sum128EmL1Map::kSL1, Sum128EmUbMap::kD0Ub, lane);
        } else {
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            UpdateStateAndMaybePack<true, kWidth>(
                Sum128EmUbMap::kSUb, Sum128EmUbMap::kDsUb, Sum128EmL1Map::kSL1, Sum128EmUbMap::kD0Ub, lane);
            SendCubeMte3<Sum128EmFlags::kTailSReady>();
        }
    }

    if (saveStateForNext && !spilledInLoop) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(saGm, UbT<float>(Sum128EmUbMap::kSUb, Sum128EmUbMap::kLaneElems), Sum128EmUbMap::kLaneElems);
    }
    if (exportOut != nullptr) {
        ExportSummaryNzToNd<BypassExportL2>(Sum128EmUbMap::kSUb, Sum128EmUbMap::kDsUb, exportOut, lane);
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
// ============================================================================
template <bool BypassDstL2 = false>
__aicore__ inline __attribute__((always_inline)) void ComposeAffineSummaryV2(
    GM_ADDR earlier, GM_ADDR later, GM_ADDR dst, [[maybe_unused]] uint32_t lane)
{
    constexpr uint32_t kRowsPerLane = kDim / 2U;
    constexpr uint16_t kInFlag   = 0U;
    constexpr uint16_t kOutFlag  = 1U;
    constexpr uint16_t kDoneFlag = 2U;

#if defined(__DAV_C310_CUBE__)
    using namespace AscendC;
    using namespace DetailSum128Em;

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
    using namespace DetailSum128Em;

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
    using namespace DetailSum128Em;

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
    using namespace DetailSum128Em;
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
