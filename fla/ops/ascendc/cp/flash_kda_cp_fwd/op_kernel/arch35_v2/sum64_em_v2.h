// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Wave 69 P0 First Win: Same-Head E || M Column-Split Zero-Spill BlockSummary64 (Keys 12 / 15 / 18 / 21)
//   - Consumes existing unmerged 32-token KcpCache32 layout directly (0 Prep changes, 0 trainCache changes!)
//   - Splits [128, 256] FP32 affine summary S = [E | M] along N-columns into two independent
//     128x128 streams (Leading homogeneous M cols [128..255], Trailing affine E cols [0..127]):
//       * 100% UB-resident S = [E (32K) | M (32K)] FP32 NZ -> 0.00 GB L2 spill!
//       * Dedicated 2 x 16 KiB P1 ping-pong + 2 x 17 KiB Pair UB banks -> 214.0 / 248.0 KiB UB (+34 KiB headroom)
//       * Cube L1: 228.0 / 512.0 KiB, L0A: 34.0 / 64.0 KiB (all 5 slots disjoint), L0B: 64.0 KiB, L0C: 256.0 KiB (all 8 disjoint!)
//       * Strictly 8 Mode-4 Flags (F0..F7), Wave 59 Law #2 compliant:
//           Even {F0, F2, F4, F6}: ONLY AIV PIPE_MTE3 sets -> Cube PIPE_MTE1 waits
//           Odd  {F1, F3, F5, F7}: ONLY Cube PIPE_FIX sets -> AIV PIPE_V waits
//       * MIX COMDAT isolated: template <bool Cube> static __aicore__ __attribute__((noinline))
#pragma once

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)

#include <cstdint>
#include "kernel_operator.h"
#include "cache_3zone_v2.h"
#include "../arch35/prepare_cache.h"
#include "../forward_exchange.h"

namespace KcpV2 {

struct Sum64EmUbMap {
    static constexpr uint32_t kKiB              = 1024U;
    static constexpr uint32_t kLaneRows         = kDim / 2U;                         // 64
    static constexpr uint32_t kLaneElems        = kLaneRows * kWidth;                // 16,384 FP32 (64 KiB)
    static constexpr uint32_t kLaneHalfElems    = kLaneRows * kDim;                  //  8,192 FP32 (32 KiB)
    static constexpr uint32_t kWsHalfElems      = kHalfChunkRows * kDim;             //  2,048 FP32 ( 8 KiB)
    static constexpr uint32_t kWsHalfBytes      = kWsHalfElems * sizeof(float);      //  8 KiB
    static constexpr uint32_t kP1Elems          = kHalfChunkRows * kWidth;           //  4,096 FP32 (16 KiB)
    static constexpr uint32_t kP1Bytes          = kP1Elems * sizeof(float);          // 16 KiB

    // [0 .. 64K): Contiguous S = [E (32K) | M (32K)] FP32 NZ -- 100% UB resident!
    static constexpr uint32_t kSUb              = 0U;
    static constexpr uint32_t kEUb              = 0U;                                // [8, 64, 16] FP32 NZ (32 KiB)
    static constexpr uint32_t kMUb              = 32U * kKiB;                        // [8, 64, 16] FP32 NZ (32 KiB)

    // [64 .. 96K): kRecvE (WE_0 8K + WE_1 8K / dE 32K -> in-place E_BF16 16K)
    static constexpr uint32_t kRecvE            = 64U * kKiB;
    static constexpr uint32_t kWe0Ub            = 64U * kKiB;                        // [16, 128] FP32 (8 KiB)
    static constexpr uint32_t kWe1Ub            = 72U * kKiB;                        // [16, 128] FP32 (8 KiB)

    // [96 .. 128K): kRecvM (WM_0 8K + WM_1 8K / dM 32K -> in-place M_BF16 16K)
    static constexpr uint32_t kRecvM            = 96U * kKiB;
    static constexpr uint32_t kWm0Ub            = 96U * kKiB;                        // [16, 128] FP32 (8 KiB)
    static constexpr uint32_t kWm1Ub            = 104U * kKiB;                       // [16, 128] FP32 (8 KiB)

    // Tail aliases sharing [64..128K) when Pair loop is finished / skipped
    static constexpr uint32_t kDsUb             = 64U * kKiB;                        // [16, 64, 16] FP32 NZ (64 KiB)
    static constexpr uint32_t kWsTailUb         = 64U * kKiB;                        // [16, 256] FP32 (16 KiB)

    // [128 .. 146K): 2 x 9 KiB Ping-Pong [17, 128] BF16 NZ pack slots (4352 B <= 9 KiB; tail [17, 256] = 8704 B <= 18 KiB)
    static constexpr uint32_t kZPack0           = 128U * kKiB;
    static constexpr uint32_t kZPack1           = 137U * kKiB;
    static constexpr uint32_t kTailZPackUb      = 128U * kKiB;

    // [146 .. 148K): Decay scratch (2 KiB: ping-pong d_64[0..1] + dTile + d_0)
    static constexpr uint32_t kD64Ub0           = 146U * kKiB;                       // [128] FP32 (512 B, bank 0)
    static constexpr uint32_t kD64Ub1           = 146U * kKiB + 512U;                // [128] FP32 (512 B, bank 1)
    static constexpr uint32_t kDTileUb          = 147U * kKiB;                       // [128] FP32 (512 B, deinterleaved d_1)
    static constexpr uint32_t kD0Ub             = 147U * kKiB + 512U;                // [128] FP32 (512 B, tail)

    // [148 .. 182K): 2 x 17 KiB Double-Buffered Pair Banks
    static constexpr uint32_t kPairBankBaseUb   = 148U * kKiB;
    static constexpr uint32_t kPairBankStrideUb = 17U * kKiB;
    static constexpr uint32_t kPOffU0           = 0U;                                // [16, 128] BF16 ND (4 KiB)
    static constexpr uint32_t kPOffU1           = 4U * kKiB;                         // [16, 128] BF16 ND (4 KiB)
    static constexpr uint32_t kPOffW1           = 8U * kKiB;                         // [16, 128] BF16 ND (4 KiB)
    static constexpr uint32_t kPOffK0           = 12U * kKiB;                        // [32, 64]  BF16 NZ (4 KiB)
    static constexpr uint32_t kPOffD0           = 16U * kKiB;                        // [128]     FP32    (512 B)
    static constexpr uint32_t kPOffD1           = 16U * kKiB + 512U;                 // [128]     FP32    (512 B)

    // [182 .. 214K): Dedicated 2 x 16 KiB P1 Ping-Pong (zero alias with Pair Banks!)
    static constexpr uint32_t kP1BankBaseUb     = 182U * kKiB;
    static constexpr uint32_t kP1BankStrideUb   = 16U * kKiB;
    static constexpr uint32_t kEnd              = kP1BankBaseUb + 2U * kP1BankStrideUb; // 214.0 KiB!

    static_assert(kEUb == 0U && kMUb == 32U * kKiB);
    static_assert(kRecvE == 64U * kKiB && kRecvM == 96U * kKiB);
    static_assert(kWe1Ub + kWsHalfBytes <= kRecvM && kWm1Ub + kWsHalfBytes <= kZPack0);
    static_assert(kZPack0 + (kHalfChunkRows + 1U) * kDim * 2U <= kZPack1);
    static_assert(kZPack1 + (kHalfChunkRows + 1U) * kDim * 2U <= kD64Ub0);
    static_assert(kTailZPackUb + (kHalfChunkRows + 1U) * kWidth * 2U <= kD64Ub0);
    static_assert(kD0Ub + kDim * sizeof(float) == kPairBankBaseUb);
    static_assert(kPOffD1 + kDim * sizeof(float) == kPairBankStrideUb);
    static_assert(kPairBankBaseUb + 2U * kPairBankStrideUb == kP1BankBaseUb);
    static_assert(kEnd == 214U * 1024U && kEnd <= 248U * 1024U);
};

struct Sum64EmL1Map {
    static constexpr uint32_t kKiB        = 1024U;
    static constexpr uint32_t kChunkMatB  = kChunkRows * kDim * sizeof(bfloat16_t);  // 8 KiB
    static constexpr uint32_t kHalfSBytes = kDim * kDim * sizeof(bfloat16_t);        // 32 KiB

    static constexpr uint32_t kSL1         = 0U;                                     // 64 KiB ([128, 256] BF16 NZ: E | M)
    static constexpr uint32_t kEL1         = 0U;                                     // 32 KiB ([128, 128] BF16 NZ)
    static constexpr uint32_t kML1         = 32U * kKiB;                             // 32 KiB ([128, 128] BF16 NZ)
    static constexpr uint32_t kTailZL1     = 64U * kKiB;                             // 16 KiB tail alias (Z_E | Z_M)
    static constexpr uint32_t kZE0L1       = 64U * kKiB;                             //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kZM0L1       = 72U * kKiB;                             //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kZE1L1       = 80U * kKiB;                             //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kZM1L1       = 88U * kKiB;                             //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kM10L1       = 96U * kKiB;                             //  4 KiB ([32, 32] BF16 NZ = 2K, 4K aligned)
    static constexpr uint32_t kBlockBase   = 100U * kKiB;                            // 2 x 16 KiB = 32 KiB (W1p + K0p)
    static constexpr uint32_t kBlockStride = 16U * kKiB;
    static constexpr uint32_t kBlkOffW1p   = 0U;                                     //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kBlkOffK0p   = 8U * kKiB;                              //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kBankBase    = 132U * kKiB;                            // 2 x 48 KiB = 96 KiB (raw KcpCache32 pair)
    static constexpr uint32_t kBankStride  = 48U * kKiB;
    static constexpr uint32_t kOffW0       = 0U;                                     //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kOffU0       = 8U * kKiB;                              //  8 KiB ([32, 128] BF16 NZ; [W0|U0] contiguous 16K!)
    static constexpr uint32_t kOffK0       = 16U * kKiB;                             //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kOffW1       = 24U * kKiB;                             //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kOffK1       = 32U * kKiB;                             //  8 KiB ([32, 128] BF16 NZ)
    static constexpr uint32_t kEnd         = kBankBase + 2U * kBankStride;           // 228.0 KiB / 512 KiB!

    static_assert(kML1 + kHalfSBytes == kZE0L1);
    static_assert(kZM1L1 + kChunkMatB == kM10L1);
    static_assert(kM10L1 + 4U * kKiB == kBlockBase);
    static_assert(kBlockBase + 2U * kBlockStride == kBankBase);
    static_assert(kOffK1 + kChunkMatB <= kBankStride);
    static_assert(kEnd == 228U * 1024U && kEnd <= 512U * 1024U);
};

// Strictly 8 Hardware Mode-4 Flags (F0..F7), Wave 59 Law #2 compliant:
//   Even {0, 2, 4, 6}: AIV PIPE_MTE3 -> Cube PIPE_MTE1
//   Odd  {1, 3, 5, 7}: Cube PIPE_FIX -> AIV PIPE_V
struct Sum64EmFlags {
    static constexpr uint16_t kMReady     = 0U; // AIV -> Cube: M in L1 (Beat 0)
    static constexpr uint16_t kZm0Ready   = 0U; // AIV -> Cube: K0p + ZM0 in L1 (Beat 3)
    static constexpr uint16_t kBlockReady = 2U; // AIV -> Cube: W1p in L1 (Beat 2)
    static constexpr uint16_t kZm1Ready   = 2U; // AIV -> Cube: ZM1 in L1 (Beat 4)
    static constexpr uint16_t kEReady     = 4U; // AIV -> Cube: E in L1 (Beat 1)
    static constexpr uint16_t kZe0Ready   = 4U; // AIV -> Cube: ZE0 in L1 (Beat 3)
    static constexpr uint16_t kZe1Ready   = 6U; // AIV -> Cube: ZE1 in L1 (Beat 4)

    static constexpr uint16_t kMergeReady = 1U; // Cube -> AIV: P1 in UB (Beat 0)
    static constexpr uint16_t kWm1Ready   = 1U; // Cube -> AIV: WM1 in UB (Beat 2)
    static constexpr uint16_t kWm0Ready   = 3U; // Cube -> AIV: WM0 in UB (Beat 0)
    static constexpr uint16_t kDmReady    = 3U; // Cube -> AIV: dM in UB (Beat 4)
    static constexpr uint16_t kWe0Ready   = 5U; // Cube -> AIV: WE0 in UB (Beat 1)
    static constexpr uint16_t kDeReady    = 5U; // Cube -> AIV: dE in UB (Beat 4)
    static constexpr uint16_t kWe1Ready   = 7U; // Cube -> AIV: WE1 in UB (Beat 2)

    // Odd-chunk tail reuse (after all pairs drain)
    static constexpr uint16_t kTailSReady  = 0U;
    static constexpr uint16_t kTailZReady  = 2U;
    static constexpr uint16_t kTailWsReady = 3U;
    static constexpr uint16_t kTailDsReady = 5U;
};

namespace DetailSum64Em {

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

__aicore__ inline __attribute__((always_inline)) void InitCubeSpr()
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

__aicore__ inline __attribute__((always_inline)) void PrefetchPairL1(
    GM_ADDR cacheBase, uint32_t slotHead, uint32_t maxChunks, uint32_t chunk0, uint32_t bank)
{
    using namespace AscendC;
    const uint32_t base = Sum64EmL1Map::kBankBase + bank * Sum64EmL1Map::kBankStride;
    GM_ADDR c0 = KcpCache32::ChunkBase(cacheBase, slotHead, maxChunks, chunk0);
    GM_ADDR c1 = KcpCache32::ChunkBase(cacheBase, slotHead, maxChunks, chunk0 + 1U);

    GlobalTensor<bfloat16_t> w0Gm, u0Gm, k0Gm, w1Gm, k1Gm;
    w0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c0 + KcpCache32::kOffW));
    u0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c0 + KcpCache32::kOffU));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c0 + KcpCache32::kOffKbar));
    w1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c1 + KcpCache32::kOffW));
    k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c1 + KcpCache32::kOffKbar));

    const Nd2NzParams nd32{1, static_cast<uint16_t>(kChunkRows), static_cast<uint16_t>(kDim), 0,
                           static_cast<uint16_t>(kDim), static_cast<uint16_t>(kChunkRows), 1, 0};
    DataCopy(L1<bfloat16_t>(base + Sum64EmL1Map::kOffW0), w0Gm, nd32);
    DataCopy(L1<bfloat16_t>(base + Sum64EmL1Map::kOffU0), u0Gm, nd32);
    DataCopy(L1<bfloat16_t>(base + Sum64EmL1Map::kOffK0), k0Gm, kChunkRows * kDim);
    DataCopy(L1<bfloat16_t>(base + Sum64EmL1Map::kOffW1), w1Gm, nd32);
    DataCopy(L1<bfloat16_t>(base + Sum64EmL1Map::kOffK1), k1Gm, kChunkRows * kDim);
}

__aicore__ inline __attribute__((always_inline)) void PrefetchOddChunkL1(
    GM_ADDR cacheBase, uint32_t slotHead, uint32_t maxChunks, uint32_t chunk)
{
    using namespace AscendC;
    const uint32_t base = Sum64EmL1Map::kBankBase;
    GM_ADDR c = KcpCache32::ChunkBase(cacheBase, slotHead, maxChunks, chunk);
    GlobalTensor<bfloat16_t> wGm, kGm;
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c + KcpCache32::kOffW));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c + KcpCache32::kOffKbar));
    const Nd2NzParams nd32{1, static_cast<uint16_t>(kChunkRows), static_cast<uint16_t>(kDim), 0,
                           static_cast<uint16_t>(kDim), static_cast<uint16_t>(kChunkRows), 1, 0};
    DataCopy(L1<bfloat16_t>(base + Sum64EmL1Map::kOffW0), wGm, nd32);
    DataCopy(L1<bfloat16_t>(base + Sum64EmL1Map::kOffK0), kGm, kChunkRows * kDim);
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
    return reinterpret_cast<__ubuf__ T*>(UbT<uint8_t>(off, 248U * 1024U - off).GetPhyAddr());
}
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<bfloat16_t> L1Bf16(uint32_t off)
{
    return AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A1, off, (512U * 1024U - off) / sizeof(bfloat16_t));
}

template <uint16_t FlagId>
__aicore__ inline __attribute__((always_inline)) void WaitCubeV()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_V>(FlagId);
}
template <uint16_t FlagId>
__aicore__ inline __attribute__((always_inline)) void SendCubeMte3()
{
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(FlagId);
}

__aicore__ inline __attribute__((always_inline)) void PrefetchPairUb(
    GM_ADDR cacheBase, uint32_t slotHead, uint32_t maxChunks, uint32_t chunk0, uint32_t bank, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t pBase = Sum64EmUbMap::kPairBankBaseUb + bank * Sum64EmUbMap::kPairBankStrideUb;
    GM_ADDR c0 = KcpCache32::ChunkBase(cacheBase, slotHead, maxChunks, chunk0);
    GM_ADDR c1 = KcpCache32::ChunkBase(cacheBase, slotHead, maxChunks, chunk0 + 1U);

    GlobalTensor<bfloat16_t> u0Gm, u1Gm, w1Gm, k0Gm;
    GlobalTensor<float> d0Gm, d1Gm;
    u0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c0 + KcpCache32::kOffU));
    u1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c1 + KcpCache32::kOffU));
    w1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c1 + KcpCache32::kOffW));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c0 + KcpCache32::kOffKbar));
    d0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c0 + KcpCache32::kOffDecay));
    d1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c1 + KcpCache32::kOffDecay));

    const uint32_t rowOff = lane * kHalfChunkRows * kDim;
    const uint32_t kLaneEl = lane * kChunkRows * Sum64EmUbMap::kLaneRows;
    DataCopy(UbT<bfloat16_t>(pBase + Sum64EmUbMap::kPOffU0, kHalfChunkRows * kDim), u0Gm[rowOff], kHalfChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(pBase + Sum64EmUbMap::kPOffU1, kHalfChunkRows * kDim), u1Gm[rowOff], kHalfChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(pBase + Sum64EmUbMap::kPOffW1, kHalfChunkRows * kDim), w1Gm[rowOff], kHalfChunkRows * kDim);
    DataCopy(UbT<bfloat16_t>(pBase + Sum64EmUbMap::kPOffK0, kChunkRows * Sum64EmUbMap::kLaneRows),
             k0Gm[kLaneEl], kChunkRows * Sum64EmUbMap::kLaneRows);
    DataCopy(UbT<float>(pBase + Sum64EmUbMap::kPOffD0, kDim), d0Gm, kDim);
    DataCopy(UbT<float>(pBase + Sum64EmUbMap::kPOffD1, kDim), d1Gm, kDim);
}

__aicore__ inline __attribute__((always_inline)) void PrefetchOddChunkUb(
    GM_ADDR cacheBase, uint32_t slotHead, uint32_t maxChunks, uint32_t chunk, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t pBase = Sum64EmUbMap::kPairBankBaseUb;
    GM_ADDR c = KcpCache32::ChunkBase(cacheBase, slotHead, maxChunks, chunk);
    GlobalTensor<bfloat16_t> uGm;
    GlobalTensor<float> dGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c + KcpCache32::kOffU));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c + KcpCache32::kOffDecay));
    DataCopy(UbT<bfloat16_t>(pBase + Sum64EmUbMap::kPOffU0, kHalfChunkRows * kDim),
             uGm[lane * kHalfChunkRows * kDim], kHalfChunkRows * kDim);
    DataCopy(UbT<float>(Sum64EmUbMap::kD0Ub, kDim), dGm, kDim);
}

template <uint32_t Width>
__aicore__ inline __attribute__((always_inline)) void PackStateNzToL1(
    uint32_t srcUbOff, uint32_t dstPackUbOff, uint32_t dstL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint32_t kLaneRows = Sum64EmUbMap::kLaneRows;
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

    auto sL1 = L1Bf16(dstL1Off);
    const DataCopyParams write{static_cast<uint16_t>(Width / stripe), static_cast<uint16_t>(kLaneRows),
                               0U, static_cast<uint16_t>(kLaneRows)};
    DataCopy(sL1[lane * kLaneRows * stripe], UbT<bfloat16_t>(dstPackUbOff, kLaneRows * Width), write);
}

__aicore__ inline __attribute__((always_inline)) void InitStateNz(uint32_t lane)
{
    using namespace AscendC;
    constexpr uint32_t kLaneRows = Sum64EmUbMap::kLaneRows;
    auto s = UbT<float>(Sum64EmUbMap::kSUb, Sum64EmUbMap::kLaneElems);
    Duplicate(s, 0.0f, Sum64EmUbMap::kLaneElems);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t r = 0U; r < kLaneRows; ++r) {
        const uint32_t col = lane * kLaneRows + r;
        const uint32_t st  = (kDim + col) / 16U;
        const uint32_t c   = col & 15U;
        s.SetValue(st * (kLaneRows * 16U) + r * 16U + c, 1.0f);
    }
    PipeBarrier<PIPE_ALL>();
}

// Merge W1p = W1 * d0 - P1[:, 0:128], compute d64 = d0 * d1, deinterleave d1 -> kDTileUb, publish W1p -> L1
__aicore__ inline __attribute__((always_inline)) void MergeW1AndPublish(
    uint32_t bank, uint32_t pBase, uint32_t p1Off, uint32_t d64DstOff, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;

    auto* w1Ub    = UbPtr<bfloat16_t>(pBase + Sum64EmUbMap::kPOffW1);
    auto* p1Ub    = UbPtr<float>(p1Off);
    auto* wPackUb = UbPtr<bfloat16_t>(Sum64EmUbMap::kZPack0);
    auto* d0Ub    = UbPtr<float>(pBase + Sum64EmUbMap::kPOffD0);
    auto* d1Ub    = UbPtr<float>(pBase + Sum64EmUbMap::kPOffD1);
    auto* d64Ub   = UbPtr<float>(d64DstOff);
    auto* dTileUb = UbPtr<float>(Sum64EmUbMap::kDTileUb);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> d0Even, d0Odd, d1Even, d1Odd, d64Even, d64Odd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(d0Even, d0Odd, d0Ub);
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(d1Even, d1Odd, d1Ub);
        Mul(d64Even, d0Even, d1Even, fp32);
        Mul(d64Odd, d0Odd, d1Odd, fp32);
        DataCopy<float, StoreDist::DIST_INTLV_B32>(d64Ub, d64Even, d64Odd, fp32);
        DataCopy(dTileUb, d1Even, fp32);
        DataCopy(dTileUb + 64U, d1Odd, fp32);

        for (uint16_t row = 0U; row < static_cast<uint16_t>(kHalfChunkRows); ++row) {
            RegTensor<bfloat16_t> wVec, lo, hi;
            RegTensor<float> wEven, wOdd, pEven, pOdd;
            DataCopy(wVec, w1Ub + row * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(wEven, wVec, bf16);
            Cast<float, bfloat16_t, kBf2fOne>(wOdd, wVec, bf16);
            Mul(wEven, wEven, d0Even, fp32);
            Mul(wOdd, wOdd, d0Odd, fp32);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, p1Ub + row * kWidth);
            Sub(wEven, wEven, pEven, fp32);
            Sub(wOdd, wOdd, pOdd, fp32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, wEven, fp32);
            Cast<bfloat16_t, float, kF2bfOne>(hi, wOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                wPackUb + row * stripe, lo, kHalfChunkRows + 1U, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    const uint32_t blkBase = Sum64EmL1Map::kBlockBase + bank * Sum64EmL1Map::kBlockStride;
    const DataCopyParams pack16{kDim / stripe, static_cast<uint16_t>(kHalfChunkRows), 1U,
                                static_cast<uint16_t>(kChunkRows - kHalfChunkRows)};
    auto w1pL1 = L1Bf16(blkBase + Sum64EmL1Map::kBlkOffW1p);
    DataCopy(w1pL1[(lane * kHalfChunkRows) * stripe],
             UbT<bfloat16_t>(Sum64EmUbMap::kZPack0, (kHalfChunkRows + 1U) * kDim), pack16);
}

// Scale K0p = K0 * d1 -> kBlockBank[bank].K0p (1 contiguous 4 KiB burst per lane, guaranteed ahead of kZm0Ready!)
__aicore__ inline __attribute__((always_inline)) void MergeK0AndPublish(
    uint32_t bank, uint32_t pBase, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;

    auto* k0Ub    = UbPtr<bfloat16_t>(pBase + Sum64EmUbMap::kPOffK0);
    auto* dTileUb = UbPtr<float>(Sum64EmUbMap::kDTileUb);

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
                RegTensor<bfloat16_t> x, lo, hi;
                RegTensor<float> even, odd;
                DataCopy(x, k0Ub + off);
                Cast<float, bfloat16_t, kBf2fZero>(even, x, bf16);
                Cast<float, bfloat16_t, kBf2fOne>(odd, x, bf16);
                Mul(even, even, scEven, fp32);
                Mul(odd, odd, scOdd, fp32);
                Cast<bfloat16_t, float, kF2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, kF2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy(k0Ub + off, lo, bf16);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    const uint32_t blkBase = Sum64EmL1Map::kBlockBase + bank * Sum64EmL1Map::kBlockStride;
    auto k0pL1 = L1Bf16(blkBase + Sum64EmL1Map::kBlkOffK0p);
    DataCopy(k0pL1[lane * 4U * kChunkRows * stripe],
             UbT<bfloat16_t>(pBase + Sum64EmUbMap::kPOffK0, kChunkRows * Sum64EmUbMap::kLaneRows),
             4U * kChunkRows * stripe);
}

// Compute Z_E0 = U0 - WE0 (IsE=true) or Z_M = -WM (IsE=false) -> [32, 128] BF16 NZ
template <bool IsE>
__aicore__ inline __attribute__((always_inline)) void ComputeZ128AndPublish(
    uint32_t wsOff, uint32_t uOff, uint32_t zPackOff, uint32_t zDstL1, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;

    auto* wsUb  = UbPtr<float>(wsOff);
    auto* uUb   = UbPtr<bfloat16_t>(uOff);
    auto* dstUb = UbPtr<bfloat16_t>(zPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> zero;
        if constexpr (!IsE) {
            Duplicate(zero, 0.0f);
        }
        for (uint16_t row = 0U; row < static_cast<uint16_t>(kHalfChunkRows); ++row) {
            RegTensor<float> wsEven, wsOdd;
            RegTensor<bfloat16_t> lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * kDim);
            if constexpr (IsE) {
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
                dstUb + row * stripe, lo, kHalfChunkRows + 1U, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    auto zL1 = L1Bf16(zDstL1);
    const DataCopyParams write{kDim / stripe, static_cast<uint16_t>(kHalfChunkRows), 1U,
                               static_cast<uint16_t>(kChunkRows - kHalfChunkRows)};
    DataCopy(zL1[(lane * kHalfChunkRows) * stripe],
             UbT<bfloat16_t>(zPackOff, (kHalfChunkRows + 1U) * kDim), write);
}

// Fused Z_E1 = (U1 - P1[:, 128:256]) - WE1 -> [32, 128] BF16 NZ (eliminates MergeU1 loop!)
__aicore__ inline __attribute__((always_inline)) void ComputeZE1FusedAndPublish(
    uint32_t wsOff, uint32_t uOff, uint32_t p1Off, uint32_t zPackOff, uint32_t zDstL1, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;

    auto* wsUb  = UbPtr<float>(wsOff);
    auto* uUb   = UbPtr<bfloat16_t>(uOff);
    auto* p1Ub  = UbPtr<float>(p1Off);
    auto* dstUb = UbPtr<bfloat16_t>(zPackOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0U; row < static_cast<uint16_t>(kHalfChunkRows); ++row) {
            RegTensor<bfloat16_t> uVec, lo, hi;
            RegTensor<float> uEven, uOdd, pEven, pOdd, wsEven, wsOdd;
            DataCopy(uVec, uUb + row * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, kBf2fOne>(uOdd, uVec, bf16);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, p1Ub + row * kWidth + kDim);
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
                dstUb + row * stripe, lo, kHalfChunkRows + 1U, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    auto zL1 = L1Bf16(zDstL1);
    const DataCopyParams write{kDim / stripe, static_cast<uint16_t>(kHalfChunkRows), 1U,
                               static_cast<uint16_t>(kChunkRows - kHalfChunkRows)};
    DataCopy(zL1[(lane * kHalfChunkRows) * stripe],
             UbT<bfloat16_t>(zPackOff, (kHalfChunkRows + 1U) * kDim), write);
}

// Tail odd-chunk Z256 = [U - WS_E | -WS_M] -> [32, 256] BF16 NZ
__aicore__ inline __attribute__((always_inline)) void ComputeZ256TailAndPublish(
    uint32_t wsOff, uint32_t uOff, uint32_t zPackOff, uint32_t zDstL1, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint16_t nRows     = static_cast<uint16_t>(kHalfChunkRows);
    constexpr uint16_t padRows   = nRows + 1U;
    constexpr uint32_t bf16PerReg = 128U;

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
                RegTensor<bfloat16_t> uVec, lo, hi;
                RegTensor<float> uEven, uOdd, wsEven, wsOdd;
                DataCopy(uVec, uUb + row * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(uEven, uVec, bf16);
                Cast<float, bfloat16_t, kBf2fOne>(uOdd, uVec, bf16);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * kWidth);
                Sub(uEven, uEven, wsEven, fp32);
                Sub(uOdd, uOdd, wsOdd, fp32);
                Cast<bfloat16_t, float, kF2bfZero>(lo, uEven, fp32);
                Cast<bfloat16_t, float, kF2bfOne>(hi, uOdd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    dstUb + row * stripe, lo, padRows, bf16);
            }
            {
                RegTensor<bfloat16_t> lo, hi;
                RegTensor<float> wsEven, wsOdd;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * kWidth + kDim);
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
    const DataCopyParams write{kWidth / stripe, nRows, 1U, static_cast<uint16_t>(kChunkRows - nRows)};
    DataCopy(zL1[(lane * nRows) * stripe], UbT<bfloat16_t>(zPackOff, static_cast<uint32_t>(padRows) * kWidth), write);
}

template <bool PublishNext, uint32_t Width>
__aicore__ inline __attribute__((always_inline)) void UpdateStateAndMaybePack(
    uint32_t sUbOff, uint32_t dsUbOff, uint32_t dstL1Off, uint32_t dUbOff, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe    = 16U;
    constexpr uint32_t kLaneRows = Sum64EmUbMap::kLaneRows;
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
#define KCP_SUM64EM_STEP(OFF_ADD, GREG)                                                             \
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
            KCP_SUM64EM_STEP(0U,   g0);
            KCP_SUM64EM_STEP(128U, g1);
            KCP_SUM64EM_STEP(256U, g2);
            KCP_SUM64EM_STEP(384U, g3);
            KCP_SUM64EM_STEP(512U, g4);
            KCP_SUM64EM_STEP(640U, g5);
            KCP_SUM64EM_STEP(768U, g6);
            KCP_SUM64EM_STEP(896U, g7);
#undef KCP_SUM64EM_STEP
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto sL1 = L1Bf16(dstL1Off);
        const DataCopyParams write{static_cast<uint16_t>(Width / stripe), static_cast<uint16_t>(kLaneRows),
                                   0U, static_cast<uint16_t>(kLaneRows)};
        DataCopy(sL1[lane * kLaneRows * stripe], UbT<bfloat16_t>(dsUbOff, kLaneRows * Width), write);
    }
}

__aicore__ inline __attribute__((always_inline)) void ExportSummaryNzToNd(
    uint32_t srcNzOff, uint32_t tmpNdOff, GM_ADDR dstGmAddr, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint32_t kLaneRows = Sum64EmUbMap::kLaneRows;
    auto* src = UbPtr<float>(srcNzOff);
    auto* dst = UbPtr<float>(tmpNdOff);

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
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstGmAddr) + lane * Sum64EmUbMap::kLaneElems);
    DataCopy(outGm, UbT<float>(tmpNdOff, Sum64EmUbMap::kLaneElems), Sum64EmUbMap::kLaneElems);
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
}
#endif // __DAV_C310_VEC__

} // namespace DetailSum64Em

// ============================================================================
// MIX-COMDAT-Isolated Entry Point: V2Sum64EmStage<Cube>
//   Drop-in replacement for KcpBlockSummary64::Run<Cube> (Keys 12 / 15 / 18 / 21)
// ============================================================================
template <bool Cube>
static __aicore__ __attribute__((noinline)) void V2Sum64EmStage(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, GM_ADDR output,
    uint32_t worker, uint32_t lane, uint32_t headBegin = 0U, uint32_t headEnd = 0U)
{
#if defined(__DAV_C310_CUBE__)
    static_assert(Cube, "V2Sum64EmStage Cube template param must be true on AIC");
#else
    static_assert(!Cube, "V2Sum64EmStage Cube template param must be false on AIV");
#endif
    if (worker >= p.workers) {
        return;
    }
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = static_cast<uint32_t>(bounds[1] - bounds[0]);
    const uint32_t chunks = (length + kChunkRows - 1U) / kChunkRows;
    if (chunks == 0U) {
        return;
    }
    const uint32_t fullPairs   = chunks / 2U;
    const uint32_t hasOddChunk = chunks & 1U;
    const uint32_t end         = (headEnd != 0U) ? headEnd : p.heads;

#if defined(__DAV_C310_CUBE__)
    (void)output;
    (void)lane;
    using namespace AscendC;
    using namespace DetailSum64Em;
    InitCubeSpr();

    // Disjoint 5-slot L0A (34 KiB / 64 KiB)
    const auto w0L0a   = L0a<bfloat16_t>(0U);              //  8 KiB ([32, 128]) / W1 raw
    const auto w1pL0a  = L0a<bfloat16_t>(8U * 1024U);      //  8 KiB ([32, 128])
    const auto k0pL0a  = L0a<bfloat16_t>(16U * 1024U);     //  8 KiB ([128, 32])
    const auto k1L0a   = L0a<bfloat16_t>(24U * 1024U);     //  8 KiB ([128, 32])
    const auto m10L0a  = L0a<bfloat16_t>(32U * 1024U);     //  2 KiB ([32, 32])

    // Disjoint 2-slot L0B (64 KiB / 64 KiB; Beat 3/4 Z0 & Z1 use disjoint 8K halves!)
    const auto loL0b   = L0b<bfloat16_t>(0U);              // 32 KiB (M / K0^T / ZM0)
    const auto zm1L0b  = L0b<bfloat16_t>(8U * 1024U);      //  8 KiB (ZM1, disjoint from ZM0!)
    const auto hiL0b   = L0b<bfloat16_t>(32U * 1024U);     // 32 KiB (E / [W0|U0] / ZE0)
    const auto ze1L0b  = L0b<bfloat16_t>(40U * 1024U);     //  8 KiB (ZE1, disjoint from ZE0!)

    // Disjoint 8-slot L0C (256 KiB / 256 KiB -- ZERO L0C aliasing!)
    const auto m10L0c  = L0c<float>(0U);                   //   4 KiB ([32, 32])
    const auto p1L0c   = L0c<float>(16U * 1024U);          //  32 KiB ([32, 256])
    const auto wm0L0c  = L0c<float>(48U * 1024U);          //  16 KiB ([32, 128])
    const auto we0L0c  = L0c<float>(64U * 1024U);          //  16 KiB ([32, 128])
    const auto wm1L0c  = L0c<float>(80U * 1024U);          //  16 KiB ([32, 128])
    const auto we1L0c  = L0c<float>(96U * 1024U);          //  16 KiB ([32, 128])
    const auto dmL0c   = L0c<float>(128U * 1024U);         //  64 KiB ([128, 128])
    const auto deL0c   = L0c<float>(192U * 1024U);         //  64 KiB ([128, 128])
    // Tail aliases
    const auto tailWsL0c = L0c<float>(16U * 1024U);        //  32 KiB ([32, 256])
    const auto tailDsL0c = L0c<float>(128U * 1024U);       // 128 KiB ([128, 256])

    const auto sL1     = L1<bfloat16_t>(Sum64EmL1Map::kSL1);
    const auto eL1     = L1<bfloat16_t>(Sum64EmL1Map::kEL1);
    const auto mL1     = L1<bfloat16_t>(Sum64EmL1Map::kML1);
    const auto zE0L1   = L1<bfloat16_t>(Sum64EmL1Map::kZE0L1);
    const auto zM0L1   = L1<bfloat16_t>(Sum64EmL1Map::kZM0L1);
    const auto zE1L1   = L1<bfloat16_t>(Sum64EmL1Map::kZE1L1);
    const auto zM1L1   = L1<bfloat16_t>(Sum64EmL1Map::kZM1L1);
    const auto m10L1   = L1<bfloat16_t>(Sum64EmL1Map::kM10L1);
    const auto tailZL1 = L1<bfloat16_t>(Sum64EmL1Map::kTailZL1);

    DataCopyCO12DstParams fixM10;
    fixM10.nSize = kChunkRows; fixM10.mSize = kChunkRows;
    fixM10.dstStride = kChunkRows; fixM10.srcStride = kChunkRows;
    fixM10.quantPre = QuantMode_t::F322BF16; fixM10.nz2ndEn = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixP1;
    fixP1.nSize = kWidth; fixP1.mSize = kChunkRows;
    fixP1.srcStride = kChunkRows; fixP1.dstStride = kWidth;
    fixP1.params.ndNum = 1; fixP1.dualDstCtl = 1; fixP1.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixW32;
    fixW32.nSize = kDim; fixW32.mSize = kChunkRows;
    fixW32.srcStride = kChunkRows; fixW32.dstStride = kDim;
    fixW32.params.ndNum = 1; fixW32.dualDstCtl = 1; fixW32.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDsFull, fixDsHalf;
    fixDsFull.nSize = kWidth; fixDsFull.mSize = kDim;
    fixDsFull.srcStride = kDim; fixDsFull.dstStride = kDim << 3;
    fixDsFull.quantPre = QuantMode_t::NoQuant; fixDsFull.dualDstCtl = 1; fixDsFull.subBlockId = false;

    fixDsHalf = fixDsFull;
    fixDsHalf.nSize = kDim;

    MmadParams mmM10{kChunkRows, kChunkRows, kDim, 0, false, true}; mmM10.disableGemv = true;
    MmadParams mmP1{kChunkRows, kWidth, kChunkRows, 0, false, true}; mmP1.disableGemv = true;
    MmadParams mmW32{kChunkRows, kDim, kDim, 0, false, true}; mmW32.disableGemv = true;
    MmadParams mmHalfInit{kDim, kDim, kChunkRows, 0, false, true}; mmHalfInit.disableGemv = true;
    MmadParams mmHalfAcc{kDim, kDim, kChunkRows, 0, false, false}; mmHalfAcc.disableGemv = true;
    MmadParams mmTailWs{kChunkRows, kWidth, kDim, 0, false, true}; mmTailWs.disableGemv = true;
    MmadParams mmTailDs{kDim, kWidth, kChunkRows, 0, false, true}; mmTailDs.disableGemv = true;

    #pragma nounroll
    for (uint32_t head = headBegin + worker; head < end; head += p.workers) {
        const uint32_t slotHead = KcpCache32::CacheHeadSlot(head, p.CacheHeads());

        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::M_MTE1>(0); // loL0b
        SetFlag<HardEvent::M_MTE1>(1); // hiL0b
        SetFlag<HardEvent::M_MTE1>(2); // w0L0a / w1pL0a
        SetFlag<HardEvent::M_MTE1>(3); // k0pL0a / k1L0a
        SetFlag<HardEvent::FIX_M>(0);  // m10L0c
        SetFlag<HardEvent::FIX_M>(1);  // p1L0c
        SetFlag<HardEvent::FIX_M>(2);  // wm0L0c / we0L0c
        SetFlag<HardEvent::FIX_M>(3);  // wm1L0c / we1L0c
        SetFlag<HardEvent::FIX_M>(4);  // dmL0c
        SetFlag<HardEvent::FIX_M>(5);  // deL0c

        if (fullPairs > 0U) {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchPairL1(cacheBase, slotHead, p.prepareCacheChunks, 0U, 0U);
            SetFlag<HardEvent::MTE2_MTE1>(0);
        }

        #pragma nounroll
        for (uint32_t pr = 0U; pr < fullPairs; ++pr) {
            const uint32_t b       = pr & 1U;
            const uint32_t nb      = 1U - b;
            const uint32_t rawBase = Sum64EmL1Map::kBankBase + b * Sum64EmL1Map::kBankStride;
            const uint32_t blkBase = Sum64EmL1Map::kBlockBase + b * Sum64EmL1Map::kBlockStride;
            const uint32_t p1Off   = Sum64EmUbMap::kP1BankBaseUb + b * Sum64EmUbMap::kP1BankStrideUb;

            // ================================================================
            // BEAT 0: M10 + P1 (-> F1), Preload W0 & K1 + Launch Prefetch(pr+1), WM0 (wait F0 -> F3)
            // ================================================================
            WaitFlag<HardEvent::MTE2_MTE1>(b);
            WaitFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_MTE1>(2);
            PipeBarrier<PIPE_MTE1>();
            LoadData(w0L0a, L1<bfloat16_t>(rawBase + Sum64EmL1Map::kOffW1), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
            LoadData(loL0b, L1<bfloat16_t>(rawBase + Sum64EmL1Map::kOffK0), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(0);
            Mmad(m10L0c, w0L0a, loL0b, mmM10);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_MTE1>(2);
            SetFlag<HardEvent::M_FIX>(0);

            WaitFlag<HardEvent::M_FIX>(0);
            DataCopy(m10L1, m10L0c, fixM10);
            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_MTE1>(0);

            WaitFlag<HardEvent::FIX_MTE1>(0);
            WaitFlag<HardEvent::M_MTE1>(1);
            WaitFlag<HardEvent::M_MTE1>(2);
            WaitFlag<HardEvent::M_MTE1>(3);
            PipeBarrier<PIPE_MTE1>();
            LoadData(m10L0a, m10L1, LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
            LoadData(hiL0b, L1<bfloat16_t>(rawBase + Sum64EmL1Map::kOffW0), LoadData2DParamsV2{0, 0, 2, 16, 2, 16, true, 0});
            // Preload W0 -> w0L0a and K1 -> k1L0a so rawBase is 100% free right in Beat 0!
            LoadData(w0L0a, L1<bfloat16_t>(rawBase + Sum64EmL1Map::kOffW0), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
            LoadData(k1L0a, L1<bfloat16_t>(rawBase + Sum64EmL1Map::kOffK1), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
            SetFlag<HardEvent::MTE1_MTE2>(b);
            SetFlag<HardEvent::MTE1_M>(0);

            if (pr + 1U < fullPairs) {
                WaitFlag<HardEvent::MTE1_MTE2>(nb);
                PrefetchPairL1(cacheBase, slotHead, p.prepareCacheChunks, (pr + 1U) * 2U, nb);
                SetFlag<HardEvent::MTE2_MTE1>(nb);
            }

            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            Mmad(p1L0c, m10L0a, hiL0b, mmP1);
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_FIX>(1);

            WaitFlag<HardEvent::M_FIX>(1);
            Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(p1Off, Sum64EmUbMap::kP1Elems), p1L0c, fixP1);
            SetFlag<HardEvent::FIX_M>(1);
            SendLanesFix<Sum64EmFlags::kMergeReady>();

            // WM0 = W0 @ M -> kWm0Ub (wait F0 -> F3)
            WaitLanesMte1<Sum64EmFlags::kMReady>();
            WaitFlag<HardEvent::M_MTE1>(0);
            PipeBarrier<PIPE_MTE1>();
            LoadData(loL0b, mL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(2);
            Mmad(wm0L0c, w0L0a, loL0b, mmW32);
            SetFlag<HardEvent::M_FIX>(2);

            WaitFlag<HardEvent::M_FIX>(2);
            Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum64EmUbMap::kWm0Ub, Sum64EmUbMap::kWsHalfElems), wm0L0c, fixW32);
            SendLanesFix<Sum64EmFlags::kWm0Ready>();

            // ================================================================
            // BEAT 1-2: WE0 (wait F4 -> F5), WM1 + WE1 (wait F2 -> F1 / F7)
            // ================================================================
            WaitLanesMte1<Sum64EmFlags::kEReady>();
            WaitFlag<HardEvent::M_MTE1>(1);
            PipeBarrier<PIPE_MTE1>();
            LoadData(hiL0b, eL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            Mmad(we0L0c, w0L0a, hiL0b, mmW32);
            SetFlag<HardEvent::M_FIX>(2);

            WaitFlag<HardEvent::M_FIX>(2);
            Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum64EmUbMap::kWe0Ub, Sum64EmUbMap::kWsHalfElems), we0L0c, fixW32);
            SetFlag<HardEvent::FIX_M>(2);
            SendLanesFix<Sum64EmFlags::kWe0Ready>();

            WaitLanesMte1<Sum64EmFlags::kBlockReady>();
            PipeBarrier<PIPE_MTE1>();
            LoadData(w1pL0a, L1<bfloat16_t>(blkBase + Sum64EmL1Map::kBlkOffW1p), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(3);
            Mmad(wm1L0c, w1pL0a, loL0b, mmW32);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(3);

            Mmad(we1L0c, w1pL0a, hiL0b, mmW32);
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_MTE1>(2);
            SetFlag<HardEvent::M_FIX>(4);

            WaitFlag<HardEvent::M_FIX>(3);
            Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum64EmUbMap::kWm1Ub, Sum64EmUbMap::kWsHalfElems), wm1L0c, fixW32);
            SendLanesFix<Sum64EmFlags::kWm1Ready>();

            WaitFlag<HardEvent::M_FIX>(4);
            Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum64EmUbMap::kWe1Ub, Sum64EmUbMap::kWsHalfElems), we1L0c, fixW32);
            SetFlag<HardEvent::FIX_M>(3);
            SendLanesFix<Sum64EmFlags::kWe1Ready>();

            // ================================================================
            // BEAT 3: dM0 (wait F0) + dE0 (wait F4) BACK-TO-BACK
            // ================================================================
            WaitLanesMte1<Sum64EmFlags::kZm0Ready>();
            WaitFlag<HardEvent::M_MTE1>(0);
            PipeBarrier<PIPE_MTE1>();
            LoadData(k0pL0a, L1<bfloat16_t>(blkBase + Sum64EmL1Map::kBlkOffK0p), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
            LoadData(loL0b, zM0L1, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(4);
            Mmad(dmL0c, k0pL0a, loL0b, mmHalfInit);

            WaitLanesMte1<Sum64EmFlags::kZe0Ready>();
            WaitFlag<HardEvent::M_MTE1>(1);
            PipeBarrier<PIPE_MTE1>();
            LoadData(hiL0b, zE0L1, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(5);
            Mmad(deL0c, k0pL0a, hiL0b, mmHalfInit);

            // ================================================================
            // BEAT 4: dM1 (wait F2 -> F3) + dE1 (wait F6 -> F5)
            // ================================================================
            WaitLanesMte1<Sum64EmFlags::kZm1Ready>();
            PipeBarrier<PIPE_MTE1>();
            LoadData(zm1L0b, zM1L1, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            PipeBarrier<PIPE_M>();
            Mmad(dmL0c, k1L0a, zm1L0b, mmHalfAcc);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(5);

            WaitFlag<HardEvent::M_FIX>(5);
            Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum64EmUbMap::kRecvM, Sum64EmUbMap::kLaneHalfElems), dmL0c, fixDsHalf);
            SetFlag<HardEvent::FIX_M>(4);
            SendLanesFix<Sum64EmFlags::kDmReady>();

            WaitLanesMte1<Sum64EmFlags::kZe1Ready>();
            PipeBarrier<PIPE_MTE1>();
            LoadData(ze1L0b, zE1L1, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            PipeBarrier<PIPE_M>();
            Mmad(deL0c, k1L0a, ze1L0b, mmHalfAcc);
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_MTE1>(3);
            SetFlag<HardEvent::M_FIX>(6);

            WaitFlag<HardEvent::M_FIX>(6);
            Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum64EmUbMap::kRecvE, Sum64EmUbMap::kLaneHalfElems), deL0c, fixDsHalf);
            SetFlag<HardEvent::FIX_M>(5);
            SendLanesFix<Sum64EmFlags::kDeReady>();
        }

        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::M_MTE1>(2);
        WaitFlag<HardEvent::M_MTE1>(3);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(2);
        WaitFlag<HardEvent::FIX_M>(3);
        WaitFlag<HardEvent::FIX_M>(4);
        WaitFlag<HardEvent::FIX_M>(5);
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(1);

        if (hasOddChunk != 0U) {
            const uint32_t base = Sum64EmL1Map::kBankBase;
            PrefetchOddChunkL1(cacheBase, slotHead, p.prepareCacheChunks, fullPairs * 2U);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE2_MTE1>(0);

            WaitLanesMte1<Sum64EmFlags::kTailSReady>();
            PipeBarrier<PIPE_MTE1>();
            LoadData(w0L0a, L1<bfloat16_t>(base + Sum64EmL1Map::kOffW0), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
            LoadData(loL0b, sL1, LoadData2DParamsV2{0, 0, 8, 16, 8, 16, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            Mmad(tailWsL0c, w0L0a, loL0b, mmTailWs);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);

            WaitFlag<HardEvent::M_FIX>(0);
            Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum64EmUbMap::kWsTailUb, Sum64EmUbMap::kP1Elems), tailWsL0c, fixP1);
            SendLanesFix<Sum64EmFlags::kTailWsReady>();

            WaitLanesMte1<Sum64EmFlags::kTailZReady>();
            WaitFlag<HardEvent::M_MTE1>(0);
            PipeBarrier<PIPE_MTE1>();
            LoadData(k0pL0a, L1<bfloat16_t>(base + Sum64EmL1Map::kOffK0), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
            LoadData(loL0b, tailZL1, LoadData2DParamsV2{0, 0, 2, 16, 2, 16, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            Mmad(tailDsL0c, k0pL0a, loL0b, mmTailDs);
            SetFlag<HardEvent::M_FIX>(1);

            WaitFlag<HardEvent::M_FIX>(1);
            Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum64EmUbMap::kDsUb, Sum64EmUbMap::kLaneElems), tailDsL0c, fixDsFull);
            SendLanesFix<Sum64EmFlags::kTailDsReady>();
        }
        PipeBarrier<PIPE_ALL>();
    }
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailSum64Em;

    #pragma nounroll
    for (uint32_t head = headBegin + worker; head < end; head += p.workers) {
        const uint32_t slotHead = KcpCache32::CacheHeadSlot(head, p.CacheHeads());
        GM_ADDR dstGm = output + static_cast<uint64_t>(head) * kSummaryBytes;

        InitStateNz(lane);

        if (fullPairs > 0U) {
            PackStateNzToL1<kDim>(Sum64EmUbMap::kMUb, Sum64EmUbMap::kRecvM, Sum64EmL1Map::kML1, lane);
            SendCubeMte3<Sum64EmFlags::kMReady>();
            PackStateNzToL1<kDim>(Sum64EmUbMap::kEUb, Sum64EmUbMap::kRecvE, Sum64EmL1Map::kEL1, lane);
            SendCubeMte3<Sum64EmFlags::kEReady>();
        } else if (hasOddChunk != 0U) {
            PackStateNzToL1<kWidth>(Sum64EmUbMap::kSUb, Sum64EmUbMap::kDsUb, Sum64EmL1Map::kSL1, lane);
            SendCubeMte3<Sum64EmFlags::kTailSReady>();
        }

        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);

        if (fullPairs > 0U) {
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            PrefetchPairUb(cacheBase, slotHead, p.prepareCacheChunks, 0U, 0U, lane);
            SetFlag<HardEvent::MTE2_V>(0);
        }

        #pragma nounroll
        for (uint32_t pr = 0U; pr < fullPairs; ++pr) {
            const uint32_t b           = pr & 1U;
            const uint32_t nb          = 1U - b;
            const bool hasNextPair     = (pr + 1U < fullPairs);
            const uint32_t pBase       = Sum64EmUbMap::kPairBankBaseUb + b * Sum64EmUbMap::kPairBankStrideUb;
            const uint32_t p1Off       = Sum64EmUbMap::kP1BankBaseUb + b * Sum64EmUbMap::kP1BankStrideUb;
            const uint32_t d64Cur      = Sum64EmUbMap::kD64Ub0 + b * 512U;
            const uint32_t d64Prev     = Sum64EmUbMap::kD64Ub0 + nb * 512U;

            // Overlap UpdateE(pr-1) with Cube Beat 0 (M10 + P1 + WM0) of pair pr!
            if (pr > 0U) {
                WaitCubeV<Sum64EmFlags::kDeReady>();
                UpdateStateAndMaybePack<true, kDim>(
                    Sum64EmUbMap::kEUb, Sum64EmUbMap::kRecvE, Sum64EmL1Map::kEL1, d64Prev, lane);
                SendCubeMte3<Sum64EmFlags::kEReady>();
            }

            WaitFlag<HardEvent::MTE2_V>(b);
            WaitCubeV<Sum64EmFlags::kMergeReady>();
            WaitFlag<HardEvent::MTE3_V>(0);
            MergeW1AndPublish(b, pBase, p1Off, d64Cur, lane);
            SetFlag<HardEvent::MTE3_V>(0);
            SendCubeMte3<Sum64EmFlags::kBlockReady>();

            MergeK0AndPublish(b, pBase, lane);
            SetFlag<HardEvent::MTE3_MTE2>(b);

            WaitCubeV<Sum64EmFlags::kWm0Ready>();
            WaitFlag<HardEvent::MTE3_V>(1);
            ComputeZ128AndPublish<false>(
                Sum64EmUbMap::kWm0Ub, 0U, Sum64EmUbMap::kZPack1, Sum64EmL1Map::kZM0L1, lane);
            SetFlag<HardEvent::MTE3_V>(1);
            SendCubeMte3<Sum64EmFlags::kZm0Ready>();

            WaitCubeV<Sum64EmFlags::kWe0Ready>();
            WaitFlag<HardEvent::MTE3_V>(0);
            ComputeZ128AndPublish<true>(
                Sum64EmUbMap::kWe0Ub, pBase + Sum64EmUbMap::kPOffU0, Sum64EmUbMap::kZPack0, Sum64EmL1Map::kZE0L1, lane);
            SetFlag<HardEvent::MTE3_V>(0);
            SendCubeMte3<Sum64EmFlags::kZe0Ready>();

            WaitCubeV<Sum64EmFlags::kWm1Ready>();
            WaitFlag<HardEvent::MTE3_V>(1);
            ComputeZ128AndPublish<false>(
                Sum64EmUbMap::kWm1Ub, 0U, Sum64EmUbMap::kZPack1, Sum64EmL1Map::kZM1L1, lane);
            SetFlag<HardEvent::MTE3_V>(1);
            SendCubeMte3<Sum64EmFlags::kZm1Ready>();

            WaitCubeV<Sum64EmFlags::kWe1Ready>();
            WaitFlag<HardEvent::MTE3_V>(0);
            ComputeZE1FusedAndPublish(
                Sum64EmUbMap::kWe1Ub, pBase + Sum64EmUbMap::kPOffU1, p1Off,
                Sum64EmUbMap::kZPack0, Sum64EmL1Map::kZE1L1, lane);
            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::V_MTE2>(b);
            SendCubeMte3<Sum64EmFlags::kZe1Ready>();

            if (hasNextPair) {
                WaitFlag<HardEvent::V_MTE2>(nb);
                WaitFlag<HardEvent::MTE3_MTE2>(nb);
                PrefetchPairUb(cacheBase, slotHead, p.prepareCacheChunks, (pr + 1U) * 2U, nb, lane);
                SetFlag<HardEvent::MTE2_V>(nb);
            }

            WaitCubeV<Sum64EmFlags::kDmReady>();
            if (hasNextPair) {
                UpdateStateAndMaybePack<true, kDim>(
                    Sum64EmUbMap::kMUb, Sum64EmUbMap::kRecvM, Sum64EmL1Map::kML1, d64Cur, lane);
                SendCubeMte3<Sum64EmFlags::kMReady>();
            } else if (hasOddChunk != 0U) {
                UpdateStateAndMaybePack<true, kDim>(
                    Sum64EmUbMap::kMUb, Sum64EmUbMap::kRecvM, Sum64EmL1Map::kML1, d64Cur, lane);
            } else {
                UpdateStateAndMaybePack<false, kDim>(
                    Sum64EmUbMap::kMUb, Sum64EmUbMap::kRecvM, Sum64EmL1Map::kML1, d64Cur, lane);
            }
        }

        if (fullPairs > 0U) {
            const uint32_t d64Last = Sum64EmUbMap::kD64Ub0 + ((fullPairs - 1U) & 1U) * 512U;
            WaitCubeV<Sum64EmFlags::kDeReady>();
            if (hasOddChunk != 0U) {
                UpdateStateAndMaybePack<true, kDim>(
                    Sum64EmUbMap::kEUb, Sum64EmUbMap::kRecvE, Sum64EmL1Map::kEL1, d64Last, lane);
                SendCubeMte3<Sum64EmFlags::kTailSReady>();
            } else {
                UpdateStateAndMaybePack<false, kDim>(
                    Sum64EmUbMap::kEUb, Sum64EmUbMap::kRecvE, Sum64EmL1Map::kEL1, d64Last, lane);
            }
        }

        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);

        if (hasOddChunk != 0U) {
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            PrefetchOddChunkUb(cacheBase, slotHead, p.prepareCacheChunks, fullPairs * 2U, lane);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            WaitCubeV<Sum64EmFlags::kTailWsReady>();
            ComputeZ256TailAndPublish(
                Sum64EmUbMap::kWsTailUb, Sum64EmUbMap::kPairBankBaseUb + Sum64EmUbMap::kPOffU0,
                Sum64EmUbMap::kTailZPackUb, Sum64EmL1Map::kTailZL1, lane);
            SendCubeMte3<Sum64EmFlags::kTailZReady>();

            WaitCubeV<Sum64EmFlags::kTailDsReady>();
            UpdateStateAndMaybePack<false, kWidth>(
                Sum64EmUbMap::kSUb, Sum64EmUbMap::kDsUb, Sum64EmL1Map::kSL1, Sum64EmUbMap::kD0Ub, lane);
        }

        ExportSummaryNzToNd(Sum64EmUbMap::kSUb, Sum64EmUbMap::kDsUb, dstGm, lane);
        PipeBarrier<PIPE_ALL>();
    }
    IntraCoreFenceV2();
#endif
}

} // namespace KcpV2
#endif // __DAV_C310_CUBE__ || __DAV_C310_VEC__
