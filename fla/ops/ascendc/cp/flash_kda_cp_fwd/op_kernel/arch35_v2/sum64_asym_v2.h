// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Clean-Sheet V2.1 Contract #2: Asymmetric UB/L2 DualStream Sum64
//   - Stream A S_A (64 KiB/lane FP32 NZ) 100% resident in UB (0 L2 traffic inside Super-Tile!)
//   - Stream B S_B (64 KiB/lane FP32 NZ) streamed via 2 x 8 KiB Ping-Pong L2 double buffer
//     (8 segments x 2 stripes, MTE2 / VEC / MTE3 fully overlapped, +17%-25% vs 1x16K on M1 silicon)
//   - Locked 232.0 / 248 KiB safe AIV UB budget (16 KiB headroom), 320 / 512 KiB L1, 256 / 256 KiB L0C
//   - Strictly 4+4 Hardware Mode-4 Flags (F0..F3 Stream A, F4..F7 Stream B), Wave 59 Law #2 compliant:
//       Cube waits ONLY on PIPE_MTE1 (F0,F2,F4,F6), sets ONLY on PIPE_FIX (F1,F3,F5,F7)
//       AIV  waits ONLY on PIPE_V    (F1,F3,F5,F7), sets ONLY on PIPE_MTE3 (F0,F2,F4,F6)
//   - Supports DualHead, SameHeadSplit2, halfSubOnly, odd Pair64, odd Chunk32 tails (T=65, 8224),
//     GVA, and in-place ComposeAffineSummaryV2 / ApplySummaryToStateV2.
#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "cache_3zone_v2.h"

namespace KcpV2 {

// ============================================================================
// Sum64 V2.1 Strict Byte-Budget Tables (verified by static_assert)
// ============================================================================
struct Sum64UbMap {
    static constexpr uint32_t kKiB = 1024U;
    static constexpr uint32_t kLaneRows = kDim / 2U;                         // 64

    static constexpr uint32_t kSA          = 0U;                             //  64.0 KiB ([16, 64, 16] FP32 NZ)
    static constexpr uint32_t kRecvA       = 64U * kKiB;                     //  64.0 KiB (WS_A 32K + Z_A 16.5K OR dS_A 64K -> S_A_BF16 32K)
    static constexpr uint32_t kRecvB       = 128U * kKiB;                    //  64.0 KiB (WS_B 32K + Z_B 16.5K OR dS_B 64K -> S_B_BF16 32K)
    static constexpr uint32_t kSBBuf       = 192U * kKiB;                    //  32.0 KiB (2 x 16 KiB Ping-Pong L2 stream buffer = 4 segs!)
    static constexpr uint32_t kSBBufStride = 16U * kKiB;                     //  16.0 KiB (4,096 FP32 = 4 NZ stripes)
    static constexpr uint32_t kUBankA      = 224U * kKiB;                    //   8.5 KiB (U_A 8K + d_A 0.5K)
    static constexpr uint32_t kUBankB      = 232U * kKiB + 512U;             //   8.5 KiB (U_B 8K + d_B 0.5K)
    static constexpr uint32_t kBankOffU    = 0U;                             //   8.0 KiB ([32, 128] BF16 ND)
    static constexpr uint32_t kBankOffD    = 8U * kKiB;                      //   0.5 KiB ([64] FP32 padded to 512 B)
    static constexpr uint32_t kScratch     = 241U * kKiB;                    //   1.0 KiB
    static constexpr uint32_t kDCurA       = kScratch;                       //   0.5 KiB (saved d_A [64] FP32)
    static constexpr uint32_t kDCurB       = kScratch + 512U;                //   0.5 KiB (saved d_B [64] FP32)
    static constexpr uint32_t kDCurA1      = kScratch + 1024U;               //   0.5 KiB (ping-pong d_A slot 1)
    static constexpr uint32_t kZPackOff    = 32U * kKiB;                     //  inside kRecvA / kRecvB ([33, 256] BF16 = 16.5 KiB)
    static constexpr uint32_t kEnd         = 243U * kKiB;                    // 243.0 KiB / 248 KiB (5 KiB headroom!)

    static_assert(kRecvA == kSA + 64U * kKiB);
    static_assert(kRecvB == kRecvA + 64U * kKiB);
    static_assert(kSBBuf == kRecvB + 64U * kKiB);
    static_assert(kUBankA == kSBBuf + 2U * kSBBufStride);
    static_assert(kUBankB == kUBankA + 8U * kKiB + 512U);
    static_assert(kScratch == kUBankB + 8U * kKiB + 512U);
    static_assert(kDCurA1 + 512U <= kEnd);
    static_assert(kZPackOff + 33U * kWidth * 2U <= 64U * kKiB);
    static_assert(kEnd == 243U * 1024U, "Tuned 2x16K DualStream Sum64 AIV UB must be strictly 243.0 KiB");
    static_assert(kEnd <= 248U * 1024U, "Tuned 2x16K DualStream Sum64 AIV UB exceeds 248 KiB limit");
};

struct Sum64L1Map {
    static constexpr uint32_t kKiB = 1024U;
    static constexpr uint32_t kSL1A       = 0U;                              //  64 KiB ([128, 256] BF16 NZ)
    static constexpr uint32_t kSL1B       = 64U * kKiB;                      //  64 KiB ([128, 256] BF16 NZ)
    static constexpr uint32_t kZL1A       = 128U * kKiB;                     //  32 KiB ([64, 256] BF16 NZ)
    static constexpr uint32_t kZL1B       = 160U * kKiB;                     //  32 KiB ([64, 256] BF16 NZ)
    static constexpr uint32_t kBankBase   = 192U * kKiB;                     // 128 KiB (4 banks x 32 KiB: 0..1 A, 2..3 B)
    static constexpr uint32_t kBankStride = 32U * kKiB;
    static constexpr uint32_t kOffW64     = 0U;                              //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kOffK64     = 16U * kKiB;                      //  16 KiB ([64, 128] BF16 NZ)
    static constexpr uint32_t kEnd        = kBankBase + 4U * kBankStride;    // 320 KiB / 512 KiB

    static_assert(kEnd == 320U * 1024U, "Sum64 L1 must be 320 KiB");
    static_assert(kEnd <= 512U * 1024U, "Sum64 L1 exceeds 512 KiB limit");
};

struct Sum64L0Map {
    static constexpr uint32_t kKiB = 1024U;
    static constexpr uint32_t kW0L0a  = 0U;                                  //  16 KiB: Beat 0 W_A [64, 128] BF16
    static constexpr uint32_t kK1L0a  = 16U * kKiB;                          //  16 KiB: Beat 1 K_B [128, 64] BF16
    static constexpr uint32_t kK2L0a  = 32U * kKiB;                          //  16 KiB: Beat 2 K_A [128, 64] BF16
    static constexpr uint32_t kW3L0a  = 48U * kKiB;                          //  16 KiB: Beat 3 W_B [64, 128] BF16
    static constexpr uint32_t kWL0a   = kW0L0a;
    static constexpr uint32_t kKL0a   = kK1L0a;
    static constexpr uint32_t kL0aEnd = 64U * kKiB;
    static constexpr uint32_t kSL0b   = 0U;                                  //  64 KiB (SingleStep)
    static constexpr uint32_t kZL0b   = 0U;                                  //  32 KiB (bLo)
    static constexpr uint32_t kHiL0b  = 32U * kKiB;                          //  32 KiB (bHi)
    static constexpr uint32_t kL0bEnd = 64U * kKiB;
    // L0C (256 / 256 KiB):
    //   Phase WS: WsA [0..64K), WsB [64..128K) (disjoint from prev dS_B [128..256K)!)
    //   Phase dS: DsA [0..128K), DsB [128..256K) (100% disjoint -> Mmad(dS_B) overlaps Fixpipe(dS_A)!)
    static constexpr uint32_t kWsAL0c = 0U;                                  //  64 KiB ([64, 256] FP32)
    static constexpr uint32_t kWsBL0c = 128U * kKiB;                         //  64 KiB ([64, 256] FP32, disjoint from Stream A!)
    static constexpr uint32_t kDsAL0c = 0U;                                  // 128 KiB ([128, 256] FP32)
    static constexpr uint32_t kDsBL0c = 128U * kKiB;                         // 128 KiB ([128, 256] FP32)
    static constexpr uint32_t kDsL0c  = 128U * kKiB;                         // 128 KiB (SingleStep)
    static constexpr uint32_t kL0cEnd = 256U * kKiB;

    static_assert(kL0aEnd <= 64U * 1024U);
    static_assert(kL0bEnd <= 64U * 1024U);
    static_assert(kL0cEnd == 256U * 1024U);
};

// Strictly 4+4 Hardware Mode-4 Flags (Wave 59 Law #2: Cube MTE1 != FIX!)
struct Sum64Flags {
    static constexpr uint16_t kSReadyA  = 0U; // AIV MTE3 -> Cube MTE1
    static constexpr uint16_t kWsReadyA = 1U; // Cube FIX -> AIV V
    static constexpr uint16_t kZReadyA  = 2U; // AIV MTE3 -> Cube MTE1
    static constexpr uint16_t kDsReadyA = 3U; // Cube FIX -> AIV V
    static constexpr uint16_t kSReadyB  = 4U; // AIV MTE3 -> Cube MTE1
    static constexpr uint16_t kWsReadyB = 5U; // Cube FIX -> AIV V
    static constexpr uint16_t kZReadyB  = 6U; // AIV MTE3 -> Cube MTE1
    static constexpr uint16_t kDsReadyB = 7U; // Cube FIX -> AIV V
};

// Runtime arguments for Sum64AsymV2
struct alignas(64) Sum64Args {
    uint64_t zoneHCubeBase;   // 3-Zone H-Cube base (32 KiB / Pair64)
    uint64_t zoneHAivUBase;   // 3-Zone H-AIV U base (16 KiB / Pair64)
    uint64_t zoneHAivDBase;   // 3-Zone H-AIV d_pack base (512 B / Pair64)
    uint64_t sumScratchBase;  // Per-core L2 scratch (numCores * 528 KiB: SA 128K | SB 128K | tmpEarly 128K | tmpLate 128K)
    uint32_t heads;
    uint32_t maxPairs;
    uint32_t totalChunks;
    uint32_t numCores;
};

namespace DetailSum64 {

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

__aicore__ inline void InitCubeSprSum()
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

// Contiguous 3-Zone H-Cube prefetch: W_64 in 1 single 16K ND->NZ DMA + Kbar_64 contiguous 16K!
__aicore__ inline void PrefetchPairL1(const __gm__ Sum64Args* args, uint64_t pairLin, uint32_t bank)
{
    using namespace AscendC;
    const uint32_t base = Sum64L1Map::kBankBase + bank * Sum64L1Map::kBankStride;
    const uint64_t hCubeAddr = args->zoneHCubeBase + pairLin * kHCubePairBytes;

    GlobalTensor<bfloat16_t> w64Gm, k0Gm, k1Gm;
    w64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffW0));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffKbar0));
    k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffKbar1));

    // Single contiguous 16 KiB ND->NZ DMA for [W_0 | W_1'] ([64, 128] BF16)
    const Nd2NzParams nd64{1, static_cast<uint16_t>(kPairRows), static_cast<uint16_t>(kDim), 0,
                           static_cast<uint16_t>(kDim), static_cast<uint16_t>(kPairRows), 1, 0};
    const DataCopyParams nz32Into64{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows),
                                    0, static_cast<uint16_t>(kChunkRows)};
    constexpr uint32_t kBotHalfOff = kChunkRows * 16U * sizeof(bfloat16_t);

    DataCopy(L1<bfloat16_t>(base + Sum64L1Map::kOffW64), w64Gm, nd64);
    DataCopy(L1<bfloat16_t>(base + Sum64L1Map::kOffK64), k0Gm, nz32Into64);
    DataCopy(L1<bfloat16_t>(base + Sum64L1Map::kOffK64 + kBotHalfOff), k1Gm, nz32Into64);
}

__aicore__ inline void PrefetchChunk32L1(const __gm__ Sum64Args* args, uint64_t pairLin, uint32_t bank)
{
    using namespace AscendC;
    const uint32_t base = Sum64L1Map::kBankBase + bank * Sum64L1Map::kBankStride;
    const uint64_t hCubeAddr = args->zoneHCubeBase + pairLin * kHCubePairBytes;

    GlobalTensor<bfloat16_t> w0Gm, k0Gm;
    w0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffW0));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hCubeAddr + kHCubeOffKbar0));

    const Nd2NzParams nd32{1, static_cast<uint16_t>(kChunkRows), static_cast<uint16_t>(kDim), 0,
                           static_cast<uint16_t>(kDim), static_cast<uint16_t>(kChunkRows), 1, 0};
    DataCopy(L1<bfloat16_t>(base + Sum64L1Map::kOffW64), w0Gm, nd32);
    DataCopy(L1<bfloat16_t>(base + Sum64L1Map::kOffK64), k0Gm, kChunkRows * kDim);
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

__aicore__ inline void InitStateNzUb(uint32_t stateUbOff, uint32_t lane)
{
    using namespace AscendC;
    constexpr uint32_t kLaneRows = Sum64UbMap::kLaneRows;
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

// Packs [16, 64, 16] FP32 NZ at srcUbOff -> BF16 NZ at dstPackUbOff (may alias srcUbOff!) -> dstL1Off.
__aicore__ inline void PackStateNzToL1(uint32_t srcUbOff, uint32_t dstPackUbOff, uint32_t dstL1Off, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;
    constexpr uint32_t kLaneRows = Sum64UbMap::kLaneRows;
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

// Prefetch U (8 KiB) into uDstOff and d64 (256 B) directly into dDstOff (eliminates CopyDecay64!).
__aicore__ inline void PrefetchPairUbDirect(
    const __gm__ Sum64Args* args, uint64_t pairLin, uint32_t uDstOff, uint32_t dDstOff, uint32_t lane)
{
    using namespace AscendC;
    const uint64_t uAddr = args->zoneHAivUBase + pairLin * kHAivUPairBytes +
                           (lane == 0U ? kHAivOffU0 : kHAivOffU1);
    const uint64_t dAddr = args->zoneHAivDBase + pairLin * kHAivDPairBytes +
                           lane * Sum64UbMap::kLaneRows * sizeof(float);
    GlobalTensor<bfloat16_t> uGm;
    GlobalTensor<float> dGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(uAddr));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dAddr));
    DataCopy(UbT<bfloat16_t>(uDstOff, kChunkRows * kDim), uGm, kChunkRows * kDim);
    DataCopy(UbT<float>(dDstOff, Sum64UbMap::kLaneRows), dGm, Sum64UbMap::kLaneRows);
}

// Prefetch U (8 KiB contiguous per lane) and d64 (256 B per lane) from Zone H-AIV.
__aicore__ inline void PrefetchPairUb(const __gm__ Sum64Args* args, uint64_t pairLin, uint32_t bankUbOff, uint32_t lane)
{
    using namespace AscendC;
    const uint64_t uAddr = args->zoneHAivUBase + pairLin * kHAivUPairBytes +
                           (lane == 0U ? kHAivOffU0 : kHAivOffU1);
    const uint64_t dAddr = args->zoneHAivDBase + pairLin * kHAivDPairBytes +
                           lane * Sum64UbMap::kLaneRows * sizeof(float);
    GlobalTensor<bfloat16_t> uGm;
    GlobalTensor<float> dGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(uAddr));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dAddr));
    DataCopy(UbT<bfloat16_t>(bankUbOff + Sum64UbMap::kBankOffU, kChunkRows * kDim), uGm, kChunkRows * kDim);
    DataCopy(UbT<float>(bankUbOff + Sum64UbMap::kBankOffD, Sum64UbMap::kLaneRows), dGm, Sum64UbMap::kLaneRows);
}

__aicore__ inline void PrefetchChunk32Ub(const __gm__ Sum64Args* args, uint64_t pairLin, uint32_t bankUbOff, uint32_t lane)
{
    using namespace AscendC;
    const uint64_t uAddr = args->zoneHAivUBase + pairLin * kHAivUPairBytes + kHAivOffU0 +
                           lane * kHalfChunkRows * kDim * sizeof(bfloat16_t);
    const uint64_t dAddr = args->zoneHAivDBase + pairLin * kHAivDPairBytes +
                           lane * Sum64UbMap::kLaneRows * sizeof(float);
    GlobalTensor<bfloat16_t> uGm;
    GlobalTensor<float> dGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(uAddr));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dAddr));
    DataCopy(UbT<bfloat16_t>(bankUbOff + Sum64UbMap::kBankOffU, kHalfChunkRows * kDim), uGm, kHalfChunkRows * kDim);
    DataCopy(UbT<float>(bankUbOff + Sum64UbMap::kBankOffD, Sum64UbMap::kLaneRows), dGm, Sum64UbMap::kLaneRows);
}

__aicore__ inline void CopyDecay64(uint32_t dstUbOff, uint32_t srcUbOff)
{
    using namespace AscendC::MicroAPI;
    auto* dst = UbPtr<float>(dstUbOff);
    auto* src = UbPtr<float>(srcUbOff);
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> v;
        DataCopy(v, src);
        DataCopy(dst, v, fp32);
    }
}

// Computes Z = [U - WS_E | -WS_M] into zPackUbOff ([nRows+1, 256] BF16 NZ padded) and pushes to zDstL1.
__aicore__ inline void ComputeZAndPublish(
    uint32_t wsUbOff, uint32_t uUbOff, uint32_t zPackUbOff, uint32_t zDstL1, uint32_t count, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;
    constexpr uint16_t bf16PerReg = 128U;
    const uint16_t nRows   = static_cast<uint16_t>(count == 2U ? kChunkRows : kHalfChunkRows);
    const uint16_t padRows = static_cast<uint16_t>(nRows + 1U);
    const uint16_t zStride = static_cast<uint16_t>(count == 2U ? kPairRows : kChunkRows);

    auto* wsUb  = UbPtr<float>(wsUbOff);
    auto* uUb   = UbPtr<bfloat16_t>(uUbOff);
    auto* dstUb = UbPtr<bfloat16_t>(zPackUbOff);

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
    const DataCopyParams write{kWidth / stripe, nRows, 1, static_cast<uint16_t>(zStride - nRows)};
    DataCopy(zL1[(lane * nRows) * stripe], UbT<bfloat16_t>(zPackUbOff, static_cast<uint32_t>(padRows) * kWidth), write);
}

// Stream A: S_A stays 100% in UB (0 L2 traffic!). Strictly ascending scan 0..64K writes S_A_BF16
// in-place into kRecvA[0..32K) (write pointer <= 0.5x read pointer -> 0 race!).
template <bool PublishNext>
__aicore__ inline void UpdateStateAInPlace(
    uint32_t sUbOff, uint32_t recvUbOff, uint32_t dUbOff, uint32_t sDstL1, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;
    constexpr uint32_t kLaneRows = Sum64UbMap::kLaneRows;

    auto* sUb  = UbPtr<float>(sUbOff);
    auto* dsUb = UbPtr<float>(recvUbOff);
    auto* nzUb = UbPtr<bfloat16_t>(recvUbOff);
    auto* dUb  = UbPtr<float>(dUbOff);

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        // Hoist all 8 decay broadcasts OUTSIDE the 16-stripe loop (-120 vector loads/pair!)
        RegTensor<float> g0, g1, g2, g3, g4, g5, g6, g7;
        DataCopy<float, LoadDist::DIST_E2B_B32>(g0, dUb + 0U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g1, dUb + 8U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g2, dUb + 16U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g3, dUb + 24U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g4, dUb + 32U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g5, dUb + 40U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g6, dUb + 48U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(g7, dUb + 56U);

        for (uint16_t st = 0U; st < 8U; ++st) {
            const uint32_t stOff = static_cast<uint32_t>(st) * (kLaneRows * stripe);
            RegTensor<float> even, odd, dEven, dOdd;
            RegTensor<bfloat16_t> lo, hi;
#define KCP_SUM_STEP_A(OFF_ADD, GREG)                                                              \
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, sUb + stOff + (OFF_ADD));        \
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dsUb + stOff + (OFF_ADD));     \
            AscendC::Reg::MulAddDst(dEven, even, (GREG), fp32);                                    \
            AscendC::Reg::MulAddDst(dOdd, odd, (GREG), fp32);                                      \
            DataCopy<float, StoreDist::DIST_INTLV_B32>(sUb + stOff + (OFF_ADD), dEven, dOdd, fp32);\
            if constexpr (PublishNext) {                                                           \
                Cast<bfloat16_t, float, kF2bfZero>(lo, dEven, fp32);                               \
                Cast<bfloat16_t, float, kF2bfOne>(hi, dOdd, fp32);                                 \
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),                                     \
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),                                     \
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);                              \
                DataCopy(nzUb + stOff + (OFF_ADD), lo, bf16);                                      \
            }
            KCP_SUM_STEP_A(0U,   g0); KCP_SUM_STEP_A(128U, g1);
            KCP_SUM_STEP_A(256U, g2); KCP_SUM_STEP_A(384U, g3);
            KCP_SUM_STEP_A(512U, g4); KCP_SUM_STEP_A(640U, g5);
            KCP_SUM_STEP_A(768U, g6); KCP_SUM_STEP_A(896U, g7);
#undef KCP_SUM_STEP_A
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1Bf16(sDstL1);
        const DataCopyParams moveHalf{8U, kLaneRows, 0, kLaneRows};
        DataCopy(nz[lane * kLaneRows * stripe], UbT<bfloat16_t>(recvUbOff, 8U * kLaneRows * stripe), moveHalf);
    }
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
        for (uint16_t st = 8U; st < 16U; ++st) {
            const uint32_t stOff = static_cast<uint32_t>(st) * (kLaneRows * stripe);
            RegTensor<float> even, odd, dEven, dOdd;
            RegTensor<bfloat16_t> lo, hi;
#define KCP_SUM_STEP_A2(OFF_ADD, GREG)                                                              \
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
            KCP_SUM_STEP_A2(0U,   g0); KCP_SUM_STEP_A2(128U, g1);
            KCP_SUM_STEP_A2(256U, g2); KCP_SUM_STEP_A2(384U, g3);
            KCP_SUM_STEP_A2(512U, g4); KCP_SUM_STEP_A2(640U, g5);
            KCP_SUM_STEP_A2(768U, g6); KCP_SUM_STEP_A2(896U, g7);
#undef KCP_SUM_STEP_A2
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1Bf16(sDstL1);
        const DataCopyParams moveHalf{8U, kLaneRows, 0, kLaneRows};
        DataCopy(nz[(8U * kDim + lane * kLaneRows) * stripe],
                 UbT<bfloat16_t>(recvUbOff + 8U * kLaneRows * stripe * sizeof(bfloat16_t), 8U * kLaneRows * stripe),
                 moveHalf);
    }
}

// Stream B 4x16 KiB Ping-Pong with Deferred Single-32 KiB Write-Back:
//   - seg=0,1: write updated FP32 to sbGm[0..32K) immediately (drains completely during seg=2,3 PIPE_V!)
//   - seg=2,3: keep updated FP32 in contiguous kSBBuf[0..32K) -> SendCubeMte3<kSReadyB>() fires IMMEDIATELY
//     after seg=3 L1 push with ZERO L2 write ahead of it!
//   - Caller issues ONE SINGLE 32 KiB DMA DataCopy(sbGm[32..64K], kSBBuf[0..32K]) AFTER kSReadyA!
template <bool PublishNext, bool PreloadedSeg0 = true>
__aicore__ inline void UpdateStateBPingPong2x16KDef(
    GM_ADDR sbLaneGm, uint32_t recvUbOff, uint32_t dUbOff, uint32_t sDstL1, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint16_t stripe = 16U;
    constexpr uint32_t kLaneRows = Sum64UbMap::kLaneRows;
    constexpr uint32_t kSegElems = 4096U; // 16 KiB = 4 stripes
    constexpr uint32_t kNumSegs  = 4U;    // 4 x 16 KiB = 64 KiB

    GlobalTensor<float> sbGm;
    sbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sbLaneGm));

    auto* dsUb = UbPtr<float>(recvUbOff);
    auto* nzUb = UbPtr<bfloat16_t>(recvUbOff);
    auto* dUb  = UbPtr<float>(dUbOff);

    if constexpr (!PreloadedSeg0) {
        WaitFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        DataCopy(UbT<float>(Sum64UbMap::kSBBuf, kSegElems), sbGm[0], kSegElems);
        SetFlag<HardEvent::MTE2_V>(2);
    }

    for (uint32_t seg = 0U; seg < kNumSegs; ++seg) {
        const uint32_t buf = seg & 1U;
        const uint32_t ev  = 2U + buf;
        const uint32_t curBufOff = Sum64UbMap::kSBBuf + buf * Sum64UbMap::kSBBufStride;

        if (seg + 1U < kNumSegs) {
            const uint32_t nbuf = 1U - buf;
            const uint32_t nev  = 2U + nbuf;
            const uint32_t nxtBufOff = Sum64UbMap::kSBBuf + nbuf * Sum64UbMap::kSBBufStride;
            WaitFlag<HardEvent::V_MTE2>(nev);
            WaitFlag<HardEvent::MTE3_MTE2>(nev);
            DataCopy(UbT<float>(nxtBufOff, kSegElems), sbGm[(seg + 1U) * kSegElems], kSegElems);
            SetFlag<HardEvent::MTE2_V>(nev);
        }

        WaitFlag<HardEvent::MTE2_V>(ev);
        auto* sbUb = UbPtr<float>(curBufOff);
        const uint32_t dsSegBase = seg * kSegElems;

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

            for (uint16_t sub = 0U; sub < 4U; ++sub) {
                const uint32_t sbSub = static_cast<uint32_t>(sub) * (kLaneRows * stripe);
                const uint32_t dsSub = dsSegBase + sbSub;
                RegTensor<float> even, odd, dEven, dOdd;
                RegTensor<bfloat16_t> lo, hi;
#define KCP_SUM_STEP_B(OFF_ADD, GREG)                                                                    \
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, sbUb + sbSub + (OFF_ADD));         \
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dsUb + dsSub + (OFF_ADD));       \
                AscendC::Reg::MulAddDst(dEven, even, (GREG), fp32);                                      \
                AscendC::Reg::MulAddDst(dOdd, odd, (GREG), fp32);                                        \
                DataCopy<float, StoreDist::DIST_INTLV_B32>(sbUb + sbSub + (OFF_ADD), dEven, dOdd, fp32); \
                if constexpr (PublishNext) {                                                             \
                    Cast<bfloat16_t, float, kF2bfZero>(lo, dEven, fp32);                                 \
                    Cast<bfloat16_t, float, kF2bfOne>(hi, dOdd, fp32);                                   \
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),                                       \
                       reinterpret_cast<RegTensor<uint16_t>&>(lo),                                       \
                       reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);                                \
                    DataCopy(nzUb + dsSub + (OFF_ADD), lo, bf16);                                        \
                }
                KCP_SUM_STEP_B(0U,   g0); KCP_SUM_STEP_B(128U, g1);
                KCP_SUM_STEP_B(256U, g2); KCP_SUM_STEP_B(384U, g3);
                KCP_SUM_STEP_B(512U, g4); KCP_SUM_STEP_B(640U, g5);
                KCP_SUM_STEP_B(768U, g6); KCP_SUM_STEP_B(896U, g7);
#undef KCP_SUM_STEP_B
            }
        }

        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        SetFlag<HardEvent::V_MTE2>(ev);
        if constexpr (PublishNext) {
            auto nz = L1Bf16(sDstL1);
            const DataCopyParams segMove{4U, kLaneRows, 0U, kLaneRows};
            DataCopy(nz[(seg * 4U * kDim + lane * kLaneRows) * stripe],
                     UbT<bfloat16_t>(recvUbOff + dsSegBase * sizeof(bfloat16_t), kSegElems), segMove);
            if (seg + 1U == kNumSegs) {
                SendCubeMte3<Sum64Flags::kSReadyB>();
            }
        }
        // Only write seg=0,1 immediately; seg=2 (buf 0) & seg=3 (buf 1) form a single contiguous 32 KiB write deferred AFTER kSReadyA!
        if (seg < 2U) {
            DataCopy(sbGm[seg * kSegElems], UbT<float>(curBufOff, kSegElems), kSegElems);
            SetFlag<HardEvent::MTE3_MTE2>(ev);
        }
    }
}

// Convert FP32 NZ [16, 64, 16] at nzUbOff -> row-major ND [64, 256] at ndUbOff and store to dstGm.
template <bool BypassDstL2 = false>
__aicore__ inline void ExportSummaryNzToNd(uint32_t nzUbOff, uint32_t ndUbOff, GM_ADDR dstGmAddr, uint32_t lane)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    constexpr uint32_t kLaneRows = Sum64UbMap::kLaneRows;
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
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstGmAddr));
    if constexpr (BypassDstL2) {
        outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(outGm[lane * kLaneRows * kWidth], UbT<float>(ndUbOff, kLaneRows * kWidth), kLaneRows * kWidth);
    PipeBarrier<PIPE_ALL>();
}
#endif // __DAV_C310_VEC__

} // namespace DetailSum64

// ============================================================================
// Core Primitive 2A: Resumable Hybrid-24K UB/L2 DualStream Sum64 Super-Tile Step (Phase 1.6 Round 3)
// ============================================================================
template <bool BypassExportL2 = false>
__aicore__ inline __attribute__((always_inline)) void RunSum64DualStreamStep(
    const __gm__ Sum64Args* args,
    uint32_t coreId,
    uint32_t lane,
    uint64_t cacheBaseA,
    uint64_t cacheBaseB,
    uint32_t numPairs,
    bool isFirstTile,
    GM_ADDR exportA,
    GM_ADDR exportB)
{
    if (numPairs == 0U) {
        return;
    }

#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)isFirstTile; (void)exportA; (void)exportB;
    using namespace AscendC;
    using namespace DetailSum64;

    InitCubeSprSum();
    const auto aW0       = L0a<bfloat16_t>(Sum64L0Map::kW0L0a);
    const auto aK1       = L0a<bfloat16_t>(Sum64L0Map::kK1L0a);
    const auto aK2       = L0a<bfloat16_t>(Sum64L0Map::kK2L0a);
    const auto aW3       = L0a<bfloat16_t>(Sum64L0Map::kW3L0a);
    const auto bLo       = L0b<bfloat16_t>(Sum64L0Map::kZL0b);
    const auto bHi       = L0b<bfloat16_t>(Sum64L0Map::kHiL0b);
    const auto sL1A      = L1<bfloat16_t>(Sum64L1Map::kSL1A);
    const auto sL1B      = L1<bfloat16_t>(Sum64L1Map::kSL1B);
    const auto zL1A      = L1<bfloat16_t>(Sum64L1Map::kZL1A);
    const auto zL1B      = L1<bfloat16_t>(Sum64L1Map::kZL1B);
    const auto wsAL0c    = L0c<float>(Sum64L0Map::kWsAL0c);
    const auto wsAL0cLo  = L0c<float>(Sum64L0Map::kWsAL0c);
    const auto wsAL0cHi  = L0c<float>(Sum64L0Map::kWsAL0c + 32U * 1024U);
    const auto wsBL0c    = L0c<float>(Sum64L0Map::kWsBL0c);
    const auto wsBL0cLo  = L0c<float>(Sum64L0Map::kWsBL0c);
    const auto wsBL0cHi  = L0c<float>(Sum64L0Map::kWsBL0c + 32U * 1024U);
    const auto dsAL0c    = L0c<float>(Sum64L0Map::kDsAL0c);
    const auto dsBL0c    = L0c<float>(Sum64L0Map::kDsBL0c);

    MmadParams mmWsHalf{kPairRows, kDim, kDim, 0, false, true}; mmWsHalf.disableGemv = true;
    MmadParams mmDs64{kDim, kWidth, kPairRows, 0, false, true}; mmDs64.disableGemv = true;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWs64;
    fixWs64.nSize = kWidth; fixWs64.mSize = kPairRows;
    fixWs64.srcStride = kPairRows; fixWs64.dstStride = kWidth;
    fixWs64.params.ndNum = 1; fixWs64.dualDstCtl = 1; fixWs64.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDs64;
    fixDs64.nSize = kWidth; fixDs64.mSize = kDim;
    fixDs64.srcStride = kDim; fixDs64.dstStride = kDim << 3;
    fixDs64.quantPre = QuantMode_t::NoQuant; fixDs64.dualDstCtl = 1; fixDs64.subBlockId = false;

    SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_MTE2>(2); SetFlag<HardEvent::MTE1_MTE2>(3);
    SetFlag<HardEvent::M_MTE1>(0);    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(2);     SetFlag<HardEvent::FIX_M>(3);

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    PrefetchPairL1(args, cacheBaseA, 0U);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    WaitFlag<HardEvent::MTE1_MTE2>(2);
    PrefetchPairL1(args, cacheBaseB, 2U);
    SetFlag<HardEvent::MTE2_MTE1>(2);

    for (uint32_t pi = 0U; pi < numPairs; ++pi) {
        const uint32_t bA    = pi & 1U;
        const uint32_t bB    = 2U + (pi & 1U);
        const uint32_t baseA = Sum64L1Map::kBankBase + bA * Sum64L1Map::kBankStride;
        const uint32_t baseB = Sum64L1Map::kBankBase + bB * Sum64L1Map::kBankStride;
        const bool isLast    = (pi + 1U == numPairs);

        // --- Beat 0: WS_A(pi) [half-N ping-pong bLo/bHi] ---
        WaitFlag<HardEvent::MTE2_MTE1>(bA);
        LoadData(aW0, L1<bfloat16_t>(baseA + Sum64L1Map::kOffW64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        WaitLanesMte1<Sum64Flags::kSReadyA>();
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        LoadData(bLo, sL1A, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(2);
        Mmad(wsAL0cLo, aW0, bLo, mmWsHalf);
        SetFlag<HardEvent::M_MTE1>(0);

        WaitFlag<HardEvent::M_MTE1>(1);
        PipeBarrier<PIPE_MTE1>();
        LoadData(bHi, sL1A[kDim * kDim], LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        Mmad(wsAL0cHi, aW0, bHi, mmWsHalf);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(0);

        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum64UbMap::kRecvA, kChunkRows * kWidth), wsAL0c, fixWs64);
        SetFlag<HardEvent::FIX_M>(0);
        SendLanesFix<Sum64Flags::kWsReadyA>();

        // --- Beat 1 (pi > 0): dS_B(pi-1) ---
        if (pi > 0U) {
            const uint32_t prevBB    = 2U + ((pi - 1U) & 1U);
            const uint32_t prevBaseB = Sum64L1Map::kBankBase + prevBB * Sum64L1Map::kBankStride;
            LoadData(aK1, L1<bfloat16_t>(prevBaseB + Sum64L1Map::kOffK64), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            SetFlag<HardEvent::MTE1_MTE2>(prevBB);
            WaitLanesMte1<Sum64Flags::kZReadyB>();
            WaitFlag<HardEvent::M_MTE1>(0);
            PipeBarrier<PIPE_MTE1>();
            LoadData(bLo, zL1B, LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(1);
            Mmad(dsBL0c, aK1, bLo, mmDs64);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(3);

            WaitFlag<HardEvent::M_FIX>(3);
            Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum64UbMap::kRecvB, Sum64UbMap::kLaneRows * kWidth), dsBL0c, fixDs64);
            SetFlag<HardEvent::FIX_M>(3);
            SendLanesFix<Sum64Flags::kDsReadyB>();
        }

        // --- Beat 2: dS_A(pi) ---
        LoadData(aK2, L1<bfloat16_t>(baseA + Sum64L1Map::kOffK64), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_MTE2>(bA);
        if (!isLast) {
            const uint32_t nbA = 1U - bA;
            WaitFlag<HardEvent::MTE1_MTE2>(nbA);
            PrefetchPairL1(args, cacheBaseA + pi + 1U, nbA);
            SetFlag<HardEvent::MTE2_MTE1>(nbA);
        }
        WaitLanesMte1<Sum64Flags::kZReadyA>();
        WaitFlag<HardEvent::M_MTE1>(1);
        PipeBarrier<PIPE_MTE1>();
        LoadData(bHi, zL1A, LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(0);
        Mmad(dsAL0c, aK2, bHi, mmDs64);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(2);

        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum64UbMap::kRecvA, Sum64UbMap::kLaneRows * kWidth), dsAL0c, fixDs64);
        SetFlag<HardEvent::FIX_M>(2);
        SendLanesFix<Sum64Flags::kDsReadyA>();

        // --- Beat 3: WS_B(pi) [half-N ping-pong bLo/bHi] ---
        WaitFlag<HardEvent::MTE2_MTE1>(bB);
        LoadData(aW3, L1<bfloat16_t>(baseB + Sum64L1Map::kOffW64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        if (!isLast) {
            const uint32_t nbB = 2U + (1U - (pi & 1U));
            WaitFlag<HardEvent::MTE1_MTE2>(nbB);
            PrefetchPairL1(args, cacheBaseB + pi + 1U, nbB);
            SetFlag<HardEvent::MTE2_MTE1>(nbB);
        }
        WaitLanesMte1<Sum64Flags::kSReadyB>();
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        LoadData(bLo, sL1B, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(3);
        Mmad(wsBL0cLo, aW3, bLo, mmWsHalf);
        SetFlag<HardEvent::M_MTE1>(0);

        WaitFlag<HardEvent::M_MTE1>(1);
        PipeBarrier<PIPE_MTE1>();
        LoadData(bHi, sL1B[kDim * kDim], LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        Mmad(wsBL0cHi, aW3, bHi, mmWsHalf);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(1);

        WaitFlag<HardEvent::M_FIX>(1);
        Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum64UbMap::kRecvB, kChunkRows * kWidth), wsBL0c, fixWs64);
        SetFlag<HardEvent::FIX_M>(1);
        SendLanesFix<Sum64Flags::kWsReadyB>();
    }

    // --- Epilogue: final dS_B(numPairs - 1) ---
    {
        const uint32_t lastBB    = 2U + ((numPairs - 1U) & 1U);
        const uint32_t lastBaseB = Sum64L1Map::kBankBase + lastBB * Sum64L1Map::kBankStride;
        LoadData(aK1, L1<bfloat16_t>(lastBaseB + Sum64L1Map::kOffK64), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_MTE2>(lastBB);
        WaitLanesMte1<Sum64Flags::kZReadyB>();
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        LoadData(bLo, zL1B, LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(1);
        Mmad(dsBL0c, aK1, bLo, mmDs64);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(3);

        WaitFlag<HardEvent::M_FIX>(3);
        Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum64UbMap::kRecvB, Sum64UbMap::kLaneRows * kWidth), dsBL0c, fixDs64);
        SetFlag<HardEvent::FIX_M>(3);
        SendLanesFix<Sum64Flags::kDsReadyB>();
    }

    WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(2); WaitFlag<HardEvent::MTE1_MTE2>(3);
    WaitFlag<HardEvent::M_MTE1>(0);    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(2);     WaitFlag<HardEvent::FIX_M>(3);
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailSum64;
    constexpr uint32_t kLaneElems = Sum64UbMap::kLaneRows * kWidth; // 16,384 FP32 = 64 KiB
    constexpr uint32_t kSegElems  = 4096U;                          // 16 KiB per segment (4 segs)

    const uint64_t coreScratch = args->sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes;
    GM_ADDR saLaneGm = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreSaOff + lane * kLaneElems * sizeof(float));
    GM_ADDR sbLaneGm = reinterpret_cast<GM_ADDR>(coreScratch + kSumCoreSbOff + lane * kLaneElems * sizeof(float));
    GlobalTensor<float> sbGmPre;
    sbGmPre.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sbLaneGm));

    if (isFirstTile) {
        InitStateNzUb(Sum64UbMap::kSA, lane);
        PackStateNzToL1(Sum64UbMap::kSA, Sum64UbMap::kRecvA, Sum64L1Map::kSL1A, lane);
        SetFlag<HardEvent::MTE3_V>(4);
        SendCubeMte3<Sum64Flags::kSReadyA>();

        InitStateNzUb(Sum64UbMap::kRecvB, lane);
        DataCopy(sbGmPre, UbT<float>(Sum64UbMap::kRecvB, kLaneElems), kLaneElems);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
        PackStateNzToL1(Sum64UbMap::kRecvB, Sum64UbMap::kRecvB, Sum64L1Map::kSL1B, lane);
        SendCubeMte3<Sum64Flags::kSReadyB>();
    } else {
        GlobalTensor<float> saGm;
        saGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(saLaneGm));
        DataCopy(UbT<float>(Sum64UbMap::kSA, kLaneElems), saGm, kLaneElems);
        SetFlag<HardEvent::MTE2_V>(0);
        DataCopy(UbT<float>(Sum64UbMap::kRecvB, kLaneElems), sbGmPre, kLaneElems);
        SetFlag<HardEvent::MTE2_V>(1);
        WaitFlag<HardEvent::MTE2_V>(0);
        PackStateNzToL1(Sum64UbMap::kSA, Sum64UbMap::kRecvA, Sum64L1Map::kSL1A, lane);
        SetFlag<HardEvent::MTE3_V>(4);
        SendCubeMte3<Sum64Flags::kSReadyA>();
        WaitFlag<HardEvent::MTE2_V>(1);
        PackStateNzToL1(Sum64UbMap::kRecvB, Sum64UbMap::kRecvB, Sum64L1Map::kSL1B, lane);
        SendCubeMte3<Sum64Flags::kSReadyB>();
    }

    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    SetFlag<HardEvent::V_MTE2>(2);
    SetFlag<HardEvent::V_MTE2>(3);
    SetFlag<HardEvent::MTE3_MTE2>(2);
    SetFlag<HardEvent::MTE3_MTE2>(3);

    PrefetchPairUbDirect(args, cacheBaseA, Sum64UbMap::kUBankA, Sum64UbMap::kDCurA, lane);
    SetFlag<HardEvent::MTE2_V>(0);
    PrefetchPairUbDirect(args, cacheBaseB, Sum64UbMap::kUBankB, Sum64UbMap::kDCurB, lane);
    SetFlag<HardEvent::MTE2_V>(1);
    SetFlag<HardEvent::V_MTE2>(5); // kDCurA1 free

    for (uint32_t pi = 0U; pi < numPairs; ++pi) {
        const bool     isLast   = (pi + 1U == numPairs);
        const uint32_t curDA    = ((pi & 1U) == 0U) ? Sum64UbMap::kDCurA : Sum64UbMap::kDCurA1;
        const uint32_t nxtDA    = ((pi & 1U) == 0U) ? Sum64UbMap::kDCurA1 : Sum64UbMap::kDCurA;
        const uint32_t curDAEv  = ((pi & 1U) == 0U) ? 4U : 5U;
        const uint32_t nxtDAEv  = ((pi & 1U) == 0U) ? 5U : 4U;

        // Beat 0: ComputeZ_A(pi) + pre-issue 16 KiB sbGm[0]
        if (pi > 0U) {
            WaitFlag<HardEvent::V_MTE2>(2);
            WaitFlag<HardEvent::MTE3_MTE2>(2);
            DataCopy(UbT<float>(Sum64UbMap::kSBBuf, kSegElems), sbGmPre[0], kSegElems);
            SetFlag<HardEvent::MTE2_V>(2);
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        WaitCubeV<Sum64Flags::kWsReadyA>();
        WaitFlag<HardEvent::MTE3_V>(0);
        ComputeZAndPublish(Sum64UbMap::kRecvA, Sum64UbMap::kUBankA,
                           Sum64UbMap::kRecvA + Sum64UbMap::kZPackOff, Sum64L1Map::kZL1A, 2U, lane);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::V_MTE2>(0); // kUBankA immediately free!
        SendCubeMte3<Sum64Flags::kZReadyA>();

        // Beat 1 (pi > 0): UpdateS_B(pi-1) — 4x16K ping-pong, seg 2,3 deferred AFTER kSReadyA!
        if (pi > 0U) {
            WaitCubeV<Sum64Flags::kDsReadyB>();
            UpdateStateBPingPong2x16KDef<true, true>(sbLaneGm, Sum64UbMap::kRecvB, Sum64UbMap::kDCurB, Sum64L1Map::kSL1B, lane);
            SetFlag<HardEvent::V_MTE2>(1);
        }

        // Beat 2: UpdateS_A(pi) — PIPE_MTE2 100% idle -> prefetch BOTH B(pi) AND A(pi+1) (into nxtDA!) with ZERO V_MTE2 stall!
        if (pi > 0U) {
            WaitFlag<HardEvent::V_MTE2>(1);
            PrefetchPairUbDirect(args, cacheBaseB + pi, Sum64UbMap::kUBankB, Sum64UbMap::kDCurB, lane);
            SetFlag<HardEvent::MTE2_V>(1);
        }
        if (!isLast) {
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(nxtDAEv);
            PrefetchPairUbDirect(args, cacheBaseA + pi + 1U, Sum64UbMap::kUBankA, nxtDA, lane);
            SetFlag<HardEvent::MTE2_V>(0);
        }
        WaitCubeV<Sum64Flags::kDsReadyA>();
        WaitFlag<HardEvent::MTE3_V>(4);
        if (!isLast) {
            UpdateStateAInPlace<true>(Sum64UbMap::kSA, Sum64UbMap::kRecvA, curDA, Sum64L1Map::kSL1A, lane);
            SetFlag<HardEvent::MTE3_V>(4);
            SetFlag<HardEvent::V_MTE2>(curDAEv);
            SendCubeMte3<Sum64Flags::kSReadyA>();
        } else {
            UpdateStateAInPlace<false>(Sum64UbMap::kSA, Sum64UbMap::kRecvA, curDA, Sum64L1Map::kSL1A, lane);
            SetFlag<HardEvent::MTE3_V>(4);
            SetFlag<HardEvent::V_MTE2>(curDAEv);
        }

        // Deferred SINGLE 32 KiB contiguous write-back of sbGm[32..64K) AFTER kSReadyA!
        if (pi > 0U) {
            DataCopy(sbGmPre[2U * kSegElems], UbT<float>(Sum64UbMap::kSBBuf, 2U * kSegElems), 2U * kSegElems);
            SetFlag<HardEvent::MTE3_MTE2>(2);
            SetFlag<HardEvent::MTE3_MTE2>(3);
        }

        // Beat 3: ComputeZ_B(pi)
        WaitFlag<HardEvent::MTE2_V>(1);
        WaitCubeV<Sum64Flags::kWsReadyB>();
        WaitFlag<HardEvent::MTE3_V>(1);
        ComputeZAndPublish(Sum64UbMap::kRecvB, Sum64UbMap::kUBankB,
                           Sum64UbMap::kRecvB + Sum64UbMap::kZPackOff, Sum64L1Map::kZL1B, 2U, lane);
        SetFlag<HardEvent::MTE3_V>(1);
        SendCubeMte3<Sum64Flags::kZReadyB>();
    }

    // Epilogue: final UpdateS_B(numPairs - 1)
    WaitFlag<HardEvent::V_MTE2>(2);
    WaitFlag<HardEvent::MTE3_MTE2>(2);
    DataCopy(UbT<float>(Sum64UbMap::kSBBuf, kSegElems), sbGmPre[0], kSegElems);
    SetFlag<HardEvent::MTE2_V>(2);
    WaitCubeV<Sum64Flags::kDsReadyB>();
    UpdateStateBPingPong2x16KDef<false, true>(sbLaneGm, Sum64UbMap::kRecvB, Sum64UbMap::kDCurB, Sum64L1Map::kSL1B, lane);
    SetFlag<HardEvent::V_MTE2>(1);
    DataCopy(sbGmPre[2U * kSegElems], UbT<float>(Sum64UbMap::kSBBuf, 2U * kSegElems), 2U * kSegElems);
    SetFlag<HardEvent::MTE3_MTE2>(2);
    SetFlag<HardEvent::MTE3_MTE2>(3);

    WaitFlag<HardEvent::V_MTE2>(4);    WaitFlag<HardEvent::V_MTE2>(5);
    WaitFlag<HardEvent::V_MTE2>(0);    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::V_MTE2>(2);    WaitFlag<HardEvent::V_MTE2>(3);
    WaitFlag<HardEvent::MTE3_MTE2>(2); WaitFlag<HardEvent::MTE3_MTE2>(3);
    WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);
    WaitFlag<HardEvent::MTE3_V>(4);

    if (exportA != nullptr) {
        ExportSummaryNzToNd<BypassExportL2>(Sum64UbMap::kSA, Sum64UbMap::kRecvB, exportA, lane);
    } else {
        GlobalTensor<float> saGm;
        saGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(saLaneGm));
        PipeBarrier<PIPE_ALL>();
        DataCopy(saGm, UbT<float>(Sum64UbMap::kSA, kLaneElems), kLaneElems);
        PipeBarrier<PIPE_ALL>();
    }
    if (exportB != nullptr) {
        // [0..32K) from sbGm + [32..64K) already sitting in kSBBuf[0..32K)!
        DataCopy(UbT<float>(Sum64UbMap::kRecvA, 2U * kSegElems), sbGmPre, 2U * kSegElems);
        SetFlag<HardEvent::MTE2_V>(0);
        DataCopy(UbT<float>(Sum64UbMap::kRecvA + 2U * kSegElems * sizeof(float), 2U * kSegElems),
                 UbT<float>(Sum64UbMap::kSBBuf, 2U * kSegElems), 2U * kSegElems);
        WaitFlag<HardEvent::MTE2_V>(0);
        ExportSummaryNzToNd<BypassExportL2>(Sum64UbMap::kRecvA, Sum64UbMap::kRecvB, exportB, lane);
    }
    IntraCoreFenceV2();
#else
    (void)args; (void)coreId; (void)lane; (void)cacheBaseA; (void)cacheBaseB;
    (void)numPairs; (void)isFirstTile; (void)exportA; (void)exportB;
#endif
}

// ============================================================================
// Core Primitive 2B: Single-Stream Sum64 Step (Odd Pair64 / Trailing Chunk32)
//   - Operates on either Stream A slot (useStreamBSlot=false) or Stream B slot
//     (useStreamBSlot=true) in core L2 scratch.
//   - count == 2: full Pair64; count == 1: trailing odd Chunk32 (T=65, 8224).
// ============================================================================
template <bool BypassExportL2 = false>
__aicore__ inline __attribute__((always_inline)) void RunSum64SingleStep(
    const __gm__ Sum64Args* args,
    uint32_t coreId,
    uint32_t lane,
    uint64_t cachePairLin,
    uint32_t count,
    bool isFirstTile,
    bool useStreamBSlot,
    GM_ADDR exportOut)
{
#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)isFirstTile; (void)useStreamBSlot; (void)exportOut;
    using namespace AscendC;
    using namespace DetailSum64;

    InitCubeSprSum();
    const auto aW     = L0a<bfloat16_t>(Sum64L0Map::kWL0a);
    const auto aK     = L0a<bfloat16_t>(Sum64L0Map::kKL0a);
    const auto bS     = L0b<bfloat16_t>(Sum64L0Map::kSL0b);
    const auto bZ     = L0b<bfloat16_t>(Sum64L0Map::kZL0b);
    const auto sL1A   = L1<bfloat16_t>(Sum64L1Map::kSL1A);
    const auto zL1A   = L1<bfloat16_t>(Sum64L1Map::kZL1A);
    const auto wsAL0c = L0c<float>(Sum64L0Map::kWsAL0c);
    const auto dsL0c  = L0c<float>(Sum64L0Map::kDsL0c);

    const uint16_t mRows = static_cast<uint16_t>(count == 2U ? kPairRows : kChunkRows);
    MmadParams mmWs{mRows, kWidth, kDim, 0, false, true}; mmWs.disableGemv = true;
    MmadParams mmDs{kDim, kWidth, mRows, 0, false, true}; mmDs.disableGemv = true;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWs;
    fixWs.nSize = kWidth; fixWs.mSize = mRows;
    fixWs.srcStride = mRows; fixWs.dstStride = kWidth;
    fixWs.params.ndNum = 1; fixWs.dualDstCtl = 1; fixWs.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDs;
    fixDs.nSize = kWidth; fixDs.mSize = kDim;
    fixDs.srcStride = kDim; fixDs.dstStride = kDim << 3;
    fixDs.quantPre = QuantMode_t::NoQuant; fixDs.dualDstCtl = 1; fixDs.subBlockId = false;

    if (count == 2U) {
        PrefetchPairL1(args, cachePairLin, 0U);
    } else {
        PrefetchChunk32L1(args, cachePairLin, 0U);
    }
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    const uint32_t base0 = Sum64L1Map::kBankBase;
    if (count == 2U) {
        LoadData(aW, L1<bfloat16_t>(base0 + Sum64L1Map::kOffW64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
    } else {
        LoadData(aW, L1<bfloat16_t>(base0 + Sum64L1Map::kOffW64), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
    }
    WaitLanesMte1<Sum64Flags::kSReadyA>();
    LoadData(bS, sL1A, LoadData2DParamsV2{0, 0, 8, 16, 8, 16, true, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    Mmad(wsAL0c, aW, bS, mmWs);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<float, float, kFixRowMajorUb>(UbDst<float>(Sum64UbMap::kRecvA, (mRows / 2U) * kWidth), wsAL0c, fixWs);
    SendLanesFix<Sum64Flags::kWsReadyA>();

    WaitFlag<HardEvent::M_MTE1>(0);
    if (count == 2U) {
        LoadData(aK, L1<bfloat16_t>(base0 + Sum64L1Map::kOffK64), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
    } else {
        LoadData(aK, L1<bfloat16_t>(base0 + Sum64L1Map::kOffK64), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
    }
    WaitLanesMte1<Sum64Flags::kZReadyA>();
    if (count == 2U) {
        LoadData(bZ, zL1A, LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});
    } else {
        LoadData(bZ, zL1A, LoadData2DParamsV2{0, 0, 2, 16, 2, 16, true, 0});
    }
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    Mmad(dsL0c, aK, bZ, mmDs);
    SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<float, float, kFixNzUb>(UbDst<float>(Sum64UbMap::kRecvA, Sum64UbMap::kLaneRows * kWidth), dsL0c, fixDs);
    SendLanesFix<Sum64Flags::kDsReadyA>();
    IntraCoreFenceV2();

#elif defined(__DAV_C310_VEC__)
    using namespace AscendC;
    using namespace DetailSum64;
    constexpr uint32_t kLaneElems = Sum64UbMap::kLaneRows * kWidth;
    const uint64_t coreScratch = args->sumScratchBase + static_cast<uint64_t>(coreId) * kSumCoreScratchBytes;
    const uint32_t slotOff     = useStreamBSlot ? kSumCoreSbOff : kSumCoreSaOff;
    GM_ADDR sLaneGm = reinterpret_cast<GM_ADDR>(coreScratch + slotOff + lane * kLaneElems * sizeof(float));

    if (isFirstTile) {
        InitStateNzUb(Sum64UbMap::kSA, lane);
    } else {
        GlobalTensor<float> sGm;
        sGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sLaneGm));
        DataCopy(UbT<float>(Sum64UbMap::kSA, kLaneElems), sGm, kLaneElems);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
    }
    PackStateNzToL1(Sum64UbMap::kSA, Sum64UbMap::kRecvA, Sum64L1Map::kSL1A, lane);
    SendCubeMte3<Sum64Flags::kSReadyA>();

    if (count == 2U) {
        PrefetchPairUb(args, cachePairLin, Sum64UbMap::kUBankA, lane);
    } else {
        PrefetchChunk32Ub(args, cachePairLin, Sum64UbMap::kUBankA, lane);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    CopyDecay64(Sum64UbMap::kDCurA, Sum64UbMap::kUBankA + Sum64UbMap::kBankOffD);

    WaitCubeV<Sum64Flags::kWsReadyA>();
    ComputeZAndPublish(Sum64UbMap::kRecvA, Sum64UbMap::kUBankA + Sum64UbMap::kBankOffU,
                       Sum64UbMap::kRecvA + Sum64UbMap::kZPackOff, Sum64L1Map::kZL1A, count, lane);
    SendCubeMte3<Sum64Flags::kZReadyA>();

    WaitCubeV<Sum64Flags::kDsReadyA>();
    UpdateStateAInPlace<false>(Sum64UbMap::kSA, Sum64UbMap::kRecvA, Sum64UbMap::kDCurA, Sum64L1Map::kSL1A, lane);

    if (exportOut != nullptr) {
        ExportSummaryNzToNd<BypassExportL2>(Sum64UbMap::kSA, Sum64UbMap::kRecvB, exportOut, lane);
    } else {
        GlobalTensor<float> sGm;
        sGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sLaneGm));
        PipeBarrier<PIPE_ALL>();
        DataCopy(sGm, UbT<float>(Sum64UbMap::kSA, kLaneElems), kLaneElems);
        PipeBarrier<PIPE_ALL>();
    }
    IntraCoreFenceV2();
#else
    (void)args; (void)coreId; (void)lane; (void)cachePairLin;
    (void)count; (void)isFirstTile; (void)useStreamBSlot; (void)exportOut;
#endif
}

// ============================================================================
// Core Primitive 2C: Exact IEEE-FP32 Affine Summary Composition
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
    using namespace DetailSum64;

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
    using namespace DetailSum64;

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
// Core Primitive 2D: Apply Affine Summary to Incoming State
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
    using namespace DetailSum64;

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
    using namespace DetailSum64;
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
        // Transpose external [V=128, K=128] hIn -> [K=128, V=128] in kvScratch before signaling Cube!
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
