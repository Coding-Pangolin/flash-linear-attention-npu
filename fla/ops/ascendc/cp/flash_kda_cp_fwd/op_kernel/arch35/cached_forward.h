// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "prepare_cache.h"
#include "vk_transpose.h"
#include "window_forward.h"
#include "../forward_exchange.h"

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
namespace KcpCachedForward {
using namespace AscendC;
using namespace KcpShmem::Arch35;
#if defined(__DAV_C310_VEC__)
using namespace AscendC::MicroAPI;
#endif

constexpr uint32_t kRows = KcpCache32::kRows;          // 32
constexpr uint32_t kPairRows = 2 * kRows;              // 64
constexpr uint32_t kHalfRows = kRows / 2;              // 16
constexpr uint32_t kDim = KcpCache32::kDim;            // 128
constexpr uint32_t kLaneRows = kDim / 2;               // 64
constexpr uint32_t kKiB = 1024;

// Cross-core flags (isolated within KcpCachedForward).
enum Flag : uint16_t {
    kHReady = 0,
    kWhReady = 1,
    kZReady = 2,
    kDhReady = 3,
    kDsHReadyB = 4,
    kDsWhReadyB = 5,
    kDsZReadyB = 6,
    kDsDhReadyB = 7,
};

// Cube L1 layout (total 176 KiB / 512 KiB).
constexpr uint32_t kHL1 = 0;                           // [128, 128] BF16 NZ (32 KiB)
constexpr uint32_t kZL1 = 32 * kKiB;                   // [64, 128]  BF16 NZ (16 KiB; [32, 128] for tail32)
constexpr uint32_t kBankBaseL1 = 48 * kKiB;            // 2 banks x 64 KiB (48..176 KiB)
constexpr uint32_t kBankStrideL1 = 64 * kKiB;

// Block64 L1 bank offsets (total 56 KiB / 64 KiB).
constexpr uint32_t kBank64OffW = 0;                    // [64, 128] BF16 NZ (16 KiB)
constexpr uint32_t kBank64OffQbar = 16 * kKiB;         // [64, 128] BF16 NZ (16 KiB)
constexpr uint32_t kBank64OffKbar = 32 * kKiB;         // [64, 128] BF16 NZ (16 KiB)
constexpr uint32_t kBank64OffAqk = 48 * kKiB;          // [64, 64]  BF16 NZ (8 KiB)

// Tail32 L1 bank offsets (reusing same 64 KiB bank).
constexpr uint32_t kBankOffW = 0;                      // [32, 128] BF16 NZ (8 KiB)
constexpr uint32_t kBankOffQbar = 8 * kKiB;            // [32, 128] BF16 NZ (8 KiB)
constexpr uint32_t kBankOffKbar = 16 * kKiB;           // [32, 128] BF16 NZ (8 KiB)
constexpr uint32_t kBankOffAqk = 24 * kKiB;            // [32, 32]  BF16 NZ (2 KiB)

// Cube L0A layout (Block64: total 56 KiB / 64 KiB, all 4 operands disjoint).
constexpr uint32_t kAW64L0a = 0;                       // [64, 128]  BF16 (16 KiB)
constexpr uint32_t kAQ64L0a = 16 * kKiB;               // [64, 128]  BF16 (16 KiB)
constexpr uint32_t kAAqk64L0a = 32 * kKiB;             // [64, 64]   BF16 (8 KiB)
constexpr uint32_t kAK64L0a = 40 * kKiB;               // [128, 64]  BF16 (16 KiB)

// Tail32 L0A layout (total 26 KiB / 64 KiB).
constexpr uint32_t kAWL0a = 0;                         // [32, 128]  BF16 (8 KiB)
constexpr uint32_t kAQL0a = 8 * kKiB;                  // [32, 128]  BF16 (8 KiB)
constexpr uint32_t kAAqkL0a = 16 * kKiB;               // [32, 32]   BF16 (2 KiB)
constexpr uint32_t kAKbarL0a = 18 * kKiB;              // [128, 32]  BF16 (8 KiB)

// Cube L0B layout (Block64: total 48 KiB / 64 KiB, H and Z disjoint).
constexpr uint32_t kBHL0b = 0;                         // [128, 128] BF16 (32 KiB)
constexpr uint32_t kBZL0b = 32 * kKiB;                 // [64, 128]  BF16 (16 KiB; [32, 128] for tail32)

// Cube L0C layout (total 128 KiB / 256 KiB).
constexpr uint32_t kWhL0c = 0;                         // [64, 128]  FP32 (32 KiB; [32, 128] for tail32)
constexpr uint32_t kOL0c = 32 * kKiB;                  // [64, 128]  FP32 (32 KiB; [32, 128] for tail32)
constexpr uint32_t kDhL0c = 64 * kKiB;                 // [128, 128] FP32 (64 KiB)

// AIV UB layout (total 136 KiB / 248 KiB per lane; kHUb MUST stay at 0 for DirectRelay UB MTE).
constexpr uint32_t kHUb = 0;                           // [64, 128] FP32 (32 KiB)
constexpr uint32_t kDhUb = 32 * kKiB;                  // [64, 128] FP32 (32 KiB)
constexpr uint32_t kHPackUb = 64 * kKiB;               // [64, 128] BF16 NZ (16 KiB)
constexpr uint32_t kWhUb = 80 * kKiB;                  // [32, 128] FP32 (16 KiB; [16, 128] for tail32)
constexpr uint32_t kZPackUb = 96 * kKiB;               // [33, 128] BF16 NZ padded (8.25 KiB -> 9 KiB)
constexpr uint32_t kPrefetchBaseUb = 105 * kKiB;       // 2 banks x 16 KiB (105..137 KiB)
constexpr uint32_t kPrefetchStrideUb = 16 * kKiB;
constexpr uint32_t kPrefetchOffU = 0;                  // [32, 128] BF16 ND (8 KiB; [16, 128] for tail32)
constexpr uint32_t kPrefetchOffD = 8 * kKiB;           // [64]      FP32    (256 B)
constexpr uint32_t kHNdUb = 137 * kKiB;                // [64, 128] BF16 ND (16 KiB; saved caches.h)
constexpr uint32_t kZNdUb = 153 * kKiB;                // [16, 128] BF16 ND (4 KiB;  saved caches.vNew)
constexpr uint32_t kRowTmpUb = 157 * kKiB;             // [64]      FP32/BF16 (256 B; stateVFirst transpose)
constexpr uint32_t kHTransUb = 158 * kKiB;             // [128, 64] BF16 ND (16 KiB; async stateVFirst caches.h)
static_assert(kHTransUb + kLaneRows * kDim * sizeof(bfloat16_t) <= 248U * kKiB);

// Wave 17C Dual-Stream Block64 Ping-Pong layout (Stream A + Stream B overlapped across Cube & AIV).
constexpr uint32_t kDsHL1A = 0;                        // [128, 128] BF16 NZ (32 KiB)
constexpr uint32_t kDsHL1B = 32 * kKiB;                // [128, 128] BF16 NZ (32 KiB)
constexpr uint32_t kDsZL1A = 64 * kKiB;                // [64, 128]  BF16 NZ (16 KiB)
constexpr uint32_t kDsZL1B = 80 * kKiB;                // [64, 128]  BF16 NZ (16 KiB)
constexpr uint32_t kDsBankBaseL1 = 96 * kKiB;          // 4 banks x 64 KiB (96..352 KiB <= 512 KiB)
static_assert(kDsBankBaseL1 + 4U * kBankStrideL1 <= 512U * kKiB);

constexpr uint32_t kDsWhL0cA = 0;                      // [64, 128]  FP32 (32 KiB)
constexpr uint32_t kDsOL0cA = 32 * kKiB;               // [64, 128]  FP32 (32 KiB)
constexpr uint32_t kDsDhL0cA = 64 * kKiB;              // [128, 128] FP32 (64 KiB)
constexpr uint32_t kDsWhL0cB = 128 * kKiB;             // [64, 128]  FP32 (32 KiB)
constexpr uint32_t kDsOL0cB = 160 * kKiB;              // [64, 128]  FP32 (32 KiB)
constexpr uint32_t kDsDhL0cB = 192 * kKiB;             // [128, 128] FP32 (64 KiB)
static_assert(kDsDhL0cB + 64U * kKiB <= 256U * kKiB);

constexpr uint32_t kDsHUbB = 0;                        // [64, 128] FP32 (32 KiB; final/outgoing state at UB 0!)
constexpr uint32_t kDsHUbA = 32 * kKiB;                // [64, 128] FP32 (32 KiB)
constexpr uint32_t kDsDhUbA = 64 * kKiB;               // [64, 128] FP32 (32 KiB)
constexpr uint32_t kDsDhUbB = 96 * kKiB;               // [64, 128] FP32 (32 KiB)
constexpr uint32_t kDsWhUbA = 128 * kKiB;              // [32, 128] FP32 (16 KiB)
constexpr uint32_t kDsWhUbB = 144 * kKiB;              // [32, 128] FP32 (16 KiB)
constexpr uint32_t kDsHPackUbA = 160 * kKiB;           // [64, 128] BF16 NZ (16 KiB)
constexpr uint32_t kDsZPackUbA = 176 * kKiB;           // [33, 128] BF16 NZ padded (9 KiB)
constexpr uint32_t kDsPrefetchBaseUb = 185 * kKiB;     // 4 banks x 9 KiB (185..221 KiB)
constexpr uint32_t kDsPrefetchStrideUb = 9 * kKiB;
constexpr uint32_t kDsHPackUbB = 221 * kKiB;           // [64, 128] BF16 NZ (16 KiB: 221..237 KiB)
constexpr uint32_t kDsZPackUbB = 237 * kKiB;           // [33, 128] BF16 NZ padded (9 KiB: 237..246 KiB <= 248 KiB)
static_assert(kDsBankBaseL1 + 4U * kBankStrideL1 <= 512U * kKiB);
static_assert(kDsHUbB == kHUb);
static_assert(kPrefetchOffD + kLaneRows * sizeof(float) <= kDsPrefetchStrideUb);
static_assert(kDsZPackUbB + 9U * kKiB <= 248U * kKiB);

#if defined(__DAV_C310_CUBE__)
static constexpr FixpipeConfig kFixRowMajorUb{CO2Layout::ROW_MAJOR, true};
static constexpr FixpipeConfig kFixNzUb{CO2Layout::NZ, true};

template<Flag Id>
__aicore__ inline void WaitLanes()
{
    CrossCoreWaitFlag<4, PIPE_MTE1>(Id);
    CrossCoreWaitFlag<4, PIPE_MTE1>(Id + 16);
}

template<Flag Id>
__aicore__ inline void SendLanes()
{
    CrossCoreSetFlag<4, PIPE_FIX>(Id);
    CrossCoreSetFlag<4, PIPE_FIX>(Id + 16);
}

__aicore__ inline void PrefetchPairL1At(
    uint32_t bankBase, GM_ADDR cacheBase, uint32_t heads, uint32_t cacheChunks, uint32_t head, uint32_t c0, uint32_t bank)
{
    const uint32_t base = bankBase + bank * kBankStrideL1;
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0);
    GM_ADDR p1 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 1);
    GM_ADDR b10 = KcpCache32::PairB10Addr(cacheBase, heads, cacheChunks, head, c0 / 2U);

    GlobalTensor<bfloat16_t> w0Gm, w1Gm, q0Gm, q1Gm, k0Gm, k1Gm, aqk0Gm, aqk1Gm, b10Gm;
    w0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffW));
    w1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffW));
    q0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffQbar));
    q1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffQbar));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffKbar));
    k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffKbar));
    aqk0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffAqk));
    aqk1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffAqk));
    b10Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b10));

    const Nd2NzParams nd32Into64{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                                 static_cast<uint16_t>(kDim), static_cast<uint16_t>(kPairRows), 1, 0};
    const DataCopyParams nz32Into64{static_cast<uint16_t>(kDim / 16), static_cast<uint16_t>(kRows),
                                    0, static_cast<uint16_t>(kRows)};
    const DataCopyParams nzAqkInto64{2, static_cast<uint16_t>(kRows), 0, static_cast<uint16_t>(kRows)};
    const Nd2NzParams ndB10Into64{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kRows), 0,
                                  static_cast<uint16_t>(kRows), static_cast<uint16_t>(kPairRows), 1, 0};

    constexpr uint32_t kBotHalfOff = kRows * 16U * sizeof(bfloat16_t);  // 1024 B (rows 32..63 of each stripe)
    DataCopy(L1b<bfloat16_t>(base + kBank64OffW), w0Gm, nd32Into64);
    DataCopy(L1b<bfloat16_t>(base + kBank64OffW + kBotHalfOff), w1Gm, nd32Into64);

    DataCopy(L1b<bfloat16_t>(base + kBank64OffQbar), q0Gm, nz32Into64);
    DataCopy(L1b<bfloat16_t>(base + kBank64OffQbar + kBotHalfOff), q1Gm, nz32Into64);

    DataCopy(L1b<bfloat16_t>(base + kBank64OffKbar), k0Gm, nz32Into64);
    DataCopy(L1b<bfloat16_t>(base + kBank64OffKbar + kBotHalfOff), k1Gm, nz32Into64);

    // [64, 64] NZ Aqk64: top-left = Aqk0, bottom-left = B10, top-right = 0 (pre-zeroed), bottom-right = Aqk1.
    const uint32_t aqkBase = base + kBank64OffAqk;
    DataCopy(L1b<bfloat16_t>(aqkBase), aqk0Gm, nzAqkInto64);
    DataCopy(L1b<bfloat16_t>(aqkBase + kBotHalfOff), b10Gm, ndB10Into64);
    DataCopy(L1b<bfloat16_t>(aqkBase + 2U * kPairRows * 16U * sizeof(bfloat16_t) + kBotHalfOff),
             aqk1Gm, nzAqkInto64);
}

__aicore__ inline void PrefetchPairL1(
    GM_ADDR cacheBase, uint32_t heads, uint32_t cacheChunks, uint32_t head, uint32_t c0, uint32_t bank)
{
    PrefetchPairL1At(kBankBaseL1, cacheBase, heads, cacheChunks, head, c0, bank);
}

__aicore__ inline void RunDualStreamCubeCore(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, uint32_t tok0,
    uint32_t headA, uint32_t cBeginA, uint32_t headB, uint32_t cBeginB, uint32_t numPairs)
{
    if (numPairs == 0U) {
        return;
    }
    const uint32_t cHeads = p.CacheHeads();
    const uint32_t slotA = KcpCache32::CacheHeadSlot(headA, cHeads);
    const uint32_t slotB = KcpCache32::CacheHeadSlot(headB, cHeads);

    const auto aW64 = L0a<bfloat16_t>(kAW64L0a);
    const auto aQ64 = L0a<bfloat16_t>(kAQ64L0a);
    const auto aAqk64 = L0a<bfloat16_t>(kAAqk64L0a);
    const auto aK64 = L0a<bfloat16_t>(kAK64L0a);
    const auto bH = L0b<bfloat16_t>(kBHL0b);
    const auto bZ = L0b<bfloat16_t>(kBZL0b);

    const auto whA = L0c<float>(kDsWhL0cA);
    const auto oA = L0c<float>(kDsOL0cA);
    const auto dhA = L0c<float>(kDsDhL0cA);
    const auto whB = L0c<float>(kDsWhL0cB);
    const auto oB = L0c<float>(kDsOL0cB);
    const auto dhB = L0c<float>(kDsDhL0cB);

    const auto hL1A = L1b<bfloat16_t>(kDsHL1A);
    const auto hL1B = L1b<bfloat16_t>(kDsHL1B);
    const auto zL1A = L1b<bfloat16_t>(kDsZL1A);
    const auto zL1B = L1b<bfloat16_t>(kDsZL1B);

    MmadParams mmWh64{kPairRows, kDim, kDim, 0, false, true}; mmWh64.disableGemv = true;
    MmadParams mmO64Init{kPairRows, kDim, kDim, 0, false, true}; mmO64Init.disableGemv = true;
    MmadParams mmDh64{kDim, kDim, kPairRows, 0, false, true}; mmDh64.disableGemv = true;
    MmadParams mmO64Acc{kPairRows, kDim, kPairRows, 0, false, false}; mmO64Acc.disableGemv = true;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWh64;
    fixWh64.nSize = kDim; fixWh64.mSize = kPairRows; fixWh64.srcStride = kPairRows; fixWh64.dstStride = kDim;
    fixWh64.params.ndNum = 1; fixWh64.dualDstCtl = 1; fixWh64.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDh;
    fixDh.nSize = kDim; fixDh.mSize = kDim; fixDh.srcStride = kDim; fixDh.dstStride = kDim << 3;
    fixDh.quantPre = QuantMode_t::NoQuant; fixDh.dualDstCtl = 1; fixDh.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOut64;
    fixOut64.nSize = kDim; fixOut64.mSize = kPairRows; fixOut64.srcStride = kPairRows;
    fixOut64.dstStride = p.heads * kDim; fixOut64.params.ndNum = 1; fixOut64.quantPre = QuantMode_t::F322BF16;

    SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_MTE2>(2); SetFlag<HardEvent::MTE1_MTE2>(3);
    SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(2);
    SetFlag<HardEvent::FIX_M>(3); SetFlag<HardEvent::FIX_M>(4); SetFlag<HardEvent::FIX_M>(5);
    SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_MTE1>(1);

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    PrefetchPairL1At(kDsBankBaseL1, cacheBase, cHeads, p.prepareCacheChunks, slotA, cBeginA, 0U);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    WaitFlag<HardEvent::MTE1_MTE2>(2);
    PrefetchPairL1At(kDsBankBaseL1, cacheBase, cHeads, p.prepareCacheChunks, slotB, cBeginB, 2U);
    SetFlag<HardEvent::MTE2_MTE1>(2);

    for (uint32_t pi = 0; pi < numPairs; ++pi) {
        const uint32_t c0A = cBeginA + pi * 2U;
        const uint32_t c0B = cBeginB + pi * 2U;
        const uint32_t bA = pi & 1U;
        const uint32_t bB = 2U + (pi & 1U);
        const uint32_t baseA = kDsBankBaseL1 + bA * kBankStrideL1;
        const uint32_t baseB = kDsBankBaseL1 + bB * kBankStrideL1;

        // --- Phase 1A: WH_A & O_A_init ---
        WaitFlag<HardEvent::MTE2_MTE1>(bA);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadData(aW64, L1b<bfloat16_t>(baseA + kBank64OffW), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        LoadData(aQ64, L1b<bfloat16_t>(baseA + kBank64OffQbar), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        WaitLanes<kHReady>();
        LoadData(bH, hL1A, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(0);
        Mmad(whA, aW64, bH, mmWh64);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kDsWhUbA), whA, fixWh64);
        SetFlag<HardEvent::FIX_M>(0);
        SendLanes<kWhReady>();

        WaitFlag<HardEvent::FIX_M>(1);
        Mmad(oA, aQ64, bH, mmO64Init);
        SetFlag<HardEvent::M_MTE1>(0);

        // --- Phase 1B: WH_B & O_B_init (overlaps AIV ComputeZ64 A!) ---
        WaitFlag<HardEvent::MTE2_MTE1>(bB);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadData(aW64, L1b<bfloat16_t>(baseB + kBank64OffW), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        LoadData(aQ64, L1b<bfloat16_t>(baseB + kBank64OffQbar), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
        WaitLanes<kDsHReadyB>();
        LoadData(bH, hL1B, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(3);
        Mmad(whB, aW64, bH, mmWh64);
        SetFlag<HardEvent::M_FIX>(3);
        WaitFlag<HardEvent::M_FIX>(3);
        Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kDsWhUbB), whB, fixWh64);
        SetFlag<HardEvent::FIX_M>(3);
        SendLanes<kDsWhReadyB>();

        WaitFlag<HardEvent::FIX_M>(4);
        Mmad(oB, aQ64, bH, mmO64Init);
        SetFlag<HardEvent::M_MTE1>(0);

        // --- Phase 2A: DH_A & O_A_acc & Out_A (overlaps AIV ComputeZ64 B!) ---
        WaitFlag<HardEvent::M_MTE1>(1);
        LoadData(aK64, L1b<bfloat16_t>(baseA + kBank64OffKbar), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        LoadData(aAqk64, L1b<bfloat16_t>(baseA + kBank64OffAqk), LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(bA);
        if (pi + 1U < numPairs) {
            const uint32_t nbA = 1U - bA;
            WaitFlag<HardEvent::MTE1_MTE2>(nbA);
            PrefetchPairL1At(kDsBankBaseL1, cacheBase, cHeads, p.prepareCacheChunks, slotA, c0A + 2U, nbA);
            SetFlag<HardEvent::MTE2_MTE1>(nbA);
        }
        WaitLanes<kZReady>();
        LoadData(bZ, zL1A, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(2);
        Mmad(dhA, aK64, bZ, mmDh64);
        SetFlag<HardEvent::M_FIX>(2);
        WaitFlag<HardEvent::M_FIX>(2);
        Fixpipe<float, float, kFixNzUb>(Ub<float>(kDsDhUbA), dhA, fixDh);
        SetFlag<HardEvent::FIX_M>(2);
        SendLanes<kDhReady>();

        Mmad(oA, aAqk64, bZ, mmO64Acc);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(1);
        WaitFlag<HardEvent::M_FIX>(1);
        {
            GlobalTensor<bfloat16_t> outGmA;
            const uint64_t outOffA = (static_cast<uint64_t>(tok0 + c0A * kRows) * p.heads + headA) * kDim;
            outGmA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.output) + outOffA);
            outGmA.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGmA, oA, fixOut64);
        }
        SetFlag<HardEvent::FIX_M>(1);

        // --- Phase 2B: DH_B & O_B_acc & Out_B (overlaps AIV UpdateState A!) ---
        WaitFlag<HardEvent::M_MTE1>(1);
        LoadData(aK64, L1b<bfloat16_t>(baseB + kBank64OffKbar), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        LoadData(aAqk64, L1b<bfloat16_t>(baseB + kBank64OffAqk), LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(bB);
        if (pi + 1U < numPairs) {
            const uint32_t nbB = 2U + (1U - (pi & 1U));
            WaitFlag<HardEvent::MTE1_MTE2>(nbB);
            PrefetchPairL1At(kDsBankBaseL1, cacheBase, cHeads, p.prepareCacheChunks, slotB, c0B + 2U, nbB);
            SetFlag<HardEvent::MTE2_MTE1>(nbB);
        }
        WaitLanes<kDsZReadyB>();
        LoadData(bZ, zL1B, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::FIX_M>(5);
        Mmad(dhB, aK64, bZ, mmDh64);
        SetFlag<HardEvent::M_FIX>(5);
        WaitFlag<HardEvent::M_FIX>(5);
        Fixpipe<float, float, kFixNzUb>(Ub<float>(kDsDhUbB), dhB, fixDh);
        SetFlag<HardEvent::FIX_M>(5);
        SendLanes<kDsDhReadyB>();

        Mmad(oB, aAqk64, bZ, mmO64Acc);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(4);
        WaitFlag<HardEvent::M_FIX>(4);
        {
            GlobalTensor<bfloat16_t> outGmB;
            const uint64_t outOffB = (static_cast<uint64_t>(tok0 + c0B * kRows) * p.heads + headB) * kDim;
            outGmB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.output) + outOffB);
            outGmB.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGmB, oB, fixOut64);
        }
        SetFlag<HardEvent::FIX_M>(4);
    }

    WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::FIX_M>(3); WaitFlag<HardEvent::FIX_M>(4); WaitFlag<HardEvent::FIX_M>(5);
    WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(2); WaitFlag<HardEvent::MTE1_MTE2>(3);
}

__aicore__ inline void PrefetchChunkL1(GM_ADDR chunkCache, uint32_t bank)
{
    const uint32_t base = kBankBaseL1 + bank * kBankStrideL1;
    GlobalTensor<bfloat16_t> wGm, qbarGm, kbarGm, aqkGm;
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCache + KcpCache32::kOffW));
    qbarGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCache + KcpCache32::kOffQbar));
    kbarGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCache + KcpCache32::kOffKbar));
    aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCache + KcpCache32::kOffAqk));

    DataCopy(L1b<bfloat16_t>(base + kBankOffW), wGm,
             Nd2NzParams{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                         static_cast<uint16_t>(kDim), static_cast<uint16_t>(kRows), 1, 0});
    DataCopy(L1b<bfloat16_t>(base + kBankOffQbar), qbarGm, kRows * kDim);
    DataCopy(L1b<bfloat16_t>(base + kBankOffKbar), kbarGm, kRows * kDim);
    DataCopy(L1b<bfloat16_t>(base + kBankOffAqk), aqkGm, kRows * kRows);
}

template<bool Cube = true, bool SkipTail = false, bool TailSlicesOnly = false, bool SaveFullCache = false>
__aicore__ __attribute__((noinline)) void Run(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, uint32_t worker,
    [[maybe_unused]] uint32_t lane, uint32_t segment, [[maybe_unused]] bool initial,
    [[maybe_unused]] GM_ADDR outgoing = nullptr, [[maybe_unused]] GM_ADDR initStateBase = nullptr,
    uint32_t waveHeadBegin = 0U, uint32_t waveHeadEnd = 0U, uint32_t splitP = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t tok0 = static_cast<uint32_t>(bounds[segment]);
    const uint32_t length = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    if (chunks == 0) {
        return;
    }
    const uint32_t fullChunks = length / kRows;
    const bool customSubWave = TailSlicesOnly && (splitP > 1U);
    const bool waveMode = !TailSlicesOnly && (waveHeadEnd != 0U);
    const uint32_t pSplit = customSubWave ? splitP
        : (waveMode ? 1U : KcpCache32::TailSplitGroup(p.heads, p.workers, chunks));
    if constexpr (TailSlicesOnly) {
        if (pSplit <= 1U) {
            return;
        }
    }
    const uint32_t hBase = customSubWave ? waveHeadBegin
        : (waveMode ? waveHeadEnd
           : ((pSplit > 1U && (SkipTail || TailSlicesOnly)) ? (p.heads / p.workers) * p.workers : p.heads));
    const uint32_t tailHeads = customSubWave ? (waveHeadEnd - waveHeadBegin)
        : (waveMode ? 0U : (p.heads - hBase));

    WindowForward<bfloat16_t> cfg;
    cfg.Init();

    const auto aW64 = L0a<bfloat16_t>(kAW64L0a);
    const auto aQ64 = L0a<bfloat16_t>(kAQ64L0a);
    const auto aAqk64 = L0a<bfloat16_t>(kAAqk64L0a);
    const auto aK64 = L0a<bfloat16_t>(kAK64L0a);

    const auto aW = L0a<bfloat16_t>(kAWL0a);
    const auto aQ = L0a<bfloat16_t>(kAQL0a);
    const auto aAqk = L0a<bfloat16_t>(kAAqkL0a);
    const auto aKbar = L0a<bfloat16_t>(kAKbarL0a);

    const auto bH = L0b<bfloat16_t>(kBHL0b);
    const auto bZ = L0b<bfloat16_t>(kBZL0b);
    const auto whL0c = L0c<float>(kWhL0c);
    const auto oL0c = L0c<float>(kOL0c);
    const auto dhL0c = L0c<float>(kDhL0c);
    const auto hL1 = L1b<bfloat16_t>(kHL1);
    const auto zL1 = L1b<bfloat16_t>(kZL1);

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWh64;
    fixWh64.nSize = kDim;
    fixWh64.mSize = kPairRows;
    fixWh64.srcStride = kPairRows;
    fixWh64.dstStride = kDim;
    fixWh64.params.ndNum = 1;
    fixWh64.dualDstCtl = 1;
    fixWh64.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWh;
    fixWh.nSize = kDim;
    fixWh.mSize = kRows;
    fixWh.srcStride = kRows;
    fixWh.dstStride = kDim;
    fixWh.params.ndNum = 1;
    fixWh.dualDstCtl = 1;
    fixWh.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixDh;
    fixDh.nSize = kDim;
    fixDh.mSize = kDim;
    fixDh.srcStride = kDim;
    fixDh.dstStride = kDim;
    fixDh.params.ndNum = 1;
    fixDh.dualDstCtl = 1;
    fixDh.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDhNz;
    fixDhNz.nSize = kDim;
    fixDhNz.mSize = kDim;
    fixDhNz.srcStride = kDim;
    fixDhNz.dstStride = kDim << 3;
    fixDhNz.quantPre = QuantMode_t::NoQuant;
    fixDhNz.dualDstCtl = 1;
    fixDhNz.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOut64;
    fixOut64.nSize = kDim;
    fixOut64.mSize = kPairRows;
    fixOut64.srcStride = kPairRows;
    fixOut64.dstStride = p.heads * kDim;
    fixOut64.params.ndNum = 1;
    fixOut64.quantPre = QuantMode_t::F322BF16;

    MmadParams mmWh64{kPairRows, kDim, kDim, 0, false, true}; mmWh64.disableGemv = true;
    MmadParams mmO64Init{kPairRows, kDim, kDim, 0, false, true}; mmO64Init.disableGemv = true;
    MmadParams mmO64Acc{kPairRows, kDim, kPairRows, 0, false, false}; mmO64Acc.disableGemv = true;
    MmadParams mmDh64{kDim, kDim, kPairRows, 0, false, true}; mmDh64.disableGemv = true;

    MmadParams mmWh{kRows, kDim, kDim, 0, false, true}; mmWh.disableGemv = true;
    MmadParams mmOInit{kRows, kDim, kDim, 0, false, true}; mmOInit.disableGemv = true;
    MmadParams mmOAcc{kRows, kDim, kRows, 0, false, false}; mmOAcc.disableGemv = true;
    MmadParams mmDh{kDim, kDim, kRows, 0, false, true}; mmDh.disableGemv = true;

    const uint32_t waveCount = waveMode ? (waveHeadEnd - waveHeadBegin) : hBase;
    const uint32_t fullIters = (!TailSlicesOnly && worker < waveCount) ? ((waveCount - 1U - worker) / p.workers + 1U) : 0U;
    const uint32_t tailIdx = worker / pSplit;
    const uint32_t subId = worker % pSplit;
    const uint32_t hasTailIter = (!waveMode && TailSlicesOnly && tailIdx < tailHeads) ? 1U : 0U;
    const uint32_t totalIters = fullIters + hasTailIter;
    for (uint32_t it = 0; it < totalIters; ++it) {
        uint32_t head = 0, cBegin = 0, cEnd = chunks;
        if (it < fullIters) {
            head = (waveMode ? waveHeadBegin : 0U) + worker + it * p.workers;
        } else {
            head = hBase + tailIdx;
            KcpCache32::TailSplitChunkRange(chunks, pSplit, subId, cBegin, cEnd);
        }
        const uint32_t pairCap = cEnd < fullChunks ? cEnd : fullChunks;
        const uint32_t pairEnd = SaveFullCache ? cBegin : (cBegin + ((pairCap > cBegin ? (pairCap - cBegin) : 0U) & ~1U));
        const uint32_t numPairs = (pairEnd - cBegin) / 2U;

        // Phase A: Block64 main loop (halves CrossCore syncs, H pack/Fixpipe, doubles Mmad M/K).
        if (numPairs > 0U) {
            SetFlag<HardEvent::MTE1_MTE2>(0);
            SetFlag<HardEvent::MTE1_MTE2>(1);
            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(2);
            SetFlag<HardEvent::M_MTE1>(0);  // aW64, aQ64, bH
            SetFlag<HardEvent::M_MTE1>(1);  // aAqk64, aK64, bZ

            WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchPairL1(cacheBase, p.CacheHeads(), p.prepareCacheChunks, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), cBegin, 0);
            SetFlag<HardEvent::MTE2_MTE1>(0);

            for (uint32_t pi = 0; pi < numPairs; ++pi) {
                const uint32_t c0 = cBegin + pi * 2U;
                const uint32_t b = pi & 1U;
                const uint32_t base = kBankBaseL1 + b * kBankStrideL1;

                // Preload W64, Q64, K64^T into disjoint L0A slots while waiting for H.
                WaitFlag<HardEvent::MTE2_MTE1>(b);
                WaitFlag<HardEvent::M_MTE1>(0);
                LoadData(aW64, L1b<bfloat16_t>(base + kBank64OffW), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
                LoadData(aQ64, L1b<bfloat16_t>(base + kBank64OffQbar), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
                WaitFlag<HardEvent::M_MTE1>(1);
                LoadData(aK64, L1b<bfloat16_t>(base + kBank64OffKbar), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});

                // Start prefetching pair pi + 1 into the other L1 bank on MTE2 immediately.
                if (pi + 1U < numPairs) {
                    const uint32_t nb = 1U - b;
                    WaitFlag<HardEvent::MTE1_MTE2>(nb);
                    PrefetchPairL1(cacheBase, p.CacheHeads(), p.prepareCacheChunks, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), c0 + 2U, nb);
                    SetFlag<HardEvent::MTE2_MTE1>(nb);
                }

                // Wait H (and on pi == 0, AIV lane 0's zero-init of Aqk64 top-right) on PIPE_MTE1.
                WaitLanes<kHReady>();
                LoadData(bH, hL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);

                // Step 1: WH64 = W64 @ H -> Fixpipe & SendLanes<kWhReady> immediately!
                WaitFlag<HardEvent::FIX_M>(0);
                Mmad(whL0c, aW64, bH, mmWh64);
                SetFlag<HardEvent::M_FIX>(0);

                WaitFlag<HardEvent::M_FIX>(0);
                Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWhUb), whL0c, fixWh64);
                SetFlag<HardEvent::FIX_M>(0);
                SendLanes<kWhReady>();

                // Step 2: O64 = Q64 @ H while WH64 fixpipes to UB and AIV computes Z64!
                WaitFlag<HardEvent::FIX_M>(1);
                Mmad(oL0c, aQ64, bH, mmO64Init);
                SetFlag<HardEvent::M_MTE1>(0);

                // Load Aqk64 after WaitLanes<kHReady>() so top-right zero-init is guaranteed complete,
                // then release bank b for pair pi + 2!
                LoadData(aAqk64, L1b<bfloat16_t>(base + kBank64OffAqk),
                         LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
                SetFlag<HardEvent::MTE1_MTE2>(b);

                // Step 3: Wait Z64 in L1 on PIPE_MTE1, load Z64 -> bZ.
                WaitLanes<kZReady>();
                LoadData(bZ, zL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_M>(1);

                // Step 4: DH = K64^T @ Z64 -> Fixpipe & SendLanes<kDhReady> immediately!
                WaitFlag<HardEvent::FIX_M>(2);
                Mmad(dhL0c, aK64, bZ, mmDh64);
                SetFlag<HardEvent::M_FIX>(2);

                WaitFlag<HardEvent::M_FIX>(2);
                if constexpr (!SaveFullCache) {
                    Fixpipe<float, float, kFixNzUb>(Ub<float>(kDhUb), dhL0c, fixDhNz);
                } else {
                    Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kDhUb), dhL0c, fixDh);
                }
                SetFlag<HardEvent::FIX_M>(2);
                SendLanes<kDhReady>();

                // Step 5: O64 += Aqk64 @ Z64 while DH fixpipes to UB and AIV updates H!
                Mmad(oL0c, aAqk64, bZ, mmO64Acc);
                SetFlag<HardEvent::M_MTE1>(1);
                SetFlag<HardEvent::M_FIX>(1);

                // Step 6: Write 64 rows of O directly from L0C to TND output GM!
                WaitFlag<HardEvent::M_FIX>(1);
                GlobalTensor<bfloat16_t> outGm;
                const uint64_t outOff = (static_cast<uint64_t>(tok0 + c0 * kRows) * p.heads + head) * kDim;
                outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.output) + outOff);
                outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGm, oL0c, fixOut64);
                SetFlag<HardEvent::FIX_M>(1);
            }

            WaitFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_MTE1>(1);
            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::FIX_M>(2);
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
        }

        // Phase B: Tail 32-token loop for any remaining odd / partial chunk(s) [pairEnd, cEnd).
        if (pairEnd < cEnd) {
            SetFlag<HardEvent::MTE1_MTE2>(0);
            SetFlag<HardEvent::MTE1_MTE2>(1);
            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(2);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_MTE1>(1);

            WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchChunkL1(KcpCache32::ChunkBase(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, pairEnd), 0);
            SetFlag<HardEvent::MTE2_MTE1>(0);

            for (uint32_t chunk = pairEnd; chunk < cEnd; ++chunk) {
                const uint32_t b = (chunk - pairEnd) & 1U;
                const uint32_t base = kBankBaseL1 + b * kBankStrideL1;
                const uint32_t remaining = length - chunk * kRows;
                const uint32_t valid = remaining < kRows ? remaining : kRows;

                WaitFlag<HardEvent::MTE2_MTE1>(b);
                WaitFlag<HardEvent::M_MTE1>(0);
                LoadData(aW, L1b<bfloat16_t>(base + kBankOffW), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
                LoadData(aQ, L1b<bfloat16_t>(base + kBankOffQbar), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
                WaitFlag<HardEvent::M_MTE1>(1);
                LoadData(aAqk, L1b<bfloat16_t>(base + kBankOffAqk), LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
                LoadData(aKbar, L1b<bfloat16_t>(base + kBankOffKbar), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                SetFlag<HardEvent::MTE1_MTE2>(b);

                if (chunk + 1 < cEnd) {
                    const uint32_t nb = 1U - b;
                    WaitFlag<HardEvent::MTE1_MTE2>(nb);
                    PrefetchChunkL1(KcpCache32::ChunkBase(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, chunk + 1), nb);
                    SetFlag<HardEvent::MTE2_MTE1>(nb);
                }

                WaitLanes<kHReady>();
                LoadData(bH, hL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);

                WaitFlag<HardEvent::FIX_M>(0);
                Mmad(whL0c, aW, bH, mmWh);
                SetFlag<HardEvent::M_FIX>(0);

                WaitFlag<HardEvent::M_FIX>(0);
                Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWhUb), whL0c, fixWh);
                SetFlag<HardEvent::FIX_M>(0);
                SendLanes<kWhReady>();

                WaitFlag<HardEvent::FIX_M>(1);
                Mmad(oL0c, aQ, bH, mmOInit);
                SetFlag<HardEvent::M_MTE1>(0);

                WaitLanes<kZReady>();
                LoadData(bZ, zL1, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_M>(1);

                WaitFlag<HardEvent::FIX_M>(2);
                Mmad(dhL0c, aKbar, bZ, mmDh);
                SetFlag<HardEvent::M_FIX>(2);

                WaitFlag<HardEvent::M_FIX>(2);
                if constexpr (!SaveFullCache) {
                    Fixpipe<float, float, kFixNzUb>(Ub<float>(kDhUb), dhL0c, fixDhNz);
                } else {
                    Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kDhUb), dhL0c, fixDh);
                }
                SetFlag<HardEvent::FIX_M>(2);
                SendLanes<kDhReady>();

                Mmad(oL0c, aAqk, bZ, mmOAcc);
                SetFlag<HardEvent::M_MTE1>(1);
                SetFlag<HardEvent::M_FIX>(1);

                WaitFlag<HardEvent::M_FIX>(1);
                GlobalTensor<bfloat16_t> outGm;
                const uint64_t outOff = (static_cast<uint64_t>(tok0 + chunk * kRows) * p.heads + head) * kDim;
                outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.output) + outOff);
                outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOut;
                fixOut.nSize = kDim;
                fixOut.mSize = valid;
                fixOut.srcStride = kRows;
                fixOut.dstStride = p.heads * kDim;
                fixOut.params.ndNum = 1;
                fixOut.quantPre = QuantMode_t::F322BF16;
                Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGm, oL0c, fixOut);
                SetFlag<HardEvent::FIX_M>(1);
            }

            WaitFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_MTE1>(1);
            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::FIX_M>(2);
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
        }

        PipeBarrier<PIPE_ALL>();
    }
}

template<bool Cube = true, bool SaveRecomputeH0 = false>
__aicore__ __attribute__((noinline)) void RunDualStreamDualHead(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, uint32_t worker,
    [[maybe_unused]] uint32_t lane, uint32_t segment, [[maybe_unused]] bool initial,
    [[maybe_unused]] GM_ADDR outgoing = nullptr, [[maybe_unused]] GM_ADDR initStateBase = nullptr,
    uint32_t headBegin = 0U, uint32_t headEnd = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t tok0 = static_cast<uint32_t>(bounds[segment]);
    const uint32_t length = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    const uint32_t numPairs = chunks / 2U;
    if (numPairs == 0U || worker >= p.workers) {
        return;
    }
    const uint32_t hEnd = (headEnd != 0U) ? headEnd : p.heads;
    const uint32_t span = (hEnd > headBegin) ? (hEnd - headBegin) : 0U;
    const uint32_t fullIters = (worker < span) ? ((span - 1U - worker) / p.workers + 1U) : 0U;
    WindowForward<bfloat16_t> cfg;
    cfg.Init();
    for (uint32_t it = 0U; it + 1U < fullIters; it += 2U) {
        const uint32_t headA = headBegin + worker + it * p.workers;
        const uint32_t headB = headBegin + worker + (it + 1U) * p.workers;
        RunDualStreamCubeCore(p, cacheBase, tok0, headA, 0U, headB, 0U, numPairs);
        PipeBarrier<PIPE_ALL>();
        WaitLanes<kDsHReadyB>();
        PipeBarrier<PIPE_ALL>();
    }
}

template<bool Cube = true, bool SaveRecomputeH0 = false>
__aicore__ __attribute__((noinline)) void RunDualStreamSameHead(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, uint32_t worker,
    [[maybe_unused]] uint32_t lane, uint32_t segment, [[maybe_unused]] bool initial,
    [[maybe_unused]] GM_ADDR outgoing = nullptr, [[maybe_unused]] GM_ADDR initStateBase = nullptr,
    uint32_t headBegin = 0U, uint32_t headEnd = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t tok0 = static_cast<uint32_t>(bounds[segment]);
    const uint32_t length = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    const uint32_t hEnd = (headEnd != 0U) ? headEnd : p.heads;
    const uint32_t span = (hEnd > headBegin) ? (hEnd - headBegin) : 0U;
    if (chunks == 0U || worker >= span) {
        return;
    }
    const uint32_t head = headBegin + worker;
    const uint32_t fullChunks = length / kRows;
    uint32_t c0A = 0U, c1A = 0U;
    KcpCache32::TailSplitChunkRange(chunks, 2U, 0U, c0A, c1A);
    const uint32_t c0B = c1A;
    const uint32_t c1B = chunks;
    const uint32_t pairsA = (c1A - c0A) / 2U;
    const uint32_t pairCapB = c1B < fullChunks ? c1B : fullChunks;
    const uint32_t pairEndB = c0B + ((pairCapB > c0B ? (pairCapB - c0B) : 0U) & ~1U);
    const uint32_t pairsB = (pairEndB - c0B) / 2U;
    const uint32_t numDual = pairsA < pairsB ? pairsA : pairsB;

    RunDualStreamCubeCore(p, cacheBase, tok0, head, c0A, head, c0B, numDual);

    const uint32_t remB = c0B + numDual * 2U;
    if (remB < c1B) {
        const uint32_t remPairs = (pairEndB - remB) / 2U;
        const auto aW64 = L0a<bfloat16_t>(kAW64L0a);
        const auto aQ64 = L0a<bfloat16_t>(kAQ64L0a);
        const auto aAqk64 = L0a<bfloat16_t>(kAAqk64L0a);
        const auto aK64 = L0a<bfloat16_t>(kAK64L0a);
        const auto aW = L0a<bfloat16_t>(kAWL0a);
        const auto aQ = L0a<bfloat16_t>(kAQL0a);
        const auto aAqk = L0a<bfloat16_t>(kAAqkL0a);
        const auto aKbar = L0a<bfloat16_t>(kAKbarL0a);
        const auto bH = L0b<bfloat16_t>(kBHL0b);
        const auto bZ = L0b<bfloat16_t>(kBZL0b);
        const auto whL0c = L0c<float>(kWhL0c);
        const auto oL0c = L0c<float>(kOL0c);
        const auto dhL0c = L0c<float>(kDhL0c);
        const auto hL1 = L1b<bfloat16_t>(kHL1);
        const auto zL1 = L1b<bfloat16_t>(kZL1);
        MmadParams mmWh64{kPairRows, kDim, kDim, 0, false, true}; mmWh64.disableGemv = true;
        MmadParams mmO64Init{kPairRows, kDim, kDim, 0, false, true}; mmO64Init.disableGemv = true;
        MmadParams mmDh64{kDim, kDim, kPairRows, 0, false, true}; mmDh64.disableGemv = true;
        MmadParams mmO64Acc{kPairRows, kDim, kPairRows, 0, false, false}; mmO64Acc.disableGemv = true;
        MmadParams mmWh{kRows, kDim, kDim, 0, false, true}; mmWh.disableGemv = true;
        MmadParams mmOInit{kRows, kDim, kDim, 0, false, true}; mmOInit.disableGemv = true;
        MmadParams mmDh{kDim, kDim, kRows, 0, false, true}; mmDh.disableGemv = true;
        MmadParams mmOAcc{kRows, kDim, kRows, 0, false, false}; mmOAcc.disableGemv = true;
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWh64;
        fixWh64.nSize = kDim; fixWh64.mSize = kPairRows; fixWh64.srcStride = kPairRows; fixWh64.dstStride = kDim;
        fixWh64.params.ndNum = 1; fixWh64.dualDstCtl = 1; fixWh64.subBlockId = false;
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWh;
        fixWh.nSize = kDim; fixWh.mSize = kRows; fixWh.srcStride = kRows; fixWh.dstStride = kDim;
        fixWh.params.ndNum = 1; fixWh.dualDstCtl = 1; fixWh.subBlockId = false;
        FixpipeParamsArch3510<CO2Layout::NZ> fixDh;
        fixDh.nSize = kDim; fixDh.mSize = kDim; fixDh.srcStride = kDim; fixDh.dstStride = kDim << 3;
        fixDh.quantPre = QuantMode_t::NoQuant; fixDh.dualDstCtl = 1; fixDh.subBlockId = false;
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOut64;
        fixOut64.nSize = kDim; fixOut64.mSize = kPairRows; fixOut64.srcStride = kPairRows;
        fixOut64.dstStride = p.heads * kDim; fixOut64.params.ndNum = 1; fixOut64.quantPre = QuantMode_t::F322BF16;

        if (remPairs > 0U) {
            SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
            SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(2);
            SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_MTE1>(1);
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchPairL1(cacheBase, p.CacheHeads(), p.prepareCacheChunks, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), remB, 0U);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            for (uint32_t pi = 0; pi < remPairs; ++pi) {
                const uint32_t c0 = remB + pi * 2U;
                const uint32_t b = pi & 1U;
                const uint32_t base = kBankBaseL1 + b * kBankStrideL1;
                WaitFlag<HardEvent::MTE2_MTE1>(b);
                WaitFlag<HardEvent::M_MTE1>(0);
                LoadData(aW64, L1b<bfloat16_t>(base + kBank64OffW), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
                LoadData(aQ64, L1b<bfloat16_t>(base + kBank64OffQbar), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
                WaitFlag<HardEvent::M_MTE1>(1);
                LoadData(aK64, L1b<bfloat16_t>(base + kBank64OffKbar), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
                if (pi + 1U < remPairs) {
                    const uint32_t nb = 1U - b;
                    WaitFlag<HardEvent::MTE1_MTE2>(nb);
                    PrefetchPairL1(cacheBase, p.CacheHeads(), p.prepareCacheChunks, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), c0 + 2U, nb);
                    SetFlag<HardEvent::MTE2_MTE1>(nb);
                }
                WaitLanes<kHReady>();
                LoadData(bH, hL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
                SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::FIX_M>(0); Mmad(whL0c, aW64, bH, mmWh64); SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::M_FIX>(0); Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWhUb), whL0c, fixWh64);
                SetFlag<HardEvent::FIX_M>(0); SendLanes<kWhReady>();
                WaitFlag<HardEvent::FIX_M>(1); Mmad(oL0c, aQ64, bH, mmO64Init); SetFlag<HardEvent::M_MTE1>(0);
                LoadData(aAqk64, L1b<bfloat16_t>(base + kBank64OffAqk), LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
                SetFlag<HardEvent::MTE1_MTE2>(b);
                WaitLanes<kZReady>();
                LoadData(bZ, zL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
                SetFlag<HardEvent::MTE1_M>(1); WaitFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(2); Mmad(dhL0c, aK64, bZ, mmDh64); SetFlag<HardEvent::M_FIX>(2);
                WaitFlag<HardEvent::M_FIX>(2); Fixpipe<float, float, kFixNzUb>(Ub<float>(kDhUb), dhL0c, fixDh);
                SetFlag<HardEvent::FIX_M>(2); SendLanes<kDhReady>();
                Mmad(oL0c, aAqk64, bZ, mmO64Acc); SetFlag<HardEvent::M_MTE1>(1); SetFlag<HardEvent::M_FIX>(1);
                WaitFlag<HardEvent::M_FIX>(1);
                GlobalTensor<bfloat16_t> outGm;
                outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.output) + (static_cast<uint64_t>(tok0 + c0 * kRows) * p.heads + head) * kDim);
                outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGm, oL0c, fixOut64);
                SetFlag<HardEvent::FIX_M>(1);
            }
            WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(1);
            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::FIX_M>(2);
            WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        }
        if (pairEndB < c1B) {
            SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
            SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(2);
            SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_MTE1>(1);
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchChunkL1(KcpCache32::ChunkBase(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, pairEndB), 0U);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            for (uint32_t chunk = pairEndB; chunk < c1B; ++chunk) {
                const uint32_t b = (chunk - pairEndB) & 1U;
                const uint32_t base = kBankBaseL1 + b * kBankStrideL1;
                const uint32_t remaining = length - chunk * kRows;
                const uint32_t valid = remaining < kRows ? remaining : kRows;
                WaitFlag<HardEvent::MTE2_MTE1>(b);
                WaitFlag<HardEvent::M_MTE1>(0);
                LoadData(aW, L1b<bfloat16_t>(base + kBankOffW), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
                LoadData(aQ, L1b<bfloat16_t>(base + kBankOffQbar), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
                WaitFlag<HardEvent::M_MTE1>(1);
                LoadData(aAqk, L1b<bfloat16_t>(base + kBankOffAqk), LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
                LoadData(aKbar, L1b<bfloat16_t>(base + kBankOffKbar), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                SetFlag<HardEvent::MTE1_MTE2>(b);
                if (chunk + 1U < c1B) {
                    const uint32_t nb = 1U - b;
                    WaitFlag<HardEvent::MTE1_MTE2>(nb);
                    PrefetchChunkL1(KcpCache32::ChunkBase(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, chunk + 1U), nb);
                    SetFlag<HardEvent::MTE2_MTE1>(nb);
                }
                WaitLanes<kHReady>();
                LoadData(bH, hL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
                SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::FIX_M>(0); Mmad(whL0c, aW, bH, mmWh); SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::M_FIX>(0); Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWhUb), whL0c, fixWh);
                SetFlag<HardEvent::FIX_M>(0); SendLanes<kWhReady>();
                WaitFlag<HardEvent::FIX_M>(1); Mmad(oL0c, aQ, bH, mmOInit); SetFlag<HardEvent::M_MTE1>(0);
                WaitLanes<kZReady>();
                LoadData(bZ, zL1, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                SetFlag<HardEvent::MTE1_M>(1); WaitFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(2); Mmad(dhL0c, aKbar, bZ, mmDh); SetFlag<HardEvent::M_FIX>(2);
                WaitFlag<HardEvent::M_FIX>(2); Fixpipe<float, float, kFixNzUb>(Ub<float>(kDhUb), dhL0c, fixDh);
                SetFlag<HardEvent::FIX_M>(2); SendLanes<kDhReady>();
                Mmad(oL0c, aAqk, bZ, mmOAcc); SetFlag<HardEvent::M_MTE1>(1); SetFlag<HardEvent::M_FIX>(1);
                WaitFlag<HardEvent::M_FIX>(1);
                GlobalTensor<bfloat16_t> outGm;
                outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.output) + (static_cast<uint64_t>(tok0 + chunk * kRows) * p.heads + head) * kDim);
                outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixOut;
                fixOut.nSize = kDim; fixOut.mSize = static_cast<uint16_t>(valid); fixOut.srcStride = kRows;
                fixOut.dstStride = p.heads * kDim; fixOut.params.ndNum = 1; fixOut.quantPre = QuantMode_t::F322BF16;
                Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(outGm, oL0c, fixOut);
                SetFlag<HardEvent::FIX_M>(1);
            }
            WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(1);
            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::FIX_M>(2);
            WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

#elif defined(__DAV_C310_VEC__)

template<typename T>
__aicore__ inline LocalTensor<T> TileUb(uint32_t bytes, uint32_t elems)
{
    return LocalTensor<T>(TPosition::VECCALC, bytes, elems);
}

template<Flag Id>
__aicore__ inline void WaitCube()
{
    CrossCoreWaitFlag<4, PIPE_V>(Id);
}

template<Flag Id>
__aicore__ inline void SendCube()
{
    CrossCoreSetFlag<4, PIPE_MTE3>(Id);
}

__aicore__ inline void PrefetchPairUb(
    GM_ADDR cacheBase, uint32_t head, uint32_t cacheChunks, uint32_t c0, uint32_t bank, uint32_t lane)
{
    const uint32_t base = kPrefetchBaseUb + bank * kPrefetchStrideUb;
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0);
    GM_ADDR pU = (lane == 0) ? p0 : KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 1);
    GlobalTensor<bfloat16_t> uGm;
    GlobalTensor<float> dGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pU + KcpCache32::kOffU));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p0 + KcpCache32::kOffDecay));
    DataCopy(TileUb<bfloat16_t>(base + kPrefetchOffU, kRows * kDim), uGm, kRows * kDim);
    DataCopy(TileUb<float>(base + kPrefetchOffD, kLaneRows), dGm[lane * kLaneRows], kLaneRows);
}

__aicore__ inline void PrefetchChunkUb(GM_ADDR chunkCache, uint32_t bank, uint32_t lane)
{
    const uint32_t base = kPrefetchBaseUb + bank * kPrefetchStrideUb;
    GlobalTensor<bfloat16_t> uGm;
    GlobalTensor<float> dGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCache + KcpCache32::kOffU));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(chunkCache + KcpCache32::kOffDecay));
    DataCopy(TileUb<bfloat16_t>(base + kPrefetchOffU, kHalfRows * kDim),
             uGm[lane * kHalfRows * kDim], kHalfRows * kDim);
    DataCopy(TileUb<float>(base + kPrefetchOffD, kLaneRows),
             dGm[lane * kLaneRows], kLaneRows);
}

__aicore__ inline void StoreInitStateH0At(
    const KcpShmem::GatherForward& p, uint32_t head, uint32_t lane, uint32_t src, uint32_t scratch)
{
    auto h = TileUb<float>(src, kLaneRows * kDim);
    GlobalTensor<float> h0Gm;
    h0Gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    if (!p.stateVFirst) {
        h0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.caches.h0) +
                             static_cast<uint64_t>(head) * kDim * kDim + lane * kLaneRows * kDim);
        PipeBarrier<PIPE_ALL>();
        DataCopy(h0Gm, h, kLaneRows * kDim);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    h0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.caches.h0) +
                         static_cast<uint64_t>(head) * kDim * kDim + lane * kLaneRows);
    auto trans = TileUb<float>(scratch, kLaneRows * kDim);
    PipeBarrier<PIPE_ALL>();
    TransposeHalfStateNdFp32(reinterpret_cast<__ubuf__ float*>(trans.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ float*>(h.GetPhyAddr()));
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    const DataCopyParams vkFp32{static_cast<uint16_t>(kDim), static_cast<uint16_t>(kLaneRows * sizeof(float) / 32U),
                                0U, static_cast<uint16_t>(kLaneRows * sizeof(float) / 32U)};
    DataCopy(h0Gm, trans, vkFp32);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreInitStateH0(const KcpShmem::GatherForward& p, uint32_t head, uint32_t lane)
{
    // kDhUb [32, 64) KiB is dead before chunk 0.
    StoreInitStateH0At(p, head, lane, kHUb, kDhUb);
}

// Wave 72A: Launch async MTE3 write of caches.h AFTER SendCube<kHReady>() so 16 KiB export
// overlaps with Cube WH/dH. Uses dedicated MTE3_V(2)/V_MTE3(2) (avoiding ComputeZAndPublish MTE3_V(1))
// and dedicated kHTransUb [158, 174) KiB (avoiding kDhUb alias when stateVFirst=true).
__aicore__ inline bool StoreChunkStateH(const KcpShmem::GatherForward& p, uint32_t head, uint32_t chunk, uint32_t lane)
{
    if (p.caches.h == nullptr || chunk >= p.caches.chunks) {
        return false;
    }
    const uint64_t matrix = static_cast<uint64_t>(chunk) * p.heads + head;
    auto hNd = TileUb<bfloat16_t>(kHNdUb, kLaneRows * kDim);
    GlobalTensor<bfloat16_t> hGm;
    // Keep CACHE_MODE_DISABLE for both contiguous (!stateVFirst) and cross-lane 128B interleaved
    // (stateVFirst) writes; CACHE_MODE_NORMAL on stateVFirst causes cross-lane L2 false sharing.
    hGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    if (!p.stateVFirst) {
        hGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.caches.h) +
                            matrix * kDim * kDim + lane * kLaneRows * kDim);
        DataCopy(hGm, hNd, kLaneRows * kDim);
        SetFlag<HardEvent::MTE3_V>(2);
        return true;
    }
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.caches.h) +
                        matrix * kDim * kDim + lane * kLaneRows);
    // Read kHPackUb (NZ16, RAR-safe with concurrent MTE3 UB->L1) via pure-register 16x16 vintlv
    // butterfly, eliminating TransposeHalfStateNdBf16's 64-way UB Gather bank-conflict cliff (-65%).
    auto hPack = TileUb<bfloat16_t>(kHPackUb, kLaneRows * kDim);
    auto trans = TileUb<bfloat16_t>(kHTransUb, kLaneRows * kDim);
    PipeBarrier<PIPE_V>();
    TransposeHalfStateNz16ToNdBf16(reinterpret_cast<__ubuf__ uint16_t*>(trans.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ uint16_t*>(hPack.GetPhyAddr()));
    SetFlag<HardEvent::V_MTE3>(2);
    WaitFlag<HardEvent::V_MTE3>(2);
    const DataCopyParams vkBf16{static_cast<uint16_t>(kDim), static_cast<uint16_t>(kLaneRows * sizeof(bfloat16_t) / 32U),
                                0U, static_cast<uint16_t>(kLaneRows * sizeof(bfloat16_t) / 32U)};
    DataCopy(hGm, trans, vkBf16);
    SetFlag<HardEvent::MTE3_V>(2);
    return true;
}

// Wave 72A: Launch async MTE3 write of caches.vNew AFTER SendCube<kZReady>() so 4 KiB export
// overlaps with Cube dH/O. Uses dedicated MTE3_V(1) (disjoint from StoreChunkStateH MTE3_V(2))
// with +0 B UB (kZNdUb [153, 157) KiB stays live until next ComputeZAndPublish).
__aicore__ inline bool StoreChunkVNew(
    const KcpShmem::GatherForward& p, uint32_t head, uint32_t tok0, uint32_t length,
    uint32_t chunk, uint32_t lane)
{
    if (p.caches.vNew == nullptr) {
        return false;
    }
    const uint32_t rowBase = chunk * kRows + lane * kHalfRows;
    const uint32_t validRows = (rowBase < length)
        ? ((length - rowBase < kHalfRows) ? (length - rowBase) : kHalfRows) : 0U;
    if (validRows == 0U) {
        return false;
    }
    GlobalTensor<bfloat16_t> vNewGm;
    vNewGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.caches.vNew) +
                           (static_cast<uint64_t>(head) * p.tokens + tok0 + rowBase) * kDim);
    vNewGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    DataCopy(vNewGm, TileUb<bfloat16_t>(kZNdUb, kHalfRows * kDim), validRows * kDim);
    SetFlag<HardEvent::MTE3_V>(1);
    return true;
}


__aicore__ inline void CopyUbFloat(uint32_t dstOff, uint32_t srcOff, uint32_t elems)
{
    auto dst = TileUb<float>(dstOff, elems);
    auto src = TileUb<float>(srcOff, elems);
    auto* dPtr = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
    auto* sPtr = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0; i < static_cast<uint16_t>(elems / 64U); ++i) {
            RegTensor<float> v;
            DataCopy(v, sPtr + i * 64U);
            DataCopy(dPtr + i * 64U, v, fp32);
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ConvertStateNdToNz(uint32_t dstNzOff, uint32_t srcNdOff)
{
    auto dst = TileUb<float>(dstNzOff, kLaneRows * kDim);
    auto src = TileUb<float>(srcNdOff, kLaneRows * kDim);
    auto* dPtr = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
    auto* sPtr = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
    __VEC_SCOPE__ {
        uint32_t cnt = 16U;
        MaskReg m16 = UpdateMask<float>(cnt);
        for (uint16_t st = 0; st < static_cast<uint16_t>(kDim / 16U); ++st) {
            const uint32_t stBase = static_cast<uint32_t>(st) * kLaneRows * 16U;
            const uint32_t colBase = static_cast<uint32_t>(st) * 16U;
            for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
                RegTensor<float> v;
                DataCopy(v, sPtr + row * kDim + colBase);
                DataCopy(dPtr + stBase + row * 16U, v, m16);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ConvertStateNzToNd(uint32_t dstNdOff, uint32_t srcNzOff)
{
    auto dst = TileUb<float>(dstNdOff, kLaneRows * kDim);
    auto src = TileUb<float>(srcNzOff, kLaneRows * kDim);
    auto* dPtr = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
    auto* sPtr = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
    __VEC_SCOPE__ {
        uint32_t cnt = 16U;
        MaskReg m16 = UpdateMask<float>(cnt);
        for (uint16_t st = 0; st < static_cast<uint16_t>(kDim / 16U); ++st) {
            const uint32_t stBase = static_cast<uint32_t>(st) * kLaneRows * 16U;
            const uint32_t colBase = static_cast<uint32_t>(st) * 16U;
            for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
                RegTensor<float> v;
                DataCopy(v, sPtr + stBase + row * 16U);
                DataCopy(dPtr + row * kDim + colBase, v, m16);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void PackStateNzAtToL1(uint32_t hUbOff, uint32_t hPackOff, uint32_t hL1Off, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto hUb = TileUb<float>(hUbOff, kLaneRows * kDim);
    auto packed = TileUb<bfloat16_t>(hPackOff, kLaneRows * kDim);
    auto* src = reinterpret_cast<__ubuf__ float*>(hUb.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t blk = 0; blk < static_cast<uint16_t>((kLaneRows * kDim) / 128U); ++blk) {
            RegTensor<float> even, odd;
            RegTensor<bfloat16_t> lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, src + blk * 128U);
            Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy(dst + blk * 128U, lo, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    auto nz = L1b(hL1Off).ReinterpretCast<bfloat16_t>();
    const DataCopyParams move{kDim / stripe, kLaneRows, 0, kLaneRows};
    DataCopy(nz[lane * kLaneRows * stripe], packed, move);
}

template<bool PublishNext, bool UnpackToNd = false>
__aicore__ inline void UpdateStateNzAtAndMaybePack(uint32_t hUbOff, uint32_t dhUbOff, uint32_t dUbOff,
                                                   uint32_t hPackOff, uint32_t hL1Off, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto h = TileUb<float>(hUbOff, kLaneRows * kDim);
    auto dh = TileUb<float>(dhUbOff, kLaneRows * kDim);
    auto d = TileUb<float>(dUbOff, kLaneRows);
    auto packed = TileUb<bfloat16_t>(hPackOff, kLaneRows * kDim);
    auto* hUb = reinterpret_cast<__ubuf__ float*>(h.GetPhyAddr());
    auto* dhUb = reinterpret_cast<__ubuf__ float*>(dh.GetPhyAddr());
    auto* dUb = reinterpret_cast<__ubuf__ float*>(d.GetPhyAddr());
    auto* nzUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    auto* storeUb = UnpackToNd ? dhUb : hUb;
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t j = 0; j < static_cast<uint16_t>(kLaneRows / 16U); ++j) {
            RegTensor<float> g1, g2;
            DataCopy<float, LoadDist::DIST_E2B_B32>(g1, dUb + j * 16U);
            DataCopy<float, LoadDist::DIST_E2B_B32>(g2, dUb + j * 16U + 8U);
            for (uint16_t st = 0; st < static_cast<uint16_t>(kDim / stripe); ++st) {
                const uint32_t off = st * (kLaneRows * stripe) + j * (16U * stripe);
                RegTensor<float> even, odd, dEven, dOdd;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, hUb + off);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dhUb + off);
                AscendC::Reg::MulAddDst(dEven, even, g1, fp32);
                AscendC::Reg::MulAddDst(dOdd, odd, g1, fp32);
                DataCopy<float, StoreDist::DIST_INTLV_B32>(storeUb + off, dEven, dOdd, fp32);
                if constexpr (PublishNext) {
                    RegTensor<bfloat16_t> lo, hi;
                    Cast<bfloat16_t, float, f2bfZero>(lo, dEven, fp32);
                    Cast<bfloat16_t, float, f2bfOne>(hi, dOdd, fp32);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                    DataCopy(nzUb + off, lo, bf16);
                }
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, hUb + off + 128U);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dhUb + off + 128U);
                AscendC::Reg::MulAddDst(dEven, even, g2, fp32);
                AscendC::Reg::MulAddDst(dOdd, odd, g2, fp32);
                DataCopy<float, StoreDist::DIST_INTLV_B32>(storeUb + off + 128U, dEven, dOdd, fp32);
                if constexpr (PublishNext) {
                    RegTensor<bfloat16_t> lo, hi;
                    Cast<bfloat16_t, float, f2bfZero>(lo, dEven, fp32);
                    Cast<bfloat16_t, float, f2bfOne>(hi, dOdd, fp32);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                    DataCopy(nzUb + off + 128U, lo, bf16);
                }
            }
        }
    }
    if constexpr (UnpackToNd) {
        PipeBarrier<PIPE_V>();
        ConvertStateNzToNd(hUbOff, dhUbOff);
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1b(hL1Off).ReinterpretCast<bfloat16_t>();
        const DataCopyParams move{kDim / stripe, kLaneRows, 0, kLaneRows};
        DataCopy(nz[lane * kLaneRows * stripe], packed, move);
    }
}

template<bool SaveFullCache = false>
__aicore__ inline void PackStateToL1(
    const KcpShmem::GatherForward& p, uint32_t head, uint32_t chunk, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto hUb = TileUb<float>(kHUb, kLaneRows * kDim);
    auto packed = TileUb<bfloat16_t>(kHPackUb, kLaneRows * kDim);
    auto* src = reinterpret_cast<__ubuf__ float*>(hUb.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    auto* ndDst = reinterpret_cast<__ubuf__ bfloat16_t*>(TileUb<bfloat16_t>(kHNdUb, kLaneRows * kDim).GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
            RegTensor<float> even, odd;
            RegTensor<bfloat16_t> lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, src + row * kDim);
            Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                dst + row * stripe, lo, kLaneRows, bf16);
            if constexpr (SaveFullCache) {
                DataCopy(ndDst + row * kDim, lo, bf16);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    auto nz = L1b(kHL1).ReinterpretCast<bfloat16_t>();
    const DataCopyParams move{kDim / stripe, kLaneRows, 0, kLaneRows};
    DataCopy(nz[lane * kLaneRows * stripe], packed, move);
    (void)p;
    (void)head;
    (void)chunk;
}

__aicore__ inline void ComputeZ64AndPublish(uint32_t bank, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    const uint32_t uOff = kPrefetchBaseUb + bank * kPrefetchStrideUb + kPrefetchOffU;
    auto wh = TileUb<float>(kWhUb, kRows * kDim);
    auto u = TileUb<bfloat16_t>(uOff, kRows * kDim);
    auto packed = TileUb<bfloat16_t>(kZPackUb, (kRows + 1U) * kDim);
    auto* whUb = reinterpret_cast<__ubuf__ float*>(wh.GetPhyAddr());
    auto* uUb = reinterpret_cast<__ubuf__ bfloat16_t*>(u.GetPhyAddr());
    auto* dstUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kRows); ++row) {
            RegTensor<float> whEven, whOdd, uEven, uOdd;
            RegTensor<bfloat16_t> uVec, lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(whEven, whOdd, whUb + row * kDim);
            DataCopy(uVec, uUb + row * kDim);
            Cast<float, bfloat16_t, bf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, bf2fOne>(uOdd, uVec, bf16);
            Sub(uEven, uEven, whEven, fp32);
            Sub(uOdd, uOdd, whOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                dstUb + row * stripe, lo, kRows + 1, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    auto l1 = L1b(kZL1).ReinterpretCast<bfloat16_t>();
    const DataCopyParams write{kDim / stripe, kRows, 1, kRows};
    DataCopy(l1[lane * kRows * stripe], packed, write);
}

template<bool SaveFullCache = false>
__aicore__ inline void ComputeZAndPublish(
    const KcpShmem::GatherForward& p, uint32_t head, uint32_t tok0, uint32_t length,
    uint32_t chunk, uint32_t bank, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    const uint32_t uOff = kPrefetchBaseUb + bank * kPrefetchStrideUb + kPrefetchOffU;
    auto wh = TileUb<float>(kWhUb, kHalfRows * kDim);
    auto u = TileUb<bfloat16_t>(uOff, kHalfRows * kDim);
    auto packed = TileUb<bfloat16_t>(kZPackUb, (kHalfRows + 1U) * kDim);
    auto* whUb = reinterpret_cast<__ubuf__ float*>(wh.GetPhyAddr());
    auto* uUb = reinterpret_cast<__ubuf__ bfloat16_t*>(u.GetPhyAddr());
    auto* dstUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    auto* ndDst = reinterpret_cast<__ubuf__ bfloat16_t*>(TileUb<bfloat16_t>(kZNdUb, kHalfRows * kDim).GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kHalfRows); ++row) {
            RegTensor<float> whEven, whOdd, uEven, uOdd;
            RegTensor<bfloat16_t> uVec, lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(whEven, whOdd, whUb + row * kDim);
            DataCopy(uVec, uUb + row * kDim);
            Cast<float, bfloat16_t, bf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, bf2fOne>(uOdd, uVec, bf16);
            Sub(uEven, uEven, whEven, fp32);
            Sub(uOdd, uOdd, whOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                dstUb + row * stripe, lo, kHalfRows + 1, bf16);
            if constexpr (SaveFullCache) {
                DataCopy(ndDst + row * kDim, lo, bf16);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    auto l1 = L1b(kZL1).ReinterpretCast<bfloat16_t>();
    const DataCopyParams write{kDim / stripe, kHalfRows, 1, kHalfRows};
    DataCopy(l1[lane * kHalfRows * stripe], packed, write);
    (void)p;
    (void)head;
    (void)tok0;
    (void)length;
    (void)chunk;
}

template<bool PublishNext, bool SaveFullCache = false>
__aicore__ inline void UpdateStateAndMaybePack(
    const KcpShmem::GatherForward& p, uint32_t head, uint32_t nextChunk, uint32_t bank, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    const uint32_t dOff = kPrefetchBaseUb + bank * kPrefetchStrideUb + kPrefetchOffD;
    auto h = TileUb<float>(kHUb, kLaneRows * kDim);
    auto dh = TileUb<float>(kDhUb, kLaneRows * kDim);
    auto d = TileUb<float>(dOff, kLaneRows);
    auto packed = TileUb<bfloat16_t>(kHPackUb, kLaneRows * kDim);
    auto* hUb = reinterpret_cast<__ubuf__ float*>(h.GetPhyAddr());
    auto* dhUb = reinterpret_cast<__ubuf__ float*>(dh.GetPhyAddr());
    auto* dUb = reinterpret_cast<__ubuf__ float*>(d.GetPhyAddr());
    auto* nzUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    auto* ndUb = reinterpret_cast<__ubuf__ bfloat16_t*>(TileUb<bfloat16_t>(kHNdUb, kLaneRows * kDim).GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
            RegTensor<float> scale, even, odd, dEven, dOdd;
            DataCopy<float, LoadDist::DIST_BRC_B32>(scale, dUb + row);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, hUb + row * kDim);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dhUb + row * kDim);
            Mul(even, even, scale, fp32);
            Mul(odd, odd, scale, fp32);
            Add(even, even, dEven, fp32);
            Add(odd, odd, dOdd, fp32);
            DataCopy<float, StoreDist::DIST_INTLV_B32>(hUb + row * kDim, even, odd, fp32);
            if constexpr (PublishNext) {
                RegTensor<bfloat16_t> lo, hi;
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    nzUb + row * stripe, lo, kLaneRows, bf16);
                if constexpr (SaveFullCache) {
                    DataCopy(ndUb + row * kDim, lo, bf16);
                }
            }
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1b(kHL1).ReinterpretCast<bfloat16_t>();
        const DataCopyParams move{kDim / stripe, kLaneRows, 0, kLaneRows};
        DataCopy(nz[lane * kLaneRows * stripe], packed, move);
    }
    (void)p;
    (void)head;
    (void)nextChunk;
}

__aicore__ inline void StoreFinalState(const KcpShmem::GatherForward& p, uint32_t segment, uint32_t head, uint32_t lane)
{
    auto h = TileUb<float>(kHUb, kLaneRows * kDim);
    const uint64_t fh = static_cast<uint64_t>(segment) * p.heads + head;
    GlobalTensor<float> fstate;
    if (!p.stateVFirst) {
        fstate.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.finalState) +
                               fh * kDim * kDim + lane * kLaneRows * kDim);
        PipeBarrier<PIPE_ALL>();
        DataCopy(fstate, h, kLaneRows * kDim);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    fstate.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.finalState) +
                           fh * kDim * kDim + lane * kLaneRows);
    // Safe in both single-stream (kHPackUb+kWhUb dead at segment end) and dual/3-head (kDsDhUbA [64, 96) KiB dead while kDsHUbA [32, 64) stays live).
    auto trans = TileUb<float>(kDsDhUbA, kLaneRows * kDim);
    PipeBarrier<PIPE_ALL>();
    TransposeHalfStateNdFp32(reinterpret_cast<__ubuf__ float*>(trans.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ float*>(h.GetPhyAddr()));
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    const DataCopyParams vkFp32{static_cast<uint16_t>(kDim), static_cast<uint16_t>(kLaneRows * sizeof(float) / 32U),
                                0U, static_cast<uint16_t>(kLaneRows * sizeof(float) / 32U)};
    DataCopy(fstate, trans, vkFp32);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void EmitEndState(
    const KcpShmem::GatherForward& p, uint32_t segment, uint32_t head, uint32_t lane,
    bool writeEndState, GM_ADDR outgoing)
{
    if (writeEndState && p.saveFinal) {
        StoreFinalState(p, segment, head, lane);
    }
    if (writeEndState && outgoing != nullptr) {
        GlobalTensor<float> outStateGm;
        outStateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outgoing) +
                                   static_cast<uint64_t>(head) * kDim * kDim + lane * kLaneRows * kDim);
        outStateGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        PipeBarrier<PIPE_ALL>();
        DataCopy(outStateGm, TileUb<float>(kHUb, kLaneRows * kDim), kLaneRows * kDim);
        PipeBarrier<PIPE_ALL>();
    }
}

template<bool Cube = false, bool SkipTail = false, bool TailSlicesOnly = false, bool SaveFullCache = false>
__aicore__ __attribute__((noinline)) void Run(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, uint32_t worker,
    uint32_t lane, uint32_t segment, bool initial, GM_ADDR outgoing = nullptr,
    GM_ADDR initStateBase = nullptr,
    uint32_t waveHeadBegin = 0U, uint32_t waveHeadEnd = 0U, uint32_t splitP = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t tok0 = static_cast<uint32_t>(bounds[segment]);
    const uint32_t length = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    if (chunks == 0) {
        return;
    }
    const uint32_t fullChunks = length / kRows;
    const bool customSubWave = TailSlicesOnly && (splitP > 1U);
    const bool waveMode = !TailSlicesOnly && (waveHeadEnd != 0U);
    const uint32_t pSplit = customSubWave ? splitP
        : (waveMode ? 1U : KcpCache32::TailSplitGroup(p.heads, p.workers, chunks));
    if constexpr (TailSlicesOnly) {
        if (pSplit <= 1U) {
            return;
        }
    }
    const uint32_t hBase = customSubWave ? waveHeadBegin
        : (waveMode ? waveHeadEnd
           : ((pSplit > 1U && (SkipTail || TailSlicesOnly)) ? (p.heads / p.workers) * p.workers : p.heads));
    const uint32_t tailHeads = customSubWave ? (waveHeadEnd - waveHeadBegin)
        : (waveMode ? 0U : (p.heads - hBase));

    const uint32_t waveCount = waveMode ? (waveHeadEnd - waveHeadBegin) : hBase;
    const uint32_t fullIters = (!TailSlicesOnly && worker < waveCount) ? ((waveCount - 1U - worker) / p.workers + 1U) : 0U;
    const uint32_t tailIdx = worker / pSplit;
    const uint32_t subId = worker % pSplit;
    const uint32_t hasTailIter = (!waveMode && TailSlicesOnly && tailIdx < tailHeads) ? 1U : 0U;
    const uint32_t totalIters = fullIters + hasTailIter;
    for (uint32_t it = 0; it < totalIters; ++it) {
        uint32_t head = 0, cBegin = 0, cEnd = chunks;
        GM_ADDR h0Src = nullptr;
        bool writeEndState = true;
        if (it < fullIters) {
            head = (waveMode ? waveHeadBegin : 0U) + worker + it * p.workers;
            h0Src = initial
                ? (initStateBase != nullptr
                       ? (initStateBase + static_cast<uint64_t>(head) * KcpShmem::kState)
                       : p.State(head))
                : nullptr;
        } else {
            head = hBase + tailIdx;
            KcpCache32::TailSplitChunkRange(chunks, pSplit, subId, cBegin, cEnd);
            h0Src = KcpCache32::TailSubInitStateAddr(
                cacheBase, p.CacheHeads(), p.prepareCacheChunks, p.workers, tailIdx * pSplit + subId);
            writeEndState = (subId + 1U == pSplit);
        }
        const uint32_t pairCap = cEnd < fullChunks ? cEnd : fullChunks;
        const uint32_t pairEnd = SaveFullCache ? cBegin : (cBegin + ((pairCap > cBegin ? (pairCap - cBegin) : 0U) & ~1U));
        const uint32_t numPairs = (pairEnd - cBegin) / 2U;

        // Load initial state H0 into kHUb (NZ when !SaveFullCache) and publish BF16 NZ to kHL1.
        auto h = TileUb<float>(kHUb, kLaneRows * kDim);
        const bool needSaveH0 = (p.caches.h0 != nullptr && segment == 0U && (!TailSlicesOnly || subId == 0U));
        if (h0Src != nullptr) {
            GlobalTensor<float> h0Gm;
            h0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h0Src) + lane * kLaneRows * kDim);
            h0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            if constexpr (!SaveFullCache) {
                if (needSaveH0) {
                    DataCopy(h, h0Gm, kLaneRows * kDim);
                    PipeBarrier<PIPE_ALL>();
                    StoreInitStateH0(p, head, lane);
                    CopyUbFloat(kDhUb, kHUb, kLaneRows * kDim);
                    ConvertStateNdToNz(kHUb, kDhUb);
                } else {
                    DataCopy(TileUb<float>(kDhUb, kLaneRows * kDim), h0Gm, kLaneRows * kDim);
                    PipeBarrier<PIPE_ALL>();
                    ConvertStateNdToNz(kHUb, kDhUb);
                }
            } else {
                DataCopy(h, h0Gm, kLaneRows * kDim);
                PipeBarrier<PIPE_ALL>();
                if (needSaveH0) {
                    StoreInitStateH0(p, head, lane);
                }
            }
        } else {
            Duplicate(h, 0.0f, kLaneRows * kDim);
            PipeBarrier<PIPE_ALL>();
            if (needSaveH0) {
                StoreInitStateH0(p, head, lane);
            }
        }
        if (lane == 0 && numPairs > 0U) {
            // Zero top-right [32, 32] quadrant of Aqk64 in both L1 banks once per head.
            auto zeroU16 = TileUb<uint16_t>(kWhUb, kRows * kRows);
            Duplicate(zeroU16, static_cast<uint16_t>(0U), kRows * kRows);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            auto zeroBf16 = TileUb<bfloat16_t>(kWhUb, kRows * kRows);
            const DataCopyParams zeroTopRight{2, static_cast<uint16_t>(kRows), 0, static_cast<uint16_t>(kRows)};
            constexpr uint32_t kTopRightOff = kBank64OffAqk + 2U * kPairRows * 16U * sizeof(bfloat16_t);
            DataCopy(L1b(kBankBaseL1 + kTopRightOff).ReinterpretCast<bfloat16_t>(), zeroBf16, zeroTopRight);
            DataCopy(L1b(kBankBaseL1 + kBankStrideL1 + kTopRightOff).ReinterpretCast<bfloat16_t>(), zeroBf16, zeroTopRight);
            PipeBarrier<PIPE_MTE3>();
        }
        if constexpr (!SaveFullCache) {
            PackStateNzAtToL1(kHUb, kHPackUb, kHL1, lane);
        } else {
            PackStateToL1<SaveFullCache>(p, head, cBegin, lane);
        }
        SendCube<kHReady>();
        bool hStorePending = false;
        bool vNewPending = false;
        if constexpr (SaveFullCache) {
            hStorePending = StoreChunkStateH(p, head, cBegin, lane);
        }

        // Phase A: Block64 main loop.
        if (numPairs > 0U) {
            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(1);

            WaitFlag<HardEvent::V_MTE2>(0);
            PrefetchPairUb(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, cBegin, 0, lane);
            SetFlag<HardEvent::MTE2_V>(0);

            for (uint32_t pi = 0; pi < numPairs; ++pi) {
                const uint32_t c0 = cBegin + pi * 2U;
                const uint32_t b = pi & 1U;
                const bool isLastOverall = (c0 + 2U == cEnd);

                WaitCube<kWhReady>();
                WaitFlag<HardEvent::MTE2_V>(b);
                ComputeZ64AndPublish(b, lane);
                SendCube<kZReady>();

                if (pi + 1U < numPairs) {
                    const uint32_t nb = 1U - b;
                    WaitFlag<HardEvent::V_MTE2>(nb);
                    PrefetchPairUb(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, c0 + 2U, nb, lane);
                    SetFlag<HardEvent::MTE2_V>(nb);
                }

                WaitCube<kDhReady>();
                const uint32_t dOff = kPrefetchBaseUb + b * kPrefetchStrideUb + kPrefetchOffD;
                if (isLastOverall) {
                    if constexpr (!SaveFullCache) {
                        UpdateStateNzAtAndMaybePack<false, true>(kHUb, kDhUb, dOff, kHPackUb, kHL1, lane);
                    } else {
                        UpdateStateAndMaybePack<false, false>(p, head, c0 + 2U, b, lane);
                    }
                    SetFlag<HardEvent::V_MTE2>(b);
                    EmitEndState(p, segment, head, lane, writeEndState, outgoing);
                } else {
                    if constexpr (!SaveFullCache) {
                        UpdateStateNzAtAndMaybePack<true, false>(kHUb, kDhUb, dOff, kHPackUb, kHL1, lane);
                    } else {
                        UpdateStateAndMaybePack<true, false>(p, head, c0 + 2U, b, lane);
                    }
                    SetFlag<HardEvent::V_MTE2>(b);
                    SendCube<kHReady>();
                }
            }

            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);
        }

        // Phase B: Tail 32-token loop (also full-sequence loop when SaveFullCache == true).
        if (pairEnd < cEnd) {
            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(1);

            WaitFlag<HardEvent::V_MTE2>(0);
            PrefetchChunkUb(KcpCache32::ChunkBase(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, pairEnd), 0, lane);
            SetFlag<HardEvent::MTE2_V>(0);

            for (uint32_t chunk = pairEnd; chunk < cEnd; ++chunk) {
                const uint32_t b = (chunk - pairEnd) & 1U;
                const bool isLast = chunk + 1 == cEnd;

                WaitCube<kWhReady>();
                WaitFlag<HardEvent::MTE2_V>(b);
                if constexpr (SaveFullCache) {
                    if (vNewPending) {
                        WaitFlag<HardEvent::MTE3_V>(1);
                        vNewPending = false;
                    }
                }
                ComputeZAndPublish<SaveFullCache>(p, head, tok0, length, chunk, b, lane);
                SendCube<kZReady>();
                if constexpr (SaveFullCache) {
                    vNewPending = StoreChunkVNew(p, head, tok0, length, chunk, lane);
                }

                if (!isLast) {
                    const uint32_t nb = 1U - b;
                    WaitFlag<HardEvent::V_MTE2>(nb);
                    PrefetchChunkUb(KcpCache32::ChunkBase(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, chunk + 1), nb, lane);
                    SetFlag<HardEvent::MTE2_V>(nb);
                }

                WaitCube<kDhReady>();
                const uint32_t dOff = kPrefetchBaseUb + b * kPrefetchStrideUb + kPrefetchOffD;
                if (isLast) {
                    if constexpr (!SaveFullCache) {
                        UpdateStateNzAtAndMaybePack<false, true>(kHUb, kDhUb, dOff, kHPackUb, kHL1, lane);
                    } else {
                        UpdateStateAndMaybePack<false, false>(p, head, chunk + 1U, b, lane);
                    }
                    SetFlag<HardEvent::V_MTE2>(b);
                    EmitEndState(p, segment, head, lane, writeEndState, outgoing);
                } else {
                    if constexpr (!SaveFullCache) {
                        UpdateStateNzAtAndMaybePack<true, false>(kHUb, kDhUb, dOff, kHPackUb, kHL1, lane);
                        SetFlag<HardEvent::V_MTE2>(b);
                        SendCube<kHReady>();
                    } else {
                        if (hStorePending) {
                            WaitFlag<HardEvent::MTE3_V>(2);
                            hStorePending = false;
                        }
                        UpdateStateAndMaybePack<true, SaveFullCache>(p, head, chunk + 1U, b, lane);
                        SetFlag<HardEvent::V_MTE2>(b);
                        SendCube<kHReady>();
                        hStorePending = StoreChunkStateH(p, head, chunk + 1U, lane);
                    }
                }
            }

            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);
        }
        if constexpr (SaveFullCache) {
            if (vNewPending) {
                WaitFlag<HardEvent::MTE3_V>(1);
                vNewPending = false;
            }
            if (hStorePending) {
                WaitFlag<HardEvent::MTE3_V>(2);
                hStorePending = false;
            }
        }

        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void PrefetchPairUbAt(uint32_t prefBase, uint32_t prefStride,
                                        GM_ADDR cacheBase, uint32_t headSlot, uint32_t cacheChunks,
                                        uint32_t c0, uint32_t bank, uint32_t lane)
{
    const uint32_t base = prefBase + bank * prefStride;
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, headSlot, cacheChunks, c0);
    GM_ADDR p1 = KcpCache32::ChunkBase(cacheBase, headSlot, cacheChunks, c0 + 1U);
    GlobalTensor<bfloat16_t> uGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>((lane == 0 ? p0 : p1) + KcpCache32::kOffU));
    GlobalTensor<float> dGm;
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p0 + KcpCache32::kOffDecay));
    DataCopy(TileUb<bfloat16_t>(base + kPrefetchOffU, kRows * kDim), uGm, kRows * kDim);
    DataCopy(TileUb<float>(base + kPrefetchOffD, kLaneRows), dGm[lane * kLaneRows], kLaneRows);
}

__aicore__ inline void PackStateAtToL1(uint32_t hUbOff, uint32_t hPackOff, uint32_t hL1Off, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto hUb = TileUb<float>(hUbOff, kLaneRows * kDim);
    auto packed = TileUb<bfloat16_t>(hPackOff, kLaneRows * kDim);
    auto* src = reinterpret_cast<__ubuf__ float*>(hUb.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
            RegTensor<float> even, odd;
            RegTensor<bfloat16_t> lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, src + row * kDim);
            Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                dst + row * stripe, lo, kLaneRows, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    auto nz = L1b(hL1Off).ReinterpretCast<bfloat16_t>();
    const DataCopyParams move{kDim / stripe, kLaneRows, 0, kLaneRows};
    DataCopy(nz[lane * kLaneRows * stripe], packed, move);
}

__aicore__ inline void ComputeZ64AtAndPublish(uint32_t whUbOff, uint32_t uUbOff, uint32_t zPackOff,
                                              uint32_t zL1Off, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto wh = TileUb<float>(whUbOff, kRows * kDim);
    auto u = TileUb<bfloat16_t>(uUbOff, kRows * kDim);
    auto packed = TileUb<bfloat16_t>(zPackOff, (kRows + 1U) * kDim);
    auto* whUb = reinterpret_cast<__ubuf__ float*>(wh.GetPhyAddr());
    auto* uUb = reinterpret_cast<__ubuf__ bfloat16_t*>(u.GetPhyAddr());
    auto* dstUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kRows); ++row) {
            RegTensor<float> whEven, whOdd, uEven, uOdd;
            RegTensor<bfloat16_t> uVec, lo, hi;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(whEven, whOdd, whUb + row * kDim);
            DataCopy(uVec, uUb + row * kDim);
            Cast<float, bfloat16_t, bf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, bf2fOne>(uOdd, uVec, bf16);
            Sub(uEven, uEven, whEven, fp32);
            Sub(uOdd, uOdd, whOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                dstUb + row * stripe, lo, kRows + 1, bf16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    auto l1 = L1b(zL1Off).ReinterpretCast<bfloat16_t>();
    const DataCopyParams write{kDim / stripe, kRows, 1, kRows};
    DataCopy(l1[lane * kRows * stripe], packed, write);
}

template<bool PublishNext>
__aicore__ inline void UpdateStateAtAndMaybePack(uint32_t hUbOff, uint32_t dhUbOff, uint32_t dUbOff,
                                                 uint32_t hPackOff, uint32_t hL1Off, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto h = TileUb<float>(hUbOff, kLaneRows * kDim);
    auto dh = TileUb<float>(dhUbOff, kLaneRows * kDim);
    auto d = TileUb<float>(dUbOff, kLaneRows);
    auto packed = TileUb<bfloat16_t>(hPackOff, kLaneRows * kDim);
    auto* hUb = reinterpret_cast<__ubuf__ float*>(h.GetPhyAddr());
    auto* dhUb = reinterpret_cast<__ubuf__ float*>(dh.GetPhyAddr());
    auto* dUb = reinterpret_cast<__ubuf__ float*>(d.GetPhyAddr());
    auto* nzUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
            RegTensor<float> scale, even, odd, dEven, dOdd;
            DataCopy<float, LoadDist::DIST_BRC_B32>(scale, dUb + row);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, hUb + row * kDim);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dhUb + row * kDim);
            Mul(even, even, scale, fp32);
            Mul(odd, odd, scale, fp32);
            Add(even, even, dEven, fp32);
            Add(odd, odd, dOdd, fp32);
            DataCopy<float, StoreDist::DIST_INTLV_B32>(hUb + row * kDim, even, odd, fp32);
            if constexpr (PublishNext) {
                RegTensor<bfloat16_t> lo, hi;
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    nzUb + row * stripe, lo, kLaneRows, bf16);
            }
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1b(hL1Off).ReinterpretCast<bfloat16_t>();
        const DataCopyParams move{kDim / stripe, kLaneRows, 0, kLaneRows};
        DataCopy(nz[lane * kLaneRows * stripe], packed, move);
    }
}

// Only the three-head schedule resumes nonzero chunk offsets from FP32 NZ in UB.
// SameHead still loads its second half from a separately prepared ND initial state.
template<bool ResumeInUb = false, bool SaveRecomputeH0 = false>
__aicore__ inline void RunDualStreamVecCore(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase,
    uint32_t headA, uint32_t cBeginA, GM_ADDR h0SrcA,
    uint32_t headB, uint32_t cBeginB, GM_ADDR h0SrcB,
    uint32_t numPairs, uint32_t lane)
{
    auto hA = TileUb<float>(kDsHUbA, kLaneRows * kDim);
    auto hB = TileUb<float>(kDsHUbB, kLaneRows * kDim);
    if (h0SrcA != nullptr) {
        GlobalTensor<float> gA; gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h0SrcA));
        gA.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(TileUb<float>(kDsDhUbA, kLaneRows * kDim), gA[lane * kLaneRows * kDim], kLaneRows * kDim);
    } else if (!ResumeInUb || cBeginA == 0U) {
        Duplicate(hA, 0.0f, kLaneRows * kDim);
    }
    if (h0SrcB != nullptr) {
        GlobalTensor<float> gB; gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h0SrcB));
        gB.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(TileUb<float>(kDsDhUbB, kLaneRows * kDim), gB[lane * kLaneRows * kDim], kLaneRows * kDim);
    } else if (!ResumeInUb || cBeginB == 0U) {
        Duplicate(hB, 0.0f, kLaneRows * kDim);
    }
    PipeBarrier<PIPE_ALL>();
    if constexpr (SaveRecomputeH0) {
        // Save ND initial state before NZ conversion. Guard on cBegin == 0 so SameHead
        // stream B (cBeginB > 0, holding midpoint state) never overwrites h0[head].
        if (cBeginA == 0U) {
            StoreInitStateH0At(p, headA, lane, h0SrcA != nullptr ? kDsDhUbA : kDsHUbA, kDsWhUbA);
        }
        if (cBeginB == 0U) {
            StoreInitStateH0At(p, headB, lane, h0SrcB != nullptr ? kDsDhUbB : kDsHUbB, kDsWhUbA);
        }
    }
    if (h0SrcA != nullptr) {
        ConvertStateNdToNz(kDsHUbA, kDsDhUbA);
    }
    if (h0SrcB != nullptr) {
        ConvertStateNdToNz(kDsHUbB, kDsDhUbB);
    }
    if (numPairs == 0U) {
        return;
    }

    if (lane == 0U) {
        auto zeroU16 = TileUb<uint16_t>(kDsWhUbA, kRows * kRows);
        auto zeroBf16 = TileUb<bfloat16_t>(kDsWhUbA, kRows * kRows);
        Duplicate(zeroU16, static_cast<uint16_t>(0), kRows * kRows);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const DataCopyParams zeroTopRight{2, static_cast<uint16_t>(kRows), 0, static_cast<uint16_t>(kRows)};
        constexpr uint32_t kTopRightOff = kBank64OffAqk + 2U * kPairRows * 16U * sizeof(bfloat16_t);
        for (uint32_t bk = 0U; bk < 4U; ++bk) {
            DataCopy(L1b(kDsBankBaseL1 + bk * kBankStrideL1 + kTopRightOff).ReinterpretCast<bfloat16_t>(), zeroBf16, zeroTopRight);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    const uint32_t slotA = KcpCache32::CacheHeadSlot(headA, p.CacheHeads());
    const uint32_t slotB = KcpCache32::CacheHeadSlot(headB, p.CacheHeads());

    PackStateNzAtToL1(kDsHUbA, kDsHPackUbA, kDsHL1A, lane);
    SendCube<kHReady>();
    SetFlag<HardEvent::MTE3_V>(2);

    PackStateNzAtToL1(kDsHUbB, kDsHPackUbB, kDsHL1B, lane);
    SendCube<kDsHReadyB>();
    SetFlag<HardEvent::MTE3_V>(4);

    SetFlag<HardEvent::MTE3_V>(1);
    SetFlag<HardEvent::MTE3_V>(3);
    SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::V_MTE2>(2); SetFlag<HardEvent::V_MTE2>(3);

    WaitFlag<HardEvent::V_MTE2>(0);
    PrefetchPairUbAt(kDsPrefetchBaseUb, kDsPrefetchStrideUb, cacheBase, slotA, p.prepareCacheChunks, cBeginA, 0U, lane);
    SetFlag<HardEvent::MTE2_V>(0);

    WaitFlag<HardEvent::V_MTE2>(2);
    PrefetchPairUbAt(kDsPrefetchBaseUb, kDsPrefetchStrideUb, cacheBase, slotB, p.prepareCacheChunks, cBeginB, 2U, lane);
    SetFlag<HardEvent::MTE2_V>(2);

    for (uint32_t pi = 0; pi < numPairs; ++pi) {
        const uint32_t c0A = cBeginA + pi * 2U;
        const uint32_t c0B = cBeginB + pi * 2U;
        const uint32_t bA = pi & 1U;
        const uint32_t bB = 2U + (pi & 1U);
        const uint32_t uOffA = kDsPrefetchBaseUb + bA * kDsPrefetchStrideUb + kPrefetchOffU;
        const uint32_t dOffA = kDsPrefetchBaseUb + bA * kDsPrefetchStrideUb + kPrefetchOffD;
        const uint32_t uOffB = kDsPrefetchBaseUb + bB * kDsPrefetchStrideUb + kPrefetchOffU;
        const uint32_t dOffB = kDsPrefetchBaseUb + bB * kDsPrefetchStrideUb + kPrefetchOffD;

        WaitCube<kWhReady>();
        WaitFlag<HardEvent::MTE2_V>(bA);
        WaitFlag<HardEvent::MTE3_V>(1);
        ComputeZ64AtAndPublish(kDsWhUbA, uOffA, kDsZPackUbA, kDsZL1A, lane);
        SetFlag<HardEvent::MTE3_V>(1);
        SendCube<kZReady>();
        if (pi + 1U < numPairs) {
            const uint32_t nbA = 1U - bA;
            WaitFlag<HardEvent::V_MTE2>(nbA);
            PrefetchPairUbAt(kDsPrefetchBaseUb, kDsPrefetchStrideUb, cacheBase, slotA, p.prepareCacheChunks, c0A + 2U, nbA, lane);
            SetFlag<HardEvent::MTE2_V>(nbA);
        }

        WaitCube<kDsWhReadyB>();
        WaitFlag<HardEvent::MTE2_V>(bB);
        WaitFlag<HardEvent::MTE3_V>(3);
        ComputeZ64AtAndPublish(kDsWhUbB, uOffB, kDsZPackUbB, kDsZL1B, lane);
        SetFlag<HardEvent::MTE3_V>(3);
        SendCube<kDsZReadyB>();
        if (pi + 1U < numPairs) {
            const uint32_t nbB = 2U + (1U - (pi & 1U));
            WaitFlag<HardEvent::V_MTE2>(nbB);
            PrefetchPairUbAt(kDsPrefetchBaseUb, kDsPrefetchStrideUb, cacheBase, slotB, p.prepareCacheChunks, c0B + 2U, nbB, lane);
            SetFlag<HardEvent::MTE2_V>(nbB);
        }

        WaitCube<kDhReady>();
        if (pi + 1U < numPairs) {
            WaitFlag<HardEvent::MTE3_V>(2);
            UpdateStateNzAtAndMaybePack<true, false>(kDsHUbA, kDsDhUbA, dOffA, kDsHPackUbA, kDsHL1A, lane);
            SetFlag<HardEvent::MTE3_V>(2);
            SetFlag<HardEvent::V_MTE2>(bA);
            SendCube<kHReady>();
        } else {
            UpdateStateNzAtAndMaybePack<false, false>(kDsHUbA, kDsDhUbA, dOffA, kDsHPackUbA, kDsHL1A, lane);
            SetFlag<HardEvent::V_MTE2>(bA);
        }

        WaitCube<kDsDhReadyB>();
        if (pi + 1U < numPairs) {
            WaitFlag<HardEvent::MTE3_V>(4);
            UpdateStateNzAtAndMaybePack<true, false>(kDsHUbB, kDsDhUbB, dOffB, kDsHPackUbB, kDsHL1B, lane);
            SetFlag<HardEvent::MTE3_V>(4);
            SetFlag<HardEvent::V_MTE2>(bB);
            SendCube<kDsHReadyB>();
        } else {
            UpdateStateNzAtAndMaybePack<false, false>(kDsHUbB, kDsDhUbB, dOffB, kDsHPackUbB, kDsHL1B, lane);
            SetFlag<HardEvent::V_MTE2>(bB);
        }
    }

    WaitFlag<HardEvent::MTE3_V>(1);
    WaitFlag<HardEvent::MTE3_V>(2);
    WaitFlag<HardEvent::MTE3_V>(3);
    WaitFlag<HardEvent::MTE3_V>(4);
    WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::V_MTE2>(2); WaitFlag<HardEvent::V_MTE2>(3);
}

template<bool Cube = false, bool SaveRecomputeH0 = false>
__aicore__ __attribute__((noinline)) void RunDualStreamSameHead(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, uint32_t worker,
    uint32_t lane, uint32_t segment, bool initial, GM_ADDR outgoing = nullptr,
    GM_ADDR initStateBase = nullptr, uint32_t headBegin = 0U, uint32_t headEnd = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t tok0 = static_cast<uint32_t>(bounds[segment]);
    const uint32_t length = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    const uint32_t hEnd = (headEnd != 0U) ? headEnd : p.heads;
    const uint32_t span = (hEnd > headBegin) ? (hEnd - headBegin) : 0U;
    if (chunks == 0U || worker >= span) {
        return;
    }
    const uint32_t head = headBegin + worker;
    const uint32_t fullChunks = length / kRows;
    uint32_t c0A = 0U, c1A = 0U;
    KcpCache32::TailSplitChunkRange(chunks, 2U, 0U, c0A, c1A);
    const uint32_t c0B = c1A;
    const uint32_t c1B = chunks;
    const uint32_t pairsA = (c1A - c0A) / 2U;
    const uint32_t pairCapB = c1B < fullChunks ? c1B : fullChunks;
    const uint32_t pairEndB = c0B + ((pairCapB > c0B ? (pairCapB - c0B) : 0U) & ~1U);
    const uint32_t pairsB = (pairEndB - c0B) / 2U;
    const uint32_t numDual = pairsA < pairsB ? pairsA : pairsB;

    GM_ADDR h0SrcA = initial
        ? (initStateBase != nullptr
               ? (initStateBase + static_cast<uint64_t>(head) * KcpShmem::kState)
               : p.State(head))
        : nullptr;
    GM_ADDR h0SrcB = KcpCache32::TailSubInitStateAddr(
        cacheBase, p.CacheHeads(), p.prepareCacheChunks, p.workers, worker);

    RunDualStreamVecCore<false, SaveRecomputeH0>(p, cacheBase, head, c0A, h0SrcA, head, c0B, h0SrcB, numDual, lane);

    const uint32_t remB = c0B + numDual * 2U;
    if (remB >= c1B) {
        CopyUbFloat(kDsDhUbB, kDsHUbB, kLaneRows * kDim);
        ConvertStateNzToNd(kDsHUbB, kDsDhUbB);
        EmitEndState(p, segment, head, lane, true, outgoing);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    const uint32_t remPairs = (pairEndB - remB) / 2U;
    if (lane == 0U && remPairs > 0U) {
        auto zeroU16 = TileUb<uint16_t>(kWhUb, kRows * kRows);
        auto zeroBf16 = TileUb<bfloat16_t>(kWhUb, kRows * kRows);
        Duplicate(zeroU16, static_cast<uint16_t>(0), kRows * kRows);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const DataCopyParams zeroTopRight{2, static_cast<uint16_t>(kRows), 0, static_cast<uint16_t>(kRows)};
        constexpr uint32_t kTopRightOff = kBank64OffAqk + 2U * kPairRows * 16U * sizeof(bfloat16_t);
        DataCopy(L1b(kBankBaseL1 + kTopRightOff).ReinterpretCast<bfloat16_t>(), zeroBf16, zeroTopRight);
        DataCopy(L1b(kBankBaseL1 + kBankStrideL1 + kTopRightOff).ReinterpretCast<bfloat16_t>(), zeroBf16, zeroTopRight);
        PipeBarrier<PIPE_MTE3>();
    }
    PackStateNzAtToL1(kHUb, kHPackUb, kHL1, lane);
    SendCube<kHReady>();

    if (remPairs > 0U) {
        SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(0);
        PrefetchPairUb(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, remB, 0U, lane);
        SetFlag<HardEvent::MTE2_V>(0);
        for (uint32_t pi = 0; pi < remPairs; ++pi) {
            const uint32_t c0 = remB + pi * 2U;
            const uint32_t b = pi & 1U;
            const bool isLastOverall = (c0 + 2U == c1B);
            WaitCube<kWhReady>();
            WaitFlag<HardEvent::MTE2_V>(b);
            ComputeZ64AndPublish(b, lane);
            SendCube<kZReady>();
            if (pi + 1U < remPairs) {
                const uint32_t nb = 1U - b;
                WaitFlag<HardEvent::V_MTE2>(nb);
                PrefetchPairUb(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, c0 + 2U, nb, lane);
                SetFlag<HardEvent::MTE2_V>(nb);
            }
            WaitCube<kDhReady>();
            const uint32_t dOff = kPrefetchBaseUb + b * kPrefetchStrideUb + kPrefetchOffD;
            if (isLastOverall) {
                UpdateStateNzAtAndMaybePack<false, true>(kHUb, kDhUb, dOff, kHPackUb, kHL1, lane);
                SetFlag<HardEvent::V_MTE2>(b);
                EmitEndState(p, segment, head, lane, true, outgoing);
            } else {
                UpdateStateNzAtAndMaybePack<true, false>(kHUb, kDhUb, dOff, kHPackUb, kHL1, lane);
                SetFlag<HardEvent::V_MTE2>(b);
                SendCube<kHReady>();
            }
        }
        WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
    }
    if (pairEndB < c1B) {
        SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(0);
        PrefetchChunkUb(KcpCache32::ChunkBase(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, pairEndB), 0U, lane);
        SetFlag<HardEvent::MTE2_V>(0);
        for (uint32_t chunk = pairEndB; chunk < c1B; ++chunk) {
            const uint32_t b = (chunk - pairEndB) & 1U;
            const bool isLast = chunk + 1U == c1B;
            WaitCube<kWhReady>();
            WaitFlag<HardEvent::MTE2_V>(b);
            ComputeZAndPublish<false>(p, head, tok0, length, chunk, b, lane);
            SendCube<kZReady>();
            if (!isLast) {
                const uint32_t nb = 1U - b;
                WaitFlag<HardEvent::V_MTE2>(nb);
                PrefetchChunkUb(KcpCache32::ChunkBase(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, chunk + 1U), nb, lane);
                SetFlag<HardEvent::MTE2_V>(nb);
            }
            WaitCube<kDhReady>();
            const uint32_t dOff = kPrefetchBaseUb + b * kPrefetchStrideUb + kPrefetchOffD;
            if (isLast) {
                UpdateStateNzAtAndMaybePack<false, true>(kHUb, kDhUb, dOff, kHPackUb, kHL1, lane);
                SetFlag<HardEvent::V_MTE2>(b);
                EmitEndState(p, segment, head, lane, true, outgoing);
            } else {
                UpdateStateNzAtAndMaybePack<true, false>(kHUb, kDhUb, dOff, kHPackUb, kHL1, lane);
                SetFlag<HardEvent::V_MTE2>(b);
                SendCube<kHReady>();
            }
        }
        WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
    }
    PipeBarrier<PIPE_ALL>();
}

template<bool Cube = false, bool SaveRecomputeH0 = false>
__aicore__ __attribute__((noinline)) void RunDualStreamDualHead(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, uint32_t worker,
    uint32_t lane, uint32_t segment, bool initial, GM_ADDR outgoing = nullptr,
    GM_ADDR initStateBase = nullptr, uint32_t headBegin = 0U, uint32_t headEnd = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = static_cast<uint32_t>(bounds[segment + 1] - bounds[segment]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    const uint32_t numPairs = chunks / 2U;
    if (numPairs == 0U || worker >= p.workers) {
        return;
    }
    const uint32_t hEnd = (headEnd != 0U) ? headEnd : p.heads;
    const uint32_t span = (hEnd > headBegin) ? (hEnd - headBegin) : 0U;
    const uint32_t fullIters = (worker < span) ? ((span - 1U - worker) / p.workers + 1U) : 0U;
    for (uint32_t it = 0U; it + 1U < fullIters; it += 2U) {
        const uint32_t headA = headBegin + worker + it * p.workers;
        const uint32_t headB = headBegin + worker + (it + 1U) * p.workers;
        GM_ADDR h0SrcA = initial
            ? (initStateBase != nullptr
                   ? (initStateBase + static_cast<uint64_t>(headA) * KcpShmem::kState)
                   : p.State(headA))
            : nullptr;
        GM_ADDR h0SrcB = initial
            ? (initStateBase != nullptr
                   ? (initStateBase + static_cast<uint64_t>(headB) * KcpShmem::kState)
                   : p.State(headB))
            : nullptr;
        RunDualStreamVecCore<false, SaveRecomputeH0>(
            p, cacheBase, headA, 0U, h0SrcA, headB, 0U, h0SrcB, numPairs, lane);
        if (p.saveFinal || outgoing != nullptr) {
            CopyUbFloat(kDsDhUbB, kDsHUbB, kLaneRows * kDim);
            ConvertStateNzToNd(kDsHUbB, kDsDhUbB);
            EmitEndState(p, segment, headB, lane, true, outgoing);
            ConvertStateNzToNd(kDsHUbB, kDsHUbA);
            EmitEndState(p, segment, headA, lane, true, outgoing);
        }
        PipeBarrier<PIPE_ALL>();
        SendCube<kDsHReadyB>();
    }
}
#endif

// W34-A+: one pair loop per core, with the same three passes on Cube and both Vector lanes.
// DecodeGather guarantees offsets[0] == 0 and offsets[1] == tokens for this single segment.
template<bool IsCube>
__aicore__ __attribute__((noinline)) void RunDualStreamThreeHead(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, uint32_t worker, [[maybe_unused]] uint32_t lane,
    [[maybe_unused]] bool initial, [[maybe_unused]] GM_ADDR outgoing, [[maybe_unused]] GM_ADDR initStateBase)
{
    if (worker >= p.workers) {
        return;
    }
    const uint32_t mid = p.tokens / (2U * kRows);
#if defined(__DAV_C310_CUBE__)
    WindowForward<bfloat16_t> cfg;
    cfg.Init();
#else
    // No split tail or SameHead consumer. Each lane owns half of this worker's 64 KiB slot,
    // between the sub-summaries and summary scratch. Keep the exact FP32 NZ layout.
    constexpr uint32_t elems = kLaneRows * kDim;
    static_assert(2U * elems * sizeof(float) == KcpCache32::kTailStateBytes);
    GlobalTensor<float> savedA;
    savedA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(KcpCache32::TailSubInitStateAddr(
        cacheBase, p.CacheHeads(), p.prepareCacheChunks, p.workers, worker)) + lane * elems);
    savedA.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    GM_ADDR h0 = initial ? (initStateBase != nullptr ? initStateBase : p.State(0U)) : nullptr;
#endif
    // (A first, B first), (C first, B last), (C last, A last).
    for (uint32_t pass = 0U; pass < 3U; ++pass) {
        const uint32_t head0 = pass == 0U ? worker : worker + 2U * p.workers;
        const uint32_t head1 = pass == 2U ? worker : worker + p.workers;
        const uint32_t begin0 = pass == 2U ? mid : 0U;
        const uint32_t begin1 = pass == 0U ? 0U : mid;
#if defined(__DAV_C310_CUBE__)
        RunDualStreamCubeCore(p, cacheBase, 0U, head0, begin0, head1, begin1, mid / 2U);
        PipeBarrier<PIPE_ALL>();
        WaitLanes<kDsHReadyB>();
        PipeBarrier<PIPE_ALL>();
#else
        // At the second boundary C stays in stream 0 and B gives up stream 1 to A.
        // VecCore fences all initial loads (including this NZ reload) before packing H.
        if (pass == 2U) {
            DataCopy(TileUb<float>(kDsHUbB, elems), savedA, elems);
        }
        GM_ADDR src0 = initial && begin0 == 0U ? h0 + uint64_t{head0} * KcpShmem::kState : nullptr;
        GM_ADDR src1 = initial && begin1 == 0U ? h0 + uint64_t{head1} * KcpShmem::kState : nullptr;
        RunDualStreamVecCore<true>(p, cacheBase, head0, begin0, src0, head1, begin1, src1, mid / 2U, lane);
        PipeBarrier<PIPE_ALL>();
        if (pass == 0U) {
            DataCopy(savedA, TileUb<float>(kDsHUbA, elems), elems);
        } else if (p.saveFinal || outgoing != nullptr) {
            // Emit B (then A) via UB 0. Only the last pass may consume C in stream 0.
            CopyUbFloat(kDsDhUbB, kDsHUbB, elems);
            ConvertStateNzToNd(kDsHUbB, kDsDhUbB);
            EmitEndState(p, 0U, head1, lane, true, outgoing);
            if (pass == 2U) {
                ConvertStateNzToNd(kDsHUbB, kDsHUbA);
                EmitEndState(p, 0U, head0, lane, true, outgoing);
            }
        }
        PipeBarrier<PIPE_ALL>();
        SendCube<kDsHReadyB>();
#endif
    }
}
} // namespace KcpCachedForward
#endif
