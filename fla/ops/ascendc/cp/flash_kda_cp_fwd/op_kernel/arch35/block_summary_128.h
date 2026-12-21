// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "block_summary.h"

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
namespace KcpBlockSummary128 {
using namespace AscendC;
using namespace KcpShmem::Arch35;
#if defined(__DAV_C310_VEC__)
using namespace AscendC::MicroAPI;
#endif

constexpr uint32_t kRows = KcpCache32::kRows;           // 32
constexpr uint32_t kPairRows = 2 * kRows;               // 64
constexpr uint32_t kHalfRows = kRows / 2;               // 16
constexpr uint32_t kDim = KcpCache32::kDim;             // 128
constexpr uint32_t kWidth = 2 * kDim;                   // 256
constexpr uint32_t kLaneRows = kDim / 2;                // 64
constexpr uint32_t kKiB = 1024;

// Cross-core flags (all in 0..7, matching hardware mode-4 range).
enum Flag : uint16_t {
    kSReady = 0,       // AIV -> Cube: S in kSL1 ready
    kMergeReady = 1,   // Cube -> AIV: P_B ready in UB
    kBlockReady = 2,   // AIV -> Cube: W_B', K_A' ready in L1
    kWsAReady = 3,     // Cube -> AIV: WS_A ready, reused for dS columns 0..127 after ZAReady
    kZAReady = 4,      // AIV -> Cube: Z_A ready in kZAL1
    kWsBReady = 5,     // Cube -> AIV: WS_B ready in kWsBUb [96..128K]
    kZBReady = 6,      // AIV -> Cube: Z_B ready in kZBL1
    kDsReady = 7,      // Cube -> AIV: dS columns 128..255 ready, or full dS on tails
};

// Cube L1 layout (total 424 KiB / 512 KiB).
constexpr uint32_t kSL1 = 0;                            // [128, 256] BF16 NZ (64 KiB)
constexpr uint32_t kZAL1 = 64 * kKiB;                   // [64, 256]  BF16 NZ (32 KiB)
constexpr uint32_t kZBL1 = 96 * kKiB;                   // [64, 256]  BF16 NZ (32 KiB)
constexpr uint32_t kMbaL1 = 128 * kKiB;                 // [64, 64]   BF16 NZ (8 KiB)
constexpr uint32_t kBankBaseL1 = 136 * kKiB;            // 2 banks x 144 KiB (136..424 KiB)
constexpr uint32_t kBankStrideL1 = 144 * kKiB;
constexpr uint32_t kOffWU0 = 0;                         // [32, 256]  BF16 NZ (16 KiB: W0 | U0)
constexpr uint32_t kOffK0 = 16 * kKiB;                  // [32, 128]  BF16 NZ (8 KiB)
constexpr uint32_t kOffWUA = 64 * kKiB;                 // [64, 256]  BF16 NZ (32 KiB: W_A | U_A)
constexpr uint32_t kOffWA = 64 * kKiB;                  // [64, 128]  BF16 NZ (16 KiB)
constexpr uint32_t kOffUA = 80 * kKiB;                  // [64, 128]  BF16 NZ (16 KiB)
constexpr uint32_t kOffKA = 96 * kKiB;                  // [64, 128]  BF16 NZ (16 KiB)
constexpr uint32_t kOffWB = 112 * kKiB;                 // [64, 128]  BF16 NZ (16 KiB)
constexpr uint32_t kOffKB = 128 * kKiB;                 // [64, 128]  BF16 NZ (16 KiB)
constexpr uint32_t kPairBytes = kPairRows * kDim * sizeof(bfloat16_t);
constexpr uint32_t kWideBytes = kPairRows * kWidth * sizeof(bfloat16_t);
constexpr uint32_t kMergeBytes = kPairRows * kPairRows * sizeof(bfloat16_t);
static_assert(kSL1 + kDim * kWidth * sizeof(bfloat16_t) <= kZAL1);
static_assert(kZAL1 + kWideBytes <= kZBL1 && kZBL1 + kWideBytes <= kMbaL1);
static_assert(kMbaL1 + kMergeBytes <= kBankBaseL1);
static_assert(kOffWU0 + kRows * kWidth * sizeof(bfloat16_t) <= kOffK0 &&
              kOffK0 + kRows * kDim * sizeof(bfloat16_t) <= kOffWUA);
static_assert(kOffWUA == kOffWA && kOffWA + kPairBytes == kOffUA && kOffUA + kPairBytes <= kOffKA);
static_assert(kOffKA + kPairBytes <= kOffWB && kOffWB + kPairBytes <= kOffKB);
static_assert(kOffKB + kPairBytes <= kBankStrideL1 && kBankBaseL1 + 2 * kBankStrideL1 <= 512 * kKiB);

// L0A: WB and M_BA are dead by kBlockReady, when WB' and KA' take their slots.
constexpr uint32_t kWBL0a = 0;
constexpr uint32_t kML0a = 16 * kKiB;
constexpr uint32_t kKAL0a = kML0a;
constexpr uint32_t kWAL0a = 32 * kKiB;
constexpr uint32_t kKBL0a = 48 * kKiB;
static_assert(kWBL0a + kPairBytes <= kML0a && kML0a + kMergeBytes <= kWAL0a);
static_assert(kKAL0a + kPairBytes <= kWAL0a && kWAL0a + kPairBytes <= kKBL0a);
static_assert(kKBL0a + kPairBytes <= 64 * kKiB);

// L0B: KA | WUA during merge, full S for both WS products, then ZA | ZB.
constexpr uint32_t kLoL0b = 0;
constexpr uint32_t kHiL0b = 32 * kKiB;
static_assert(kLoL0b + kPairBytes <= kHiL0b && kLoL0b + kWideBytes <= kHiL0b);
static_assert(kHiL0b + kWideBytes <= 64 * kKiB);
static_assert(kLoL0b + kDim * kWidth * sizeof(bfloat16_t) <= 64 * kKiB);

// Cube L0C layout (total 256 KiB / 256 KiB).
// Merge phase uses [0..80 KiB]; State phase uses [0..128 KiB] (WS_A, WS_B) and [128..256 KiB] (dS).
constexpr uint32_t kML0c = 0;                           // [64, 64]   FP32 (16 KiB; M_BA)
constexpr uint32_t kPL0c = 16 * kKiB;                   // [64, 256]  FP32 (64 KiB; P_B)
constexpr uint32_t kWsAL0c = 0;                         // [64, 256]  FP32 (64 KiB)
constexpr uint32_t kWsBL0c = 64 * kKiB;                 // [64, 256]  FP32 (64 KiB)
constexpr uint32_t kDsL0c = 128 * kKiB;                 // [128, 256] FP32 (128 KiB)

constexpr uint32_t kDsHalfBytes = kDim * kDim * sizeof(float);
constexpr uint32_t kLaneHalfBytes = kLaneRows * kDim * sizeof(float);
static_assert(2 * kPairBytes == kWideBytes && kDsL0c + 2 * kDsHalfBytes <= 256 * kKiB);
static_assert(kDim == 2 * kLaneRows && 2 * kDim == kWidth);
constexpr uint32_t kWsBytes = kPairRows * kWidth * sizeof(float);
static_assert(kML0c + kPairRows * kPairRows * sizeof(float) <= kPL0c && kPL0c + kWsBytes <= kDsL0c);
static_assert(kWsAL0c + kWsBytes <= kWsBL0c && kWsBL0c + kWsBytes <= kDsL0c);
static_assert(kDsL0c + kDim * kWidth * sizeof(float) <= 256 * kKiB);

// Wave 16A AIV UB layout (total 239 KiB / 248 KiB per lane):
// - Disjoint kWPackUb (8 KiB) eliminates both synchronous MTE3_V stalls in the quad loop.
// - Double-buffered 33 KiB Quad Banks (Bank 0 / Bank 1) overlap 100% of PrefetchQuadUb(q+1) with quad q.
// - Single Fixpipe(mSize=64, dualDstCtl=1) maps lane 0 -> chunk c0/c2 (32 contiguous rows) and
//   lane 1 -> chunk c1/c3 (32 contiguous rows), halving MTE2/MTE3 descriptors and doubling burst length.
constexpr uint32_t kSUb = 0;                            // [64, 256]  FP32 (64 KiB)
constexpr uint32_t kDsUb = 64 * kKiB;                   // [64, 256]  FP32 (64 KiB; WS_A+WS_B / dS)
constexpr uint32_t kWsAUb = 64 * kKiB;                  // [32, 256]  FP32 (32 KiB)
constexpr uint32_t kWsBUb = 96 * kKiB;                  // [32, 256]  FP32 (32 KiB; P_B / WS_B)
constexpr uint32_t kPackUb = 128 * kKiB;                // [64, 256]  BF16 NZ (34 KiB; S; Z_A [128..145K], Z_B [145..162K] padded)
constexpr uint32_t kWPackUb = 162 * kKiB;               // [33, 128]  BF16 NZ padded (9 KiB; W_B' disjoint from kPackUb!)
constexpr uint32_t kD128Ub = 171 * kKiB;                // [128]      FP32 (512 B)
constexpr uint32_t kD0Ub = 171 * kKiB + 512;            // [128]      FP32 (512 B; tail single chunk)
constexpr uint32_t kDTileUb = 172 * kKiB;               // [128]      FP32 (512 B -> 1 KiB)
constexpr uint32_t kQuadBankBaseUb = 173 * kKiB;        // 2 banks x 33 KiB (173..239 KiB <= 248 KiB)
constexpr uint32_t kQuadBankStrideUb = 33 * kKiB;
constexpr uint32_t kQOffUA = 0;                         // [32, 128]  BF16 ND (8 KiB: chunk c0+lane)
constexpr uint32_t kQOffUB = 8 * kKiB;                  // [32, 128]  BF16 ND (8 KiB: chunk c2+lane)
constexpr uint32_t kQOffWB = 16 * kKiB;                 // [32, 128]  BF16 ND (8 KiB: chunk c2+lane)
constexpr uint32_t kQOffK0 = 24 * kKiB;                 // [32, 64]   BF16 NZ (4 KiB: chunk c0 lane half)
constexpr uint32_t kQOffK1 = 28 * kKiB;                 // [32, 64]   BF16 NZ (4 KiB: chunk c1 lane half)
constexpr uint32_t kQOffDA = 32 * kKiB;                 // [128]      FP32 (512 B)
constexpr uint32_t kQOffDB = 32 * kKiB + 512;           // [128]      FP32 (512 B)
static_assert(kQOffDB + kDim * sizeof(float) <= kQuadBankStrideUb);
static_assert(kQuadBankBaseUb + 2 * kQuadBankStrideUb <= 248 * kKiB);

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

__aicore__ inline void PrefetchQuadL1(GM_ADDR cacheBase, uint32_t head, uint32_t cacheChunks,
                                      uint32_t c0, uint32_t bank)
{
    const uint32_t base = kBankBaseL1 + bank * kBankStrideL1;
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0);
    GM_ADDR p1 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 1);
    GM_ADDR p2 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 2);
    GM_ADDR p3 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 3);

    GlobalTensor<bfloat16_t> w0Gm, u0Gm, k0Gm, w1Gm, u1Gm, k1Gm;
    GlobalTensor<bfloat16_t> w2Gm, k2Gm, w3Gm, k3Gm;
    w0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffW));
    u0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffU));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffKbar));
    w1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffW));
    u1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffU));
    k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffKbar));

    w2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p2 + KcpCache32::kOffW));
    k2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p2 + KcpCache32::kOffKbar));
    w3Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p3 + KcpCache32::kOffW));
    k3Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p3 + KcpCache32::kOffKbar));

    const Nd2NzParams nd32Into64{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                                 static_cast<uint16_t>(kDim), static_cast<uint16_t>(kPairRows), 1, 0};
    const DataCopyParams nz32Into64{static_cast<uint16_t>(kDim / 16), static_cast<uint16_t>(kRows),
                                    0, static_cast<uint16_t>(kRows)};
    constexpr uint32_t kBotHalfOff = kRows * 16U * sizeof(bfloat16_t);

    // PreMerged Pair A: W_A, U_A, K_A loaded directly into [64, 128] NZ slots.
    DataCopy(L1b<bfloat16_t>(base + kOffWA), w0Gm, nd32Into64);
    DataCopy(L1b<bfloat16_t>(base + kOffWA + kBotHalfOff), w1Gm, nd32Into64);
    DataCopy(L1b<bfloat16_t>(base + kOffUA), u0Gm, nd32Into64);
    DataCopy(L1b<bfloat16_t>(base + kOffUA + kBotHalfOff), u1Gm, nd32Into64);
    DataCopy(L1b<bfloat16_t>(base + kOffKA), k0Gm, nz32Into64);
    DataCopy(L1b<bfloat16_t>(base + kOffKA + kBotHalfOff), k1Gm, nz32Into64);

    // PreMerged Pair B: W_B, K_B loaded directly into [64, 128] NZ slots.
    DataCopy(L1b<bfloat16_t>(base + kOffWB), w2Gm, nd32Into64);
    DataCopy(L1b<bfloat16_t>(base + kOffWB + kBotHalfOff), w3Gm, nd32Into64);
    DataCopy(L1b<bfloat16_t>(base + kOffKB), k2Gm, nz32Into64);
    DataCopy(L1b<bfloat16_t>(base + kOffKB + kBotHalfOff), k3Gm, nz32Into64);
}

__aicore__ inline void PrefetchTailPairL1(GM_ADDR cacheBase, uint32_t head, uint32_t cacheChunks,
                                          uint32_t c0, uint32_t count)
{
    const uint32_t base = kBankBaseL1;
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0);
    GlobalTensor<bfloat16_t> w0Gm, k0Gm;
    w0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffW));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffKbar));
    if (count == 2) {
        GM_ADDR p1 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 1);
        GlobalTensor<bfloat16_t> w1Gm, k1Gm;
        w1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffW));
        k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffKbar));
        const Nd2NzParams nd32Into64{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                                     static_cast<uint16_t>(kDim), static_cast<uint16_t>(kPairRows), 1, 0};
        const DataCopyParams nz32Into64{static_cast<uint16_t>(kDim / 16), static_cast<uint16_t>(kRows),
                                        0, static_cast<uint16_t>(kRows)};
        constexpr uint32_t kBotHalfOff = kRows * 16U * sizeof(bfloat16_t);
        DataCopy(L1b<bfloat16_t>(base + kOffWA), w0Gm, nd32Into64);
        DataCopy(L1b<bfloat16_t>(base + kOffWA + kBotHalfOff), w1Gm, nd32Into64);
        DataCopy(L1b<bfloat16_t>(base + kOffKA), k0Gm, nz32Into64);
        DataCopy(L1b<bfloat16_t>(base + kOffKA + kBotHalfOff), k1Gm, nz32Into64);
    } else {
        const Nd2NzParams nd32{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                               static_cast<uint16_t>(kDim), static_cast<uint16_t>(kRows), 1, 0};
        DataCopy(L1b<bfloat16_t>(base + kOffWU0), w0Gm, nd32);
        DataCopy(L1b<bfloat16_t>(base + kOffK0), k0Gm, kRows * kDim);
    }
}

// Run ahead of SReady during AIV state packing. Only the P_B drain needs the shared UB.
__aicore__ inline __attribute__((always_inline)) void ComputeMerge64CubeOnly(
    uint32_t base,
    const LocalTensor<bfloat16_t>& a0, const LocalTensor<bfloat16_t>& b0,
    const LocalTensor<bfloat16_t>& mL1,
    const LocalTensor<float>& mL0c, const LocalTensor<float>& pL0c,
    const MmadParams& mmM64, const MmadParams& mmP64,
    const DataCopyCO12DstParams& fixM64)
{
    // dS_A(q-1) releases low B. WB and KA can load while dS_B still reads KB and high B.
    WaitFlag<HardEvent::M_MTE1>(1);
    LoadData(a0, L1b<bfloat16_t>(base + kOffWB), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
    LoadData(b0, L1b<bfloat16_t>(base + kOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(mL0c, a0, b0, mmM64);
    SetFlag<HardEvent::M_FIX>(0);

    // Only dS_B(q-1) owns high B. Stage WUA across M_BA and its BF16 Fixpipe.
    WaitFlag<HardEvent::M_MTE1>(0);
    const auto wua = L0b<bfloat16_t>(kHiL0b);
    LoadData(wua, L1b<bfloat16_t>(base + kOffWUA), LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});

    WaitFlag<HardEvent::M_FIX>(0);
    DataCopy(mL1, mL0c, fixM64);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_MTE1>(0);

    // P_B = M_BA @ [W_A | U_A] -> [64, 256] FP32 held in pL0c [16..80 KiB) until WaitLanes<kSReady>().
    WaitFlag<HardEvent::FIX_MTE1>(0);
    const auto m = L0a<bfloat16_t>(kML0a);
    LoadData(m, mL1, LoadData2DParamsV2{0, 0, 4, 4, 4, 4, false, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(3);
    Mmad(pL0c, m, wua, mmP64);
    SetFlag<HardEvent::M_MTE1>(2);
    SetFlag<HardEvent::M_FIX>(1);
}

template<bool Cube = true, bool TailSlicesOnly = false>
__aicore__ __attribute__((noinline)) void Run(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, GM_ADDR output,
    GM_ADDR scratch, uint32_t worker, uint32_t lane,
    bool halfSubOnly = false, uint32_t waveHeadBegin = 0U,
    uint32_t waveHeadEnd = 0U, bool saveHalfMidpoint = false)
{
    (void)output; (void)scratch; (void)lane; (void)saveHalfMidpoint;
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = static_cast<uint32_t>(bounds[1] - bounds[0]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    if (chunks == 0) {
        return;
    }
    const uint32_t fullChunks = length / kRows;
    const uint32_t pSplit = KcpCache32::TailSplitGroup(p.heads, p.workers, chunks);
    if constexpr (TailSlicesOnly) {
        if (pSplit <= 1U) {
            return;
        }
    }
    const uint32_t hBase = pSplit > 1U ? (p.heads / p.workers) * p.workers : p.heads;
    const uint32_t tailHeads = p.heads - hBase;
    const bool waveRange = (!halfSubOnly && !TailSlicesOnly && waveHeadEnd > waveHeadBegin);

    const auto a0 = L0a<bfloat16_t>(kWBL0a);
    const auto b0 = L0b<bfloat16_t>(kLoL0b);
    const auto mL1 = L1b<bfloat16_t>(kMbaL1);
    const auto sL1 = L1b<bfloat16_t>(kSL1);
    const auto zAL1 = L1b<bfloat16_t>(kZAL1);
    const auto zBL1 = L1b<bfloat16_t>(kZBL1);
    const auto mL0c = L0c<float>(kML0c);
    const auto pL0c = L0c<float>(kPL0c);
    const auto wsAL0c = L0c<float>(kWsAL0c);
    const auto wsBL0c = L0c<float>(kWsBL0c);
    const auto dsL0c = L0c<float>(kDsL0c);

    DataCopyCO12DstParams fixM64;
    fixM64.quantPre = QuantMode_t::F322BF16;
    fixM64.nz2ndEn = false;
    fixM64.nSize = kPairRows; fixM64.mSize = kPairRows;
    fixM64.dstStride = kPairRows; fixM64.srcStride = kPairRows;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixP32, fix64;
    fixP32.nSize = kWidth; fixP32.mSize = kRows;
    fixP32.srcStride = kRows; fixP32.dstStride = kWidth;
    fixP32.params.ndNum = 1; fixP32.dualDstCtl = 1; fixP32.subBlockId = false;

    fix64 = fixP32; fix64.mSize = kPairRows; fix64.srcStride = kPairRows;

    FixpipeParamsArch3510<CO2Layout::NZ> fixDs;
    fixDs.nSize = kWidth; fixDs.mSize = kDim;
    fixDs.srcStride = kDim; fixDs.dstStride = kDim << 3;
    fixDs.quantPre = QuantMode_t::NoQuant; fixDs.dualDstCtl = 1; fixDs.subBlockId = false;

    MmadParams mmM64{kPairRows, kPairRows, kDim, 0, false, true}; mmM64.disableGemv = true;
    MmadParams mmP64{kPairRows, kWidth, kPairRows, 0, false, true}; mmP64.disableGemv = true;
    MmadParams mmWs64{kPairRows, kWidth, kDim, 0, false, true}; mmWs64.disableGemv = true;
    MmadParams mmWs32{kRows, kWidth, kDim, 0, false, true}; mmWs32.disableGemv = true;
    auto fixHalf = fixDs;
    fixHalf.nSize = kDim;
    MmadParams mmHalfInit{kDim, kDim, kPairRows, 0, false, true}; mmHalfInit.disableGemv = true;
    MmadParams mmHalfAcc{kDim, kDim, kPairRows, 0, false, false}; mmHalfAcc.disableGemv = true;
    MmadParams mmDs64Init{kDim, kWidth, kPairRows, 0, false, true}; mmDs64Init.disableGemv = true;
    MmadParams mmDs32Init{kDim, kWidth, kRows, 0, false, true}; mmDs32Init.disableGemv = true;

    const uint32_t waveSpan = waveRange ? (waveHeadEnd - waveHeadBegin) : 0U;
    const uint32_t halfEnd = (waveHeadEnd > waveHeadBegin) ? waveHeadEnd : p.heads;
    const uint32_t fullIters = halfSubOnly
        ? ((worker < p.workers && waveHeadBegin + worker < halfEnd) ? 1U : 0U)
        : (waveRange
            ? (worker < waveSpan ? ((waveSpan - 1U - worker) / p.workers + 1U) : 0U)
            : ((!TailSlicesOnly && worker < hBase) ? ((hBase - 1U - worker) / p.workers + 1U) : 0U));
    const uint32_t tailIdx = worker / pSplit;
    const uint32_t subId = worker % pSplit;
    const uint32_t hasTailIter = (!halfSubOnly && !waveRange && pSplit > 1U && tailIdx < tailHeads) ? 1U : 0U;
    const uint32_t totalIters = fullIters + hasTailIter;
    for (uint32_t it = 0; it < totalIters; ++it) {
        uint32_t head = 0, cBegin = 0, cEnd = chunks;
        if (it < fullIters) {
            if (halfSubOnly) {
                head = waveHeadBegin + worker;
                KcpCache32::TailSplitChunkRange(chunks, 2U, 0U, cBegin, cEnd);
            } else if (waveRange) {
                head = waveHeadBegin + worker + it * p.workers;
            } else {
                head = worker + it * p.workers;
            }
        } else {
            head = hBase + tailIdx;
            KcpCache32::TailSplitChunkRange(chunks, pSplit, subId, cBegin, cEnd);
        }
        const uint32_t headSlot = KcpCache32::CacheHeadSlot(head, p.CacheHeads());
        const uint32_t pairCap = cEnd < fullChunks ? cEnd : fullChunks;
        const uint32_t pairEnd = cBegin + ((pairCap > cBegin ? (pairCap - cBegin) : 0U) & ~1U);
        const uint32_t quads = (pairEnd - cBegin) / 4U;
        const uint32_t tailPairStart = cBegin + quads * 4U;
        const uint32_t hasTailPair = (tailPairStart < pairEnd) ? 1U : 0U;
        const uint32_t numSingles = cEnd - pairEnd;
        const uint32_t tailSteps = hasTailPair + numSingles;

        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_MTE2>(1);
        // M_MTE1: 0 = dS_B / tail, 1 = dS_A, 2 = P_B, 3 = WS_B.
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::FIX_M>(2);
        SetFlag<HardEvent::FIX_M>(3);
        SetFlag<HardEvent::FIX_M>(4);

        if (quads > 0U) {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchQuadL1(cacheBase, headSlot, p.prepareCacheChunks, cBegin, 0);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            if (quads > 1U) {
                WaitFlag<HardEvent::MTE1_MTE2>(1);
                PrefetchQuadL1(cacheBase, headSlot, p.prepareCacheChunks, cBegin + 4, 1);
                SetFlag<HardEvent::MTE2_MTE1>(1);
            }
        }

        for (uint32_t q = 0; q < quads; ++q) {
            const uint32_t b = q & 1U;
            const uint32_t base = kBankBaseL1 + b * kBankStrideL1;

            WaitFlag<HardEvent::MTE2_MTE1>(b);
            ComputeMerge64CubeOnly(base, a0, b0, mL1, mL0c, pL0c, mmM64, mmP64, fixM64);

            // Independent of P_B and S. Keep KB resident through both WS products and dS_A.
            const auto wa = L0a<bfloat16_t>(kWAL0a);
            const auto kb = L0a<bfloat16_t>(kKBL0a);
            LoadData(wa, L1b<bfloat16_t>(base + kOffWA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
            LoadData(kb, L1b<bfloat16_t>(base + kOffKB), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});

            // Wave 39-A Bubble A: Drain P_B into alternate quad bank (1-b) BEFORE WaitLanes<kSReady>().
            // Previous q's kBlockReady + kZBReady + dS FIX prove alternate bank (1-b) is fully retired on V & MTE3.
            const uint32_t pOff = kQuadBankBaseUb + (1U - b) * kQuadBankStrideUb;
            WaitFlag<HardEvent::M_FIX>(1);
            Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(pOff), pL0c, fix64);
            SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(3);
            SendLanes<kMergeReady>();

            WaitLanes<kSReady>();
            WaitFlag<HardEvent::M_MTE1>(2); // S overwrites both halves after P_B.
            LoadData(b0, sL1, LoadData2DParamsV2{0, 0, 8, 16, 8, 16, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::FIX_M>(2);
            Mmad(wsAL0c, wa, b0, mmWs64);
            SetFlag<HardEvent::M_FIX>(2);

            WaitFlag<HardEvent::M_FIX>(2);
            Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWsAUb), wsAL0c, fix64);
            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(2);
            SendLanes<kWsAReady>();

            // MergeLevel2 publishes both replacements. WB' can load during WS_A, sharing S read-only.
            WaitLanes<kBlockReady>();
            LoadData(a0, L1b<bfloat16_t>(base + kOffWB), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
            SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::MTE1_M>(1);

            WaitFlag<HardEvent::FIX_M>(3);
            Mmad(wsBL0c, a0, b0, mmWs64);
            SetFlag<HardEvent::M_MTE1>(3);
            SetFlag<HardEvent::M_FIX>(3);

            WaitFlag<HardEvent::M_FIX>(3);
            Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWsBUb), wsBL0c, fix64);
            SetFlag<HardEvent::FIX_M>(3);
            SendLanes<kWsBReady>();

            WaitLanes<kZAReady>();
            // Wave 58 Opt #2: KA' is the last bank read; MTE3 FIFO guarantees kOffKA before kZAReady.
            const auto ka = L0a<bfloat16_t>(kKAL0a);
            LoadData(ka, L1b<bfloat16_t>(base + kOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            SetFlag<HardEvent::MTE1_MTE2>(b);
            WaitFlag<HardEvent::M_MTE1>(3); // WS_B is the last reader of S.
            // Each Z occupies its original L0B half as two compact 64 x 128 panels.
            // Accumulate KA then KB in FP32 for each panel. Release each bank after its last read.
            const auto za1 = L0b<bfloat16_t>(kPairBytes);
            const auto zb = L0b<bfloat16_t>(kHiL0b);
            const auto zb1 = L0b<bfloat16_t>(kHiL0b + kPairBytes);
            const auto ds1 = L0c<float>(kDsL0c + kDsHalfBytes);
            LoadData(b0, zAL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(4);
            Mmad(dsL0c, ka, b0, mmHalfInit);
            LoadData(za1, zAL1[kPairRows * kDim], LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            // Wave 58 Opt #1: hoist dS_1_init ahead of WaitLanes<kZBReady>() (no Z_B dependency).
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            Mmad(ds1, ka, za1, mmHalfInit);
            SetFlag<HardEvent::M_MTE1>(1);
            WaitLanes<kZBReady>();
            LoadData(zb, zBL1, LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::MTE1_M>(1);
            Mmad(dsL0c, kb, zb, mmHalfAcc);
            SetFlag<HardEvent::M_FIX>(4);
            LoadData(zb1, zBL1[kPairRows * kDim], LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
            SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::M_FIX>(4);
            Fixpipe<float, float, kFixNzUb>(Ub<float>(kDsUb), dsL0c, fixHalf);
            // ZAReady proves both lanes consumed WsAReady. Next SReady retires this use.
            SendLanes<kWsAReady>();
            WaitFlag<HardEvent::MTE1_M>(1);
            Mmad(ds1, kb, zb1, mmHalfAcc);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(4);

            if (q + 2 < quads) {
                WaitFlag<HardEvent::MTE1_MTE2>(b);
                PrefetchQuadL1(cacheBase, headSlot, p.prepareCacheChunks, cBegin + (q + 2) * 4, b);
                SetFlag<HardEvent::MTE2_MTE1>(b);
            }

            WaitFlag<HardEvent::M_FIX>(4);
            Fixpipe<float, float, kFixNzUb>(Ub<float>(kDsUb + kLaneHalfBytes), ds1, fixHalf);
            SetFlag<HardEvent::FIX_M>(4);
            SendLanes<kDsReady>();
        }
        WaitFlag<HardEvent::M_MTE1>(1); // Tail uses only event 0, including when quads == 0.

        // Tail steps: optional 1 pre-merged 64-token pair + 0..2 raw 32-token single chunks.
        for (uint32_t ts = 0; ts < tailSteps; ++ts) {
            const bool isPair = (ts == 0U && hasTailPair != 0U);
            const uint32_t c0 = isPair ? tailPairStart : (pairEnd + (ts - hasTailPair));
            const uint32_t count = isPair ? 2U : 1U;
            const uint32_t base = kBankBaseL1;

            WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchTailPairL1(cacheBase, headSlot, p.prepareCacheChunks, c0, count);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE2_MTE1>(0);

            WaitLanes<kSReady>();
            WaitFlag<HardEvent::M_MTE1>(0);
            if (count == 2) {
                LoadData(a0, L1b<bfloat16_t>(base + kOffWA), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
            } else {
                LoadData(a0, L1b<bfloat16_t>(base + kOffWU0), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
            }
            LoadData(b0, sL1, LoadData2DParamsV2{0, 0, 8, 16, 8, 16, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::FIX_M>(2);
            Mmad(wsAL0c, a0, b0, count == 2 ? mmWs64 : mmWs32);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(2);

            WaitFlag<HardEvent::M_FIX>(2);
            Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWsAUb), wsAL0c, count == 2 ? fix64 : fixP32);
            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(2);
            SendLanes<kWsAReady>();

            WaitLanes<kZAReady>();
            WaitFlag<HardEvent::M_MTE1>(0);
            if (count == 2) {
                LoadData(a0, L1b<bfloat16_t>(base + kOffKA), LoadData2DParamsV2{0, 0, 4, 8, 4, 8, true, 0});
                LoadData(b0, zAL1, LoadData2DParamsV2{0, 0, 4, 16, 4, 16, true, 0});
            } else {
                LoadData(a0, L1b<bfloat16_t>(base + kOffK0), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                LoadData(b0, zAL1, LoadData2DParamsV2{0, 0, 2, 16, 2, 16, true, 0});
            }
            SetFlag<HardEvent::MTE1_MTE2>(0);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(4);
            Mmad(dsL0c, a0, b0, count == 2 ? mmDs64Init : mmDs32Init);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(4);

            WaitFlag<HardEvent::M_FIX>(4);
            Fixpipe<float, float, kFixNzUb>(Ub<float>(kDsUb), dsL0c, fixDs);
            SetFlag<HardEvent::FIX_M>(4);
            SendLanes<kDsReady>();
        }

        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(2);
        WaitFlag<HardEvent::FIX_M>(3);
        WaitFlag<HardEvent::FIX_M>(4);
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(1);
        PipeBarrier<PIPE_ALL>();
    }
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

__aicore__ inline void PrefetchQuadUb(GM_ADDR cacheBase, uint32_t head, uint32_t cacheChunks,
                                      uint32_t c0, uint32_t bank, uint32_t lane)
{
    const uint32_t qBase = kQuadBankBaseUb + bank * kQuadBankStrideUb;
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0);
    GM_ADDR p1 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 1);
    GM_ADDR pA = (lane == 0U) ? p0 : p1;
    GM_ADDR p2 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 2);
    GM_ADDR pB = (lane == 0U) ? p2 : KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 3);

    GlobalTensor<bfloat16_t> uAGm, uBGm, wBGm, k0Gm, k1Gm;
    GlobalTensor<float> dAGm, dBGm;
    uAGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pA + KcpCache32::kOffU));
    uBGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pB + KcpCache32::kOffU));
    wBGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pB + KcpCache32::kOffW));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffKbar));
    k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffKbar));
    dAGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p0 + KcpCache32::kOffDecay));
    dBGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p2 + KcpCache32::kOffDecay));

    const uint32_t kOff = lane * kRows * kLaneRows;
    DataCopy(TileUb<bfloat16_t>(qBase + kQOffUA, kRows * kDim), uAGm, kRows * kDim);
    DataCopy(TileUb<bfloat16_t>(qBase + kQOffUB, kRows * kDim), uBGm, kRows * kDim);
    DataCopy(TileUb<bfloat16_t>(qBase + kQOffWB, kRows * kDim), wBGm, kRows * kDim);
    DataCopy(TileUb<bfloat16_t>(qBase + kQOffK0, kRows * kLaneRows), k0Gm[kOff], kRows * kLaneRows);
    DataCopy(TileUb<bfloat16_t>(qBase + kQOffK1, kRows * kLaneRows), k1Gm[kOff], kRows * kLaneRows);
    DataCopy(TileUb<float>(qBase + kQOffDA, kDim), dAGm, kDim);
    DataCopy(TileUb<float>(qBase + kQOffDB, kDim), dBGm, kDim);
}

__aicore__ inline void PrefetchTailPairUb(GM_ADDR cacheBase, uint32_t head, uint32_t cacheChunks,
                                          uint32_t c0, uint32_t count, uint32_t lane)
{
    const uint32_t qBase = kQuadBankBaseUb;
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0);
    GlobalTensor<float> d0Gm;
    d0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p0 + KcpCache32::kOffDecay));
    if (count == 2) {
        GM_ADDR pA = (lane == 0U) ? p0 : KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 1);
        GlobalTensor<bfloat16_t> uAGm;
        uAGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pA + KcpCache32::kOffU));
        DataCopy(TileUb<bfloat16_t>(qBase + kQOffUA, kRows * kDim), uAGm, kRows * kDim);
        DataCopy(TileUb<float>(qBase + kQOffDA, kDim), d0Gm, kDim);
    } else {
        GlobalTensor<bfloat16_t> u0Gm;
        u0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffU));
        DataCopy(TileUb<bfloat16_t>(qBase + kQOffUA, kHalfRows * kDim), u0Gm[lane * kHalfRows * kDim], kHalfRows * kDim);
        DataCopy(TileUb<float>(kD0Ub, kDim), d0Gm, kDim);
    }
}

__aicore__ inline void PackStateToL1(uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto sUb = TileUb<float>(kSUb, kLaneRows * kWidth);
    auto packed = TileUb<bfloat16_t>(kPackUb, kLaneRows * kWidth);
    auto* src = reinterpret_cast<__ubuf__ float*>(sUb.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t blk = 0; blk < static_cast<uint16_t>((kLaneRows * kWidth) / 128U); ++blk) {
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
    auto nz = L1b(kSL1).ReinterpretCast<bfloat16_t>();
    const DataCopyParams move{kWidth / stripe, kLaneRows, 0, kLaneRows};
    DataCopy(nz[lane * kLaneRows * stripe], packed, move);
}

__aicore__ inline void InitState(uint32_t lane)
{
    auto data = TileUb<float>(kSUb, kLaneRows * kWidth);
    Duplicate(data, 0.0f, kLaneRows * kWidth);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t row = 0; row < kLaneRows; ++row) {
        const uint32_t col = kDim + lane * kLaneRows + row;
        const uint32_t st = col >> 4;
        const uint32_t ci = col & 15U;
        data.SetValue(st * (kLaneRows * 16U) + row * 16U + ci, 1.0f);
    }
    PipeBarrier<PIPE_ALL>();
    PackStateToL1(lane);
}

__aicore__ inline void PrepareScaleTiles(uint32_t dUbOff, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto d = TileUb<float>(dUbOff, kDim);
    auto tiles = TileUb<float>(kDTileUb, 4 * 128);
    const CopyRepeatParams params{1, 1, 2, 0};
    for (uint32_t s = 0; s < 4; ++s) {
        Copy(tiles[s * 128], d[lane * kLaneRows + s * stripe], 16, 8, params);
    }
    PipeBarrier<PIPE_V>();
}

// Wave 58 Opt #2 Stage 2a: compute d128 + dTiles + W_B' and publish to L1 immediately.
__aicore__ inline void MergeLevel2WB(uint32_t bank, uint32_t qBase, uint32_t pOff, uint32_t lane)
{
    constexpr uint16_t stripe = 16;

    auto wB = TileUb<bfloat16_t>(qBase + kQOffWB, kRows * kDim);
    auto pB = TileUb<float>(pOff, kRows * kWidth);
    auto wPack = TileUb<bfloat16_t>(kWPackUb, (kRows + 1U) * kDim);
    auto dA = TileUb<float>(qBase + kQOffDA, kDim);
    auto dB = TileUb<float>(qBase + kQOffDB, kDim);
    auto d128 = TileUb<float>(kD128Ub, kDim);
    auto dTiles = TileUb<float>(kDTileUb, 4 * 128);

    auto* wBUb = reinterpret_cast<__ubuf__ bfloat16_t*>(wB.GetPhyAddr());
    auto* pBUb = reinterpret_cast<__ubuf__ float*>(pB.GetPhyAddr());
    auto* wPackUb = reinterpret_cast<__ubuf__ bfloat16_t*>(wPack.GetPhyAddr());
    auto* dAUb = reinterpret_cast<__ubuf__ float*>(dA.GetPhyAddr());
    auto* dBUb = reinterpret_cast<__ubuf__ float*>(dB.GetPhyAddr());
    auto* d128Ub = reinterpret_cast<__ubuf__ float*>(d128.GetPhyAddr());
    auto* dTileUb = reinterpret_cast<__ubuf__ float*>(dTiles.GetPhyAddr());

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> dAEven, dAOdd, dBEven, dBOdd, d128Even, d128Odd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(dAEven, dAOdd, dAUb);
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(dBEven, dBOdd, dBUb);
        Mul(d128Even, dAEven, dBEven, fp32);
        Mul(d128Odd, dAOdd, dBOdd, fp32);
        DataCopy<float, StoreDist::DIST_INTLV_B32>(d128Ub, d128Even, d128Odd, fp32);
        DataCopy(dTileUb, dBEven, fp32);
        DataCopy(dTileUb + 64, dBOdd, fp32);
    }
    PipeBarrier<PIPE_V>();

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> dAEven, dAOdd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(dAEven, dAOdd, dAUb);

        for (uint16_t row = 0; row < static_cast<uint16_t>(kRows); ++row) {
            RegTensor<bfloat16_t> wVec, lo, hi;
            RegTensor<float> wEven, wOdd, pEven, pOdd;

            DataCopy(wVec, wBUb + row * kDim);
            Cast<float, bfloat16_t, bf2fZero>(wEven, wVec, bf16);
            Cast<float, bfloat16_t, bf2fOne>(wOdd, wVec, bf16);
            Mul(wEven, wEven, dAEven, fp32);
            Mul(wOdd, wOdd, dAOdd, fp32);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, pBUb + row * kWidth);
            Sub(wEven, wEven, pEven, fp32);
            Sub(wOdd, wOdd, pOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, wEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, wOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                wPackUb + row * stripe, lo, kRows + 1, bf16);
        }
    }

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    const uint32_t base = kBankBaseL1 + bank * kBankStrideL1;
    // Single contiguous 32-row MTE3 burst per lane (2x longer burst, half descriptor count!).
    const DataCopyParams pack32{kDim / stripe, static_cast<uint16_t>(kRows), 1, static_cast<uint16_t>(kPairRows - kRows)};
    auto wbL1 = L1b(base + kOffWB).ReinterpretCast<bfloat16_t>();
    DataCopy(wbL1[(lane * kRows) * stripe], wPack, pack32);
}

// Wave 58 Opt #2 Stage 2b: compute U_B' and scale/publish K_A' overlapped with Cube WS_B.
// K_A' write to L1 is transitively ordered before SendCube<kZAReady>() by MTE3 FIFO.
// Must run BEFORE PrefetchQuadUb(q+1) because it reads pOff (in bank nb).
__aicore__ inline void MergeLevel2UBAndKA(uint32_t bank, uint32_t qBase, uint32_t pOff, uint32_t lane)
{
    constexpr uint16_t stripe = 16;

    auto uB = TileUb<bfloat16_t>(qBase + kQOffUB, kRows * kDim);
    auto pB = TileUb<float>(pOff, kRows * kWidth);
    auto k0 = TileUb<bfloat16_t>(qBase + kQOffK0, kRows * kLaneRows);
    auto k1 = TileUb<bfloat16_t>(qBase + kQOffK1, kRows * kLaneRows);
    auto dTiles = TileUb<float>(kDTileUb, 4 * 128);

    auto* uBUb = reinterpret_cast<__ubuf__ bfloat16_t*>(uB.GetPhyAddr());
    auto* pBUb = reinterpret_cast<__ubuf__ float*>(pB.GetPhyAddr());
    auto* k0Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(k0.GetPhyAddr());
    auto* k1Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(k1.GetPhyAddr());
    auto* dTileUb = reinterpret_cast<__ubuf__ float*>(dTiles.GetPhyAddr());

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();

        for (uint16_t row = 0; row < static_cast<uint16_t>(kRows); ++row) {
            RegTensor<bfloat16_t> uVec, lo, hi;
            RegTensor<float> uEven, uOdd, pEven, pOdd;

            DataCopy(uVec, uBUb + row * kDim);
            Cast<float, bfloat16_t, bf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, bf2fOne>(uOdd, uVec, bf16);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, pBUb + row * kWidth + kDim);
            Sub(uEven, uEven, pEven, fp32);
            Sub(uOdd, uOdd, pOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy(uBUb + row * kDim, lo, bf16);
        }

        // Scale K_A = [K0'; K1] by d_B in-place in NZ.
        const uint32_t laneBlkOff = lane * 32U;
        for (uint16_t s = 0; s < 4; ++s) {
            RegTensor<float> scEven, scOdd;
            DataCopy<float, LoadDist::DIST_BLK>(scEven, dTileUb + laneBlkOff + s * 8);
            DataCopy<float, LoadDist::DIST_BLK>(scOdd, dTileUb + 64 + laneBlkOff + s * 8);
            for (uint16_t blk = 0; blk < 4; ++blk) {
                const uint32_t off = s * kRows * stripe + blk * 128;
                RegTensor<bfloat16_t> x0, x1, lo, hi;
                RegTensor<float> even, odd;

                DataCopy(x0, k0Ub + off);
                Cast<float, bfloat16_t, bf2fZero>(even, x0, bf16);
                Cast<float, bfloat16_t, bf2fOne>(odd, x0, bf16);
                Mul(even, even, scEven, fp32);
                Mul(odd, odd, scOdd, fp32);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy(k0Ub + off, lo, bf16);

                DataCopy(x1, k1Ub + off);
                Cast<float, bfloat16_t, bf2fZero>(even, x1, bf16);
                Cast<float, bfloat16_t, bf2fOne>(odd, x1, bf16);
                Mul(even, even, scEven, fp32);
                Mul(odd, odd, scOdd, fp32);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy(k1Ub + off, lo, bf16);
            }
        }
    }

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    const uint32_t base = kBankBaseL1 + bank * kBankStrideL1;
    auto kaL1 = L1b(base + kOffKA).ReinterpretCast<bfloat16_t>();
    DataCopy(kaL1[lane * 4 * kPairRows * stripe], k0, DataCopyParams{4, kRows, 0, kRows});
    DataCopy(kaL1[(lane * 4 * kPairRows + kRows) * stripe], k1, DataCopyParams{4, kRows, 0, kRows});
}

__aicore__ inline void ComputeZAndPublish(
    uint32_t wsOff, uint32_t uOff, uint32_t zDstL1, uint32_t zPackOff, uint32_t count, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    constexpr uint16_t bf16PerReg = 128;
    const uint16_t nRows = static_cast<uint16_t>(count == 2 ? kRows : kHalfRows);
    const uint16_t padRows = static_cast<uint16_t>(nRows + 1U);
    const uint16_t zStride = static_cast<uint16_t>(count == 2 ? kPairRows : kRows);

    auto ws = TileUb<float>(wsOff, static_cast<uint32_t>(nRows) * kWidth);
    auto u = TileUb<bfloat16_t>(uOff, static_cast<uint32_t>(nRows) * kDim);
    auto zPack = TileUb<bfloat16_t>(zPackOff, static_cast<uint32_t>(padRows) * kWidth);

    auto* wsUb = reinterpret_cast<__ubuf__ float*>(ws.GetPhyAddr());
    auto* uUb = reinterpret_cast<__ubuf__ bfloat16_t*>(u.GetPhyAddr());
    auto* dstUb = reinterpret_cast<__ubuf__ bfloat16_t*>(zPack.GetPhyAddr());

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> zero;
        Duplicate(zero, 0.0f);
        for (uint16_t row = 0; row < nRows; ++row) {
            {
                RegTensor<float> wsEven, wsOdd, uEven, uOdd;
                RegTensor<bfloat16_t> uVec, lo, hi;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * kWidth);
                DataCopy(uVec, uUb + row * kDim);
                Cast<float, bfloat16_t, bf2fZero>(uEven, uVec, bf16);
                Cast<float, bfloat16_t, bf2fOne>(uOdd, uVec, bf16);
                Sub(wsEven, uEven, wsEven, fp32);
                Sub(wsOdd, uOdd, wsOdd, fp32);
                Cast<bfloat16_t, float, f2bfZero>(lo, wsEven, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, wsOdd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    dstUb + row * stripe, lo, padRows, bf16);
            }
            {
                RegTensor<float> wsEven, wsOdd;
                RegTensor<bfloat16_t> lo, hi;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(
                    wsEven, wsOdd, wsUb + row * kWidth + bf16PerReg);
                Sub(wsEven, zero, wsEven, fp32);
                Sub(wsOdd, zero, wsOdd, fp32);
                Cast<bfloat16_t, float, f2bfZero>(lo, wsEven, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, wsOdd, fp32);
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

    auto zL1 = L1b(zDstL1).ReinterpretCast<bfloat16_t>();
    const DataCopyParams write{kWidth / stripe, nRows, 1, static_cast<uint16_t>(zStride - nRows)};
    DataCopy(zL1[(lane * nRows) * stripe], zPack, write);
}

template<bool PublishNext, uint32_t Col = 0, uint32_t Width = kWidth>
__aicore__ inline void UpdateStateAndMaybePack(uint32_t dUbOff, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    constexpr uint16_t bf16PerReg = 128;

    static_assert(Col % stripe == 0 && Width % stripe == 0 && Col + Width <= kWidth);
    auto s = TileUb<float>(kSUb + Col * kLaneRows * sizeof(float), kLaneRows * Width);
    auto ds = TileUb<float>(kDsUb + Col * kLaneRows * sizeof(float), kLaneRows * Width);
    auto d = TileUb<float>(dUbOff + lane * kLaneRows * sizeof(float), kLaneRows);
    auto packed = TileUb<bfloat16_t>(kPackUb + Col * kLaneRows * sizeof(bfloat16_t), kLaneRows * Width);

    auto* sUb = reinterpret_cast<__ubuf__ float*>(s.GetPhyAddr());
    auto* dsUb = reinterpret_cast<__ubuf__ float*>(ds.GetPhyAddr());
    auto* dUb = reinterpret_cast<__ubuf__ float*>(d.GetPhyAddr());
    auto* nzUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t j = 0; j < static_cast<uint16_t>(kLaneRows / 16U); ++j) {
            RegTensor<float> g1, g2;
            DataCopy<float, LoadDist::DIST_E2B_B32>(g1, dUb + j * 16U);
            DataCopy<float, LoadDist::DIST_E2B_B32>(g2, dUb + j * 16U + 8U);
            for (uint16_t st = 0; st < static_cast<uint16_t>(Width / stripe); ++st) {
                const uint32_t off = st * (kLaneRows * stripe) + j * (16U * stripe);
                RegTensor<float> even, odd, dEven, dOdd;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, sUb + off);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dsUb + off);
                AscendC::Reg::MulAddDst(dEven, even, g1, fp32);
                AscendC::Reg::MulAddDst(dOdd, odd, g1, fp32);
                DataCopy<float, StoreDist::DIST_INTLV_B32>(sUb + off, dEven, dOdd, fp32);
                if constexpr (PublishNext) {
                    RegTensor<bfloat16_t> lo, hi;
                    Cast<bfloat16_t, float, f2bfZero>(lo, dEven, fp32);
                    Cast<bfloat16_t, float, f2bfOne>(hi, dOdd, fp32);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                    DataCopy(nzUb + off, lo, bf16);
                }
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, sUb + off + 128U);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dsUb + off + 128U);
                AscendC::Reg::MulAddDst(dEven, even, g2, fp32);
                AscendC::Reg::MulAddDst(dOdd, odd, g2, fp32);
                DataCopy<float, StoreDist::DIST_INTLV_B32>(sUb + off + 128U, dEven, dOdd, fp32);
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
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1b(kSL1).ReinterpretCast<bfloat16_t>();
        const DataCopyParams move{Width / stripe, kLaneRows, 0, kLaneRows};
        DataCopy(nz[Col * kDim + lane * kLaneRows * stripe], packed, move);
    }
}

__aicore__ inline void ExportState(GM_ADDR state, uint32_t lane)
{
    auto nz = TileUb<float>(kSUb, kLaneRows * kWidth);
    auto nd = TileUb<float>(kDsUb, kLaneRows * kWidth);
    auto* src = reinterpret_cast<__ubuf__ float*>(nz.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ float*>(nd.GetPhyAddr());
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__ {
        uint32_t cnt = 16U;
        MaskReg m16 = UpdateMask<float>(cnt);
        for (uint16_t st = 0; st < static_cast<uint16_t>(kWidth / 16U); ++st) {
            const uint32_t stBase = static_cast<uint32_t>(st) * kLaneRows * 16U;
            const uint32_t colBase = static_cast<uint32_t>(st) * 16U;
            for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
                RegTensor<float> v;
                DataCopy(v, src + stBase + row * 16U);
                DataCopy(dst + row * kWidth + colBase, v, m16);
            }
        }
    }
    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state));
    outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    PipeBarrier<PIPE_ALL>();
    DataCopy(outGm[lane * kLaneRows * kWidth], nd, kLaneRows * kWidth);
    PipeBarrier<PIPE_ALL>();
}

template<bool Cube = false, bool TailSlicesOnly = false>
__aicore__ __attribute__((noinline)) void Run(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, GM_ADDR output,
    GM_ADDR scratch, uint32_t worker, uint32_t lane,
    bool halfSubOnly = false, uint32_t waveHeadBegin = 0U,
    uint32_t waveHeadEnd = 0U, bool saveHalfMidpoint = false)
{
    (void)scratch;
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = static_cast<uint32_t>(bounds[1] - bounds[0]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    if (chunks == 0) {
        return;
    }
    const uint32_t fullChunks = length / kRows;
    const uint32_t pSplit = KcpCache32::TailSplitGroup(p.heads, p.workers, chunks);
    if constexpr (TailSlicesOnly) {
        if (pSplit <= 1U) {
            return;
        }
    }
    const uint32_t hBase = pSplit > 1U ? (p.heads / p.workers) * p.workers : p.heads;
    const uint32_t tailHeads = p.heads - hBase;
    const bool waveRange = (!halfSubOnly && !TailSlicesOnly && waveHeadEnd > waveHeadBegin);

    uint32_t hc0 = 0U, hc1 = 0U;
    KcpCache32::TailSplitChunkRange(chunks, 2U, 0U, hc0, hc1);

    const uint32_t waveSpan = waveRange ? (waveHeadEnd - waveHeadBegin) : 0U;
    const uint32_t halfEnd = (waveHeadEnd > waveHeadBegin) ? waveHeadEnd : p.heads;
    const uint32_t fullIters = halfSubOnly
        ? ((worker < p.workers && waveHeadBegin + worker < halfEnd) ? 1U : 0U)
        : (waveRange
            ? (worker < waveSpan ? ((waveSpan - 1U - worker) / p.workers + 1U) : 0U)
            : ((!TailSlicesOnly && worker < hBase) ? ((hBase - 1U - worker) / p.workers + 1U) : 0U));
    const uint32_t tailIdx = worker / pSplit;
    const uint32_t subId = worker % pSplit;
    const uint32_t hasTailIter = (!halfSubOnly && !waveRange && pSplit > 1U && tailIdx < tailHeads) ? 1U : 0U;
    const uint32_t totalIters = fullIters + hasTailIter;
    for (uint32_t it = 0; it < totalIters; ++it) {
        uint32_t head = 0, cBegin = 0, cEnd = chunks;
        GM_ADDR stateGm = nullptr;
        GM_ADDR halfSubGm = nullptr;
        if (it < fullIters) {
            if (halfSubOnly) {
                head = waveHeadBegin + worker;
                KcpCache32::TailSplitChunkRange(chunks, 2U, 0U, cBegin, cEnd);
                stateGm = KcpCache32::TailSubSummaryAddr(
                    cacheBase, p.CacheHeads(), p.prepareCacheChunks, worker);
            } else if (waveRange) {
                head = waveHeadBegin + worker + it * p.workers;
                stateGm = output + static_cast<uint64_t>(head) * kDim * kWidth * sizeof(float);
                if (saveHalfMidpoint && it == 0U && worker < p.workers) {
                    halfSubGm = KcpCache32::TailSubSummaryAddr(
                        cacheBase, p.CacheHeads(), p.prepareCacheChunks, worker);
                }
            } else {
                head = worker + it * p.workers;
                stateGm = output + static_cast<uint64_t>(head) * kDim * kWidth * sizeof(float);
                if (saveHalfMidpoint && it == 0U && worker < p.workers) {
                    halfSubGm = KcpCache32::TailSubSummaryAddr(
                        cacheBase, p.CacheHeads(), p.prepareCacheChunks, worker);
                }
            }
        } else {
            head = hBase + tailIdx;
            KcpCache32::TailSplitChunkRange(chunks, pSplit, subId, cBegin, cEnd);
            stateGm = KcpCache32::TailSubSummaryAddr(
                cacheBase, p.CacheHeads(), p.prepareCacheChunks, tailIdx * pSplit + subId);
        }
        const uint32_t headSlot = KcpCache32::CacheHeadSlot(head, p.CacheHeads());
        const uint32_t pairCap = cEnd < fullChunks ? cEnd : fullChunks;
        const uint32_t pairEnd = cBegin + ((pairCap > cBegin ? (pairCap - cBegin) : 0U) & ~1U);
        const uint32_t quads = (pairEnd - cBegin) / 4U;
        const uint32_t tailPairStart = cBegin + quads * 4U;
        const uint32_t hasTailPair = (tailPairStart < pairEnd) ? 1U : 0U;
        const uint32_t numSingles = cEnd - pairEnd;
        const uint32_t tailSteps = hasTailPair + numSingles;
        const uint32_t halfQuads = (halfSubGm != nullptr && cBegin == 0U && hc1 <= pairEnd && (hc1 % 4U) == 0U)
            ? (hc1 / 4U) : 0U;
        const bool doMidpoint = (halfQuads > 0U) && ((halfQuads < quads) || (halfQuads == quads && tailSteps > 0U));

        InitState(lane);
        SendCube<kSReady>();

        // Track MTE3 reads of kPackUb[0..16K] (0), kPackUb[16..32K] (1), kWPackUb (2).
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);
        SetFlag<HardEvent::MTE3_V>(2);
        SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(1);

        if (quads > 0U) {
            PrefetchQuadUb(cacheBase, headSlot, p.prepareCacheChunks, cBegin, 0, lane);
            SetFlag<HardEvent::MTE2_V>(0);
        } else {
            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0);
        }

        for (uint32_t q = 0; q < quads; ++q) {
            const uint32_t b = q & 1U;
            const uint32_t nb = 1U - b;
            const uint32_t qBase = kQuadBankBaseUb + b * kQuadBankStrideUb;
            const uint32_t pOff = kQuadBankBaseUb + nb * kQuadBankStrideUb;
            const bool isFinalBlock = (q + 1 == quads) && (tailSteps == 0U);

            WaitFlag<HardEvent::MTE2_V>(b);

            // Wave 39-A Bubble A: MergeLevel2 reads early-drained P_B from alternate bank nb BEFORE prefetching q+1 into nb.
            WaitCube<kMergeReady>();
            WaitFlag<HardEvent::MTE3_V>(2);
            MergeLevel2WB(b, qBase, pOff, lane);
            SetFlag<HardEvent::MTE3_V>(2);
            SendCube<kBlockReady>();

            MergeLevel2UBAndKA(b, qBase, pOff, lane);
            SetFlag<HardEvent::MTE3_MTE2>(b);

            if (q + 1 < quads) {
                SetFlag<HardEvent::V_MTE2>(2);
                WaitFlag<HardEvent::V_MTE2>(nb);
                WaitFlag<HardEvent::MTE3_MTE2>(nb);
                WaitFlag<HardEvent::V_MTE2>(2);
                PrefetchQuadUb(cacheBase, headSlot, p.prepareCacheChunks, cBegin + (q + 1) * 4, nb, lane);
                SetFlag<HardEvent::MTE2_V>(nb);
            }

            WaitCube<kWsAReady>();
            WaitFlag<HardEvent::MTE3_V>(0);
            ComputeZAndPublish(kWsAUb, qBase + kQOffUA, kZAL1, kPackUb, 2, lane);
            SetFlag<HardEvent::MTE3_V>(0);
            SendCube<kZAReady>();

            // Z_B = [U_B' | 0] - WS_B -> kZBL1 -> ZERO stall waiting for MergeLevel2 MTE3!
            WaitCube<kWsBReady>();
            WaitFlag<HardEvent::MTE3_V>(1);
            ComputeZAndPublish(kWsBUb, qBase + kQOffUB, kZBL1, kPackUb + 17 * kKiB, 2, lane);
            SetFlag<HardEvent::MTE3_V>(1);
            SetFlag<HardEvent::V_MTE2>(b);
            SendCube<kZBReady>();

            // Both Z reads must retire before either half of the shared pack buffer is written.
            WaitCube<kWsAReady>();
            if (doMidpoint && q == halfQuads) {
                WaitFlag<HardEvent::MTE3_V>(3);
            }
            if (isFinalBlock) {
                UpdateStateAndMaybePack<false, 0, kDim>(kD128Ub, lane);
                WaitCube<kDsReady>();
                UpdateStateAndMaybePack<false, kDim, kDim>(kD128Ub, lane);
                ExportState(stateGm, lane);
            } else {
                WaitFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(1);
                UpdateStateAndMaybePack<true, 0, kDim>(kD128Ub, lane);
                WaitCube<kDsReady>();
                UpdateStateAndMaybePack<true, kDim, kDim>(kD128Ub, lane);
                SetFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_V>(1);
                if (doMidpoint && (q + 1U == halfQuads)) {
                    ExportState(halfSubGm, lane);
                    SetFlag<HardEvent::MTE3_V>(3);
                }
                SendCube<kSReady>();
            }
        }

        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::MTE3_V>(2);
        if (doMidpoint && halfQuads == quads) {
            WaitFlag<HardEvent::MTE3_V>(3);
        }
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);

        // Tail steps: optional 1 pre-merged 64-token pair + 0..2 raw 32-token single chunks.
        for (uint32_t ts = 0; ts < tailSteps; ++ts) {
            const bool isPair = (ts == 0U && hasTailPair != 0U);
            const uint32_t c0 = isPair ? tailPairStart : (pairEnd + (ts - hasTailPair));
            const uint32_t count = isPair ? 2U : 1U;
            const bool isLast = (ts + 1U == tailSteps);

            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            PrefetchTailPairUb(cacheBase, headSlot, p.prepareCacheChunks, c0, count, lane);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            WaitCube<kWsAReady>();
            ComputeZAndPublish(kWsAUb, kQuadBankBaseUb + kQOffUA, kZAL1, kPackUb, count, lane);
            SendCube<kZAReady>();

            WaitCube<kDsReady>();
            const uint32_t dOff = count == 2 ? (kQuadBankBaseUb + kQOffDA) : kD0Ub;
            if (isLast) {
                UpdateStateAndMaybePack<false>(dOff, lane);
                ExportState(stateGm, lane);
            } else {
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                UpdateStateAndMaybePack<true>(dOff, lane);
                SendCube<kSReady>();
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}
#endif
} // namespace KcpBlockSummary128
#endif
