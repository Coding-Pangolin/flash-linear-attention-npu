// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "prepare_cache.h"
#include "window_forward.h"
#include "../forward_exchange.h"

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
namespace KcpBlockSummary64 {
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

// Cross-core flags (isolated within KcpBlockSummary64, mode 4 supports 0..7).
enum Flag : uint16_t {
    kSReady = 0,
    kMergeReady = 1,
    kBlockReady = 2,
    kWsReady = 3,
    kZReady = 4,
    kDsReady = 5,
    kFlagAck = 6,
    kZ0Ready = 7,       // W66 T1.2: AIV -> Cube chunk-0 Z0 + K0' ready (MTE3 FIFO order)
};

// Cube L1 layout (total 272 KiB / 512 KiB; unchanged total footprint).
constexpr uint32_t kSL1 = 0;                            // [128, 256] BF16 NZ (64 KiB; E is first 32 KiB)
constexpr uint32_t kZ64L1 = 64 * kKiB;                  // [2 x 32, 256] BF16 NZ (32 KiB: Z0 | Z1)
constexpr uint32_t kZ0L1 = kZ64L1;                      // [32, 256]  BF16 NZ (16 KiB)
constexpr uint32_t kZ1L1 = kZ64L1 + 16 * kKiB;          // [32, 256]  BF16 NZ (16 KiB)
constexpr uint32_t kM10L1 = 96 * kKiB;                  // [32, 32]   BF16 NZ (2 KiB)
constexpr uint32_t kBankBaseL1 = 112 * kKiB;            // 2 banks x 80 KiB (112..272 KiB)
constexpr uint32_t kBankStrideL1 = 80 * kKiB;
constexpr uint32_t kBankOffWU0 = 0;                     // [32, 256]  BF16 NZ (16 KiB: W0 | U0)
constexpr uint32_t kBankOffK0 = 16 * kKiB;              // [32, 128]  BF16 NZ (8 KiB)
constexpr uint32_t kBankOffW1 = 24 * kKiB;              // [32, 128]  BF16 NZ (8 KiB)
constexpr uint32_t kBankOffW64 = 32 * kKiB;             // [64, 128]  BF16 NZ (16 KiB: W0; W1')
constexpr uint32_t kBankOffK64 = 48 * kKiB;             // [2 x 32, 128] BF16 NZ (16 KiB: K0' | K1)
constexpr uint32_t kBankOffK0p = kBankOffK64;           // [32, 128]  BF16 NZ (8 KiB: K0')
constexpr uint32_t kBankOffK1 = kBankOffK64 + 8 * kKiB; // [32, 128]  BF16 NZ (8 KiB: K1)

// Cube L0C layout (total 256 KiB / 256 KiB, all 4 buffers disjoint).
constexpr uint32_t kM10L0c = 0;                         // [32, 32]   FP32 (4 KiB)
constexpr uint32_t kP1L0c = 16 * kKiB;                  // [32, 256]  FP32 (32 KiB: 16..48 KiB)
constexpr uint32_t kWsL0c = 48 * kKiB;                  // [64, 256]  FP32 (64 KiB: 48..112 KiB)
constexpr uint32_t kDsL0c = 128 * kKiB;                 // [128, 256] FP32 (128 KiB: 128..256 KiB)

// AIV UB layout (total 236 KiB / 256 KiB per lane).
constexpr uint32_t kSUb = 0;                            // [64, 256]  FP32 (64 KiB: 0..64 KiB)
constexpr uint32_t kDsUb = 64 * kKiB;                   // [64, 256]  FP32 (64 KiB: 64..128 KiB)
constexpr uint32_t kPackUb = 128 * kKiB;                // [64, 256]  BF16 NZ (32 KiB: S pack / Z pack)
constexpr uint32_t kWsUb = 160 * kKiB;                  // [32, 256]  FP32 (32 KiB: WS0 + WS1)
constexpr uint32_t kP1Ub = 192 * kKiB;                  // [16, 256]  FP32 (16 KiB: P1_W | P1_U)
constexpr uint32_t kU0Ub = 208 * kKiB;                  // [16, 128]  BF16 ND (4 KiB)
constexpr uint32_t kU1Ub = 212 * kKiB;                  // [16, 128]  BF16 ND (4 KiB, in-place -> U1')
constexpr uint32_t kW1Ub = 216 * kKiB;                  // [16, 128]  BF16 ND (4 KiB)
constexpr uint32_t kW1pPackUb = 220 * kKiB;             // [16, 128]  BF16 NZ (4 KiB)
constexpr uint32_t kK0Ub = 224 * kKiB;                  // [32, 64]   BF16 NZ (4 KiB, in-place -> K0')
constexpr uint32_t kD0Ub = 228 * kKiB;                  // [128]      FP32 (512 B)
constexpr uint32_t kD1Ub = 228 * kKiB + 512;            // [128]      FP32 (512 B)
constexpr uint32_t kD64Ub = 229 * kKiB;                 // [128]      FP32 (512 B)
constexpr uint32_t kD1TileUb = 230 * kKiB;              // [4, 8, 16] FP32 (2 KiB: 4 stripes)
constexpr uint32_t kFlagUb = 232 * kKiB;                // [64]       FP32/U32 scratch (256 B)
static_assert(kFlagUb + 256 <= 256 * kKiB);

__aicore__ inline bool IsCheckPair(uint32_t pair)
{
    return pair == 0 || pair == 1 || pair == 3 || pair == 7 || pair == 15 || pair == 31;
}

__aicore__ inline uint32_t CheckSlotIndex(uint32_t pair)
{
    if (pair == 0) return 0;
    if (pair == 1) return 1;
    if (pair == 3) return 2;
    if (pair == 7) return 3;
    if (pair == 15) return 4;
    return 5;
}

#if defined(__DAV_C310_CUBE__)
static constexpr FixpipeConfig kFixRowMajorUb{CO2Layout::ROW_MAJOR, true};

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

__aicore__ inline void PrefetchPairL1(GM_ADDR cacheBase, uint32_t head, uint32_t cacheChunks,
                                      uint32_t c0, uint32_t count, uint32_t bank)
{
    const uint32_t base = kBankBaseL1 + bank * kBankStrideL1;
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0);
    GlobalTensor<bfloat16_t> w0Gm, u0Gm, k0Gm;
    w0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffW));
    u0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffU));
    k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffKbar));

    DataCopy(L1b<bfloat16_t>(base + kBankOffWU0), w0Gm,
             Nd2NzParams{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                         static_cast<uint16_t>(kDim), static_cast<uint16_t>(kRows), 1, 0});
    DataCopy(L1b<bfloat16_t>(base + kBankOffK0), k0Gm, kRows * kDim);
    if (count == 2) {
        GM_ADDR p1 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 1);
        GlobalTensor<bfloat16_t> w1Gm, k1Gm;
        w1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffW));
        k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffKbar));

        DataCopy(L1b<bfloat16_t>(base + kBankOffWU0 + kRows * kDim * sizeof(bfloat16_t)), u0Gm,
                 Nd2NzParams{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                             static_cast<uint16_t>(kDim), static_cast<uint16_t>(kRows), 1, 0});
        DataCopy(L1b<bfloat16_t>(base + kBankOffW1), w1Gm,
                 Nd2NzParams{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                             static_cast<uint16_t>(kDim), static_cast<uint16_t>(kRows), 1, 0});
        // Place W0 in rows 0..31 of W64 [64, 128] NZ, and K1 as contiguous [32, 128] NZ at kBankOffK1.
        DataCopy(L1b<bfloat16_t>(base + kBankOffW64), w0Gm,
                 Nd2NzParams{1, static_cast<uint16_t>(kRows), static_cast<uint16_t>(kDim), 0,
                             static_cast<uint16_t>(kDim), static_cast<uint16_t>(kPairRows), 1, 0});
        DataCopy(L1b<bfloat16_t>(base + kBankOffK1), k1Gm, kRows * kDim);
    }
}

__aicore__ inline void ComputeMergeCube(
    uint32_t base,
    const LocalTensor<bfloat16_t>& a0, const LocalTensor<bfloat16_t>& b0,
    const LocalTensor<bfloat16_t>& m10L1,
    const LocalTensor<float>& m10L0c, const LocalTensor<float>& p1L0c,
    const MmadParams& mmM10, const MmadParams& mmP1,
    const DataCopyCO12DstParams& fixM10,
    const FixpipeParamsArch3510<CO2Layout::ROW_MAJOR>& fixP1)
{
    // Step 1: M10 = W1 @ K0^T -> L1 [32, 32] BF16 NZ.
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadData(a0, L1b<bfloat16_t>(base + kBankOffW1), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
    LoadData(b0, L1b<bfloat16_t>(base + kBankOffK0), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(0);
    Mmad(m10L0c, a0, b0, mmM10);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);

    WaitFlag<HardEvent::M_FIX>(0);
    DataCopy(m10L1, m10L0c, fixM10);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_MTE1>(0);

    // Step 2: P1 = M10 @ [W0 | U0] -> UB [16, 256] FP32 per lane.
    WaitFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadData(a0, m10L1, LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
    LoadData(b0, L1b<bfloat16_t>(base + kBankOffWU0), LoadData2DParamsV2{0, 0, 2, 16, 2, 16, true, 0});
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(p1L0c, a0, b0, mmP1);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(1);

    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kP1Ub), p1L0c, fixP1);
    SetFlag<HardEvent::FIX_M>(1);
    SendLanes<kMergeReady>();
}

template<bool Cube = true>
__aicore__ __attribute__((noinline)) void Run(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, [[maybe_unused]] GM_ADDR output,
    GM_ADDR scratch, uint32_t worker, [[maybe_unused]] uint32_t lane,
    uint32_t headBegin = 0U, uint32_t headEnd = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = static_cast<uint32_t>(bounds[1] - bounds[0]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    const uint32_t pairs = (chunks + 1) / 2;
    if (pairs == 0) {
        return;
    }

    WindowForward<bfloat16_t> cfg;
    cfg.Init();

    const auto a0 = L0a<bfloat16_t>(0);
    const auto a1 = L0a<bfloat16_t>(8 * kKiB);
    const auto b0 = L0b<bfloat16_t>(0);
    const auto b1 = L0b<bfloat16_t>(16 * kKiB);
    const auto m10L0c = L0c<float>(kM10L0c);
    const auto p1L0c = L0c<float>(kP1L0c);
    const auto wsL0c = L0c<float>(kWsL0c);
    const auto dsL0c = L0c<float>(kDsL0c);
    const auto sL1 = L1b<bfloat16_t>(kSL1);
    const auto z0L1 = L1b<bfloat16_t>(kZ0L1);
    const auto z1L1 = L1b<bfloat16_t>(kZ1L1);
    const auto m10L1 = L1b<bfloat16_t>(kM10L1);

    DataCopyCO12DstParams fixM10;
    fixM10.nSize = kRows;
    fixM10.mSize = kRows;
    fixM10.dstStride = kRows;
    fixM10.srcStride = kRows;
    fixM10.quantPre = QuantMode_t::F322BF16;
    fixM10.nz2ndEn = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixP1;
    fixP1.nSize = kWidth;
    fixP1.mSize = kRows;
    fixP1.srcStride = kRows;
    fixP1.dstStride = kWidth;
    fixP1.params.ndNum = 1;
    fixP1.dualDstCtl = 1;
    fixP1.subBlockId = false;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWs64Full, fixWs32Full, fixDsFull;
    fixWs64Full.nSize = kWidth; fixWs64Full.mSize = kRows; fixWs64Full.srcStride = kPairRows; fixWs64Full.dstStride = kWidth;
    fixWs64Full.params.ndNum = 1; fixWs64Full.dualDstCtl = 1; fixWs64Full.subBlockId = false;
    fixWs32Full = fixWs64Full; fixWs32Full.srcStride = kRows;
    fixDsFull = fixWs64Full; fixDsFull.mSize = kDim; fixDsFull.srcStride = kDim;

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixWs64E, fixWs32E, fixDsE;
    fixWs64E.nSize = kDim; fixWs64E.mSize = kRows; fixWs64E.srcStride = kPairRows; fixWs64E.dstStride = kDim;
    fixWs64E.params.ndNum = 1; fixWs64E.dualDstCtl = 1; fixWs64E.subBlockId = false;
    fixWs32E = fixWs64E; fixWs32E.srcStride = kRows;
    fixDsE = fixWs64E; fixDsE.mSize = kDim; fixDsE.srcStride = kDim;

    MmadParams mmM10{kRows, kRows, kDim, 0, false, true}; mmM10.disableGemv = true;
    MmadParams mmP1{kRows, kWidth, kRows, 0, false, true}; mmP1.disableGemv = true;
    MmadParams mmWs64Full{kPairRows, kWidth, kDim, 0, false, true}; mmWs64Full.disableGemv = true;
    MmadParams mmWs32Full{kRows, kWidth, kDim, 0, false, true}; mmWs32Full.disableGemv = true;
    MmadParams mmDs32Full{kDim, kWidth, kRows, 0, false, true}; mmDs32Full.disableGemv = true;
    MmadParams mmDs32FullAcc{kDim, kWidth, kRows, 0, false, false}; mmDs32FullAcc.disableGemv = true;

    MmadParams mmWs64E{kPairRows, kDim, kDim, 0, false, true}; mmWs64E.disableGemv = true;
    MmadParams mmWs32E{kRows, kDim, kDim, 0, false, true}; mmWs32E.disableGemv = true;
    MmadParams mmDs32E{kDim, kDim, kRows, 0, false, true}; mmDs32E.disableGemv = true;
    MmadParams mmDs32EAcc{kDim, kDim, kRows, 0, false, false}; mmDs32EAcc.disableGemv = true;

    const uint32_t end = headEnd != 0U ? headEnd : p.heads;
    uint32_t headIter = 0;
    for (uint32_t head = headBegin + worker; head < end; head += p.workers, ++headIter) {
        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::FIX_M>(2);
        SetFlag<HardEvent::FIX_M>(3);

        bool mActive = true;
        bool pendingCheck = false;
        uint32_t pendingCheckPair = 0;

        // Prefetch pair 0 and immediately compute M10 + P1 for pair 0 (overlapped with AIV InitState!).
        const uint32_t count0 = chunks > 1 ? 2U : 1U;
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        PrefetchPairL1(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, 0, count0, 0);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        if (count0 == 2) {
            ComputeMergeCube(kBankBaseL1, a0, b0, m10L1, m10L0c, p1L0c, mmM10, mmP1, fixM10, fixP1);
        }

        for (uint32_t pair = 0; pair < pairs; ++pair) {
            const uint32_t b = pair & 1U;
            const uint32_t base = kBankBaseL1 + b * kBankStrideL1;
            const uint32_t c0 = pair * 2;
            const uint32_t count = chunks - c0 >= 2 ? 2U : 1U;

            // Launch prefetch of pair + 1 into opposite L1 bank immediately.
            if (pair + 1 < pairs) {
                const uint32_t nb = 1U - b;
                const uint32_t nc0 = (pair + 1) * 2;
                const uint32_t ncount = chunks - nc0 >= 2 ? 2U : 1U;
                WaitFlag<HardEvent::MTE1_MTE2>(nb);
                PrefetchPairL1(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, nc0, ncount, nb);
                SetFlag<HardEvent::MTE2_MTE1>(nb);
            }

            // Wait S (and merged W1', K0' when count == 2).
            WaitLanes<kSReady>();
            if (pendingCheck) {
                // Ensure PIPE_S waits for both lanes' kSReady before reading flagGm.
                PipeBarrier<PIPE_ALL>();
                CrossCoreSetFlag<4, PIPE_MTE1>(kFlagAck);
                CrossCoreSetFlag<4, PIPE_MTE1>(kFlagAck + 16);
                const uint32_t slotOff = (headIter * 8U + CheckSlotIndex(pendingCheckPair)) * 128U;
                GlobalTensor<uint32_t> flagGm;
                flagGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(scratch + slotOff));
                DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flagGm);
                DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flagGm[16]);
                mActive = (flagGm.GetValue(0) | flagGm.GetValue(16)) != 0U;
                pendingCheck = false;
            }
            // Step 3: WS = W @ S -> UB.
            // Preload S into L0B while AIV finishes MergeW1AndPublish (kBlockReady only gates W1').
            WaitFlag<HardEvent::M_MTE1>(0);
            if (mActive) {
                LoadData(b0, sL1, LoadData2DParamsV2{0, 0, 8, 16, 8, 16, true, 0});
            } else {
                LoadData(b0, sL1, LoadData2DParamsV2{0, 0, 8, 8, 8, 8, true, 0});
            }
            if (count == 2) {
                WaitLanes<kBlockReady>();
                LoadData(a0, L1b<bfloat16_t>(base + kBankOffW64), LoadData2DParamsV2{0, 0, 4, 8, 4, 4, false, 0});
            } else {
                LoadData(a0, L1b<bfloat16_t>(base + kBankOffWU0), LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
            }
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);

            WaitFlag<HardEvent::FIX_M>(2);
            if (mActive) {
                Mmad(wsL0c, a0, b0, count == 2 ? mmWs64Full : mmWs32Full);
            } else {
                Mmad(wsL0c, a0, b0, count == 2 ? mmWs64E : mmWs32E);
            }
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(2);

            WaitFlag<HardEvent::M_FIX>(2);
            if (mActive) {
                if (count == 2) {
                    Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWsUb), wsL0c, fixWs64Full);
                    Fixpipe<float, float, kFixRowMajorUb>(
                        Ub<float>(kWsUb + kHalfRows * kWidth * sizeof(float)), wsL0c[kRows * 16], fixWs64Full);
                } else {
                    Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWsUb), wsL0c, fixWs32Full);
                }
            } else {
                if (count == 2) {
                    Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWsUb), wsL0c, fixWs64E);
                    Fixpipe<float, float, kFixRowMajorUb>(
                        Ub<float>(kWsUb + kHalfRows * kDim * sizeof(float)), wsL0c[kRows * 16], fixWs64E);
                } else {
                    Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kWsUb), wsL0c, fixWs32E);
                }
            }
            SetFlag<HardEvent::FIX_M>(2);
            SendLanes<kWsReady>();

            // Step 4: dS = K0'^T @ Z0 + K1^T @ Z1 -> UB (overlapped with AIV Z1 & Prefetch).
            const uint16_t nBlocks = mActive ? 16 : 8;
            if (count == 2) {
                WaitFlag<HardEvent::M_MTE1>(0);
                // K1 is already in L1 since PrefetchPairL1; preload into L0A[8..16 KiB) ahead of kZ0Ready.
                LoadData(a1, L1b<bfloat16_t>(base + kBankOffK1), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                // MTE3 FIFO guarantees K0' (Stage 2b) lands in L1 before kZ0Ready.
                WaitLanes<kZ0Ready>();
                LoadData(a0, L1b<bfloat16_t>(base + kBankOffK0p), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                SetFlag<HardEvent::MTE1_MTE2>(b);
                LoadData(b0, z0L1, LoadData2DParamsV2{0, 0, 2, nBlocks, 2, nBlocks, true, 0});
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);

                WaitFlag<HardEvent::FIX_M>(3);
                Mmad(dsL0c, a0, b0, mActive ? mmDs32Full : mmDs32E);

                // Overlap AIV Z1 publish with dS_0 MAC; b1 [16..32 KiB) & a1 [8..16 KiB) are disjoint from a0/b0.
                WaitLanes<kZReady>();
                LoadData(b1, z1L1, LoadData2DParamsV2{0, 0, 2, nBlocks, 2, nBlocks, true, 0});
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_M>(1);

                Mmad(dsL0c, a1, b1, mActive ? mmDs32FullAcc : mmDs32EAcc);
                SetFlag<HardEvent::M_MTE1>(0);
                SetFlag<HardEvent::M_FIX>(3);
            } else {
                WaitLanes<kZReady>();
                WaitFlag<HardEvent::M_MTE1>(0);
                LoadData(a0, L1b<bfloat16_t>(base + kBankOffK0), LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
                LoadData(b0, z0L1, LoadData2DParamsV2{0, 0, 2, nBlocks, 2, nBlocks, true, 0});
                SetFlag<HardEvent::MTE1_MTE2>(b);
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);

                WaitFlag<HardEvent::FIX_M>(3);
                Mmad(dsL0c, a0, b0, mActive ? mmDs32Full : mmDs32E);
                SetFlag<HardEvent::M_MTE1>(0);
                SetFlag<HardEvent::M_FIX>(3);
            }

            WaitFlag<HardEvent::M_FIX>(3);
            Fixpipe<float, float, kFixRowMajorUb>(Ub<float>(kDsUb), dsL0c, mActive ? fixDsFull : fixDsE);
            SetFlag<HardEvent::FIX_M>(3);
            SendLanes<kDsReady>();

            if (mActive && (pair + 1 < pairs) && IsCheckPair(pair)) {
                pendingCheck = true;
                pendingCheckPair = pair;
            }

            // Overlap M10 + P1 of pair + 1 with AIV UpdateState of pair!
            if (pair + 1 < pairs) {
                const uint32_t nb = 1U - b;
                const uint32_t nc0 = (pair + 1) * 2;
                const uint32_t ncount = chunks - nc0 >= 2 ? 2U : 1U;
                WaitFlag<HardEvent::MTE2_MTE1>(nb);
                if (ncount == 2) {
                    ComputeMergeCube(kBankBaseL1 + nb * kBankStrideL1, a0, b0, m10L1, m10L0c, p1L0c,
                                     mmM10, mmP1, fixM10, fixP1);
                }
            }
        }

        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(2);
        WaitFlag<HardEvent::FIX_M>(3);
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

__aicore__ inline void PrefetchPairUb(GM_ADDR cacheBase, uint32_t head, uint32_t cacheChunks,
                                      uint32_t c0, uint32_t count, uint32_t lane)
{
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0);
    GlobalTensor<bfloat16_t> u0Gm;
    GlobalTensor<float> d0Gm;
    u0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffU));
    d0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p0 + KcpCache32::kOffDecay));

    DataCopy(TileUb<bfloat16_t>(kU0Ub, kHalfRows * kDim), u0Gm[lane * kHalfRows * kDim], kHalfRows * kDim);
    DataCopy(TileUb<float>(kD0Ub, kDim), d0Gm, kDim);

    if (count == 2) {
        GM_ADDR p1 = KcpCache32::ChunkBase(cacheBase, head, cacheChunks, c0 + 1);
        GlobalTensor<bfloat16_t> u1Gm, w1Gm, k0Gm;
        GlobalTensor<float> d1Gm;
        u1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffU));
        w1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1 + KcpCache32::kOffW));
        k0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p0 + KcpCache32::kOffKbar));
        d1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p1 + KcpCache32::kOffDecay));

        DataCopy(TileUb<bfloat16_t>(kU1Ub, kHalfRows * kDim), u1Gm[lane * kHalfRows * kDim], kHalfRows * kDim);
        DataCopy(TileUb<bfloat16_t>(kW1Ub, kHalfRows * kDim), w1Gm[lane * kHalfRows * kDim], kHalfRows * kDim);
        DataCopy(TileUb<bfloat16_t>(kK0Ub, kRows * kLaneRows), k0Gm[lane * kRows * kLaneRows], kRows * kLaneRows);
        DataCopy(TileUb<float>(kD1Ub, kDim), d1Gm, kDim);
    }
}

__aicore__ inline void PackStateToL1(uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    constexpr uint16_t bf16PerReg = 128;
    auto sUb = TileUb<float>(kSUb, kLaneRows * kWidth);
    auto packed = TileUb<bfloat16_t>(kPackUb, kLaneRows * kWidth);
    auto* src = reinterpret_cast<__ubuf__ float*>(sUb.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
            for (uint16_t blk = 0; blk < 2; ++blk) {
                RegTensor<float> even, odd;
                RegTensor<bfloat16_t> lo, hi;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, src + row * kWidth + blk * bf16PerReg);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                const uint16_t nzOff = blk * kLaneRows * bf16PerReg + row * stripe;
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + nzOff, lo, kLaneRows, bf16);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    auto nz = L1b(kSL1).ReinterpretCast<bfloat16_t>();
    const DataCopyParams move{kWidth / stripe, kLaneRows, 0, kLaneRows};
    DataCopy(nz[lane * kLaneRows * stripe], packed, move);
}

__aicore__ inline void ZeroStateM()
{
    auto sUb = TileUb<float>(kSUb, kLaneRows * kWidth);
    auto* dst = reinterpret_cast<__ubuf__ float*>(sUb.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> zero;
        Duplicate(zero, 0.0f);
        for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
            DataCopy(dst + row * kWidth + kDim, zero, fp32);
            DataCopy(dst + row * kWidth + kDim + 64, zero, fp32);
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void InitState(uint32_t lane)
{
    auto data = TileUb<float>(kSUb, kLaneRows * kWidth);
    Duplicate(data, 0.0f, kLaneRows * kWidth);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t row = 0; row < kLaneRows; ++row) {
        data.SetValue(row * kWidth + kDim + lane * kLaneRows + row, 1.0f);
    }
    PipeBarrier<PIPE_ALL>();
    PackStateToL1(lane);
}

// W66 T1.2 (Wave 58 Opt #2 Stage 2a): compute d64 + d1Tiles + W1' and publish W1' immediately
// so Cube starts WS = W64 @ S while AIV computes U1' + K0' in parallel.
__aicore__ inline void MergeW1AndPublish(uint32_t bank, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto w1 = TileUb<bfloat16_t>(kW1Ub, kHalfRows * kDim);
    auto p1 = TileUb<float>(kP1Ub, kHalfRows * kWidth);
    auto w1pPack = TileUb<bfloat16_t>(kW1pPackUb, kHalfRows * kDim);
    auto d0 = TileUb<float>(kD0Ub, kDim);
    auto d1 = TileUb<float>(kD1Ub, kDim);
    auto d64 = TileUb<float>(kD64Ub, kDim);
    auto d1Tiles = TileUb<float>(kD1TileUb, 128);

    auto* w1Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(w1.GetPhyAddr());
    auto* p1Ub = reinterpret_cast<__ubuf__ float*>(p1.GetPhyAddr());
    auto* w1pUb = reinterpret_cast<__ubuf__ bfloat16_t*>(w1pPack.GetPhyAddr());
    auto* d0Ub = reinterpret_cast<__ubuf__ float*>(d0.GetPhyAddr());
    auto* d1Ub = reinterpret_cast<__ubuf__ float*>(d1.GetPhyAddr());
    auto* d64Ub = reinterpret_cast<__ubuf__ float*>(d64.GetPhyAddr());
    auto* d1TileUb = reinterpret_cast<__ubuf__ float*>(d1Tiles.GetPhyAddr());

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> d0Even, d0Odd, d1Even, d1Odd, d64Even, d64Odd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(d0Even, d0Odd, d0Ub);
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(d1Even, d1Odd, d1Ub);
        Mul(d64Even, d0Even, d1Even, fp32);
        Mul(d64Odd, d0Odd, d1Odd, fp32);
        DataCopy<float, StoreDist::DIST_INTLV_B32>(d64Ub, d64Even, d64Odd, fp32);
        DataCopy(d1TileUb, d1Even, fp32);
        DataCopy(d1TileUb + 64, d1Odd, fp32);

        for (uint16_t row = 0; row < static_cast<uint16_t>(kHalfRows); ++row) {
            RegTensor<bfloat16_t> wVec, lo, hi;
            RegTensor<float> wEven, wOdd, pEven, pOdd;

            DataCopy(wVec, w1Ub + row * kDim);
            Cast<float, bfloat16_t, bf2fZero>(wEven, wVec, bf16);
            Cast<float, bfloat16_t, bf2fOne>(wOdd, wVec, bf16);
            Mul(wEven, wEven, d0Even, fp32);
            Mul(wOdd, wOdd, d0Odd, fp32);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, p1Ub + row * kWidth);
            Sub(wEven, wEven, pEven, fp32);
            Sub(wOdd, wOdd, pOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, wEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, wOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                w1pUb + row * stripe, lo, kHalfRows, bf16);
        }
    }

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    const uint32_t base = kBankBaseL1 + bank * kBankStrideL1;
    auto w64L1 = L1b(base + kBankOffW64).ReinterpretCast<bfloat16_t>();
    DataCopy(w64L1[(kRows + lane * kHalfRows) * stripe], w1pPack,
             DataCopyParams{kDim / stripe, kHalfRows, 0, kPairRows - kHalfRows});
}

// W66 T1.2 (Wave 58 Opt #2 Stage 2b): compute U1' + K0' in parallel with Cube WS,
// and publish K0' as a single contiguous 4 KiB burst (MTE3 FIFO orders K0' ahead of kZ0Ready).
__aicore__ inline void MergeU1AndK0AndPublish(uint32_t bank, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    auto u1 = TileUb<bfloat16_t>(kU1Ub, kHalfRows * kDim);
    auto p1 = TileUb<float>(kP1Ub, kHalfRows * kWidth);
    auto k0 = TileUb<bfloat16_t>(kK0Ub, kRows * kLaneRows);
    auto d1Tiles = TileUb<float>(kD1TileUb, 128);

    auto* u1Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(u1.GetPhyAddr());
    auto* p1Ub = reinterpret_cast<__ubuf__ float*>(p1.GetPhyAddr());
    auto* k0Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(k0.GetPhyAddr());
    auto* d1TileUb = reinterpret_cast<__ubuf__ float*>(d1Tiles.GetPhyAddr());

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();

        for (uint16_t row = 0; row < static_cast<uint16_t>(kHalfRows); ++row) {
            RegTensor<bfloat16_t> uVec, lo, hi;
            RegTensor<float> uEven, uOdd, pEven, pOdd;

            DataCopy(uVec, u1Ub + row * kDim);
            Cast<float, bfloat16_t, bf2fZero>(uEven, uVec, bf16);
            Cast<float, bfloat16_t, bf2fOne>(uOdd, uVec, bf16);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, p1Ub + row * kWidth + kDim);
            Sub(uEven, uEven, pEven, fp32);
            Sub(uOdd, uOdd, pOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy(u1Ub + row * kDim, lo, bf16);
        }

        const uint32_t laneBlkOff = lane * 32U;
        for (uint16_t s = 0; s < 4; ++s) {
            RegTensor<float> scEven, scOdd;
            DataCopy<float, LoadDist::DIST_BLK>(scEven, d1TileUb + laneBlkOff + s * 8);
            DataCopy<float, LoadDist::DIST_BLK>(scOdd, d1TileUb + 64 + laneBlkOff + s * 8);
            for (uint16_t blk = 0; blk < 4; ++blk) {
                RegTensor<bfloat16_t> x, lo, hi;
                RegTensor<float> even, odd;
                const uint32_t off = s * kRows * stripe + blk * 128;
                DataCopy(x, k0Ub + off);
                Cast<float, bfloat16_t, bf2fZero>(even, x, bf16);
                Cast<float, bfloat16_t, bf2fOne>(odd, x, bf16);
                Mul(even, even, scEven, fp32);
                Mul(odd, odd, scOdd, fp32);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy(k0Ub + off, lo, bf16);
            }
        }
    }

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    const uint32_t base = kBankBaseL1 + bank * kBankStrideL1;
    auto k0pL1 = L1b(base + kBankOffK0p).ReinterpretCast<bfloat16_t>();
    DataCopy(k0pL1[lane * 4 * kRows * stripe], k0, 4 * kRows * stripe);
}

template<bool MActive>
__aicore__ inline void ComputeZChunkAndPublish(uint32_t chunkIdx, uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    constexpr uint16_t bf16PerReg = 128;
    constexpr uint32_t activeCols = MActive ? kWidth : kDim;
    const uint32_t wsOff = kWsUb + chunkIdx * kHalfRows * activeCols * sizeof(float);
    const uint32_t uOff = chunkIdx == 0U ? kU0Ub : kU1Ub;
    const uint32_t packOff = kPackUb + chunkIdx * kHalfRows * activeCols * sizeof(bfloat16_t);
    const uint32_t dstL1Off = chunkIdx == 0U ? kZ0L1 : kZ1L1;

    auto ws = TileUb<float>(wsOff, kHalfRows * activeCols);
    auto u = TileUb<bfloat16_t>(uOff, kHalfRows * kDim);
    auto zPack = TileUb<bfloat16_t>(packOff, kHalfRows * activeCols);

    auto* wsUb = reinterpret_cast<__ubuf__ float*>(ws.GetPhyAddr());
    auto* uBase = reinterpret_cast<__ubuf__ bfloat16_t*>(u.GetPhyAddr());
    auto* packBase = reinterpret_cast<__ubuf__ bfloat16_t*>(zPack.GetPhyAddr());

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> zero;
        if constexpr (MActive) {
            Duplicate(zero, 0.0f);
        }
        for (uint16_t row = 0; row < static_cast<uint16_t>(kHalfRows); ++row) {
            // Block 0: E cols 0..127 -> U - WS
            {
                RegTensor<float> wsEven, wsOdd, uEven, uOdd;
                RegTensor<bfloat16_t> uVec, lo, hi;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(wsEven, wsOdd, wsUb + row * activeCols);
                DataCopy(uVec, uBase + row * kDim);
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
                    packBase + row * stripe, lo, kHalfRows, bf16);
            }
            if constexpr (MActive) {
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
                    packBase + kHalfRows * bf16PerReg + row * stripe, lo, kHalfRows, bf16);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    auto zL1 = L1b(dstL1Off).ReinterpretCast<bfloat16_t>();
    const DataCopyParams write{activeCols / stripe, kHalfRows, 0, static_cast<uint16_t>(kRows - kHalfRows)};
    DataCopy(zL1[(lane * kHalfRows) * stripe], zPack, write);
}

template<bool PublishNext, bool MActive, bool TrackMMax>
__aicore__ inline float UpdateStateAndMaybePack(uint32_t lane)
{
    constexpr uint16_t stripe = 16;
    constexpr uint16_t bf16PerReg = 128;
    constexpr uint32_t activeCols = MActive ? kWidth : kDim;

    auto s = TileUb<float>(kSUb, kLaneRows * kWidth);
    auto ds = TileUb<float>(kDsUb, kLaneRows * activeCols);
    auto d = TileUb<float>(kD64Ub + lane * kLaneRows * sizeof(float), kLaneRows);
    auto packed = TileUb<bfloat16_t>(kPackUb, kLaneRows * activeCols);
    auto mMaxBuf = TileUb<float>(kFlagUb, 64);

    auto* sUb = reinterpret_cast<__ubuf__ float*>(s.GetPhyAddr());
    auto* dsUb = reinterpret_cast<__ubuf__ float*>(ds.GetPhyAddr());
    auto* dUb = reinterpret_cast<__ubuf__ float*>(d.GetPhyAddr());
    auto* nzUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    auto* mMaxUb = reinterpret_cast<__ubuf__ float*>(mMaxBuf.GetPhyAddr());

    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> mMax;
        if constexpr (MActive && TrackMMax) {
            Duplicate(mMax, 0.0f);
        }
        for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
            RegTensor<float> scale;
            DataCopy<float, LoadDist::DIST_BRC_B32>(scale, dUb + row);
            // Block 0: E cols 0..127
            {
                RegTensor<float> even, odd, dEven, dOdd;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, sUb + row * kWidth);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dsUb + row * activeCols);
                Mul(even, even, scale, fp32);
                Mul(odd, odd, scale, fp32);
                Add(even, even, dEven, fp32);
                Add(odd, odd, dOdd, fp32);
                DataCopy<float, StoreDist::DIST_INTLV_B32>(sUb + row * kWidth, even, odd, fp32);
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
            if constexpr (MActive) {
                RegTensor<float> even, odd, dEven, dOdd;
                const uint16_t off = row * kWidth + bf16PerReg;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, sUb + off);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dsUb + off);
                Mul(even, even, scale, fp32);
                Mul(odd, odd, scale, fp32);
                Add(even, even, dEven, fp32);
                Add(odd, odd, dOdd, fp32);
                DataCopy<float, StoreDist::DIST_INTLV_B32>(sUb + off, even, odd, fp32);
                if constexpr (TrackMMax) {
                    RegTensor<float> aEven, aOdd;
                    Abs(aEven, even, fp32);
                    Abs(aOdd, odd, fp32);
                    Max(mMax, mMax, aEven, fp32);
                    Max(mMax, mMax, aOdd, fp32);
                }
                if constexpr (PublishNext) {
                    RegTensor<bfloat16_t> lo, hi;
                    Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                    Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                    DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                        nzUb + kLaneRows * bf16PerReg + row * stripe, lo, kLaneRows, bf16);
                }
            }
        }
        if constexpr (MActive && TrackMMax) {
            ReduceMax(mMax, mMax, fp32);
            DataCopy(mMaxUb, mMax, fp32);
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1b(kSL1).ReinterpretCast<bfloat16_t>();
        const DataCopyParams move{activeCols / stripe, kLaneRows, 0, kLaneRows};
        DataCopy(nz[lane * kLaneRows * stripe], packed, move);
    }
    if constexpr (MActive && TrackMMax) {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        return mMaxBuf.GetValue(0);
    }
    return 1.0f;
}

__aicore__ inline void ExportState(GM_ADDR state, uint32_t lane)
{
    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state));
    outGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    PipeBarrier<PIPE_ALL>();
    DataCopy(outGm[lane * kLaneRows * kWidth], TileUb<float>(kSUb, kLaneRows * kWidth), kLaneRows * kWidth);
    PipeBarrier<PIPE_ALL>();
}

template<bool Cube = false>
__aicore__ __attribute__((noinline)) void Run(
    const KcpShmem::GatherForward& p, GM_ADDR cacheBase, GM_ADDR output,
    GM_ADDR scratch, uint32_t worker, uint32_t lane,
    uint32_t headBegin = 0U, uint32_t headEnd = 0U)
{
    const auto* bounds = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
    const uint32_t length = static_cast<uint32_t>(bounds[1] - bounds[0]);
    const uint32_t chunks = (length + kRows - 1) / kRows;
    const uint32_t pairs = (chunks + 1) / 2;
    if (pairs == 0) {
        return;
    }

    const uint32_t end = headEnd != 0U ? headEnd : p.heads;
    uint32_t headIter = 0;
    for (uint32_t head = headBegin + worker; head < end; head += p.workers, ++headIter) {
        GM_ADDR stateGm = output + static_cast<uint64_t>(head) * kDim * kWidth * sizeof(float);
        bool mActive = true;

        InitState(lane);
        SetFlag<HardEvent::MTE3_V>(1);  // protects kPackUb reuse after PackStateToL1
        SetFlag<HardEvent::MTE3_V>(2);  // protects kW1pPackUb reuse across pairs
        SendCube<kSReady>();

        const uint32_t count0 = chunks > 1 ? 2U : 1U;
        PrefetchPairUb(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, 0, count0, lane);
        SetFlag<HardEvent::MTE2_V>(0);

        for (uint32_t pair = 0; pair < pairs; ++pair) {
            const uint32_t b = pair & 1U;
            const uint32_t c0 = pair * 2;
            const uint32_t count = chunks - c0 >= 2 ? 2U : 1U;
            const bool isLast = pair + 1 == pairs;

            WaitFlag<HardEvent::MTE2_V>(0);
            if (count == 2) {
                WaitCube<kMergeReady>();
                WaitFlag<HardEvent::MTE3_V>(2);
                MergeW1AndPublish(b, lane);
                SetFlag<HardEvent::MTE3_V>(2);
                SendCube<kBlockReady>();
                // Stage 2b overlaps with Cube WS = W64 @ S.
                MergeU1AndK0AndPublish(b, lane);
                SetFlag<HardEvent::MTE3_MTE2>(0);
            } else {
                DataCopy(TileUb<float>(kD64Ub, kDim), TileUb<float>(kD0Ub, kDim), kDim);
                PipeBarrier<PIPE_V>();
            }

            WaitCube<kWsReady>();
            WaitFlag<HardEvent::MTE3_V>(1);
            if (mActive) {
                ComputeZChunkAndPublish<true>(0U, lane);
                if (count == 2) {
                    SendCube<kZ0Ready>();
                    ComputeZChunkAndPublish<true>(1U, lane);
                }
            } else {
                ComputeZChunkAndPublish<false>(0U, lane);
                if (count == 2) {
                    SendCube<kZ0Ready>();
                    ComputeZChunkAndPublish<false>(1U, lane);
                }
            }
            SetFlag<HardEvent::MTE3_V>(1);
            SendCube<kZReady>();

            if (count == 2) {
                WaitFlag<HardEvent::MTE3_MTE2>(0);
            }
            // Prefetch pair + 1 into UB while Cube finishes dS_1 + Fixpipe(dS).
            if (!isLast) {
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
                const uint32_t nc0 = (pair + 1) * 2;
                const uint32_t ncount = chunks - nc0 >= 2 ? 2U : 1U;
                PrefetchPairUb(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, nc0, ncount, lane);
                SetFlag<HardEvent::MTE2_V>(0);
            }

            WaitCube<kDsReady>();
            if (isLast) {
                if (mActive) {
                    UpdateStateAndMaybePack<false, true, false>(lane);
                } else {
                    UpdateStateAndMaybePack<false, false, false>(lane);
                }
                ExportState(stateGm, lane);
            } else if (mActive && IsCheckPair(pair)) {
                WaitFlag<HardEvent::MTE3_V>(1);
                const float laneMax = UpdateStateAndMaybePack<true, true, true>(lane);
                SetFlag<HardEvent::MTE3_V>(1);
                const uint32_t slotOff = (headIter * 8U + CheckSlotIndex(pair)) * 128U;
                GlobalTensor<uint32_t> flagGm;
                flagGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(scratch + slotOff));
                auto flagUb = TileUb<uint32_t>(kFlagUb, 32);
                flagUb.SetValue(0, laneMax != 0.0f ? 1U : 0U);
                SetFlag<HardEvent::S_MTE3>(0);
                WaitFlag<HardEvent::S_MTE3>(0);
                DataCopy(flagGm[lane * 16], flagUb, 16);
                SendCube<kSReady>();

                // Wait for Cube to observe both lanes' kSReady, then read shared mActive.
                CrossCoreWaitFlag<4, PIPE_MTE2>(kFlagAck);
                DataCopy(flagUb, flagGm, 32);
                SetFlag<HardEvent::MTE2_S>(0);
                WaitFlag<HardEvent::MTE2_S>(0);
                mActive = (flagUb.GetValue(0) | flagUb.GetValue(16)) != 0U;
                if (!mActive) {
                    ZeroStateM();
                }
            } else {
                WaitFlag<HardEvent::MTE3_V>(1);
                if (mActive) {
                    UpdateStateAndMaybePack<true, true, false>(lane);
                } else {
                    UpdateStateAndMaybePack<true, false, false>(lane);
                }
                SetFlag<HardEvent::MTE3_V>(1);
                SendCube<kSReady>();
            }
        }
        WaitFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::MTE3_V>(2);
        PipeBarrier<PIPE_ALL>();
    }
}
#endif
} // namespace KcpBlockSummary64
#endif
