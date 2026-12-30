// SPDX-License-Identifier: BSD-3-Clause
// PrepTile V2.2 Cube-Side Implementation (__DAV_C310_CUBE__): Scores + WU PreMerge64.
#pragma once

#include "prep_v2_layout.h"

namespace KcpV2 {

// ============================================================================
// CUBE SIDE IMPLEMENTATION (__DAV_C310_CUBE__)
// ============================================================================
#if defined(__DAV_C310_CUBE__)

namespace DetailCube {

constexpr uint32_t kL0aBytes = 64U * 1024U;
constexpr uint32_t kL0bBytes = 64U * 1024U;
constexpr uint32_t kL0cBytes = 256U * 1024U;
constexpr uint32_t kL1Bytes  = 512U * 1024U;
constexpr uint32_t kUbBytes  = 248U * 1024U;

static constexpr AscendC::FixpipeConfig kCfgUbNz{AscendC::CO2Layout::NZ, true};

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> L0a(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::A2, off, (kL0aBytes - off) / sizeof(U));
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> L0b(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::B2, off, (kL0bBytes - off) / sizeof(U));
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> L0c(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::CO1, off, (kL0cBytes - off) / sizeof(U));
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> L1(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::A1, off, (kL1Bytes - off) / sizeof(U));
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> Ub(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::VECCALC, off, (kUbBytes - off) / sizeof(U));
}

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

__aicore__ inline __attribute__((always_inline)) void WaitBothAivMte1(uint16_t flagId)
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(flagId);
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(static_cast<uint16_t>(flagId + 16U));
}

__aicore__ inline __attribute__((always_inline)) void SignalBothAivFix(uint16_t flagId)
{
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(flagId);
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(static_cast<uint16_t>(flagId + 16U));
}

__aicore__ inline __attribute__((always_inline)) void SignalBothAivMte1(uint16_t flagId)
{
    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(flagId);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(static_cast<uint16_t>(flagId + 16U));
}

__aicore__ inline __attribute__((always_inline)) void LoadL1ToL0A(
    uint32_t l0aOff, uint32_t l1Off, uint16_t rows, uint16_t cols)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStartPosition = 0; p.kStartPosition = 0;
    p.mStep = rows / 16U;
    p.kStep = cols / 16U;
    p.srcStride = rows / 16U;
    p.dstStride = rows / 16U;
    p.ifTranspose = false;
    p.sid = 0;
    AscendC::LoadData(L0a<bfloat16_t>(l0aOff), L1<bfloat16_t>(l1Off), p);
}

// Loads [N, K] NZ from L1 into L0B as B^T ([K, N]) -> computes A @ B^T
__aicore__ inline __attribute__((always_inline)) void LoadL1ToL0B_NT(
    uint32_t l0bOff, uint32_t l1Off, uint16_t nRows, uint16_t kCols, uint16_t srcTotalRows)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStartPosition = 0; p.kStartPosition = 0;
    p.mStep = nRows / 16U;
    p.kStep = kCols / 16U;
    p.srcStride = srcTotalRows / 16U;
    p.dstStride = nRows / 16U;
    p.ifTranspose = false;
    p.sid = 0;
    AscendC::LoadData(L0b<bfloat16_t>(l0bOff), L1<bfloat16_t>(l1Off), p);
}

// Loads [K, N] NZ from L1 into L0B as B (transposed fractal) -> computes A @ B
__aicore__ inline __attribute__((always_inline)) void LoadL1ToL0B_NN(
    uint32_t l0bOff, uint32_t l1Off, uint16_t kRows, uint16_t nCols)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStartPosition = 0; p.kStartPosition = 0;
    p.mStep = kRows / 16U;
    p.kStep = nCols / 16U;
    p.srcStride = kRows / 16U;
    p.dstStride = nCols / 16U;
    p.ifTranspose = true;
    p.sid = 0;
    AscendC::LoadData(L0b<bfloat16_t>(l0bOff), L1<bfloat16_t>(l1Off), p);
}

__aicore__ inline __attribute__((always_inline)) void MmadRun(
    uint32_t l0cOff, uint32_t l0aOff, uint32_t l0bOff, uint16_t m, uint16_t n, uint16_t k, bool initZero)
{
    AscendC::MmadParams p;
    p.m = m; p.n = n; p.k = k;
    p.unitFlag = 0;
    p.cmatrixSource = false;
    p.cmatrixInitVal = initZero;
    p.disableGemv = true;
    AscendC::Mmad(L0c<float>(l0cOff), L0a<bfloat16_t>(l0aOff), L0b<bfloat16_t>(l0bOff), p);
}

__aicore__ inline __attribute__((always_inline)) void CopyL0cToL1Bf16(
    uint32_t l1Off, uint32_t l0cOff, uint16_t m, uint16_t n)
{
    AscendC::DataCopyCO12DstParams p;
    p.nSize = n;
    p.mSize = m;
    p.dstStride = m;
    p.srcStride = m;
    p.quantPre = QuantMode_t::F322BF16;
    p.nz2ndEn = false;
    AscendC::DataCopy(L1<bfloat16_t>(l1Off), L0c<float>(l0cOff), p);
}

template <bool BypassL2>
__aicore__ inline __attribute__((always_inline)) void StoreL0cToGmNdBf16(
    GM_ADDR dstAddr, uint32_t l0cOff, uint16_t m, uint16_t n)
{
    AscendC::GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstAddr));
    if constexpr (BypassL2) {
        dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fix;
    fix.nSize = n;
    fix.mSize = m;
    fix.srcStride = m;
    fix.dstStride = n;
    fix.params.ndNum = 1;
    fix.quantPre = QuantMode_t::F322BF16;
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(dst, L0c<float>(l0cOff), fix);
}

template <bool BypassL2>
__aicore__ inline __attribute__((always_inline)) void StoreL0cToGmNzBf16(
    GM_ADDR dstAddr, uint32_t l0cOff, uint16_t m, uint16_t n)
{
    AscendC::GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstAddr));
    if constexpr (BypassL2) {
        dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> fix;
    fix.nSize = n;
    fix.mSize = m;
    fix.srcStride = m;
    fix.dstStride = static_cast<uint32_t>(m) * 16U;
    fix.quantPre = QuantMode_t::F322BF16;
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dst, L0c<float>(l0cOff), fix);
}

// Compute A_kk (FP32 NZ -> dualDst UB), A_qk (BF16 NZ -> lane 0 & lane 1 UB),
// plus PreMerge64 G10_neg (Case A) and B10 (-> Zone C-Fwd GM) for a Batch of B in {1, 2} pairs.
// V2.2-B5 Two-Pass Split:
//   Pass 1 computes & Fixpipes ALL A_kk & A_qk -> UB for b=0..B-1 and IMMEDIATELY fires ScoresReady!
//   Pass 2 computes & Fixpipes G10 (-> L1) and B_10 (-> GM) 100% overlapped with AIV P2!
template <bool SingleQuantFuse, bool BypassColdZoneL2>
__aicore__ inline __attribute__((always_inline)) void CubeFormScoresBatch(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t basePair, uint32_t batchCount, uint32_t slot, uint32_t totalChunks,
    bool waitPrevScoresFix, bool& initUpper0, bool& initUpper1)
{
    using L1M = PrepL1Map<SingleQuantFuse>;
    WaitBothAivMte1(PrepFlags::P0Ready(slot));
    if (waitPrevScoresFix) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }

    // PASS 1: A_kk & A_qk ONLY (zero B_10 HBM write or G10 ahead of ScoresReady!)
    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t l0cBase = b * 24U * 1024U;
        const uint32_t kL0cAkk = l0cBase + 0U;
        const uint32_t kL0cAqk = l0cBase + 8U * 1024U;
        const bool doInitUpper = (b == 0U) ? initUpper0 : initUpper1;
        if (b == 0U) initUpper0 = false; else initUpper1 = false;

        LoadL1ToL0A(0U,               L1M::KPlus(slot, b, 0U),  32U, 128U);
        LoadL1ToL0A(8U * 1024U,       L1M::KPlus(slot, b, 1U),  32U, 128U);
        LoadL1ToL0A(16U * 1024U,      L1M::KPlusB(slot, b, 0U), 16U, 128U);
        LoadL1ToL0A(20U * 1024U,      L1M::KPlusB(slot, b, 1U), 16U, 128U);
        LoadL1ToL0B_NT(0U,            L1M::KMinus(slot, b, 0U),               16U, 128U, 32U);
        LoadL1ToL0B_NT(4U * 1024U,    L1M::KMinus(slot, b, 0U) + 16U * 16U * 2U, 16U, 128U, 32U);
        LoadL1ToL0B_NT(8U * 1024U,    L1M::KMinus(slot, b, 1U),               16U, 128U, 32U);
        LoadL1ToL0B_NT(12U * 1024U,   L1M::KMinus(slot, b, 1U) + 16U * 16U * 2U, 16U, 128U, 32U);

        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);

        MmadRun(kL0cAkk + 0U,         0U,          0U,          32U, 16U, 128U, true);
        MmadRun(kL0cAkk + 2U * 1024U, 8U * 1024U,  8U * 1024U,  32U, 16U, 128U, true);
        MmadRun(kL0cAkk + 5U * 1024U, 16U * 1024U, 4U * 1024U,  16U, 16U, 128U, true);
        MmadRun(kL0cAkk + 7U * 1024U, 20U * 1024U, 12U * 1024U, 16U, 16U, 128U, true);
        if (doInitUpper) {
            MmadRun(kL0cAkk + 4U * 1024U, 0U, 0U, 16U, 16U, 16U, true);
            MmadRun(kL0cAkk + 6U * 1024U, 0U, 0U, 16U, 16U, 16U, true);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
        LoadL1ToL0A(0U,          L1M::QPlus0(slot, b),       32U, 128U);
        LoadL1ToL0A(8U * 1024U,  L1M::Q1Neg(slot, b),        32U, 128U);
        LoadL1ToL0A(16U * 1024U, L1M::QPlusB(slot, b, 0U),   16U, 128U);
        LoadL1ToL0A(20U * 1024U, L1M::QPlusB(slot, b, 1U),   16U, 128U);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        {
            AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> fixAkk;
            fixAkk.nSize = 32U;
            fixAkk.mSize = 64U;
            fixAkk.srcStride = 64U;
            fixAkk.dstStride = 32U * 16U;
            fixAkk.quantPre = QuantMode_t::NoQuant;
            fixAkk.dualDstCtl = 1U;
            fixAkk.subBlockId = false;
            const uint32_t dstAkkUb = PrepUbMap::kAkkRecv + slot * PrepUbMap::kAkkSlotBytes + b * 4U * 1024U;
            AscendC::Fixpipe<float, float, kCfgUbNz>(Ub<float>(dstAkkUb), L0c<float>(kL0cAkk), fixAkk);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);
        MmadRun(kL0cAqk + 0U,         0U,          0U,          32U, 16U, 128U, true);
        MmadRun(kL0cAqk + 2U * 1024U, 8U * 1024U,  8U * 1024U,  32U, 16U, 128U, true);
        MmadRun(kL0cAqk + 5U * 1024U, 16U * 1024U, 4U * 1024U,  16U, 16U, 128U, true);
        MmadRun(kL0cAqk + 7U * 1024U, 20U * 1024U, 12U * 1024U, 16U, 16U, 128U, true);
        if (doInitUpper) {
            MmadRun(kL0cAqk + 4U * 1024U, 0U, 0U, 16U, 16U, 16U, true);
            MmadRun(kL0cAqk + 6U * 1024U, 0U, 0U, 16U, 16U, 16U, true);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
        {
            const uint32_t dstAqkUb = PrepUbMap::kAqkRecv + slot * PrepUbMap::kAqkSlotBytes + b * 2U * 1024U;
            AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> fixAqk;
            fixAqk.nSize = 32U;
            fixAqk.mSize = 32U;
            fixAqk.srcStride = 64U;
            fixAqk.dstStride = 32U * 16U;
            fixAqk.quantPre = QuantMode_t::F322BF16;
            fixAqk.dualDstCtl = 0U;
            fixAqk.subBlockId = false;
            AscendC::Fixpipe<bfloat16_t, float, kCfgUbNz>(Ub<bfloat16_t>(dstAqkUb), L0c<float>(kL0cAqk), fixAqk);
            fixAqk.subBlockId = true;
            AscendC::Fixpipe<bfloat16_t, float, kCfgUbNz>(
                Ub<bfloat16_t>(dstAqkUb), L0c<float>(kL0cAqk + 32U * 16U * 4U), fixAqk);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    }

    // Wake AIV P2 IMMEDIATELY once all A_kk & A_qk for the batch are queued to UB!
    SignalBothAivFix(PrepFlags::ScoresReady(slot));

    // PASS 2: PreMerge64 Phase 1 (G10 -> L1 FIRST, then B_10 -> GM) overlapped 100% with AIV P2!
    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t pair = basePair + b;
        const bool hasChunk1 = (pair * 2U + 1U) < totalChunks;
        if (!hasChunk1) continue;
        const uint32_t l0cBase = b * 24U * 1024U;
        const uint32_t kL0cG10 = l0cBase + 16U * 1024U;
        const uint32_t kL0cB10 = l0cBase + 20U * 1024U;

        LoadL1ToL0A(0U, L1M::Q1Neg(slot, b), 32U, 128U);
        LoadL1ToL0B_NT(0U, L1M::K0Neg(slot, b), 32U, 128U, 32U);
        if constexpr (!SingleQuantFuse) {
            // Read disjoint unscaled Kb1Raw bank (zero L1 WAR vs AIV P2 writing scaled K_beta1*d_0 -> Rhs(1)!)
            LoadL1ToL0A(8U * 1024U, L1M::Kb1Raw(slot, b), 32U, 128U);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);

        if constexpr (!SingleQuantFuse) {
            MmadRun(kL0cG10, 8U * 1024U, 0U, 32U, 32U, 128U, true);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(3);
        }
        MmadRun(kL0cB10, 0U, 0U, 32U, 32U, 128U, true);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(2);

        if constexpr (!SingleQuantFuse) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(3);
            CopyL0cToL1Bf16(L1M::G10(slot, b), kL0cG10, 32U, 32U);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(2);
        GM_ADDR b10Dst = ToGmAddr(args->zoneCFwdBase + (cacheBasePair + b) * kCFwdPairBytes + kCFwdOffB10);
        StoreL0cToGmNzBf16<BypassColdZoneL2>(b10Dst, kL0cB10, 32U, 32U);

        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
    }

    if constexpr (!SingleQuantFuse) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(1);
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
}

// Compute [W_0 | U_0] and PreMerge64 [W_1' | U_1'] IN-PLACE in Cube L0C -> direct 3-Zone GM!
// V2.2-B2 upgrades:
//   1) Pure AIV FP32 T_10 already in TMat(slot, b, lane) (BF16 Cube Schur permanently removed)
//   2) Decoupled Kb1Ready (F8/F9)
//   3) Early PIPE_MTE1 SlotFree (F3/F7)
//   4) Smart Zone H L2 Bypass (BypassColdZoneL2 && totalPairs > 64U)
template <bool SingleQuantFuse, bool BypassColdZoneL2>
__aicore__ inline __attribute__((always_inline)) void CubeFormWuPreMergeBatch(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t basePair, uint32_t batchCount, uint32_t slot, uint32_t totalChunks,
    bool waitPrevWuFix)
{
    using L1M = PrepL1Map<SingleQuantFuse>;
    WaitBothAivMte1(PrepFlags::InvReady(slot));

    if constexpr (!SingleQuantFuse) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(1);
    }
    if (waitPrevWuFix) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
    }

    const bool bypassZoneH = (KCP_V2_SMART_ZONEH_BYPASS != 0) && BypassColdZoneL2 && (args->totalPairs > 64U);
    bool kb1Waited = false;

    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t l0cBase = 48U * 1024U + b * 84U * 1024U;
        const uint32_t kL0cWu0 = l0cBase + 0U;
        const uint32_t kL0cWu1 = l0cBase + 32U * 1024U;
        const uint32_t kL0cM10 = l0cBase + 64U * 1024U;
        const uint32_t kL0cW1  = l0cBase + 68U * 1024U;

        const uint32_t pair = basePair + b;
        const bool hasChunk1 = (pair * 2U + 1U) < totalChunks;

        // 1. [W_0 | U_0] = T_0 @ [K_beta0 | V_beta0]
        LoadL1ToL0A(0U, L1M::TMat(slot, b, 0U), 32U, 32U);
        LoadL1ToL0B_NN(0U, L1M::Rhs(slot, b, 0U), 32U, 256U);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        if (!hasChunk1 && (b + 1U == batchCount)) {
            if (!kb1Waited) {
                WaitBothAivMte1(PrepFlags::Kb1Ready(slot));
                kb1Waited = true;
            }
            SignalBothAivMte1(PrepFlags::SlotFree(slot));
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        MmadRun(kL0cWu0, 0U, 0U, 32U, 256U, 32U, true);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);

        if (hasChunk1) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
            if constexpr (!SingleQuantFuse) {
                LoadL1ToL0A(0U, L1M::TMat(slot, b, 1U), 32U, 32U);
                LoadL1ToL0B_NN(0U, L1M::G10(slot, b), 32U, 32U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);
                MmadRun(kL0cM10, 0U, 0U, 32U, 32U, 32U, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
            } else {
                LoadL1ToL0A(0U, L1M::TMat(slot, b, 1U), 32U, 32U);
                LoadL1ToL0B_NN(0U, L1M::FuseKb1(slot, b), 32U, 128U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);
                MmadRun(kL0cW1, 0U, 0U, 32U, 128U, 32U, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(2);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(2);
                CopyL0cToL1Bf16(L1M::FuseW1(slot), kL0cW1, 32U, 128U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(2);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(2);
                LoadL1ToL0A(0U, L1M::FuseW1(slot), 32U, 128U);
                LoadL1ToL0B_NT(0U, L1M::K0Neg(slot, b), 32U, 128U, 32U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
                MmadRun(kL0cM10, 0U, 0U, 32U, 32U, 128U, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
            }
        }

        const uint64_t pLin = cacheBasePair + b;
        const uint64_t hCubePairAddr = args->zoneHCubeBase + pLin * kHCubePairBytes;
        const uint64_t hAivUPairAddr = args->zoneHAivUBase + pLin * kHAivUPairBytes;
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        if (hasChunk1) {
            CopyL0cToL1Bf16(L1M::Wu0(slot, b), kL0cWu0, 32U, 256U);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
            CopyL0cToL1Bf16(L1M::M10(slot, b), kL0cM10, 32U, 32U);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(0);
        }
        if (bypassZoneH) {
            StoreL0cToGmNdBf16<true>(ToGmAddr(hCubePairAddr + kHCubeOffW0), kL0cWu0, 32U, 128U);
            StoreL0cToGmNdBf16<true>(ToGmAddr(hAivUPairAddr + kHAivOffU0), kL0cWu0 + 32U * 128U * 4U, 32U, 128U);
        } else {
            StoreL0cToGmNdBf16<false>(ToGmAddr(hCubePairAddr + kHCubeOffW0), kL0cWu0, 32U, 128U);
            StoreL0cToGmNdBf16<false>(ToGmAddr(hAivUPairAddr + kHAivOffU0), kL0cWu0 + 32U * 128U * 4U, 32U, 128U);
        }

        if (hasChunk1) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
            if (!kb1Waited) {
                WaitBothAivMte1(PrepFlags::Kb1Ready(slot));
                kb1Waited = true;
            }
            LoadL1ToL0A(0U, L1M::TMat(slot, b, 1U), 32U, 32U);
            LoadL1ToL0B_NN(0U, L1M::Rhs(slot, b, 1U), 32U, 256U);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(3);
            MmadRun(kL0cWu1, 0U, 0U, 32U, 256U, 32U, true);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);

            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
            LoadL1ToL0A(0U, L1M::M10(slot, b), 32U, 32U);
            LoadL1ToL0B_NN(0U, L1M::Wu0(slot, b), 32U, 256U);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(4);
            if (b + 1U == batchCount) {
                SignalBothAivMte1(PrepFlags::SlotFree(slot));
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(4);
            MmadRun(kL0cWu1, 0U, 0U, 32U, 256U, 32U, false);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(3);

            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(3);
            if (bypassZoneH) {
                StoreL0cToGmNdBf16<true>(ToGmAddr(hCubePairAddr + kHCubeOffW1), kL0cWu1, 32U, 128U);
                StoreL0cToGmNdBf16<true>(ToGmAddr(hAivUPairAddr + kHAivOffU1), kL0cWu1 + 32U * 128U * 4U, 32U, 128U);
            } else {
                StoreL0cToGmNdBf16<false>(ToGmAddr(hCubePairAddr + kHCubeOffW1), kL0cWu1, 32U, 128U);
                StoreL0cToGmNdBf16<false>(ToGmAddr(hAivUPairAddr + kHAivOffU1), kL0cWu1 + 32U * 128U * 4U, 32U, 128U);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
    }

    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
}

} // namespace DetailCube

#endif // __DAV_C310_CUBE__

} // namespace KcpV2
