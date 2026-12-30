// SPDX-License-Identifier: BSD-3-Clause
// PrepTile V2.2 Vector P0 Stage (__DAV_C310_VEC__): Prefetch, 1-Pass Speculative Guard, Repair & Factor Export.
#pragma once

#include "prep_v2_layout.h"

namespace KcpV2 {

// ============================================================================
// VECTOR SIDE IMPLEMENTATION (__DAV_C310_VEC__)
// ============================================================================
#if defined(__DAV_C310_VEC__)

namespace DetailVec {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t kUbBytes = 248U * 1024U;
constexpr uint32_t kL1Bytes = 512U * 1024U;

constexpr static CastTrait kBf2fZero = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr static CastTrait kBf2fOne = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr static CastTrait kF2bfZero = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr static CastTrait kF2bfOne = {
    RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename U>
__aicore__ inline __attribute__((always_inline)) LocalTensor<U> UbT(uint32_t byteOff, uint32_t elems)
{
    return LocalTensor<U>(TPosition::VECCALC, byteOff, elems);
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) __ubuf__ U* UbPtr(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ U*>(UbT<uint8_t>(byteOff, kUbBytes - byteOff).GetPhyAddr());
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) LocalTensor<U> L1T(uint32_t byteOff, uint32_t elems)
{
    return LocalTensor<U>(TPosition::A1, byteOff, elems);
}

__aicore__ inline __attribute__((always_inline)) void WaitCubeV(uint16_t flagId)
{
    CrossCoreWaitFlag<4, PIPE_V>(flagId);
}

__aicore__ inline __attribute__((always_inline)) void WaitCubeMte3(uint16_t flagId)
{
    CrossCoreWaitFlag<4, PIPE_MTE3>(flagId);
}

__aicore__ inline __attribute__((always_inline)) void SignalCubeMte3(uint16_t flagId)
{
    CrossCoreSetFlag<4, PIPE_MTE3>(flagId);
}

__aicore__ inline __attribute__((always_inline)) void CopyUbNz33ToL1(uint32_t dstL1Off, uint32_t srcUbOff, uint16_t rows)
{
    DataCopyParams p;
    p.blockCount = kDim / 16U; // 8 fractal cols
    p.blockLen   = rows;       // rows x 32B
    p.srcStride  = 1U;         // strip 1-block bank-conflict pad
    p.dstStride  = 0U;
    DataCopy(L1T<bfloat16_t>(dstL1Off, static_cast<uint32_t>(rows) * kDim),
             UbT<bfloat16_t>(srcUbOff, static_cast<uint32_t>(rows + 1U) * kDim), p);
}

__aicore__ inline __attribute__((always_inline)) void CopyUbCompactToL1(uint32_t dstL1Off, uint32_t srcUbOff, uint32_t elems)
{
    DataCopy(L1T<bfloat16_t>(dstL1Off, elems), UbT<bfloat16_t>(srcUbOff, elems), elems);
}

template <bool BypassL2>
__aicore__ inline __attribute__((always_inline)) void CopyUbCompactToGm(GM_ADDR dstAddr, uint32_t srcUbOff, uint32_t elems)
{
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstAddr));
    if constexpr (BypassL2) {
        dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopy(dst, UbT<bfloat16_t>(srcUbOff, elems), elems);
}

// Initialize persistent P2 tables once per kernel:
//   - eye4 [16, 64] FP32 (4 copies of 16x16 identity side-by-side)
//   - strict_tril_mask [16, 16] FP32 (1.0 for i > j, 0.0 else)
//   - causal_mask_u16 [16, 16] uint16 (0xFFFF for i >= j, 0x0000 else)
__aicore__ inline __attribute__((always_inline)) void InitPersistentTables()
{
    Duplicate(UbT<float>(PrepUbMap::kP2Eye4, 16U * 64U), 0.0f, 16U * 64U);
    Duplicate(UbT<float>(PrepUbMap::kP2StrictTril, 16U * 16U), 0.0f, 16U * 16U);
    Duplicate(UbT<uint16_t>(PrepUbMap::kP2CausalMaskU16, 16U * 16U), static_cast<uint16_t>(0), 16U * 16U);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    __ubuf__ float* eye4 = UbPtr<float>(PrepUbMap::kP2Eye4);
    __ubuf__ float* tril = UbPtr<float>(PrepUbMap::kP2StrictTril);
    __ubuf__ uint16_t* causal = UbPtr<uint16_t>(PrepUbMap::kP2CausalMaskU16);
    for (uint32_t i = 0U; i < 16U; ++i) {
        eye4[i * 64U + i]       = 1.0f;
        eye4[i * 64U + 16U + i] = 1.0f;
        eye4[i * 64U + 32U + i] = 1.0f;
        eye4[i * 64U + 48U + i] = 1.0f;
        causal[i * 16U + i]     = 0xFFFFU;
        for (uint32_t j = 0U; j < i; ++j) {
            tril[i * 16U + j]   = 1.0f;
            causal[i * 16U + j] = 0xFFFFU;
        }
    }
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
}

// Issue async MTE2 prefetch for 1 chunk (32 tokens) into input ping-pong bank `inBank` (0 or 1).
// Raw streaming inputs v, g, beta (and q, k when G==1) set CACHE_MODE_DISABLE!
template <bool GateFp32, bool BetaFp32, bool BypassRawL2>
__aicore__ inline __attribute__((always_inline)) void IssueChunkPrefetch(
    const __gm__ PrepTileArgs* args, uint32_t head, uint32_t qkHead, uint32_t rowBase, uint32_t validRows, uint32_t inBank)
{
    const uint32_t inBase = PrepUbMap::kInput + inBank * PrepUbMap::kInputSlotBytes;
    const uint32_t gBase  = PrepUbMap::kG + inBank * PrepUbMap::kGSlotBytes;
    const bool bypassQk = BypassRawL2 && (args->qkGroup == 1U);

    if (validRows == 0U) {
        return;
    }

    const uint32_t betaRawUb = inBase + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffBetaRaw;
    if (args->useInputStrides == 0U) {
        const uint32_t seqLen = args->seqLen;
        const uint64_t qkRowOff = (static_cast<uint64_t>(qkHead) * seqLen + rowBase) * kDim;
        const uint64_t vRowOff  = (static_cast<uint64_t>(head)   * seqLen + rowBase) * kDim;
        const uint64_t bRowOff  =  static_cast<uint64_t>(head)   * seqLen + rowBase;

        GlobalTensor<bfloat16_t> qGm, kGm, vGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->q) + qkRowOff);
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->k) + qkRowOff);
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->v) + vRowOff);
        if (bypassQk) {
            qGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            kGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (BypassRawL2) {
            vGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffQ, kChunkRows * kDim), qGm, validRows * kDim);
        DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffK, kChunkRows * kDim), kGm, validRows * kDim);
        DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffV, kChunkRows * kDim), vGm, validRows * kDim);

        if constexpr (GateFp32) {
            GlobalTensor<float> gGm;
            gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->g) + vRowOff);
            if constexpr (BypassRawL2) {
                gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopy(UbT<float>(gBase, kChunkRows * kDim), gGm, validRows * kDim);
        } else {
            GlobalTensor<bfloat16_t> gGm;
            gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->g) + vRowOff);
            if constexpr (BypassRawL2) {
                gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopy(UbT<bfloat16_t>(gBase, kChunkRows * kDim), gGm, validRows * kDim);
        }

        if constexpr (BetaFp32) {
            GlobalTensor<float> bGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->beta) + bRowOff);
            if constexpr (BypassRawL2) {
                bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopyPad(UbT<float>(betaRawUb, kChunkRows), bGm,
                        DataCopyExtParams{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        } else {
            GlobalTensor<bfloat16_t> bGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->beta) + bRowOff);
            if constexpr (BypassRawL2) {
                bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopyPad(UbT<bfloat16_t>(betaRawUb, kChunkRows), bGm,
                        DataCopyExtParams{1, static_cast<uint32_t>(validRows * sizeof(bfloat16_t)), 0, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, static_cast<bfloat16_t>(0)});
        }
    } else {
        const uint64_t qTok = args->inputStrides[0][1];
        const uint64_t kTok = args->inputStrides[1][1];
        const uint64_t vTok = args->inputStrides[2][1];
        const uint64_t gTok = args->inputStrides[3][1];
        const uint64_t bTok = args->inputStrides[4][1];
        const uint64_t qOff = static_cast<uint64_t>(qkHead) * args->inputStrides[0][0] + static_cast<uint64_t>(rowBase) * qTok;
        const uint64_t kOff = static_cast<uint64_t>(qkHead) * args->inputStrides[1][0] + static_cast<uint64_t>(rowBase) * kTok;
        const uint64_t vOff = static_cast<uint64_t>(head)   * args->inputStrides[2][0] + static_cast<uint64_t>(rowBase) * vTok;
        const uint64_t gOff = static_cast<uint64_t>(head)   * args->inputStrides[3][0] + static_cast<uint64_t>(rowBase) * gTok;
        const uint64_t bOff = static_cast<uint64_t>(head)   * args->inputStrides[4][0] + static_cast<uint64_t>(rowBase) * bTok;

        const DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, static_cast<bfloat16_t>(0)};
        const DataCopyPadExtParams<float> padFp32{false, 0, 0, 0.0f};

        GlobalTensor<bfloat16_t> qGm, kGm, vGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->q) + qOff);
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->k) + kOff);
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->v) + vOff);
        if (bypassQk) {
            qGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            kGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (BypassRawL2) {
            vGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (qTok == kDim) {
            DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffQ, kChunkRows * kDim), qGm, validRows * kDim);
        } else {
            DataCopyPad(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffQ, kChunkRows * kDim), qGm,
                        DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                          static_cast<uint32_t>((qTok - kDim) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
        }
        if (kTok == kDim) {
            DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffK, kChunkRows * kDim), kGm, validRows * kDim);
        } else {
            DataCopyPad(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffK, kChunkRows * kDim), kGm,
                        DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                          static_cast<uint32_t>((kTok - kDim) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
        }
        if (vTok == kDim) {
            DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffV, kChunkRows * kDim), vGm, validRows * kDim);
        } else {
            DataCopyPad(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffV, kChunkRows * kDim), vGm,
                        DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                          static_cast<uint32_t>((vTok - kDim) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
        }

        if constexpr (GateFp32) {
            GlobalTensor<float> gGm;
            gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->g) + gOff);
            if constexpr (BypassRawL2) {
                gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (gTok == kDim) {
                DataCopy(UbT<float>(gBase, kChunkRows * kDim), gGm, validRows * kDim);
            } else {
                DataCopyPad(UbT<float>(gBase, kChunkRows * kDim), gGm,
                            DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(float)),
                                              static_cast<uint32_t>((gTok - kDim) * sizeof(float)), 0U, 0U}, padFp32);
            }
        } else {
            GlobalTensor<bfloat16_t> gGm;
            gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->g) + gOff);
            if constexpr (BypassRawL2) {
                gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (gTok == kDim) {
                DataCopy(UbT<bfloat16_t>(gBase, kChunkRows * kDim), gGm, validRows * kDim);
            } else {
                DataCopyPad(UbT<bfloat16_t>(gBase, kChunkRows * kDim), gGm,
                            DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                              static_cast<uint32_t>((gTok - kDim) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
            }
        }

        if constexpr (BetaFp32) {
            GlobalTensor<float> bGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->beta) + bOff);
            if constexpr (BypassRawL2) {
                bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (bTok == 1ULL) {
                DataCopyPad(UbT<float>(betaRawUb, kChunkRows), bGm,
                            DataCopyExtParams{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0}, padFp32);
            } else {
                DataCopyPad<float, PaddingMode::Compact>(
                    UbT<float>(betaRawUb, kChunkRows), bGm,
                    DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(sizeof(float)),
                                      static_cast<uint32_t>((bTok - 1ULL) * sizeof(float)), 0U, 0U}, padFp32);
            }
        } else {
            GlobalTensor<bfloat16_t> bGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->beta) + bOff);
            if constexpr (BypassRawL2) {
                bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (bTok == 1ULL) {
                DataCopyPad(UbT<bfloat16_t>(betaRawUb, kChunkRows), bGm,
                            DataCopyExtParams{1, static_cast<uint32_t>(validRows * sizeof(bfloat16_t)), 0, 0, 0}, padBf16);
            } else {
                DataCopyPad<bfloat16_t, PaddingMode::Compact>(
                    UbT<bfloat16_t>(betaRawUb, kChunkRows), bGm,
                    DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(sizeof(bfloat16_t)),
                                      static_cast<uint32_t>((bTok - 1ULL) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
            }
        }
    }
}

// ============================================================================
// P0 Part 1: Gate evaluation (Key 0/6/8), Beta sigmoid, Q/K L2 Norm,
//            and 5-Stage Deterministic Hillis-Steele Tree Cumsum!
// Outputs:
//   - gEven [32, 64] FP32 at gBase+0,   holding G_0[0..15] & G_1_local[0..15]
//   - gOdd  [32, 64] FP32 at gBase+8K,  holding G_0[0..15] & G_1_local[0..15]
//   - betaF32 [32] FP32 at betaF32Ub
//   - dLocal [128] FP32 (exp(g_total)) at dLocalUb
// ============================================================================
// Cold helper: ONLY called when needRepair == true (0.001% extreme inputs: G_local < -72, DirectLog > 0, |beta| > 1, |qScale| > 4).
// Re-evaluates per-step gate values from untouched raw gBase -> kWorkHsTmp so RunP0RepairChunk runs unchanged.
template <GateKindV2 GK, bool GateFp32>
__aicore__ inline void RunGateEvalPerStepForRepair(
    uint32_t gBase, uint32_t dtUb, uint32_t validRows, float alpha, float lowerBound)
{
    __ubuf__ float* dstEven = UbPtr<float>(PrepUbMap::kWorkHsTmp);
    __ubuf__ float* dstOdd  = UbPtr<float>(PrepUbMap::kWorkHsTmp + 8U * 1024U);
    __ubuf__ float* dtPtr   = UbPtr<float>(dtUb);
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> be, bo, lower, zero, thresh, limit;
        if constexpr (GK != GateKindV2::DirectLog) {
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(be, bo, dtPtr);
        }
        if constexpr (GK == GateKindV2::BoundedSigmoid) {
            Duplicate(lower, lowerBound);
        }
        if constexpr (GK == GateKindV2::Softplus) {
            Duplicate(zero, 0.0f);
            Duplicate(thresh, -16.0f);
            Duplicate(limit, 88.72283f);
        }
        for (uint16_t r = 0U; r < static_cast<uint16_t>(kChunkRows); ++r) {
            RegTensor<float> e, o;
            if (r < static_cast<uint16_t>(validRows)) {
                if constexpr (GateFp32) {
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + r * kDim);
                } else {
                    RegTensor<bfloat16_t> raw;
                    DataCopy(raw, UbPtr<bfloat16_t>(gBase) + r * kDim);
                    Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                    Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                }
                if constexpr (GK == GateKindV2::BoundedSigmoid) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                    Exp(e, e, all32); Exp(o, o, all32);
                    Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                    Div(e, lower, e, all32); Div(o, lower, o, all32);
                } else if constexpr (GK == GateKindV2::Softplus) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                        Max(pos, e, zero, all32); Abs(u, e, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                    }
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                        Max(pos, o, zero, all32); Abs(u, o, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                    }
                }
            } else {
                Duplicate(e, 0.0f);
                Duplicate(o, 0.0f);
            }
            DataCopy(dstEven + r * 64U, e, all32);
            DataCopy(dstOdd  + r * 64U, o, all32);
        }
    }
    PipeBarrier<PIPE_V>();
}

// Hot 1-pass fused Gate Evaluation + Deterministic 4-Chain Register Cumsum (reads raw gBase RO -> prefix sums in kWorkHsTmp).
// When TrackExcess == true, tracks DirectLog > 0 / G_local < -72 in registers with ZERO extra UB traffic!
template <GateKindV2 GK, bool GateFp32, bool TrackExcess, bool ReduceInGate>
__aicore__ inline __attribute__((always_inline)) void RunGateEvalAndCumsum1Pass(
    uint32_t gBase, uint32_t dtUb, uint32_t validRows, float alpha, float lowerBound)
{
    __ubuf__ float* dstEven = UbPtr<float>(PrepUbMap::kWorkHsTmp);
    __ubuf__ float* dstOdd  = UbPtr<float>(PrepUbMap::kWorkHsTmp + 8U * 1024U);
    __ubuf__ float* dtPtr   = UbPtr<float>(dtUb);
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> be, bo, lower, zero, thresh, limit, posEx;
        RegTensor<float> acc0e, acc0o, acc1e, acc1o;
        Duplicate(acc0e, 0.0f); Duplicate(acc0o, 0.0f);
        Duplicate(acc1e, 0.0f); Duplicate(acc1o, 0.0f);
        if constexpr (TrackExcess && GK == GateKindV2::DirectLog) {
            Duplicate(posEx, 0.0f);
        }
        if constexpr (GK != GateKindV2::DirectLog) {
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(be, bo, dtPtr);
        }
        if constexpr (GK == GateKindV2::BoundedSigmoid) {
            Duplicate(lower, lowerBound);
        }
        if constexpr (GK == GateKindV2::Softplus) {
            Duplicate(zero, 0.0f);
            Duplicate(thresh, -16.0f);
            Duplicate(limit, 88.72283f);
        }
        if (validRows == kChunkRows) {
            // Fast hot path (branch-free -> hardware VLOOPV2_V310!)
            for (uint16_t i = 0U; i < 16U; ++i) {
                RegTensor<float> e, o;
                // Band 0: row i
                if constexpr (GateFp32) {
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + i * kDim);
                } else {
                    RegTensor<bfloat16_t> raw;
                    DataCopy(raw, UbPtr<bfloat16_t>(gBase) + i * kDim);
                    Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                    Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                }
                if constexpr (GK == GateKindV2::BoundedSigmoid) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                    Exp(e, e, all32); Exp(o, o, all32);
                    Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                    Div(e, lower, e, all32); Div(o, lower, o, all32);
                } else if constexpr (GK == GateKindV2::Softplus) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                        Max(pos, e, zero, all32); Abs(u, e, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                    }
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                        Max(pos, o, zero, all32); Abs(u, o, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                    }
                } else if constexpr (TrackExcess) {
                    Max(posEx, posEx, e, all32);
                    Max(posEx, posEx, o, all32);
                }
                Add(acc0e, acc0e, e, all32);
                Add(acc0o, acc0o, o, all32);
                DataCopy(dstEven + i * 64U, acc0e, all32);
                DataCopy(dstOdd  + i * 64U, acc0o, all32);

                // Band 1: row i + 16
                const uint16_t r1 = static_cast<uint16_t>(i + 16U);
                if constexpr (GateFp32) {
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + r1 * kDim);
                } else {
                    RegTensor<bfloat16_t> raw;
                    DataCopy(raw, UbPtr<bfloat16_t>(gBase) + r1 * kDim);
                    Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                    Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                }
                if constexpr (GK == GateKindV2::BoundedSigmoid) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                    Exp(e, e, all32); Exp(o, o, all32);
                    Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                    Div(e, lower, e, all32); Div(o, lower, o, all32);
                } else if constexpr (GK == GateKindV2::Softplus) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                        Max(pos, e, zero, all32); Abs(u, e, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                    }
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                        Max(pos, o, zero, all32); Abs(u, o, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                    }
                } else if constexpr (TrackExcess) {
                    Max(posEx, posEx, e, all32);
                    Max(posEx, posEx, o, all32);
                }
                Add(acc1e, acc1e, e, all32);
                Add(acc1o, acc1o, o, all32);
                DataCopy(dstEven + r1 * 64U, acc1e, all32);
                DataCopy(dstOdd  + r1 * 64U, acc1o, all32);
            }
        } else {
            for (uint16_t i = 0U; i < 16U; ++i) {
                {
                    RegTensor<float> e, o;
                    if (i < static_cast<uint16_t>(validRows)) {
                        if constexpr (GateFp32) {
                            DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + i * kDim);
                        } else {
                            RegTensor<bfloat16_t> raw;
                            DataCopy(raw, UbPtr<bfloat16_t>(gBase) + i * kDim);
                            Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                            Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                        }
                        if constexpr (GK == GateKindV2::BoundedSigmoid) {
                            Add(e, e, be, all32); Add(o, o, bo, all32);
                            Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                            Exp(e, e, all32); Exp(o, o, all32);
                            Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                            Div(e, lower, e, all32); Div(o, lower, o, all32);
                        } else if constexpr (GK == GateKindV2::Softplus) {
                            Add(e, e, be, all32); Add(o, o, bo, all32);
                            {
                                MaskReg small; RegTensor<float> u, sum, res, pos;
                                Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                                Max(pos, e, zero, all32); Abs(u, e, all32);
                                FusedExpSub(u, zero, u, all32);
                                Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                                Sub(res, u, res, all32); Div(res, res, sum, all32);
                                Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                                Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                                Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                                Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                            }
                            {
                                MaskReg small; RegTensor<float> u, sum, res, pos;
                                Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                                Max(pos, o, zero, all32); Abs(u, o, all32);
                                FusedExpSub(u, zero, u, all32);
                                Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                                Sub(res, u, res, all32); Div(res, res, sum, all32);
                                Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                                Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                                Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                                Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                            }
                        } else if constexpr (TrackExcess) {
                            Max(posEx, posEx, e, all32);
                            Max(posEx, posEx, o, all32);
                        }
                        Add(acc0e, acc0e, e, all32);
                        Add(acc0o, acc0o, o, all32);
                    }
                    DataCopy(dstEven + i * 64U, acc0e, all32);
                    DataCopy(dstOdd  + i * 64U, acc0o, all32);
                }
                const uint16_t r1 = static_cast<uint16_t>(i + 16U);
                {
                    RegTensor<float> e, o;
                    if (r1 < static_cast<uint16_t>(validRows)) {
                        if constexpr (GateFp32) {
                            DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + r1 * kDim);
                        } else {
                            RegTensor<bfloat16_t> raw;
                            DataCopy(raw, UbPtr<bfloat16_t>(gBase) + r1 * kDim);
                            Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                            Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                        }
                        if constexpr (GK == GateKindV2::BoundedSigmoid) {
                            Add(e, e, be, all32); Add(o, o, bo, all32);
                            Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                            Exp(e, e, all32); Exp(o, o, all32);
                            Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                            Div(e, lower, e, all32); Div(o, lower, o, all32);
                        } else if constexpr (GK == GateKindV2::Softplus) {
                            Add(e, e, be, all32); Add(o, o, bo, all32);
                            {
                                MaskReg small; RegTensor<float> u, sum, res, pos;
                                Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                                Max(pos, e, zero, all32); Abs(u, e, all32);
                                FusedExpSub(u, zero, u, all32);
                                Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                                Sub(res, u, res, all32); Div(res, res, sum, all32);
                                Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                                Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                                Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                                Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                            }
                            {
                                MaskReg small; RegTensor<float> u, sum, res, pos;
                                Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                                Max(pos, o, zero, all32); Abs(u, o, all32);
                                FusedExpSub(u, zero, u, all32);
                                Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                                Sub(res, u, res, all32); Div(res, res, sum, all32);
                                Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                                Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                                Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                                Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                            }
                        } else if constexpr (TrackExcess) {
                            Max(posEx, posEx, e, all32);
                            Max(posEx, posEx, o, all32);
                        }
                        Add(acc1e, acc1e, e, all32);
                        Add(acc1o, acc1o, o, all32);
                    }
                    DataCopy(dstEven + r1 * 64U, acc1e, all32);
                    DataCopy(dstOdd  + r1 * 64U, acc1o, all32);
                }
            }
        }
        if constexpr (TrackExcess) {
            if constexpr (GK == GateKindV2::BoundedSigmoid) {
                RegTensor<float> ex;
                Duplicate(ex, 0.0f);
                DataCopy(UbPtr<float>(PrepUbMap::kGuardExcessUb), ex, all32);
            } else {
                RegTensor<float> totE, totO, mn;
                Add(totE, acc0e, acc1e, all32);
                Add(totO, acc0o, acc1o, all32);
                Min(mn, acc0e, acc0o, all32);
                Min(mn, mn, acc1e, all32);
                Min(mn, mn, acc1o, all32);
                Min(mn, mn, totE,  all32);
                Min(mn, mn, totO,  all32);
                Muls(mn, mn, -1.0f, all32);
                Adds(mn, mn, -72.0f, all32);
                if constexpr (GK == GateKindV2::DirectLog) {
                    Max(mn, mn, posEx, all32);
                }
                if constexpr (ReduceInGate) {
                    ReduceMax(mn, mn, all32);
                }
                DataCopy(UbPtr<float>(PrepUbMap::kGuardExcessUb), mn, all32);
            }
        }
    }
}

template <uint32_t KeyId, bool GateFp32, bool BetaFp32, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) bool RunP0GateNormTreeCumsum(
    uint32_t inBank, uint32_t validRows, float alpha, float lowerBound, float queryScale, float eps,
    uint32_t mathMode, uint32_t betaF32Ub, uint32_t diagSaveUb)
{
    using Traits = PrepKeyTraits<KeyId>;
    const GateKindV2 gateKind = ResolveGateKindV2<KeyId>(mathMode);
    const bool doNormQk       = ResolveNormQkV2<KeyId>(mathMode);
    const bool doSigBeta      = ResolveSigBetaV2<KeyId>(mathMode);
    const uint32_t inBase = PrepUbMap::kInput + inBank * PrepUbMap::kInputSlotBytes;
    const uint32_t gBase  = PrepUbMap::kG + inBank * PrepUbMap::kGSlotBytes;
    const uint32_t qUb    = inBase + PrepUbMap::kInOffQ;
    const uint32_t kUb    = inBase + PrepUbMap::kInOffK;
    const uint32_t vUb    = inBase + PrepUbMap::kInOffV;
    const uint32_t bRawUb = inBase + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffBetaRaw;
    const uint32_t dtUb   = PrepUbMap::kInput + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffDtBias;

    // 1. Tail padding (zero Q/K/V, pad G with -Inf for BoundedSigmoid or 0.0 for DirectLog/Softplus)
    if (validRows < kChunkRows) {
        const uint32_t padRows = kChunkRows - validRows;
        Duplicate(UbT<uint16_t>(qUb + validRows * kDim * 2U, padRows * kDim), static_cast<uint16_t>(0), padRows * kDim);
        Duplicate(UbT<uint16_t>(kUb + validRows * kDim * 2U, padRows * kDim), static_cast<uint16_t>(0), padRows * kDim);
        Duplicate(UbT<uint16_t>(vUb + validRows * kDim * 2U, padRows * kDim), static_cast<uint16_t>(0), padRows * kDim);
        if constexpr (GateFp32) {
            float padG = 0.0f;
            if (gateKind == GateKindV2::BoundedSigmoid) {
                uint32_t ninf = 0xFF800000U;
                padG = *reinterpret_cast<const float*>(&ninf);
            }
            Duplicate(UbT<float>(gBase + validRows * kDim * 4U, padRows * kDim), padG, padRows * kDim);
        } else {
            uint16_t padG = (gateKind == GateKindV2::BoundedSigmoid) ? 0xFF80U : 0U;
            Duplicate(UbT<uint16_t>(gBase + validRows * kDim * 2U, padRows * kDim), padG, padRows * kDim);
        }
        PipeBarrier<PIPE_V>();
    }

    // Early V_S(0) signal for static SigmoidBeta keys (Keys 4/6/8/10): hides V_S latency behind Beta + L2Norm Pass 1!
    constexpr bool kEarlyVsAfterGate = Traits::kGuardNeedsVecCheck && !Traits::kFlex && Traits::kSigmoidBeta;

    // 2+3. Hot 1-Pass Speculative Gate Evaluation + Deterministic 4-Chain Register Cumsum!
    //      Reads raw gBase RO -> writes prefix sums directly into kWorkHsTmp (0 2-pass traffic, 0 16 KiB copy, 0 MTE3_V stall!).
    if constexpr (Traits::kFlex) {
        if (gateKind == GateKindV2::BoundedSigmoid) {
            RunGateEvalAndCumsum1Pass<GateKindV2::BoundedSigmoid, GateFp32, true, false>(gBase, dtUb, validRows, alpha, lowerBound);
        } else if (gateKind == GateKindV2::DirectLog) {
            RunGateEvalAndCumsum1Pass<GateKindV2::DirectLog, GateFp32, true, false>(gBase, dtUb, validRows, alpha, lowerBound);
        } else {
            RunGateEvalAndCumsum1Pass<GateKindV2::Softplus, GateFp32, true, false>(gBase, dtUb, validRows, alpha, lowerBound);
        }
    } else {
        RunGateEvalAndCumsum1Pass<Traits::kGate, GateFp32, Traits::kGuardNeedsVecCheck, kEarlyVsAfterGate>(gBase, dtUb, validRows, alpha, lowerBound);
    }
    if constexpr (kEarlyVsAfterGate) {
        SetFlag<HardEvent::V_S>(0);
    } else if constexpr (Traits::kGuardNeedsVecCheck) {
        PipeBarrier<PIPE_V>();
    }

    // 4. Beta activation (Sigmoid + tail zero mask)
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> x, zero, one, idx, vLim;
        Duplicate(zero, 0.0f);
        Duplicate(one, 1.0f);
        if constexpr (BetaFp32) {
            DataCopy(x, UbPtr<float>(bRawUb));
        } else {
            DataCopy<uint16_t, LoadDist::DIST_US_B16>(
                reinterpret_cast<RegTensor<uint16_t>&>(x), UbPtr<uint16_t>(bRawUb));
            ShiftLefts(reinterpret_cast<RegTensor<uint32_t>&>(x),
                       reinterpret_cast<RegTensor<uint32_t>&>(x), static_cast<int16_t>(16), all);
        }
        if (doSigBeta) {
            FusedExpSub(x, zero, x, all);
            Adds(x, x, 1.0f, all);
            Div(x, one, x, all);
        }
        if (validRows < kChunkRows) {
            Arange(idx, 0.0f);
            Duplicate(vLim, static_cast<float>(validRows));
            MaskReg validMask;
            Compare<float, CMPMODE::LT>(validMask, idx, vLim, all);
            Select(x, x, zero, validMask);
        }
        uint32_t cnt32 = kChunkRows;
        MaskReg m32 = UpdateMask<float>(cnt32);
        DataCopy(UbPtr<float>(betaF32Ub), x, m32);
        if constexpr (Traits::kGuardNeedsVecCheck && !kEarlyVsAfterGate) {
            RegTensor<float> ex;
            DataCopy(ex, UbPtr<float>(PrepUbMap::kGuardExcessUb));
            if (!doSigBeta) {
                RegTensor<float> bx;
                Select(bx, x, zero, m32);
                Abs(bx, bx, all);
                Adds(bx, bx, -1.0f, all);
                Max(ex, ex, bx, all);
            }
            ReduceMax(ex, ex, all);
            DataCopy(UbPtr<float>(PrepUbMap::kGuardExcessUb), ex, all);
        }
    }
    // Signal V_S(0) right after Beta for RawBeta/Flex keys: hides V_S latency behind L2Norm Pass 1!
    if constexpr (Traits::kGuardNeedsVecCheck && !kEarlyVsAfterGate) {
        SetFlag<HardEvent::V_S>(0);
    }

    // 5. Q & K L2 Normalization Pass 1 ONLY (invQ [32], invK [32])
    //    Wave 70 contract: RawQk (!doNormQk) inputs are externally L2-normalized (||q||_2=||k||_2=1), so 0 vector scan!
    if (doNormQk) {
        __ubuf__ bfloat16_t* qPtr = UbPtr<bfloat16_t>(qUb);
        __ubuf__ bfloat16_t* kPtr = UbPtr<bfloat16_t>(kUb);
        __ubuf__ float* invQ = UbPtr<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank));
        __ubuf__ float* invK = UbPtr<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank));
        __VEC_SCOPE__ {
            MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
            MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
            UnalignReg storeQ, storeK;
            __ubuf__ float* curQ = invQ;
            __ubuf__ float* curK = invK;
            for (uint16_t r = 0U; r < static_cast<uint16_t>(kChunkRows); ++r) {
                RegTensor<bfloat16_t> rq, rk;
                RegTensor<float> qe, qo, ke, ko;
                DataCopy(rq, qPtr + r * kDim);
                DataCopy(rk, kPtr + r * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(qe, rq, all16);
                Cast<float, bfloat16_t, kBf2fOne>(qo, rq, all16);
                Cast<float, bfloat16_t, kBf2fZero>(ke, rk, all16);
                Cast<float, bfloat16_t, kBf2fOne>(ko, rk, all16);
                Mul(qe, qe, qe, all32);
                AscendC::Reg::MulAddDst(qe, qo, qo, all32);
                ReduceSum(qe, qe, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curQ, qe, storeQ, 1);
                Mul(ke, ke, ke, all32);
                AscendC::Reg::MulAddDst(ke, ko, ko, all32);
                ReduceSum(ke, ke, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curK, ke, storeK, 1);
            }
            vstas(storeQ, curQ, 0, POST_UPDATE);
            vstas(storeK, curK, 0, POST_UPDATE);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            RegTensor<float> sq, sk, one;
            Duplicate(one, 1.0f);
            DataCopy(sq, invQ);
            DataCopy(sk, invK);
            uint32_t cnt = kChunkRows;
            MaskReg valid = UpdateMask<float>(cnt);
            Select(sq, sq, one, valid);
            Select(sk, sk, one, valid);
            Adds(sq, sq, eps, all32);
            Adds(sk, sk, eps, all32);
            Sqrt(sq, sq, all32);
            Sqrt(sk, sk, all32);
            Div(sq, one, sq, all32);
            Div(sk, one, sk, all32);
            if constexpr (!WriteTrainAux) {
                Muls(sq, sq, queryScale, all32); // Fold queryScale for INFER; RECOMPUTE keeps unscaled q_rstd!
            }
            DataCopy(invQ, sq, all32);
            DataCopy(invK, sk, all32);
        }
    }
    (void)diagSaveUb;
    PipeBarrier<PIPE_V>();

    if constexpr (Traits::kGuard) {
        const bool scalarScaleBad = !(queryScale >= -4.0f && queryScale <= 4.0f);
        bool needRepair = scalarScaleBad;
        if constexpr (Traits::kGuardNeedsVecCheck) {
            WaitFlag<HardEvent::V_S>(0);
            const float excess = UbPtr<float>(PrepUbMap::kGuardExcessUb)[0];
            needRepair = !(excess <= 0.0f) || scalarScaleBad;
        }
        if (__builtin_expect(needRepair, 0)) {
            // Cold path ONLY: re-evaluate per-step g from untouched raw gBase -> kWorkHsTmp for RunP0RepairChunk!
            if constexpr (Traits::kFlex) {
                if (gateKind == GateKindV2::BoundedSigmoid) {
                    RunGateEvalPerStepForRepair<GateKindV2::BoundedSigmoid, GateFp32>(gBase, dtUb, validRows, alpha, lowerBound);
                } else if (gateKind == GateKindV2::DirectLog) {
                    RunGateEvalPerStepForRepair<GateKindV2::DirectLog, GateFp32>(gBase, dtUb, validRows, alpha, lowerBound);
                } else {
                    RunGateEvalPerStepForRepair<GateKindV2::Softplus, GateFp32>(gBase, dtUb, validRows, alpha, lowerBound);
                }
            } else {
                RunGateEvalPerStepForRepair<Traits::kGate, GateFp32>(gBase, dtUb, validRows, alpha, lowerBound);
            }
        }
        return needRepair;
    }
    return false;
}

// ============================================================================
// P0 Part 2 (SINGLE-PASS FUSED!):
//   - Fuses L2 Norm Pass 2 + Single Exp(G) + K_plus/K_plus_B/K_minus/Kbar/K_beta
//     + Q_plus/Q_plus_B/Qbar_1 + exact diag capture + V_beta in ONE unbroken pass!
//   - Reuses dead gBase (16 KiB) for qPlusB (4.5K) + vBeta (8.5K) -> 0 mid-pass MTE3_V stall!
//   - Writes K_beta directly to SavedKb1(slot, b) on BOTH lanes (0 extra UB reload!)
//   - Direct FP32 Muls(-1.0f) negation for -Kbar_0 (lane 0) & -Qbar_1 (lane 1) (0 Xor bugs!)
// ============================================================================
// Cold kGuard repair pass (only entered when excess > 0.0f: G_local < -72, DirectLog > 0, or large raw Q/K/beta).
// Computes exact FP32 A_kk (4 KiB NZ -> args->repairBase) & BF16 A_qk (2 KiB NZ -> Zone C-Fwd GM + optional trainAqk)
// using non-positive interval sums (j, i], and builds K_res/K_plus/Q_plus/dLocal via exp(<= 0) with ZERO +Inf/NaN!
template <uint32_t KeyId, bool SingleQuantFuse, bool BypassColdZoneL2, bool WriteTrainAux>
__aicore__ inline void RunP0RepairChunk(
    const __gm__ PrepTileArgs* args, uint64_t cachePairIdx,
    uint32_t coreId, uint32_t lane, uint32_t head, uint32_t qkHead,
    uint32_t rowBase, uint32_t validRows, uint32_t slot, uint32_t b, uint32_t inBank,
    bool mergePair, bool validChunk, uint32_t betaF32Ub,
    bool waitSlotFreeMte3, bool signalP0Ready)
{
    using L1M = PrepL1Map<SingleQuantFuse>;
    const bool doNormQk  = ResolveNormQkV2<KeyId>(args->mathMode);
    const bool doSigBeta = ResolveSigBetaV2<KeyId>(args->mathMode);
    const bool qkLeader  = (head % args->qkGroup) == 0U;
    const uint32_t inBase    = PrepUbMap::kInput + inBank * PrepUbMap::kInputSlotBytes;
    const uint32_t gBaseFree = PrepUbMap::kG + inBank * PrepUbMap::kGSlotBytes;
    const uint32_t qUb       = inBase + PrepUbMap::kInOffQ;
    const uint32_t kUb       = inBase + PrepUbMap::kInOffK;
    const uint32_t vUb       = inBase + PrepUbMap::kInOffV;
    const uint32_t stepEvenUb = PrepUbMap::kWorkHsTmp;
    const uint32_t stepOddUb  = PrepUbMap::kWorkHsTmp + 8U * 1024U;
    const uint32_t dLocalUb   = PrepUbMap::SavedDLocal(slot, b);
    const uint32_t savedKqUb  = PrepUbMap::SavedKq(slot, b);
    const uint32_t savedKbUb  = PrepUbMap::SavedKb1(slot, b);

    const uint32_t kPlusUb   = PrepUbMap::kStage0;    // 8.5 KiB (reused as reverse FP32 dot buffer first!)
    const uint32_t kMinusUb  = PrepUbMap::kStage1;    // 8.5 KiB (reused as FP32 NZ A_kk/A_qk staging first!)
    const uint32_t kPlusBUb  = PrepUbMap::kStageHalf; // 4.5 KiB
    const uint32_t kResUb    = PrepUbMap::kWorkA;     // 8.5 KiB
    const uint32_t qPlusUb   = PrepUbMap::kWorkB;     // 8.5 KiB
    const uint32_t qPlusBUb  = gBaseFree;             // 4.5 KiB
    const uint32_t vBetaUb   = gBaseFree + 4608U;     // 8.5 KiB

    __ubuf__ float* evenStep = UbPtr<float>(stepEvenUb);
    __ubuf__ float* oddStep  = UbPtr<float>(stepOddUb);
    __ubuf__ bfloat16_t* kPtr = UbPtr<bfloat16_t>(kUb);
    __ubuf__ bfloat16_t* qPtr = UbPtr<bfloat16_t>(qUb);
    __ubuf__ bfloat16_t* vPtr = UbPtr<bfloat16_t>(vUb);
    __ubuf__ float* invQ = UbPtr<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank));
    __ubuf__ float* invK = UbPtr<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank));
    __ubuf__ float* bPtr = UbPtr<float>(betaF32Ub);
    const float qScaleRaw = args->queryScale;

    // 1. Normalize qUb & kUb in-place if doNormQk (note: qUb stores UNSCALED q_hat if WriteTrainAux, scaled if !WriteTrainAux!)
    if (doNormQk) {
        __VEC_SCOPE__ {
            MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
            MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t r = 0U; r < 32U; ++r) {
                RegTensor<bfloat16_t> rq, rk, lo, hi, pk;
                RegTensor<float> qe, qo, ke, ko, sq, sk;
                DataCopy(rq, qPtr + r * kDim);
                DataCopy(rk, kPtr + r * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(qe, rq, all16); Cast<float, bfloat16_t, kBf2fOne>(qo, rq, all16);
                Cast<float, bfloat16_t, kBf2fZero>(ke, rk, all16); Cast<float, bfloat16_t, kBf2fOne>(ko, rk, all16);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sq, invQ + r);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sk, invK + r);
                Mul(qe, qe, sq, all32); Mul(qo, qo, sq, all32);
                Mul(ke, ke, sk, all32); Mul(ko, ko, sk, all32);
                Cast<bfloat16_t, float, kF2bfZero>(lo, qe, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, qo, all16);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(pk), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                DataCopy(qPtr + r * kDim, pk, all16);
                Cast<bfloat16_t, float, kF2bfZero>(lo, ke, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, ko, all16);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(pk), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                DataCopy(kPtr + r * kDim, pk, all16);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // 2. Exact reverse interval sum (j, i] for A_kk & A_qk in FP32 (exp(<=0) in [0,1] -> ZERO Inf/NaN!)
    constexpr uint32_t kMat = kChunkRows * kChunkRows; // 1024 floats = 4 KiB
    __ubuf__ float* scores  = UbPtr<float>(kMinusUb);  // [0..4K): A_kk FP32 NZ, [4K..8K): A_qk FP32 NZ
    __ubuf__ float* reverse = UbPtr<float>(kPlusUb);   // [0..4K): A_kk rev,     [4K..8K): A_qk rev
    Duplicate(UbT<float>(kMinusUb, 2U * kMat), 0.0f, 2U * kMat);
    PipeBarrier<PIPE_V>();
    const bool applyQScaleInDot = WriteTrainAux || !doNormQk;
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0U; i < static_cast<uint16_t>(validRows); ++i) {
            RegTensor<bfloat16_t> row;
            RegTensor<float> ke, ko, qe, qo, se, so;
            DataCopy(row, kPtr + i * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(ke, row, all16);
            Cast<float, bfloat16_t, kBf2fOne>(ko, row, all16);
            DataCopy(row, qPtr + i * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(qe, row, all16);
            Cast<float, bfloat16_t, kBf2fOne>(qo, row, all16);
            if (applyQScaleInDot) {
                Muls(qe, qe, qScaleRaw, all32);
                Muls(qo, qo, qScaleRaw, all32);
            }
            Duplicate(se, 0.0f); Duplicate(so, 0.0f);
            UnalignReg kkStore, qkStore;
            __ubuf__ float* kk = reverse + i * kChunkRows;
            __ubuf__ float* qk = kk + kMat;
            for (uint16_t n = 0U; n <= i; ++n) {
                const uint16_t j = i - n;
                RegTensor<float> we, wo, x, y;
                DataCopy(row, kPtr + j * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(we, row, all16);
                Cast<float, bfloat16_t, kBf2fOne>(wo, row, all16);
                Exp(x, se, all32); Exp(y, so, all32);
                Mul(we, we, x, all32); Mul(wo, wo, y, all32);
                Mul(x, ke, we, all32); AscendC::Reg::MulAddDst(x, ko, wo, all32); ReduceSum(x, x, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(kk, x, kkStore, 1);
                Mul(y, qe, we, all32); AscendC::Reg::MulAddDst(y, qo, wo, all32); ReduceSum(y, y, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(qk, y, qkStore, 1);
                DataCopy(x, evenStep + j * 64U); DataCopy(y, oddStep + j * 64U);
                Add(se, se, x, all32); Add(so, so, y, all32);
            }
            vstas(kkStore, kk, 0, POST_UPDATE);
            vstas(qkStore, qk, 0, POST_UPDATE);
        }
    }
    PipeBarrier<PIPE_V>();
    // Pack into FP32 NZ (A_kk at scores[0..1024), A_qk at scores[1024..2048))
    __VEC_SCOPE__ {
        for (uint16_t i = 0U; i < static_cast<uint16_t>(validRows); ++i) {
            const uint16_t blkCnt = static_cast<uint16_t>(i / 16U + 1U);
            for (uint16_t blk = 0U; blk < blkCnt; ++blk) {
                const uint16_t first = blk * 16U;
                const uint32_t nz = (blk * kChunkRows + i) * 16U;
                __ubuf__ float* kk = scores + nz;
                __ubuf__ float* qk = kk + kMat;
                UnalignReg kkStore, qkStore;
                const uint16_t rem = static_cast<uint16_t>(i + 1U - first);
                const uint16_t cols = (rem < 16U) ? rem : static_cast<uint16_t>(16U);
                for (uint16_t c = 0U; c < cols; ++c) {
                    const uint32_t src = i * kChunkRows + (i - first - c);
                    RegTensor<float> dot;
                    DataCopy<float, LoadDist::DIST_BRC_B32>(dot, reverse + src);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(kk, dot, kkStore, 1);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(dot, reverse + kMat + src);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(qk, dot, qkStore, 1);
                }
                vstas(kkStore, kk, 0, POST_UPDATE);
                vstas(qkStore, qk, 0, POST_UPDATE);
            }
        }
    }
    PipeBarrier<PIPE_V>();
    // Cast A_qk FP32 NZ (scores+1024) -> BF16 NZ (qPlusUb, 2 KiB) & export A_kk FP32 -> repairBase, A_qk BF16 -> Zone C-Fwd!
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        __ubuf__ float* srcQk = scores + kMat;
        __ubuf__ bfloat16_t* dstQk = UbPtr<bfloat16_t>(qPlusUb);
        for (uint16_t k = 0U; k < 8U; ++k) {
            RegTensor<float> e, o;
            RegTensor<bfloat16_t> lo, hi, pk;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, srcQk + k * 128U);
            Cast<bfloat16_t, float, kF2bfZero>(lo, e, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, o, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pk), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(dstQk + k * 128U, pk, all16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(7);
    WaitFlag<HardEvent::V_MTE3>(7);
    if (args->repairBase != 0ULL) {
        GlobalTensor<float> repGm;
        repGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(RepairAkkAddr(args->repairBase, coreId, lane, slot, b)));
        DataCopy(repGm, UbT<float>(kMinusUb, kMat), kMat);
    }
    const uint64_t pLin = cachePairIdx;
    if (validChunk) {
        GM_ADDR aqkAddr = ToGmAddr(args->zoneCFwdBase + pLin * kCFwdPairBytes + (lane == 0U ? kCFwdOffAqk0 : kCFwdOffAqk1));
        CopyUbCompactToGm<BypassColdZoneL2>(aqkAddr, qPlusUb, kMat);
        if constexpr (WriteTrainAux) {
            if (args->trainAqk != 0ULL && validRows > 0U) {
                auto nz16 = UbT<uint16_t>(qPlusUb, kMat);
                auto st16 = UbT<uint16_t>(qPlusUb + 2048U, kMat);
                const CopyRepeatParams cp{1, 1, 2, 1};
                Copy(st16[0],  nz16[0],   16U, static_cast<uint8_t>(validRows), cp);
                Copy(st16[16], nz16[512], 16U, static_cast<uint8_t>(validRows), cp);
                SetFlag<HardEvent::V_MTE3>(6);
                WaitFlag<HardEvent::V_MTE3>(6);
                GlobalTensor<bfloat16_t> tAqk;
                tAqk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainAqk) +
                                     (static_cast<uint64_t>(head) * args->seqLen + rowBase) * kChunkRows);
                tAqk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                DataCopy(tAqk, UbT<bfloat16_t>(qPlusUb + 2048U, kMat), validRows * kChunkRows);
            }
        }
    }
    SetFlag<HardEvent::MTE3_V>(7);
    WaitFlag<HardEvent::MTE3_V>(7);

    // 3. Zero K_minus, K_plus_B, Q_plus_B so Cube FormScores stays 100% live & NaN-free!
    Duplicate(UbT<uint16_t>(kMinusUb, 33U * kDim), static_cast<uint16_t>(0), 33U * kDim);
    Duplicate(UbT<uint16_t>(kPlusBUb, 17U * kDim), static_cast<uint16_t>(0), 17U * kDim);
    Duplicate(UbT<uint16_t>(qPlusBUb, 17U * kDim), static_cast<uint16_t>(0), 17U * kDim);
    PipeBarrier<PIPE_V>();

    // 4. Reverse exclusive suffix -> kResUb (Kbar, strictly exp(<=0)!)
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> se, so;
        Duplicate(se, 0.0f); Duplicate(so, 0.0f);
        for (uint16_t n = 0U; n < 32U; ++n) {
            const uint16_t j = 31U - n;
            RegTensor<bfloat16_t> row, lo, hi;
            RegTensor<float> x, y, e, o;
            DataCopy(row, kPtr + j * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(x, row, all16); Cast<float, bfloat16_t, kBf2fOne>(y, row, all16);
            Exp(e, se, all32); Exp(o, so, all32);
            Mul(x, x, e, all32); Mul(y, y, o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, x, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, y, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(row), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kResUb) + j * 16U, row, 33U, all16);
            DataCopy(x, evenStep + j * 64U); DataCopy(y, oddStep + j * 64U);
            Add(se, se, x, all32); Add(so, so, y, all32);
        }
    }
    PipeBarrier<PIPE_V>();

    // 5. Forward prefix -> kPlusUb, qPlusUb, dLocal (strictly exp(<=0)!)
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> se, so, e, o;
        Duplicate(se, 0.0f); Duplicate(so, 0.0f);
        for (uint16_t i = 0U; i < 32U; ++i) {
            RegTensor<float> x, y;
            DataCopy(x, evenStep + i * 64U); DataCopy(y, oddStep + i * 64U);
            Add(se, se, x, all32); Add(so, so, y, all32);
            Exp(e, se, all32); Exp(o, so, all32);
            RegTensor<bfloat16_t> row, lo, hi;
            DataCopy(row, kPtr + i * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(x, row, all16); Cast<float, bfloat16_t, kBf2fOne>(y, row, all16);
            Mul(x, x, e, all32); Mul(y, y, o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, x, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, y, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(row), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kPlusUb) + i * 16U, row, 33U, all16);

            DataCopy(row, qPtr + i * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(x, row, all16); Cast<float, bfloat16_t, kBf2fOne>(y, row, all16);
            if (applyQScaleInDot) {
                Muls(x, x, qScaleRaw, all32); Muls(y, y, qScaleRaw, all32);
            }
            Mul(x, x, e, all32); Mul(y, y, o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, x, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, y, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(row), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(qPlusUb) + i * 16U, row, 33U, all16);
        }
        Exp(e, se, all32); Exp(o, so, all32);
        DataCopy<float, StoreDist::DIST_INTLV_B32>(UbPtr<float>(dLocalUb), e, o, all32);
    }

    // MTE3 Burst 1 (+ optional RECOMPUTE 5 aux writes)
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (waitSlotFreeMte3) {
        WaitCubeMte3(PrepFlags::SlotFree(slot));
    }
    CopyUbNz33ToL1(L1M::KPlus(slot, b, lane),  kPlusUb,  32U);
    CopyUbNz33ToL1(L1M::KPlusB(slot, b, lane), kPlusBUb, 16U);
    CopyUbNz33ToL1(L1M::KMinus(slot, b, lane), kMinusUb, 32U);
    if (mergePair) {
        GlobalTensor<float> dExchGm;
        dExchGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DecayExchangeAddr(args->scratchBase, coreId, slot, b, lane)));
        DataCopy(dExchGm, UbT<float>(dLocalUb, kDim), kDim);
    } else if (lane == 0U && validChunk) {
        GlobalTensor<float> dOutGm;
        dOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->zoneHAivDBase + pLin * kHAivDPairBytes));
        DataCopy(dOutGm, UbT<float>(dLocalUb, kDim), kDim);
    }
    PipeBarrier<PIPE_V>();

    // Pass B (exact same K_beta, V_beta, savedKqUb & lane sign flips!)
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> b0, b1, b2, b3;
        DataCopy<float, LoadDist::DIST_E2B_B32>(b0, bPtr);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b1, bPtr + 8U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b2, bPtr + 16U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b3, bPtr + 24U);
        __ubuf__ bfloat16_t* kpSrc = UbPtr<bfloat16_t>(kPlusUb);
        __ubuf__ bfloat16_t* kbDst = UbPtr<bfloat16_t>(savedKbUb);
        for (uint16_t s = 0U; s < 8U; ++s) {
            const uint32_t sOff = s * 33U * 16U;
            const uint32_t dOff = s * 32U * 16U;
            RegTensor<bfloat16_t> x, lo, hi;
            RegTensor<float> ev, od;
            DataCopy(x, kpSrc + sOff);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b0, all32); Mul(od, od, b0, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff, lo, all16);

            DataCopy(x, kpSrc + sOff + 128U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b1, all32); Mul(od, od, b1, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 128U, lo, all16);

            DataCopy(x, kpSrc + sOff + 256U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b2, all32); Mul(od, od, b2, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 256U, lo, all16);

            DataCopy(x, kpSrc + sOff + 384U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b3, all32); Mul(od, od, b3, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 384U, lo, all16);
        }
        __ubuf__ bfloat16_t* vDst = UbPtr<bfloat16_t>(vBetaUb);
        for (uint16_t r = 0U; r < 32U; ++r) {
            RegTensor<float> sc, ev, od;
            RegTensor<bfloat16_t> x, lo, hi;
            DataCopy<float, LoadDist::DIST_BRC_B32>(sc, bPtr + r);
            DataCopy(x, vPtr + r * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, sc, all32); Mul(od, od, sc, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(vDst + r * 16U, lo, 33U, all16);
        }
        RegTensor<uint16_t> signMask;
        Duplicate(signMask, static_cast<uint16_t>(0x8000U));
        __ubuf__ uint16_t* kqSrc = UbPtr<uint16_t>(lane == 0U ? kResUb : qPlusUb);
        __ubuf__ uint16_t* kqDst = UbPtr<uint16_t>(savedKqUb);
        for (uint16_t s = 0U; s < 8U; ++s) {
            const uint32_t sOff = s * 33U * 16U;
            const uint32_t dOff = s * 32U * 16U;
            RegTensor<uint16_t> v0, v1, v2, v3;
            DataCopy(v0, kqSrc + sOff); DataCopy(v1, kqSrc + sOff + 128U);
            DataCopy(v2, kqSrc + sOff + 256U); DataCopy(v3, kqSrc + sOff + 384U);
            DataCopy(kqDst + dOff, v0, all16); DataCopy(kqDst + dOff + 128U, v1, all16);
            DataCopy(kqDst + dOff + 256U, v2, all16); DataCopy(kqDst + dOff + 384U, v3, all16);
            Xor(v0, v0, signMask, all16); Xor(v1, v1, signMask, all16);
            Xor(v2, v2, signMask, all16); Xor(v3, v3, signMask, all16);
            DataCopy(kqSrc + sOff, v0, all16); DataCopy(kqSrc + sOff + 128U, v1, all16);
            DataCopy(kqSrc + sOff + 256U, v2, all16); DataCopy(kqSrc + sOff + 384U, v3, all16);
        }
    }

    // MTE3 Burst 2 -> P0Ready + Cold GM writes
    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    if (lane == 0U) {
        if (mergePair) { CopyUbNz33ToL1(L1M::K0Neg(slot, b), kResUb, 32U); }
        CopyUbNz33ToL1(L1M::QPlus0(slot, b), qPlusUb, 32U);
        CopyUbNz33ToL1(L1M::QPlusB(slot, b, 0U), qPlusBUb, 16U);
        CopyUbCompactToL1(L1M::Rhs(slot, b, 0U), savedKbUb, kChunkRows * kDim);
        CopyUbNz33ToL1(L1M::Rhs(slot, b, 0U) + 8U * 1024U, vBetaUb, 32U);
        if (signalP0Ready) { SignalCubeMte3(PrepFlags::P0Ready(slot)); }
        if (!mergePair && validChunk) {
            CopyUbCompactToGm<false>(ToGmAddr(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar0),
                                     savedKqUb, kChunkRows * kDim);
        }
        if (validChunk) {
            GlobalTensor<bfloat16_t> q0Gm;
            q0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->zoneCFwdBase + pLin * kCFwdPairBytes + kCFwdOffQbar0));
            if constexpr (BypassColdZoneL2) { q0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
            DataCopyParams packNz{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows), 1U, 0U};
            DataCopy(q0Gm, UbT<bfloat16_t>(qPlusUb, 33U * kDim), packNz);
        }
    } else {
        CopyUbNz33ToL1(L1M::Q1Neg(slot, b), qPlusUb, 32U);
        CopyUbNz33ToL1(L1M::QPlusB(slot, b, 1U), qPlusBUb, 16U);
        if constexpr (!SingleQuantFuse) {
            // Write unscaled K_beta1 into disjoint Kb1Raw bank so Two-Pass G10 never races AIV P2 Rhs(1) overwrite!
            CopyUbCompactToL1(L1M::Kb1Raw(slot, b), savedKbUb, kChunkRows * kDim);
        } else {
            CopyUbCompactToL1(L1M::FuseKb1(slot, b), savedKbUb, kChunkRows * kDim);
        }
        CopyUbNz33ToL1(L1M::Rhs(slot, b, 1U) + 8U * 1024U, vBetaUb, 32U);
        if (signalP0Ready) { SignalCubeMte3(PrepFlags::P0Ready(slot)); }
        if (validChunk) {
            GlobalTensor<bfloat16_t> k1Gm;
            k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar1));
            DataCopyParams packNz{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows), 1U, 0U};
            DataCopy(k1Gm, UbT<bfloat16_t>(kResUb, 33U * kDim), packNz);
        }
    }
    if constexpr (WriteTrainAux) {
        if (validRows > 0U) {
            const uint64_t qkRow = static_cast<uint64_t>(qkHead) * args->seqLen + rowBase;
            const uint64_t hRow  = static_cast<uint64_t>(head) * args->seqLen + rowBase;
            const bool fullQkAligned = (validRows == kChunkRows) && ((qkRow & 7ULL) == 0ULL);
            const bool fullHAligned  = (validRows == kChunkRows) && ((hRow & 7ULL) == 0ULL);
            const DataCopyExtParams f32Copy{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0};
            if (qkLeader && doNormQk) {
                if (args->trainQHat != 0ULL) {
                    GlobalTensor<bfloat16_t> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainQHat) + qkRow * kDim);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); DataCopy(g, UbT<bfloat16_t>(qUb, kChunkRows * kDim), validRows * kDim);
                }
                if (args->trainKHat != 0ULL) {
                    GlobalTensor<bfloat16_t> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainKHat) + qkRow * kDim);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); DataCopy(g, UbT<bfloat16_t>(kUb, kChunkRows * kDim), validRows * kDim);
                }
                if (args->trainQRstd != 0ULL) {
                    GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainQRstd) + qkRow);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    if (fullQkAligned) {
                        DataCopy(g, UbT<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank), kChunkRows), kChunkRows);
                    } else {
                        DataCopyPad(g, UbT<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank), kChunkRows), f32Copy);
                    }
                }
                if (args->trainKRstd != 0ULL) {
                    GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainKRstd) + qkRow);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    if (fullQkAligned) {
                        DataCopy(g, UbT<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank), kChunkRows), kChunkRows);
                    } else {
                        DataCopyPad(g, UbT<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank), kChunkRows), f32Copy);
                    }
                }
            }
            if (doSigBeta && args->trainBetaEff != 0ULL) {
                GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainBetaEff) + hRow);
                g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                if (fullHAligned) {
                    DataCopy(g, UbT<float>(betaF32Ub, kChunkRows), kChunkRows);
                } else {
                    DataCopyPad(g, UbT<float>(betaF32Ub, kChunkRows), f32Copy);
                }
            }
        }
    }
}

template <uint32_t KeyId, bool SingleQuantFuse, bool BypassColdZoneL2, bool WriteTrainAux, bool DoNormQk>
__aicore__ inline __attribute__((always_inline)) void RunP0BuildAndExportChunkImpl(
    const __gm__ PrepTileArgs* args, uint64_t cachePairIdx,
    uint32_t coreId, uint32_t lane, uint32_t head, uint32_t qkHead, uint32_t rowBase, uint32_t validRows, uint32_t pair,
    uint32_t slot, uint32_t b, uint32_t inBank, bool mergePair, bool validChunk,
    uint32_t betaF32Ub, uint32_t diagSaveUb,
    bool waitSlotFreeMte3, bool signalP0Ready)
{
    using Traits = PrepKeyTraits<KeyId>;
    using L1M    = PrepL1Map<SingleQuantFuse>;
    constexpr bool doNormQk = DoNormQk;
    const bool doSigBeta = ResolveSigBetaV2<KeyId>(args->mathMode);
    const bool qkLeader  = (head % args->qkGroup) == 0U;
    const uint32_t inBase     = PrepUbMap::kInput + inBank * PrepUbMap::kInputSlotBytes;
    const uint32_t gBaseFree  = PrepUbMap::kG + inBank * PrepUbMap::kGSlotBytes; // 16 KiB dead after Hillis-Steele!
    const uint32_t qUb        = inBase + PrepUbMap::kInOffQ;
    const uint32_t kUb        = inBase + PrepUbMap::kInOffK;
    const uint32_t vUb        = inBase + PrepUbMap::kInOffV;
    const uint32_t gEvenUb    = PrepUbMap::kWorkHsTmp;
    const uint32_t gOddUb     = PrepUbMap::kWorkHsTmp + 8U * 1024U;
    const uint32_t dLocalUb   = PrepUbMap::SavedDLocal(slot, b);
    const uint32_t savedKqUb  = PrepUbMap::SavedKq(slot, b);
    const uint32_t savedKbUb  = PrepUbMap::SavedKb1(slot, b); // Used for K_beta compact NZ on BOTH lanes!

    const uint32_t kPlusUb    = PrepUbMap::kStage0;           // 8.5 KiB (NZ33)
    const uint32_t kMinusUb   = PrepUbMap::kStage1;           // 8.5 KiB (NZ33)
    const uint32_t kPlusBUb   = PrepUbMap::kStageHalf;        // 4.5 KiB (NZ17)
    const uint32_t kResUb     = PrepUbMap::kWorkA;            // 8.5 KiB (NZ33: -Kbar_0 on lane 0, Kbar_1 on lane 1)
    const uint32_t qPlusUb    = PrepUbMap::kWorkB;            // 8.5 KiB (NZ33: +Q_plus on lane 0, -Qbar_1 on lane 1)
    const uint32_t qPlusBUb   = gBaseFree;                    // 4.5 KiB (NZ17)
    const uint32_t vBetaUb    = gBaseFree + 4608U;            // 8.5 KiB (NZ33; 4608+8704 = 13312 <= 16384 B)

    __ubuf__ float* gE   = UbPtr<float>(gEvenUb);
    __ubuf__ float* gO   = UbPtr<float>(gOddUb);
    __ubuf__ bfloat16_t* kPtr = UbPtr<bfloat16_t>(kUb);
    __ubuf__ bfloat16_t* qPtr = UbPtr<bfloat16_t>(qUb);
    __ubuf__ bfloat16_t* vPtr = UbPtr<bfloat16_t>(vUb);
    __ubuf__ float* invQ = UbPtr<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank));
    __ubuf__ float* invK = UbPtr<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank));
    __ubuf__ float* bPtr = UbPtr<float>(betaF32Ub);

    // 256B-aligned temporary buffers in unused tail of gBaseFree (13312..13824 <= 16384 B) for kCaptureDiag!
    const uint32_t diagTmp0Ub = gBaseFree + 13312U;
    const uint32_t diagTmp1Ub = gBaseFree + 13568U;

    // SINGLE FUSED PASS: Exp(G) ONCE -> K_minus, Kbar (+ savedKq0 / -Kbar_0 via 1-cycle Xor), K_plus, K_plus_B, K_beta,
    //                                 -> Q_plus (+ savedKq1 / -Qbar_1 via 1-cycle Xor), Q_plus_B, exact diag!
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> gHalfE, gHalfO, gB1E, gB1O, gTotE, gTotO;
        RegTensor<float> dHalfE, dHalfO, dB1E, dB1O, dTotE, dTotO, zero;
        RegTensor<uint16_t> signMask;
        Duplicate(zero, 0.0f);
        Duplicate(signMask, static_cast<uint16_t>(0x8000U));

        DataCopy(gHalfE, gE + 15U * 64U);
        DataCopy(gHalfO, gO + 15U * 64U);
        DataCopy(gB1E,   gE + 31U * 64U);
        DataCopy(gB1O,   gO + 31U * 64U);
        // Stage 4 (stride=16): g_total = G_0[15] + G_1_local[15]
        Add(gTotE, gHalfE, gB1E, all32);
        Add(gTotO, gHalfO, gB1O, all32);
        Exp(dHalfE, gHalfE, all32);
        Exp(dHalfO, gHalfO, all32);
        Exp(dB1E,   gB1E,   all32);
        Exp(dB1O,   gB1O,   all32);
        Exp(dTotE,  gTotE,  all32);
        Exp(dTotO,  gTotO,  all32);
        // Store interleaved d_local [128] FP32
        DataCopy<float, StoreDist::DIST_INTLV_B32>(UbPtr<float>(dLocalUb), dTotE, dTotO, all32);

        UnalignReg storeDiag0, storeDiag1;
        __ubuf__ float* curDiag0 = UbPtr<float>(diagTmp0Ub);
        __ubuf__ float* curDiag1 = UbPtr<float>(diagTmp1Ub);
        const float qScaleRaw = args->queryScale;

        for (uint16_t i = 0U; i < 16U; ++i) {
            RegTensor<bfloat16_t> rk0, rk1, rq0, rq1, lo, hi, pack;
            RegTensor<float> k0e, k0o, k1e, k1o, q0e, q0o, q1e, q1o;
            RegTensor<float> g0e, g0o, g1e, g1o;
            RegTensor<float> ep0e, ep0o, en0e, en0o, ep1e, ep1o, en1e, en1o;
            RegTensor<float> t0, t1, t2, t3, sc0, sc1;

            // Load G_0[i], G_1_local[i] & compute Exp/FusedExpSub ONCE!
            DataCopy(g0e, gE + i * 64U);
            DataCopy(g0o, gO + i * 64U);
            DataCopy(g1e, gE + (i + 16U) * 64U);
            DataCopy(g1o, gO + (i + 16U) * 64U);
            Exp(ep0e, g0e, all32);
            Exp(ep0o, g0o, all32);
            FusedExpSub(en0e, zero, g0e, all32);
            FusedExpSub(en0o, zero, g0o, all32);
            Exp(ep1e, g1e, all32);
            Exp(ep1o, g1o, all32);
            FusedExpSub(en1e, zero, g1e, all32);
            FusedExpSub(en1o, zero, g1o, all32);

            // Load & normalize K[i], K[16+i]
            DataCopy(rk0, kPtr + i * kDim);
            DataCopy(rk1, kPtr + (i + 16U) * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(k0e, rk0, all16);
            Cast<float, bfloat16_t, kBf2fOne>(k0o, rk0, all16);
            Cast<float, bfloat16_t, kBf2fZero>(k1e, rk1, all16);
            Cast<float, bfloat16_t, kBf2fOne>(k1o, rk1, all16);
            if constexpr (DoNormQk) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(sc0, invK + i);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sc1, invK + i + 16U);
                Mul(k0e, k0e, sc0, all32); Mul(k0o, k0o, sc0, all32);
                Mul(k1e, k1e, sc1, all32); Mul(k1o, k1o, sc1, all32);
                if constexpr (WriteTrainAux) {
                    // Unconditional UB store keeps for(i=0..15) 100% branch-free VLOOPV2_V310! (GM export gates on qkLeader.)
                    Cast<bfloat16_t, float, kF2bfZero>(lo, k0e, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, k0o, all16);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(pack), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                    DataCopy(kPtr + i * kDim, pack, all16);
                    Cast<bfloat16_t, float, kF2bfZero>(lo, k1e, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, k1o, all16);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(pack), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                    DataCopy(kPtr + (i + 16U) * kDim, pack, all16);
                }
            }

            // K_minus[i] = k[i] * exp(-G_0[i]), K_minus[16+i] = k[16+i] * exp(-G_1_local[i])
            Mul(t0, k0e, en0e, all32); Mul(t1, k0o, en0o, all32);
            Mul(t2, k1e, en1e, all32); Mul(t3, k1o, en1o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kMinusUb) + i * 16U, pack, 33U, all16);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t2, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t3, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kMinusUb) + (i + 16U) * 16U, pack, 33U, all16);

            // Kbar[i] = K_minus[i] * d_half * d_band1, Kbar[16+i] = K_minus[16+i] * d_band1 (positive -> kResUb; contiguous copy+Xor below!)
            Mul(t0, t0, dHalfE, all32); Mul(t1, t1, dHalfO, all32);
            Mul(t0, t0, dB1E,   all32); Mul(t1, t1, dB1O,   all32);
            Mul(t2, t2, dB1E,   all32); Mul(t3, t3, dB1O,   all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kResUb) + i * 16U, pack, 33U, all16);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t2, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t3, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kResUb) + (i + 16U) * 16U, pack, 33U, all16);

            // K_plus[i] = k[i] * exp(G_0[i]), K_plus_B[i] = k[16+i] * exp(G_1_local[i]), K_plus[16+i] = K_plus_B[i] * d_half
            // (K_beta computed contiguously from kPlusUb below with 0 VSSTB!)
            Mul(t0, k0e, ep0e, all32); Mul(t1, k0o, ep0o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kPlusUb) + i * 16U, pack, 33U, all16);

            Mul(t0, k1e, ep1e, all32); Mul(t1, k1o, ep1o, all32);
            Mul(t2, t0, dHalfE, all32); Mul(t3, t1, dHalfO, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kPlusBUb) + i * 16U, pack, 17U, all16);

            Cast<bfloat16_t, float, kF2bfZero>(lo, t2, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t3, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kPlusUb) + (i + 16U) * 16U, pack, 33U, all16);

            // Load & normalize Q[i], Q[16+i] — REUSE ep0e/ep0o/ep1e/ep1o ALREADY IN REGISTERS (0 extra Exp!)
            DataCopy(rq0, qPtr + i * kDim);
            DataCopy(rq1, qPtr + (i + 16U) * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(q0e, rq0, all16);
            Cast<float, bfloat16_t, kBf2fOne>(q0o, rq0, all16);
            Cast<float, bfloat16_t, kBf2fZero>(q1e, rq1, all16);
            Cast<float, bfloat16_t, kBf2fOne>(q1o, rq1, all16);
            if constexpr (DoNormQk) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(sc0, invQ + i);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sc1, invQ + i + 16U);
                Mul(q0e, q0e, sc0, all32); Mul(q0o, q0o, sc0, all32);
                Mul(q1e, q1e, sc1, all32); Mul(q1o, q1o, sc1, all32);
                if constexpr (WriteTrainAux) {
                    // Unconditional UB store keeps for(i=0..15) 100% branch-free VLOOPV2_V310! (GM export gates on qkLeader.)
                    Cast<bfloat16_t, float, kF2bfZero>(lo, q0e, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, q0o, all16);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(pack), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                    DataCopy(qPtr + i * kDim, pack, all16);
                    Cast<bfloat16_t, float, kF2bfZero>(lo, q1e, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, q1o, all16);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(pack), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                    DataCopy(qPtr + (i + 16U) * kDim, pack, all16);
                    // Immediately scale in-register (16 ns/Pair) -> downstream Q_plus/Qbar/Aqk/PairB10/Sum128/FwdTile 100% identical!
                    Muls(q0e, q0e, qScaleRaw, all32); Muls(q0o, q0o, qScaleRaw, all32);
                    Muls(q1e, q1e, qScaleRaw, all32); Muls(q1o, q1o, qScaleRaw, all32);
                }
            } else {
                Muls(q0e, q0e, qScaleRaw, all32); Muls(q0o, q0o, qScaleRaw, all32);
                Muls(q1e, q1e, qScaleRaw, all32); Muls(q1o, q1o, qScaleRaw, all32);
            }
            if constexpr (Traits::kCaptureDiag) {
                RegTensor<float> d0, d1;
                Mul(d0, q0e, k0e, all32); AscendC::Reg::MulAddDst(d0, q0o, k0o, all32); ReduceSum(d0, d0, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curDiag0, d0, storeDiag0, 1);
                Mul(d1, q1e, k1e, all32); AscendC::Reg::MulAddDst(d1, q1o, k1o, all32); ReduceSum(d1, d1, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curDiag1, d1, storeDiag1, 1);
            }

            // Q_plus[i] = q[i] * exp(G_0[i]), Q_plus_B[i] = q[16+i] * exp(G_1_local[i]), Q_plus[16+i] = Q_plus_B[i] * d_half
            // (100% branch-free -> hardware VLOOPV2_V310! Contiguous savedKq + lane-1 Xor below!)
            Mul(t0, q0e, ep0e, all32); Mul(t1, q0o, ep0o, all32);
            Mul(t2, q1e, ep1e, all32); Mul(t3, q1o, ep1o, all32);
            Mul(q1e, t2, dHalfE, all32); Mul(q1o, t3, dHalfO, all32);

            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(qPlusUb) + i * 16U, pack, 33U, all16);

            Cast<bfloat16_t, float, kF2bfZero>(lo, t2, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t3, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(qPlusBUb) + i * 16U, pack, 17U, all16);

            Cast<bfloat16_t, float, kF2bfZero>(lo, q1e, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, q1o, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(qPlusUb) + (i + 16U) * 16U, pack, 33U, all16);
        }
        if constexpr (Traits::kCaptureDiag) {
            vstas(storeDiag0, curDiag0, 0, POST_UPDATE);
            vstas(storeDiag1, curDiag1, 0, POST_UPDATE);
        }
        (void)signMask;
    }

    // MTE3 Burst 1 (overlaps 100% with Pass B on PIPE_V!):
    // WaitCubeMte3(SlotFree) stalls ONLY PIPE_MTE3 — PIPE_V immediately runs Pass B in parallel with Cube WU!
    (void)pair;
    const uint64_t pLin = cachePairIdx;
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (waitSlotFreeMte3) {
        WaitCubeMte3(PrepFlags::SlotFree(slot));
    }
    CopyUbNz33ToL1(L1M::KPlus(slot, b, lane),  kPlusUb,  32U);
    CopyUbNz33ToL1(L1M::KPlusB(slot, b, lane), kPlusBUb, 16U);
    CopyUbNz33ToL1(L1M::KMinus(slot, b, lane), kMinusUb, 32U);
    if (mergePair) {
        GlobalTensor<float> dExchGm;
        dExchGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DecayExchangeAddr(args->scratchBase, coreId, slot, b, lane)));
        DataCopy(dExchGm, UbT<float>(dLocalUb, kDim), kDim);
    } else if (lane == 0U && validChunk) {
        GlobalTensor<float> dOutGm;
        dOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->zoneHAivDBase + pLin * kHAivDPairBytes));
        DataCopy(dOutGm, UbT<float>(dLocalUb, kDim), kDim);
    }

    PipeBarrier<PIPE_V>();

    // Pass B (100% contiguous VLOOPV2_V310, overlapped with MTE3 Burst 1!):
    //   1) K_beta = K_plus * beta -> savedKbUb (NZ32, via DIST_E2B_B32 — 8x faster than 32 VSSTB!)
    //   2) V_beta = V * beta -> vBetaUb (NZ33)
    //   3) Save positive Kbar_0 / Qbar_1 -> savedKqUb (NZ32) & negate kResUb (lane 0) / qPlusUb+qPlusBUb (lane 1) in-place!
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> b0, b1, b2, b3;
        DataCopy<float, LoadDist::DIST_E2B_B32>(b0, bPtr);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b1, bPtr + 8U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b2, bPtr + 16U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b3, bPtr + 24U);
        __ubuf__ bfloat16_t* kpSrc = UbPtr<bfloat16_t>(kPlusUb);
        __ubuf__ bfloat16_t* kbDst = UbPtr<bfloat16_t>(savedKbUb);
        for (uint16_t s = 0U; s < 8U; ++s) {
            const uint32_t sOff = s * 33U * 16U;
            const uint32_t dOff = s * 32U * 16U;
            RegTensor<bfloat16_t> x, lo, hi;
            RegTensor<float> ev, od;

            DataCopy(x, kpSrc + sOff);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b0, all32); Mul(od, od, b0, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff, lo, all16);

            DataCopy(x, kpSrc + sOff + 128U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b1, all32); Mul(od, od, b1, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 128U, lo, all16);

            DataCopy(x, kpSrc + sOff + 256U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b2, all32); Mul(od, od, b2, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 256U, lo, all16);

            DataCopy(x, kpSrc + sOff + 384U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b3, all32); Mul(od, od, b3, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 384U, lo, all16);
        }

        // V_beta = V * beta -> vBetaUb (NZ33, clean VLOOPV2!)
        __ubuf__ bfloat16_t* vDst = UbPtr<bfloat16_t>(vBetaUb);
        for (uint16_t r = 0U; r < 32U; ++r) {
            RegTensor<float> sc, ev, od;
            RegTensor<bfloat16_t> x, lo, hi;
            DataCopy<float, LoadDist::DIST_BRC_B32>(sc, bPtr + r);
            DataCopy(x, vPtr + r * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16);
            Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, sc, all32);
            Mul(od, od, sc, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(vDst + r * 16U, lo, 33U, all16);
        }

        // Contiguous Pack + 1-cycle Xor sign flip (0 VSSTB!):
        //   lane 0: kResUb -> savedKqUb (+Kbar_0) & in-place negate kResUb (-Kbar_0)
        //   lane 1: qPlusUb -> savedKqUb (+Qbar_1) & in-place negate qPlusUb (-Qbar_1) + qPlusBUb (-Q_plus_B)
        RegTensor<uint16_t> signMask;
        Duplicate(signMask, static_cast<uint16_t>(0x8000U));
        __ubuf__ uint16_t* kqSrc = UbPtr<uint16_t>(lane == 0U ? kResUb : qPlusUb);
        __ubuf__ uint16_t* kqDst = UbPtr<uint16_t>(savedKqUb);
        for (uint16_t s = 0U; s < 8U; ++s) {
            const uint32_t sOff = s * 33U * 16U;
            const uint32_t dOff = s * 32U * 16U;
            RegTensor<uint16_t> v0, v1, v2, v3;
            DataCopy(v0, kqSrc + sOff);
            DataCopy(v1, kqSrc + sOff + 128U);
            DataCopy(v2, kqSrc + sOff + 256U);
            DataCopy(v3, kqSrc + sOff + 384U);
            DataCopy(kqDst + dOff,        v0, all16);
            DataCopy(kqDst + dOff + 128U, v1, all16);
            DataCopy(kqDst + dOff + 256U, v2, all16);
            DataCopy(kqDst + dOff + 384U, v3, all16);
            Xor(v0, v0, signMask, all16);
            Xor(v1, v1, signMask, all16);
            Xor(v2, v2, signMask, all16);
            Xor(v3, v3, signMask, all16);
            DataCopy(kqSrc + sOff,        v0, all16);
            DataCopy(kqSrc + sOff + 128U, v1, all16);
            DataCopy(kqSrc + sOff + 256U, v2, all16);
            DataCopy(kqSrc + sOff + 384U, v3, all16);
        }
        if (lane == 1U) {
            __ubuf__ uint16_t* qbPtr = UbPtr<uint16_t>(qPlusBUb);
            for (uint16_t s = 0U; s < 8U; ++s) {
                const uint32_t sOff = s * 17U * 16U;
                RegTensor<uint16_t> v0, v1;
                DataCopy(v0, qbPtr + sOff);
                DataCopy(v1, qbPtr + sOff + 128U);
                Xor(v0, v0, signMask, all16);
                Xor(v1, v1, signMask, all16);
                DataCopy(qbPtr + sOff,        v0, all16);
                DataCopy(qbPtr + sOff + 128U, v1, all16);
            }
        }
    }
    if constexpr (Traits::kCaptureDiag) {
        PipeBarrier<PIPE_V>();
        DataCopy(UbT<float>(diagSaveUb, 16U), UbT<float>(diagTmp0Ub, 16U), 16U);
        DataCopy(UbT<float>(diagSaveUb + 64U, 16U), UbT<float>(diagTmp1Ub, 16U), 16U);
    }

    // MTE3 Burst 2: Remaining L1 factors -> SignalCubeMte3(P0Ready) IMMEDIATELY -> Cold GM writes AFTER!
    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    if (lane == 0U) {
        if (mergePair) {
            CopyUbNz33ToL1(L1M::K0Neg(slot, b), kResUb, 32U);
        }
        CopyUbNz33ToL1(L1M::QPlus0(slot, b), qPlusUb, 32U);
        CopyUbNz33ToL1(L1M::QPlusB(slot, b, 0U), qPlusBUb, 16U);
        CopyUbCompactToL1(L1M::Rhs(slot, b, 0U), savedKbUb, kChunkRows * kDim);
        CopyUbNz33ToL1(L1M::Rhs(slot, b, 0U) + 8U * 1024U, vBetaUb, 32U);
        if (signalP0Ready) {
            SignalCubeMte3(PrepFlags::P0Ready(slot));
        }
        if (!mergePair && validChunk) {
            CopyUbCompactToGm<false>(ToGmAddr(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar0),
                                     savedKqUb, kChunkRows * kDim);
        }
        if (validChunk) {
            GlobalTensor<bfloat16_t> q0Gm;
            q0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->zoneCFwdBase + pLin * kCFwdPairBytes + kCFwdOffQbar0));
            if constexpr (BypassColdZoneL2) {
                q0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopyParams packNz{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows), 1U, 0U};
            DataCopy(q0Gm, UbT<bfloat16_t>(qPlusUb, 33U * kDim), packNz);
        }
    } else {
        CopyUbNz33ToL1(L1M::Q1Neg(slot, b), qPlusUb, 32U);
        CopyUbNz33ToL1(L1M::QPlusB(slot, b, 1U), qPlusBUb, 16U);
        if constexpr (!SingleQuantFuse) {
            // Write unscaled K_beta1 into disjoint Kb1Raw bank so Two-Pass G10 never races AIV P2 Rhs(1) overwrite!
            CopyUbCompactToL1(L1M::Kb1Raw(slot, b), savedKbUb, kChunkRows * kDim);
        } else {
            CopyUbCompactToL1(L1M::FuseKb1(slot, b), savedKbUb, kChunkRows * kDim);
        }
        CopyUbNz33ToL1(L1M::Rhs(slot, b, 1U) + 8U * 1024U, vBetaUb, 32U);
        if (signalP0Ready) {
            SignalCubeMte3(PrepFlags::P0Ready(slot));
        }
        if (validChunk) {
            GlobalTensor<bfloat16_t> k1Gm;
            k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar1));
            DataCopyParams packNz{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows), 1U, 0U};
            DataCopy(k1Gm, UbT<bfloat16_t>(kResUb, 33U * kDim), packNz);
        }
    }
    if constexpr (WriteTrainAux) {
        if (validRows > 0U) {
            const uint64_t qkRow = static_cast<uint64_t>(qkHead) * args->seqLen + rowBase;
            const uint64_t hRow  = static_cast<uint64_t>(head) * args->seqLen + rowBase;
            const bool fullQkAligned = (validRows == kChunkRows) && ((qkRow & 7ULL) == 0ULL);
            const bool fullHAligned  = (validRows == kChunkRows) && ((hRow & 7ULL) == 0ULL);
            const DataCopyExtParams f32Copy{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0};
            if (qkLeader && doNormQk) {
                if (args->trainQHat != 0ULL) {
                    GlobalTensor<bfloat16_t> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainQHat) + qkRow * kDim);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); DataCopy(g, UbT<bfloat16_t>(qUb, kChunkRows * kDim), validRows * kDim);
                }
                if (args->trainKHat != 0ULL) {
                    GlobalTensor<bfloat16_t> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainKHat) + qkRow * kDim);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); DataCopy(g, UbT<bfloat16_t>(kUb, kChunkRows * kDim), validRows * kDim);
                }
                if (args->trainQRstd != 0ULL) {
                    GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainQRstd) + qkRow);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    if (fullQkAligned) {
                        DataCopy(g, UbT<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank), kChunkRows), kChunkRows);
                    } else {
                        DataCopyPad(g, UbT<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank), kChunkRows), f32Copy);
                    }
                }
                if (args->trainKRstd != 0ULL) {
                    GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainKRstd) + qkRow);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    if (fullQkAligned) {
                        DataCopy(g, UbT<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank), kChunkRows), kChunkRows);
                    } else {
                        DataCopyPad(g, UbT<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank), kChunkRows), f32Copy);
                    }
                }
            }
            if (doSigBeta && args->trainBetaEff != 0ULL) {
                GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainBetaEff) + hRow);
                g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                if (fullHAligned) {
                    DataCopy(g, UbT<float>(betaF32Ub, kChunkRows), kChunkRows);
                } else {
                    DataCopyPad(g, UbT<float>(betaF32Ub, kChunkRows), f32Copy);
                }
            }
        }
    }
}

template <uint32_t KeyId, bool SingleQuantFuse, bool BypassColdZoneL2, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunP0BuildAndExportChunk(
    const __gm__ PrepTileArgs* args, uint64_t cachePairIdx,
    uint32_t coreId, uint32_t lane, uint32_t head, uint32_t qkHead, uint32_t rowBase, uint32_t validRows, uint32_t pair,
    uint32_t slot, uint32_t b, uint32_t inBank, bool mergePair, bool validChunk,
    uint32_t betaF32Ub, uint32_t diagSaveUb,
    bool waitSlotFreeMte3, bool signalP0Ready)
{
    using Traits = PrepKeyTraits<KeyId>;
    if constexpr (!Traits::kFlex) {
        RunP0BuildAndExportChunkImpl<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux, Traits::kNormalizeQK>(
            args, cachePairIdx, coreId, lane, head, qkHead, rowBase, validRows, pair,
            slot, b, inBank, mergePair, validChunk, betaF32Ub, diagSaveUb, waitSlotFreeMte3, signalP0Ready);
    } else if (ResolveNormQkV2<KeyId>(args->mathMode)) {
        RunP0BuildAndExportChunkImpl<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux, true>(
            args, cachePairIdx, coreId, lane, head, qkHead, rowBase, validRows, pair,
            slot, b, inBank, mergePair, validChunk, betaF32Ub, diagSaveUb, waitSlotFreeMte3, signalP0Ready);
    } else {
        RunP0BuildAndExportChunkImpl<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux, false>(
            args, cachePairIdx, coreId, lane, head, qkHead, rowBase, validRows, pair,
            slot, b, inBank, mergePair, validChunk, betaF32Ub, diagSaveUb, waitSlotFreeMte3, signalP0Ready);
    }
}

} // namespace DetailVec

#endif // __DAV_C310_VEC__

} // namespace KcpV2
