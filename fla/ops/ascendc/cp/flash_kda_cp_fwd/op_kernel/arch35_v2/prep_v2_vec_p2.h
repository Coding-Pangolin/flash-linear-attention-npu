// SPDX-License-Identifier: BSD-3-Clause
// PrepTile V2.2 Vector P2 & Batch Orchestration (__DAV_C310_VEC__): Pure AIV FP32 Inverse, PostInv Writeback & Batch Loops.
#pragma once

#include "prep_v2_vec_p0.h"

namespace KcpV2 {

#if defined(__DAV_C310_VEC__)

namespace DetailVec {

// ============================================================================
// P2: 100%-SIMD (64 FP32 = 256B) Batch=2 Pairs Triangular Inverse!
//   Step 1: Simultaneous inversion of 4 diagonal 16x16 blocks:
//           {L00^(0), L11^(0), L00^(1), L11^(1)} via DIST_E2B_B32 (120 full-width MulAdd = 60/Chunk)
//   Step 2: Pure FP32 T_10 = T_11 @ L_10 @ T_00 via 8x8 DIST_E2B_B32 + DIST_BLK
//           (48 + 48 = 96 full-width MulAdd / Chunk)
//   Zero MaskPattern::Q, zero scalar loops, zero register spills!
// ============================================================================

// Pure-register 3-cycle 8x16 -> 16x8 transpose macro (expanded directly inside __VEC_SCOPE__, 0 UB round-trip!)
#define KCP_V2_TRANSPOSE_8X16(colLo, colHi, r03, r47)     \
    do {                                                  \
        RegTensor<float> _u0, _u1, _w0, _w1;              \
        Interleave(_u0, _u1, (r03), (r47));               \
        Interleave(_w0, _w1, _u0, _u1);                   \
        Interleave((colLo), (colHi), _w0, _w1);           \
    } while (0)

// Compile-time pivot macro for Step 1 inside __VEC_SCOPE__:
// keeps all 16 row registers v0..v15 strictly in hardware vector registers (0 spills, 0 calls!).
#define KCP_V2_STEP1_UPD(vr, vk, R, K, bcastPtr, maskAll)                                        \
    do {                                                                                         \
        if constexpr ((R) > (K)) {                                                               \
            RegTensor<float> _s;                                                                 \
            DataCopy<float, LoadDist::DIST_E2B_B32>(_s, (bcastPtr) + ((R) * 16U + (K)) * 8U);    \
            AscendC::Reg::MulAddDst((vr), (vk), _s, (maskAll));                                  \
        }                                                                                        \
    } while (0)

#define KCP_V2_STEP1_PIVOT(K, vk, bcastPtr, tDiagPtr, maskAll)                                   \
    do {                                                                                         \
        DataCopy((tDiagPtr) + (K) * 64U, (vk), (maskAll));                                       \
        KCP_V2_STEP1_UPD(v1,  vk, 1U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v2,  vk, 2U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v3,  vk, 3U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v4,  vk, 4U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v5,  vk, 5U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v6,  vk, 6U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v7,  vk, 7U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v8,  vk, 8U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v9,  vk, 9U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v10, vk, 10U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v11, vk, 11U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v12, vk, 12U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v13, vk, 13U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v14, vk, 14U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v15, vk, 15U, K, bcastPtr, maskAll);                                    \
    } while (0)

__aicore__ inline __attribute__((always_inline)) void RunP2BatchInverse(
    uint32_t slot, uint32_t batchCount, uint32_t betaF32BaseUb)
{
    // 1. Scale & mask A_kk -> L00, L10, L11 in kWorkHsTmp (6 KiB):
    //    kWorkHsTmp + 0K: L00^(0) [1K]
    //    kWorkHsTmp + 1K: L11^(0) [1K]
    //    kWorkHsTmp + 2K: L00^(1) [1K]
    //    kWorkHsTmp + 3K: L11^(1) [1K]
    //    kWorkHsTmp + 4K: L10^(0) [1K]
    //    kWorkHsTmp + 5K: L10^(1) [1K]
    __ubuf__ float* l00_0 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 0U * 1024U);
    __ubuf__ float* l11_0 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 1U * 1024U);
    __ubuf__ float* l00_1 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 2U * 1024U);
    __ubuf__ float* l11_1 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 3U * 1024U);
    __ubuf__ float* l10_0 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 4U * 1024U);
    __ubuf__ float* l10_1 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 5U * 1024U);
    __ubuf__ float* trilMask = UbPtr<float>(PrepUbMap::kP2StrictTril);

    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t b = 0U; b < static_cast<uint16_t>(batchCount); ++b) {
            __ubuf__ float* akk = UbPtr<float>(PrepUbMap::kAkkRecv + slot * PrepUbMap::kAkkSlotBytes + b * 4U * 1024U);
            __ubuf__ float* bPtr = UbPtr<float>(betaF32BaseUb + b * 128U);
            __ubuf__ float* d00 = (b == 0U) ? l00_0 : l00_1;
            __ubuf__ float* d11 = (b == 0U) ? l11_0 : l11_1;
            __ubuf__ float* d10 = (b == 0U) ? l10_0 : l10_1;

            // Band 0 (rows 0..15): L00 = -beta * A_kk(0,0) * strict_tril
            for (uint16_t j = 0U; j < 2U; ++j) {
                RegTensor<float> bv, bLo, bHi, a0, a1, m0, m1;
                DataCopy<float, LoadDist::DIST_E2B_B32>(bv, bPtr + j * 8U);
                Muls(bv, bv, -1.0f, all);
                Interleave(bLo, bHi, bv, bv);
                DataCopy(a0, akk + j * 128U);
                DataCopy(a1, akk + j * 128U + 64U);
                DataCopy(m0, trilMask + j * 128U);
                DataCopy(m1, trilMask + j * 128U + 64U);
                Mul(a0, a0, bLo, all); Mul(a0, a0, m0, all);
                Mul(a1, a1, bHi, all); Mul(a1, a1, m1, all);
                DataCopy(d00 + j * 128U, a0, all);
                DataCopy(d00 + j * 128U + 64U, a1, all);
            }
            // Band 1 (rows 16..31): L10 = -beta * A_kk(1,0), L11 = -beta * A_kk(1,1) * strict_tril
            for (uint16_t j = 0U; j < 2U; ++j) {
                RegTensor<float> bv, bLo, bHi, a0, a1, c0, c1, m0, m1;
                DataCopy<float, LoadDist::DIST_E2B_B32>(bv, bPtr + 16U + j * 8U);
                Muls(bv, bv, -1.0f, all);
                Interleave(bLo, bHi, bv, bv);
                // A_kk(1,0) at akk + 256, A_kk(1,1) at akk + 768
                DataCopy(c0, akk + 256U + j * 128U);
                DataCopy(c1, akk + 256U + j * 128U + 64U);
                DataCopy(a0, akk + 768U + j * 128U);
                DataCopy(a1, akk + 768U + j * 128U + 64U);
                DataCopy(m0, trilMask + j * 128U);
                DataCopy(m1, trilMask + j * 128U + 64U);
                Mul(c0, c0, bLo, all);
                Mul(c1, c1, bHi, all);
                Mul(a0, a0, bLo, all); Mul(a0, a0, m0, all);
                Mul(a1, a1, bHi, all); Mul(a1, a1, m1, all);
                DataCopy(d10 + j * 128U, c0, all);
                DataCopy(d10 + j * 128U + 64U, c1, all);
                DataCopy(d11 + j * 128U, a0, all);
                DataCopy(d11 + j * 128U + 64U, a1, all);
            }
        }
        // If batchCount == 1, mirror chunk 0 into chunk 1 slots (keeps Step 1 100% branch-free)
        if (batchCount == 1U) {
            for (uint16_t k = 0U; k < 4U; ++k) {
                RegTensor<float> t;
                DataCopy(t, l00_0 + k * 64U);
                DataCopy(l00_1 + k * 64U, t, all);
                DataCopy(t, l11_0 + k * 64U);
                DataCopy(l11_1 + k * 64U, t, all);
            }
        }
    }
    PipeBarrier<PIPE_V>();

    // 2. Pack bcastL [256 x 8] FP32 in pure 100%-SIMD (0 scalar ops!):
    //    bcastL[(r*16 + k)*8 + 0..7] = [L00^(0), L00^(0), L11^(0), L11^(0), L00^(1), L00^(1), L11^(1), L11^(1)]
    __ubuf__ float* bcastL = UbPtr<float>(PrepUbMap::kP2BcastL);
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t blk = 0U; blk < 4U; ++blk) {
            RegTensor<float> vA, vB, vC, vD;
            RegTensor<float> ac0, ac1, bd0, bd1, abcd0, abcd1, o0, o1;
            DataCopy(vA, l00_0 + blk * 64U);
            DataCopy(vB, l11_0 + blk * 64U);
            DataCopy(vC, l00_1 + blk * 64U);
            DataCopy(vD, l11_1 + blk * 64U);
            Interleave(ac0, ac1, vA, vC);
            Interleave(bd0, bd1, vB, vD);
            // First 32 elements -> 256 floats (4 stores)
            Interleave(abcd0, abcd1, ac0, bd0);
            Interleave(o0, o1, abcd0, abcd0);
            DataCopy(bcastL + (blk * 64U + 0U)  * 8U, o0, all);
            DataCopy(bcastL + (blk * 64U + 8U)  * 8U, o1, all);
            Interleave(o0, o1, abcd1, abcd1);
            DataCopy(bcastL + (blk * 64U + 16U) * 8U, o0, all);
            DataCopy(bcastL + (blk * 64U + 24U) * 8U, o1, all);
            // Second 32 elements -> 256 floats (4 stores)
            Interleave(abcd0, abcd1, ac1, bd1);
            Interleave(o0, o1, abcd0, abcd0);
            DataCopy(bcastL + (blk * 64U + 32U) * 8U, o0, all);
            DataCopy(bcastL + (blk * 64U + 40U) * 8U, o1, all);
            Interleave(o0, o1, abcd1, abcd1);
            DataCopy(bcastL + (blk * 64U + 48U) * 8U, o0, all);
            DataCopy(bcastL + (blk * 64U + 56U) * 8U, o1, all);
        }
    }
    PipeBarrier<PIPE_V>();

    // 3. Step 1: Simultaneous 100%-SIMD Forward Substitution across all 4 diagonal 16x16 blocks!
    //    Exact 120 full-width 64-FP32 MulAddDst = 60 full-width MulAdd / Chunk!
    __ubuf__ float* eye4  = UbPtr<float>(PrepUbMap::kP2Eye4);
    __ubuf__ float* tDiag = UbPtr<float>(PrepUbMap::kP2TDiag);
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> v0, v1, v2, v3, v4, v5, v6, v7;
        RegTensor<float> v8, v9, v10, v11, v12, v13, v14, v15;
        DataCopy(v0,  eye4 + 0U  * 64U); DataCopy(v1,  eye4 + 1U  * 64U);
        DataCopy(v2,  eye4 + 2U  * 64U); DataCopy(v3,  eye4 + 3U  * 64U);
        DataCopy(v4,  eye4 + 4U  * 64U); DataCopy(v5,  eye4 + 5U  * 64U);
        DataCopy(v6,  eye4 + 6U  * 64U); DataCopy(v7,  eye4 + 7U  * 64U);
        DataCopy(v8,  eye4 + 8U  * 64U); DataCopy(v9,  eye4 + 9U  * 64U);
        DataCopy(v10, eye4 + 10U * 64U); DataCopy(v11, eye4 + 11U * 64U);
        DataCopy(v12, eye4 + 12U * 64U); DataCopy(v13, eye4 + 13U * 64U);
        DataCopy(v14, eye4 + 14U * 64U); DataCopy(v15, eye4 + 15U * 64U);

        KCP_V2_STEP1_PIVOT(0U,  v0,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(1U,  v1,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(2U,  v2,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(3U,  v3,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(4U,  v4,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(5U,  v5,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(6U,  v6,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(7U,  v7,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(8U,  v8,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(9U,  v9,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(10U, v10, bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(11U, v11, bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(12U, v12, bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(13U, v13, bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(14U, v14, bcastL, tDiag, all);
        DataCopy(tDiag + 15U * 64U, v15, all);
    }
    PipeBarrier<PIPE_V>();

    // 4. Step 2: Pure FP32 T_10 = T_11 @ L_10 @ T_00 via 8x8 DIST_E2B_B32 + DIST_BLK (96 full-width MulAdd / Chunk)
    //    and pack final [32, 32] BF16 NZ T -> PrepUbMap::kP2TNzOut + b * 2 KiB!
    __ubuf__ float* l10T   = UbPtr<float>(PrepUbMap::kP2L10T);   // [2 row-bands][16 cols][8 floats] = 1 KiB
    __ubuf__ float* t11T   = UbPtr<float>(PrepUbMap::kP2T11T);   // [2 row-bands][16 cols][8 floats] = 1 KiB
    __ubuf__ float* zTiles = UbPtr<float>(PrepUbMap::kP2ZTiles); // 4 x 8x8 tiles = 1 KiB
    __ubuf__ float* t10Row = UbPtr<float>(PrepUbMap::kP2T10Row); // [16, 16] FP32 row-major = 1 KiB

    for (uint32_t b = 0U; b < batchCount; ++b) {
        __ubuf__ float* l10Src = (b == 0U) ? l10_0 : l10_1;
        __ubuf__ bfloat16_t* tNzDst = UbPtr<bfloat16_t>(PrepUbMap::kP2TNzOut + b * 2U * 1024U);
        const uint32_t qOff00 = b * 32U;        // col offset of T00^(b) inside tDiag[r, 0..63]
        const uint32_t qOff11 = b * 32U + 16U;  // col offset of T11^(b) inside tDiag[r, 0..63]

        // 4a. Transpose L10 (16x16 -> l10T) and extract+transpose T11 (from tDiag -> t11T) + pack T00 & T11 BF16!
        //     l10T[0..127] = rows 0..7 cols 0..15 transposed (col k is at l10T + k*8)
        //     l10T[128..255] = rows 8..15 cols 0..15 transposed (col k is at l10T + 128 + k*8)
        //     Wait: also gather T00^(b) [16, 16] contiguous into l00_0 (reusing kWorkHsTmp[0..1K]) for T00 BF16 & DIST_BLK!
        __ubuf__ float* t00Contig = l00_0;
        __ubuf__ float* t11Contig = l11_0;
        // Gather T00 & T11 from tDiag [16, 64] using DATA_BLOCK_COPY? Even faster: 4-row loads of tDiag + DataCopy!
        // Remember tDiag[r] has 64 floats = 8 blocks of 8 floats:
        //   b=0: T00 at +0 (16 floats), T11 at +16 (16 floats)
        //   b=1: T00 at +32 (16 floats), T11 at +48 (16 floats)
        // Use AscendC DataCopy (UB->UB) with blockCount=16, blockLen=2 (64B=16 floats), srcStride=6, dstStride=0!
        DataCopyParams gatherDiag{16U, 2U, 6U, 0U};
        DataCopy(UbT<float>(PrepUbMap::kWorkHsTmp, 256U),
                 UbT<float>(PrepUbMap::kP2TDiag + qOff00 * 4U, 16U * 64U), gatherDiag);
        DataCopy(UbT<float>(PrepUbMap::kWorkHsTmp + 1024U, 256U),
                 UbT<float>(PrepUbMap::kP2TDiag + qOff11 * 4U, 16U * 64U), gatherDiag);
        PipeBarrier<PIPE_V>();

        __VEC_SCOPE__ {
            MaskReg all = CreateMask<float, MaskPattern::ALL>();
            MaskReg bf16All = CreateMask<bfloat16_t, MaskPattern::ALL>();

            // Transpose L10 (2 halves of 8x16 -> 3 Interleaves each!)
            {
                RegTensor<float> r03, r47, cLo, cHi;
                DataCopy(r03, l10Src + 0U);
                DataCopy(r47, l10Src + 64U);
                KCP_V2_TRANSPOSE_8X16(cLo, cHi, r03, r47);
                DataCopy(l10T + 0U, cLo, all);
                DataCopy(l10T + 64U, cHi, all);

                DataCopy(r03, l10Src + 128U);
                DataCopy(r47, l10Src + 192U);
                KCP_V2_TRANSPOSE_8X16(cLo, cHi, r03, r47);
                DataCopy(l10T + 128U, cLo, all);
                DataCopy(l10T + 192U, cHi, all);
            }
            // Transpose T11 (2 halves of 8x16 -> 3 Interleaves each!)
            {
                RegTensor<float> r03, r47, cLo, cHi;
                DataCopy(r03, t11Contig + 0U);
                DataCopy(r47, t11Contig + 64U);
                KCP_V2_TRANSPOSE_8X16(cLo, cHi, r03, r47);
                DataCopy(t11T + 0U, cLo, all);
                DataCopy(t11T + 64U, cHi, all);

                DataCopy(r03, t11Contig + 128U);
                DataCopy(r47, t11Contig + 192U);
                KCP_V2_TRANSPOSE_8X16(cLo, cHi, r03, r47);
                DataCopy(t11T + 128U, cLo, all);
                DataCopy(t11T + 192U, cHi, all);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            // 4b. Z = L_10 @ T_00 (4 x 8x8 tiles: exact 32 + 16 = 48 full-width MulAdd!)
            {
                RegTensor<float> z00, z01, z10, z11;
                Duplicate(z00, 0.0f); Duplicate(z01, 0.0f);
                Duplicate(z10, 0.0f); Duplicate(z11, 0.0f);
                // k = 0..7: only jb=0 (cols 0..7 of T00) is nonzero (T00 is lower triangular!)
                for (uint16_t k = 0U; k < 8U; ++k) {
                    RegTensor<float> a0, a1, b0;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a0, l10T + k * 8U);
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a1, l10T + 128U + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b0, t00Contig + k * 16U);
                    AscendC::Reg::MulAddDst(z00, a0, b0, all);
                    AscendC::Reg::MulAddDst(z10, a1, b0, all);
                }
                // k = 8..15: both jb=0 and jb=1 are nonzero!
                for (uint16_t k = 8U; k < 16U; ++k) {
                    RegTensor<float> a0, a1, b0, b1;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a0, l10T + k * 8U);
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a1, l10T + 128U + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b0, t00Contig + k * 16U);
                    DataCopy<float, LoadDist::DIST_BLK>(b1, t00Contig + k * 16U + 8U);
                    AscendC::Reg::MulAddDst(z00, a0, b0, all);
                    AscendC::Reg::MulAddDst(z01, a0, b1, all);
                    AscendC::Reg::MulAddDst(z10, a1, b0, all);
                    AscendC::Reg::MulAddDst(z11, a1, b1, all);
                }
                DataCopy(zTiles + 0U,   z00, all);
                DataCopy(zTiles + 64U,  z01, all);
                DataCopy(zTiles + 128U, z10, all);
                DataCopy(zTiles + 192U, z11, all);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            // 4c. T_10 = T_11 @ Z (4 x 8x8 tiles: exact 16 + 32 = 48 full-width MulAdd!)
            {
                RegTensor<float> c00, c01, c10, c11;
                Duplicate(c00, 0.0f); Duplicate(c01, 0.0f);
                Duplicate(c10, 0.0f); Duplicate(c11, 0.0f);
                // k = 0..7: both ib=0 and ib=1 of T11 are nonzero (Z row k lives in zTiles[0/64] + k*8)
                for (uint16_t k = 0U; k < 8U; ++k) {
                    RegTensor<float> a0, a1, b0, b1;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a0, t11T + k * 8U);
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a1, t11T + 128U + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b0, zTiles + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b1, zTiles + 64U + k * 8U);
                    AscendC::Reg::MulAddDst(c00, a0, b0, all);
                    AscendC::Reg::MulAddDst(c01, a0, b1, all);
                    AscendC::Reg::MulAddDst(c10, a1, b0, all);
                    AscendC::Reg::MulAddDst(c11, a1, b1, all);
                }
                // k = 8..15: only ib=1 of T11 is nonzero (T11 is lower triangular!)
                for (uint16_t k = 8U; k < 16U; ++k) {
                    RegTensor<float> a1, b0, b1;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a1, t11T + 128U + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b0, zTiles + 128U + (k - 8U) * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b1, zTiles + 192U + (k - 8U) * 8U);
                    AscendC::Reg::MulAddDst(c10, a1, b0, all);
                    AscendC::Reg::MulAddDst(c11, a1, b1, all);
                }
                // Stitch 4 x 8x8 tiles into row-major [16, 16] FP32 at t10Row in 4 instructions!
                DataCopy<float, DataCopyMode::DATA_BLOCK_COPY>(t10Row + 0U,   c00, 2U, all);
                DataCopy<float, DataCopyMode::DATA_BLOCK_COPY>(t10Row + 8U,   c01, 2U, all);
                DataCopy<float, DataCopyMode::DATA_BLOCK_COPY>(t10Row + 128U, c10, 2U, all);
                DataCopy<float, DataCopyMode::DATA_BLOCK_COPY>(t10Row + 136U, c11, 2U, all);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            // 4d. Cast T_00, T_10, 0, T_11 -> [32, 32] BF16 NZ at tNzDst!
            //     Col 0 (0..511 BF16):   T_00 [0..255], T_10 [256..511]
            //     Col 1 (512..1023 BF16): 0   [512..767], T_11 [768..1023]
            RegTensor<uint16_t> zeroBf;
            Duplicate(zeroBf, static_cast<uint16_t>(0));
            DataCopy(reinterpret_cast<__ubuf__ uint16_t*>(tNzDst) + 512U, zeroBf, bf16All);
            DataCopy(reinterpret_cast<__ubuf__ uint16_t*>(tNzDst) + 640U, zeroBf, bf16All);
            for (uint16_t k = 0U; k < 4U; ++k) {
                RegTensor<float> f0, f1, f2;
                RegTensor<bfloat16_t> b0, b1, b2;
                DataCopy(f0, t00Contig + k * 64U);
                DataCopy(f1, t10Row    + k * 64U);
                DataCopy(f2, t11Contig + k * 64U);
                Cast<bfloat16_t, float, kF2bfZero>(b0, f0, all);
                Cast<bfloat16_t, float, kF2bfZero>(b1, f1, all);
                Cast<bfloat16_t, float, kF2bfZero>(b2, f2, all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + k * 64U),
                    reinterpret_cast<RegTensor<uint32_t>&>(b0), all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + 256U + k * 64U),
                    reinterpret_cast<RegTensor<uint32_t>&>(b1), all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + 768U + k * 64U),
                    reinterpret_cast<RegTensor<uint32_t>&>(b2), all);
            }
        }
        PipeBarrier<PIPE_V>();
    }
}

// Helper: Scale a [32, 128] BF16 compact NZ matrix in-place by a [128] FP32 column vector d!
__aicore__ inline __attribute__((always_inline)) void ScaleNz32x128InPlace(
    uint32_t nzUb, uint32_t dFp32Ub, uint32_t scratchUb)
{
    __ubuf__ float* dPtr = UbPtr<float>(dFp32Ub);
    __ubuf__ float* dtPtr = UbPtr<float>(scratchUb);
    __ubuf__ bfloat16_t* mat = UbPtr<bfloat16_t>(nzUb);
    __VEC_SCOPE__ {
        MaskReg fp32All = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16All = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> dEven, dOdd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dPtr);
        DataCopy(dtPtr, dEven, fp32All);
        DataCopy(dtPtr + 64U, dOdd, fp32All);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        for (uint16_t s = 0U; s < 8U; ++s) {
            RegTensor<float> scEven, scOdd;
            DataCopy<float, LoadDist::DIST_BLK>(scEven, dtPtr + s * 8U);
            DataCopy<float, LoadDist::DIST_BLK>(scOdd,  dtPtr + 64U + s * 8U);
            const uint32_t sBase = s * 32U * 16U;
            for (uint16_t blk = 0U; blk < 4U; ++blk) {
                RegTensor<bfloat16_t> x, lo, hi;
                RegTensor<float> ev, od;
                const uint32_t off = sBase + blk * 128U;
                DataCopy(x, mat + off);
                Cast<float, bfloat16_t, kBf2fZero>(ev, x, bf16All);
                Cast<float, bfloat16_t, kBf2fOne>(od, x, bf16All);
                Mul(ev, ev, scEven, fp32All);
                Mul(od, od, scOdd,  fp32All);
                Cast<bfloat16_t, float, kF2bfZero>(lo, ev, bf16All);
                Cast<bfloat16_t, float, kF2bfOne>(hi, od, bf16All);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16All);
                DataCopy(mat + off, lo, bf16All);
            }
        }
    }
}

// Post-kInvReady Asynchronous Writeback (V2.1 Key-Path Unload!):
//   - Mask A_qk (and flip sign on lane 1, patch exact diagonal for Key 6/8) -> GM Zone C-Fwd
//   - Lane 0: compute d_64 = d_0 * d_1 -> GM Zone H-AIV d_pack, and Kbar_0' = Kbar_0 * d_1 -> GM Zone H-Cube
//   - Lane 1: compute Qbar_1' = Qbar_1 * d_0 -> GM Zone C-Fwd
template <uint32_t KeyId, bool BypassColdZoneL2, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunAsyncPostInvWriteback(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t lane, uint32_t head, uint32_t seqLen, uint32_t basePair, uint32_t batchCount,
    uint32_t slot, uint32_t totalChunks, uint32_t diagSaveBaseUb, uint32_t repairedMask)
{
    using Traits = PrepKeyTraits<KeyId>;
    __ubuf__ uint16_t* causalMask = UbPtr<uint16_t>(PrepUbMap::kP2CausalMaskU16);

    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t pair = basePair + b;
        const bool validChunk = (pair * 2U + lane) < totalChunks;
        const bool mergePair  = (pair * 2U + 1U) < totalChunks;
        if (!validChunk) {
            continue;
        }
        const bool isRepaired = Traits::kGuard && ((repairedMask & (1U << (slot * 2U + b))) != 0U);
        const uint32_t rowB = pair * kPairRows + lane * kChunkRows;
        const uint32_t validRows = (rowB >= seqLen) ? 0U :
            ((seqLen - rowB < kChunkRows) ? (seqLen - rowB) : kChunkRows);

        // 1. Causal mask A_qk (+ 1-cycle bit-exact BF16 Xor sign flip on lane 1!)
        const uint32_t aqkUb = PrepUbMap::kAqkRecv + slot * PrepUbMap::kAqkSlotBytes + b * 2U * 1024U;
        // Dead kP2Work regions (0 overlap with kWorkHsTmp, kP2TNzOut, or b^1; drained by async MTE3_V(2)!):
        //   trainAqk[b]: kP2BcastL + b * 2048U ([167..171 KiB))
        //   trainAkk[b]: kP2TDiag  + b * 2048U ([175..179 KiB))
        const uint32_t aqkStageUb = PrepUbMap::kP2BcastL + b * 2048U;
        const uint32_t akkStageUb = PrepUbMap::kP2TDiag  + b * 2048U;
        if (!isRepaired) {
        __ubuf__ uint16_t* aqk = UbPtr<uint16_t>(aqkUb);
        __ubuf__ uint16_t* aqkNd = UbPtr<uint16_t>(aqkStageUb);
        __VEC_SCOPE__ {
            MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
            RegTensor<uint16_t> m0, m1, v0, v1, zero, signMask;
            Duplicate(zero, static_cast<uint16_t>(0));
            Duplicate(signMask, static_cast<uint16_t>(0x8000U));
            DataCopy(m0, causalMask);
            DataCopy(m1, causalMask + 128U);

            // Block (0,0) [0..255]: causal mask (+ sign flip on lane 1) + fused 256B ND pack!
            DataCopy(v0, aqk + 0U);
            DataCopy(v1, aqk + 128U);
            if (lane == 1U) {
                Xor(v0, v0, signMask, all16);
                Xor(v1, v1, signMask, all16);
            }
            And(v0, v0, m0, all16);
            And(v1, v1, m1, all16);
            DataCopy(aqk + 0U,   v0, all16);
            DataCopy(aqk + 128U, v1, all16);
            if constexpr (WriteTrainAux) {
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 0U,   v0,   2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 16U,  zero, 2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 256U, v1,   2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 272U, zero, 2U, all16);
            }

            // Block (1,0) [256..511]: strictly below diag (sign flip on lane 1 only) + fused 256B ND pack!
            if constexpr (WriteTrainAux) {
                DataCopy(v0, aqk + 256U);
                DataCopy(v1, aqk + 384U);
                if (lane == 1U) {
                    Xor(v0, v0, signMask, all16);
                    Xor(v1, v1, signMask, all16);
                    DataCopy(aqk + 256U, v0, all16);
                    DataCopy(aqk + 384U, v1, all16);
                }
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 512U, v0, 2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 768U, v1, 2U, all16);
            } else if (lane == 1U) {
                DataCopy(v0, aqk + 256U);
                DataCopy(v1, aqk + 384U);
                Xor(v0, v0, signMask, all16);
                Xor(v1, v1, signMask, all16);
                DataCopy(aqk + 256U, v0, all16);
                DataCopy(aqk + 384U, v1, all16);
            }

            // Block (0,1) [512..767]: strictly upper triangle -> 0
            DataCopy(aqk + 512U, zero, all16);
            DataCopy(aqk + 640U, zero, all16);

            // Block (1,1) [768..1023]: causal mask (+ sign flip on lane 1) + fused 256B ND pack!
            DataCopy(v0, aqk + 768U);
            DataCopy(v1, aqk + 896U);
            if (lane == 1U) {
                Xor(v0, v0, signMask, all16);
                Xor(v1, v1, signMask, all16);
            }
            And(v0, v0, m0, all16);
            And(v1, v1, m1, all16);
            DataCopy(aqk + 768U, v0, all16);
            DataCopy(aqk + 896U, v1, all16);
            if constexpr (WriteTrainAux) {
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 528U, v0, 2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 784U, v1, 2U, all16);
            }
        }
        (void)aqkNd;
        // Optional exact diagonal patch for Key 6/8/14/20 (mirrors into ndAqkU16 when WriteTrainAux!)
        if constexpr (Traits::kCaptureDiag) {
            SetFlag<HardEvent::V_S>(1);
            WaitFlag<HardEvent::V_S>(1);
            __ubuf__ uint32_t* diagU32  = UbPtr<uint32_t>(diagSaveBaseUb + b * 128U);
            __ubuf__ uint16_t* aqkU16   = UbPtr<uint16_t>(aqkUb);
            __ubuf__ uint16_t* ndAqkU16 = UbPtr<uint16_t>(aqkStageUb);
            for (uint32_t i = 0U; i < 16U; ++i) {
                const uint32_t u0 = diagU32[i];
                const uint32_t u1 = diagU32[16U + i];
                const uint16_t d0 = static_cast<uint16_t>((u0 + 0x7FFFU + ((u0 >> 16U) & 1U)) >> 16U);
                const uint16_t d1 = static_cast<uint16_t>((u1 + 0x7FFFU + ((u1 >> 16U) & 1U)) >> 16U);
                aqkU16[i * 16U + i]        = d0;
                aqkU16[768U + i * 16U + i] = d1;
                if constexpr (WriteTrainAux) {
                    if (args->trainAqk != 0ULL) {
                        ndAqkU16[i * 32U + i]               = d0;
                        ndAqkU16[(16U + i) * 32U + 16U + i] = d1;
                    }
                }
            }
            (void)ndAqkU16;
            SetFlag<HardEvent::S_MTE3>(1);
            WaitFlag<HardEvent::S_MTE3>(1);
        }

        } // end if (!isRepaired)
        // Full-width 256B NZ->ND pack for pure-FP32 trainAkk into dead kP2TDiag + b*2048U (0 narrow mask=16 VF!)
        if constexpr (WriteTrainAux) {
            if (validRows > 0U && args->trainAkk != 0ULL) {
                __ubuf__ uint16_t* akkNz = UbPtr<uint16_t>(PrepUbMap::kP2TNzOut + b * 2U * 1024U);
                __ubuf__ uint16_t* akkNd = UbPtr<uint16_t>(akkStageUb);
                __VEC_SCOPE__ {
                    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
                    for (uint16_t g = 0U; g < 4U; ++g) {
                        RegTensor<uint16_t> c0, c1;
                        DataCopy(c0, akkNz + g * 128U);
                        DataCopy(c1, akkNz + 512U + g * 128U);
                        DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(akkNd + g * 256U + 0U,  c0, 2U, all16);
                        DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(akkNd + g * 256U + 16U, c1, 2U, all16);
                    }
                }
            }
        }
        (void)akkStageUb;
        // Write A_qk -> Zone C-Fwd GM (+ optional RECOMPUTE trainAqk & trainAkk ND with CACHE_MODE_DISABLE)
        SetFlag<HardEvent::V_MTE3>(3);
        WaitFlag<HardEvent::V_MTE3>(3);
        const uint64_t pLin = cacheBasePair + b;
        if (!isRepaired) {
            GM_ADDR aqkAddr = ToGmAddr(args->zoneCFwdBase + pLin * kCFwdPairBytes +
                                       (lane == 0U ? kCFwdOffAqk0 : kCFwdOffAqk1));
            CopyUbCompactToGm<BypassColdZoneL2>(aqkAddr, aqkUb, kChunkRows * kChunkRows);
        }
        if constexpr (WriteTrainAux) {
            if (validRows > 0U) {
                const uint64_t hRow = static_cast<uint64_t>(head) * seqLen + rowB;
                if (!isRepaired && args->trainAqk != 0ULL) {
                    GlobalTensor<bfloat16_t> g;
                    g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainAqk) + hRow * kChunkRows);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    DataCopy(g, UbT<bfloat16_t>(aqkStageUb, kChunkRows * kChunkRows), validRows * kChunkRows);
                }
                if (args->trainAkk != 0ULL) {
                    GlobalTensor<bfloat16_t> g;
                    g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainAkk) + hRow * kChunkRows);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    DataCopy(g, UbT<bfloat16_t>(akkStageUb, kChunkRows * kChunkRows), validRows * kChunkRows);
                }
            }
        }

        // 2. Scale Kbar_0' = Kbar_0 * d_1 (lane 0) & d_64 = d_0 * d_1, OR Qbar_1' = Qbar_1 * d_0 (lane 1)
        if (mergePair) {
            const uint32_t savedKqUb = PrepUbMap::SavedKq(slot, b);
            const uint32_t dLocUb    = PrepUbMap::SavedDLocal(slot, b);
            const uint32_t dPeerUb   = PrepUbMap::kSavedDPeer + b * 512U;
            ScaleNz32x128InPlace(savedKqUb, dPeerUb, PrepUbMap::kWorkHsTmp);
            if (lane == 0U) {
                // d_64 = d_0 * d_1 -> store in dLocUb, then DMA to Zone H-AIV d_pack!
                __VEC_SCOPE__ {
                    MaskReg fp32All = CreateMask<float, MaskPattern::ALL>();
                    RegTensor<float> a0, a1, p0, p1;
                    DataCopy(a0, UbPtr<float>(dLocUb));
                    DataCopy(a1, UbPtr<float>(dLocUb) + 64U);
                    DataCopy(p0, UbPtr<float>(dPeerUb));
                    DataCopy(p1, UbPtr<float>(dPeerUb) + 64U);
                    Mul(a0, a0, p0, fp32All);
                    Mul(a1, a1, p1, fp32All);
                    DataCopy(UbPtr<float>(dLocUb), a0, fp32All);
                    DataCopy(UbPtr<float>(dLocUb) + 64U, a1, fp32All);
                }
            }
            SetFlag<HardEvent::V_MTE3>(4);
            WaitFlag<HardEvent::V_MTE3>(4);
            if (lane == 0U) {
                GlobalTensor<float> d64Gm;
                d64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->zoneHAivDBase + pLin * kHAivDPairBytes));
                DataCopy(d64Gm, UbT<float>(dLocUb, kDim), kDim);
                CopyUbCompactToGm<false>(ToGmAddr(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar0),
                                         savedKqUb, kChunkRows * kDim);
            } else {
                CopyUbCompactToGm<BypassColdZoneL2>(ToGmAddr(args->zoneCFwdBase + pLin * kCFwdPairBytes + kCFwdOffQbar1),
                                                    savedKqUb, kChunkRows * kDim);
            }
        }
    }
}

template <uint32_t KeyId, bool GateFp32, bool BetaFp32, bool SingleQuantFuse, bool BypassRawL2, bool BypassColdZoneL2, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunAivP0Batch(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t coreId, uint32_t lane, uint32_t head, uint32_t qkHead,
    uint32_t seqLen, uint32_t totalChunks, float alpha,
    uint32_t slot, uint32_t basePair, uint32_t batchCount,
    bool hasPrevP0, bool needSlotFree, bool waitPrevPost, bool alreadyPrefetched,
    uint32_t& repairedMask)
{
    using Traits = PrepKeyTraits<KeyId>;
    if constexpr (Traits::kGuard) {
        repairedMask &= ~(3U << (slot * 2U));
    }
    if (!alreadyPrefetched) {
        if (hasPrevP0) {
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        const uint32_t row0 = basePair * kPairRows + lane * kChunkRows;
        const uint32_t v0   = (row0 >= seqLen) ? 0U :
            ((seqLen - row0 < kChunkRows) ? (seqLen - row0) : kChunkRows);
        IssueChunkPrefetch<GateFp32, BetaFp32, BypassRawL2>(args, head, qkHead, row0, v0, 0U);
        SetFlag<HardEvent::MTE2_V>(0);
        if (batchCount == 2U) {
            const uint32_t row1 = (basePair + 1U) * kPairRows + lane * kChunkRows;
            const uint32_t v1   = (row1 >= seqLen) ? 0U :
                ((seqLen - row1 < kChunkRows) ? (seqLen - row1) : kChunkRows);
            IssueChunkPrefetch<GateFp32, BetaFp32, BypassRawL2>(args, head, qkHead, row1, v1, 1U);
            SetFlag<HardEvent::MTE2_V>(1);
        }
    }
    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t pair = basePair + b;
        const uint32_t rowB = pair * kPairRows + lane * kChunkRows;
        const uint32_t validRows = (rowB >= seqLen) ? 0U :
            ((seqLen - rowB < kChunkRows) ? (seqLen - rowB) : kChunkRows);
        const bool validChunk = (pair * 2U + lane) < totalChunks;
        const bool mergePair  = (pair * 2U + 1U) < totalChunks;

        if (b == 0U) {
            WaitFlag<HardEvent::MTE2_V>(0);
        } else {
            WaitFlag<HardEvent::MTE2_V>(1);
        }
        // Overlap Gate+4-Chain-Cumsum+Norm1 with Cube WU(k-2), Post(k-2) & prior P0 GM MTE3!
        // InvQUb/InvKUb are double-buffered by inBank for WriteTrainAux so b=1 Norm1 never races b=0 MTE3.
        const bool needRepair = RunP0GateNormTreeCumsum<KeyId, GateFp32, BetaFp32, WriteTrainAux>(
            b, validRows, alpha, args->lowerBound, args->queryScale, args->epsilon, args->mathMode,
            PrepUbMap::SavedBetaF32(slot, b), PrepUbMap::SavedDiag(slot, b));
        if (b == 0U) {
            if (waitPrevPost) {
                WaitFlag<HardEvent::MTE3_V>(2);
            }
            if (hasPrevP0) {
                WaitFlag<HardEvent::MTE3_V>(0);
            }
        } else {
            WaitFlag<HardEvent::MTE3_V>(0);
        }
        if constexpr (Traits::kGuard) {
            if (__builtin_expect(needRepair, 0)) {
                repairedMask |= (1U << (slot * 2U + b));
                RunP0RepairChunk<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux>(
                    args, cacheBasePair + b, coreId, lane, head, qkHead, rowB, validRows,
                    slot, b, b, mergePair, validChunk, PrepUbMap::SavedBetaF32(slot, b),
                    (b == 0U && needSlotFree), (b + 1U == batchCount));
            } else {
                RunP0BuildAndExportChunk<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux>(
                    args, cacheBasePair + b, coreId, lane, head, qkHead, rowB, validRows, pair, slot, b, b, mergePair, validChunk,
                    PrepUbMap::SavedBetaF32(slot, b), PrepUbMap::SavedDiag(slot, b),
                    (b == 0U && needSlotFree), (b + 1U == batchCount));
            }
        } else {
            (void)needRepair;
            RunP0BuildAndExportChunk<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux>(
                args, cacheBasePair + b, coreId, lane, head, qkHead, rowB, validRows, pair, slot, b, b, mergePair, validChunk,
                PrepUbMap::SavedBetaF32(slot, b), PrepUbMap::SavedDiag(slot, b),
                (b == 0U && needSlotFree), (b + 1U == batchCount));
        }
        SetFlag<HardEvent::MTE3_V>(0);
    }
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(0);
}

template <uint32_t KeyId, bool GateFp32, bool BetaFp32, bool SingleQuantFuse, bool BypassRawL2, bool BypassColdZoneL2, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunAivP2PostBatch(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t coreId, uint32_t lane, uint32_t pHead, uint32_t nextHead, uint32_t nextQkHead,
    uint32_t seqLen, uint32_t totalChunks,
    uint32_t slot, uint32_t basePair, uint32_t batchCount, bool waitPrevPost,
    bool prefetchNext, uint32_t nextBasePair, uint32_t nextBatchCount,
    uint32_t repairedMask)
{
    using Traits = PrepKeyTraits<KeyId>;
    using L1M = PrepL1Map<SingleQuantFuse>;
    if (waitPrevPost) {
        WaitFlag<HardEvent::MTE3_V>(2);
    }
    WaitCubeV(PrepFlags::ScoresReady(slot));

    // Order MTE2(dPeer) strictly AFTER WaitCubeV(ScoresReady) (and prior Post V!)
    SetFlag<HardEvent::V_MTE2>(3);
    WaitFlag<HardEvent::V_MTE2>(3);
    {
        const uint32_t peerLane = 1U - lane;
        for (uint32_t b = 0U; b < batchCount; ++b) {
            if ((basePair + b) * 2U + 1U < totalChunks) {
                GlobalTensor<float> dPeerGm;
                dPeerGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                    DecayExchangeAddr(args->scratchBase, coreId, slot, b, peerLane)));
                DataCopy(UbT<float>(PrepUbMap::kSavedDPeer + b * 512U, kDim), dPeerGm, kDim);
            }
        }
        SetFlag<HardEvent::MTE2_V>(2);
    }

    // Background HBM prefetch of next batch (k+1) overlapped 100% with P2(k-1) + Post(k-1)!
    // WaitFlag<V_MTE2/MTE3_MTE2> stalls ONLY PIPE_MTE2 (0 stall on PIPE_V!).
    if (prefetchNext) {
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        const uint32_t row0 = nextBasePair * kPairRows + lane * kChunkRows;
        const uint32_t v0   = (row0 >= seqLen) ? 0U :
            ((seqLen - row0 < kChunkRows) ? (seqLen - row0) : kChunkRows);
        IssueChunkPrefetch<GateFp32, BetaFp32, BypassRawL2>(args, nextHead, nextQkHead, row0, v0, 0U);
        SetFlag<HardEvent::MTE2_V>(0);
        if (nextBatchCount == 2U) {
            const uint32_t row1 = (nextBasePair + 1U) * kPairRows + lane * kChunkRows;
            const uint32_t v1   = (row1 >= seqLen) ? 0U :
                ((seqLen - row1 < kChunkRows) ? (seqLen - row1) : kChunkRows);
            IssueChunkPrefetch<GateFp32, BetaFp32, BypassRawL2>(args, nextHead, nextQkHead, row1, v1, 1U);
            SetFlag<HardEvent::MTE2_V>(1);
        }
    }

    if constexpr (Traits::kGuard) {
        if (__builtin_expect((repairedMask & (3U << (slot * 2U))) != 0U, 0)) {
            for (uint32_t b = 0U; b < batchCount; ++b) {
                if ((repairedMask & (1U << (slot * 2U + b))) != 0U && args->repairBase != 0ULL) {
                    const uint32_t dstOff = PrepUbMap::kAkkRecv + slot * PrepUbMap::kAkkSlotBytes + b * 4U * 1024U;
                    GlobalTensor<float> repGm;
                    repGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(RepairAkkAddr(args->repairBase, coreId, lane, slot, b)));
                    DataCopy(UbT<float>(dstOff, kChunkRows * kChunkRows), repGm, kChunkRows * kChunkRows);
                }
            }
            SetFlag<HardEvent::MTE2_V>(3);
            WaitFlag<HardEvent::MTE2_V>(3);
        }
    }

    // Pure AIV FP32 triangular inversion across all 23 keys (matches ATK/FLA/IEEE FP32 reference).
    RunP2BatchInverse(slot, batchCount, PrepUbMap::SavedBetaF32(slot, 0U));

    SetFlag<HardEvent::V_MTE3>(5);
    WaitFlag<HardEvent::V_MTE3>(5);
    for (uint32_t b = 0U; b < batchCount; ++b) {
        CopyUbCompactToL1(L1M::TMat(slot, b, lane),
                          PrepUbMap::kP2TNzOut + b * 2U * 1024U, kChunkRows * kChunkRows);
    }
    SignalCubeMte3(PrepFlags::InvReady(slot));

    WaitFlag<HardEvent::MTE2_V>(2);

    if (lane == 1U) {
        for (uint32_t b = 0U; b < batchCount; ++b) {
            if ((basePair + b) * 2U + 1U < totalChunks) {
                const uint32_t kb1Ub = PrepUbMap::SavedKb1(slot, b);
                ScaleNz32x128InPlace(kb1Ub, PrepUbMap::kSavedDPeer + b * 512U, PrepUbMap::kWorkHsTmp);
                SetFlag<HardEvent::V_MTE3>(6);
                WaitFlag<HardEvent::V_MTE3>(6);
                CopyUbCompactToL1(L1M::Rhs(slot, b, 1U), kb1Ub, kChunkRows * kDim);
            }
        }
    } else {
        // Order MTE2(dPeer) -> V -> MTE3 before SignalCubeMte3(Kb1Ready), eliminating DecayExchange GM WAR!
        SetFlag<HardEvent::V_MTE3>(6);
        WaitFlag<HardEvent::V_MTE3>(6);
    }

    SignalCubeMte3(PrepFlags::Kb1Ready(slot));

    RunAsyncPostInvWriteback<KeyId, BypassColdZoneL2, WriteTrainAux>(
        args, cacheBasePair, lane, pHead, seqLen, basePair, batchCount, slot, totalChunks,
        PrepUbMap::SavedDiag(slot, 0U), repairedMask);
    SetFlag<HardEvent::MTE3_V>(2);
}

} // namespace DetailVec

#endif // __DAV_C310_VEC__

} // namespace KcpV2
