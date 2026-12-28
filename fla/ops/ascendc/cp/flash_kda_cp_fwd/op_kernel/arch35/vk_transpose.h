// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include <cstdint>
#include "kernel_operator.h"

#if defined(__DAV_C310_VEC__)
namespace KcpShmem::Arch35 {

// Vectorized [64, 128] -> [128, 64] FP32 ND transpose (32 KiB -> 32 KiB) via Arch35 MicroAPI::Gather.
__aicore__ inline void TransposeHalfStateNdFp32(__ubuf__ float* dst, __ubuf__ float* src)
{
    using namespace AscendC::MicroAPI;
    __VEC_SCOPE__ {
        MaskReg all32 = CreateMask<uint32_t, MaskPattern::ALL>();
        RegTensor<int32_t> seq;
        RegTensor<uint32_t> idx;
        RegTensor<float> vals;
        Arange(seq, static_cast<int32_t>(0));
        ShiftLefts(idx, reinterpret_cast<RegTensor<uint32_t>&>(seq), static_cast<int16_t>(7), all32);
        for (uint16_t v = 0; v < 128U; ++v) {
            Gather(vals, src, idx, all32);
            DataCopy(dst + static_cast<uint32_t>(v) * 64U, vals, all32);
            Adds(idx, idx, 1U, all32);
        }
    }
}

// Inverse layout for one AIV. MTE2 has packed its 64 K columns from all
// 128 V rows. Each gather emits one half of a contiguous [64,128] KV row.
__aicore__ inline __attribute__((always_inline)) void LoadVkHalfStateNdFp32(
    __ubuf__ float* dst, __ubuf__ float* src)
{
    using namespace AscendC::MicroAPI;
    __VEC_SCOPE__ {
        MaskReg all32 = CreateMask<uint32_t, MaskPattern::ALL>();
        RegTensor<int32_t> seq;
        RegTensor<uint32_t> idx;
        RegTensor<float> lo, hi;
        Arange(seq, static_cast<int32_t>(0));
        ShiftLefts(idx, reinterpret_cast<RegTensor<uint32_t>&>(seq), static_cast<int16_t>(6), all32);
        for (uint16_t k = 0; k < 64U; ++k) {
            Gather(lo, src, idx, all32);
            Gather(hi, src + 64U * 64U, idx, all32);
            DataCopy(dst + static_cast<uint32_t>(k) * 128U, lo, all32);
            DataCopy(dst + static_cast<uint32_t>(k) * 128U + 64U, hi, all32);
            Adds(idx, idx, 1U, all32);
        }
    }
}

// Vectorized 4-row strip [64, 128] -> [4, 64] FP32 ND transpose (1 KiB scratch fallback).
__aicore__ inline void TransposeHalfStateNdFp32Rows4(__ubuf__ float* dst, __ubuf__ float* src, uint32_t vStart)
{
    using namespace AscendC::MicroAPI;
    __VEC_SCOPE__ {
        MaskReg all32 = CreateMask<uint32_t, MaskPattern::ALL>();
        RegTensor<int32_t> seq;
        RegTensor<uint32_t> idx;
        RegTensor<float> vals;
        Arange(seq, static_cast<int32_t>(0));
        ShiftLefts(idx, reinterpret_cast<RegTensor<uint32_t>&>(seq), static_cast<int16_t>(7), all32);
        Adds(idx, idx, vStart, all32);
        for (uint16_t dv = 0; dv < 4U; ++dv) {
            Gather(vals, src, idx, all32);
            DataCopy(dst + static_cast<uint32_t>(dv) * 64U, vals, all32);
            Adds(idx, idx, 1U, all32);
        }
    }
}

// Vectorized [64, 128] -> [128, 64] BF16 ND transpose (16 KiB -> 16 KiB) preserving raw uint16 bits.
__aicore__ inline void TransposeHalfStateNdBf16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src)
{
    using namespace AscendC::MicroAPI;
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        RegTensor<int16_t> seq;
        RegTensor<uint16_t> key, vh, mask63, idx, vals;
        Arange(seq, static_cast<int16_t>(0));
        Duplicate(mask63, static_cast<uint16_t>(63), all16);
        And(key, reinterpret_cast<RegTensor<uint16_t>&>(seq), mask63, all16);
        ShiftRights(vh, reinterpret_cast<RegTensor<uint16_t>&>(seq), static_cast<int16_t>(6), all16);
        ShiftLefts(key, key, static_cast<int16_t>(7), all16);
        Add(idx, key, vh, all16);
        for (uint16_t v = 0; v < 128U; v += 2U) {
            Gather(vals, src, idx, all16);
            DataCopy(dst + static_cast<uint32_t>(v) * 64U, vals, all16);
            Adds(idx, idx, static_cast<uint16_t>(2), all16);
        }
    }
}

// Vectorized [8 V-stripes][64 K-rows][16 V-cols] BF16 NZ16 -> [128 V-rows, 64 K-cols] BF16 ND.
// Pure-register 16x16 vintlv butterfly + DATA_BLOCK_COPY: zero Gather, zero UB bank conflict.
__aicore__ inline void TransposeHalfStateNz16ToNdBf16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src)
{
    using namespace AscendC::MicroAPI;
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t vt = 0U; vt < 8U; ++vt) {
            __ubuf__ uint16_t* stripeBase = src + static_cast<uint32_t>(vt) * (64U * 16U);
            __ubuf__ uint16_t* dstStripe = dst + static_cast<uint32_t>(vt) * (16U * 64U);
            for (uint16_t kt = 0U; kt < 4U; ++kt) {
                RegTensor<uint16_t> r0, r1, u0, u1, w0, w1, x0, x1, cLo, cHi;
                __ubuf__ uint16_t* tileSrc = stripeBase + static_cast<uint32_t>(kt) * (16U * 16U);
                DataCopy(r0, tileSrc);
                DataCopy(r1, tileSrc + 128U);
                Interleave(u0, u1, r0, r1);
                Interleave(w0, w1, u0, u1);
                Interleave(x0, x1, w0, w1);
                Interleave(cLo, cHi, x0, x1);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    dstStripe + static_cast<uint32_t>(kt) * 16U, cLo, 4U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    dstStripe + 8U * 64U + static_cast<uint32_t>(kt) * 16U, cHi, 4U, all16);
            }
        }
    }
}

// Vectorized 8-row strip of BF16 NZ16 [8 stripes][64 keys][16 values] -> [8, 64] (1 KiB scratch).
// Pure-register 16x16 vintlv butterfly + DATA_BLOCK_COPY: zero Gather, zero UB bank conflict.
__aicore__ inline void TransposeHalfStateNz16Bf16Rows8(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint32_t vStart)
{
    using namespace AscendC::MicroAPI;
    const uint32_t stripe = vStart >> 4U;
    const bool hiHalf = (vStart & 8U) != 0U;
    __ubuf__ uint16_t* stripeBase = src + stripe * (64U * 16U);
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t kt = 0U; kt < 4U; ++kt) {
            RegTensor<uint16_t> r0, r1, u0, u1, w0, w1, x0, x1, cLo, cHi;
            __ubuf__ uint16_t* tileSrc = stripeBase + static_cast<uint32_t>(kt) * (16U * 16U);
            DataCopy(r0, tileSrc);
            DataCopy(r1, tileSrc + 128U);
            Interleave(u0, u1, r0, r1);
            Interleave(w0, w1, u0, u1);
            Interleave(x0, x1, w0, w1);
            Interleave(cLo, cHi, x0, x1);
            if (hiHalf) {
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    dst + static_cast<uint32_t>(kt) * 16U, cHi, 4U, all16);
            } else {
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    dst + static_cast<uint32_t>(kt) * 16U, cLo, 4U, all16);
            }
        }
    }
}

}  // namespace KcpShmem::Arch35
#endif
