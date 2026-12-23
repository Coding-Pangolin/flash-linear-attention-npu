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

// Vectorized 8-row strip of BF16 NZ16 [8 stripes][64 keys][16 values] -> [8, 64] (1 KiB scratch).
// Caller guarantees vStart is a multiple of 8 in [0, 120], so all 8 rows lie in one 16-col stripe.
__aicore__ inline void TransposeHalfStateNz16Bf16Rows8(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint32_t vStart)
{
    using namespace AscendC::MicroAPI;
    const uint32_t stripe = vStart >> 4U;
    const uint16_t vInStripe = static_cast<uint16_t>(vStart & 15U);
    __ubuf__ uint16_t* base = src + stripe * (64U * 16U);
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        RegTensor<int16_t> seq;
        RegTensor<uint16_t> key, vh, mask63, idx, vals;
        Arange(seq, static_cast<int16_t>(0));
        Duplicate(mask63, static_cast<uint16_t>(63), all16);
        And(key, reinterpret_cast<RegTensor<uint16_t>&>(seq), mask63, all16);
        ShiftRights(vh, reinterpret_cast<RegTensor<uint16_t>&>(seq), static_cast<int16_t>(6), all16);
        ShiftLefts(key, key, static_cast<int16_t>(4), all16);
        Add(idx, key, vh, all16);
        if (vInStripe != 0U) {
            Adds(idx, idx, vInStripe, all16);
        }
        for (uint16_t dv = 0; dv < 8U; dv += 2U) {
            Gather(vals, base, idx, all16);
            DataCopy(dst + static_cast<uint32_t>(dv) * 64U, vals, all16);
            Adds(idx, idx, static_cast<uint16_t>(2), all16);
        }
    }
}

}  // namespace KcpShmem::Arch35
#endif
