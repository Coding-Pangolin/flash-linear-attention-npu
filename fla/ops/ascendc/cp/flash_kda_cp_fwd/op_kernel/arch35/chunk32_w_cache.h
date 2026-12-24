// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "summary_offset.h"
#include "window_forward.h"

namespace KcpWCache {
using namespace AscendC;
using namespace KcpShmem::Arch35;
#if defined(__DAV_C310_VEC__)
using namespace AscendC::MicroAPI;
#endif

struct Buffers {
    GM_ADDR w;
    GM_ADDR akk;
    GM_ADDR kHat;
    GM_ADDR gk;
    GM_ADDR betaEff;
};

// The earlier chunk32 stages are drained before these L1 tiles are reused.
constexpr uint32_t kOperandOffset = 0;
constexpr uint32_t kInverseOffset = chunk_size * key_dim * sizeof(bfloat16_t);
constexpr uint16_t kReady = 2; // AIV -> AIC
constexpr uint16_t kFree = 8;  // AIC -> AIV

#if defined(__DAV_C310_CUBE__)
__aicore__ inline void WaitForVectors()
{
    CrossCoreWaitFlag<4, PIPE_MTE2>(kReady);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kReady + 16);
}

__aicore__ inline void ReleaseVectors()
{
    CrossCoreSetFlag<4, PIPE_FIX>(kFree);
    CrossCoreSetFlag<4, PIPE_FIX>(kFree + 16);
}

__aicore__ inline void Run(const Buffers& cache, uint64_t firstToken, uint32_t length)
{
    if (!cache.w) {
        return;
    }
    const auto rhs = L1b<bfloat16_t>(kOperandOffset);
    const auto inverse = L1b<bfloat16_t>(kInverseOffset);
    const auto a = L0a<bfloat16_t>(0);
    const auto b = L0b<bfloat16_t>(0);
    const auto c = L0c<float>(0);
    GlobalTensor<bfloat16_t> akk, w;
    akk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache.akk) + firstToken * chunk_size);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache.w) + firstToken * key_dim);
    w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

    WaitForVectors();
    PipeBarrier<PIPE_ALL>();
    ReleaseVectors();
    for (uint32_t row = 0; row < length; row += chunk_size) {
        const auto remaining = length - row;
        const auto valid = static_cast<uint16_t>(remaining < chunk_size ? remaining : chunk_size);
        WaitForVectors();
        DataCopy(inverse, akk[static_cast<uint64_t>(row) * chunk_size],
                 Nd2NzParams{1, valid, chunk_size, 0, chunk_size, chunk_size, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadData(a, inverse, LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
        LoadData(b, rhs, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadParams matmul{chunk_size, key_dim, chunk_size, 0, false, true};
        matmul.disableGemv = true;
        Mmad(c, a, b, matmul);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        auto fix = FixpipeParamsV220(key_dim, valid, chunk_size, key_dim, false);
        fix.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(w[static_cast<uint64_t>(row) * key_dim], c, fix);
        PipeBarrier<PIPE_ALL>();
        ReleaseVectors();
    }
}
#else
__aicore__ inline void FormOperand(const LocalTensor<bfloat16_t>& key, const LocalTensor<float>& gate,
                                  const LocalTensor<float>& beta, const LocalTensor<bfloat16_t>& operand,
                                  uint16_t valid)
{
    auto* k = reinterpret_cast<__ubuf__ bfloat16_t*>(key.GetPhyAddr());
    auto* g = reinterpret_cast<__ubuf__ float*>(gate.GetPhyAddr());
    auto* betaEff = reinterpret_cast<__ubuf__ float*>(beta.GetPhyAddr());
    auto* rhs = reinterpret_cast<__ubuf__ bfloat16_t*>(operand.GetPhyAddr());
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < chunk_half_rows; ++row) {
            RegTensor<bfloat16_t> packed;
            if (row < valid) {
                RegTensor<float> kEven, kOdd, gEven, gOdd, betaRow;
                DataCopy(packed, k + row * key_dim);
                Cast<float, bfloat16_t, bf2fZero>(kEven, packed, mask);
                Cast<float, bfloat16_t, bf2fOne>(kOdd, packed, mask);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(gEven, gOdd, g + row * key_dim);
                DataCopy<float, LoadDist::DIST_BRC_B32>(betaRow, betaEff + row);
                Exp(gEven, gEven, mask);
                Exp(gOdd, gOdd, mask);
                Mul(kEven, kEven, gEven, mask);
                Mul(kOdd, kOdd, gOdd, mask);
                Mul(kEven, kEven, betaRow, mask);
                Mul(kOdd, kOdd, betaRow, mask);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t>&)kEven, kEven, mask);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t>&)kOdd, kOdd, mask);
                Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)kEven, (RegTensor<uint16_t>&)kOdd, mask);
            } else {
                Duplicate((RegTensor<uint16_t>&)packed, static_cast<uint16_t>(0));
            }
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                rhs + row * fractal_len, packed, chunk_half_rows, mask);
        }
    }
}

// GVA follower heads do not own cache.kHat; normalize raw k locally to avoid cross-core races.
__aicore__ inline void NormalizeKeys(const LocalTensor<bfloat16_t>& key, const LocalTensor<float>& invBuf,
                                     uint16_t valid, float eps)
{
    auto* rows = reinterpret_cast<__ubuf__ bfloat16_t*>(key.GetPhyAddr());
    auto* inv = reinterpret_cast<__ubuf__ float*>(invBuf.GetPhyAddr());
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
        UnalignReg store;
        __ubuf__ float* cursor = inv;
        for (uint16_t i = 0; i < chunk_half_rows; ++i) {
            RegTensor<bfloat16_t> row;
            RegTensor<float> e, o;
            if (i < valid) {
                DataCopy(row, rows + i * key_dim);
                Cast<float, bfloat16_t, bf2fZero>(e, row, all);
                Cast<float, bfloat16_t, bf2fOne>(o, row, all);
                Mul(e, e, e, all);
                AscendC::Reg::MulAddDst(e, o, o, all);
                ReduceSum(e, e, all);
            } else {
                Duplicate(e, 0.f);
            }
            DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(cursor, e, store, 1);
        }
        vstas(store, cursor, 0, POST_UPDATE);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<float> x, one;
        Duplicate(one, 1.f);
        DataCopy(x, inv);
        uint32_t count = chunk_half_rows;
        auto mask = UpdateMask<float>(count);
        Select(x, x, one, mask);
        Adds(x, x, eps, all);
        Sqrt(x, x, all);
        Div(x, one, x, all);
        DataCopy(inv, x, all);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < chunk_half_rows; ++i) {
            if (i < valid) {
                RegTensor<bfloat16_t> row, lo, hi;
                RegTensor<float> ke, ko, rstd;
                DataCopy(row, rows + i * key_dim);
                Cast<float, bfloat16_t, bf2fZero>(ke, row, all);
                Cast<float, bfloat16_t, bf2fOne>(ko, row, all);
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstd, inv + i);
                Mul(ke, ke, rstd, all);
                Mul(ko, ko, rstd, all);
                Cast<bfloat16_t, float, f2bfZero>(lo, ke, all);
                Cast<bfloat16_t, float, f2bfOne>(hi, ko, all);
                Or((RegTensor<uint16_t>&)row, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
                DataCopy(rows + i * key_dim, row, all);
            }
        }
    }
}

// BindTaskVarlenSlice already includes head, packed segment and optional TailSplit start.
// Only the chunk and half-chunk lane offsets remain in row.
template<uint32_t Cols, typename Elem, typename Window>
__aicore__ inline void LoadRaw(Window& window, const LocalTensor<Elem>& dst, const GlobalTensor<Elem>& src,
                               uint32_t index, uint32_t row, uint16_t valid)
{
    if (window.inputStrides != nullptr) {
        window.template LoadViewRows<Cols>(dst, src, index, row, valid);
    } else {
        DataCopyPad(dst, src[KcpShmem::SummaryRowOffset(row, Cols)],
                    DataCopyExtParams{1, static_cast<uint32_t>(valid * Cols * sizeof(Elem)), 0, 0, 0},
                    DataCopyPadExtParams<Elem>{false, 0, 0, 0});
    }
}

template<typename Window>
__aicore__ inline void Run(const Buffers& cache, uint64_t firstToken, uint32_t length,
                          uint32_t lane, Window& window)
{
    if (!cache.w) {
        return;
    }
    constexpr uint32_t halfElements = chunk_half_rows * key_dim;
    const auto gate = Ub(0).ReinterpretCast<float>();
    const auto key = Ub(halfElements * sizeof(float)).ReinterpretCast<bfloat16_t>();
    const auto beta = Ub(halfElements * (sizeof(float) + sizeof(bfloat16_t))).ReinterpretCast<float>();
    const auto operand = Ub(16 * 1024).ReinterpretCast<bfloat16_t>();
    const auto rhs = L1b(kOperandOffset + lane * chunk_half_rows * fractal_len * sizeof(bfloat16_t))
                         .ReinterpretCast<bfloat16_t>();
    const bool norm = window.Normalize();
    const bool sigmoid = window.ActivateBeta();
    GlobalTensor<float> gk, betaEff;
    GlobalTensor<bfloat16_t> kHat;
    gk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cache.gk) + firstToken * key_dim);
    const bool readKHat = norm && window.prepare_cache_.kHat != nullptr;
    const bool recomputeKHat = norm && !readKHat && cache.kHat != nullptr;
    if (readKHat) {
        kHat.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(window.prepare_cache_.kHat));
    }
    if (sigmoid) {
        if (cache.betaEff) {
            betaEff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cache.betaEff) + firstToken);
        }
    }
    constexpr uint32_t rawOffset = 13 * 1024;
    constexpr uint32_t invOffset = 14 * 1024;
    static_assert(halfElements * 6 + chunk_half_rows * sizeof(float) <= rawOffset);
    static_assert(rawOffset + chunk_half_rows * sizeof(bfloat16_t) <= invOffset);
    static_assert(invOffset + 64 * sizeof(float) <= 16 * 1024);
    const auto rawBeta = Ub(rawOffset).ReinterpretCast<bfloat16_t>();
    const auto invBuf = Ub(invOffset).ReinterpretCast<float>();
    const bool available = (!norm || cache.kHat) && (!sigmoid || cache.betaEff);

    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<4, PIPE_MTE3>(kReady);
    for (uint32_t chunk = 0; chunk < length; chunk += chunk_size) {
        const uint32_t row = chunk + lane * chunk_half_rows;
        const uint32_t remaining = row < length ? length - row : 0;
        const auto valid = static_cast<uint16_t>(remaining < chunk_half_rows ? remaining : chunk_half_rows);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kFree);
        if (available && valid != 0) {
            DataCopy(gate, gk[static_cast<uint64_t>(row) * key_dim], valid * key_dim);
            if (readKHat) {
                DataCopy(key, kHat[static_cast<uint64_t>(row) * key_dim], valid * key_dim);
            } else {
                LoadRaw<key_dim>(window, key, window.k_gm, 1, row, valid);
            }
            if (sigmoid) {
                DataCopyPad(beta, betaEff[row], DataCopyExtParams{1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            } else if (window.gate_flags & 2U) {
                LoadRaw<1>(window, beta, window.b32_gm, 4, row, valid);
            } else {
                LoadRaw<1>(window, rawBeta, window.b_gm, 4, row, valid);
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (available && valid != 0 && recomputeKHat) {
            NormalizeKeys(key, invBuf, valid, window.epsilon);
            PipeBarrier<PIPE_V>();
        }
        if (!sigmoid) {
            if (available && valid && !(window.gate_flags & 2U)) {
                AscendC::Cast(beta, rawBeta, RoundMode::CAST_NONE, valid);
                PipeBarrier<PIPE_V>();
            }
        }
        FormOperand(key, gate, beta, operand, available ? valid : 0);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(rhs, operand, DataCopyParams{key_dim / fractal_len, chunk_half_rows, 0, chunk_half_rows});
        CrossCoreSetFlag<4, PIPE_MTE3>(kReady);
    }
    CrossCoreWaitFlag<4, PIPE_MTE2>(kFree);
    PipeBarrier<PIPE_ALL>();
}
#endif
} // namespace KcpWCache
#endif
