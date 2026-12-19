// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "kernel_operator.h"

#if defined(__DAV_C310_VEC__)
namespace KcpShmem {
using namespace AscendC;

template<bool BypassL2 = false>
__aicore__ inline void MovePrefixRows(GM_ADDR destination, GM_ADDR source, uint32_t lane,
                                      uint32_t dstCols, uint32_t srcCols, GM_ADDR add = nullptr)
{
    constexpr uint32_t width = 128;
    constexpr uint32_t rowsPerLane = width / 2;
#if defined(__DAV_C310_VEC__)
    // A5 has 256 KiB UB: copy/add all 64 rows (32 KiB) in a single burst for both 128- and 256-col layouts.
    if ((srcCols == width || srcCols == 2U * width) && (dstCols == width || dstCols == 2U * width)) {
        constexpr uint32_t laneElems = rowsPerLane * width;
        constexpr uint16_t blocks = width * sizeof(float) / 32;
        const uint16_t srcGap = static_cast<uint16_t>((srcCols / width - 1U) * blocks);
        const uint16_t dstGap = static_cast<uint16_t>((dstCols / width - 1U) * blocks);
        const DataCopyParams loadSrc{static_cast<uint16_t>(rowsPerLane), blocks, srcGap, 0};
        const DataCopyParams storeDst{static_cast<uint16_t>(rowsPerLane), blocks, 0, dstGap};
        LocalTensor<float> tile(TPosition::VECCALC, 0, 2 * laneElems);
        GlobalTensor<float> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(source));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(destination));
        if constexpr (BypassL2) {
            src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        DataCopy(tile, src[lane * rowsPerLane * srcCols], loadSrc);
        if (add != nullptr) {
            GlobalTensor<float> residual;
            residual.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(add));
            if constexpr (BypassL2) {
                residual.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            const DataCopyParams loadAdd{static_cast<uint16_t>(rowsPerLane), blocks, blocks, 0};
            DataCopy(tile[laneElems], residual[lane * rowsPerLane * 2 * width], loadAdd);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Add(tile, tile, tile[laneElems], laneElems);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
        } else {
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
        }
        DataCopy(dst[lane * rowsPerLane * dstCols], tile, storeDst);
        PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    constexpr uint16_t tileRows = 16;
    constexpr uint32_t tileElements = tileRows * width;
    constexpr uint16_t blocks = width * sizeof(float) / 32;
    const DataCopyParams load{tileRows, blocks, static_cast<uint16_t>((srcCols / width - 1) * blocks), 0};
    const DataCopyParams store{tileRows, blocks, 0, static_cast<uint16_t>((dstCols / width - 1) * blocks)};
    const DataCopyParams loadAdd{tileRows, blocks, blocks, 0};
    LocalTensor<float> tile(TPosition::VECCALC, 0, 2 * tileElements);
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(source));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(destination));
    if constexpr (BypassL2) {
        src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    for (uint32_t row = lane * rowsPerLane; row < (lane + 1) * rowsPerLane; row += tileRows) {
        DataCopy(tile, src[row * srcCols], load);
        if (add != nullptr) {
            GlobalTensor<float> residual;
            residual.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(add));
            if constexpr (BypassL2) {
                residual.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopy(tile[tileElements], residual[row * 2 * width], loadAdd);
            PipeBarrier<PIPE_ALL>();
            Add(tile, tile, tile[tileElements], tileElements);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[row * dstCols], tile, store);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void MovePrefixRowsHint(
    GM_ADDR destination, GM_ADDR source, uint32_t lane,
    uint32_t dstCols, uint32_t srcCols, bool bypassSrc, bool bypassDst)
{
#if defined(__DAV_C310_VEC__)
    constexpr uint32_t width = 128;
    constexpr uint32_t rowsPerLane = width / 2;
    constexpr uint32_t laneElems = rowsPerLane * width;
    constexpr uint16_t blocks = width * sizeof(float) / 32;
    const uint16_t srcGap = static_cast<uint16_t>((srcCols / width - 1U) * blocks);
    const uint16_t dstGap = static_cast<uint16_t>((dstCols / width - 1U) * blocks);
    const DataCopyParams loadSrc{static_cast<uint16_t>(rowsPerLane), blocks, srcGap, 0};
    const DataCopyParams storeDst{static_cast<uint16_t>(rowsPerLane), blocks, 0, dstGap};
    LocalTensor<float> tile(TPosition::VECCALC, 0, laneElems);
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(source));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(destination));
    if (bypassSrc) {
        src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    if (bypassDst) {
        dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopy(tile, src[lane * rowsPerLane * srcCols], loadSrc);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopy(dst[lane * rowsPerLane * dstCols], tile, storeDst);
    PipeBarrier<PIPE_ALL>();
#else
    (void)destination; (void)source; (void)lane; (void)dstCols; (void)srcCols;
    (void)bypassSrc; (void)bypassDst;
#endif
}

} // namespace KcpShmem
#endif
