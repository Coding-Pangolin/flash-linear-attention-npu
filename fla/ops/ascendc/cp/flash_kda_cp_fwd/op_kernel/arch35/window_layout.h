// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include <cstdint>

namespace KcpShmem::Arch35 {

// Byte offsets shared by vector initialization and the CacheOnly bounds checks.
template<bool CacheOnly, uint32_t Rows, uint32_t KeyDim, uint32_t ValueDim, uint32_t ElementBytes>
struct WindowUbLayout {
    static constexpr uint32_t qkgBytes = Rows * KeyDim * ElementBytes;
    static constexpr uint32_t vBytes = Rows / 2 * ValueDim * ElementBytes;
    static constexpr uint32_t betaBytes = 256;
    static constexpr uint32_t tmpBytes = 5 * 512;
    static constexpr uint32_t tableOffset = 3 * 512;
    static constexpr uint32_t q = 184 * 1024;
    // Raw FP32 gates use two full tiles per bank. Bank 1 lives below the factor buffers.
    static constexpr uint32_t g1 = 0;
    static constexpr uint32_t g0 = q + 2 * qkgBytes + 256;
    static constexpr uint32_t k = g0 + 2 * qkgBytes;
    static constexpr uint32_t v = k + 2 * qkgBytes;
    // PrefetchVChunk reads one full tile via v_ub[0]. WindowForward uses two half-tile slots (iter_id in {0, 1}).
    static constexpr uint32_t vSlots = 2;
    static constexpr uint32_t beta = v + vSlots * vBytes;
    static constexpr uint32_t dt = beta + 4 * betaBytes;
    static constexpr uint32_t tmp = dt + KeyDim * sizeof(float);
    static constexpr uint32_t stateExport = tmp + 2 * tmpBytes;
    static constexpr uint32_t end = stateExport + 16 * Rows * ElementBytes; // burst staging

    static_assert(!CacheOnly || (Rows % 2 == 0 && ElementBytes == 2));
    static_assert(end <= 248U * 1024U, "Window burst staging exceeds Ascend 950 248 KiB UB");
};

// L0A, L0B and L0C are separate memories. Use opposite 32 KiB halves in each.
template<uint32_t Lane>
struct CacheWuSlot {
    static_assert(Lane < 2);
    static constexpr uint32_t offset = Lane * 32 * 1024;
    static constexpr uint32_t event = 4 + Lane; // MTE1_M and M_FIX, separate from premerge 0..3
};

} // namespace KcpShmem::Arch35
