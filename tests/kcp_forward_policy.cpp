// SPDX-License-Identifier: BSD-3-Clause
#include "op_host/forward_plan.h"
#include "op_host/cache_budget.h"
#include "op_kernel/flash_kda_cp_fwd_tiling.h"
#include "op_kernel/arch35/summary_offset.h"
#include <iostream>
#include <cassert>
#include <cstdio>
#include <cstring>

using namespace KcpShmem;
using F = ScheduleFamily;
using S = SavePolicy;

// The contiguous summary and strided view must agree across the 32-bit
// element boundary, including a nonzero packed segment base.
constexpr bool CheckSummaryOffset(uint32_t row, uint64_t expected)
{
    constexpr uint64_t base = 73;
    return SummaryRowOffset(row, 128) == expected &&
           SummaryRowOffset(base, 128) + SummaryRowOffset(row, 128) == (base + row) * 128;
}
static_assert(CheckSummaryOffset(33554400, 4294963200ULL));
static_assert(CheckSummaryOffset(33554432, 4294967296ULL));
static_assert(CheckSummaryOffset(33554464, 4294971392ULL));
static_assert(SummaryRowOffset(33554464, 1) == 33554464);

template<unsigned I> constexpr bool CheckRow()
{
    using T = KeyTraits<I>;
    constexpr S saves[] = {
        S::INFER, S::INFER, S::INFER, S::INFER, S::INFER, S::INFER,
        S::INFER, S::INFER, S::INFER, S::INFER, S::INFER, S::INFER,
        S::INFER_H, S::RECOMPUTE, S::RECOMPUTE, S::TRAIN_SAVED,
        S::INFER, S::INFER, S::INFER_H, S::RECOMPUTE, S::RECOMPUTE, S::TRAIN_SAVED,
        S::RUNTIME};
    static_assert(T::save == saves[I]);
    static_assert(T::family == (I <= 15 ? F::MR : I <= 21 ? F::FLAT : F::COMM_FALLBACK));
    static_assert(T::staticMath == (I <= 11 || I == 13 || I == 16 || I == 19));
    if constexpr (T::staticMath) {
        using M = typename T::Math;
        constexpr unsigned m = I < 12 ? I : 0;
        static_assert(4 * unsigned(M::gate) + 2 * !M::normalizeQK + !M::sigmoidBeta == m);
    }
    if constexpr (I > 0) return CheckRow<I - 1>();
    return true;
}
static_assert(CheckRow<22>());
static_assert(!FitsTwoWave(66, 32, 2, 3, 3) && FitsTwoWave(64, 32, 2, 3, 3));
static_assert(!FitsTwoWave(64, 0, 2, 3, 3));
static_assert(FitsTwoWave(32, 16, 4, 3, 4) && !FitsTwoWave(30, 16, 4, 3, 4));
static_assert(FitsTwoWave(48, 24, 4, 3, 4) && !FitsTwoWave(46, 24, 4, 3, 4));
static_assert(FitsTwoWave(96, 48, 8, 3, 5) && !FitsTwoWave(94, 48, 8, 3, 5));
static_assert(FitsTwoWave(128, 64, 8, 3, 5) && !FitsTwoWave(126, 64, 8, 3, 5));

static void CheckCacheBudget()
{
    const auto automatic = ResolveCacheBudget(0, false);
    const auto fixed = (16ULL << 20) + 32 * kTailScratchPerWorkerBytes;
    assert(automatic.automatic && automatic.limit == (5120ULL << 20));
    const auto autoSaved = ResolveCacheBudget(0, true);
    assert(autoSaved.automatic && autoSaved.limit == (2560ULL << 20) && autoSaved.fullMrLimit == (2560ULL << 20));
    assert(!ResolveCacheBudget(5120, false).automatic);
    assert(ResolveCacheBudget(1280, false).limit == (1280ULL << 20));
    assert(ResolveCacheBudget(1280, true).limit == (1280ULL << 20));
    assert(ResolveCacheBudget(2048, true).limit == (2048ULL << 20));
    assert(ResolveCacheBudget(5120, true).limit == (5120ULL << 20));
    for (unsigned t : {4096, 8192, 16384, 32768, 65536, 131072, 262144}) {
        const auto bytes = PrepareBytesPerHead(t / 32);
        const auto fit = automatic.fitHeads(fixed, bytes, 64, 32, true);
        assert(fit == (t <= 65536 ? 64 : t <= 131072 ? 32 : 17));
        assert(fixed + fit * bytes <= automatic.limit);
    }
    const auto perHead = PrepareBytesPerHead(1024);
    assert(automatic.fitHeads(576ULL << 20, perHead, 128, 32, true) == 128);
    assert(automatic.fitHeads((576ULL << 20) + 1, perHead, 128, 32, true) == 32);
    assert(automatic.fitHeads(2848ULL << 20, perHead, 64, 32, true) == 64);
    assert(automatic.fitHeads((2848ULL << 20) + 1, perHead, 64, 32, true) == 32);
    assert(ScanCacheHeads(128, 32, 35, false, true) == 32);
    assert(ScanCacheHeads(128, 32, 35, false, false) == 0);
    assert(ScanCacheHeads(128, 32, 70, true, false) == 64);
}

// Feed real Python wire words through the host budget and scan helpers.
// MR widths are agreed by Python, so check alignment independently here.
static void CheckWireBudgets()
{
    int64_t word;
    unsigned heads, tokens, saved, guarded;
    while (std::cin >> word >> heads >> tokens >> saved >> guarded) {
        const WirePlan wire{word};
        assert(wire.valid() && wire.agreed());
        const auto budget = ResolveCacheBudget(wire.cacheMb(), saved && wire.mr());
        const auto workers = wire.workers();
        const auto fixed = (16ULL << 20) + workers * (kTailScratchPerWorkerBytes + guarded * kRepairWorkerBytes);
        const auto bytes = PrepareBytesPerHead((tokens + 31) / 32);
        const auto fit = budget.fitHeads(fixed, bytes, heads, workers, wire.mr());
        unsigned width = ScanCacheHeads(heads, workers, fit, false, wire.algorithm() == Protocol::Stream);
        if (wire.mr()) {
            const auto half = std::max(wire.width(), workers / 2);
            if (fit == heads) {
                width = heads;
            } else if (budget.automatic && fit == workers) {
                width = (workers / wire.width()) * wire.width();
            } else if (fit >= workers) {
                width = (fit / workers) * workers;
            } else if (fit >= half) {
                width = half;
            } else {
                width = (fit / wire.width()) * wire.width();
            }
            if (width < wire.width()) {
                width = 0;
            }
            if (width) {
                const auto phases = (heads + width - 1) / width;
                if (phases > kMrMaxPhases || heads / phases < wire.width()) width = 0;
            }
        }
        assert(fixed + width * bytes <= budget.limit);
        std::cout << fit << ' ' << width << '\n';
    }
}

int main(int argc, char** argv)
{
    CheckCacheBudget();
    if (argc == 2 && std::strcmp(argv[1], "--budgets") == 0) {
        CheckWireBudgets();
        return 0;
    }
    constexpr unsigned flags[] = {0, 1, 4, 5, 7};
    constexpr unsigned expected[2][5][12] = {
        {{0,1,2,3,4,5,6,7,8,9,10,11}, {12,12,12,12,12,12,12,12,12,12,12,12},
         {13,14,14,14,14,14,14,14,14,14,14,14}, {15,15,15,15,15,15,15,15,15,15,15,15},
         {15,15,15,15,15,15,15,15,15,15,15,15}},
        {{16,17,17,17,17,17,17,17,17,17,17,17}, {18,18,18,18,18,18,18,18,18,18,18,18},
         {19,20,20,20,20,20,20,20,20,20,20,20}, {21,21,21,21,21,21,21,21,21,21,21,21},
         {21,21,21,21,21,21,21,21,21,21,21,21}}};
    for (unsigned i = 0; i < 5; ++i) {
        auto save = ResolveSavePolicy(flags[i] & 4, flags[i] & 2, flags[i] & 1);
        for (unsigned m = 0; m < 12; ++m) {
            assert(SelectKernelId(F::MR, save, m) == expected[0][i][m]);
            assert(SelectKernelId(F::FLAT, save, m) == expected[1][i][m]);
            assert(SelectKernelId(F::COMM_FALLBACK, save, m) == 22);
        }
    }
    for (unsigned f = 0; f < 16; ++f) {
        bool gate = f & 8, safe = f & 4, norm = f & 2, beta = f & 1;
        unsigned low = 3 - (f & 3);
        assert(ResolveMathPolicy(gate, safe, gate ? -5.f : 0.f, true, norm, beta) == (gate ? 0 : 4) + low);
        assert(ResolveMathPolicy(gate, safe, 0.f, true, norm, beta) ==
            (gate && safe ? kInvalidMath : (gate ? 8 : 4) + low));
    }
    assert(ResolveMathPolicy(true, false, 0, false, true, true) == kInvalidMath);
    assert(ResolveMathPolicy(true, false, -6, true, true, true) == kInvalidMath);
    assert(ResolveSavePolicy(false, true, false) == S::INVALID);
    assert(ResolveSavePolicy(false, true, true) == S::INVALID);
    assert(ResolveSavePolicy(true, true, false) == S::INVALID);
    assert(SelectKernelId(F(-1), S::INFER, 0) == kInvalidKernelId);
    assert(SelectKernelId(F::COMM_FALLBACK, S(-1), 0) == kInvalidKernelId);
    assert(SelectKernelId(F::COMM_FALLBACK, S::RUNTIME, 0) == kInvalidKernelId);
    assert(SelectKernelId(F::MR, S::INFER, -1) == kInvalidKernelId);
    assert(SelectKernelId(F::COMM_FALLBACK, S::INFER, 12) == kInvalidKernelId);
    assert(!WirePlan{-1}.valid() && !WirePlan{(1LL << 50) | 6}.valid());
    assert(!WirePlan{(1LL << 36) | 6}.valid());
    constexpr int64_t fast = (1LL << 49) | (31LL << 41) | (2LL << 37) | (1LL << 19) | 2;
    constexpr int64_t fast1 = (1LL << 49) | (0LL << 41) | (2LL << 37) | (1LL << 19) | 2;
    constexpr int64_t fast64 = (1LL << 49) | (63LL << 41) | (2LL << 37) | (1LL << 19) | 2;
    static_assert(WirePlan{fast}.valid() && WirePlan{fast}.workers() == 32);
    static_assert(WirePlan{fast1}.valid() && WirePlan{fast1}.workers() == 1);
    static_assert(WirePlan{fast64}.valid() && WirePlan{fast64}.workers() == 64);
    static_assert(WirePlan{2}.valid() && WirePlan{2}.workers() == 0);
    static_assert(!WirePlan{1}.valid() && !WirePlan{3}.valid() && !WirePlan{4}.valid());
    static_assert(!WirePlan{fast | (1LL << 48)}.valid()); // Half outside Stream.
    static_assert(!WirePlan{fast | (1LL << 16)}.valid()); // MR on a Flat plan.
    static_assert(!WirePlan{fast | (8LL << 37)}.valid()); // Unknown algorithm.
    static_assert(!WirePlan{fast ^ (1LL << 19)}.valid()); // Missing agreement.
    static_assert(!WirePlan{fast ^ (1LL << 49)}.valid()); // Missing version.
    static_assert(!WirePlan{fast | (1LL << 50)}.valid()); // Reserved budget.
    static_assert(WirePlan{fast}.cacheMb() == 0);
    static_assert(kWireFlagSwitchReset == (1LL << 7) && kFlagSwitchReset == (1U << 17));
    static_assert(!WirePlan{kWireFlagSwitchReset}.valid()); // switchReset invalid on mode 0.
    static_assert(!WirePlan{kWireFlagSwitchReset | 1}.valid() &&
                  !WirePlan{kWireFlagSwitchReset | 3}.valid() &&
                  !WirePlan{kWireFlagSwitchReset | 4}.valid());
    static_assert(WirePlan{fast | kWireFlagSwitchReset}.valid());
    static_assert(WirePlan{fast | kWireFlagSwitchReset}.switchReset());
    static_assert(WirePlan{fast | kWireFlagSwitchReset}.mode() == kExchangeScan);
    static_assert(WirePlan{kWireFlagSwitchReset | kExchangeScan}.valid());
    for (int64_t mb = 64; mb <= 8192; ++mb) {
        const int64_t bits = (mb - 1) << 50;
        WirePlan plan{fast | bits};
        assert(plan.valid() && plan.cacheMb() == mb && plan.agreed());
        assert(plan.algorithm() == Protocol::Fast && plan.workers() == 32 && plan.mode() == 2);
        assert(WirePlan{bits}.valid() && !WirePlan{bits}.agreed());
        assert(!WirePlan{bits | (fast ^ (1LL << 49))}.valid());
    }
    puts("120 core + 60 fallback routes, 23-key traits, bias-1 workers, math and rejection checks passed");
}
