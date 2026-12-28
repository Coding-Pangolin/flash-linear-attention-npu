# SPDX-License-Identifier: BSD-3-Clause
"""KCP V2.2 architecture whitebox suite: 3-Zone budget, Rank0Ring, MIX COMDAT, 23-Key SSOT routing, W70/W71 & HalfWave P0."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_kcp_contract import ROOT, shmem


# ==========================================================================
# Migrated from test_kcp_wave68_v2.py
# ==========================================================================

CPP_HARNESS = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "op_host/cache_budget.h"
#include "op_kernel/flash_kda_cp_fwd_tiling.h"
#include "op_kernel/arch35/prepare_cache.h"
#include "op_kernel/arch35_v2/cache_3zone_v2.h"

using namespace KcpShmem;

int main() {
    // 1. Flag bit disjointness & ABI freeze
    static_assert(kFlagSwitchReset == (1U << 17));
    static_assert(kFlagV2Cache3Zone == (1U << 18));
    static_assert(kFlagV2Rank0Ring == (1U << 19));
    static_assert((kFlagV2Cache3Zone & kFlagSwitchReset) == 0U);
    static_assert((kFlagV2Rank0Ring & kFlagSwitchReset) == 0U);
    static_assert((kFlagV2Cache3Zone & kFlagV2Rank0Ring) == 0U);
    static_assert(kFullMrMb == 5120U);
    static_assert(kSavedMrAutoMb == 2560U);
    // H=64/128 T=32K & H=64 T=64K V2.1 3-Zone + 16 MiB mix reserve MUST fit inside 5120 MiB (CP4..CP64)
    static_assert((16ULL << 20) + V2Cache3ZoneWorkspaceBytes(64U, 1024U, 32U) <= (uint64_t{kFullMrMb} << 20));
    static_assert((16ULL << 20) + V2Cache3ZoneWorkspaceBytes(128U, 1024U, 32U) <= (uint64_t{kFullMrMb} << 20));
    static_assert((16ULL << 20) + V2Cache3ZoneWorkspaceBytes(64U, 2048U, 32U) <= (uint64_t{kFullMrMb} << 20));
    static_assert(kV2PairBytes == KcpV2::kTotalPairBytes);
    static_assert(kV2Rank0RingPairs == KcpV2::kRank0RingMaxPairs);

    // 2. Exact Host vs Device CacheHeadStridePairs parity for all pair counts 0..4096
    for (uint32_t pairs = 0U; pairs <= 4096U; ++pairs) {
        assert(V2CacheHeadStridePairs(pairs) == KcpV2::CacheHeadStridePairsV2(pairs));
    }

    // 3. Zero-OOB proof for 3-Zone Cache + Scratch across (H, T_local, Rolling, MR, Stream)
    const uint32_t tokenList[] = {1, 31, 32, 33, 63, 64, 65, 128, 256, 1024, 1056, 4096, 8192, 8224, 16384, 32768, 65536};
    const uint32_t headList[]  = {1, 8, 16, 32, 48, 64, 80, 96, 128};
    const uint32_t workerList[] = {1, 8, 16, 22, 24, 28, 32, 64};
    for (uint32_t tokens : tokenList) {
        const uint32_t chunks = (tokens + 31U) / 32U;
        const uint32_t totalPairs = (chunks + 1U) / 2U;
        const uint32_t maxPairs = KcpV2::CacheHeadStridePairsV2(totalPairs);
        for (uint32_t cacheHeads : headList) {
            KcpV2::Cache3ZoneLayout layout{cacheHeads, maxPairs};
            assert(V2PrepareCacheBytes(cacheHeads, chunks) == layout.TotalBytes());
            for (uint32_t w : workerList) {
                const uint64_t hostWs = V2Cache3ZoneWorkspaceBytes(cacheHeads, chunks, w);
                const uint64_t devNeed = layout.TotalBytes()
                    + uint64_t{w} * KcpV2::kSummaryBytes
                    + uint64_t{w} * KcpV2::kStateBytes
                    + uint64_t{w} * KcpV2::kSummaryBytes
                    + uint64_t{w} * KcpV2::kStateBytes
                    + uint64_t{w} * KcpV2::kSumCoreScratchBytes
                    + uint64_t{w} * KcpV2::kPrepCoreScratchBytes
                    + uint64_t{w} * 4096ULL;
                assert(hostWs == devNeed);
                assert(KcpV2::kFwdCoreScratchBytes <= KcpV2::kSumCoreScratchBytes);
            }
        }
    }

    // 4. Zero-OOB proof for Rank0 L2 Ring (S=16) across aligned and non-aligned head counts
    for (uint32_t h : headList) {
        for (uint32_t w : workerList) {
            const uint64_t hostR0 = V2Rank0RingWorkspaceBytes(h, w);
            KcpV2::Cache3ZoneLayout ringLayout{w, 2U * KcpV2::kRank0RingMaxPairs};
            const bool hasTail = (h % w) != 0U;
            const uint64_t devScratch = hasTail
                ? (uint64_t{w} * (KcpV2::kSummaryBytes + KcpV2::kStateBytes + KcpV2::kSumCoreScratchBytes + KcpV2::kPrepCoreScratchBytes + 4096ULL))
                : (uint64_t{w} * (KcpV2::kFwdCoreScratchBytes + KcpV2::kPrepCoreScratchBytes + 4096ULL));
            assert(hostR0 == ringLayout.TotalBytes() + devScratch);
        }
    }
    // Concrete DT 32-core check: H=64 Rank0 Ring is exactly 74.75 MiB (T-independent!)
    assert(V2Rank0RingWorkspaceBytes(64U, 32U) == 32ULL * 32ULL * 72192ULL + 32ULL * (136ULL << 10));
    assert(V2Rank0RingWorkspaceBytes(64U, 32U) < (75ULL << 20));

    // 5. V2StridesSupported across BNSD, BSND, TND, NTD, and negative cases
    const uint64_t bnsd[5][3] = {
        {4096ULL*128, 128, 1}, {4096ULL*128, 128, 1}, {4096ULL*128, 128, 1}, {4096ULL*128, 128, 1}, {4096ULL, 1, 1}
    };
    const uint64_t bsnd[5][3] = {
        {128, 64ULL*128, 1}, {128, 64ULL*128, 1}, {128, 64ULL*128, 1}, {128, 64ULL*128, 1}, {1, 64ULL, 1}
    };
    const uint64_t gvaTnd[5][3] = {
        {128, 16ULL*128, 1}, {128, 16ULL*128, 1}, {128, 64ULL*128, 1}, {128, 64ULL*128, 1}, {1, 64ULL, 1}
    };
    const uint64_t badDim[5][3] = {
        {128, 64ULL*128, 2}, {128, 64ULL*128, 1}, {128, 64ULL*128, 1}, {128, 64ULL*128, 1}, {1, 64ULL, 1}
    };
    const uint64_t badOverflow[5][3] = {
        {128, (1ULL << 32), 1}, {128, 64ULL*128, 1}, {128, 64ULL*128, 1}, {128, 64ULL*128, 1}, {1, 64ULL, 1}
    };
    for (uint32_t gf = 0U; gf < 4U; ++gf) {
        assert(V2StridesSupported(bnsd, gf));
        assert(V2StridesSupported(bsnd, gf));
        assert(V2StridesSupported(gvaTnd, gf));
        assert(!V2StridesSupported(badDim, gf));
        assert(!V2StridesSupported(badOverflow, gf));
    }

    // 6. Tight budget guard simulation: if V2 exceeds explicit max_cache_mb while V1 fits, V2 must NOT activate
    {
        const uint32_t w = 32U, h = 64U, chunks = 128U; // 4K -> +17 stride adds ~73 MiB
        const uint64_t reserve = 16ULL << 20;
        const uint64_t v1Ws = reserve + uint64_t{h} * PrepareBytesPerHead(chunks) + uint64_t{w} * kTailScratchPerWorkerBytes;
        const uint64_t v2Ws = reserve + V2Cache3ZoneWorkspaceBytes(h, chunks, w);
        assert(v1Ws < (320ULL << 20));
        assert(v2Ws > (320ULL << 20));
        const uint64_t tightCap = 320ULL << 20;
        assert(v1Ws <= tightCap && !(v2Ws <= tightCap));
        assert(v2Ws <= (uint64_t{kAutoCacheMb} << 20));
    }

    // 7. StaticMath<0..11>::kMathId & kGuard exact parity + P1 #3 (!kGuard only: Keys 0 and 16)
    static_assert(StaticMath<0>::kMathId == 0U && !StaticMath<0>::kGuard);
    static_assert(StaticMath<1>::kGuard && StaticMath<6>::kGuard && StaticMath<8>::kGuard && StaticMath<11>::kGuard);
    static_assert(FlexMath::kMathId == 0xFFFFFFFFU && FlexMath::kGuard);
    for (uint32_t m = 0U; m < 12U; ++m) {
        const uint32_t mrId = SelectKernelId(ScheduleFamily::MR, SavePolicy::INFER, m);
        const uint32_t flatId = SelectKernelId(ScheduleFamily::FLAT, SavePolicy::INFER, m);
        assert(mrId == m && V2KeyAllowed(mrId));
        assert(flatId == (m == 0U ? 16U : 17U) && V2KeyAllowed(flatId));
    }
    for (uint32_t id = 0U; id < 23U; ++id) {
        const bool isSum64Em = (id == 12U || id == 15U || id == 18U || id == 21U);
        assert(V2KeyAllowed(id) == !isSum64Em);
    }

    // 8. P0 #1 regression: Key 16 Stream Mid (postNumRanks > 0) MUST have kFlagV2Cache3Zone == 0;
    //    Stream Last (preNumRanks > 0 && postNumRanks == 0) allows kFlagV2Cache3Zone == 1.
    for (uint32_t pre : {0U, 1U, 3U, 7U}) {
        for (uint32_t post : {0U, 1U, 4U, 7U}) {
            const bool r0 = V2CanUseRank0Ring(true, pre, post, /*stream=*/true, /*usePrep=*/true, /*mr=*/false, 64U, 32U);
            assert(!r0);
            const bool c3z = V2CanUseCache3Zone(true, /*usePrep=*/true, r0, pre, post, /*stream=*/true, 64U, 32U, 4096U, /*allowRank0=*/false);
            if (post > 0U || pre == 0U) {
                assert(!c3z); // Stream Mid and FLAT Rank 0 MUST NOT use V2 Cache3Zone (P0-1)
            } else {
                assert(c3z);  // Stream Last (pre > 0, post == 0) allowed to use V2 3-Zone cache
            }
        }
    }

    // 9. Phase B2 Iter 2 Rank 0 routing: aligned H (32, 64) -> V2Rank0Ring (0 GiB HBM cache);
    //    unaligned TailSplit H (40, 48, 80) -> V2Cache3Zone (0 double-Prep); H<=workers/2 (16) -> V1.
    for (uint32_t h : {16U, 32U, 40U, 48U, 64U, 80U}) {
        for (bool mr : {false, true}) {
            for (bool stream : {false, true}) {
                for (bool usePrep : {false, true}) {
                    for (uint32_t post : {0U, 1U, 7U}) {
                        const bool r0 = V2CanUseRank0Ring(true, /*pre=*/0U, post, stream, usePrep, mr, h, 32U);
                        const bool c3z = V2CanUseCache3Zone(true, usePrep, r0, /*pre=*/0U, post, stream, h, 32U, 4096U, mr);
                        assert(!(r0 && c3z));
                        if (h * 2U <= 32U || stream || post == 0U || (h % 32U) != 0U) {
                            assert(!r0);
                        }
                        if (h * 2U <= 32U || (stream && post > 0U) || !usePrep) {
                            assert(!c3z);
                        }
                    }
                }
            }
        }
    }

    // 10. Phase B2 full V2 unlock: H=32/48/64 (heads * 2 > workers) ALL ON across 4K..32K; H<=workers/2 OFF
    {
        for (uint32_t t : {4096U, 8192U, 16384U, 32768U}) {
            assert(V2CanUseCache3Zone(true, true, false, 1U, 2U, false, 32U, 32U, t, true));
            assert(V2CanUseCache3Zone(true, true, false, 1U, 2U, false, 48U, 32U, t, true));
            assert(V2CanUseCache3Zone(true, true, false, 1U, 2U, false, 64U, 32U, t, true));
            assert(!V2CanUseCache3Zone(true, true, false, 1U, 2U, false, 16U, 32U, t, true));
        }
        assert(V2CanUseRank0Ring(true, 0U, 3U, false, false, true, 32U, 32U));
        assert(!V2CanUseRank0Ring(true, 0U, 3U, false, false, true, 48U, 32U));
        assert(V2CanUseCache3Zone(true, true, false, 0U, 3U, false, 48U, 32U, 4096U, true));
        assert(V2CanUseRank0Ring(true, 0U, 3U, false, false, true, 64U, 32U));
        assert(!V2CanUseRank0Ring(true, 0U, 3U, false, false, true, 16U, 32U));
    }

    std::puts("W68 Phase B1 C++ white-box budget, stride, Rank0Ring, P0/P1 guards, and ABI invariants PASSED");
    return 0;
}
"""


class Wave68PhaseB1Tests(unittest.TestCase):
    def test_cpp_v2_budget_strides_and_zero_oob(self):
        op_root = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "w68_check.cpp"
            exe = Path(tmp) / "w68_check"
            src.write_text(CPP_HARNESS, encoding="utf-8")
            subprocess.run(
                ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(op_root), str(src), "-o", str(exe)],
                check=True,
            )
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("PASSED", out)

    def test_abi_protocol_and_zero_env_regression(self):
        self.assertEqual(shmem.PROTOCOL_WORDS, 27)
        op_root = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
        forbidden_envs = (
            "ACLSHMEM_UDMA_QPS",
            "FLA_NPU_KCP_UDMA_QPS",
            "FLA_NPU_KCP_STRICT_AGREE",
        )
        for path in op_root.rglob("*"):
            if path.is_file() and path.suffix in (".h", ".hpp", ".cpp"):
                text = path.read_text(encoding="utf-8", errors="ignore")
                for env in forbidden_envs:
                    self.assertNotIn(env, text, f"Forbidden env {env} found in {path}")
                self.assertNotIn("TILING_KEY_IS", text, f"Forbidden TILING_KEY_IS found in {path}")

    def test_dt_silicon_laws_wired_in_sources(self):
        tiling = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text(encoding="utf-8")
        gf = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/gather_forward.h").read_text(encoding="utf-8")
        bridge = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35_v2/v2_compute_bridge.h").read_text(encoding="utf-8")
        vp = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/v2_routing_policy.h").read_text(encoding="utf-8")
        self.assertIn("waveHeads * 2U > workers", vp)
        self.assertIn("V2CanUseRank0Ring(", tiling)
        self.assertIn("V2DeviceAllowRank0Ring(", gf)
        self.assertIn("sum128_em_v2.h", bridge)
        self.assertIn("RunSum128RangeV2", bridge)
        self.assertIn("kV2WriteTrainAux = AllowTraining && !AllowFullCache", gf)
        self.assertIn("kFlagV2Cache3Zone", tiling)
        self.assertIn("kFlagV2Rank0Ring", tiling)

    def test_p0_stream_mid_blocks_v2_cache3zone(self):
        tiling = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text(encoding="utf-8")
        vp = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/v2_routing_policy.h").read_text(encoding="utf-8")
        self.assertIn("!(stream && postNumRanks > 0U)", vp)
        self.assertIn("V2CanUseCache3Zone(", tiling)

    def test_p0_rank0_tailsplit_uses_v2_cache3zone_safely(self):
        gf = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/gather_forward.h").read_text(encoding="utf-8")
        vp = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/v2_routing_policy.h").read_text(encoding="utf-8")
        self.assertIn("((waveHeads % workers) == 0U)", vp)
        self.assertIn("if (compactOutgoing && useZeroCache && TryV2ForwardZeroTailCache3Zone(sendSlot)) return;", gf)

    def test_p1_kguard_keys_1_to_11_fallback_to_v1(self):
        tiling = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text(encoding="utf-8")
        gf = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/gather_forward.h").read_text(encoding="utf-8")
        self.assertIn("V2HostEligibleFor3Zone(family, save, math, legacyTwo)", tiling)
        self.assertIn("kV2PrepKey", gf)


    def test_p0_mix_comdat_static_cube_isolation(self):
        import re
        bridge = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35_v2/v2_compute_bridge.h").read_text(encoding="utf-8")
        gf = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/gather_forward.h").read_text(encoding="utf-8")
        non_static = re.findall(r"(?m)^__aicore__\b.*", bridge)
        self.assertEqual(non_static, [], f"Non-static __aicore__ functions risk MIX COMDAT collision: {non_static}")
        for fn in ("V2PrepStage", "V2SumStage", "V2FwdStage", "V2Rank0RingStage"):
            pat = rf"template\s*<\s*bool\s+Cube\b[^>]*>\s*static\s+__aicore__\s+__attribute__\(\(noinline\)\)\s+void\s+{fn}\s*\("
            self.assertRegex(bridge, pat, f"{fn} missing template<bool Cube> static __attribute__((noinline))")
        self.assertEqual(bridge.count("static_assert(Cube,"), 4)
        self.assertEqual(bridge.count("static_assert(!Cube,"), 4)
        calls = re.findall(r"KcpV2::V2(?:Prep|Sum|Fwd|Rank0Ring)Stage[^(]*\(", gf)
        self.assertEqual(len(calls), 10)
        for c in calls:
            self.assertIn("<kIsCube", c, f"Call site missing <kIsCube: {c}")

    def test_phase_b2_vcolsplit_kfullmr_and_cp16_32_2wave_guard(self):
        bridge = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35_v2/v2_compute_bridge.h").read_text(encoding="utf-8")
        cb = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/cache_budget.h").read_text(encoding="utf-8")
        tiling = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text(encoding="utf-8")
        mr = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/multiroot_striped_tree.h").read_text(encoding="utf-8")
        r0_body = bridge[bridge.index("void V2Rank0RingStage("):]
        self.assertNotIn("tablesInit = false", r0_body)
        self.assertIn("RunFwdTileVColSplitStep<false>", r0_body)
        self.assertIn("RunFwdTileVColSplitStep<true>", bridge)
        vp = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/v2_routing_policy.h").read_text(encoding="utf-8")
        self.assertIn("(heads * 2U > workers)", vp)
        self.assertIn("kFullMrMb = 5120", cb)
        # 4K 2-Wave Early-Emit permanently removed after empirical silicon A/B (+8.76% regression on H=64 4K) -> CP16/CP32 safe
        tiling_h = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/flash_kda_cp_fwd_tiling.h").read_text(encoding="utf-8")
        self.assertNotIn("RunMultiRootIntraNode2Wave", mr)
        self.assertNotIn("kFlagMrIntraNode2Wave", tiling_h)
        self.assertNotIn("td->wavePlan |= (1U << 20)", tiling)


# ==========================================================================
# Migrated from test_kcp_wave69_t3.py
# ==========================================================================

CPP_W69_HARNESS = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "op_host/cache_budget.h"
#include "op_kernel/flash_kda_cp_fwd_tiling.h"
#include "op_kernel/arch35/prepare_cache.h"
#include "op_kernel/arch35_v2/cache_3zone_v2.h"
#include "op_kernel/arch35_v2/prep_tile_v2.h"

using namespace KcpShmem;

int main() {
    static_assert(kFlagSwitchReset == (1U << 17));
    static_assert(kFlagV2Cache3Zone == (1U << 18));
    static_assert(kFlagV2Rank0Ring == (1U << 19));
    static_assert(kRepairWorkerBytes == 32768U);
    // Exact byte parity: 2 lanes x 2 slots x 2 batch pairs x 4 KiB (A_kk FP32 NZ) == 32 KiB == kRepairWorkerBytes
    static_assert(2U * 2U * 2U * (32U * 32U * sizeof(float)) == kRepairWorkerBytes);

    for (uint32_t k = 0U; k < 23U; ++k) {
        const bool isV2Key = !(k == 12U || k == 15U || k == 18U || k == 21U);
        assert(V2KeyAllowed(k) == isV2Key);
    }

    // CP16 (2x8, MR) & CP32 (4x8 TwoWave Key 22) routing simulation (unified Phase B2 + T3 rules)
    const uint32_t workers = 36U, heads = 64U, tokens = 4096U;
    // 64 % 36 != 0 -> Rank 0 routes to V2 Cache3Zone; 36/72 % 36 == 0 -> Rank 0 routes to V2 Rank0Ring!
    assert(!V2CanUseRank0Ring(true, 0U, 15U, false, true, true, heads, workers));
    assert(V2CanUseCache3Zone(true, true, false, 0U, 15U, false, heads, workers, tokens, true));
    assert(V2CanUseCache3Zone(true, true, false, 1U, 14U, false, heads, workers, tokens, true));
    assert(V2CanUseCache3Zone(true, true, false, 15U, 0U, false, heads, workers, tokens, true));
    assert(V2CanUseRank0Ring(true, 0U, 15U, false, true, true, 36U, workers));
    assert(V2CanUseRank0Ring(true, 0U, 15U, false, true, true, 72U, workers));
    assert(!V2CanUseRank0Ring(true, 0U, 15U, false, true, true, 80U, workers));

    // CP32 TwoWave Key 22: hWave = heads/2 = 32 (32 % 32 == 0 on 32-core SOC -> Rank0Ring; 32 % 36 != 0 on 36-core -> Cache3Zone)
    assert(!V2CanUseRank0Ring(true, 0U, 31U, false, true, true, heads / 2U, workers));
    assert(V2CanUseRank0Ring(true, 0U, 31U, false, true, true, heads / 2U, 32U));
    assert(V2CanUseCache3Zone(true, true, false, 1U, 30U, false, heads, workers, tokens, true));
    assert(V2CanUseCache3Zone(true, true, false, 31U, 0U, false, heads, workers, tokens, true));
    assert(V2CanUseRank0Ring(true, 0U, 31U, false, true, true, 144U / 2U, workers));

    // Repair workspace budget inclusion check (math!=0 or Key 22)
    const uint64_t reserve = 16ULL << 20;
    const uint64_t repair = uint64_t{workers} * kRepairWorkerBytes;
    assert(reserve + repair + V2Cache3ZoneWorkspaceBytes(64U, 256U, workers) <= (uint64_t{kAutoCacheMb} << 20));
    assert(reserve + repair + V2Rank0RingWorkspaceBytes(80U, workers) <= (uint64_t{kAutoCacheMb} << 20));

    // Packed segments > 1 stays safely on W66 V1
    assert(!V2CanUseCache3Zone(false, true, false, 1U, 2U, false, 64U, 36U, 4096U, true));
    assert(!V2CanUseRank0Ring(false, 0U, 3U, false, true, true, 80U, 36U));

    // P0-1 Regression: Key 16 FLAT Fast H=48 r0 (preNumRanks==0, mr==false) MUST NOT set kFlagV2Cache3Zone;
    // MR H=48 r0 (preNumRanks==0, mr==true) and FLAT Mid/Last (preNumRanks>0, mr==false) MUST retain V2 Cache3Zone!
    assert(!V2CanUseCache3Zone(true, true, false, 0U, 3U, false, 48U, 32U, 4096U, false));
    assert(V2CanUseCache3Zone(true, true, false, 0U, 3U, false, 48U, 32U, 4096U, true));
    assert(V2CanUseCache3Zone(true, true, false, 1U, 2U, false, 48U, 32U, 4096U, false));
    assert(V2CanUseCache3Zone(true, true, false, 3U, 0U, false, 48U, 32U, 4096U, false));

    // P0-2 Regression: PrepL1Map<false> Kb1Raw bank (32 KiB) strictly disjoint from Rhs/Batch and <= 512 KiB!
    // Dead 2 KiB SchurMm1 reclaimed: 480 KiB (Case A) / 472 KiB (Fuse).
    using L1A = KcpV2::PrepL1Map<false>;
    static_assert(L1A::kEnd == 480U * 1024U && L1A::kEnd <= 512U * 1024U);
    static_assert(L1A::kKb1RawBase >= L1A::kBatchBase + 2U * L1A::kBatchSlotBytes);
    static_assert(L1A::kKb1RawBytes == 32U * 1024U);
    static_assert(KcpV2::PrepL1Map<true>::kEnd == 472U * 1024U && KcpV2::PrepL1Map<true>::kEnd <= 512U * 1024U);

    std::printf("W69_T3_CPP_OK\n");
    return 0;
}
"""


class TestKcpWave69Track3(unittest.TestCase):
    def test_w69_t3_cpp_invariants(self):
        op_root = ROOT / "fla" / "ops" / "ascendc" / "cp" / "flash_kda_cp_fwd"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "w69_t3_check.cpp"
            exe = Path(td) / "w69_t3_check"
            (Path(td) / "kernel_operator.h").write_text("#pragma once\n#define __aicore__\n#define __gm__\n")
            src.write_text(CPP_W69_HARNESS)
            res = subprocess.run(
                ["g++", "-std=c++17", "-O2", "-I", str(td), "-I", str(op_root), str(src), "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"compile failed:\n{res.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            self.assertIn("W69_T3_CPP_OK", run.stdout)

    def test_cp16_and_cp32_routing_and_abi_freeze(self):
        op_root = ROOT / "fla" / "ops" / "ascendc" / "cp" / "flash_kda_cp_fwd"
        tiling_src = (op_root / "op_host" / "op_tiling" / "flash_kda_cp_fwd_tiling.cpp").read_text()
        vp_src = (op_root / "op_kernel" / "v2_routing_policy.h").read_text()
        self.assertIn("V2HostEligibleFor3Zone(family, save, math, legacyTwo)", tiling_src)
        self.assertIn("return legacyTwo && (save == SavePolicy::INFER) && (math == 0U);", vp_src)
        self.assertIn("a5MixWorkspaceReserve + recurrence + repair + v2Bytes", tiling_src)
        self.assertIn("a5MixWorkspaceReserve + recurrence + repair + r0Bytes", tiling_src)
        self.assertIn("legacyTwo ? (uHeads / 2U)", tiling_src)
        sum64_src = (op_root / "op_kernel" / "arch35_v2" / "sum64_em_v2.h").read_text()
        self.assertIn("V2Sum64EmStage", sum64_src)
        self.assertIn("248U * 1024U", sum64_src)
        self.assertIn("512U * 1024U", sum64_src)
        prep_src = "".join((op_root / "op_kernel" / "arch35_v2" / n).read_text() for n in ("prep_v2_layout.h", "prep_v2_cube.h", "prep_v2_vec_p0.h", "prep_v2_vec_p2.h", "prep_tile_v2.h"))
        fwd_src = (op_root / "op_kernel" / "arch35_v2" / "fwd_tile_v2.h").read_text()
        self.assertNotIn("CubeSchurT10", prep_src)
        self.assertNotIn("SchurMm1", prep_src)
        self.assertNotIn("RunPrepTileV2(", prep_src)
        self.assertIn("KCP_V2_SMART_ZONEH_BYPASS", prep_src)
        self.assertIn("kKb1Ready0", prep_src)
        self.assertIn("StoreStateNd(h0Save, FwdVColUbMap::kVcDhUbL, FwdVColUbMap::kVcWhUbL, lane, vFirst);", fwd_src)
        self.assertIn("StoreStateNd(h0Save, FwdVColUbMap::kVcHUbL, FwdVColUbMap::kVcWhUbL, lane, vFirst);", fwd_src)
        gf_src = (op_root / "op_kernel" / "arch35" / "gather_forward.h").read_text()
        self.assertIn("V2DeviceAllowCache3Zone(p_.wavePlan, p_.segments, p_.prepareCacheChunks, Schedule::multiRoot, p_.firstSource < p_.rank)", gf_src)
        self.assertIn("td->preNumRanks, td->postNumRanks, stream, uHeads, workers, td->tokens, mr", tiling_src)
        self.assertIn("L1M::Kb1Raw(slot, b)", prep_src)
        self.assertEqual(shmem.PROTOCOL_WORDS, 27)


# ==========================================================================
# Migrated from test_kcp_wave70.py
# ==========================================================================

CPP_W70_HARNESS = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "op_host/cache_budget.h"
#include "op_kernel/flash_kda_cp_fwd_tiling.h"
#include "op_kernel/forward_policy.h"
#include "op_kernel/arch35_v2/prep_tile_v2.h"

using namespace KcpShmem;
using namespace KcpV2;

template <uint32_t K>
void CheckStaticTraits() {
    using T = PrepKeyTraits<K>;
    static_assert(!T::kFlex);
    static_assert(T::kGuard == (K != 0U));
    static_assert(T::kCaptureDiag == (K != 0U));
    static_assert(T::kNormalizeQK == ((K & 2U) == 0U));
    static_assert(T::kSigmoidBeta == ((K & 1U) == 0U));
    // Key 0 (!kGuard) & Key 2 (BoundedSigmoid + RawQk + SigmoidBeta) need zero vector guard or V_S barrier
    static_assert(T::kGuardNeedsVecCheck == (K != 0U && K != 2U));
}

int main() {
    CheckStaticTraits<0U>();
    CheckStaticTraits<1U>();
    CheckStaticTraits<2U>();
    CheckStaticTraits<3U>();
    CheckStaticTraits<4U>();
    CheckStaticTraits<5U>();
    CheckStaticTraits<6U>();
    CheckStaticTraits<7U>();
    CheckStaticTraits<8U>();
    CheckStaticTraits<9U>();
    CheckStaticTraits<10U>();
    CheckStaticTraits<11U>();

    // FlexMath (Keys 14, 17, 20): pure AIV FP32 inverse with speculative guard & diagonal capture
    using TF = PrepKeyTraits<kPrepKeyFlex>;
    static_assert(TF::kFlex && TF::kGuard && TF::kGuardNeedsVecCheck && TF::kCaptureDiag);

    // Full-fleet 23-Key routing table: 19 V2.2-B5 keys + 4 Sum64EM keys (12/15/18/21)
    uint32_t v2Count = 0U;
    for (uint32_t k = 0U; k < 23U; ++k) {
        const bool isSum64 = (k == 12U || k == 15U || k == 18U || k == 21U);
        assert(V2KeyAllowed(k) == !isSum64);
        if (V2KeyAllowed(k)) ++v2Count;
    }
    assert(v2Count == 19U);

    // L1 disjoint banks strictly within 512 KiB (dead 2 KiB SchurMm1 reclaimed -> 480 KiB)
    using L1A = PrepL1Map<false>;
    static_assert(L1A::kEnd == 480U * 1024U && L1A::kEnd <= 512U * 1024U);
    static_assert(L1A::kKb1RawBase == L1A::kBatchBase + 2U * L1A::kBatchSlotBytes);

    std::printf("W70_RAWQK_ALLKEYS_CPP_OK\n");
    return 0;
}
"""


class TestKcpWave70(unittest.TestCase):
    def test_w70_cpp_traits_and_routing(self):
        op_root = ROOT / "fla" / "ops" / "ascendc" / "cp" / "flash_kda_cp_fwd"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "w70_check.cpp"
            exe = Path(td) / "w70_check"
            (Path(td) / "kernel_operator.h").write_text("#pragma once\n#define __aicore__\n#define __gm__\n")
            src.write_text(CPP_W70_HARNESS)
            res = subprocess.run(
                ["g++", "-std=c++17", "-O2", "-I", str(td), "-I", str(op_root), str(src), "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"compile failed:\n{res.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            self.assertIn("W70_RAWQK_ALLKEYS_CPP_OK", run.stdout)

    def test_w70_speculative_1pass_guard_and_abi_freeze(self):
        op_root = ROOT / "fla" / "ops" / "ascendc" / "cp" / "flash_kda_cp_fwd"
        prep_src = "".join((op_root / "op_kernel" / "arch35_v2" / n).read_text() for n in ("prep_v2_layout.h", "prep_v2_cube.h", "prep_v2_vec_p0.h", "prep_v2_vec_p2.h", "prep_tile_v2.h"))
        gf_src = (op_root / "op_kernel" / "arch35" / "gather_forward.h").read_text()
        tiling_src = (op_root / "op_host" / "op_tiling" / "flash_kda_cp_fwd_tiling.cpp").read_text()

        # 1-Pass Speculative Guard + Cold Re-Eval + Single-ReduceMax + V_S hiding
        self.assertIn("RunGateEvalAndCumsum1Pass", prep_src)
        self.assertIn("RunGateEvalPerStepForRepair", prep_src)
        self.assertIn("bool ReduceInGate", prep_src)
        self.assertIn("kEarlyVsAfterGate", prep_src)
        self.assertIn("kGuardNeedsVecCheck", prep_src)
        self.assertNotIn("SaveStepForGuard", prep_src)
        # Global Pure AIV FP32 inversion permanently locked (dead CubeSchurT10 & SchurMm1 removed)
        self.assertNotIn("CubeSchurT10", prep_src)
        self.assertNotIn("KCP_V2_CUBE_SCHUR_T10", prep_src)
        self.assertNotIn("SchurMm1", prep_src)
        # Ensure single-source v2_routing_policy.h drives both Host and Device 23/23 routing
        vp_src = (op_root / "op_kernel" / "v2_routing_policy.h").read_text()
        self.assertIn("((Schedule::multiRoot || Schedule::flat) && !Save::writeChunkState)", vp_src)
        self.assertIn("V2CompileTimeStaticInfer<Save, Schedule>()", gf_src)
        self.assertIn("V2PrepKeyForTraits<Policy, Schedule>(KcpV2::kPrepKeyFlex)", gf_src)
        self.assertIn("V2HostEligibleFor3Zone(family, save, math, legacyTwo)", tiling_src)
        # Protocol / ABI freeze
        self.assertEqual(shmem.PROTOCOL_WORDS, 27)


# ==========================================================================
# Migrated from test_kcp_wave71.py
# ==========================================================================

PREP_H = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35_v2/prep_tile_v2.h"
TILING_CPP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp"
BUDGET_H = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/cache_budget.h"
SESSION_PY = ROOT / "torch_custom/fla_npu/fla_npu/cp/session.py"


class TestWave71TrainRecompute(unittest.TestCase):
    def test_prep_tile_v2_invariants(self):
        v2_dir = PREP_H.parent
        src = "".join((v2_dir / n).read_text() for n in ("prep_v2_layout.h", "prep_v2_cube.h", "prep_v2_vec_p0.h", "prep_v2_vec_p2.h", "prep_tile_v2.h"))
        # #1: Double-buffered InvQUb/InvKUb at [247..247.5 KiB) with static_assert <= 248 KiB
        self.assertIn("kInvQUb1         = kSavedDPeer + 1U * kKiB;", src)
        self.assertIn("kInvKUb1         = kInvQUb1 + 256U;", src)
        self.assertIn("static_assert(kEnd <= 248U * 1024U", src)
        self.assertIn("PrepUbMap::InvQUb<WriteTrainAux>(inBank)", src)
        self.assertIn("PrepUbMap::InvKUb<WriteTrainAux>(inBank)", src)
        # #1: WaitFlag<MTE3_V>(0) unified after RunP0GateNormTreeCumsum (no pre-GateNorm WriteTrainAux stall)
        self.assertNotIn("if constexpr (WriteTrainAux) {\n                if (hasPrevP0) { WaitFlag<HardEvent::MTE3_V>(0); }", src)
        # #2: 32B alignment guard for DataCopy on trainQRstd/trainKRstd/trainBetaEff
        self.assertIn("const bool fullQkAligned = (validRows == kChunkRows) && ((qkRow & 7ULL) == 0ULL);", src)
        self.assertIn("const bool fullHAligned  = (validRows == kChunkRows) && ((hRow & 7ULL) == 0ULL);", src)
        # #3: Sync MTE3_V(7) removed from RunAsyncPostInvWriteback; dead kP2Work regions used (kP2BcastL / kP2TDiag)
        idx_post = src.index("void RunAsyncPostInvWriteback(")
        idx_post_end = src.index("void RunAivP0Batch(", idx_post)
        self.assertNotIn("WaitFlag<HardEvent::MTE3_V>(7)", src[idx_post:idx_post_end])
        self.assertIn("PrepUbMap::kP2BcastL + b * 2048U", src[idx_post:idx_post_end])
        # Killer A + Big Fish 1: no runtime if (qkLeader) or if (doNormQk) inside for(i=0..15) P0 Pass A loop
        idx_build = src.index("void RunP0BuildAndExportChunkImpl(")
        idx_burst1 = src.index("// MTE3 Burst 1", idx_build)
        self.assertNotIn("if (qkLeader)", src[idx_build:idx_burst1])
        self.assertNotIn("if (doNormQk)", src[idx_build:idx_burst1])
        # Killer B: no legacy mask=16 AscendC::Copy NZ->ND in RunAsyncPostInvWriteback
        self.assertNotIn("CopyRepeatParams cp{1, 1, 2, 1}", src[idx_post:idx_post_end])
        self.assertIn("DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 0U", src[idx_post:idx_post_end])
        # Global Pure-FP32 AIV inversion permanently locked (BF16 Cube Schur T_10 dead path removed)
        self.assertNotIn("CubeSchurT10", src)
        self.assertNotIn("KCP_V2_CUBE_SCHUR_T10", src)
        self.assertNotIn("SchurMm1", src)
        self.assertIn("DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(akkNd + g * 256U + 0U", src)

    def test_r0_ring_hbm_reclaim_and_budget_decouple(self):
        tiling = TILING_CPP.read_text()
        vp = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/v2_routing_policy.h").read_text()
        self.assertIn("const bool savedStateMrCap = savedMrPolicy && IsSavedStateMrPolicy(save);", tiling)
        self.assertIn("(save == SavePolicy::TRAIN_SAVED) || (save == SavePolicy::INFER_H)", vp)
        self.assertIn("if (V2CanReclaimRank0PrepCache(segments, hasTailSplit, stream, uHeads, r0WaveHeads))", tiling)
        self.assertIn("activeCacheAndScratch = r0Bytes;", tiling)
        self.assertIn("td->prepareCacheHeads = 0U;", tiling)
        self.assertIn("td->prepareCacheChunks = 0U;", tiling)

        sess = SESSION_PY.read_text()
        self.assertIn("saved_state_mr = mr and saved", sess)
        self.assertIn("saved_state_mr = self.saved_mr_level >= 1 and (", sess)

    def test_native_cache_budget_recompute_vs_saved_state(self):
        cpp = r"""
        #include "op_host/cache_budget.h"
        #include <cassert>
        #include <cstdio>
        using namespace KcpShmem;
        int main() {
            // RECOMPUTE (savedStateMr=false) shares full explicit 5120 MiB with INFER
            assert(ResolveCacheBudget(5120, false).limit == (5120ULL << 20));
            assert(ResolveCacheBudget(2560, false).limit == (2560ULL << 20));
            assert(ResolveCacheBudget(1280, false).limit == (1280ULL << 20));
            // Explicit max_cache_mb (>0) is honored directly for TRAIN_SAVED / INFER_H (no silent 768 MiB clamp)
            assert(ResolveCacheBudget(5120, true).limit == (5120ULL << 20));
            assert(ResolveCacheBudget(2560, true).limit == (2560ULL << 20));
            assert(ResolveCacheBudget(2048, true).limit == (2048ULL << 20));
            assert(ResolveCacheBudget(1280, true).limit == (1280ULL << 20));
            assert(ResolveCacheBudget(512, true).limit == (512ULL << 20));
            // Automatic mode (0): 5120 MiB for INFER/RECOMPUTE, 2560 MiB for saved-state MR (TRAIN_SAVED / INFER_H)
            assert(ResolveCacheBudget(0, false).limit == (5120ULL << 20));
            assert(ResolveCacheBudget(0, true).limit == (2560ULL << 20));
            // Rank0Ring workspace for H=64, W=32 is ~74.75 MiB (vs ~2.33 GiB PrepareCache at 32K!)
            const uint64_t r0 = V2Rank0RingWorkspaceBytes(64U, 32U);
            const uint64_t prep32k = 64ULL * PrepareBytesPerHead(1024U) + 32ULL * kTailScratchPerWorkerBytes;
            assert(r0 < (80ULL << 20));
            assert(prep32k - r0 > (2200ULL << 20));
            std::puts("W71_NATIVE_BUDGET_OK");
            return 0;
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "t.cpp"
            exe = Path(tmp) / "t"
            src.write_text(cpp)
            subprocess.run(
                ["c++", "-std=c++17", "-I", str(ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"), str(src), "-o", str(exe)],
                check=True,
            )
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("W71_NATIVE_BUDGET_OK", out)


# ==========================================================================
# Exhaustive 23-Key Single-Source-of-Truth Routing, Budget & P0 Regression Suite
# ==========================================================================

CPP_SINGLE_SOURCE_PARITY_HARNESS = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "op_host/cache_budget.h"
#include "op_kernel/v2_routing_policy.h"
#include "op_kernel/arch35_v2/cache_3zone_v2.h"

using namespace KcpShmem;

int main() {
    // 1. Exhaustive 23-Key classification: 19 Cache3ZoneOrRing + 4 Sum64Em (12/15/18/21)
    uint32_t c3zCount = 0U, sum64Count = 0U;
    for (uint32_t id = 0U; id < 23U; ++id) {
        const auto kind = V2RouteForKey(id);
        const bool isSum64 = (id == 12U || id == 15U || id == 18U || id == 21U);
        assert(kind == (isSum64 ? V2RouteKind::Sum64Em : V2RouteKind::Cache3ZoneOrRing));
        assert(V2KeyAllowed(id) == !isSum64);
        assert(V2KeyUsesSum64Em(id) == isSum64);
        if (kind == V2RouteKind::Cache3ZoneOrRing) ++c3zCount;
        if (kind == V2RouteKind::Sum64Em) ++sum64Count;
    }
    assert(c3zCount == 19U && sum64Count == 4U);
    assert(V2RouteForKey(23U) == V2RouteKind::None && !V2KeyAllowed(23U));

    // 2. Exhaustive 504-tuple Host eligibility parity vs sealed 835da65 boolean model
    const ScheduleFamily fams[] = {ScheduleFamily::MR, ScheduleFamily::FLAT, ScheduleFamily::COMM_FALLBACK};
    const SavePolicy saves[] = {
        SavePolicy::INFER, SavePolicy::INFER_H, SavePolicy::RECOMPUTE,
        SavePolicy::TRAIN_SAVED, SavePolicy::RUNTIME, SavePolicy::INVALID
    };
    for (auto fam : fams) {
        for (auto sv : saves) {
            for (uint32_t m = 0U; m <= 13U; ++m) {
                for (bool lt : {false, true}) {
                    const bool refSaveOk = (sv == SavePolicy::INFER) || (sv == SavePolicy::RECOMPUTE);
                    const bool refFamOk = (fam == ScheduleFamily::MR || fam == ScheduleFamily::FLAT) ||
                        (fam == ScheduleFamily::COMM_FALLBACK && lt && sv == SavePolicy::INFER && m == 0U);
                    const bool refEligible = refSaveOk && refFamOk && (m < 12U);
                    assert(V2HostEligibleFor3Zone(fam, sv, m, lt) == refEligible);
                }
            }
        }
    }

    // 3. IsSavedStateMrPolicy strictly matches {TRAIN_SAVED, INFER_H} (RECOMPUTE decoupled)
    assert(!IsSavedStateMrPolicy(SavePolicy::INFER));
    assert(IsSavedStateMrPolicy(SavePolicy::INFER_H));
    assert(!IsSavedStateMrPolicy(SavePolicy::RECOMPUTE));
    assert(IsSavedStateMrPolicy(SavePolicy::TRAIN_SAVED));
    assert(!IsSavedStateMrPolicy(SavePolicy::RUNTIME));
    assert(!IsSavedStateMrPolicy(SavePolicy::INVALID));

    // 4. Exhaustive Rank0Ring, Cache3Zone (P0-1), Device guards, and Rank0 HBM reclaim parity
    for (bool v2c : {false, true}) {
        for (bool useP : {false, true}) {
            for (bool mr : {false, true}) {
                for (bool st : {false, true}) {
                    for (uint32_t pre : {0U, 1U, 7U}) {
                        for (uint32_t post : {0U, 1U, 15U}) {
                            for (uint32_t h : {16U, 32U, 48U, 64U, 80U, 96U, 128U}) {
                                for (uint32_t w : {24U, 32U, 36U}) {
                                    const bool refR0 = v2c && (pre == 0U) && (post > 0U) && !st &&
                                        (!useP || mr) && (w != 0U) && (h * 2U > w) && ((h % w) == 0U);
                                    const bool gotR0 = V2CanUseRank0Ring(v2c, pre, post, st, useP, mr, h, w);
                                    assert(gotR0 == refR0);
                                    const bool refC3 = v2c && useP && !refR0 && (pre > 0U || mr) &&
                                        !(st && post > 0U) && (h * 2U > w);
                                    const bool gotC3 = V2CanUseCache3Zone(v2c, useP, gotR0, pre, post, st, h, w, 4096U, mr);
                                    assert(gotC3 == refC3);
                                    assert(!(gotR0 && gotC3));
                                    const uint32_t wp = (gotC3 ? kFlagV2Cache3Zone : 0U) | (gotR0 ? kFlagV2Rank0Ring : 0U);
                                    assert(V2DeviceAllowCache3Zone(wp, 1U, useP ? 128U : 0U, mr, pre > 0U) == gotC3);
                                    assert(V2DeviceAllowRank0Ring(wp, 1U, pre == 0U, h, w) == gotR0);
                                    const bool hasTail = (h % w) != 0U;
                                    assert(V2CanReclaimRank0PrepCache(1U, hasTail, st, h, h) == (!hasTail && !st));
                                    assert(!V2CanReclaimRank0PrepCache(2U, hasTail, st, h, h));
                                    assert(!V2CanReclaimRank0PrepCache(1U, hasTail, st, h, 0U));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    std::puts("V2_SINGLE_SOURCE_PARITY_OK");
    return 0;
}
"""


class TestKcpV2SingleSourceRouting(unittest.TestCase):
    def test_exhaustive_23key_host_device_routing_parity(self):
        op_root = ROOT / "fla" / "ops" / "ascendc" / "cp" / "flash_kda_cp_fwd"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "v2_ssot_parity.cpp"
            exe = Path(td) / "v2_ssot_parity"
            src.write_text(CPP_SINGLE_SOURCE_PARITY_HARNESS, encoding="utf-8")
            subprocess.run(
                ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(op_root), str(src), "-o", str(exe)],
                check=True,
            )
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("V2_SINGLE_SOURCE_PARITY_OK", out)

    def test_saved_state_mr_policy_python_cpp_parity(self):
        op_root = ROOT / "fla" / "ops" / "ascendc" / "cp" / "flash_kda_cp_fwd"
        vp = (op_root / "op_kernel" / "v2_routing_policy.h").read_text(encoding="utf-8")
        sess = (ROOT / "torch_custom/fla_npu/fla_npu/cp/session.py").read_text(encoding="utf-8")
        self.assertIn("constexpr bool IsSavedStateMrPolicy(SavePolicy save)", vp)
        self.assertIn("IsSavedStateMrPolicy", sess)

    def test_modular_prep_v2_headers_and_zero_dead_files(self):
        v2_dir = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35_v2"
        for dead in ("super_tile_v2.h", "sum128_l2_v2.h", "sum64_asym_v2.h"):
            self.assertFalse((v2_dir / dead).exists(), f"Dead header re-appeared: {dead}")
        for active in ("prep_v2_layout.h", "prep_v2_cube.h", "prep_v2_vec_p0.h", "prep_v2_vec_p2.h", "prep_tile_v2.h"):
            p = v2_dir / active
            self.assertTrue(p.is_file(), f"Missing modular PrepTile header: {active}")
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("CubeSchurT10", txt)
            self.assertNotIn("SchurMm1", txt)
            self.assertNotIn("RunPrepTileV2(", txt)

    def test_p0_halfwave_subsum_base_invariant(self):
        bridge = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35_v2/v2_compute_bridge.h").read_text(encoding="utf-8")
        self.assertIn(
            "GM_ADDR subSum = (isHalfWave ? bl.halfSubSumBase : bl.tailSubSumBase) + static_cast<uint64_t>(sumSlot) * kSummaryBytes;",
            bridge,
        )



# ============================================================================
# Wave 73: 5120 MiB default cache budget (Opt A) + L1-Opt (1+2+4) + ABI lock
# ============================================================================
import re
from types import SimpleNamespace as _W73NS
from unittest.mock import patch as _w73_patch
from test_kcp_contract import ascendc as _w73_ascendc, metadata as _w73_metadata
from _kcp_test_helpers import native_budgets as _w73_native_budgets

_W73_OP_ROOT = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
_W73_TILING_CPP = _W73_OP_ROOT / "op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp"
_W73_MR_H = _W73_OP_ROOT / "op_kernel/arch35/multiroot_striped_tree.h"
_W73_SLOT_H = _W73_OP_ROOT / "op_kernel/slot_transport.h"
_W73_SHMEM_COMMON_CPP = ROOT / "torch_custom/fla_npu/csrc/kcp_shmem/shmem_session_common.cpp"
_W73_SESSION_API_H = ROOT / "torch_custom/fla_npu/csrc/include/kcp_shmem/session_api.h"

class TestWave73BudgetAndL1Opt(unittest.TestCase):
    def test_h128_32k_and_h64_64k_single_batch_and_train_saved_768m_cap(self):
        self.assertEqual(shmem._FULL_MR_MB, 5120)
        self.assertEqual(shmem._AUTO_CACHE_MB, 5120)
        self.assertEqual(shmem._SAVED_MR_AUTO_MB, 2560)

        with _w73_patch.object(_w73_ascendc, "_stable", _W73NS(_nowait_allowed=lambda: False), create=True):
            state = shmem._ShmemState(
                7, _W73NS(npu_stream=1), "cpu", None, (), exchange_mode=6, host=None,
                supports_training_caches=True, platform_limits=(True, 32, 16 << 20),
                saved_mr_level=2,
            )
            cp = shmem.FlashKdaCpSession(state, 0, 64, 128, local_world_size=8, mr_tree=True, mr_radix4=True)
            self.assertTrue(cp._auto_cache)
            self.assertEqual(cp._max_cache_mb, 5120)

            rows, expected = [], []
            cases = [
                # (heads, tokens, save_training, disable_recompute, return_inter, max_cache_mb, exp_algo, exp_bh, exp_fit)
                (128, 32768, False, False, False, None, shmem._NORMAL, 128, 128),
                (64, 65536, False, False, False, None, shmem._NORMAL, 64, 64),
                # Opt A locks min(workers, fit) on overflow: H=128 T=65536 auto -> bh=32 (4 batches)
                (128, 65536, False, False, False, None, shmem._RANGE, 32, 32),
                # Explicit 5120 MiB disables auto-clamp -> bh=64 (2 batches)
                (128, 65536, False, False, False, 5120, shmem._RANGE, 64, 71),
                # RECOMPUTE auto shares 5120 MiB -> H=128 T=32768 single batch bh=128
                (128, 32768, True, False, False, None, shmem._RANGE, 128, 128),
                # Wave 74 [A-4]: TRAIN_SAVED / INFER_H auto uses 2560 MiB:
                # H=64 T=16K / H=64 T=32K / H=128 T=16K stay single-batch full width;
                # H=128 T=32K lands on bh=32 x 4 (1,167 MiB workspace); H=64/128 T=64K land on bh=32.
                (64, 16384, True, True, False, None, shmem._RANGE, 64, 64),
                (64, 32768, True, True, False, None, shmem._RANGE, 64, 64),
                (128, 16384, True, True, False, None, shmem._RANGE, 128, 128),
                (128, 32768, True, True, False, None, shmem._RANGE, 32, 32),
                (64, 65536, True, True, False, None, shmem._RANGE, 32, 32),
                (128, 65536, True, True, False, None, shmem._RANGE, 32, 32),
                (64, 32768, False, False, True, None, shmem._RANGE, 64, 64),
                (128, 32768, False, False, True, None, shmem._RANGE, 32, 32),
                # Explicit max_cache_mb is honored directly without silent downward clamping:
                (64, 16384, True, True, False, 2048, shmem._RANGE, 64, 64),
                (128, 32768, True, True, False, 2048, shmem._RANGE, 32, 56),
                (128, 32768, True, True, False, 5120, shmem._RANGE, 128, 128),
                (64, 32768, False, False, True, 5120, shmem._RANGE, 64, 64),
            ]
            for h, t, st, dr, inter, mb, exp_algo, exp_bh, exp_fit in cases:
                cp._auto_cache = mb is None
                cp._max_cache_mb = 5120 if mb is None else mb
                meta = _w73_metadata.build_contiguous_metadata([0, t * 64], rank=1, world_size=64)
                batch = _W73NS(session=cp, metadata=meta, exchange_mode=6)
                wire, chunks, sig = state.resolve_protocol(
                    h, batch, save_training=st, disable_recompute=dr,
                    return_intermediate_states=inter, safe_gate=True, lower_bound=-5.0,
                    use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                )
                algo = (wire >> 37) & 15
                bh = (wire >> 20) & 255
                self.assertEqual(algo, exp_algo, f"case={(h, t, st, dr, inter, mb)}")
                self.assertEqual(bh, exp_bh, f"case={(h, t, st, dr, inter, mb)}")
                self.assertEqual(sig[5], exp_bh)
                saved_state = int(dr or inter)
                rows.append(f"{wire} {h} {t} {saved_state} {int(bool(chunks))}\n")
                expected.append(f"{exp_fit} {exp_bh}")

        self.assertEqual(_w73_native_budgets(rows), expected)

    def test_native_c_budget_alignment_and_v2_fit(self):
        cpp = r"""
        #include "op_host/cache_budget.h"
        #include <cassert>
        #include <cstdio>
        using namespace KcpShmem;
        int main() {
            static_assert(kFullMrMb == 5120U);
            static_assert(kAutoCacheMb == 5120U);
            static_assert(kSavedMrAutoMb == 2560U);
            constexpr uint64_t reserve = 16ULL << 20;
            constexpr uint64_t fixed32 = reserve + 32ULL * kTailScratchPerWorkerBytes;
            constexpr uint64_t fixedSaved32 = fixed32 + 32ULL * (32ULL << 10);
            // H=128 T=32768 fits single-batch V1 & V2 inside 5120 MiB
            const auto autoB = ResolveCacheBudget(0, false);
            assert(autoB.automatic && autoB.limit == (5120ULL << 20) && autoB.fullMrLimit == (5120ULL << 20));
            assert(autoB.fitHeads(fixed32, PrepareBytesPerHead(1024U), 128U, 32U, true) == 128U);
            assert(reserve + V2Cache3ZoneWorkspaceBytes(128U, 1024U, 32U) <= autoB.limit);
            // H=64 T=65536 fits single-batch V1 & V2 inside 5120 MiB
            assert(autoB.fitHeads(fixed32, PrepareBytesPerHead(2048U), 64U, 32U, true) == 64U);
            assert(reserve + V2Cache3ZoneWorkspaceBytes(64U, 2048U, 32U) <= autoB.limit);
            // H=128 T=65536 auto keeps Opt A min(workers, fit) == 32; explicit 5120 allows fit == 71
            assert(autoB.fitHeads(fixed32, PrepareBytesPerHead(2048U), 128U, 32U, true) == 32U);
            const auto exp5120 = ResolveCacheBudget(5120U, false);
            assert(!exp5120.automatic && exp5120.fitHeads(fixed32, PrepareBytesPerHead(2048U), 128U, 32U, true) == 71U);
            // Wave 74 [A-4]: saved-state MR auto uses 2560 MiB; explicit max_cache_mb is honored directly
            const auto autoSaved = ResolveCacheBudget(0U, true);
            assert(autoSaved.automatic && autoSaved.limit == (2560ULL << 20) && autoSaved.fullMrLimit == (2560ULL << 20));
            assert(autoSaved.fitHeads(fixedSaved32, PrepareBytesPerHead(512U), 64U, 32U, true) == 64U);
            assert(autoSaved.fitHeads(fixedSaved32, PrepareBytesPerHead(1024U), 64U, 32U, true) == 64U);
            assert(autoSaved.fitHeads(fixedSaved32, PrepareBytesPerHead(512U), 128U, 32U, true) == 128U);
            assert(autoSaved.fitHeads(fixedSaved32, PrepareBytesPerHead(1024U), 128U, 32U, true) == 32U);
            assert(autoSaved.fitHeads(fixedSaved32, PrepareBytesPerHead(2048U), 64U, 32U, true) == 32U);
            assert(autoSaved.fitHeads(fixedSaved32, PrepareBytesPerHead(2048U), 128U, 32U, true) == 32U);
            assert(ResolveCacheBudget(2048U, true).limit == (2048ULL << 20) && !ResolveCacheBudget(2048U, true).automatic);
            assert(ResolveCacheBudget(5120U, true).limit == (5120ULL << 20) && !ResolveCacheBudget(5120U, true).automatic);
            assert(ResolveCacheBudget(768U, true).limit == (768ULL << 20) && !ResolveCacheBudget(768U, true).automatic);
            std::puts("W73_NATIVE_5120M_OK");
            return 0;
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "w73.cpp"
            exe = Path(tmp) / "w73"
            src.write_text(cpp)
            subprocess.run(
                ["c++", "-std=c++17", "-I", str(_W73_OP_ROOT), str(src), "-o", str(exe)],
                check=True,
            )
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("W73_NATIVE_5120M_OK", out)

    def test_l1_opt_124_and_abi_qp_env_invariants(self):
        mr = _W73_MR_H.read_text(encoding="utf-8")
        slot = _W73_SLOT_H.read_text(encoding="utf-8")
        tiling = _W73_TILING_CPP.read_text(encoding="utf-8")
        shmem_cpp = _W73_SHMEM_COMMON_CPP.read_text(encoding="utf-8")
        api_h = _W73_SESSION_API_H.read_text(encoding="utf-8")

        # L1-Opt 1 + 2 active by default; L1-Opt 4 disabled under UDMA QP=1U invariant
        self.assertIn("#define KCP_L1_OPT1_STAGEB_FOLD 1", mr)
        self.assertIn("#define KCP_L1_OPT2_MTE_BCAST 1", mr)
        self.assertIn("#define KCP_L1_OPT4_UDMA_MQP_BATCH 0", mr)
        self.assertIn("void PutBroadcastMtePipelined(", slot)
        self.assertIn("void PublishMtePeersBatch(", slot)
        self.assertIn("void PutBatchUdmaParallelAndPublish(", slot)

        # ABI=6, PROTOCOL_WORDS=27, QP=1, 0 ghost env in op_host
        self.assertEqual(shmem.PROTOCOL_WORDS, 27)
        self.assertIn("KCP_HOST_ABI_VERSION = 6", api_h)
        self.assertIn("aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1U);", shmem_cpp)
        envs = set(re.findall(r'getenv\("([^"]+)"\)', tiling))
        self.assertEqual(envs, {"FLA_NPU_KCP_TRACE_KEY"})




if __name__ == "__main__":
    unittest.main()
