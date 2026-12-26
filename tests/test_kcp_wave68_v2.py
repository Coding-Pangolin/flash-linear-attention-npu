# SPDX-License-Identifier: BSD-3-Clause
"""Wave 68 Phase B1 white-box CPU tests: V2.1 3-Zone budget, Rank0 L2 Ring guard,
strides/key/ABI invariants, and zero-OOB verification against arch35_v2 headers."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_kcp_contract import ROOT, shmem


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
    static_assert(kSavedMrMb == 768U);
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

if __name__ == "__main__":
    unittest.main()
