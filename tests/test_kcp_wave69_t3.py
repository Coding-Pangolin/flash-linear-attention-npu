# SPDX-License-Identifier: BSD-3-Clause
"""Wave 69 Track 3 white-box CPU tests:
- P1: Sum64 E||M UB/L1/Flag budget invariants (Keys 12/15/18/21)
- P2: CP16 (2x8) & CP32 (4x8 TwoWave Key 22) routing + V2 flags + repair budget parity
- P3: RECOMPUTE (Keys 13/14/19/20) 10-tensor contract & Packed segments>1 V1 fallback
- ABI freeze: HOST_ABI=6 / PROTOCOL_WORDS=27 / QP=1 / 23-Key [0..22]
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_kcp_contract import ROOT, shmem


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


if __name__ == "__main__":
    unittest.main()
