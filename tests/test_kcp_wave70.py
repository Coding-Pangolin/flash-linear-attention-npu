# SPDX-License-Identifier: BSD-3-Clause
"""Wave 70 white-box CPU tests:
- Global Pure AIV FP32 inversion across all 23 keys (BF16 Cube Schur permanently removed)
- 1-Pass Speculative Guard + Cold Re-Eval from untouched gBase + Single-ReduceMax + V_S hiding
- Full-fleet 19-Key Clean-Sheet V2.2-B5 (Keys 0..11, 13, 14, 16, 17, 19, 20, 22[math==0])
  + 4-Key E||M BlockSummary64 (Keys 12, 15, 18, 21) = 23/23 complete
- Protocol/ABI freeze: HOST_ABI=6 / PROTOCOL_WORDS=27 / QP=1 / 23-Key [0..22] / FLA_NPU_KCP_TRACE_KEY
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_kcp_contract import ROOT, shmem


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


if __name__ == "__main__":
    unittest.main()
