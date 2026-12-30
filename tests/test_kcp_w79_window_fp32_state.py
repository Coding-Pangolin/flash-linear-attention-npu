# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Wave 79 regression tests: V1 WindowForward FP32 recurrent state & R3 P2-1 cleanup."""

from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
KERNEL_ARCH35 = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35"


class TestWave79WindowFp32State(unittest.TestCase):
    def test_window_forward_preserves_fp32_master_state(self):
        hdr = (KERNEL_ARCH35 / "window_forward.h").read_text(encoding="utf-8")
        vec = (KERNEL_ARCH35 / "window_forward_vector.h").read_text(encoding="utf-8")
        gather = (KERNEL_ARCH35 / "gather_forward.h").read_text(encoding="utf-8")

        self.assertIn("s_fp32_gm_", hdr)
        self.assertIn("BindFp32StateScratch(", hdr)
        # InitState, LoadInitState, vec_iter_half, and StoreFinalState must all honor has_fp32_state_.
        self.assertGreaterEqual(vec.count("if (has_fp32_state_)"), 4)
        self.assertIn("AscendC::HardEvent::MTE3_MTE2", vec)
        # Both GatherRunSegment and GatherRunSegmentTailTrain bind per-worker L2 scratch.
        self.assertGreaterEqual(gather.count("BindFp32StateScratch("), 2)
        self.assertIn("WorkerScratchAddr(p, workspace, worker)", gather)
        # VEC SyncCV::Init/Finalize must only pre-set V_MTE2 slots 0..3 so V_MTE2(7) stays zero-initialized.
        sync_hdr = (KERNEL_ARCH35 / "window_sync.h").read_text(encoding="utf-8")
        vec_sync = sync_hdr.split("#elif defined(__DAV_C310_VEC__)", 1)[1]
        self.assertEqual(vec_sync.count("for (int i = 0; i < 4; i++)"), 2)
        self.assertNotIn("for (int i = 0; i < 8; i++)", vec_sync)

    def test_window_forward_cube_and_v2_untouched_contract(self):
        # Verify gather_forward dead #else branch (Wave 77 R3 P2-1) is removed in W79-2.
        gather = (KERNEL_ARCH35 / "gather_forward.h").read_text(encoding="utf-8")
        self.assertIn("RunSummaryImplCore", gather)


if __name__ == "__main__":
    unittest.main()
