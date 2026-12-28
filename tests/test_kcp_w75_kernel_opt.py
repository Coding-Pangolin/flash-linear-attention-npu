# SPDX-License-Identifier: BSD-3-Clause
"""Wave 75 [A-5] & [A-11] device-kernel regression tests."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OP_KERNEL = REPO_ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel"
ARCH35 = OP_KERNEL / "arch35"


def _strip_line_comments(code: str) -> str:
    return re.sub(r"//[^\n]*", "", code)


class TestWave75KernelOpt(unittest.TestCase):
    def test_a5_cached_forward_svf1_uses_vintlv_nz16_transpose_and_disable_l2(self) -> None:
        vk = (ARCH35 / "vk_transpose.h").read_text(encoding="utf-8")
        m_nz = re.search(r"void TransposeHalfStateNz16ToNdBf16\b[\s\S]*?\n\}", vk)
        self.assertIsNotNone(m_nz, "TransposeHalfStateNz16ToNdBf16 missing from vk_transpose.h")
        nz_body = _strip_line_comments(m_nz.group(0))
        self.assertEqual(nz_body.count("Interleave("), 4)
        self.assertIn("DATA_BLOCK_COPY", nz_body)
        self.assertNotIn("Gather(", nz_body)

        m_r8 = re.search(r"void TransposeHalfStateNz16Bf16Rows8\b[\s\S]*?\n\}", vk)
        self.assertIsNotNone(m_r8)
        r8_body = _strip_line_comments(m_r8.group(0))
        self.assertEqual(r8_body.count("Interleave("), 4)
        self.assertIn("DATA_BLOCK_COPY", r8_body)
        self.assertNotIn("Gather(", r8_body)

        cf = (ARCH35 / "cached_forward.h").read_text(encoding="utf-8")
        m_store = re.search(r"bool StoreChunkStateH\([\s\S]*?\n\}", cf)
        self.assertIsNotNone(m_store)
        body = _strip_line_comments(m_store.group(0))
        self.assertIn("CACHE_MODE_DISABLE", body)
        self.assertNotIn("CACHE_MODE_NORMAL", body)
        self.assertIn("TransposeHalfStateNz16ToNdBf16", body)
        self.assertIn("kHPackUb", body)
        self.assertNotIn("TransposeHalfStateNdBf16", body)

    def test_a5_k18_ub_to_l1_s1_normal_for_svf0_disable_for_svf1(self) -> None:
        wf = (ARCH35 / "window_forward_vector.h").read_text(encoding="utf-8")
        idx = wf.index("::ub_to_l1_s1(")
        end = wf.index("\n\t\t}", idx)
        body = _strip_line_comments(wf[idx:end])
        idx_if = body.index("if (state_v_first_)")
        idx_ret = body.index("return;", idx_if)
        svf1_branch = body[idx_if:idx_ret]
        svf0_branch = body[idx_ret:]
        self.assertIn("CACHE_MODE_DISABLE", svf1_branch)
        self.assertNotIn("CACHE_MODE_NORMAL", svf1_branch)
        self.assertIn("CACHE_MODE_NORMAL", svf0_branch)

    def test_a11_l1_opt4_disabled_and_zero_copy_step3_in_chunked_and_2wave(self) -> None:
        mr = (ARCH35 / "multiroot_striped_tree.h").read_text(encoding="utf-8")
        self.assertIn("#define KCP_L1_OPT4_UDMA_MQP_BATCH 0", mr)
        self.assertNotIn("#define KCP_L1_OPT4_UDMA_MQP_BATCH 1", mr)

        for fn_name in ("RunMultiRoot2Wave", "RunMultiRootChunked", "RunMultiRootStripedTree"):
            idx = mr.index(f"void {fn_name}(")
            next_idx = mr.find("\ntemplate<", idx + 1)
            fn_body = mr[idx:next_idx if next_idx > 0 else len(mr)]
            self.assertIn("GM_ADDR inBase = firstApply ? seedBase : hNodeInWork;", fn_body, fn_name)
            self.assertIn("const bool inBypass = firstApply;", fn_body, fn_name)
            self.assertIn("else if (!hasLater)", fn_body, fn_name)

    def test_w74_p2_comment_and_dead_flag_cleanup(self) -> None:
        rp = (OP_KERNEL / "v2_routing_policy.h").read_text(encoding="utf-8")
        self.assertNotIn("768 MiB", rp)
        spe = (ARCH35 / "scan_parallel_exchange.h").read_text(encoding="utf-8")
        self.assertNotIn("skipR0ToR2", spe)


if __name__ == "__main__":
    unittest.main()
