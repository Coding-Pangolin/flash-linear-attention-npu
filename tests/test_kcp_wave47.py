# SPDX-License-Identifier: BSD-3-Clause
"""Session-local KCP policy and opt-in context agreement, without an NPU."""
import os
import re
import unittest
from unittest.mock import patch

from test_kcp_contract import ROOT, metadata, shmem
import test_kcp_wave43 as wave43
from test_kcp_wave45 import native_budgets


REMOVED = {
    "FLA_NPU_KCP_" + name: "1" for name in (
        "MULTIROOT_TREE", "MULTIROOT_FORCE", "FORCE_FAST_SCAN", "STAGEB_RADIX4",
        "MR_2WAVE", "MULTIROOT_2WAVE", "MR_DUAL_CHASSIS_BRIDGE", "DUAL_CHASSIS_BRIDGE",
    )
}
REMOVED.update(FLA_NPU_KCP_MAX_CACHE_MB="512", FLA_NPU_KCP_SHMEM_ENGINE="rdma",
               FLA_NPU_KCP_ENGINE="rdma", FLA_NPU_KCP_EXCHANGE_MODE="hierarchical_scan",
               FLA_NPU_KCP_STAGEB_PRUNE="0", FLA_NPU_KCP_MR_STAGEB_PRUNE="0",
               FLA_NPU_KCP_SAVED_MR_LEVEL="0", FLA_NPU_KCP_VIRTUAL_LOCAL_WORLD="invalid")


class Wave47(unittest.TestCase):
    def setUp(self):
        self.boot = wave43.Bootstrap()
        self.addCleanup(self.boot.doCleanups)
        self.boot.setUp()

    def session(self, **kwargs):
        cp = self.boot.create(**kwargs)
        cp._shmem.device = "cpu"
        self.boot.rounds.clear()
        return cp

    def test_default_and_explicit_false_are_local(self):
        for options in ({}, {"strict_agree": False}):
            cp = self.session(**options)
            with patch.object(shmem, "_agree", wraps=shmem._agree) as agree:
                dense = metadata.build_flash_kda_cp_context(None, session=cp, tokens_per_rank=16)
                with self.assertRaisesRegex(ValueError, "strictly increasing"):
                    metadata.build_flash_kda_cp_context([0, 0, 32], session=cp)
                packed = metadata.build_flash_kda_cp_context([0, 8, 32], session=cp)
                self.assertEqual((dense.batch_id, packed.batch_id), (1, 2))
                agree.assert_not_called()
            self.assertEqual(self.boot.rounds, [])

    def test_strict_context_reports_peer_mismatch(self):
        import torch.distributed as dist

        def mismatch(out, value, group):
            self.assertIs(group, self.boot.group)
            self.assertEqual(value, ((0, 8, 32), None))
            out[:] = [((0, 16, 32), None), value]

        for options in ({"strict_agree": True},):
            cp = self.session(**options)
            with patch.object(dist, "all_gather_object", side_effect=mismatch) as gather:
                with self.assertRaisesRegex(ValueError, "CP ranks disagree"):
                    metadata.build_flash_kda_cp_context([0, 8, 32], session=cp)
                gather.assert_called_once()
            self.assertEqual(cp._batch_id, 0)

    def test_schedule_options_are_collective(self):
        for name in ("mr_radix4", "mr_2wave", "mr_force", "mr_stageb_prune",
                     "mr_dual_chassis_bridge", "force_fast_scan"):
            with self.subTest(name=name):
                self.boot.peer = lambda sig: sig
                with self.assertRaisesRegex(ValueError, name):
                    self.boot.create(**{name: 1})
                self.boot.peer = lambda sig: dict(sig, **{name: False})
                with self.assertRaisesRegex(ValueError, "disagree.*" + name):
                    self.boot.create(**{name: True})
        self.boot.host.uid.assert_not_called()

    def test_wire_and_native_budget_ignore_removed_environment(self):
        rows = []
        for env in ({}, REMOVED):
            with patch.dict(os.environ, env):
                default = self.session(exchange_mode="ptp_scan_em", multiroot=False)
                self.assertEqual((default.topology_info["transport"], default._shmem.exchange_mode), (1, 2))
                self.assertTrue(default._auto_cache and default._mr_stageb_prune)
                self.assertFalse(default._mr_tree or default._mr_radix4 or default._mr_force or
                                 default._mr_2wave or default._mr_dual_chassis_bridge or default._shmem.force_fast)
                for limit, fast in ((None, False), (512, False), (512, True)):
                    cp = self.session(max_cache_mb=limit, exchange_mode="hierarchical_scan",
                                      multiroot=True, mr_force=True, force_fast_scan=fast, strict_agree=False)
                    self.assertEqual(cp._shmem.saved_mr_level, 2)
                    cp.world_size, cp.local_world_size = 4, 4
                    batch = metadata.build_flash_kda_cp_context(None, session=cp, tokens_per_rank=32768)
                    word, _, _ = cp._shmem.resolve_protocol(
                        64, batch, save_training=False, disable_recompute=False, return_intermediate_states=False,
                        safe_gate=True, lower_bound=-5., use_gate_in_kernel=True,
                        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
                    self.assertEqual(word >> 50, 511 if limit else 0)
                    expected_proto = shmem._FAST if fast else (shmem._NORMAL if limit is None else shmem._RANGE)
                    self.assertEqual((word >> 37) & 15, expected_proto)
                    rows.append(f"{word} 64 32768 0 0\n")
        self.assertEqual(rows[:3], rows[3:])
        self.boot.doCleanups()  # Restore compiler PATH.
        with patch.dict(os.environ, REMOVED):
            self.assertEqual(native_budgets(rows), ["64 64", "13 12", "13 0"] * 2)

    def test_runtime_environment_allowlist(self):
        host = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host"
        cp = ROOT / "torch_custom/fla_npu/fla_npu/cp"
        csrc = ROOT / "torch_custom/fla_npu/csrc/kcp_shmem"
        native = "\n".join(p.read_text() for p in host.rglob("*") if p.suffix in (".cpp", ".h"))
        self.assertEqual(re.findall(r'getenv\((.*?)\)', native), ['"FLA_NPU_KCP_TRACE_KEY"'])
        shmem_c = "\n".join(p.read_text() for p in csrc.rglob("*") if p.suffix in (".cpp", ".h"))
        self.assertEqual(re.findall(r'getenv\((.*?)\)', shmem_c), [])
        python = "\n".join(p.read_text() for p in cp.rglob("*.py"))
        self.assertEqual(set(re.findall(r'FLA_NPU_\w+', python)), {"FLA_NPU_OP_API_LIBS"})
