# SPDX-License-Identifier: BSD-3-Clause
"""Forward planning contracts, without initializing a device or process group."""
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_kcp_contract import ROOT, ascendc, load, metadata, shmem
import test_kcp_wave43 as wave43


class ForwardPlan(unittest.TestCase):
    def test_bare_cp4_and_explicit_gather(self):
        boot = wave43.Bootstrap()
        self.addCleanup(boot.doCleanups)
        boot.setUp()
        cp = boot.create()
        self.assertTrue(cp._mr_tree)
        self.assertTrue(cp._mr_auto)
        self.assertEqual((cp._shmem.exchange_mode, cp._shmem.saved_mr_level), (6, 2))
        cp.world_size = cp.local_world_size = 4
        cp._shmem.device = "cpu"
        ctx = metadata.build_flash_kda_cp_context(None, session=cp, tokens_per_rank=128)
        self.assertEqual(ctx.exchange_mode, 6)
        wire, _, protocol = cp._shmem.resolve_protocol(
            64, ctx, save_training=False, disable_recompute=False, return_intermediate_states=False,
            safe_gate=True, lower_bound=-5., use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
        # Wave 65 Option B: single-node CP4 auto (multiroot=None) prefers FLAT Stream when eligible.
        self.assertEqual((protocol[0], protocol[2], (wire >> 37) & 0xF), (2, False, shmem._STREAM))
        self.assertEqual(boot.rounds, ["gather", "broadcast", "gather"])
        cp_mr = boot.create(multiroot=True)
        self.assertTrue(cp_mr._mr_tree)
        self.assertFalse(cp_mr._mr_auto)
        cp_mr.world_size = cp_mr.local_world_size = 4
        cp_mr._shmem.device = "cpu"
        ctx_mr = metadata.build_flash_kda_cp_context(None, session=cp_mr, tokens_per_rank=128)
        _, _, protocol_mr = cp_mr._shmem.resolve_protocol(
            64, ctx_mr, save_training=False, disable_recompute=False, return_intermediate_states=False,
            safe_gate=True, lower_bound=-5., use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
        self.assertTrue(protocol_mr[2])
        scan = boot.create(exchange_mode="ptp_scan_em")
        self.assertEqual(scan._shmem.exchange_mode, 2)
        self.assertFalse(scan._mr_tree)
        self.assertFalse(boot.create(multiroot=False)._mr_tree)

    def test_a3_never_scans_a5_markers(self):
        boot = wave43.Bootstrap()
        self.addCleanup(boot.doCleanups)
        boot.setUp()
        boot.host.plan_forward.return_value = NS(arch=2201)
        with self.assertRaisesRegex(NotImplementedError, "A3 forward OPP backend not installed"):
            boot.create()
        shmem._kcp_forward_libraries.assert_not_called()
        boot.host.uid.assert_not_called()


class Memory(unittest.TestCase):
    def estimate(self, w=8, h=64, t=128, **options):
        return shmem.estimate_flash_kda_cp_memory_bytes(
            world_size=w, num_heads=h, max_tokens_per_rank=t, **options)

    def test_native_and_cpu_window(self):
        csrc = ROOT / "torch_custom/fla_npu/csrc"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for header in ("acl/acl_rt.h", "aclnn/opdev/platform.h", "shmem.h"):
                (path / header).parent.mkdir(parents=True, exist_ok=True)
                (path / header).touch()
            subprocess.run(["c++", "-std=c++17", "-pthread", "-shared", "-fPIC", "-I", path,
                            "-I", csrc, "-I", csrc / "include", "-I", ROOT / "fla/ops/ascendc/common",
                            ROOT / "tests/kcp_forward_plan.cpp", "-o", path / "plan.so"], check=True)
            host = shmem.HostLibrary(path / "plan.so")
            for w, log in [(4, 32), (8, 40), (16, 48)]:
                for mode in (None, *shmem.KCP_FORWARD_MODES):
                    with patch.object(shmem, "host_library", return_value=None):
                        offline = self.estimate(w, exchange_mode=mode)
                    with patch.object(shmem, "host_library", return_value=host):
                        native = self.estimate(w, exchange_mode=mode)
                    self.assertEqual(offline, native)
                    code = shmem.KCP_FORWARD_MODES[native["exchange_mode"]]
                    self.assertEqual(native["shmem_heap_bytes"], log << 20)
                    self.assertEqual(native["multiroot"], code == 6)

    def test_budget_transitions_and_coexistence(self):
        plan = self.estimate(t=65536)
        self.assertEqual(self.estimate(t=32768)["workspace_bytes_est"], 1166 << 20)
        self.assertEqual(plan["workspace_bytes_est"], 2302 << 20)
        self.assertEqual(plan["workspace_growth_peak_bytes"], 3468 << 20)
        self.assertEqual(plan["total_steady_bytes"], (2302 + 40) << 20)
        self.assertEqual(plan["total_growth_peak_bytes"], (3468 + 40) << 20)
        for cores, k, limit in [(32, 8, None), (22, 2, None), (24, 4, 512)]:
            fixed = (16 << 20) + cores * (448 << 10)
            peak = fixed
            for chunks in range(1, 4097):
                width = shmem._compute_mr_batch_heads(chunks * 32, 64, k, workers=cores, max_total_ws_mb=limit)
                peak = max(peak, fixed + width * (chunks * 35328 + chunks // 2 * 2048))
            self.assertEqual(self.estimate(t=131072, aic_cores=cores, local_world_size=k,
                                           max_cache_mb=limit)["workspace_bytes_est"], peak)
        self.assertEqual(self.estimate(t=16384)["workspace_bytes_est"], int(766.625 * (1 << 20)))
        for flags in (dict(safe_gate=False), dict(enable_training=True, disable_recompute=True),
                      dict(return_intermediate_states=True)):
            self.assertEqual(self.estimate(**flags)["workspace_bytes_est"], int(39.875 * (1 << 20)))

    def test_full_cache_stream_exceeds_ready_waves(self):
        plan = self.estimate(w=2, h=120, t=16384, aic_cores=24, return_intermediate_states=True)
        self.assertEqual(plan["workspace_bytes_est"], int(2157.25 * (1 << 20)))

    def test_worker_transition_keeps_earlier_peak(self):
        for t in (224, 225):
            plan = self.estimate(w=2, h=16, t=t, aic_cores=32, return_intermediate_states=True)
            self.assertEqual(plan["workspace_bytes_est"], int(27.3671875 * (1 << 20)))

    def test_mode_six_without_mr_cannot_stream(self):
        plan = self.estimate(w=4, h=64, t=32768, local_world_size=1, return_intermediate_states=True)
        self.assertEqual(plan["workspace_bytes_est"], 25 << 20)

    def test_peak_monotone_across_worker_and_cache_boundaries(self):
        caps = [*range(1, 4097, 32), 4096, 4097, 8192, 16384, 32768, 65536, 131072]
        for w, h, cores in ((2, 4, 32), (2, 16, 32), (2, 120, 24), (4, 8, 24), (8, 64, 22)):
            for saved in (False, True):
                with self.subTest(world=w, heads=h, cores=cores, saved=saved):
                    peaks = [self.estimate(w, h, t, aic_cores=cores, return_intermediate_states=saved)
                             ["workspace_bytes_est"] for t in caps]
                    self.assertEqual(peaks, sorted(peaks))

    def test_external_stable_host_and_abi_check(self):
        stable = load("_wave51_stable", "torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py")
        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp, "libfla_npu_stable.so")
            host = launcher.with_name("libkcp_shmem_forward_host.so")
            launcher.touch()
            host.touch()
            with (patch.object(ascendc, "_stable", stable, create=True),
                  patch.dict(os.environ, {"FLA_NPU_STABLE_LIB": str(launcher)}),
                  patch.object(shmem.C, "CDLL") as library):
                library.return_value.kcp_host_abi_version.return_value = 5
                with self.assertRaisesRegex(RuntimeError, "incompatible KCP Host ABI"):
                    self.estimate()
                library.assert_called_once_with(str(host.resolve()))
                library.return_value.kcp_host_abi_version.return_value = 6

                def plan(config, result):
                    result._obj.arch = 3510
                    result._obj.heap_bytes = 123456
                    return 0

                library.return_value.kcp_host_plan_forward.side_effect = plan
                self.addCleanup(shmem._load.cache_clear)
                self.assertEqual(self.estimate()["shmem_heap_bytes"], 123456)
                library.return_value.kcp_host_plan_forward.assert_called_once()

    def test_invalid_inputs(self):
        for options in (dict(w=1), dict(h=0), dict(h=129), dict(t=0), dict(local_world_size=3),
                        dict(exchange_mode="invalid"), dict(exchange_mode="all_gather_em"),
                        dict(exchange_mode="ptp_direct_em"), dict(exchange_mode="all_gather_pruned_em"),
                        dict(aic_cores=0), dict(max_cache_mb=10),
                        dict(disable_recompute=True), dict(multiroot=1)):
            with self.assertRaises(ValueError):
                self.estimate(**options)
