# SPDX-License-Identifier: BSD-3-Clause
"""KCP session policy, collective agreement, completion/poisoning, Arch D B2 in-stream switch, and sticky MR."""
import os
import re
import unittest
from unittest.mock import patch
from contextlib import nullcontext
from datetime import timedelta
from itertools import product
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from types import SimpleNamespace
import subprocess

import test_w35c_hardening as hardening
import _kcp_test_helpers as kcp_helpers
from test_kcp_contract import ROOT, ascendc, flash, metadata, shmem


# ==========================================================================
# Migrated from test_kcp_wave47.py
# ==========================================================================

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
        self.boot = kcp_helpers.Bootstrap()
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
            self.assertEqual(kcp_helpers.native_budgets(rows), ["64 64", "13 12", "13 0"] * 2)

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


# ==========================================================================
# Migrated from test_kcp_wave49.py
# ==========================================================================

def _layouts(rank, rendezvous):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        stream = NS(npu_stream=1)
        npu = NS(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.object(torch, "npu", npu, create=True),
              patch.dict(sys.modules, {"torch_npu": NS(get_npu_format=lambda _: 0)}),
              patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True),
              patch.object(flash, "_forward_input_signature", return_value=(None, [])),
              patch.object(dist, "all_gather", wraps=dist.all_gather) as gather,
              patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as report):
            state = shmem._ShmemState(7, stream, torch.device("cpu"), dist.group.WORLD, range(2),
                                      exchange_mode=2, host=None, supports_training_caches=True)
            state._forward = Mock(return_value=(None,) * len(flash.FlashKdaCpFwdResult._fields))
            cp = shmem.FlashKdaCpSession(state, rank, 2, 3)
            meta = metadata.build_contiguous_metadata([0, 10], rank=rank, world_size=2)
            ctx = metadata.FlashKdaCpContext(cp, meta, None, (), (), exchange_mode=2)
            shapes = {"BNSD": (1, 3, 5), "BSND": (1, 5, 3), "TND": (5, 3), "NTD": (3, 5)}

            def submit(layout):
                shape = shapes.get(layout, (5, 3))
                q = torch.zeros(*shape, 128, dtype=torch.bfloat16)
                return flash.flash_kda_cp(q, q, q, q, torch.zeros(shape), layout=layout, cp_context=ctx)

            for layout in shapes:
                submit(layout)
            gather.assert_not_called()
            report.assert_not_called()
            assert state._forward.call_count == 4
            state.strict_agree = True
            for pair in [*product(shapes, repeat=2), ("TND", "invalid")]:
                layout = pair[rank]
                gather.reset_mock()
                report.reset_mock()
                state._forward.reset_mock()
                if pair[0] == pair[1]:
                    submit(layout)
                    state._forward.assert_called_once()
                    report.assert_not_called()
                else:
                    message = "rank 1: layout must be" if "invalid" in pair else "CP ranks disagree"
                    with unittest.TestCase().assertRaisesRegex(ValueError, message):
                        submit(layout)
                    state._forward.assert_not_called()
                    report.assert_called_once()
                gather.assert_called_once()
                packet = gather.call_args.args[1]
                assert packet.numel() == 10 + shmem.PROTOCOL_WORDS
                assert packet[0].item() == int(layout == "invalid")
                assert packet[8].item() == (list(shapes).index(layout) << 9 if layout in shapes else 0)
    finally:
        dist.destroy_process_group()


class Wave49(unittest.TestCase):
    def test_layout_agreement_on_both_gloo_ranks(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
            mp.spawn(_layouts, args=((Path(tmp) / "store").as_uri(),), nprocs=2)

    def test_auto_mr_workers(self):
        # At T=131072 one head costs 142 MiB. All 64 exceed 5120 MiB,
        # while one wave fits 5120 MiB. Round down to stripes of K=2,4,8.
        golden = {22: (22, 20, 16), 24: (24, 24, 24), 32: (32, 32, 32)}
        rows, expected = [], []
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            for workers, widths in golden.items():
                state = shmem._ShmemState(7, NS(npu_stream=1), "cpu", None, (), exchange_mode=6,
                                          host=None, supports_training_caches=True,
                                          platform_limits=(True, workers, 16 << 20))
                for k, width in zip((2, 4, 8), widths):
                    world = max(k, 4)
                    cp = shmem.FlashKdaCpSession(state, 0, world, 64, local_world_size=k, mr_tree=True)
                    meta = metadata.build_contiguous_metadata([0, 131072 * world], rank=0, world_size=world)
                    batch = NS(session=cp, metadata=meta, exchange_mode=6)
                    wire, _, sig = state.resolve_protocol(
                        64, batch, save_training=False, disable_recompute=False, return_intermediate_states=False,
                        safe_gate=True, lower_bound=-5., use_gate_in_kernel=True,
                        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
                    self.assertEqual((sig[22], sig[5], (wire >> 20) & 255), (workers, width, width))
                    rows.append(f"{wire} 64 131072 0 0\n")
                    expected.append(f"{workers} {width}")
        self.assertEqual(kcp_helpers.native_budgets(rows), expected)

    def test_single_scan_per_create_and_first_provider(self):
        probe = hardening.session._probe_kcp_forward_caps
        fixture = hardening.SessionTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        op, other = "/vendor/op_api/lib/op.so", "/vendor/op_api/lib/other.so"
        os.environ["FLA_NPU_OP_API_LIBS"] = os.pathsep.join((op, other, op))
        wave, saved = "flaKcpForwardWave35BAbi", "flaKcpForwardSavedMrA2"
        exports = fixture.elf.return_value | {wave, saved}
        fixture.elf.side_effect = lambda path, **kw: exports if path == Path(op) else {wave, saved}

        def limits(cores, reserve, l2):
            cores._obj.value = 32
            return 1

        with (patch.object(hardening.session, "_probe_kcp_forward_caps", probe),
              patch.object(Path, "glob", return_value=[Path("opmaster.so")]),
              patch.object(hardening.session.C, "CDLL") as lib):
            lib.return_value.flaKcpForward24KeyLimits.side_effect = limits
            for level in (2, 0):
                fixture.elf.reset_mock()
                fixture.change = lambda sig: self.assertEqual(sig["saved_mr_level"], level) or sig
                fixture.create("AA")
                self.assertEqual([call.args[0] for call in fixture.elf.call_args_list], [Path(op), Path(other)])
                exports.discard(saved)
            exports.remove(wave)
            with self.assertRaisesRegex(ValueError, "KCP requires Wave 35-B and initial-state support"):
                fixture.create("AA")
            exports.remove(hardening.MARKER)
            with self.assertRaisesRegex(ValueError, "Missing: flaKcpForward24KeyAbi"):
                fixture.create("AA")


# ==========================================================================
# Migrated from test_kcp_wave53.py
# ==========================================================================

class Completion(unittest.TestCase):
    def setUp(self):
        import torch

        device = patch.object(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), create=True)
        device.start()
        self.addCleanup(device.stop)
        self.window = kcp_helpers.Window()
        self.window.setUp()
        self.addCleanup(self.window.doCleanups)
        self.state = self.window.state
        self.window.submit(128)

    def refused(self):
        self.assertTrue(self.state._poisoned)
        self.state.host.poison.assert_called_once_with(7)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            self.window.submit(128)
        self.state.launch.assert_called_once()

    def test_flush_failure(self):
        self.state._flush.side_effect = RuntimeError("queue flush failed")
        with self.assertRaisesRegex(RuntimeError, "queue flush failed"):
            self.window.cp.check_completion()
        self.state.host.drain.assert_not_called()
        self.refused()

    def test_sync_failure(self):
        self.state.host.drain.side_effect = TimeoutError("stream timeout")
        with self.assertRaisesRegex(TimeoutError, "stream timeout"):
            self.window.cp.check_completion()
        self.refused()

    def test_wrong_epoch(self):
        self.state.host.drain.return_value = -3
        with self.assertRaisesRegex(RuntimeError, "status -3"):
            self.window.cp.check_completion()
        self.refused()

    def test_poisoned_session_refuses_b2_switch(self):
        self.state.host.drain.return_value = -3
        with self.assertRaisesRegex(RuntimeError, "status -3"):
            self.window.cp.check_completion()
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            self.window.submit(128, mode=2)
        self.refused()

    def test_failed_close_wait_retains_handle(self):
        self.state.host.drain.side_effect = TimeoutError("stream timeout")
        with self.assertRaisesRegex(RuntimeError, "stream timeout"):
            self.window.cp.close()
        self.assertEqual(self.state.handle, 7)
        self.state.host.destroy.assert_not_called()
        self.refused()

    def test_clean_check_and_local_validation_allow_reuse(self):
        self.window.switches(0)
        self.window.cp.check_completion()
        with self.assertRaisesRegex(ValueError, "partition"):
            self.window.submit(128, partition=1)
        self.window.submit(128)
        self.state.host.drain.assert_called_once_with(7)
        self.state.host.poison.assert_not_called()
        self.assertEqual(self.state.launch.call_count, 2)


# ==========================================================================
# Migrated from test_kcp_wave54.py
# ==========================================================================

class SwitchInlineB2(unittest.TestCase):
    def window(self):
        w = kcp_helpers.Window()
        w.setUp()
        self.addCleanup(w.doCleanups)
        w.submit(128)
        return w

    def test_zero_gloo_and_bit7_only_on_incompatible_switch(self):
        w = self.window()
        w.submit(128)
        w.submit(128, saved=True)
        w.switches(0)
        w.submit(128, mode=2)
        self.assertTrue(w.state.launch.call_args.args[16] & shmem._WIRE_SWITCH_RESET)
        w.submit(128, mode=2)
        self.assertFalse(w.state.launch.call_args.args[16] & shmem._WIRE_SWITCH_RESET)
        w.switches(1)

    def test_failed_switch_launch_poisons_and_keeps_prior_key(self):
        w = self.window()
        prior = w.state._last_window_key
        w.state.launch.side_effect = RuntimeError("bad launch")
        with self.assertRaisesRegex(RuntimeError, "bad launch"):
            w.submit(128, mode=2)
        self.assertEqual(w.state._last_window_key, prior)
        w.state.host.poison.assert_called_once_with(7)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            w.submit(128, mode=2)


# ==========================================================================
# Migrated from test_kcp_wave55.py
# ==========================================================================

def batch(cp, cuts):
    meta = metadata.build_contiguous_metadata(cuts, rank=cp.rank, world_size=cp.world_size)
    mode = metadata._select_batch_exchange_mode(cp, cp._shmem, meta)
    return metadata.FlashKdaCpContext(cp, meta, Mock(), (0,), (0,), exchange_mode=mode)


def gloo_rank(rank, url):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=8, timeout=timedelta(seconds=45))
    try:
        stream = NS(npu_stream=1)
        npu = NS(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.object(torch, "npu", npu, create=True),
              patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True),
              patch.object(torch.Tensor, "record_stream"),
              patch.object(flash, "_validate_fast_inputs", return_value=(64, .1)),
              patch.object(flash, "_forward_input_signature", return_value=(None, [])),
              patch.object(dist, "all_gather", wraps=dist.all_gather) as agree):
            for strict in (False, True):
                state = shmem._ShmemState(7, stream, torch.device("cpu"), dist.group.WORLD, range(8),
                                          exchange_mode=6, host=Mock(), supports_training_caches=True,
                                          strict_agree=strict)
                state.launch = Mock(return_value=(None,) * len(flash.FlashKdaCpFwdResult._fields))
                cp = shmem.FlashKdaCpSession(state, rank, 8, 64, mr_tree=True)
                large, tail = batch(cp, [0, 8 * 131072]), batch(cp, [0, 4, 8])
                assert tail.exchange_mode == 2
                agree.reset_mock()
                for ctx in (large, tail, batch(cp, [0, 1, 3, 4, 8]), tail, large):
                    if rank % 2:
                        ctx._protocol_cache.clear()
                    q = torch.empty(ctx.metadata.num_tokens, 64, 128, dtype=torch.bfloat16)
                    flash.flash_kda_cp(q, q, q, q, q[..., 0], layout="TND", cp_context=ctx)
                    wire = state.launch.call_args.args[16]
                    assert not (wire & shmem._WIRE_SWITCH_RESET)
                    assert wire & 0x7F == 6 and (wire >> 37) & 15 == 7 and (wire >> 20) & 255 == 32
                assert agree.call_count == (5 if strict else 0)
                state.host.drain.assert_not_called()
                plans = [None] * 8
                dist.all_gather_object(plans, [call.args[16] for call in state.launch.call_args_list])
                assert all(p == plans[0] for p in plans)
    finally:
        dist.destroy_process_group()


class Sticky(unittest.TestCase):
    def window(self, world=8):
        w = kcp_helpers.Window()
        w.setUp()
        self.addCleanup(w.doCleanups)
        w.cp = shmem.FlashKdaCpSession(w.state, 0, world, 64, mr_tree=True)
        return w

    def test_both_widths_and_cache_history(self):
        for world in (4, 8):
            w = self.window(world)
            # Short chain that would drop from MR to Flat (mode 2) on both CP4 (partial chain) and CP8 (4-rank tail)
            flat_tail = batch(w.cp, [0, 4, 8] if world == 8 else [0, 2, 4])
            self.assertEqual(flat_tail.exchange_mode, 2)

            def submit(ctx):
                t = NS(shape=(ctx.metadata.num_tokens, 64, 128), record_stream=lambda _: None)
                w.state.forward(t, t, t, t, t, None, None, False, ctx, scale=.1, lower_bound=-5.,
                                layout=2, save_training=False, disable_recompute=False, state_v_first=False,
                                return_intermediate_states=False, safe_gate=True, use_gate_in_kernel=True,
                                use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
                return w.state._last_window_key[1]

            w.submit(4096)
            self.assertEqual(submit(flat_tail), 6)
            w.submit(4096)
            w.switches(0)
            # P0-1: MR Normal (H=64) -> MR Range (width=32 at T=131072) changes entryStride -> 1 B2 inline switch;
            # sticky short tail stays on MR Range width=32 -> 0 additional switches!
            w.submit(131072)
            self.assertEqual(submit(flat_tail), 7)
            w.submit(131072)
            w.submit(64, mode=2)
            w.switches(1)
            self.assertEqual(w.state._last_window_key[5], 32)
            # Cross-family MR -> Flat -> MR triggers 2 more B2 switches.
            w.submit(65, mode=2)
            self.assertEqual(w.state._last_window_key[0], 2)
            w.switches(2)
            w.submit(2048)
            w.switches(3)

        # CP4 full-span T=1 (already mode 6 MR Normal) must NOT be forced onto 2-pass MR Range
        w4 = self.window(4)
        full_tail = batch(w4.cp, [0, 4])
        self.assertEqual(full_tail.exchange_mode, 6)
        w4.submit(131072)
        self.assertEqual(w4.state._last_window_key[1], 7)
        t = NS(shape=(1, 64, 128), record_stream=lambda _: None)
        w4.state.forward(t, t, t, t, t, None, None, False, full_tail, scale=.1, lower_bound=-5.,
                         layout=2, save_training=False, disable_recompute=False, state_v_first=False,
                         return_intermediate_states=False, safe_gate=True, use_gate_in_kernel=True,
                         use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
        self.assertEqual(w4.state._last_window_key[1], 6)
        w4.switches(1)

    def test_boundaries(self):
        w = self.window()
        w.submit(16384)
        old = w.state._last_window_key
        for mode, heads, train, intermediate in ((0, 64, False, False), (2, 32, False, False),
                                                 (2, 64, True, False), (2, 64, False, True)):
            tail = batch(w.cp, list(range(9)) if not mode else [0, 4, 8])
            plan = w.state._batch_protocol(tail, heads, 2, train, False, intermediate, True, True, True, True, -5.)
            self.assertEqual(plan[0] & 255, mode)
            self.assertEqual(bool(plan[1]), intermediate)
        w.cp._auto_cache, w.cp._max_cache_mb = False, 64
        w.state.mix_reserve = 64 << 20
        self.assertEqual(w.submit(1, mode=2)[0], 2)
        self.assertNotEqual(old, w.state._last_window_key)
        w.switches(1)

    def test_previous_saved_range_does_not_pin_inference(self):
        w = self.window()
        w.submit(16384, saved=True)
        self.assertEqual(w.state._last_window_key[1], 7)
        self.assertEqual(w.submit(1, mode=2)[0], 2)
        w.switches(1)

    def test_eight_gloo_ranks(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
            mp.spawn(gloo_rank, args=((Path(tmp) / "store").as_uri(),), nprocs=8)


# ==========================================================================
# Migrated from test_kcp_wave56.py
# ==========================================================================

OP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
COMMON = ROOT / "fla/ops/ascendc/common/kcp_shmem"
CSRC = ROOT / "torch_custom/fla_npu/csrc"


def _batch(cp, cuts, *, mode_override=None):
    meta = metadata.build_contiguous_metadata(cuts, rank=cp.rank, world_size=cp.world_size)
    mode = metadata._select_batch_exchange_mode(cp, cp._shmem, meta) if mode_override is None else mode_override
    return metadata.FlashKdaCpContext(cp, meta, Mock(), (0,), (0,), exchange_mode=mode)


def _gloo_arch_d_rank(rank, url):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=8, timeout=timedelta(seconds=45))
    try:
        stream = NS(npu_stream=1)
        npu = NS(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.object(torch, "npu", npu, create=True),
              patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True),
              patch.object(torch.Tensor, "record_stream"),
              patch.object(flash, "_validate_fast_inputs", return_value=(64, 0.1)),
              patch.object(flash, "_forward_input_signature", return_value=(None, [])),
              patch.object(dist, "all_reduce", side_effect=AssertionError("unexpected Gloo all_reduce")),
              patch.object(dist, "all_gather", wraps=dist.all_gather) as agree):
            for strict in (False, True):
                state = shmem._ShmemState(7, stream, torch.device("cpu"), dist.group.WORLD, range(8),
                                          exchange_mode=6, host=Mock(), supports_training_caches=True,
                                          strict_agree=strict, saved_mr_level=2)
                state.launch = Mock(return_value=(None,) * len(flash.FlashKdaCpFwdResult._fields))
                cp = shmem.FlashKdaCpSession(state, rank, 8, 64, mr_tree=True)
                # Step 0: MR Normal (T=128, H=64) -> bit7=0
                # Step 1: MR Normal (T=2048, H=64) -> same stride A-Lite 0 us -> bit7=0
                # Step 2: MR Range (T=131072, stride changes) -> B2 switch -> bit7=1
                # Step 3: MR Range (T=131072, same stride) -> steady -> bit7=0
                # Step 4: MR Normal (T=128, stride changes back) -> B2 switch -> bit7=1
                # Step 5: Flat (mode=2, T=128) -> B2 switch -> bit7=1
                # Step 6: Flat (mode=2, T=128) -> steady -> bit7=0
                # Step 7: MR Normal (T=128) -> B2 switch -> bit7=1
                seq = [
                    _batch(cp, [0, 8 * 128]),
                    _batch(cp, [0, 8 * 2048]),
                    _batch(cp, [0, 8 * 131072]),
                    _batch(cp, [0, 8 * 131072]),
                    _batch(cp, [0, 8 * 128]),
                    _batch(cp, [0, 8 * 128], mode_override=2),
                    _batch(cp, [0, 8 * 128], mode_override=2),
                    _batch(cp, [0, 8 * 128]),
                ]
                expected_reset = [False, False, True, False, True, True, False, True]
                agree.reset_mock()
                wires = []
                for ctx in seq:
                    if rank % 2:
                        ctx._protocol_cache.clear()
                    q = torch.empty(ctx.metadata.num_tokens, 64, 128, dtype=torch.bfloat16)
                    flash.flash_kda_cp(q, q, q, q, q[..., 0], layout="TND", cp_context=ctx)
                    wires.append(state.launch.call_args.args[16])
                assert [bool(w & shmem._WIRE_SWITCH_RESET) for w in wires] == expected_reset
                assert agree.call_count == (len(seq) if strict else 0)
                state.host.drain.assert_not_called()
                plans = [None] * 8
                dist.all_gather_object(plans, wires)
                assert all(p == plans[0] for p in plans)
    finally:
        dist.destroy_process_group()


class Wave56ArchD(unittest.TestCase):
    def test_abi_v5_and_host_reset_removed(self):
        api_h = (CSRC / "include/kcp_shmem/session_api.h").read_text()
        api_cpp = (CSRC / "kcp_shmem/session_api.cpp").read_text()
        fwd_h = (CSRC / "kcp_shmem/forward_host.h").read_text()
        fwd_cpp = (CSRC / "kcp_shmem/forward_host.cpp").read_text()
        self.assertIn("KCP_HOST_ABI_VERSION = 6", api_h)
        self.assertNotIn("kcp_host_reset_window", api_h)
        self.assertNotIn("kcp_host_reset_window", api_cpp)
        self.assertNotIn("resetPermitted", api_cpp)
        self.assertNotIn("ResetForward", fwd_h)
        self.assertNotIn("ResetForward", fwd_cpp)
        self.assertFalse(hasattr(shmem, "_switch_reports"))
        self.assertFalse(hasattr(shmem.HostLibrary, "reset_window"))
        fp = shmem._build_fingerprint(NS(get_device_name=lambda _: "A5"), NS(index=0), ("abi", "on"))
        self.assertEqual(fp[-1], "window-v6-decoupled")

    def test_gather_window_v5_alignment_and_zero_heap_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for header in ("acl/acl_rt.h", "aclnn/opdev/platform.h", "shmem.h"):
                (path / header).parent.mkdir(parents=True, exist_ok=True)
                (path / header).touch()
            subprocess.run(
                ["c++", "-std=c++17", "-pthread", "-shared", "-fPIC", "-I", path,
                 "-I", CSRC, "-I", CSRC / "include", "-I", ROOT / "fla/ops/ascendc/common",
                 ROOT / "tests/kcp_forward_plan.cpp", "-o", path / "plan.so"],
                check=True,
            )
            host = shmem.HostLibrary(path / "plan.so")
            self.assertEqual(host._version(), 6)
            for world in (2, 4, 8, 16, 32, 64, 128):
                for mode_name, mode_id in shmem.KCP_FORWARD_MODES.items():
                    with patch.object(shmem, "host_library", return_value=None):
                        offline = shmem.estimate_flash_kda_cp_memory_bytes(
                            world_size=world, num_heads=64, local_world_size=min(8, world),
                            max_tokens_per_rank=128, exchange_mode=mode_name,
                        )
                    with patch.object(shmem, "host_library", return_value=host):
                        native = shmem.estimate_flash_kda_cp_memory_bytes(
                            world_size=world, num_heads=64, local_world_size=min(8, world),
                            max_tokens_per_rank=128, exchange_mode=mode_name,
                        )
                    self.assertEqual(offline, native)
                    signals = (world - 1).bit_length()
                    v5_bytes = ((signals + 1) * 64 * 131072 + 64 * 65536 + 32 * 262144
                                + (5 * signals + 5) * 32)
                    v5_heap = ((v5_bytes - 1) // (2 << 20) + 2) * (2 << 20)
                    self.assertEqual(native["shmem_heap_bytes"], v5_heap - (8 << 20))
                    self.assertEqual(native["shmem_window_bytes"] % 64, 0)
                    v6_base = ((signals + 1) * 64 * 131072 + 64 * 65536 + 49152
                               + (5 * signals + 5) * 32)
                    if mode_id == 6 and world == 8:
                        self.assertEqual(native["shmem_window_bytes"] - v6_base, 448)
                    if mode_id == 6 and world == 128:
                        self.assertEqual(native["shmem_window_bytes"] - v6_base, 960)

    def test_wire_plan_bit7_and_wave_plan_bit17(self):
        self.assertEqual(shmem._WIRE_SWITCH_RESET, 1 << 7)
        tiling_h = (OP / "op_kernel/flash_kda_cp_fwd_tiling.h").read_text()
        tiling_cpp = (OP / "op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text()
        aclnn_cpp = (OP / "op_host/op_api/aclnn_flash_kda_cp_fwd.cpp").read_text()
        stable_cpp = (CSRC / "src/stable_flash_kda_cp_fwd.cpp").read_text()
        self.assertIn("kFlagSwitchReset = 1U << 17", tiling_h)
        self.assertIn("wire.switchReset() ? kFlagSwitchReset : 0U", tiling_cpp)
        self.assertIn("wirePlan.switchReset() && epoch == 1", aclnn_cpp)
        self.assertIn("exchange_mode & 0x7F", stable_cpp)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "policy"
            subprocess.run(
                ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", OP,
                 ROOT / "tests/kcp_forward_policy.cpp", "-o", exe],
                check=True,
            )
            subprocess.run([exe], check=True)

    def test_kernel_prologue_static_contracts(self):
        prologue = (OP / "op_kernel/switch_reset_prologue.h").read_text()
        entry = (OP / "op_kernel/flash_kda_cp_fwd.cpp").read_text()
        self.assertIn("__attribute__((noinline)) bool RunSwitchResetPrologue", prologue)
        self.assertIn("__attribute__((noinline)) void PropagateSwitchResetError", prologue)
        self.assertNotIn("aclshmem_barrier_all", prologue)
        self.assertNotIn("aclshmemx_barrier_all", prologue)
        self.assertIn("WaitMonotonic(", prologue)
        self.assertIn("Publish(", prologue)
        self.assertIn("kBarrierStride", prologue)
        self.assertIn("CrossCoreSetFlag<4, PIPE_MTE3>(kSwitchPrologueReady)", prologue)
        self.assertIn("CrossCoreWaitFlag<4, PIPE_MTE2>(kSwitchPrologueReady)", prologue)
        self.assertIn("CrossCoreWaitFlag<4, PIPE_MTE2>(kSwitchPrologueReady + 16U)", prologue)
        self.assertIn("DataCacheCleanAndInvalid", prologue)
        reset_fn = prologue.split("void ResetLocalControlPlane", 1)[1].split("void PropagateSwitchResetError", 1)[0]
        self.assertNotIn("window.completed", reset_fn)
        self.assertNotIn("window.barrierA", reset_fn)
        self.assertNotIn("window.barrierB", reset_fn)
        self.assertIn("RunSwitchResetPrologue(gather)", entry)
        self.assertIn("PropagateSwitchResetError(gather)", entry)
        self.assertLess(entry.index("RunSwitchResetPrologue(gather)"), entry.index("RunFamily<T>(gather, workspace)"))

    def test_a_lite_and_b2_switch_matrix(self):
        need = shmem._needs_window_switch_reset
        # key = (base_mode, alg, k_local, actual_heads, mr_r4, range_width, span, dual_bridge, waves, relay, half, r0)
        mr_n1_norm_64 = (6, shmem._NORMAL, 8, 64, False, 0, 0, False, 0, False, False, False)
        mr_n1_rng_32 = (6, shmem._RANGE, 8, 64, False, 32, 0, False, 0, False, False, False)
        mr_n1_norm_32 = (6, shmem._NORMAL, 8, 32, False, 0, 0, False, 0, False, False, False)
        local_only = (0, shmem._BASIC, 0, 0, False, 0, 0, False, 0, False, False, False)
        flat_fast = (2, shmem._FAST, 0, 0, False, 0, 0, False, 0, True, False, False)
        flat_r0 = (2, shmem._FAST, 0, 0, False, 0, 0, False, 0, True, False, True)
        flat_stream = (2, shmem._STREAM, 0, 0, False, 0, 0, False, 2, True, False, False)
        hier = (6, shmem._HIER, 8, 0, False, 0, 0, False, 0, False, False, False)
        mr_2w = (6, shmem._TWO_WAVE, 8, 64, False, 0, 0, False, 0, False, False, False)

        # First epoch / identical / local-only never reset.
        self.assertFalse(need(None, mr_n1_norm_64, 8))
        self.assertFalse(need(mr_n1_norm_64, mr_n1_norm_64, 8))
        self.assertFalse(need(mr_n1_norm_64, local_only, 8))

        # P0-1 stride-invariant A-Lite: identical per-rank entryStride is 0 us;
        # changing stripeCapacity (H=64 <-> range_width=32 or H=64 <-> H=32) MUST B2 reset!
        self.assertTrue(need(mr_n1_norm_64, mr_n1_rng_32, 8))
        self.assertTrue(need(mr_n1_rng_32, mr_n1_norm_64, 8))
        self.assertTrue(need(mr_n1_norm_64, mr_n1_norm_32, 8))
        self.assertFalse(need(mr_n1_norm_32, mr_n1_rng_32, 8))
        self.assertFalse(need(mr_n1_rng_32, mr_n1_norm_32, 8))
        # Non-divisible H % K != 0: Normal per-rank myStripe differs from Range CeilDiv -> B2 reset!
        mr_n1_norm_12 = (6, shmem._NORMAL, 8, 12, False, 0, 0, False, 0, False, False, False)
        mr_n1_rng_12 = (6, shmem._RANGE, 8, 12, False, 12, 0, False, 0, False, False, False)
        self.assertTrue(need(mr_n1_norm_12, mr_n1_rng_12, 8))

        # N=4 (CP32, K=8): shrinking span with identical stride is A-Lite (0 us);
        # growing span or changing stride triggers B2.
        n4_s4 = (6, shmem._NORMAL, 8, 64, False, 0, 0, False, 0, False, False, False)
        n4_s2 = (6, shmem._RANGE, 8, 64, False, 64, 2, False, 0, False, False, False)
        n4_s1 = (6, shmem._NORMAL, 8, 64, False, 0, 1, False, 0, False, False, False)
        n4_s2_narrow = (6, shmem._RANGE, 8, 64, False, 32, 2, False, 0, False, False, False)
        n4_r4 = (6, shmem._NORMAL, 8, 64, True, 0, 0, False, 0, False, False, False)
        n4_br = (6, shmem._NORMAL, 8, 64, False, 0, 0, True, 0, False, False, False)
        self.assertFalse(need(n4_s4, n4_s2, 32))
        self.assertFalse(need(n4_s2, n4_s1, 32))
        self.assertFalse(need(n4_s4, n4_s1, 32))
        self.assertTrue(need(n4_s4, n4_s2_narrow, 32))
        self.assertTrue(need(n4_s2_narrow, n4_s4, 32))
        self.assertTrue(need(n4_s1, n4_s2, 32))
        self.assertTrue(need(n4_s2, n4_s4, 32))
        self.assertTrue(need(n4_s1, n4_s4, 32))
        self.assertTrue(need(n4_s4, n4_r4, 32))
        self.assertTrue(need(n4_s4, n4_br, 32))

        # Cross-family / TwoWave / Stream / Hier / r0_pipeline require B2.
        for a, b in ((mr_n1_norm_64, flat_fast), (flat_fast, mr_n1_norm_64),
                     (flat_fast, flat_r0), (flat_fast, flat_stream),
                     (mr_n1_norm_64, hier), (mr_n1_norm_64, mr_2w)):
            self.assertTrue(need(a, b, 32))

    def test_multistep_state_machine_and_poison_propagation(self):
        w = kcp_helpers.Window()
        w.setUp()
        self.addCleanup(w.doCleanups)
        # MR Normal -> mode 0 (local-only) -> MR Normal: 0 B2 switches; mode 0 never sets bit 7
        w.submit(128, mode=6)
        w.submit(128, mode=0)
        self.assertEqual(w.state.launch.call_args.args[16], 0)
        w.submit(128, mode=6)
        w.switches(0)
        # MR Normal -> mode 0 -> Flat (mode 2): mode 0 preserved MR key, so Flat gets bit 7!
        w.submit(128, mode=0)
        self.assertEqual(w.state.launch.call_args.args[16], 0)
        w.submit(128, mode=2)
        self.assertTrue(w.state.launch.call_args.args[16] & shmem._WIRE_SWITCH_RESET)
        w.switches(1)
        # Completion check failure (-3 / kIncomplete) poisons session and blocks future switches.
        import torch
        w.state.host.drain.return_value = -3
        with patch.object(torch, "npu", NS(device=lambda _: nullcontext()), create=True):
            with self.assertRaisesRegex(RuntimeError, "status -3"):
                w.cp.check_completion()
        self.assertTrue(w.state._poisoned)
        w.state.host.poison.assert_called_once_with(7)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            w.submit(128, mode=6)

    def test_eight_rank_gloo_arch_d_contract(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
            mp.spawn(_gloo_arch_d_rank, args=((Path(tmp) / "store").as_uri(),), nprocs=8)


if __name__ == "__main__":
    unittest.main()
