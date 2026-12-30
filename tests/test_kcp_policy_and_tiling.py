# SPDX-License-Identifier: BSD-3-Clause
"""KCP forward policy, 23-Key routing, wire/native cache budgets, inference inputs, and forward planning."""
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from contextlib import nullcontext
import os
from types import SimpleNamespace as NS
import sys
from unittest.mock import patch
from itertools import product

import torch

import _kcp_test_helpers as kcp_helpers
from test_kcp_contract import ROOT, ascendc, flash, load, metadata, shmem


# ==========================================================================
# Migrated from test_kcp_wave36.py
# ==========================================================================

OP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"


def resolve(world, k, heads, cu, rank=0, mode=6, budget=None, saved=False, capacity=None,
            intermediate=False, force_fast=False):
    state = object.__new__(shmem._ShmemState)
    state.aic_cores, state.mix_reserve, state.l2_bytes = 32, 16 << 20, 0
    state.wave35b_supported = state.reuse_zero_tail = True
    state.force_fast, state.saved_mr_level = force_fast, 2
    session = SimpleNamespace(world_size=world, local_world_size=k, num_heads=capacity or heads, _mr_tree=True,
                              _mr_radix4=True, _mr_2wave=True, _max_cache_mb=budget)
    meta = metadata.build_contiguous_metadata(cu, rank=rank, world_size=world)
    batch = SimpleNamespace(metadata=meta, session=session, exchange_mode=mode)
    return state.resolve_protocol(heads, batch, save_training=saved, disable_recompute=False,
                                  return_intermediate_states=intermediate, safe_gate=True, use_gate_in_kernel=True,
                                  use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, lower_bound=-5.)


class Wave36(unittest.TestCase):
    def test_registry(self):
        source = (OP / "op_kernel/flash_kda_cp_fwd_tiling_key.h").read_text()
        keys = re.findall(r"^#define (KCP_FWD_KEY_\w+) (\d+)$", source, re.M)
        self.assertEqual([int(i) for _, i in keys], list(range(23)))
        for block in source.split("ASCENDC_TPL_UI_LIST,")[1:]:
            self.assertEqual(re.findall(r"KCP_FWD_KEY_\w+", block.split(")")[0]), [k for k, _ in keys])
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "policy"
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", OP,
                            ROOT / "tests/kcp_forward_policy.cpp", "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_fast_scan_r0_publication(self):
        cases = []
        for tokens in (128, 256):
            ranks = [resolve(8, 8, 48, [0, 8 * tokens], r, mode=2, capacity=64) for r in range(8)]
            self.assertEqual(len(set(ranks)), 1)
            wire, _, signature = ranks[0]
            self.assertEqual(wire, 0x2be4000080002)
            self.assertEqual(len(signature), shmem.PROTOCOL_WORDS)
            self.assertEqual(signature[-1], tokens == 256)
            cases.append(signature)
        self.assertEqual(cases[0][:-1], cases[1][:-1])
        self.assertNotEqual(*cases)
        for cu, saved in [([0, 32, 2048], False), ([0, 2048], True)]:
            for r in range(8):
                self.assertFalse(resolve(8, 8, 48, cu, r, mode=2, capacity=64, saved=saved)[2][-1])

    def test_flat_saved_inference_stream(self):
        for world, heads, cu, budget, force, expected in (
            (4, 64, [0, 16384], 768, False, shmem._STREAM),
            (2, 64, [0, 8192], 768, False, shmem._STREAM),
            (4, 64, [0, 16384], 768, True, shmem._FAST),
            (4, 64, [0, 16384], 64, False, shmem._FAST),
            (4, 48, [0, 16384], 768, False, shmem._FAST),
            (4, 64, [0, 32, 16384], 768, False, shmem._FAST),
            (8, 64, [0, 32768], 768, False, shmem._FAST),
        ):
            for rank in range(world):
                wire, chunks, _ = resolve(world, world, heads, cu, rank, mode=2, budget=budget,
                                          intermediate=True, force_fast=force)
                self.assertGreater(chunks, 0)
                self.assertEqual((wire >> 37) & 15, expected)
                self.assertEqual(bool(wire & (1 << 47)), expected == shmem._STREAM)
                self.assertFalse(wire & (1 << 48))

    def test_a_double_pool(self):
        for h, expected in [(66, shmem._NORMAL), (64, shmem._TWO_WAVE)]:
            wire, _, _ = resolve(8, 2, h, [0, 1024])
            self.assertEqual((wire >> 37) & 15, expected)
            self.assertEqual((wire >> 18) & 1, int(h == 64))

    def test_b_agreed_width(self):
        for saved in (False, True):
            plans = [resolve(16, 8, 96, [0, 65536 * 16], r, saved=saved) for r in range(16)]
            self.assertEqual(len(set(plans)), 1)
            wire = plans[0][0]
            self.assertEqual((wire >> 37) & 15, shmem._RANGE)
            self.assertEqual((wire >> 20) & 255, 32)
            explicit = resolve(16, 8, 96, [0, 8192 * 16], budget=768, saved=saved)[0]
            self.assertEqual((explicit >> 20) & 255, 64)

    def test_c_packed_span(self):
        for cu, span, counts in [([0, 32, 480, 512], True, [2, 1, 1, 2]), ([0, 192, 512], False, [1, 2, 1, 1])]:
            parts = [metadata.build_contiguous_metadata(cu, rank=r, world_size=4) for r in range(4)]
            self.assertEqual([p.num_segments for p in parts], counts)
            self.assertTrue(all(p.span_all_ranks_tolerant == span for p in parts))
            plans = [resolve(4, 4, 64, cu, r, mode=2)[2] for r in range(4)]
            self.assertEqual(len(set(plans)), 1)
            self.assertFalse(plans[0][11])
            self.assertEqual(plans[0][12], span)
            if not span:
                self.assertFalse(plans[0][21] & (1 << 47))

    def test_window_and_workers(self):
        wire, _, signature = resolve(8, 8, 4, [0, 4096])
        self.assertEqual(wire & 255, 2)  # H < K
        self.assertFalse(signature[2])
        self.assertEqual(signature[22], 16)  # H < W with sub-head splitting
        self.assertEqual(len(signature), 27)
        self.assertEqual(signature[21], wire)
        for world in (2, 4, 8, 16, 32):
            plans = [resolve(world, min(4, world), 32, [0, 128 * world], r) for r in range(world)]
            self.assertEqual(len(set(plans)), 1)
            self.assertEqual(plans[0][2][22], 32)
        self.assertEqual(shmem._cache_capacity(128, 32, 64 << 20, 64, True), 0)
        self.assertEqual(shmem._compute_mr_batch_heads(16384, 128, 8, workers=32, max_total_ws_mb=64), 0)
        self.assertEqual(shmem._compute_mr_batch_heads(8192, 96, 8, workers=32, max_total_ws_mb=1024), 96)

    def test_switch_sets_inline_bit_and_poisons_on_launch_failure(self):
        state = object.__new__(shmem._ShmemState)
        state.handle, state.group, state.devices = 1, object(), ("a", "b")
        state.stream, state.stream_ptr, state._submit_lock = object(), 99, threading.Lock()
        state.host = Mock()
        state.launch = Mock(side_effect=RuntimeError("switch launch failed"))
        state._flush = Mock()
        state._on_creation_stream = lambda: True
        state._poisoned, state._last_window_key = False, (1,)
        tensor = Mock()
        batch = Mock(local_cu_seqlens=tensor, partition_layout=0, front_num_seqs=0,
                     session=SimpleNamespace(world_size=2))

        def submit():
            return state._forward(tensor, tensor, tensor, tensor, tensor, None, None, False, batch, 8,
                                  scale=0.5, lower_bound=-5., layout=2, save_training=False,
                                  disable_recompute=False, state_v_first=False, return_intermediate_states=False,
                                  safe_gate=True, use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
                                  use_beta_sigmoid_in_kernel=True, agreed_protocol=(2, 0, (2,), (2,)))

        with self.assertRaisesRegex(RuntimeError, "switch launch failed"):
            submit()
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            submit()
        state.host.drain.assert_not_called()
        state.host.poison.assert_called_once_with(1)
        state.launch.assert_called_once()
        self.assertEqual(state.launch.call_args.args[16], 2 | shmem._WIRE_SWITCH_RESET)
        self.assertEqual(state._last_window_key, (1,))

    def test_low_budget_and_bounds(self):
        wire, _, _ = resolve(4, 4, 128, [0, 4 * 16384], mode=2, budget=64)
        self.assertEqual((wire >> 37) & 15, shmem._FAST)
        self.assertFalse(wire & (1 << 47))
        self.assertEqual(flash._normalize_gate(True, False, -2, None, None)[2], -2)
        for bound in (None, -1e-100, -6, 0, float("nan")):
            with self.assertRaises(ValueError):
                flash._normalize_gate(True, False, bound, None, None)


# ==========================================================================
# Migrated from test_kcp_wave43.py
# ==========================================================================

class Bootstrap(unittest.TestCase):
    def setUp(self):
        import torch
        import torch.distributed as dist

        self.group = object()
        self.host = Mock()
        self.host.plan_forward.return_value = NS(arch=3510, supports_training_caches=True)
        self.host.uid.return_value = b"uid"
        self.host.create.return_value = 7
        self.rounds = []
        self.peer = lambda signature: signature
        self.create_error = None
        npu = NS(current_device=lambda: 1, device=lambda _: nullcontext(),
                 current_stream=lambda _: NS(npu_stream=123))
        for guard in (
            patch.dict(os.environ, {}, clear=True),
            patch.object(torch, "npu", npu, create=True),
            patch.object(torch, "device", return_value=NS(index=1)),
            patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True),
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "get_rank", return_value=1),
            patch.object(dist, "get_global_rank", side_effect=lambda group, rank: 4 + rank),
            patch.object(dist, "all_gather_object", side_effect=self.gather),
            patch.object(dist, "broadcast_object_list", side_effect=self.broadcast),
            patch.object(shmem, "_control_group", return_value=self.group),
            patch.object(shmem, "_kcp_forward_libraries", return_value={}),
            patch.object(shmem, "_check_kcp_forward_abi", return_value=("abi",)),
            patch.object(shmem, "_probe_kcp_forward_caps", return_value=((True, 32, 16 << 20, 0), 2)),
            patch.object(shmem, "_probe_superpod_topology", return_value=(1, 0, 0, 0)),
            patch.object(shmem, "_register_barrier_stream"),
            patch.object(shmem, "host_library", return_value=self.host),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    def gather(self, out, value, group):
        self.assertIs(group, self.group)
        self.rounds.append("gather")
        if isinstance(value, tuple):
            signature, topo, error = value
            # Rank 1 owns physical device 0, so PE 0 is not CP rank 0.
            peer = (topo[0], 0, 1, (1, 0, 0), True) if topo else None
            out[:] = [(self.peer(signature), peer, error), value]
        else:
            out[:] = [self.create_error, value]

    def broadcast(self, packet, src, group):
        self.assertEqual(src, 5)
        self.assertIs(group, self.group)
        self.rounds.append("broadcast")

    def create(self, **kwargs):
        fields = shmem._FlashKdaCpSessionConfig.__dataclass_fields__
        config_kwargs = {k: kwargs.pop(k) for k in fields if k in kwargs}
        if config_kwargs or "engine" in kwargs or "_virtual_local_world_size" in kwargs:
            return shmem._create_flash_kda_cp_session(
                cp_group=self.group, num_heads=64,
                config=shmem._FlashKdaCpSessionConfig(**config_kwargs), **kwargs,
            )
        return shmem.create_flash_kda_cp_session(cp_group=self.group, num_heads=64, **kwargs)

    def test_prepared_handshake_enters_device_once(self):
        import torch

        with patch.object(torch.npu, "device", side_effect=[nullcontext(), RuntimeError("re-entry")]) as enter:
            self.create()
        enter.assert_called_once()
        self.assertEqual(self.rounds, ["gather", "broadcast", "gather"])

    def test_local_string_subclass_rejected_in_preflight(self):
        class LocalString(str):
            pass

        for kwargs in (dict(engine=LocalString("mte")), dict(exchange_mode=LocalString("ptp_scan_em"))):
            self.rounds.clear()
            with self.assertRaisesRegex(ValueError, "rank 1.*must be strings"):
                self.create(**kwargs)
            self.assertEqual(self.rounds, ["gather"])
        self.host.uid.assert_not_called()

    def test_socket_setup_failure_is_collective(self):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
        self.create()
        self.assertNotIn("SHMEM_UID_SOCK_IFNAME", os.environ)
        self.rounds.clear()
        self.host.uid.reset_mock()
        os.environ["GLOO_SOCKET_IFNAME"] = "eth0"
        with patch.object(os, "putenv", side_effect=OSError("socket setup failed")):
            with self.assertRaisesRegex(RuntimeError, "rank 1.*socket setup failed"):
                self.create()
        self.assertEqual(self.rounds, ["gather"])
        self.host.uid.assert_not_called()

    def test_three_rounds_saved_mr_and_overrides(self):
        cp = self.create(engine="auto", exchange_mode="hierarchical_scan", strict_agree=False,
                         multiroot=True, max_cache_mb=512)
        self.assertEqual(self.rounds, ["gather", "broadcast", "gather"])
        self.host.preflight.assert_called_once()
        config, peers, uid = self.host.create.call_args.args
        self.assertEqual((config.transport, config.exchange_mode, tuple(peers), uid), (1, 6, (1, 0), b"uid"))
        self.assertEqual(cp._shmem.saved_mr_level, 2)
        self.assertFalse(cp._shmem.strict_agree)
        self.assertEqual(cp._max_cache_mb, 512)
        self.rounds.clear()
        cp = self.create(engine="rdma", exchange_mode="ptp_scan_em", multiroot=False, strict_agree=True)
        self.assertEqual(self.rounds, ["gather", "broadcast", "gather"])
        self.assertFalse(cp._mr_tree)
        self.assertTrue(cp._shmem.strict_agree)
        self.assertEqual((cp.topology_info["transport"], cp._shmem.exchange_mode), (2, 2))

    def test_budget_and_invalid_options_rejected_in_first_round(self):
        self.assertEqual(self.create()._max_cache_mb, 5120)
        self.assertTrue(self.create()._auto_cache)
        self.assertEqual(self.create(max_cache_mb=768)._max_cache_mb, 768)
        for args in (dict(max_cache_mb=63), dict(max_cache_mb=8193),
                     dict(max_cache_mb=True), dict(engine="bad"), dict(exchange_mode="bad"),
                     dict(multiroot=1), dict(strict_agree="0")):
            self.rounds.clear()
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "rank 1"):
                self.create(**args)
            self.assertEqual(self.rounds, ["gather"])
        for mb in (64, 768, 1280, 8192):
            cp = self.create(max_cache_mb=mb)
            self.assertEqual(cp._max_cache_mb, mb)
            self.assertFalse(cp._auto_cache)

    def test_capability_and_preflight_failure_stop_before_uid(self):
        self.peer = lambda s: dict(s, supports_training_caches=False)
        with self.assertRaisesRegex(ValueError, "rank 1 supports_training_caches"):
            self.create(multiroot=True)
        self.peer = lambda s: s
        self.host.preflight.side_effect = RuntimeError("busy")
        with self.assertRaisesRegex(RuntimeError, "rank 1 device 1.*busy"):
            self.create()
        self.host.uid.assert_not_called()

    def test_uid_failure_broadcast_and_create_failure_agreement(self):
        self.host.uid.side_effect = RuntimeError("no ID")
        with self.assertRaisesRegex(RuntimeError, "bootstrap ID.*rank 1.*no ID"):
            self.create()
        self.assertEqual(self.rounds, ["gather", "broadcast"])
        self.host.create.assert_not_called()
        self.host.uid.side_effect = None
        self.create_error = "allocation failed"
        with self.assertRaisesRegex(RuntimeError, "create session.*rank 0.*allocation failed"):
            self.create()


class Window(unittest.TestCase):
    def setUp(self):
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            self.state = shmem._ShmemState(7, NS(npu_stream=42), None, object(), range(8),
                                           exchange_mode=6, host=Mock(), supports_training_caches=True,
                                           saved_mr_level=2)
        self.state._on_creation_stream = lambda: True
        self.state._flush = Mock()
        self.state.host.drain.return_value = 0
        self.state.launch = Mock(return_value="ok")
        self.cp = shmem.FlashKdaCpSession(self.state, 0, 8, 64, mr_tree=True)
        vote = patch("torch.distributed.all_reduce")
        self.vote = vote.start()
        self.addCleanup(vote.stop)
        collect = patch.object(shmem, "_reports", side_effect=lambda g, error: [error] * self.cp.world_size)
        collect.start()
        self.addCleanup(collect.stop)

    def submit(self, tokens, *, mode=6, heads=64, saved=False, packed=False, partition=0):
        total = tokens * self.cp.world_size
        cuts = [0, tokens + 32, total] if packed else [0, total]
        meta = metadata.build_contiguous_metadata(cuts, rank=0, world_size=self.cp.world_size)
        t = NS(shape=(tokens, heads, 128), record_stream=lambda _: None)
        batch = metadata.FlashKdaCpContext(self.cp, meta, t, (0,), (1,), partition_layout=partition,
                                            exchange_mode=mode)
        self.assertEqual(self.state.forward(
            t, t, t, t, t, None, None, False, batch, scale=.1, lower_bound=-5., layout=2,
            save_training=saved, disable_recompute=False, state_v_first=False,
            return_intermediate_states=False, safe_gate=True, use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True), "ok")
        return next(iter(batch._protocol_cache.values()))[2]

    def switches(self, count):
        self.state.host.drain.assert_not_called()
        self.vote.assert_not_called()
        resets = sum(bool(call.args[16] & shmem._WIRE_SWITCH_RESET)
                     for call in self.state.launch.call_args_list)
        self.assertEqual(resets, count)

    def test_explicit_cache_preserves_protocol(self):
        # At 256 tokens even the smallest budget fits the full cache.
        for mode in (0, 2, 6):
            self.cp = shmem.FlashKdaCpSession(self.state, 0, 8, 64, mr_tree=True)
            self.submit(256, mode=mode)
            automatic = self.state.launch.call_args.args[16]
            self.assertEqual(automatic >> 50, 0)
            self.assertEqual(bool(automatic & shmem._WIRE_SWITCH_RESET), mode == 6)
            base_auto = automatic & ~shmem._WIRE_SWITCH_RESET
            for mb in (64, 1280, 8192):
                self.cp = shmem.FlashKdaCpSession(self.state, 0, 8, 64, mr_tree=True, max_cache_mb=mb)
                protocol = self.submit(256, mode=mode)
                wire = self.state.launch.call_args.args[16]
                self.assertFalse(wire & shmem._WIRE_SWITCH_RESET)
                self.assertEqual((wire >> 50) + 1, mb)
                self.assertEqual(wire & ((1 << 50) - 1), base_auto)
                self.assertIn(wire, protocol)
                self.assertLess(wire, 1 << 63)

    def test_explicit_cache_changes_relay_when_full_cache_no_longer_fits(self):
        self.submit(512, mode=2)
        self.assertTrue(self.state.launch.call_args.args[16] & (1 << 47))
        self.cp = shmem.FlashKdaCpSession(self.state, 0, 8, 64, mr_tree=True, max_cache_mb=64)
        self.submit(512, mode=2)
        wire = self.state.launch.call_args.args[16]
        self.assertEqual(wire >> 50, 63)
        self.assertFalse(wire & (1 << 47))
        self.switches(1)

    def test_continuous_mr_and_strict_identity(self):
        for t in (128, 512, 2048, 512, 4096):
            strict = self.submit(t)
        self.assertNotEqual(strict, self.submit(128, packed=True))
        self.switches(0)
        # Single-node (N=1) MR Normal <-> MR Range is A-Lite causally reset-free (0 us).
        self.submit(128, saved=True)
        self.submit(512, saved=True)
        self.submit(128)
        self.switches(0)

    def test_mr_stripe_and_range_width_changes(self):
        # P0-1: MR head/range-width transitions that change physical entryStride require B2 inline switch reset.
        self.submit(128)
        self.submit(128, heads=32)
        self.switches(1)
        self.submit(128, saved=True)
        self.submit(131072, heads=64, saved=True)
        self.switches(3)
        self.submit(128, saved=True)
        self.switches(4)
        # Cross-family MR -> Flat requires B2 inline switch reset.
        self.submit(128, mode=2)
        self.switches(5)

    def test_saved_range_zero_width_is_one_full_batch(self):
        self.cp = shmem.FlashKdaCpSession(self.state, 0, 8, 64, mr_tree=True, max_cache_mb=64)
        widths = [self.submit(t, heads=8, saved=True)[5] for t in (128, 32768, 128)]
        self.assertEqual(widths, [8, 0, 8])
        self.switches(0)

    def test_stream_and_fast_scan(self):
        self.cp = shmem.FlashKdaCpSession(self.state, 0, 4, 64)
        for packed in (False, True, False):
            self.submit(512, mode=2, packed=packed)
        self.switches(2)

    def test_r0_without_wire_change(self):
        ids = [self.submit(t, mode=2, heads=48) for t in (128, 256, 128)]
        self.assertEqual(ids[0][:-1], ids[1][:-1])
        self.switches(2)

    def test_switch_launch_failure_poisons_and_preserves_key(self):
        self.submit(128)
        prior = self.state._last_window_key
        self.state.launch.side_effect = RuntimeError("switch launch failed")
        with self.assertRaisesRegex(RuntimeError, "switch launch failed"):
            self.submit(128, mode=2)
        self.assertTrue(self.state.launch.call_args.args[16] & shmem._WIRE_SWITCH_RESET)
        self.assertEqual(self.state._last_window_key, prior)
        self.state.host.poison.assert_called_once_with(7)
        self.assertEqual(self.state.launch.call_count, 2)

    def test_bad_request_then_success_then_submission_failure(self):
        self.submit(128)
        with self.assertRaisesRegex(ValueError, "partition"):
            self.submit(128, saved=True, partition=1)
        self.switches(0)
        self.assertFalse(self.state._poisoned)
        self.state.host.poison.assert_not_called()
        self.submit(512)
        self.state.launch.side_effect = RuntimeError("submission failed")
        with self.assertRaisesRegex(RuntimeError, "submission failed"):
            self.submit(128)
        self.state.host.poison.assert_called_once_with(7)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            self.submit(128)


# ==========================================================================
# Migrated from test_kcp_wave44.py
# ==========================================================================

class InferenceInputs(unittest.TestCase):
    def setUp(self):
        self.cpu = torch.device("cpu")
        for guard in (patch.dict(sys.modules, {"torch_npu": SimpleNamespace(get_npu_format=lambda x: 2)}),
                      patch.multiple(flash, _TORCH=torch, _TORCH_TENSOR=torch.Tensor,
                                     _TORCH_BF16=torch.bfloat16, _TORCH_FP32=torch.float32)):
            guard.start()
            self.addCleanup(guard.stop)

    def test_split_views(self):
        proj = torch.randn(7, 2, 513, dtype=torch.bfloat16)
        q, k, v, g, b = proj.split([128] * 4 + [1], dim=-1)
        for name, layout in flash._LAYOUT_IDS.items():
            def view(t):
                if name in ("BNSD", "NTD"):
                    t = t.transpose(0, 1)
                return t.unsqueeze(0) if layout < 2 else t
            args = tuple(map(view, (q, k, v, g, b.squeeze(-1))))
            self.assertTrue(all(not x.is_contiguous() for x in args))
            heads, _ = flash._validate_fast_inputs(layout, self.cpu, 4, 7, *args, None, None, None)
            self.assertEqual(heads, 2)
            canonical = flash._gather_bnsd_inputs(name, *args)
            for src, dst in zip(args, canonical):
                self.assertEqual(src.data_ptr(), dst.data_ptr())
            for i in (3, 4):
                bad = list(args)
                bad[i] = args[i].as_strided(args[i].shape, [0] * args[i].ndim)
                with self.assertRaisesRegex(ValueError, "non-overlapping"):
                    flash._validate_fast_inputs(layout, self.cpu, 4, 7, *bad, None, None, None)

    def test_local_starts_after_leading_continuation(self):
        meta = metadata.build_contiguous_metadata([0, 5, 6, 8], rank=1, world_size=2)
        seed = torch.randn(2, 2, 128, 128)
        aligned = flash._prepare_initial_state(seed, None, meta, 2, self.cpu)
        self.assertEqual(aligned.shape[0], 3)
        self.assertTrue(torch.equal(aligned[0], torch.zeros_like(seed[0])))
        self.assertTrue(torch.equal(aligned[1:], seed))
        for flags in (torch.ones(1, dtype=torch.bool), torch.ones((2, 1), dtype=torch.bool)):
            with self.assertRaisesRegex(ValueError, "has_initial_state"):
                flash._prepare_initial_state(seed, flags, meta, 2, self.cpu)

    def test_sparse_vk_and_empty_starts(self):
        cuts = [0, 3, 27, 28, 30, 40]
        seed = torch.randn(5, 2, 128, 128).transpose(-1, -2).contiguous()
        mask = torch.tensor([True, False, True, False, True])
        seed[~mask] = float("nan")
        for rank in range(4):
            meta = metadata.build_contiguous_metadata(cuts, rank=rank, world_size=4)
            starts = [i for i, a in enumerate(cuts[:-1]) if rank * 10 <= a < rank * 10 + 10]
            def prepare(state, flags):
                return flash._prepare_initial_state(state, flags, meta, 2, self.cpu)
            self.assertIs(prepare(seed, None), seed)
            local = seed[starts]
            if not meta.pre_num_ranks:
                self.assertIs(prepare(local, None), local)
            for src in (seed, local):
                for flags in (mask, mask[starts]):
                    with patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                         patch.object(torch.Tensor, "cpu", side_effect=AssertionError), \
                         patch.object(torch.Tensor, "tolist", side_effect=AssertionError), \
                         patch.object(torch.Tensor, "contiguous", side_effect=AssertionError):
                        got = prepare(src, flags)
                    self.assertEqual(got.shape[0], meta.num_segments)
                    for j, i in enumerate(meta.local_seg_seq_ids):
                        expected = seed[i] if i in starts and mask[i] else torch.zeros_like(seed[i])
                        self.assertTrue(torch.equal(got[j], expected))
            with self.assertRaisesRegex(ValueError, "has_initial_state"):
                prepare(seed, mask.float())
            with self.assertRaisesRegex(TypeError, "initial_state"):
                prepare(None, mask)
        self.assertTrue(seed[~mask].isnan().all())
    def test_fast_path_stream_guard_and_seed_record_stream(self):
        meta = metadata.build_contiguous_metadata([0, 5, 6, 8], rank=1, world_size=2)
        q = torch.randn(4, 2, 128, dtype=torch.bfloat16)
        k = torch.randn(4, 2, 128, dtype=torch.bfloat16)
        v = torch.randn(4, 2, 128, dtype=torch.bfloat16)
        g = torch.randn(4, 2, 128, dtype=torch.bfloat16)
        beta = torch.randn(4, 2, dtype=torch.bfloat16)
        seed = torch.randn(2, 2, 128, 128)
        mask = torch.tensor([True, False])
        session_stream = object()
        recorded = []
        dispatched = []

        def fake_record_stream(tensor, stream):
            recorded.append((tensor.data_ptr(), stream))

        class FakeShmem:
            def __init__(self, on_stream):
                self.handle = 1
                self.strict_agree = False
                self.device = torch.device("cpu")
                self.stream = session_stream
                self.supports_training_caches = False
                self._on = on_stream

            def _on_creation_stream(self):
                return self._on

            def _forward(self, *args, **kwargs):
                dispatched.append(args[-1])
                return (q,) + (None,) * (len(flash.FlashKdaCpFwdResult._fields) - 1)

        fake_npu = SimpleNamespace(
            current_device=lambda: 0,
            device=lambda d: SimpleNamespace(__enter__=lambda: None, __exit__=lambda *a: None),
            is_current_stream_capturing=lambda: False,
        )
        # 1. Wrong stream on fast path must fail BEFORE any copy_/where executes.
        bad_ctx = flash.FlashKdaCpContext(
            session=SimpleNamespace(_shmem=FakeShmem(False), num_heads=2),
            metadata=meta, local_cu_seqlens=torch.tensor([0, 1, 2, 4], dtype=torch.int32),
            pre_num_ranks_by_part=(1,), post_num_ranks_by_part=(0,), exchange_mode="hierarchical_scan",
        )
        with patch.object(torch, "npu", fake_npu, create=True), \
             patch.object(torch.Tensor, "copy_", side_effect=AssertionError("copy_ ran on wrong stream")), \
             patch.object(torch, "where", side_effect=AssertionError("where ran on wrong stream")):
            with self.assertRaisesRegex(RuntimeError, "creation stream"):
                flash.flash_kda_cp(q, k, v, g, beta, cp_context=bad_ctx, layout="TND",
                                   initial_state=seed, has_initial_state=mask)
        self.assertEqual(dispatched, [])

        # 2. Normal path must record_stream(session_stream) on BOTH original initial_state and has_initial_state.
        ok_ctx = flash.FlashKdaCpContext(
            session=SimpleNamespace(_shmem=FakeShmem(True), num_heads=2),
            metadata=meta, local_cu_seqlens=torch.tensor([0, 1, 2, 4], dtype=torch.int32),
            pre_num_ranks_by_part=(1,), post_num_ranks_by_part=(0,), exchange_mode="hierarchical_scan",
        )
        with patch.object(torch, "npu", fake_npu, create=True), \
             patch.object(torch.Tensor, "record_stream", fake_record_stream):
            flash.flash_kda_cp(q, k, v, g, beta, cp_context=ok_ctx, layout="TND",
                               initial_state=seed, has_initial_state=mask)
        self.assertIn((seed.data_ptr(), session_stream), recorded)
        self.assertIn((mask.data_ptr(), session_stream), recorded)
        self.assertEqual(len(dispatched), 1)
        self.assertIsNot(dispatched[0], seed)


# ==========================================================================
# Migrated from test_kcp_wave45.py
# ==========================================================================

native_budgets = kcp_helpers.native_budgets

class Wave45(unittest.TestCase):
    def test_full_core_first(self):
        for t, width, mb in ((16384, 64, 1166), (32768, 64, 2302),
                             (65536, 64, 4574), (131072, 32, 4574), (262144, 16, 4574)):
            actual = shmem._compute_mr_batch_heads(t, 64, 4, workers=32)
            self.assertEqual(actual, width)
            self.assertEqual((30 << 20) + actual * (t // 64) * 72704, mb << 20)
        for t, width, mb in ((16384, 128, 2302), (32768, 128, 4574),
                             (65536, 32, 2302), (131072, 32, 4574), (262144, 16, 4574)):
            actual = shmem._compute_mr_batch_heads(t, 128, 4, workers=32)
            self.assertEqual(actual, width)
            self.assertEqual((30 << 20) + actual * (t // 64) * 72704, mb << 20)
        for t in (4096, 8192, 16384, 32768, 65536):
            self.assertEqual(shmem._compute_mr_batch_heads(t, 64, 4, workers=32), 64)
        for t, mb, width in ((16384, 1280, 64), (32768, 768, 16), (32768, 512, 12),
                             (32768, 1165, 16), (32768, 1166, 32), (32768, 2560, 64), (32768, 5120, 64)):
            self.assertEqual(shmem._compute_mr_batch_heads(t, 64, 4, workers=32, max_total_ws_mb=mb), width)
        self.assertEqual(shmem._compute_mr_batch_heads(131072, 64, 4, workers=24), 24)
        self.assertEqual(shmem._compute_mr_batch_heads(131072, 64, 4, workers=22), 20)

    def test_inclusive_soft_limit_and_guarded_scratch(self):
        # 128 heads at 32K use 4544 MiB. Add 14 MiB tail and a 562 MiB reserve -> 5120 MiB exact limit.
        args = dict(reserve_bytes=562 << 20)
        self.assertEqual(shmem._compute_mr_batch_heads(32768, 128, 4, workers=32, **args), 128)
        self.assertEqual(shmem._compute_mr_batch_heads(32768, 128, 4, workers=32, guarded=True, **args), 32)
        self.assertEqual(shmem._compute_mr_batch_heads(32768, 64, 4, workers=32, max_total_ws_mb=1166, guarded=True), 16)
        self.assertEqual(shmem._compute_mr_batch_heads(32768, 64, 4, workers=32, max_total_ws_mb=1167, guarded=True), 32)

    def bootstrap(self):
        fixture = kcp_helpers.Bootstrap()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        return fixture

    def test_auto_and_explicit_limit_must_disagree(self):
        fixture = self.bootstrap()
        fixture.peer = lambda signature: dict(signature, max_cache_mb=5120)
        with self.assertRaisesRegex(ValueError, "disagree.*max_cache_mb"):
            fixture.create()
        fixture.host.uid.assert_not_called()

    def test_native_parity(self):
        fixture = self.bootstrap()
        rows, expected = [], []
        budgets = (64, 512, 768, 1165, 1166, 1280, 2560, 5120, 8192)
        shapes = list(product((16, 32, 48, 64, 96, 128), (2, 4, 8),
                              (2048, 4096, 8192, 16384, 32768, 65536, 131072),
                              ("plain", "recompute", "intermediate", "saved", "flat")))
        for mb in (None, *budgets):
            cp = fixture.create(multiroot=True, max_cache_mb=mb, exchange_mode="hierarchical_scan")
            self.assertEqual(cp._auto_cache, mb is None)
            cp.num_heads = 128
            for heads, k, tokens, mode in shapes:
                # CP2 has too few MR slots. Use CP4 with two nodes to exercise K=2 MR.
                world = k if mode == "flat" else max(4, k)
                cp.local_world_size, cp.world_size = k, world
                meta = metadata.build_contiguous_metadata([0, tokens * world], rank=1, world_size=world)
                batch = SimpleNamespace(session=cp, metadata=meta, exchange_mode=2 if mode == "flat" else 6)
                wire, chunks, sig = cp._shmem.resolve_protocol(
                    heads, batch, save_training=mode in ("recompute", "saved"),
                    disable_recompute=mode == "saved", return_intermediate_states=mode == "intermediate",
                    safe_gate=True, lower_bound=-5., use_gate_in_kernel=True,
                    use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
                mr, saved_state = mode != "flat", mode in ("intermediate", "saved")
                self.assertEqual(sig[2], mr)
                self.assertEqual(wire >> 50, mb - 1 if mb else 0)
                workers = sig[22]
                fit = min(heads, shmem._cache_capacity(tokens, workers, 16 << 20, mb, bool(chunks),
                                                       mr_heads=heads if mr else 0,
                                                       saved_state_mr=saved_state and mr))
                self.assertEqual(sig[13:16], tuple(fit >= min(heads, n) for n in (heads, workers, 2 * workers)))
                width = (wire >> 20) & 255
                self.assertEqual(width, sig[5])
                if not mr:
                    stream = (wire >> 37) & 15 == shmem._STREAM
                    width = heads if sig[13] else 0
                    if stream and not sig[13]:
                        width = 2 * workers if sig[15] else workers
                    self.assertEqual(bool(wire & (1 << 47)), stream or sig[13])
                rows.append(f"{wire} {heads} {tokens} {int(saved_state)} {int(bool(chunks))}\n")
                expected.append((fit, width))
        # Restore the compiler environment cleared by the distributed fixture.
        fixture.doCleanups()
        answers = native_budgets(rows)
        self.assertEqual(len(answers), len(expected))
        for row, actual, wanted in zip(rows, answers, expected):
            self.assertEqual(tuple(map(int, actual.split())), wanted, row)


# ==========================================================================
# Migrated from test_kcp_wave51.py
# ==========================================================================

class ForwardPlan(unittest.TestCase):
    def test_bare_cp4_and_explicit_gather(self):
        boot = kcp_helpers.Bootstrap()
        self.addCleanup(boot.doCleanups)
        boot.setUp()
        cp = boot.create()
        self.assertTrue(cp._mr_tree)
        self.assertEqual((cp._shmem.exchange_mode, cp._shmem.saved_mr_level), (6, 2))
        cp.world_size = cp.local_world_size = 4
        cp._shmem.device = "cpu"
        ctx = metadata.build_flash_kda_cp_context(None, session=cp, tokens_per_rank=128)
        self.assertEqual(ctx.exchange_mode, 6)
        wire, _, protocol = cp._shmem.resolve_protocol(
            64, ctx, save_training=False, disable_recompute=False, return_intermediate_states=False,
            safe_gate=True, lower_bound=-5., use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
        # Wave 74 [A-3]: single-node CP4 auto (multiroot=None) stays on MR (mode 6) for V2.2 speedups.
        self.assertEqual((protocol[0], protocol[2], (wire >> 37) & 0xF), (6, True, shmem._NORMAL))
        self.assertEqual(boot.rounds, ["gather", "broadcast", "gather"])
        cp_mr = boot.create(multiroot=True)
        self.assertTrue(cp_mr._mr_tree)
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
        boot = kcp_helpers.Bootstrap()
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
        plan = self.estimate(t=131072)
        # Wave 74 [A-8]: V2-aware estimator covers V2Cache3Zone (+17 pair stride + 920 KiB/worker)
        # and V2Rank0Ring (90.75 MiB at W=32) whenever V2 routing is eligible.
        v2_16k = (16 << 20) + shmem._v2_cache_3zone_workspace_bytes(64, 512, 32)
        v2_32k = (16 << 20) + shmem._v2_cache_3zone_workspace_bytes(64, 1024, 32)
        v2_64k = (16 << 20) + shmem._v2_cache_3zone_workspace_bytes(64, 2048, 32)
        self.assertEqual(self.estimate(t=16384)["workspace_bytes_est"], v2_16k)
        self.assertEqual(self.estimate(t=32768)["workspace_bytes_est"], v2_32k)
        self.assertEqual(self.estimate(t=65536)["workspace_bytes_est"], v2_64k)
        self.assertLessEqual(plan["workspace_bytes_est"], 5120 << 20)
        self.assertGreaterEqual(plan["workspace_bytes_est"], v2_64k)
        for cores, k, limit in [(32, 8, None), (22, 2, None), (24, 4, 512)]:
            fixed = (16 << 20) + cores * (448 << 10)
            ceiling = (limit or shmem._AUTO_CACHE_MB) << 20
            peak = (16 << 20) + cores * (256 << 10)
            r0_ws = (16 << 20) + shmem._v2_rank0_ring_workspace_bytes(64, cores)
            for chunks in range(1, 4097):
                width = shmem._compute_mr_batch_heads(chunks * 32, 64, k, workers=cores, max_total_ws_mb=limit)
                if width and fixed + width * shmem._prepare_bytes(chunks) <= ceiling:
                    peak = max(peak, fixed + width * shmem._prepare_bytes(chunks))
                if width and 64 * 2 > cores:
                    v2_ws = (16 << 20) + shmem._v2_cache_3zone_workspace_bytes(width, chunks, cores)
                    if v2_ws <= ceiling:
                        peak = max(peak, v2_ws)
                r0_wave = width if 0 < width < 64 else 64
                if r0_wave > 0 and r0_wave * 2 > cores and r0_wave % cores == 0 and r0_ws <= ceiling:
                    peak = max(peak, r0_ws)
            self.assertEqual(self.estimate(t=131072, aic_cores=cores, local_world_size=k,
                                           max_cache_mb=limit)["workspace_bytes_est"], peak)
        # safe_gate=False (INFER FlexMath) is V2-eligible -> Rank0Ring peak = 16 + 1 + 74.75 = 91.75 MiB;
        # TRAIN_SAVED / INFER_H use Sum64Em (V1 KcpCache32) -> 39.875 MiB.
        self.assertEqual(self.estimate(safe_gate=False)["workspace_bytes_est"], int(91.75 * (1 << 20)))
        for flags in (dict(enable_training=True, disable_recompute=True),
                      dict(return_intermediate_states=True)):
            self.assertEqual(self.estimate(**flags)["workspace_bytes_est"], int(39.875 * (1 << 20)))
        # Concrete [A-8] under-estimation guards: T=1024 H=64, T=512 H=32 (CP2 Rank 0), T=32768 H=128
        self.assertEqual(self.estimate(w=8, h=64, t=1024)["workspace_bytes_est"],
                         (16 << 20) + shmem._v2_cache_3zone_workspace_bytes(64, 32, 32))
        self.assertEqual(self.estimate(w=2, h=32, t=512, exchange_mode="ptp_scan_em")["workspace_bytes_est"],
                         (16 << 20) + shmem._v2_rank0_ring_workspace_bytes(32, 32))
        self.assertEqual(self.estimate(w=8, h=128, t=32768)["workspace_bytes_est"],
                         (16 << 20) + shmem._v2_cache_3zone_workspace_bytes(128, 1024, 32))
        # G2 [P1-1] multiple-of-8 pair ceiling boundaries (must catch (p_m8 - 1) * 2 V2 peak):
        for w, h, t, mb, exp_n in (
            (8, 64, 1024, 128, 30),
            (8, 48, 1024, 128, 30),
            (8, 48, 1536, 128, 46),
            (8, 128, 1024, 256, 30),
            (2, 64, 1024, 128, 30),
        ):
            exp_v2 = (16 << 20) + shmem._v2_cache_3zone_workspace_bytes(h, exp_n, 32)
            got = self.estimate(w=w, h=h, t=t, max_cache_mb=mb)["workspace_bytes_est"]
            self.assertEqual(got, exp_v2, f"P1-1 mismatch for {(w, h, t, mb)}")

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


if __name__ == "__main__":
    unittest.main()
