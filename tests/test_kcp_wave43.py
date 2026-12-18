# SPDX-License-Identifier: BSD-3-Clause
"""CPU contracts for the KCP session handshake and consecutive submissions."""

from contextlib import nullcontext
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import ascendc, metadata, shmem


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
            patch.object(shmem, "_check_kcp_forward_abi", return_value=("abi", "flaKcpForwardReuseZeroTailOn")),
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
        os.environ["FLA_NPU_KCP_STRICT_AGREE"] = "1"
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
        cp = self.create(engine="rdma", exchange_mode="ptp_scan_em", multiroot=False)
        self.assertEqual(self.rounds, ["gather", "broadcast", "gather"])
        self.assertFalse(cp._mr_tree)
        self.assertTrue(cp._shmem.strict_agree)
        self.assertEqual((cp.topology_info["transport"], cp._shmem.exchange_mode), (2, 2))

    def test_budget_and_invalid_options_rejected_in_first_round(self):
        self.assertEqual(self.create()._max_cache_mb, 2560)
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
        self.submit(16384, heads=64, saved=True)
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
