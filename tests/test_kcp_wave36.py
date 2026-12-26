# SPDX-License-Identifier: BSD-3-Clause
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import ROOT, metadata, shmem, flash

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
