# SPDX-License-Identifier: BSD-3-Clause
"""Consecutive MR launches, including padded short chains on real CPU Gloo."""
from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import ascendc, flash, metadata, shmem
import test_kcp_wave43 as wave43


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
        w = wave43.Window()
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
