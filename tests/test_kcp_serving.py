# SPDX-License-Identifier: BSD-3-Clause
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import ROOT, flash, metadata, shmem


class Serving(unittest.TestCase):
    def test_fp32_gate_underflow_boundary(self):
        with self.assertRaisesRegex(ValueError, "negative"):
            flash._normalize_gate(True, True, -(2.0 ** -150), None, None)
        bound = -(2.0 ** -149)
        self.assertEqual(flash._normalize_gate(True, True, bound, None, None)[2], bound)

    def test_workspace_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "workspace"
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-I", ROOT / "torch_custom/fla_npu/csrc/include",
                            ROOT / "tests/kcp_workspace.cpp", "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_group_order_backend_and_ownership(self):
        import torch
        import torch.distributed as dist
        cp, control = object(), object()
        with (patch.object(dist, "get_backend", return_value="gloo") as backend,
              patch.object(dist, "get_process_group_ranks", return_value=[2, 0]) as ranks,
              patch.object(dist, "new_group") as new, patch.object(dist, "destroy_process_group") as destroy):
            self.assertIs(shmem._control_group(cp, control), control)
            backend.return_value = "hccl"
            with self.assertRaisesRegex(ValueError, "Gloo"):
                shmem._control_group(cp, control)
            backend.return_value = "gloo"
            ranks.side_effect = [[2, 0], [0, 2]]
            with self.assertRaisesRegex(ValueError, "order"):
                shmem._control_group(cp, control)
            state = object.__new__(shmem._ShmemState)
            state.group, state.devices, state.device, state.handle = control, (0, 1), 0, 19
            state.host, state._flush = Mock(), Mock()
            session = shmem.FlashKdaCpSession(state, 0, 2, 64, control_group=control)
            with (patch.object(torch, "npu", NS(device=lambda _: nullcontext()), create=True),
                  patch.object(shmem, "_collective", side_effect=lambda g, d, p, f: f()),
                  patch.object(shmem, "_reports", return_value=[0, 0])):
                session.close()
                session.close()
            state.host.destroy.assert_called_once_with(19)
            new.assert_not_called()
            destroy.assert_not_called()

    def test_dense_and_packed_no_device_read(self):
        import torch
        state = NS(handle=1, device=torch.device("cpu"), stream=42, group=None, exchange_mode=2, strict_agree=False)
        session = shmem.FlashKdaCpSession(state, 0, 2, 64)
        fail = Mock(side_effect=AssertionError("unexpected device read"))
        npu = NS(current_stream=lambda _: 42, synchronize=fail)
        with (patch.object(torch, "npu", npu, create=True), patch.object(shmem, "_agree"),
              patch.object(torch.Tensor, "cpu", fail), patch.object(torch.Tensor, "item", fail)):
            for cu in ([0, 2, 64], (0, 2, 64), torch.tensor([0, 2, 64]), None):
                ctx = metadata.build_flash_kda_cp_context(cu, session=session, tokens_per_rank=32 if cu is None else None)
                self.assertEqual(ctx.cu_seqlens, (0, 32) if cu is None else (0, 2, 32))
            ctx = metadata.build_flash_kda_cp_context(None, session=session, tokens_per_rank=16)
            self.assertEqual(ctx.metadata.global_cu_seqlens, (0, 32))
        fail.assert_not_called()

    def test_capacity_and_epoch(self):
        state = object.__new__(shmem._ShmemState)
        state._submit_lock, state.host, state.handle = threading.Lock(), Mock(), 7
        state.host.stats.return_value = (0, 0x07fffffe, 0, 0)
        session = shmem.FlashKdaCpSession(state, 0, 2, 64)
        self.assertEqual(session.current_epoch, 0)
        self.assertEqual(session.max_safe_epoch, session.epoch_headroom)
        state.host.stats.return_value = (0x07fffffd, 0x07fffffe, 1024, 1)
        self.assertEqual(session.epoch_headroom, 1)
        for prop in ("capacity_heads", "epoch_headroom", "current_epoch", "max_safe_epoch"):
            with self.assertRaises(AttributeError):
                setattr(session, prop, 10)
        state.handle = None
        with self.assertRaisesRegex(RuntimeError, "closed"):
            _ = session.current_epoch

    def test_one_session_multiple_head_counts(self):
        state = object.__new__(shmem._ShmemState)
        state.handle, state.stream, state.stream_ptr = 7, object(), 99
        state._submit_lock, state._last_window_key, state._poisoned = threading.Lock(), None, False
        state._on_creation_stream = Mock(return_value=True)
        state.saved_mr_level, state.launch = 0, Mock(return_value="out")
        state.aic_cores, state.mix_reserve, state.l2_bytes = 32, 16 << 20, 0
        state.wave35b_supported, state.reuse_zero_tail, state.force_fast = True, True, False
        session = shmem.FlashKdaCpSession(state, 0, 2, 64)
        self.assertEqual(session.capacity_heads, 64)
        ctx = metadata.FlashKdaCpContext(session,
            metadata.build_contiguous_metadata([0, 192], rank=0, world_size=2), Mock(), (0,), (1,), exchange_mode=1)
        def run(heads):
            t = NS(record_stream=lambda _: None, shape=(96, heads, 128))
            return state.forward(t, t, t, t, t, None, None, False, ctx, scale=.1, lower_bound=-5.,
                                 layout=2, save_training=False, disable_recompute=False, state_v_first=False,
                                 return_intermediate_states=False, safe_gate=True, use_gate_in_kernel=True,
                                 use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
        state.group, state.devices, state._flush = object(), (0, 1), Mock()
        state.host = Mock()
        state.host.drain.return_value = 0
        with patch.object(shmem, "_collective", side_effect=lambda g, d, p, f: f()):
            for h in (64, 32, 8, 64):
                self.assertEqual(run(h), "out")
                self.assertEqual(state.launch.call_args.args[:2], (7, 99))
        state.host.destroy.assert_not_called()
        for h in (0, 65):
            with self.assertRaises(ValueError):
                run(h)
        self.assertEqual(state.launch.call_count, 4)
