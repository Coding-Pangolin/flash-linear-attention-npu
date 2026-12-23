# SPDX-License-Identifier: BSD-3-Clause
"""CPU tests for projected inputs and per-request continuation."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_kcp_contract import flash, metadata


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
