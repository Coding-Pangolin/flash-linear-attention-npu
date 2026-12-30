# SPDX-License-Identifier: BSD-3-Clause
import inspect
import sys
import unittest
from dataclasses import FrozenInstanceError
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from test_kcp_contract import ROOT, ascendc, flash, metadata, shmem
from test_kcp_host_bounds_h2d import _FakeNpuTorch
from test_kcp_layout_agnostic_routing import _make_state_and_session, _resolve


class Wave77(unittest.TestCase):
    def test_public_contract(self):
        create = shmem.create_flash_kda_cp_session
        build = metadata.build_flash_kda_cp_context
        self.assertEqual(list(inspect.signature(create).parameters),
                         "cp_group num_heads control_group max_cache_mb strict_agree".split())
        self.assertEqual(list(inspect.signature(build).parameters),
                         "cu_seqlens session partition_layout tokens_per_rank cu_seqlens_cpu".split())
        self.assertFalse(hasattr(shmem, "FlashKdaCpSessionConfig"))
        for rel in ("torch_custom/fla_npu/fla_npu/cp/__init__.py",
                    "torch_custom/fla_npu/fla_npu/ops/ascendc/__init__.py"):
            self.assertNotIn("FlashKdaCpSessionConfig", (ROOT / rel).read_text(encoding="utf-8"))
        for removed_kw in (dict(engine="mte"), dict(config=None)):
            with self.assertRaises(TypeError):
                create(cp_group=None, num_heads=8, **removed_kw)
        with self.assertRaises(TypeError):
            shmem._create_flash_kda_cp_session(cp_group=None, num_heads=8, config={})
        with self.assertRaises(FrozenInstanceError):
            shmem._FlashKdaCpSessionConfig().multiroot = False
        state = NS(handle=1, device=torch.device("cpu"), stream=42, group=None, exchange_mode=2,
                   strict_agree=False, close=Mock())
        with (patch.object(torch, "npu", NS(current_stream=lambda _: 42), create=True),
              shmem.FlashKdaCpSession(state, 0, 2, 8) as sess):
            for name in ("max_tokens_per_rank", "enable_training", "_mr_auto"):
                self.assertFalse(hasattr(sess, name))
            self.assertEqual(
                build(session=sess, partition_layout="contiguous", tokens_per_rank=32).metadata.global_cu_seqlens,
                (0, 64),
            )
            self.assertEqual(
                build([0, 16, 64], session=sess, partition_layout="contiguous").metadata.global_cu_seqlens,
                (0, 16, 64),
            )
            with self.assertRaises(NotImplementedError):
                build([0, 64], session=sess, partition_layout="zigzag")
            with self.assertRaises(NotImplementedError):
                build(session=sess, partition_layout="zigzag", tokens_per_rank=32)
            for invalid in (None, True, 0, -1):
                with self.assertRaisesRegex(ValueError, "tokens_per_rank"):
                    build(session=sess, tokens_per_rank=invalid)
        state.close.assert_called_once_with()

    def test_three_node_rank_zero_ring(self):
        with patch.object(shmem, "host_library", return_value=None):
            plan = shmem.estimate_flash_kda_cp_memory_bytes(
                world_size=6, local_world_size=2, num_heads=64, max_tokens_per_rank=64, multiroot=False)
        self.assertEqual(plan["workspace_bytes_est"] / (1 << 20), 90.75)

    def test_train_with_intermediates(self):
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            self.assertEqual(shmem._SAVED_MR_AUTO_MB, 2560)
            for level, budget in ((2, None), (2, 2560), (1, None)):
                state, sess = _make_state_and_session(world=8, k_local=8, heads=128,
                                                      saved_mr_level=level, max_cache_mb=budget)
                _, chunks, protocol, key = _resolve(state, sess, (0, 8 * 32768), heads=128, layout=0,
                                                    save_training=True, disable_recompute=False,
                                                    return_intermediate_states=True)
                self.assertGreater(chunks, 0)
                self.assertEqual(protocol[2], level == 2)
                if level == 2:
                    self.assertEqual((key, protocol[5]), (15, 32 if budget is None else 64))

    def test_scale_and_mask_format(self):
        q = torch.zeros(1, 1, 4, 128, dtype=torch.bfloat16)
        inputs = (q, q, q, q.float(), torch.zeros(1, 1, 4), None, None)
        fmt = Mock(return_value=2)
        with (patch.dict(sys.modules, {"torch_npu": NS(get_npu_format=fmt)}),
              patch.multiple(flash, _TORCH=torch, _TORCH_TENSOR=torch.Tensor,
                             _TORCH_BF16=torch.bfloat16, _TORCH_FP32=torch.float32)):
            with self.assertRaisesRegex(ValueError, "scale"):
                flash._validate_fast_inputs(0, q.device, 1, 4, *inputs, True)
            self.assertIn("scale must be finite", flash._forward_input_signature(*inputs, True, False)[1])
            fmt.side_effect = [2, RuntimeError("format failure")]
            meta = metadata.build_contiguous_metadata([0, 8], rank=0, world_size=2)
            with self.assertRaisesRegex(ValueError, "has_initial_state.*format failure"):
                flash._prepare_initial_state(torch.zeros(1, 1, 128, 128), torch.ones(1, dtype=torch.bool),
                                             meta, 1, q.device)

    def test_event_failure_precedes_copy(self):
        for n in (2, metadata._PINNED_SLOT_CAP + 1):
            fake = _FakeNpuTorch(object())
            fake.npu.Event = Mock(side_effect=RuntimeError("event creation"))
            with self.assertRaisesRegex(RuntimeError, "event creation"):
                metadata._BoundsH2DPool().transfer(tuple(range(n)), NS(type="npu"), fake.stream, fake)
            self.assertFalse(any(t.copy_calls for t in fake.device_allocs))

    def test_failed_drain_retains_pool(self):
        state = NS(handle=1, close=Mock(side_effect=RuntimeError("drain")))
        sess = shmem.FlashKdaCpSession(state, 0, 2, 8)
        sess._bounds_h2d = Mock()
        with self.assertRaisesRegex(RuntimeError, "drain"):
            sess.close()
        sess._bounds_h2d.clear.assert_not_called()

    def test_removed_kernel_paths(self):
        kernel = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel"
        for name in ("chunk_recurrence.h", "fallback/chunk32_prepare.h", "fallback/chunk32_scores.h",
                     "fallback/chunk32_state.h", "fallback/chunk_preprocess.h",
                     "arch35/chunk32_summary.h", "arch35/chunk_gemm.h"):
            self.assertFalse((kernel / name).exists(), name)
        source = "\n".join(p.read_text() for p in kernel.rglob("*.h"))
        for token in ("KCP_SHMEM_SCAN_PREPARE_RECEIVER", "KCP_SHMEM_SCAN_INVERSE_DETAIL",
                      "KCP_SHMEM_SCAN_EARLY_WU", "KCP_L1_OPT4_UDMA_MQP_BATCH",
                      "KCP_SHMEM_SCAN_L1_SUMMARY", "KCP_SHMEM_SCAN_RELEASE_DELTA",
                      "KCP_SHMEM_SCAN_SCORE_OVERLAP",
                      "GetSliceMteParallel(", "PutSliceRangeMteNoBarrier(", "TransposeHalfStateNdBf16("):
            self.assertNotIn(token, source)
        self.assertNotIn("directRelay", (kernel / "forward_schedule.h").read_text())

    def test_load_view_rows_strided_sync(self):
        source = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/window_forward_vector.h").read_text()
        start = source.index("::LoadViewRows(")
        end = source.index("::BindTaskVarlen(", start)
        body = source[start:end]
        self.assertIn("dimStride > 1 && dimStride - 1 <= 0xffffffffU / sizeof(Elem)", body)
        self.assertIn("dst[i * Cols], src[offset + i * tokenStride]", body)
        barrier_pos = body.index("AscendC::PipeBarrier<PIPE_ALL>();")
        scalar_pos = body.index("src.GetValue(")
        self.assertLess(barrier_pos, scalar_pos)
        self.assertIn("DataCacheCleanAndInvalid<Elem, AscendC::CacheLine::ENTIRE_DATA_CACHE", body[barrier_pos:scalar_pos])
