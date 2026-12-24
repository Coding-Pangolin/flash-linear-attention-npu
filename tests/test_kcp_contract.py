"""Independent numerical, scheduling and measurement checks for KDA CP."""
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ref = load("kcp_reference", "tests/atk/flash_kda_cp_fwd/reference.py")
test_package = ModuleType("_kcp_contract")
test_package.__path__ = []
sys.modules[test_package.__name__] = test_package
package = ModuleType("_kcp_contract.cp")
package.__path__ = []
sys.modules[package.__name__] = package
ops = ModuleType("_kcp_contract.ops")
ops.__path__ = []
sys.modules[ops.__name__] = ops
ascendc = ModuleType("_kcp_contract.ops.ascendc")
sys.modules[ascendc.__name__] = ascendc
_CP = "torch_custom/fla_npu/fla_npu/cp"
shmem = load("_kcp_contract.cp.session", f"{_CP}/session.py")
metadata = load("_kcp_contract.cp.context", f"{_CP}/context.py")
flash = load("_kcp_contract.cp.kda", f"{_CP}/kda.py")


class KcpContractTests(unittest.TestCase):
    def test_shmem_bootstrap_keeps_local_error_when_status_exchange_times_out(self):
        exchange_error = RuntimeError("control group timed out")

        def initialize():
            raise RuntimeError("SHMEM init returned -4")

        with patch.object(shmem, "_reports", side_effect=exchange_error):
            detail = r"initialize.*Local operation failed with SHMEM init returned -4"
            with self.assertRaisesRegex(RuntimeError, detail) as caught:
                shmem._collective(object(), [("host", 0)], "initialize", initialize)
        self.assertIs(caught.exception.__cause__, exchange_error)

    def test_named_shmem_session_owns_the_forward_window(self):
        import torch

        calls = []
        uid = bytes([7])
        stream = SimpleNamespace(npu_stream=108)
        device = SimpleNamespace(index=3)
        group = object()

        def op(name):
            def call(*args):
                calls.append((name, args))
                return {"_kcp_fwd": "out"}.get(name, 0)
            return call

        import torch.distributed as dist

        stable = SimpleNamespace(
            _nowait_allowed=lambda: False, _op=op, _barrier_stream_fn=lambda: lambda index: calls.append(("flush", (index,))),
        )
        host = SimpleNamespace(
            preflight=op("preflight"), uid=lambda: (calls.append(("uid", ())) or uid),
            plan_forward=lambda config: SimpleNamespace(arch=3510, supports_training_caches=True),
            create=lambda *args: (calls.append(("create", args)) or 11),
            seal=op("seal"), drain=op("drain"), poison=op("poison"), destroy=op("destroy"),
        )
        npu = SimpleNamespace(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.object(torch, "npu", npu, create=True),
              patch.object(ascendc, "_stable", stable, create=True),
              patch.object(shmem, "_register_barrier_stream"),
              patch.object(shmem, "host_library", return_value=host),
              patch.object(shmem, "_collective", side_effect=lambda _, devices, phase, run: run()),
              patch.object(shmem, "_reports", return_value=[0, 0]),
              patch.object(dist, "get_global_rank", return_value=6) as global_rank,
              patch.object(dist, "broadcast_object_list") as broadcast):
            state = shmem.open_shmem_session(
                device, 1, group, ("host:1", "host:3"), heads=32, transport=1,
                rank_to_pe=(1, 0), exchange_mode=2,
            )
            global_rank.assert_called_once_with(group, 1)
            broadcast.assert_called_once_with([uid], src=6, group=group)
            self.assertTrue(state.supports_training_caches)
            batch = SimpleNamespace(
                local_cu_seqlens=SimpleNamespace(record_stream=lambda _: None),
                pre_num_ranks_by_part=(1,), post_num_ranks_by_part=(0,),
                partition_layout=0, front_num_seqs=0, exchange_mode=2,
                session=shmem.FlashKdaCpSession(state, 1, 2, 32), _protocol_cache={},
                metadata=metadata.build_contiguous_metadata([0, 192], rank=1, world_size=2),
            )
            tensor = SimpleNamespace(record_stream=lambda _: None, shape=(1, 96, 32, 128))
            self.assertEqual(state.forward(
                tensor, tensor, tensor, tensor, tensor, tensor, None, False, batch,
                scale=0.25, lower_bound=-5.0, layout=1, save_training=True, disable_recompute=True,
                state_v_first=True, return_intermediate_states=False, safe_gate=True, use_gate_in_kernel=True,
                use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=True,
            ), "out")
            with patch.object(host, "drain", side_effect=RuntimeError("stream drain timed out")):
                with self.assertRaisesRegex(RuntimeError, "stream drain timed out"):
                    state.close()
                self.assertEqual(state.handle, 11)
            state.close()
            state.close()

        self.assertEqual([name for name, _ in calls], [
            "preflight", "uid", "create", "_kcp_fwd", "seal", "flush", "poison",
            "seal", "flush", "drain", "destroy",
        ])
        launch = calls[3][1]
        self.assertEqual(launch[:2], (11, 108))
        self.assertIs(launch[9], batch.local_cu_seqlens)
        self.assertEqual(launch[10:12], ((1,), (0,)))
        self.assertEqual(launch[-9:], (True, True, True, False, True, False, True, True, 3))

    def test_forward_gloo_agreement_reports_only_on_error_or_mismatch(self):
        import torch
        import torch.distributed as dist

        def gather(peers, local, *, group):
            self.assertEqual(local.dtype, torch.int64)
            self.assertEqual(local.ndim, 1)
            self.assertEqual(local.numel(), 10 + shmem.PROTOCOL_WORDS)
            peers[0].copy_(local)
            peers[1].copy_(local)
            if mismatch:
                peers[1][-1] += 1

        group = object()
        mismatch = False
        with (patch.object(dist, "get_backend", return_value="gloo"),
              patch.object(dist, "get_world_size", return_value=2),
              patch.object(dist, "all_gather", side_effect=gather) as collect,
              patch.object(flash, "_agree") as diagnose):
            with torch.inference_mode():
                flash._agree_forward(group, (-0.0, False, 17, -2.5), None)
            diagnose.assert_not_called()
            self.assertEqual(collect.call_args.args[1].tolist()[:4], [0, 0, 0, 17])
            mismatch = True
            flash._agree_forward(group, (0.5, False, 17, -2.5), None, batch_id=4, exchange_mode=2, save_policy=1)
            diagnose.assert_called_once_with(group, (4, 2, 1, None, (0.5, False, 17, -2.5)), None)
            diagnose.reset_mock()
            mismatch = False
            flash._agree_forward(group, None, "")
            diagnose.assert_called_once_with(group, (0, 0, 0, None, None), "")

    def test_gather_layouts_preserve_logical_qkv_values(self):
        import torch

        canonical = torch.arange(3 * 5 * 128).reshape(1, 3, 5, 128)
        beta = canonical[..., 0].contiguous()
        torch.testing.assert_close(flash._gather_bnsd_inputs("BNSD", *(canonical,) * 4, beta)[0], canonical)
        bsnd = canonical.transpose(1, 2).contiguous()
        gate = bsnd.squeeze(0)
        for layout in ("BSND", "TND", "NTD"):
            with self.subTest(layout=layout):
                view = bsnd
                raw_gate = bsnd
                raw_beta = beta.transpose(1, 2).contiguous()
                if layout != "BSND":
                    raw_gate = gate if layout == "TND" else canonical.squeeze(0)
                    raw_beta = raw_beta.squeeze(0) if layout == "TND" else beta.squeeze(0)
                    backing = torch.empty((*raw_gate.shape[:-1], 2 * 128 + 1), dtype=raw_gate.dtype)
                    view = backing[..., 1::2]
                    view.copy_(raw_gate)
                    self.assertGreater(view.stride(-1), 1)
                    self.assertGreater(view.storage_offset(), 0)
                result = flash._gather_bnsd_inputs(layout, view, view, view, raw_gate, raw_beta)
                self.assertEqual(result[0].untyped_storage().data_ptr(), view.untyped_storage().data_ptr())
                self.assertEqual(result[0].storage_offset(), view.storage_offset())
                for actual in result[:4]:
                    torch.testing.assert_close(actual, canonical)
                torch.testing.assert_close(result[-1], beta)

    def test_named_batch_uses_global_mode_and_local_counts(self):
        import torch

        stream = object()
        group = object()
        state = SimpleNamespace(handle=1, device=torch.device("cpu"), stream=stream, group=group,
                                gather=True, exchange_mode=2, strict_agree=False)
        npu = SimpleNamespace(current_stream=lambda _: stream)
        session = shmem.FlashKdaCpSession(state, 0, 4, 8)
        with (patch.object(torch, "npu", npu, create=True), patch.object(shmem, "_agree")):
            scan = metadata.build_flash_kda_cp_context([0, 8, 32], session=session)
            local = metadata.build_flash_kda_cp_context([0, 8, 16, 24, 32], session=session)
        self.assertEqual((scan.exchange_mode, local.exchange_mode), (2, 0))
        self.assertEqual((scan.batch_id, local.batch_id), (1, 2))
        self.assertEqual(scan.local_cu_seqlens.tolist(), [0, 8])
        self.assertEqual(scan.pre_num_ranks_by_part.tolist(), [0])
        self.assertEqual(scan.post_num_ranks_by_part.tolist(), [0])
        self.assertFalse(hasattr(scan, "cp_meta"))

    def test_reserved_mode_is_rejected_collectively(self):
        import torch.distributed as dist

        def gather(reports, value, **_):
            reports[0] = value
            reports[1] = (None, NotImplementedError("zigzag is reserved"))

        with (patch.object(dist, "get_world_size", return_value=2),
              patch.object(dist, "all_gather_object", side_effect=gather),
              self.assertRaisesRegex(NotImplementedError, "rank 1: zigzag is reserved")):
            shmem._agree(object(), (0, 8))

    def test_context_cpu_mirror_validates_device_descriptor_without_readback(self):
        import torch

        # A meta tensor has a descriptor but cannot be copied to CPU.
        boundaries = torch.empty(3, device="meta", dtype=torch.int32)
        self.assertEqual(metadata._context_cpu_boundaries(boundaries, [0, 8, 32]), (0, 8, 32))
        with self.assertRaisesRegex(ValueError, "same length"):
            metadata._context_cpu_boundaries(boundaries, [0, 32])
        with self.assertRaisesRegex(ValueError, "INT32 or INT64"):
            metadata._context_cpu_boundaries(boundaries.float(), [0, 8, 32])

    def test_context_rejects_mismatched_cpu_mirror_collectively(self):
        import torch
        import torch.distributed as dist

        stream = object()
        state = SimpleNamespace(handle=1, gather=True, group=object(), stream=stream,
                                device=torch.device("cpu"), strict_agree=True)
        session = shmem.FlashKdaCpSession(state, 0, 2, 8)

        def exchange(reports, value, *, group):
            self.assertIs(group, state.group)
            reports[:] = [value, ((0, 8, 32), None)]

        with (patch.object(torch, "npu", SimpleNamespace(current_stream=lambda _: stream), create=True),
              patch.object(dist, "get_world_size", return_value=2),
              patch.object(dist, "all_gather_object", side_effect=exchange) as gather):
            primary = torch.tensor([0, 8, 32], dtype=torch.int64)
            with self.assertRaisesRegex(ValueError, "rank 0: cu_seqlens_cpu must match CPU cu_seqlens"):
                metadata.build_flash_kda_cp_context(primary, session=session, cu_seqlens_cpu=[0, 12, 32])
            self.assertEqual(session._batch_id, 0)
            state.exchange_mode = 2
            batch = metadata.build_flash_kda_cp_context(primary, session=session, cu_seqlens_cpu=[0, 8, 32])
            self.assertEqual((batch.batch_id, batch.cu_seqlens), (1, (0, 8, 16)))
            self.assertEqual(gather.call_count, 2)

    def test_gather_layout_rejects_overlapping_qkv_view(self):
        import torch

        gate = torch.zeros(3, 5, 128)
        overlapped = gate.as_strided((3, 5, 128), (640, 64, 1))
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            flash._gather_bnsd_inputs("NTD", overlapped, gate, gate, gate, gate[..., 0].contiguous())

    def test_public_forward_uses_batch_context_and_default_bsnd(self):
        import torch

        stream = object()
        offsets = torch.tensor([0, 5], dtype=torch.int32)
        pre = torch.tensor([0], dtype=torch.int64)
        post = torch.tensor([1], dtype=torch.int64)
        output = object()
        state = SimpleNamespace(handle=1, device=torch.device("cpu"), stream=stream, group=object(),
                                exchange_mode=2, supports_training_caches=True, strict_agree=True, _poisoned=False,
                                _on_creation_stream=lambda: True, _submit_lock=nullcontext(),
                                _batch_protocol=lambda *_: (2, 0, (1,), (1,)))

        def launch(q, k, v, gate, beta, alpha, bias, save_final, batch, heads,
                   scale, lower_bound, layout, save_training, disable_recompute, state_v_first,
                   return_intermediate_states, safe_gate, use_gate_in_kernel, use_qk_l2norm_in_kernel,
                   use_beta_sigmoid_in_kernel, agreed, initial_state):
            self.assertEqual(q.shape, (1, 5, 3, 128))
            self.assertEqual(beta.shape, (1, 5, 3))
            self.assertEqual(q.data_ptr(), features.data_ptr())
            self.assertEqual(layout, 1)
            self.assertFalse(save_final)
            self.assertEqual(scale, 0.071)
            self.assertEqual(lower_bound, -2.5 if use_gate_in_kernel else 0.0)
            self.assertEqual(alpha is not None, use_gate_in_kernel)
            self.assertIs(batch.local_cu_seqlens, offsets)
            self.assertIs(batch.pre_num_ranks_by_part, pre)
            self.assertIs(batch.post_num_ranks_by_part, post)
            self.assertFalse(q.requires_grad)
            caches = (None,) * 14
            if save_training:
                caches = (output,) * 3 + (output if disable_recompute else None,) * 6 + (output,) * 5
            if return_intermediate_states:
                caches = (*caches[:8], output, *caches[9:])
            return (output, None, *caches)

        def prepare(device, heads, tokens, *inputs, allow_strided_inputs):
            self.assertEqual((heads, tokens), (3, 5))
            self.assertTrue(allow_strided_inputs)
            self.assertEqual(inputs[0].shape, (1, 3, 5, 128))
            return inputs[:-2], inputs[-2]

        state._forward = launch
        session = shmem.FlashKdaCpSession(state, 0, 2, 8)
        context = metadata.FlashKdaCpContext(
            session, SimpleNamespace(num_tokens=5), local_cu_seqlens=offsets, pre_num_ranks_by_part=pre,
            post_num_ranks_by_part=post, exchange_mode=2, batch_id=4,
        )
        features = torch.zeros(1, 5, 3, 128)
        beta = torch.zeros(1, 5, 3)
        npu = SimpleNamespace(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.dict(os.environ, {}, clear=False),
              patch.object(torch, "npu", npu, create=True),
              patch.object(flash, "_prepare_inputs", side_effect=prepare),
              patch.object(flash, "_agree_forward") as agree,
              patch.object(state, "_forward", wraps=launch) as forward):
            result = flash.flash_kda_cp(*(features,) * 4, beta, cp_context=context, scale=0.071)
        self.assertEqual(result, (output, None, *(None,) * 14))
        self.assertEqual(result._fields, (
            "out", "final_state", "H0", "aqk", "akk", "gk", "w", "qg", "kg", "v_new", "h",
            "q_hat", "k_hat", "q_rstd", "k_rstd", "beta_eff",
        ))
        self.assertIs(forward.call_args.args[8], context)
        self.assertFalse(forward.call_args.args[19])
        self.assertFalse(forward.call_args.args[20])
        agree.assert_called_once_with(state.group, (0.071, False, 3, 0.0, 1 << 9), None,
                                     batch_id=4, exchange_mode=2, save_policy=0, protocol_id=(1,))
        raw = dict(use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                   use_gate_in_kernel=True, safe_gate=True)
        features.requires_grad_()
        with (patch.dict(os.environ, {}, clear=False),
              torch.enable_grad(), patch.object(torch, "npu", npu, create=True),
              patch.object(flash, "_prepare_inputs", side_effect=prepare),
              patch.object(flash, "_agree_forward") as agree):
            for disabled in (False, True):
                training = flash.flash_kda_cp(*(features,) * 4, beta, A_log=torch.zeros(3), cp_context=context,
                                               scale=0.071, lower_bound=-2.5, disable_recompute=disabled, **raw)
                self.assertIs(training.H0, output)
                self.assertIs(training.beta_eff, output)
                self.assertIs(training.w, output if disabled else None)
                self.assertEqual(agree.call_args.kwargs["save_policy"], 2 if disabled else 1)
            with torch.inference_mode():
                inference = flash.flash_kda_cp(*(features,) * 4, beta, A_log=torch.zeros(3), cp_context=context,
                                                scale=0.071, lower_bound=-2.5, disable_recompute=False, **raw)
            self.assertTrue(all(cache is None for cache in inference[2:]))
            self.assertEqual(agree.call_args.kwargs["save_policy"], 0)
            with torch.inference_mode():
                diagnostic = flash.flash_kda_cp(*(features,) * 4, beta, A_log=torch.zeros(3), cp_context=context,
                                               scale=0.071, lower_bound=-2.5, state_v_first=True,
                                               return_intermediate_states=True, **raw)
            self.assertIs(diagnostic.h, output)
            self.assertIsNone(diagnostic.H0)
            self.assertEqual(agree.call_args.args[1][-1], (1 << 9) | 223)
        state.exchange_mode = 2
        with (torch.enable_grad(), patch.object(torch, "npu", npu, create=True),
              patch.object(flash, "_prepare_inputs", side_effect=prepare),
              patch.object(flash, "_agree_forward") as agree):
            for disabled in (False, True):
                scan_train = flash.flash_kda_cp(*(features,) * 4, beta, A_log=torch.zeros(3), cp_context=context,
                                                scale=0.071, lower_bound=-2.5, disable_recompute=disabled, **raw)
                self.assertIs(scan_train.H0, output)
                self.assertIs(scan_train.w, output if disabled else None)
                self.assertEqual(agree.call_args.kwargs["save_policy"], 2 if disabled else 1)
        state.supports_training_caches = False
        with (torch.enable_grad(), patch.object(torch, "npu", npu, create=True),
              patch.object(flash, "_prepare_inputs", side_effect=prepare),
              patch.object(flash, "_agree_forward", side_effect=NotImplementedError("collective cache rejection")) as agree,
              patch.object(state, "_forward") as forward):
            with self.assertRaisesRegex(NotImplementedError, "collective cache rejection"):
                flash.flash_kda_cp(*(features,) * 4, beta, A_log=torch.zeros(3), cp_context=context)
            self.assertIn("require Ascend 950", str(agree.call_args.args[2]))
            forward.assert_not_called()
        state.supports_training_caches = True
        with (patch.dict(os.environ, {}, clear=False),
              patch.object(torch, "npu", npu, create=True),
              patch.object(flash, "_agree_forward", side_effect=ValueError("collective rejection")) as agree,
              patch.object(state, "_forward") as forward):
            with self.assertRaisesRegex(ValueError, "collective rejection"):
                flash.flash_kda_cp(*(features,) * 4, beta, A_log=torch.zeros(3), cp_context=context,
                                    use_gate_in_kernel=1)
            self.assertIn("flags must be bool", agree.call_args.args[2])
            with self.assertRaisesRegex(ValueError, "collective rejection"):
                flash.flash_kda_cp(*(features,) * 4, beta, cp_context=context, **raw)
            self.assertIn("lower_bound is required", agree.call_args.args[2])
            forward.assert_not_called()
        npu.is_current_stream_capturing = lambda: True
        with (patch.dict(os.environ, {}, clear=False),
              patch.object(torch, "npu", npu, create=True),
              patch.object(flash, "_agree_forward") as agree,
              patch.object(state, "_forward") as forward):
            agree.side_effect = NotImplementedError("collective capture rejection")
            with self.assertRaisesRegex(NotImplementedError, "collective capture rejection"):
                flash.flash_kda_cp(*(features,) * 4, beta, A_log=torch.zeros(3), cp_context=context)
        self.assertIsInstance(agree.call_args.args[2], NotImplementedError)
        forward.assert_not_called()

    def test_public_forward_fast_path_skips_gloo_agreement(self):
        import torch

        stream = object()
        output = torch.zeros(5, 3, 128, dtype=torch.bfloat16)
        offsets = torch.tensor([0, 5], dtype=torch.int32)
        pre = torch.tensor([1], dtype=torch.int64)
        post = torch.tensor([2], dtype=torch.int64)
        qkv = torch.zeros(5, 3, 128, dtype=torch.bfloat16)
        gate = torch.zeros(5, 3, 128, dtype=torch.float32)
        beta = torch.zeros(5, 3, dtype=torch.float32)
        alpha = torch.zeros(3, dtype=torch.float32)
        bias = torch.zeros(3, 128, dtype=torch.float32)
        state = SimpleNamespace(
            handle=7, device=qkv.device, stream=stream, group=object(), _on_creation_stream=lambda: True,
            exchange_mode=2, supports_training_caches=True, strict_agree=False,
        )
        captured = {}

        def launch(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return (output, None, *(None,) * 14)

        state._forward = launch
        session = shmem.FlashKdaCpSession(state, 1, 4, 8)
        context = metadata.FlashKdaCpContext(
            session, SimpleNamespace(num_tokens=5), local_cu_seqlens=offsets,
            pre_num_ranks_by_part=pre, post_num_ranks_by_part=post, exchange_mode=2, batch_id=1,
        )
        npu = SimpleNamespace(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.dict(os.environ, {}, clear=False),
              patch.object(torch, "npu", npu, create=True),
              patch.dict(sys.modules, {"torch_npu": SimpleNamespace(get_npu_format=lambda _: 0)}),
              patch.object(flash, "_agree_forward", side_effect=AssertionError("should not call Gloo")) as agree,
              torch.inference_mode()):
            result = flash.flash_kda_cp(
                qkv, qkv, qkv, gate, beta, A_log=alpha, dt_bias=bias, cp_context=context,
                scale=128 ** -0.5, layout="TND", use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True, use_qk_l2norm_in_kernel=True,
                safe_gate=True, lower_bound=-5.0,
            )
        agree.assert_not_called()
        self.assertIs(result.out, output)
        self.assertEqual(captured["args"][12], 2)
        self.assertEqual(captured["args"][11], -5.0)
        self.assertTrue(captured["args"][18])
        self.assertTrue(captured["args"][17])


    def test_gate_modes_and_local_chunk_entry_reference(self):
        import torch

        rng = torch.Generator().manual_seed(321)
        q, k, v, raw = (torch.randn(1, 1, 70, 128, generator=rng).double() for _ in range(4))
        beta = torch.randn(1, 1, 70, generator=rng).double()
        alpha = torch.tensor([0.3], dtype=torch.float64)
        raw[:, :, ::7] = 110
        activated = -alpha.exp().view(1, 1, 1, 1) * torch.nn.functional.softplus(raw)
        expected = ref.reference(q, k, v, raw, beta, A_log=alpha, lower_bound=None)
        precomputed = ref.reference(q, k, v, activated, beta, use_gate_in_kernel=False)
        qhat = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        khat = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        passthrough = ref.reference(qhat, khat, v, activated, beta.sigmoid(), use_gate_in_kernel=False,
                                    use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False)
        for candidate in (precomputed, passthrough):
            for actual, golden in zip(candidate, expected):
                torch.testing.assert_close(actual, golden, atol=0, rtol=0)
        _, _, chunks = ref.packed_shard_reference(
            q, k, v, activated, beta, A_log=None, use_gate_in_kernel=False,
            cu_seqlens=(0, 70), start=3, end=70, return_h=True,
        )
        _, initial = ref.reference(q[:, :, :3], k[:, :, :3], v[:, :, :3], activated[:, :, :3],
                                   beta[:, :, :3], use_gate_in_kernel=False)
        torch.testing.assert_close(chunks[0], initial[0], atol=0, rtol=0)
        self.assertEqual(chunks.shape, (3, 1, 128, 128))
        self.assertTrue(chunks.isfinite().all())
        self.assertFalse(torch.equal(chunks, chunks.transpose(-1, -2)))

    def test_public_forward_requires_cp_context_and_rejects_legacy_keywords(self):
        with self.assertRaisesRegex(TypeError, "required keyword-only argument: 'cp_context'"):
            flash.flash_kda_cp(None, None, None, None, None)
        for keyword in ("plan", "context"):
            with self.assertRaisesRegex(TypeError, f"unexpected keyword argument '{keyword}'"):
                flash.flash_kda_cp(None, None, None, None, None, cp_context=None, **{keyword: None})

    def test_packed_oracle_keeps_one_state_per_local_segment(self):
        import torch
        generator = torch.Generator().manual_seed(32)
        q, k, v, g = (torch.randn(1, 1, 10, 128, generator=generator) for _ in range(4))
        beta = torch.randn(1, 1, 10, generator=generator)
        a = torch.zeros(1)
        args = (q, k, v, g, beta)
        first, first_state = ref.reference(*(x[:, :, :6] for x in args), A_log=a)
        second, mid_state = ref.reference(*(x[:, :, 6:8] for x in args), A_log=a)
        result, states = ref.packed_shard_reference(*args, A_log=a, cu_seqlens=[0, 6, 10], start=5, end=8)
        torch.testing.assert_close(result, torch.cat((first[:, 5:], second), dim=1), rtol=0, atol=0)
        torch.testing.assert_close(states, torch.cat((first_state, mid_state)), rtol=0, atol=0)

    def test_prefix_matrix_orientation_and_composition_order(self):
        import torch
        a = torch.zeros(4, 1, 128, 256)
        a[:, 0, :, 128:] = torch.eye(128)
        a[0, 0, :2, :2] = torch.tensor([[1., 2.], [3., 4.]])
        a[1, 0, :2, 128:130] = torch.tensor([[1., 1.], [0., 1.]])
        a[2, 0, :2, 128:130] = torch.tensor([[1., 0.], [1., 1.]])
        torch.testing.assert_close(ref.merge_reference(a, 2)[0, :2, :2],
                                   torch.tensor([[4., 6.], [3., 4.]], dtype=torch.float64))
        torch.testing.assert_close(ref.merge_reference(a, 3)[0, :2, :2],
                                   torch.tensor([[4., 6.], [7., 10.]], dtype=torch.float64))

    def test_ordered_prefix_is_exclusive_and_noncommutative(self):
        import torch
        a = torch.zeros(3, 1, 128, 256)
        a[:, 0, :, 128:] = torch.eye(128)
        a[0, ..., :128] = 2
        a[1, ..., :128] = 3
        a[1, ..., 128:] *= 4
        self.assertTrue(torch.equal(ref.merge_reference(a, 0), torch.zeros(1, 128, 128)))
        self.assertTrue(torch.all(ref.merge_reference(a, 1) == 2))
        self.assertTrue(torch.all(ref.merge_reference(a, 2) == 11))
        self.assertTrue(torch.all(ref.merge_reference(a[[1, 0, 2]], 2) == 5))

    def test_shard_continuation_and_gradients_equal_full_recurrence(self):
        import torch
        torch.manual_seed(7)
        q, k, v, g = [torch.randn(1, 1, 5, 128, requires_grad=True) for _ in range(4)]
        beta = torch.randn(1, 1, 5, requires_grad=True)
        a = torch.zeros(1, requires_grad=True)
        full, state = ref.reference(q, k, v, g, beta, A_log=a)
        front, h0 = ref.reference(q[:, :, :2], k[:, :, :2], v[:, :, :2],
                                 g[:, :, :2], beta[:, :, :2], A_log=a)
        back, final = ref.reference(q[:, :, 2:], k[:, :, 2:], v[:, :, 2:],
                                   g[:, :, 2:], beta[:, :, 2:], A_log=a, initial_state=h0)
        split = torch.cat((front, back), dim=1)
        torch.testing.assert_close(split, full, rtol=0, atol=0)
        torch.testing.assert_close(final, state, rtol=0, atol=0)
        leaves = (q, k, v, g, beta, a)
        for left, right in zip(torch.autograd.grad(full.sum(), leaves, retain_graph=True),
                               torch.autograd.grad(split.sum(), leaves)):
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)

    def test_bt32_cache_matrices_reproduce_boundary_state_and_gradients(self):
        for scale, lower_bound in ((None, -5.0), (0.071, -2.5)):
            with self.subTest(scale=scale, lower_bound=lower_bound):
                self._check_bt32_cache_matrices(scale, lower_bound)

    def _check_bt32_cache_matrices(self, scale, lower_bound):
        import torch

        rng = torch.Generator().manual_seed(119)

        def sample(shape):
            return torch.randn(shape, dtype=torch.float64, generator=rng)

        q, k, v = [sample((1, 2, 33, 128)).requires_grad_() for _ in range(3)]
        gate = (sample(q.shape) * 0.25 - 4).requires_grad_()
        beta = sample(q.shape[:-1]).requires_grad_()
        a = (sample((2,)) * 0.2).requires_grad_()
        bias = (sample((2, 128)) * 0.1).requires_grad_()
        h0 = (sample((1, 2, 128, 128)) * 0.1).requires_grad_()
        leaves = (q, k, v, gate, beta, a, bias, h0)
        options = dict(A_log=a, dt_bias=bias, scale=scale, lower_bound=lower_bound)
        oracle, final = ref.reference(q, k, v, gate, beta, initial_state=h0, **options)
        outputs = []
        chunks = []
        state = h0
        for start in (0, 32):
            args = [tensor[:, :, start:start + 32] for tensor in leaves[:5]]
            factors = ref.chunk32_factors(*args, **options)
            chunks.append((start, factors, state))
            self.assertTrue(torch.equal(factors.aqk, factors.aqk.tril()))
            self.assertTrue(torch.equal(factors.akk, factors.akk.tril()))
            self.assertTrue(torch.all(factors.akk.diagonal(dim1=-2, dim2=-1) == 1))
            corrected = factors.u - factors.w @ state
            outputs.append((factors.qg @ state + factors.aqk @ corrected).transpose(1, 2))
            state = factors.decay.unsqueeze(-1) * state + factors.kg.transpose(-1, -2) @ corrected
        chunked = torch.cat(outputs, dim=1)
        torch.testing.assert_close(chunked, oracle, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(state, final, atol=1e-10, rtol=1e-9)
        dout, dstate = sample(chunked.shape), sample(state.shape)
        golden = torch.autograd.grad((oracle, final), leaves, (dout, dstate))
        for actual, expected in zip(torch.autograd.grad((chunked, state), leaves, (dout, dstate)), golden):
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
        reduced = dstate
        explicit = dstate
        chunk_grads = []
        for start, factors, entry in reversed(chunks):
            local_dout = dout[:, start:start + 32].transpose(1, 2)
            dstate = ref.chunk32_boundary_grad(factors, local_dout, dstate)
            add, linear = ref.chunk32_boundary_summary(factors, local_dout)
            reduced = add + linear @ reduced
            inputs = [tensor[:, :, start:start + 32] for tensor in leaves[:5]]
            with torch.no_grad():
                derivatives = ref.chunk32_backward(
                    *inputs, factors=factors, state=entry, dout=local_dout, dstate=explicit, **options,
                )
            chunk_grads.append(derivatives[:-1])
            explicit = derivatives[-1]
        torch.testing.assert_close(dstate, golden[-1], atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(reduced, golden[-1], atol=1e-10, rtol=1e-9)
        for index in range(5):
            joined = torch.cat([grad[index] for grad in reversed(chunk_grads)], dim=2)
            torch.testing.assert_close(joined, golden[index], atol=1e-10, rtol=1e-9)
        for index in (5, 6):
            torch.testing.assert_close(sum(grad[index] for grad in chunk_grads),
                                       golden[index], atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(explicit, golden[-1], atol=1e-10, rtol=1e-9)

    def test_packed_reverse_state_routes_match_independent_suffix_gradients(self):
        import torch

        tokens, world = 33, 4
        boundaries = [0, 41, 49, tokens * world]
        shards = [metadata.build_contiguous_metadata(boundaries, rank=rank, world_size=world)
                  for rank in range(world)]
        last_consumers = [rank + shard.post_num_ranks if shard.post_num_ranks else -1
                          for rank, shard in enumerate(shards)]
        rng = torch.Generator().manual_seed(163)
        q, k, v, gate = [torch.randn(1, 1, tokens * world, 128, generator=rng) for _ in range(4)]
        gate = gate - 5
        beta = torch.randn(q.shape[:-1], generator=rng)
        d_out = torch.randn(q.shape, dtype=torch.float64, generator=rng)
        alpha = torch.zeros(1)
        zero = torch.zeros(1, 1, 128, 128, dtype=torch.float64)

        def segment_inputs(start, end):
            return tuple(value[:, :, start:end] for value in (q, k, v, gate, beta))

        first_segments = []
        for rank, shard in enumerate(shards):
            start = rank * tokens
            end = start + shard.cu_seqlens[1]
            first_segments.append([
                (ref.chunk32_factors(*segment_inputs(begin, min(begin + 32, end)), A_log=alpha),
                 d_out[:, :, begin:min(begin + 32, end)])
                for begin in range(start, end, 32)
            ])

        summaries = []
        for segment in first_segments:
            add = zero
            linear = torch.eye(128, dtype=zero.dtype)
            for factors, grad in reversed(segment):
                a, m = ref.chunk32_boundary_summary(factors, grad)
                add, linear = a + m @ add, m @ linear
            summaries.append((add, linear))

        for rank in reversed(range(world)):
            last_consumer = last_consumers[rank]
            expected = zero
            if last_consumer >= 0:
                start = (rank + 1) * tokens
                end = next(boundary for boundary in boundaries if boundary > start)
                state = zero.clone().requires_grad_()
                output, _ = ref.reference(*segment_inputs(start, end), A_log=alpha, initial_state=state)
                expected, = torch.autograd.grad(output, state, d_out[:, :, start:end].transpose(1, 2))
            gathered = zero
            for source in range(last_consumer, rank, -1):
                add, linear = summaries[source]
                gathered = add + linear @ gathered
            torch.testing.assert_close(gathered, expected, atol=1e-10, rtol=1e-9)

    def test_dynamic_per_batch_strategy_routing_on_unified_log_window(self):
        import torch

        stream = object()
        state = SimpleNamespace(handle=1, device=torch.device("cpu"), stream=stream, group=object(),
                                exchange_mode=2, supports_training_caches=True, strict_agree=False)
        session = shmem.FlashKdaCpSession(state, rank=3, world_size=16, num_heads=32, local_world_size=8)
        self.assertEqual((session.node_rank, session.local_rank), (0, 3))
        npu = SimpleNamespace(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.object(torch, "npu", npu, create=True),
              patch.object(shmem, "_agree")):
            ctx_cross = metadata.build_flash_kda_cp_context([0, 1600], session=session)
            ctx_intra = metadata.build_flash_kda_cp_context([0, 800, 1600], session=session)
            ctx_none = metadata.build_flash_kda_cp_context([i * 100 for i in range(17)], session=session)
        self.assertEqual(ctx_cross.exchange_mode, 6)  # HIERARCHICAL_SCAN
        self.assertEqual(ctx_intra.exchange_mode, 5)  # INTRA_DIRECT_RELAY
        self.assertEqual(ctx_none.exchange_mode, 0)   # NONE

    def test_w64_63case_sweep_host_routing_contract(self):
        import torch

        sweep_cases = [
            ('sw_a_k00_mr_bnd_l2_sig_8k', 0, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_a_k01_mr_bnd_l2_raw_8k', 1, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, False, None, False, False, False),
            ('sw_a_k02_mr_bnd_raw_sig_8k', 2, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, False, True, None, False, False, False),
            ('sw_a_k03_mr_bnd_raw_raw_8k', 3, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, False, False, None, False, False, False),
            ('sw_a_k04_mr_dir_l2_sig_8k', 4, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, False, False, None, True, True, None, False, False, False),
            ('sw_a_k05_mr_dir_l2_raw_8k', 5, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, False, False, None, True, False, None, False, False, False),
            ('sw_a_k06_mr_dir_raw_sig_8k', 6, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, False, False, None, False, True, None, False, False, False),
            ('sw_a_k07_mr_dir_raw_raw_8k', 7, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, False, False, None, False, False, None, False, False, False),
            ('sw_a_k08_mr_sp_l2_sig_8k', 8, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, False, None, True, True, None, False, False, False),
            ('sw_a_k09_mr_sp_l2_raw_8k', 9, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, False, None, True, False, None, False, False, False),
            ('sw_a_k10_mr_sp_raw_sig_8k', 10, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, False, None, False, True, None, False, False, False),
            ('sw_a_k11_mr_sp_raw_raw_8k', 11, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, False, None, False, False, None, False, False, False),
            ('sw_a_k12_mr_infer_h_8k', 12, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, True, True, True, -5.0, True, True, None, False, False, False),
            ('sw_a_k13_mr_tr_rec_fused_8k', 13, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_a_k14_mr_tr_rec_flex_8k', 14, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, True, False, False, True, False, None, True, True, None, False, False, False),
            ('sw_a_k15_mr_tr_saved_8k', 15, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, True, True, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_a_k16_flat_infer_fused_8k', 16, 4, 4, 64, (0, 32768), 'ptp_scan_em', False, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_a_k17_flat_infer_flex_8k', 17, 4, 4, 64, (0, 32768), 'ptp_scan_em', False, False, False, False, False, False, None, False, True, None, False, False, False),
            ('sw_a_k18_flat_infer_h_8k', 18, 4, 4, 64, (0, 32768), 'ptp_scan_em', False, False, False, True, True, True, -5.0, True, True, None, False, False, False),
            ('sw_a_k19_flat_tr_rec_fused_8k', 19, 4, 4, 64, (0, 32768), 'ptp_scan_em', False, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_a_k20_flat_tr_rec_flex_8k', 20, 4, 4, 64, (0, 32768), 'ptp_scan_em', False, True, False, False, True, False, None, True, True, None, False, False, False),
            ('sw_a_k21_flat_tr_saved_8k', 21, 4, 4, 64, (0, 32768), 'ptp_scan_em', False, True, True, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_a_k22_comm_hierwave_8k', 22, 4, 2, 64, (0, 32768), 'hierarchical_scan', False, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_b_k00_16k', 0, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_b_k04_16k', 4, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, False, False, False, False, False, None, True, True, None, False, False, False),
            ('sw_b_k08_16k', 8, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, False, False, False, True, False, None, True, True, None, False, False, False),
            ('sw_b_k12_16k', 12, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, False, False, True, True, True, -5.0, True, True, None, False, False, False),
            ('sw_b_k13_16k', 13, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_b_k14_16k', 14, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, True, False, False, True, False, None, True, True, None, False, False, False),
            ('sw_b_k15_16k', 15, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, True, True, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_b_k16_bnsd_16k', 16, 4, 4, 64, (0, 65536), 'ptp_scan_em', False, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_b_k19_bnsd_16k', 19, 4, 4, 64, (0, 65536), 'ptp_scan_em', False, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_b_k21_bnsd_16k', 21, 4, 4, 64, (0, 65536), 'ptp_scan_em', False, True, True, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k00_h16_8k', 0, 4, 4, 16, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k00_h32_8k', 0, 4, 4, 32, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k00_h48_16k', 0, 4, 4, 48, (0, 65536), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k00_h96_8k', 0, 4, 4, 96, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k00_h128_8k', 0, 4, 4, 128, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k13_h16_8k', 13, 4, 4, 16, (0, 32768), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k13_h32_16k', 13, 4, 4, 32, (0, 65536), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k13_h48_16k', 13, 4, 4, 48, (0, 65536), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k13_h96_8k', 13, 4, 4, 96, (0, 32768), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k19_bnsd_h32_16k', 19, 4, 4, 32, (0, 65536), 'ptp_scan_em', False, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_c_k19_bnsd_h96_8k', 19, 4, 4, 96, (0, 32768), 'ptp_scan_em', False, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k00_tail_8224', 0, 4, 4, 64, (0, 32896), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k13_tail_8224', 13, 4, 4, 64, (0, 32896), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k19_bnsd_h32_tail_8224', 19, 4, 4, 32, (0, 32896), 'ptp_scan_em', False, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k16_bsnd_8k', 16, 4, 4, 64, (0, 32768), 'ptp_scan_em', False, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k19_bsnd_16k', 19, 4, 4, 64, (0, 65536), 'ptp_scan_em', False, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k19_ntd_16k', 19, 4, 4, 64, (0, 65536), 'ptp_scan_em', False, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k00_packed_4seg_even_8k', 0, 4, 4, 64, (0, 2048, 4096, 6144, 26624, 28672, 30720, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k00_packed_4seg_unaligned_8k', 0, 4, 4, 64, (0, 1500, 4000, 5777, 26991, 28768, 31268, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k13_packed_4seg_even_8k', 13, 4, 4, 64, (0, 2048, 4096, 6144, 26624, 28672, 30720, 32768), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k00_gva4_16k', 0, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k13_gva4_16k', 13, 4, 4, 64, (0, 65536), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k13_init_state_8k', 13, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_d_k00_nocache_8k', 0, 4, 4, 64, (0, 32768), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, 64, False, False, False),
            ('sw_e_cp8_k00_h64_16k', 0, 8, 8, 64, (0, 131072), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_e_cp8_k00_h64_32k', 0, 8, 8, 64, (0, 262144), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_e_cp8_k00_gva4_32k', 0, 8, 8, 64, (0, 262144), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_e_cp8_k13_h64_16k', 13, 8, 8, 64, (0, 131072), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_e_cp8_k13_h64_32k', 13, 8, 8, 64, (0, 262144), 'hierarchical_scan', True, True, False, False, True, True, -5.0, True, True, None, False, False, False),
            ('sw_e_cp8_k22_twowave_h64_8k', 22, 8, 2, 64, (0, 65536), 'hierarchical_scan', True, False, False, False, True, True, -5.0, True, True, None, True, False, False),
        ]
        self.assertEqual(len(sweep_cases), 63)

        def resolve_save(train, full, chunks):
            if full and (not train or not chunks):
                return -1
            if train:
                return 3 if chunks else 2
            return 1 if chunks else 0

        def resolve_math(gate, safe, bound, alpha, norm, beta):
            b = 0.0 if bound is None else float(bound)
            if not (-5.0 <= b <= 0.0) or (not gate and b < 0.0) or (gate and not (b < 0.0) and (safe or not alpha)):
                return -1
            kind = 1 if not gate else (0 if b < 0.0 else 2)
            return 4 * kind + 2 * (not norm) + (not beta)

        def select_key(family, save, math_id):
            if family == "MR":
                if save == 0:
                    return math_id
                if save == 1:
                    return 12
                if save == 2:
                    return 13 if math_id == 0 else 14
                return 15
            if family == "FLAT":
                if save == 0:
                    return 16 if math_id == 0 else 17
                if save == 1:
                    return 18
                if save == 2:
                    return 19 if math_id == 0 else 20
                return 21
            return 22

        hit_keys = set()
        routed = {}
        stream = SimpleNamespace(npu_stream=1)
        with patch.object(ascendc, "_stable", SimpleNamespace(_nowait_allowed=lambda: False), create=True):
            for (name, exp_key, world, k_local, hv, cu, ex_str, mr, tr, dr, ris,
                 use_gate, safe_gate, lb, l2, beta_sig, max_mb, mr_2w, mr_force, ffs) in sweep_cases:
                ex_mode = 6 if ex_str == "hierarchical_scan" else (2 if ex_str == "ptp_scan" else 5)
                state = shmem._ShmemState(
                    1, stream, torch.device("cpu"), object(), range(world),
                    exchange_mode=ex_mode, host=SimpleNamespace(),
                    supports_training_caches=True,
                    platform_limits=(True, 32, 16 << 20, 0, True, ffs),
                    saved_mr_level=2,
                )
                cp = shmem.FlashKdaCpSession(
                    state, 1, world, max(64, hv), local_world_size=k_local, mr_tree=mr,
                    mr_2wave=mr_2w, mr_force=mr_force, max_cache_mb=max_mb,
                )
                meta = metadata.build_contiguous_metadata(list(cu), rank=1, world_size=world)
                batch = SimpleNamespace(session=cp, metadata=meta, exchange_mode=ex_mode)
                wire, _chunks, _sig = state.resolve_protocol(
                    hv, batch,
                    save_training=tr,
                    disable_recompute=dr,
                    return_intermediate_states=ris,
                    safe_gate=safe_gate,
                    lower_bound=lb,
                    use_gate_in_kernel=use_gate,
                    use_qk_l2norm_in_kernel=l2,
                    use_beta_sigmoid_in_kernel=beta_sig,
                )
                algo = (wire >> 37) & 0xF
                family = "COMM_FALLBACK" if algo in (4, 5, 8) else ("MR" if algo in (6, 7) else "FLAT")
                save = resolve_save(tr, dr, ris or (tr and dr))
                math_id = resolve_math(use_gate, safe_gate, lb, True, l2, beta_sig)
                kid = select_key(family, save, math_id)
                self.assertEqual(kid, exp_key, f"routing mismatch for {name}: algo={algo} family={family}")
                hit_keys.add(kid)
                routed[name] = (kid, algo, (wire >> 20) & 0xFF, ((wire >> 50) + 1) if (wire >> 50) else 0)

        self.assertEqual(hit_keys, set(range(23)))
        # Ruling #3 protocol boundary: K19 H=32 16K -> Fast(2), K19 H=64 16K -> Stream(3).
        self.assertEqual(routed["sw_c_k19_bnsd_h32_16k"][:2], (19, 2))
        self.assertEqual(routed["sw_b_k19_bnsd_16k"][:2], (19, 3))
        # Fix #2 single-wave vs rolling MR batchHeads boundary.
        self.assertEqual(routed["sw_c_k13_h16_8k"][:3], (13, 7, 16))
        self.assertEqual(routed["sw_c_k13_h48_16k"][:3], (13, 7, 32))
        # Fix #1 odd-chunk 8224 single-wave MR recompute.
        self.assertEqual(routed["sw_d_k13_tail_8224"][:3], (13, 7, 64))
        # Explicit 64 MiB nocache wire encoding.
        self.assertEqual(routed["sw_d_k00_nocache_8k"][3], 64)

    def test_w64_tail_split_root_and_kernel_invariants(self):
        op = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
        tiling = (op / "op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text(encoding="utf-8")
        gather = (op / "op_kernel/arch35/gather_forward.h").read_text(encoding="utf-8")
        mr = (op / "op_kernel/arch35/multiroot_striped_tree.h").read_text(encoding="utf-8")

        # Fix #1 + W66 T1.1 invariants: odd-chunk & packed seg0 CanMergeRecompute + DualHead %64 guards.
        self.assertIn("const uint32_t chunks = (seg0Len + 31U) / 32U;", gather)
        self.assertIn("seg0Len >= 64U && p_.prepareCacheChunks >= chunks &&", gather)
        self.assertIn("(waveHeads % (2U * p_.workers) == 0U) && (segLen % 64U == 0U)", gather)
        self.assertIn("(p_.tokens % 64U == 0U) &&", gather)
        # Fix #2 invariants: CachedRecompute, non-chunked MR entry, Last SameHead, r0 tailSplitRoot.
        self.assertIn("static constexpr bool CachedRecompute = FlatRecompute || MergedRecompute;", gather)
        self.assertIn("if constexpr (Compute::kSavedMultiRoot && !Compute::kMergedRecompute)", mr)
        self.assertIn("(p.caches.h0 == nullptr || Compute::kMergedRecompute) && p.heads <= p.workers", mr)
        self.assertIn("work.PrepareHalfSubSummaries(0U, p.heads);", mr)
        self.assertIn("const bool tailSplitRoot = save == SavePolicy::RECOMPUTE && !td->hasInitialState &&", tiling)
        self.assertIn("const bool cacheRoot = (td->savedChunks > 0 || dualRoot || tailSplitRoot) &&", tiling)

        # Whitebox truth table for tiling.cpp tailSplitRoot / r0 cacheRoot on W=32 workers.
        def eval_tail_split_root(heads, tokens, workers, save_is_recompute, has_init, agreed_batch):
            max_chunks = (tokens + 31) // 32
            tail_heads = heads % workers
            tail_p = (workers // tail_heads) if tail_heads else 1
            has_tail_split = (tail_p >= 2) and (max_chunks >= tail_p * 4)
            return save_is_recompute and (not has_init) and (agreed_batch == heads) and has_tail_split

        self.assertTrue(eval_tail_split_root(16, 8192, 32, True, False, 16))
        self.assertTrue(eval_tail_split_root(48, 8192, 32, True, False, 48))
        self.assertFalse(eval_tail_split_root(48, 16384, 32, True, False, 32))  # rolling wave
        self.assertFalse(eval_tail_split_root(16, 8192, 32, True, True, 16))    # initial_state
        self.assertFalse(eval_tail_split_root(16, 8192, 32, False, False, 16))  # TRAIN_SAVED / INFER_H
        self.assertFalse(eval_tail_split_root(32, 8192, 32, True, False, 32))   # no tail split
        self.assertFalse(eval_tail_split_root(64, 8192, 32, True, False, 64))   # no tail split

if __name__ == "__main__":
    unittest.main()
