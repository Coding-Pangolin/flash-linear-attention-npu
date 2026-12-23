# SPDX-License-Identifier: BSD-3-Clause
"""CPU unit tests for native GVA (Grouped Value Attention) support in FlashKdaCpFwd."""
from contextlib import nullcontext
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import ROOT, ascendc, flash, metadata, shmem


def _make_inputs(layout, H, HV, T, *, device="cpu", gate_dtype=None, beta_dtype=None,
                 with_gate_params=False, requires_grad=False):
    import torch

    g_dt = torch.float32 if gate_dtype is None else gate_dtype
    b_dt = torch.float32 if beta_dtype is None else beta_dtype
    if layout == "BNSD":
        q_shape, v_shape, beta_shape = (1, H, T, 128), (1, HV, T, 128), (1, HV, T)
    elif layout == "BSND":
        q_shape, v_shape, beta_shape = (1, T, H, 128), (1, T, HV, 128), (1, T, HV)
    elif layout == "TND":
        q_shape, v_shape, beta_shape = (T, H, 128), (T, HV, 128), (T, HV)
    elif layout == "NTD":
        q_shape, v_shape, beta_shape = (H, T, 128), (HV, T, 128), (HV, T)
    else:
        raise ValueError(layout)
    q = torch.zeros(q_shape, dtype=torch.bfloat16, device=device, requires_grad=requires_grad)
    k = torch.zeros(q_shape, dtype=torch.bfloat16, device=device, requires_grad=requires_grad)
    v = torch.zeros(v_shape, dtype=torch.bfloat16, device=device, requires_grad=requires_grad)
    g = torch.zeros(v_shape, dtype=g_dt, device=device, requires_grad=requires_grad)
    beta = torch.zeros(beta_shape, dtype=b_dt, device=device, requires_grad=requires_grad)
    a_log = torch.zeros(HV, dtype=torch.float32, device=device) if with_gate_params else None
    dt_bias = torch.zeros(HV, 128, dtype=torch.float32, device=device) if with_gate_params else None
    return q, k, v, g, beta, a_log, dt_bias


def _make_fake_npu_session(num_heads=64, *, strict_agree=False, world=2, rank=0, group=None, stream=None):
    import torch

    stream = NS(npu_stream=42) if stream is None else stream
    state = shmem._ShmemState(
        7, stream, torch.device("cpu"), group or object(), range(world),
        exchange_mode=2, host=Mock(), supports_training_caches=True,
        strict_agree=strict_agree,
    )
    cp = shmem.FlashKdaCpSession(state, rank, world, num_heads)
    return cp, state, stream


def _make_context(cp, tokens=16):
    meta = metadata.build_contiguous_metadata([0, tokens * cp.world_size], rank=cp.rank, world_size=cp.world_size)
    return metadata.FlashKdaCpContext(
        session=cp, metadata=meta,
        local_cu_seqlens=NS(record_stream=lambda _: None),
        pre_num_ranks_by_part=(meta.pre_num_ranks,),
        post_num_ranks_by_part=(meta.post_num_ranks,),
        partition_layout=0, front_num_seqs=0, exchange_mode=cp._shmem.exchange_mode,
        batch_id=1,
    )


def _gloo_gva_rank(rank, store_uri, mode):
    import torch
    import torch.distributed as dist

    dist.init_process_group(backend="gloo", init_method=store_uri, rank=rank, world_size=2)
    try:
        stream = NS(npu_stream=1)
        npu = NS(device=lambda _: nullcontext(), current_stream=lambda _: stream, current_device=lambda: 0)
        with (patch.object(torch, "npu", npu, create=True),
              patch.dict(sys.modules, {"torch_npu": NS(get_npu_format=lambda _: 0)}),
              patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True),
              patch.object(flash, "_forward_input_signature", return_value=(None, []))):
            cp, state, _ = _make_fake_npu_session(num_heads=32, strict_agree=True, world=2, rank=rank, group=dist.group.WORLD, stream=stream)
            state._forward = Mock(return_value=(torch.zeros(1, 8, 16, 128), *(None,) * 15))
            ctx = _make_context(cp, tokens=8)
            if mode == "agree_g4":
                q, k, v, g, beta, a_log, dt_bias = _make_inputs("BSND", 4, 16, 8)
                res = flash.flash_kda_cp(q, k, v, g, beta, cp_context=ctx, layout="BSND")
                assert res.out.shape == (1, 8, 16, 128)
                assert state._forward.call_count == 1
                assert state._forward.call_args.args[9] == 16  # actual_heads == HV
                assert not state._poisoned
            elif mode == "mismatch_h":
                # Rank 0 uses H=4 (G=4), Rank 1 uses H=8 (G=2), same HV=16
                H = 4 if rank == 0 else 8
                q, k, v, g, beta, _, _ = _make_inputs("BSND", H, 16, 8)
                try:
                    flash.flash_kda_cp(q, k, v, g, beta, cp_context=ctx, layout="BSND")
                    raise AssertionError("expected ValueError on cross-rank H mismatch")
                except ValueError as exc:
                    assert "disagree" in str(exc).lower(), str(exc)
                assert state._forward.call_count == 0
                assert not state._poisoned
            elif mode == "one_rank_invalid_ratio":
                # Rank 0 valid (H=4, HV=16), Rank 1 invalid (H=3, HV=16)
                H = 4 if rank == 0 else 3
                q, k, v, g, beta, _, _ = _make_inputs("BSND", H, 16, 8)
                try:
                    flash.flash_kda_cp(q, k, v, g, beta, cp_context=ctx, layout="BSND")
                    raise AssertionError("expected ValueError when peer has HV % H != 0")
                except ValueError:
                    pass
                assert state._forward.call_count == 0
                assert not state._poisoned
    finally:
        dist.destroy_process_group()


class KcpGvaHostTests(unittest.TestCase):
    def setUp(self):
        import torch

        flash._TORCH = torch
        flash._TORCH_TENSOR = torch.Tensor
        flash._TORCH_BF16 = torch.bfloat16
        flash._TORCH_FP32 = torch.float32
        self.cpu = torch.device("cpu")

    def test_valid_gva_ratios_all_layouts_and_strided_views(self):
        import torch

        cases = [
            (4, 4),    # G = 1
            (4, 8),    # G = 2
            (4, 12),   # G = 3
            (4, 16),   # G = 4
            (2, 16),   # G = 8
            (1, 8),    # H = 1, G = 8
            (16, 128), # HV = 128, G = 8
        ]
        with patch.dict(sys.modules, {"torch_npu": NS(get_npu_format=lambda _: 0)}):
            for layout_name, layout_id in flash._LAYOUT_IDS.items():
                for H, HV in cases:
                    with self.subTest(layout=layout_name, H=H, HV=HV):
                        q, k, v, g, beta, a_log, dt_bias = _make_inputs(
                            layout_name, H, HV, 7, with_gate_params=True
                        )
                        heads, scale = flash._validate_fast_inputs(
                            layout_id, self.cpu, 128, 7, q, k, v, g, beta, a_log, dt_bias, None
                        )
                        self.assertEqual(heads, HV)
                        self.assertAlmostEqual(scale, 128 ** -0.5)
                        # Flat 1D dt_bias [HV * 128]
                        heads2, _ = flash._validate_fast_inputs(
                            layout_id, self.cpu, 128, 7, q, k, v, g, beta, a_log, dt_bias.reshape(-1), 0.125
                        )
                        self.assertEqual(heads2, HV)

            # Non-contiguous positive-stride slice & transpose views with G = 4 (H=2, HV=8)
            q_big = torch.zeros(1, 14, 4, 128, dtype=torch.bfloat16)
            v_big = torch.zeros(1, 14, 16, 128, dtype=torch.bfloat16)
            b_big = torch.zeros(1, 14, 16, dtype=torch.float32)
            q_view = q_big[:, ::2, :2, :]          # BSND [1, 7, 2, 128] strided
            k_view = q_big[:, 1::2, 2:4, :]        # BSND [1, 7, 2, 128] strided
            v_view = v_big[:, ::2, :8, :]          # BSND [1, 7, 8, 128] strided
            g_view = v_big[:, 1::2, 8:16, :]       # BSND [1, 7, 8, 128] strided BF16 gate
            beta_view = b_big[:, ::2, :8]          # BSND [1, 7, 8] strided
            heads, _ = flash._validate_fast_inputs(
                1, self.cpu, 16, 7, q_view, k_view, v_view, g_view, beta_view, None, None, None
            )
            self.assertEqual(heads, 8)

            # H == 1 zero-stride broadcast on size-1 head axis must pass (GatherStrides:55 / _validate_views:85)
            q1 = torch.zeros(1, 7, 1, 128, dtype=torch.bfloat16).expand(1, 7, 1, 128)
            k1 = torch.zeros(1, 7, 1, 128, dtype=torch.bfloat16).expand(1, 7, 1, 128)
            v4 = torch.zeros(1, 7, 4, 128, dtype=torch.bfloat16)
            g4 = torch.zeros(1, 7, 4, 128, dtype=torch.float32)
            b4 = torch.zeros(1, 7, 4, dtype=torch.float32)
            heads, _ = flash._validate_fast_inputs(1, self.cpu, 8, 7, q1, k1, v4, g4, b4, None, None, None)
            self.assertEqual(heads, 4)

    def test_forward_input_signature_gva_accept_and_reject(self):
        import torch

        def run_sig(q, k, v, g, beta, a_log=None, bias=None):
            # CPU tensors report device.type == "cpu", so filter out the NPU-only device error to test shape/ratio logic.
            _, errs = flash._forward_input_signature(
                q, k, v, g, beta, a_log, bias, 0.1, False, allow_bf16_gate=True, allow_strided_inputs=True
            )
            return [e for e in errs if e != "all tensors must be on the same NPU"]

        # Valid G = 4 (H=4, HV=16)
        q, k, v, g, beta, a_log, bias = _make_inputs("BNSD", 4, 16, 8, with_gate_params=True)
        self.assertEqual(run_sig(q, k, v, g, beta, a_log, bias), [])

        # Invalid HV % H != 0 (H=3, HV=8)
        q3, k3, v8, g8, b8, _, _ = _make_inputs("BNSD", 3, 8, 8)
        self.assertTrue(any("HV % H == 0" in e for e in run_sig(q3, k3, v8, g8, b8)))

        # Invalid H > HV (H=8, HV=4)
        q8, k8, v4, g4, b4, _, _ = _make_inputs("BNSD", 8, 4, 8)
        self.assertTrue(any("HV % H == 0" in e for e in run_sig(q8, k8, v4, g4, b4)))

        # Invalid H == 0
        q0, k0, v4, g4, b4, _, _ = _make_inputs("BNSD", 0, 4, 8)
        self.assertTrue(any("1<=H<=HV<=128" in e for e in run_sig(q0, k0, v4, g4, b4)))

        # Invalid HV > 128
        q32, k32, v160, g160, b160, _, _ = _make_inputs("BNSD", 32, 160, 4)
        self.assertTrue(any("1<=H<=HV<=128" in e for e in run_sig(q32, k32, v160, g160, b160)))

        # Invalid q.shape != k.shape
        q4, _, v16, g16, b16, _, _ = _make_inputs("BNSD", 4, 16, 8)
        k8 = torch.zeros(1, 8, 8, 128, dtype=torch.bfloat16)
        self.assertTrue(any("q/k shapes must match" in e for e in run_sig(q4, k8, v16, g16, b16)))

        # Invalid beta sized to H instead of HV
        b_wrong = torch.zeros(1, 4, 8, dtype=torch.float32)
        self.assertTrue(any("beta" in e for e in run_sig(q4, q4, v16, g16, b_wrong)))

        # Invalid A_log / dt_bias sized to H instead of HV
        self.assertTrue(any("A_log" in e for e in run_sig(q4, q4, v16, g16, b16, a_log=torch.zeros(4))))
        self.assertTrue(any("dt_bias" in e for e in run_sig(q4, q4, v16, g16, b16, bias=torch.zeros(4, 128))))

    def test_validate_fast_inputs_rejects_all_illegal_gva_cases(self):
        import torch

        with patch.dict(sys.modules, {"torch_npu": NS(get_npu_format=lambda _: 0)}):
            # 1. HV % H != 0
            for layout_name, layout_id in flash._LAYOUT_IDS.items():
                q, k, v, g, beta, _, _ = _make_inputs(layout_name, 3, 8, 8)
                with self.assertRaisesRegex(ValueError, "HV % H == 0"):
                    flash._validate_fast_inputs(layout_id, self.cpu, 16, 8, q, k, v, g, beta, None, None, None)

            # 2. H > HV
            q, k, v, g, beta, _, _ = _make_inputs("BSND", 8, 4, 8)
            with self.assertRaisesRegex(ValueError, "HV % H == 0"):
                flash._validate_fast_inputs(1, self.cpu, 16, 8, q, k, v, g, beta, None, None, None)

            # 3. H == 0
            q, k, v, g, beta, _, _ = _make_inputs("BSND", 0, 4, 8)
            with self.assertRaisesRegex(ValueError, "HV % H == 0"):
                flash._validate_fast_inputs(1, self.cpu, 16, 8, q, k, v, g, beta, None, None, None)

            # 4. HV > 128 (even if max_heads were hypothetically > 128)
            q, k, v, g, beta, _, _ = _make_inputs("BSND", 32, 160, 4)
            with self.assertRaisesRegex(ValueError, "capacity"):
                flash._validate_fast_inputs(1, self.cpu, 256, 4, q, k, v, g, beta, None, None, None)

            # 5. HV > session.num_heads
            q, k, v, g, beta, _, _ = _make_inputs("BSND", 8, 32, 4)
            with self.assertRaisesRegex(ValueError, "capacity"):
                flash._validate_fast_inputs(1, self.cpu, 16, 4, q, k, v, g, beta, None, None, None)

            # 6. q.shape != k.shape
            q, _, v, g, beta, _, _ = _make_inputs("BSND", 4, 16, 8)
            k_bad = torch.zeros(1, 8, 8, 128, dtype=torch.bfloat16)
            with self.assertRaisesRegex(ValueError, "q/k shapes must match"):
                flash._validate_fast_inputs(1, self.cpu, 16, 8, q, k_bad, v, g, beta, None, None, None)

            # 7. v.shape != g.shape
            q, k, v, _, beta, _, _ = _make_inputs("BSND", 4, 16, 8)
            g_bad = torch.zeros(1, 8, 4, 128, dtype=torch.float32)
            with self.assertRaisesRegex(ValueError, "v/g/beta shapes must match"):
                flash._validate_fast_inputs(1, self.cpu, 16, 8, q, k, v, g_bad, beta, None, None, None)

            # 8. A_log sized to H instead of HV
            q, k, v, g, beta, _, _ = _make_inputs("BSND", 4, 16, 8)
            with self.assertRaisesRegex(ValueError, "A_log"):
                flash._validate_fast_inputs(1, self.cpu, 16, 8, q, k, v, g, beta, torch.zeros(4), None, None)

    def test_session_direct_forward_gva_and_training_cache_shapes(self):
        import torch

        stream = NS(npu_stream=42)
        captured = {}

        def fake_launch(*args):
            captured["args"] = args
            # Return mock training outputs matching Phase 2 GVA shape contract:
            # q_hat/k_hat: [1, H, T, 128], q_rstd/k_rstd: [1, H, T], beta_eff: [1, HV, T]
            q_t, v_t = args[2], args[4]
            H, HV, T = q_t.shape[2], v_t.shape[2], v_t.shape[1]
            return (
                torch.zeros(1, T, HV, 128, dtype=torch.bfloat16),  # out
                torch.zeros(1, HV, 128, 128),                      # final_state
                torch.zeros(1, HV, 128, 128),                      # H0
                torch.zeros(1, HV, T, 32, dtype=torch.bfloat16),   # aqk
                torch.zeros(1, HV, T, 32, dtype=torch.bfloat16),   # akk
                torch.zeros(1, HV, T, 128),                        # gk
                torch.zeros(1, HV, T, 128, dtype=torch.bfloat16),  # w
                torch.zeros(1, HV, T, 128, dtype=torch.bfloat16),  # qg
                torch.zeros(1, HV, T, 128, dtype=torch.bfloat16),  # kg
                torch.zeros(1, HV, T, 128, dtype=torch.bfloat16),  # v_new
                torch.zeros(1, HV, 128, 128, dtype=torch.bfloat16),# h
                torch.zeros(1, H, T, 128, dtype=torch.bfloat16),   # q_hat
                torch.zeros(1, H, T, 128, dtype=torch.bfloat16),   # k_hat
                torch.zeros(1, H, T),                              # q_rstd
                torch.zeros(1, H, T),                              # k_rstd
                torch.zeros(1, HV, T),                             # beta_eff
            )

        npu = NS(device=lambda _: nullcontext(), current_stream=lambda _: stream, current_device=lambda: 0)
        with (patch.object(torch, "npu", npu, create=True),
              patch.dict(sys.modules, {"torch_npu": NS(get_npu_format=lambda _: 0)}),
              patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True),
              patch.object(torch.Tensor, "record_stream")):
            cp, state, _ = _make_fake_npu_session(num_heads=32, strict_agree=False, stream=stream)
            ctx = _make_context(cp, tokens=16)
            state.launch = fake_launch
            q, k, v, g, beta, a_log, dt_bias = _make_inputs(
                "BSND", 4, 16, 16, with_gate_params=True, requires_grad=True
            )
            init_state = torch.zeros(1, 16, 128, 128, dtype=torch.float32)
            with torch.enable_grad():
                res = flash.flash_kda_cp(
                    q, k, v, g, beta, cp_context=ctx, A_log=a_log, dt_bias=dt_bias,
                    initial_state=init_state, layout="BSND",
                    use_gate_in_kernel=True, safe_gate=True, lower_bound=-5.0,
                    use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                    output_final_state=True, disable_recompute=True,
                )
            self.assertEqual(tuple(res.out.shape), (1, 16, 16, 128))
            self.assertEqual(tuple(res.final_state.shape), (1, 16, 128, 128))
            self.assertEqual(tuple(res.q_hat.shape), (1, 4, 16, 128))
            self.assertEqual(tuple(res.k_hat.shape), (1, 4, 16, 128))
            self.assertEqual(tuple(res.q_rstd.shape), (1, 4, 16))
            self.assertEqual(tuple(res.k_rstd.shape), (1, 4, 16))
            self.assertEqual(tuple(res.beta_eff.shape), (1, 16, 16))

            # Direct state.forward rejects invalid HV % H != 0 without poisoning
            q_bad, k_bad, v_bad, g_bad, b_bad, _, _ = _make_inputs("BSND", 3, 16, 16)
            with self.assertRaisesRegex(ValueError, "HV % H == 0"):
                state.forward(
                    q_bad, k_bad, v_bad, g_bad, b_bad, None, None, False, ctx,
                    scale=0.1, lower_bound=0.0, layout=1, save_training=False, disable_recompute=False,
                    state_v_first=False, return_intermediate_states=False, safe_gate=False,
                    use_gate_in_kernel=False, use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                )
            self.assertFalse(state._poisoned)

            # initial_state sized to H instead of HV must be rejected without poisoning
            bad_seed = torch.zeros(1, 4, 128, 128, dtype=torch.float32)
            with self.assertRaisesRegex(ValueError, "initial_state"):
                flash.flash_kda_cp(q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(),
                                   cp_context=ctx, initial_state=bad_seed, layout="BSND")
            self.assertFalse(state._poisoned)

    def test_strict_agree_gloo_accepts_gva_and_rejects_cross_rank_h_mismatch(self):
        import torch.multiprocessing as mp

        for mode in ("agree_g4", "mismatch_h", "one_rank_invalid_ratio"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
                mp.spawn(_gloo_gva_rank, args=((Path(tmp) / "store").as_uri(), mode), nprocs=2)

    def test_source_invariants_host_abi_6_zero_opdef_delta_and_all_four_inits(self):
        # 1. HOST_ABI upgraded to 6 (Wave 62 ABI v6; GVA adds zero extra ABI/opdef delta)
        session_api = (ROOT / "torch_custom/fla_npu/csrc/include/kcp_shmem/session_api.h").read_text(encoding="utf-8")
        self.assertRegex(session_api, r"KCP_HOST_ABI_VERSION\s*=\s*6\b")

        # 2. All 4 WindowForward::Init call sites pass qkGroup (never hardcoded 1)
        gather_h = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/gather_forward.h").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"p\.qkGroup,\s*p\.heads\s*\*\s*p\.segments", gather_h)), 2)
        self.assertIn("schedule.qkGroup = p_.qkGroup;", gather_h)

        l1_sum = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/chunk32_l1_summary.h").read_text(encoding="utf-8")
        self.assertIn("schedule.tokens, schedule.qkGroup, schedule.tasks, schedule.heads", l1_sum)

        sum_h = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/chunk32_summary.h").read_text(encoding="utf-8")
        self.assertIn("schedule.tokens, schedule.qkGroup, schedule.tasks, schedule.heads", sum_h)

        # 3. Phase 2 leader-only qHat/kHat/qRstd/kRstd & always-on betaEff in window_forward_vector.h
        wf_vec = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35/window_forward_vector.h").read_text(encoding="utf-8")
        self.assertIn("const bool qkLeader = (head % qk_group) == 0U;", wf_vec)
        self.assertIn("prepare_cache_.qHat != nullptr || prepare_cache_.betaEff != nullptr", wf_vec)
        self.assertIn("else if (prepare_cache_.betaEff != nullptr)", wf_vec)

        # 4. Fallback scores + state handle qkHead and leader-only writes
        fb_scores = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/fallback/chunk32_scores.h").read_text(encoding="utf-8")
        self.assertIn("ResolveRows(input.strides, 0, qkHead,", fb_scores)
        self.assertIn("ResolveRows(input.strides, 1, qkHead,", fb_scores)
        self.assertIn("prep.BindNormalization(nullptr, nullptr, 0);", fb_scores)

        fb_state = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/fallback/chunk32_state.h").read_text(encoding="utf-8")
        self.assertIn("if (qkLeader && cache.qHat != nullptr)", fb_state)

        # 5. Stable launcher allocates qHat/kHat/qRstd/kRstd with qkHeads
        stable_cpp = (ROOT / "torch_custom/fla_npu/csrc/src/stable_flash_kda_cp_fwd.cpp").read_text(encoding="utf-8")
        self.assertIn("qHat = kcp::allocate_sizes({1, qkHeads, tokens, 128}", stable_cpp)
        self.assertIn("kRstd = kcp::allocate_sizes({1, qkHeads, tokens}", stable_cpp)
        self.assertIn("betaEff = kcp::allocate_sizes({1, heads, tokens}", stable_cpp)

        # 6. Tiling checks qkHeads on outputs 11..14 and derives qkGroup = heads / qkHeads
        tiling_cpp = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text(encoding="utf-8")
        self.assertIn("Matches(context->GetOutputShape(11), {1, qkHeads, tokens, 128})", tiling_cpp)
        self.assertIn("static_cast<uint32_t>(heads / qkHeads)", tiling_cpp)


if __name__ == "__main__":
    unittest.main()
