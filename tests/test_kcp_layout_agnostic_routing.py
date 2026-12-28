# SPDX-License-Identifier: BSD-3-Clause
"""Wave 65 Option B: layout-agnostic topology-orthogonal MR/Stream routing contracts."""
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_kcp_contract import ROOT, ascendc, metadata, shmem
import _kcp_test_helpers as kcp_helpers


LAYOUTS = (0, 1, 2, 3)  # BNSD, BSND, TND, NTD

# (label, save_training, disable_recompute, return_intermediate_states, safe_gate, lower_bound)
SAVE_POLICIES = (
    ("Infer", False, False, False, True, -5.0),
    ("InferH", False, False, True, True, -5.0),
    ("Recompute", True, False, False, True, -5.0),
    ("RecomputeDyn", True, False, False, False, 0.0),
    ("TrainSaved", True, True, False, True, -5.0),
)


def _resolve_save(train, full, chunks):
    if full and (not train or not chunks):
        return -1
    if train:
        return 3 if chunks else 2
    return 1 if chunks else 0


def _resolve_math(gate, safe, bound, alpha, norm, beta):
    b = 0.0 if bound is None else float(bound)
    if not (-5.0 <= b <= 0.0) or (not gate and b < 0.0) or (gate and not (b < 0.0) and (safe or not alpha)):
        return -1
    kind = 1 if not gate else (0 if b < 0.0 else 2)
    return 4 * kind + 2 * (not norm) + (not beta)


def _select_key(wire, train, full, ris, safe_gate, lb, use_gate=True, l2=True, beta_sig=True):
    algo = (wire >> 37) & 0xF
    family = "COMM_FALLBACK" if algo in (4, 5, 8) else ("MR" if algo in (6, 7) else "FLAT")
    save = _resolve_save(train, full, ris or (train and full))
    math_id = _resolve_math(use_gate, safe_gate, lb, True, l2, beta_sig)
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


def _make_state_and_session(*, world, k_local, heads=64, mr_tree=True, mr_auto=False,
                            mr_force=False, exchange_mode=6, saved_mr_level=2,
                            max_cache_mb=None, force_fast=False, cores=32):
    state = shmem._ShmemState(
        1, NS(npu_stream=1), torch.device("cpu"), object(), range(world),
        exchange_mode=exchange_mode, host=NS(),
        supports_training_caches=True,
        platform_limits=(True, cores, 16 << 20, 0, True, force_fast),
        saved_mr_level=saved_mr_level,
    )
    cp = shmem.FlashKdaCpSession(
        state, 1, world, max(64, heads), local_world_size=k_local,
        mr_tree=mr_tree, mr_auto=mr_auto, mr_force=mr_force,
        max_cache_mb=max_cache_mb,
    )
    return state, cp


def _resolve(state, cp, cu, *, heads, layout, save_training=False, disable_recompute=False,
             return_intermediate_states=False, safe_gate=True, lower_bound=-5.0,
             batch_exchange_mode=None):
    meta = metadata.build_contiguous_metadata(list(cu), rank=1, world_size=cp.world_size)
    ex = state.exchange_mode if batch_exchange_mode is None else batch_exchange_mode
    batch = NS(session=cp, metadata=meta, exchange_mode=ex, _protocol_cache={})
    wire, chunks, proto = state.resolve_protocol(
        heads, batch, layout=layout,
        save_training=save_training, disable_recompute=disable_recompute,
        return_intermediate_states=return_intermediate_states,
        safe_gate=safe_gate, lower_bound=lower_bound,
        use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    kid = _select_key(wire, save_training, disable_recompute,
                      return_intermediate_states, safe_gate, lower_bound)
    return wire, chunks, proto, kid


class Wave65LayoutAgnosticRoutingTests(unittest.TestCase):
    def test_static_source_and_abi_invariants(self):
        tiling = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text(encoding="utf-8")
        sess = (ROOT / "torch_custom/fla_npu/fla_npu/cp/session.py").read_text(encoding="utf-8")
        self.assertNotIn("normalized.tnd", tiling)
        self.assertNotIn("bool tnd", tiling)
        self.assertIn("const bool savedMrPolicy = wire.explicitConfig() && wire.mr() && !plainInference;", tiling)
        self.assertNotIn("layout == 2", sess)
        self.assertEqual(shmem.PROTOCOL_WORDS, 27)
        self.assertIn("if self._version() != 6:", sess)

    def test_all_four_layouts_identical_across_topologies_and_save_policies(self):
        topologies = (
            ("cp4_explicit_mr", 4, 4, True, False, False, 8192),
            ("cp4_auto_8k", 4, 4, True, True, False, 8192),
            ("cp4_auto_16k", 4, 4, True, True, False, 16384),
            ("cp4_auto_force", 4, 4, True, True, True, 16384),
            ("cp4_mr_off", 4, 4, False, False, False, 16384),
            ("cp4_multinode_2x2_auto", 4, 2, True, True, False, 8192),
            ("cp8_auto_16k", 8, 8, True, True, False, 16384),
            ("cp16_2x8_auto_16k", 16, 8, True, True, False, 16384),
        )
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            for topo_name, world, k_local, mr_tree, mr_auto, mr_force, t_local in topologies:
                state, cp = _make_state_and_session(
                    world=world, k_local=k_local, heads=64,
                    mr_tree=mr_tree, mr_auto=mr_auto, mr_force=mr_force,
                )
                cu = (0, t_local * world)
                for sp_name, tr, dr, ris, sg, lb in SAVE_POLICIES:
                    with self.subTest(topo=topo_name, save=sp_name):
                        results = [
                            _resolve(state, cp, cu, heads=64, layout=lay,
                                     save_training=tr, disable_recompute=dr,
                                     return_intermediate_states=ris, safe_gate=sg, lower_bound=lb)
                            for lay in LAYOUTS
                        ]
                        ref = results[0]
                        self.assertEqual(len(ref[2]), shmem.PROTOCOL_WORDS)
                        for lay, res in zip(LAYOUTS[1:], results[1:]):
                            self.assertEqual(res, ref, f"layout {lay} diverged from layout 0")

    def test_cp4_auto_stays_on_mr_across_all_save_policies_and_layouts(self):
        # Wave 74 [A-3]: Wave 65 Option B pre-V2.2 Stream override removed; default single-node CP4
        # stays on MR (mode 6) across Infer, InferH, Recompute, RecomputeDyn, and TrainSaved.
        expected_keys = {
            "Infer": 0,
            "InferH": 12,
            "Recompute": 13,
            "RecomputeDyn": 14,
            "TrainSaved": 15,
        }
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            state, cp = _make_state_and_session(world=4, k_local=4, heads=64, mr_tree=True, mr_auto=True)
            for t_local in (8192, 16384):
                cu = (0, t_local * 4)
                for sp_name, tr, dr, ris, sg, lb in SAVE_POLICIES:
                    for lay in LAYOUTS:
                        with self.subTest(t=t_local, save=sp_name, layout=lay):
                            wire, _, proto, kid = _resolve(
                                state, cp, cu, heads=64, layout=lay,
                                save_training=tr, disable_recompute=dr,
                                return_intermediate_states=ris, safe_gate=sg, lower_bound=lb,
                            )
                            self.assertEqual(proto[0], 6)
                            self.assertTrue(proto[2])
                            self.assertEqual(kid, expected_keys[sp_name])

    def test_cp2_dense_v2_aware_fast_vs_stream_routing(self):
        # Wave 74 [A-3]: Dense CP2 uses _FAST (unlocking Rank0Ring + Cache3Zone) when V2Rank0Ring-eligible
        # (non-saved, static math, H*2 > workers and H % workers == 0), and keeps _STREAM for H=16/48,
        # TRAIN_SAVED, INFER_H, and dynamic math.
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            state, cp = _make_state_and_session(world=2, k_local=2, heads=128, mr_tree=True, mr_auto=True)
            cu = (0, 16384 * 2)
            # H=28, 32, 64 at T=16K Infer -> _FAST; H=28, 32, 64, 96, 128 Recompute -> _FAST
            for h in (28, 32, 64, 96, 128):
                for tr in (False, True):
                    with self.subTest(case="cp2_v2_fast_16k", h=h, train=tr):
                        wire, _, proto, kid = _resolve(
                            state, cp, cu, heads=h, layout=0,
                            save_training=tr, batch_exchange_mode=2,
                        )
                        exp_algo = shmem._FAST if (tr or h <= 64) else shmem._STREAM
                        self.assertEqual((proto[0], proto[2], (wire >> 37) & 0xF), (2, False, exp_algo))
                        self.assertEqual(kid, 19 if tr else 16)
            # Short-T INFER (T=4096) keeps _STREAM (0 regression), while RECOMPUTE uses _FAST
            cu4k = (0, 4096 * 2)
            for h in (32, 64, 128):
                wire_inf, _, _, _ = _resolve(state, cp, cu4k, heads=h, layout=0, batch_exchange_mode=2)
                self.assertEqual((wire_inf >> 37) & 0xF, shmem._STREAM)
                wire_rec, _, _, _ = _resolve(state, cp, cu4k, heads=h, layout=0, save_training=True, batch_exchange_mode=2)
                self.assertEqual((wire_rec >> 37) & 0xF, shmem._FAST)
            # H=16 (SubWave W=32 -> 16*2 == 32, not > W) & H=48 (48 % 32 != 0) -> _STREAM
            for h in (16, 48):
                with self.subTest(case="cp2_stream_keep", h=h):
                    wire, _, proto, kid = _resolve(
                        state, cp, cu, heads=h, layout=0, batch_exchange_mode=2,
                    )
                    self.assertEqual((proto[0], proto[2], (wire >> 37) & 0xF), (2, False, shmem._STREAM))
                    self.assertEqual(kid, 16)
            # TRAIN_SAVED & INFER_H on H=64 -> keep _STREAM
            for tr, dr, ris, exp_key in ((True, True, False, 21), (False, False, True, 18)):
                with self.subTest(case="cp2_saved_stream", exp_key=exp_key):
                    wire, _, proto, kid = _resolve(
                        state, cp, cu, heads=64, layout=0,
                        save_training=tr, disable_recompute=dr,
                        return_intermediate_states=ris, batch_exchange_mode=2,
                    )
                    self.assertEqual((proto[0], proto[2], (wire >> 37) & 0xF), (2, False, shmem._STREAM))
                    self.assertEqual(kid, exp_key)
            # Dynamic math on H=64 -> keep _STREAM
            wire, _, proto, kid = _resolve(
                state, cp, cu, heads=64, layout=0,
                safe_gate=False, lower_bound=0.0, batch_exchange_mode=2,
            )
            self.assertEqual((proto[0], proto[2], (wire >> 37) & 0xF), (2, False, shmem._STREAM))
            self.assertEqual(kid, 17)

    def test_option_b_cp4_auto_keeps_mr_when_stream_ineligible(self):
        # Cases where Stream cannot activate on single-node CP4 auto:
        # 1) H=32 16K (single wave, Stream makespan / L2 ineligible)
        # 2) H=16 8K (SubWave, Stream ineligible)
        # 3) Packed multi-segment (span_all_ranks=False)
        # 4) Tight cache max_cache_mb=64 (min(H, W) > flat_fit)
        cases = (
            ("h32_16k_infer", 32, (0, 65536), None, False, False, False, 0),
            ("h32_16k_recompute", 32, (0, 65536), None, True, False, False, 13),
            ("h32_16k_inferh", 32, (0, 65536), None, False, False, True, 12),
            ("h32_16k_trainsaved", 32, (0, 65536), None, True, True, False, 15),
            ("h16_8k_infer", 16, (0, 32768), None, False, False, False, 0),
            ("h16_8k_recompute", 16, (0, 32768), None, True, False, False, 13),
            ("packed_8k_infer", 64, (0, 2048, 4096, 6144, 26624, 28672, 30720, 32768), None, False, False, False, 0),
            ("packed_8k_recompute", 64, (0, 2048, 4096, 6144, 26624, 28672, 30720, 32768), None, True, False, False, 13),
            ("tight64_8k_infer", 64, (0, 32768), 64, False, False, False, 0),
            ("tight64_8k_recompute", 64, (0, 32768), 64, True, False, False, 13),
            ("h48_8k_inferh_unaligned", 48, (0, 32768), None, False, False, True, 12),
        )
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            for name, heads, cu, max_mb, tr, dr, ris, exp_key in cases:
                state, cp = _make_state_and_session(
                    world=4, k_local=4, heads=max(64, heads),
                    mr_tree=True, mr_auto=True, max_cache_mb=max_mb,
                )
                for lay in LAYOUTS:
                    with self.subTest(case=name, layout=lay):
                        wire, _, proto, kid = _resolve(
                            state, cp, cu, heads=heads, layout=lay,
                            save_training=tr, disable_recompute=dr,
                            return_intermediate_states=ris,
                        )
                        self.assertEqual(proto[0], 6)
                        self.assertTrue(proto[2])
                        self.assertEqual(kid, exp_key)

    def test_explicit_mr_force_and_cp8_cp16_multinode_stay_on_mr_keys_0_12_15(self):
        expected_mr_keys = {
            "Infer": 0,
            "InferH": 12,
            "Recompute": 13,
            "RecomputeDyn": 14,
            "TrainSaved": 15,
        }
        configs = (
            ("cp4_explicit_mr", 4, 4, False, False, 16384),
            ("cp4_auto_mr_force", 4, 4, True, True, 16384),
            ("cp4_2x2_multinode_auto", 4, 2, True, False, 8192),
            ("cp8_auto_16k", 8, 8, True, False, 16384),
            ("cp16_2x8_auto_16k", 16, 8, True, False, 16384),
        )
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            for cfg_name, world, k_local, mr_auto, mr_force, t_local in configs:
                state, cp = _make_state_and_session(
                    world=world, k_local=k_local, heads=64,
                    mr_tree=True, mr_auto=mr_auto, mr_force=mr_force,
                )
                cu = (0, t_local * world)
                for sp_name, tr, dr, ris, sg, lb in SAVE_POLICIES:
                    for lay in LAYOUTS:
                        with self.subTest(cfg=cfg_name, save=sp_name, layout=lay):
                            wire, _, proto, kid = _resolve(
                                state, cp, cu, heads=64, layout=lay,
                                save_training=tr, disable_recompute=dr,
                                return_intermediate_states=ris, safe_gate=sg, lower_bound=lb,
                            )
                            self.assertEqual(proto[0], 6)
                            self.assertTrue(proto[2])
                            self.assertEqual(kid, expected_mr_keys[sp_name])

    def test_saved_mr_level_1_consistent_across_all_layouts(self):
        # Under saved_mr_level=1, InferH and Recompute use MR (K12/K13), while TrainSaved
        # falls back out of MR across ALL 4 layouts identically.
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            state, cp = _make_state_and_session(
                world=8, k_local=8, heads=64, mr_tree=True, mr_auto=True, saved_mr_level=1,
            )
            cu = (0, 8192 * 8)
            for lay in LAYOUTS:
                _, _, p_ih, k_ih = _resolve(state, cp, cu, heads=64, layout=lay, return_intermediate_states=True)
                _, _, p_rc, k_rc = _resolve(state, cp, cu, heads=64, layout=lay, save_training=True)
                _, _, p_ts, k_ts = _resolve(state, cp, cu, heads=64, layout=lay, save_training=True, disable_recompute=True)
                self.assertTrue(p_ih[2] and k_ih == 12)
                self.assertTrue(p_rc[2] and k_rc == 13)
                self.assertFalse(p_ts[2])
                self.assertEqual(k_ts, 21)

    def test_sticky_mr_preserved_under_cp4_auto_for_all_layouts(self):
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            state, cp = _make_state_and_session(world=4, k_local=4, heads=64, mr_tree=True, mr_auto=True)
            # Simulate an active prior single-node MR window (mode=6, algo=_NORMAL, k=4, H=64, width=0)
            state._last_window_key = (6, shmem._NORMAL, 4, 64, False, 0, 0, False, 0, False, False, False)
            state._last_saved = False
            cu = (0, 64 * 4)
            for lay in LAYOUTS:
                with self.subTest(layout=lay):
                    # context.py uses mode=2 for short T<=64 batches; sticky MR pins it back to mode=6
                    wire, _, proto, kid = _resolve(
                        state, cp, cu, heads=64, layout=lay, batch_exchange_mode=2,
                    )
                    self.assertEqual(proto[0], 6)
                    self.assertTrue(proto[2])
                    self.assertEqual(kid, 0)

    def test_batch_protocol_cache_isolates_mr_auto_and_mr_force(self):
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            state, cp = _make_state_and_session(world=4, k_local=4, heads=64, mr_tree=True, mr_auto=True)
            meta = metadata.build_contiguous_metadata([0, 8192 * 4], rank=1, world_size=4)
            # Reuse the exact same batch and _protocol_cache across mutations!
            batch = NS(session=cp, metadata=meta, exchange_mode=6, _protocol_cache={})
            kw = dict(
                layout=0, save_training=True, disable_recompute=False,
                return_intermediate_states=False, safe_gate=True, lower_bound=-5.0,
                use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
            )
            w1, _, p1, _ = state._batch_protocol(batch, 64, **kw)
            self.assertEqual((p1[0], p1[2]), (6, True))

            # Flip _mr_auto=False on same batch -> distinct cache key, stays MR (K13)
            cp._mr_auto = False
            w2, _, p2, _ = state._batch_protocol(batch, 64, **kw)
            self.assertEqual((p2[0], p2[2]), (6, True))
            self.assertEqual(w2, w1)

            # Flip _mr_auto=True, _mr_force=True on same batch -> distinct cache key, stays MR
            cp._mr_auto = True
            cp._mr_force = True
            w3, _, p3, _ = state._batch_protocol(batch, 64, **kw)
            self.assertEqual((p3[0], p3[2]), (6, True))

            # Flip _mr_force=False back -> cache hit with identical MR wire
            cp._mr_force = False
            w4, _, p4, _ = state._batch_protocol(batch, 64, **kw)
            self.assertEqual((p4[0], p4[2]), (6, True))
            self.assertEqual(w4, w1)
            self.assertEqual(len(batch._protocol_cache), 3)

    def test_preflight_switches_and_mr_auto_disagreement_rejected(self):
        boot = kcp_helpers.Bootstrap()
        self.addCleanup(boot.doCleanups)
        boot.setUp()

        cp_auto = boot.create()
        self.assertTrue(cp_auto._mr_tree and cp_auto._mr_auto)

        cp_explicit = boot.create(multiroot=True)
        self.assertTrue(cp_explicit._mr_tree and not cp_explicit._mr_auto)

        cp_off = boot.create(multiroot=False)
        self.assertFalse(cp_off._mr_tree or cp_off._mr_auto)

        cp_ptp = boot.create(exchange_mode="ptp_scan_em")
        self.assertFalse(cp_ptp._mr_tree or cp_ptp._mr_auto)

        # Cross-rank disagreement: rank 1 has multiroot=None (mr_auto=True), peer has mr_auto=False
        boot.peer = lambda sig: dict(sig, mr_auto=False)
        with self.assertRaisesRegex(ValueError, "CP ranks disagree.*mr_auto"):
            boot.create()

    def test_native_cpp_budget_parity_for_saved_mr_and_stream_wires(self):
        # Verify C++ kcp_forward_policy.cpp agrees on workers and rolling budget with Python wire
        # words for both newly unlocked non-TND Saved MR (Keys 12..15) and CP4 auto Stream (Keys 16..21).
        rows, expected = [], []
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            # 1) CP8 auto BNSD (layout=0) Recompute & TrainSaved at T=16384 -> Saved MR (768 MiB cap)
            s8, cp8 = _make_state_and_session(world=8, k_local=8, heads=64, mr_tree=True, mr_auto=True)
            for tr, dr, ris in ((True, False, False), (True, True, False), (False, False, True)):
                w, _, p, _ = _resolve(s8, cp8, (0, 16384 * 8), heads=64, layout=0,
                                      save_training=tr, disable_recompute=dr, return_intermediate_states=ris)
                self.assertTrue(p[2])
                rows.append(f"{w} 64 16384 {int((tr and dr) or ris)} {int(dr or ris)}\n")
                expected.append(f"{p[5]} {p[5]}")
            # 2) CP4 auto TND (layout=2) Recompute at T=16384 -> MR (Key 13); explicit ptp_scan_em -> FLAT Stream
            s4, cp4 = _make_state_and_session(world=4, k_local=4, heads=64, mr_tree=True, mr_auto=True)
            w4, _, p4, _ = _resolve(s4, cp4, (0, 16384 * 4), heads=64, layout=2, save_training=True)
            self.assertEqual((p4[0], p4[2]), (6, True))
            rows.append(f"{w4} 64 16384 0 0\n")
            expected.append("64 64")
            s4s, cp4s = _make_state_and_session(world=4, k_local=4, heads=64, mr_tree=False, exchange_mode=2)
            w4s, _, p4s, _ = _resolve(s4s, cp4s, (0, 16384 * 4), heads=64, layout=2, save_training=True)
            self.assertEqual((p4s[0], p4s[2], (w4s >> 37) & 0xF), (2, False, shmem._STREAM))
            rows.append(f"{w4s} 64 16384 0 0\n")
            expected.append("64 64")

        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "kcp_forward_policy"
            subprocess.run(
                ["c++", "-std=c++17", "-I", ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd",
                 ROOT / "tests/kcp_forward_policy.cpp", "-o", exe],
                check=True,
            )
            out = subprocess.run([exe, "--budgets"], input="".join(rows),
                                 text=True, capture_output=True, check=True).stdout.splitlines()
        self.assertEqual(out, expected)


if __name__ == "__main__":
    unittest.main()
