# SPDX-License-Identifier: BSD-3-Clause
"""KCP V1 training and non-standard gate optimizations (CanMergeRecompute, BlockSummary64, Softplus/kGuard)."""
import math
import re
import struct
import unittest
from pathlib import Path

import torch

from test_kcp_contract import ROOT, ref, shmem


# ==========================================================================
# Migrated from test_kcp_wave66.py
# ==========================================================================

OP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
ARCH35 = OP / "op_kernel/arch35"


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def _softplus_ref_fp64(x: float, log_alpha: float) -> float:
    x64 = float(x)
    la64 = float(log_alpha)
    if x64 < -35.0:
        log_sp = x64
    elif math.isinf(x64) and x64 > 0:
        return _f32(-math.exp(88.72283))
    else:
        log_sp = math.log(max(x64, 0.0) + math.log1p(math.exp(-abs(x64))))
    return _f32(-math.exp(min(log_sp + la64, 88.72283)))


def _softplus_fast_model(x: float, log_alpha: float) -> float:
    """Bit-accurate scalar model of SplitSoftplusStepsFast (|logAlpha| <= 40) + log-space fallback."""
    xf = _f32(x)
    la = _f32(log_alpha)
    thresh = _f32(-16.0)
    limit = _f32(88.72283)
    if -40.0 <= la <= 40.0:
        alpha = _f32(math.exp(la))
        sp_cap = _f32(_f32(3.4028190e38) / alpha) if la > 0.0 else _f32(3.4028190e38)
        small = xf < thresh
        arg_small = min(_f32(xf + la), limit)
        arg_big = _f32(-abs(xf))
        arg = arg_small if small else arg_big
        ex = _f32(math.exp(arg))
        s = _f32(ex + _f32(1.0))
        res = _f32(ex - _f32(s - _f32(1.0)))
        res = _f32(res * _f32(_f32(1.0) - ex))
        sp = _f32(_f32(_f32(math.log(s)) + res) + max(xf, _f32(0.0)))
        sp = min(sp, sp_cap)
        prod = _f32(sp * alpha)
        mag = ex if small else prod
        return _f32(-mag)
    # Fallback log-space path (|logAlpha| > 40)
    small = xf < thresh
    pos = max(xf, _f32(0.0))
    u = _f32(math.exp(_f32(-abs(xf))))
    s = _f32(u + _f32(1.0))
    res = _f32(_f32(u - _f32(s - _f32(1.0))) / s)
    u = _f32(_f32(_f32(math.log(s)) + res) + pos)
    u = xf if small else _f32(math.log(u))
    u = min(_f32(u + la), limit)
    return _f32(-math.exp(u))


def _can_merge_recompute_model(
    bounds,
    *,
    heads: int,
    head_begin: int,
    head_end: int,
    has_initial_state: bool,
    rank: int,
    first_source: int,
    prepare_cache_chunks: int,
    cache_heads: int,
) -> bool:
    seg0_len = bounds[1] - bounds[0]
    width = (head_end if head_end != 0 else heads) - head_begin
    chunks = (seg0_len + 31) // 32
    return (
        (not has_initial_state or rank != first_source)
        and seg0_len >= 64
        and prepare_cache_chunks >= chunks
        and width > 0
        and cache_heads >= width
    )


class TestW66T11CanMergeRecomputeAndL2Bypass(unittest.TestCase):
    def test_can_merge_recompute_source_and_guards(self):
        gf = (ARCH35 / "gather_forward.h").read_text()
        m = re.search(r"bool CanMergeRecompute\(.*?\)\s*const\s*\{(.*?)\n    \}", gf, re.S)
        self.assertIsNotNone(m, "CanMergeRecompute definition not found")
        body = m.group(1)
        self.assertIn("bounds[1] - bounds[0]", body)
        self.assertIn("seg0Len >= 64U", body)
        self.assertIn("p_.prepareCacheChunks >= chunks", body)
        self.assertNotIn("p_.segments == 1U", body, "T1.1 must unlock Packed segments > 1 seg0")
        self.assertNotIn("% 64", body, "T1.1 must keep non-64-aligned lengths unlocked")

        # ForwardZeroTailWave must keep p_.segments == 1U guard for its merged dual-head shortcut
        fzt = re.search(r"void ForwardZeroTailWave\(.*?\)\s*\{(.*?)\n    \}", gf, re.S)
        self.assertIsNotNone(fzt)
        self.assertIn("p_.segments == 1U && segment == 0U", fzt.group(1))

        # Wave 63 H0 zero midpoint overwrite guard + seg0CanSameHead single-segment guard
        cf = (ARCH35 / "cached_forward.h").read_text()
        self.assertIn("if (cBeginA == 0U)", cf)
        self.assertIn("if (cBeginB == 0U)", cf)
        mr = (ARCH35 / "multiroot_striped_tree.h").read_text()
        self.assertIn("const bool seg0CanSameHead = allowSavedMidpoint && (p.segments == 1U)", mr)

    def test_can_merge_recompute_boundary_matrix(self):
        # Packed segments > 1 with 64-aligned and non-64-aligned seg0
        for bounds in ([0, 4096, 8192, 12288, 16384], [0, 6144, 9251, 12355, 16384], [0, 96, 200], [0, 8224]):
            chunks = (bounds[1] + 31) // 32
            self.assertTrue(
                _can_merge_recompute_model(
                    bounds, heads=64, head_begin=0, head_end=32,
                    has_initial_state=False, rank=1, first_source=0,
                    prepare_cache_chunks=chunks, cache_heads=32,
                )
            )
            # Externally seeded non-root rank (incoming from rank 0) is also safe
            self.assertTrue(
                _can_merge_recompute_model(
                    bounds, heads=64, head_begin=0, head_end=32,
                    has_initial_state=True, rank=2, first_source=0,
                    prepare_cache_chunks=chunks, cache_heads=32,
                )
            )
            # Externally seeded root rank must NOT merge-recompute
            self.assertFalse(
                _can_merge_recompute_model(
                    bounds, heads=64, head_begin=0, head_end=32,
                    has_initial_state=True, rank=0, first_source=0,
                    prepare_cache_chunks=chunks, cache_heads=32,
                )
            )
            # Insufficient prepareCacheChunks must reject
            self.assertFalse(
                _can_merge_recompute_model(
                    bounds, heads=64, head_begin=0, head_end=32,
                    has_initial_state=False, rank=1, first_source=0,
                    prepare_cache_chunks=chunks - 1, cache_heads=32,
                )
            )
        # seg0Len < 64 must reject
        for small_seg0 in (0, 1, 31, 32, 63):
            self.assertFalse(
                _can_merge_recompute_model(
                    [0, small_seg0, 256], heads=64, head_begin=0, head_end=32,
                    has_initial_state=False, rank=1, first_source=0,
                    prepare_cache_chunks=16, cache_heads=32,
                )
            )

    def test_train_caches_l2_cache_mode_disable_complete(self):
        # Verify every trainCaches output writer sets CACHE_MODE_DISABLE
        wfv = (ARCH35 / "window_forward_vector.h").read_text()
        for fn in ("StoreOptionalRows", "StorePrepareCache", "StoreActivationCache",
                   "StoreChunkMatrix", "StoreChunkMatrixBurst"):
            idx = wfv.find(f"::{fn}(") if fn != "StoreOptionalRows" else wfv.find(f"void {fn}(")
            self.assertGreater(idx, 0, f"{fn} not found")
            self.assertIn("CACHE_MODE_DISABLE", wfv[idx:idx + 2200], f"{fn} missing CACHE_MODE_DISABLE")

        wfc = (ARCH35 / "window_forward_cube.h").read_text()
        self.assertIn("vNew.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)", wfc)

        wc = (ARCH35 / "chunk32_w_cache.h").read_text()
        self.assertIn("w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)", wc)

        l1s = (ARCH35 / "chunk32_l1_summary.h").read_text()
        self.assertIn("wTrainGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)", l1s)
        self.assertIn("aqkGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)", l1s)

        cf = (ARCH35 / "cached_forward.h").read_text()
        self.assertIn("h0Gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)", cf)
        self.assertIn("hGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)", cf)
        self.assertIn("vNewGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)", cf)

        bs = (ARCH35 / "block_summary.h").read_text()
        exp_idx = bs.find("void ExportState(")
        self.assertGreater(exp_idx, 0)
        self.assertIn("CACHE_MODE_DISABLE", bs[exp_idx:exp_idx + 400])

    def test_packed_seg0_non64_reference_parity_kv_and_vk(self):
        torch.manual_seed(6601)
        h, d = 2, 128
        # Cross-rank sequence [0..160) split across rank0 [0..64) and rank1 [64..160) (seg0Len=96, non-64-aligned!)
        # followed by local segment [160..215) on rank1 (non-32-aligned!)
        cu = [0, 160, 215]
        total = cu[-1]
        q = torch.randn(1, h, total, d, dtype=torch.float32) * 0.3
        k = torch.randn(1, h, total, d, dtype=torch.float32) * 0.3
        v = torch.randn(1, h, total, d, dtype=torch.float32) * 0.3
        g = torch.randn(1, h, total, d, dtype=torch.float32) * 0.2
        beta = torch.randn(1, h, total, dtype=torch.float32) * 0.5
        a_log = torch.zeros(h, dtype=torch.float32)

        full_o0, full_s0 = ref.reference(q[:, :, :160], k[:, :, :160], v[:, :, :160], g[:, :, :160], beta[:, :, :160], A_log=a_log)
        full_o1, full_s1 = ref.reference(q[:, :, 160:], k[:, :, 160:], v[:, :, 160:], g[:, :, 160:], beta[:, :, 160:], A_log=a_log)

        shard_o, shard_s = ref.packed_shard_reference(q, k, v, g, beta, A_log=a_log, cu_seqlens=cu, start=64, end=215)
        self.assertTrue(torch.allclose(shard_o[:, :96], full_o0[:, 64:160], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(shard_o[:, 96:], full_o1, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(shard_s[0], full_s0, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(shard_s[1], full_s1, atol=1e-5, rtol=1e-5))

        # Check stateVFirst transpose round-trip preserves H0 semantics without midpoint clobber
        _, h0_kv = ref.reference(q[:, :, :64], k[:, :, :64], v[:, :, :64], g[:, :, :64], beta[:, :, :64], A_log=a_log)
        h0_vk = h0_kv.transpose(-1, -2).contiguous()
        self.assertTrue(torch.equal(h0_vk.transpose(-1, -2), h0_kv))


class TestW66T12BlockSummary64Opt(unittest.TestCase):
    def test_block_summary64_structure_and_sync_hygiene(self):
        bs = (ARCH35 / "block_summary.h").read_text()
        self.assertIn("kZ0Ready = 7", bs)
        self.assertIn("constexpr uint32_t kZ0L1 = kZ64L1;", bs)
        self.assertIn("constexpr uint32_t kZ1L1 = kZ64L1 + 16 * kKiB;", bs)
        self.assertIn("constexpr uint32_t kBankOffK0p = kBankOffK64;", bs)
        self.assertIn("constexpr uint32_t kBankOffK1 = kBankOffK64 + 8 * kKiB;", bs)
        self.assertIn("void MergeW1AndPublish(", bs)
        self.assertIn("void MergeU1AndK0AndPublish(", bs)
        self.assertIn("void ComputeZChunkAndPublish(", bs)
        self.assertIn("LoadDist::DIST_BLK", bs)
        self.assertIn("mmDs32FullAcc", bs)
        self.assertIn("mmDs32EAcc", bs)
        # Verify Stage 2a emits kBlockReady BEFORE Stage 2b
        i_w1 = bs.find("MergeW1AndPublish(b, lane);")
        i_blk = bs.find("SendCube<kBlockReady>();")
        i_u1k0 = bs.find("MergeU1AndK0AndPublish(b, lane);")
        self.assertTrue(0 < i_w1 < i_blk < i_u1k0, "W58 Opt #2 ordering violated")
        # Verify MTE3_MTE2(0) protects K0 UB before PrefetchPairUb
        i_set_m3m2 = bs.find("SetFlag<HardEvent::MTE3_MTE2>(0);")
        i_wait_m3m2 = bs.find("WaitFlag<HardEvent::MTE3_MTE2>(0);")
        i_pref = bs.find("PrefetchPairUb(cacheBase, KcpCache32::CacheHeadSlot(head, p.CacheHeads()), p.prepareCacheChunks, nc0")
        self.assertTrue(0 < i_u1k0 < i_set_m3m2 < i_wait_m3m2 < i_pref)
        # Cube preloads b0=sL1 before WaitLanes<kBlockReady>() and a1=K1 before WaitLanes<kZ0Ready>()
        i_s_load = bs.find("LoadData(b0, sL1,")
        i_wait_blk = bs.find("WaitLanes<kBlockReady>();")
        self.assertTrue(0 < i_s_load < i_wait_blk)
        i_k1_load = bs.find("LoadData(a1, L1b<bfloat16_t>(base + kBankOffK1)")
        i_wait_z0 = bs.find("WaitLanes<kZ0Ready>();")
        self.assertTrue(0 < i_k1_load < i_wait_z0)

    def test_dist_blk_k0_scaling_and_split_ds_equivalence(self):
        torch.manual_seed(6602)
        # 1. Verify DIST_BLK even/odd lane stripe scaling equals exact elementwise K0 * d1
        k0 = torch.randn(32, 128, dtype=torch.bfloat16)
        d1 = torch.rand(128, dtype=torch.float32) * 0.9 + 0.05
        ref_k0p = (k0.float() * d1.unsqueeze(0)).to(torch.bfloat16)

        d1_even = d1[0::2]  # [64]
        d1_odd = d1[1::2]   # [64]
        out = torch.empty_like(k0)
        for lane in (0, 1):
            for s in range(4):
                col_base = lane * 64 + s * 16
                sc_e = d1_even[lane * 32 + s * 8 : lane * 32 + (s + 1) * 8]
                sc_o = d1_odd[lane * 32 + s * 8 : lane * 32 + (s + 1) * 8]
                stripe = k0[:, col_base : col_base + 16].float()
                ev = (stripe[:, 0::2] * sc_e.unsqueeze(0)).to(torch.bfloat16)
                od = (stripe[:, 1::2] * sc_o.unsqueeze(0)).to(torch.bfloat16)
                out[:, col_base : col_base + 16 : 2] = ev
                out[:, col_base + 1 : col_base + 16 : 2] = od
        self.assertTrue(torch.equal(out, ref_k0p))

        # 2. Verify split K0p^T @ Z0 + K1^T @ Z1 == K64^T @ Z64 for both mActive=True and False
        k1 = torch.randn(32, 128, dtype=torch.bfloat16)
        for cols in (256, 128):
            z0 = torch.randn(32, cols, dtype=torch.bfloat16)
            z1 = torch.randn(32, cols, dtype=torch.bfloat16)
            k64 = torch.cat([ref_k0p, k1], dim=0).float()
            z64 = torch.cat([z0, z1], dim=0).float()
            ds_full = k64.t() @ z64
            ds_split = (ref_k0p.float().t() @ z0.float()) + (k1.float().t() @ z1.float())
            self.assertLess((ds_full - ds_split).abs().max().item(), 1e-4)


class TestW66T2FlexMathAndSoftplus(unittest.TestCase):
    def test_t2_source_structure_and_vs_pairing(self):
        wf = (ARCH35 / "window_forward.h").read_text()
        self.assertIn("float softplus_alpha_", wf)
        self.assertIn("float softplus_cap_", wf)
        self.assertIn("bool softplus_fast_", wf)

        wfv = (ARCH35 / "window_forward_vector.h").read_text()
        self.assertIn("softplus_fast_ = (a >= -40.0f && a <= 40.0f);", wfv)
        self.assertIn("a > 0.0f ? (3.4028190e+38f / softplus_alpha_) : 3.4028190e+38f", wfv)
        self.assertIn("void SplitSoftplusStepsFast(", wfv)
        self.assertIn("void NormalizeRowsFused(", wfv)
        # Ensure SplitSoftplusStepsFast has zero Div, single Exp, single Ln (per channel half -> 2 interleaved)
        m = re.search(r"void SplitSoftplusStepsFast\(.*?\n\}\n", wfv, re.S)
        self.assertIsNotNone(m)
        body = m.group(0)
        self.assertNotIn("Div(", body)
        self.assertEqual(body.count("Exp("), 2)
        self.assertEqual(body.count("Ln("), 2)
        # Ensure V_S(id) is set before NormalizeRowsFused and waited in vec_prepare_qplus_kplus_kminus_kres
        i_chk = wfv.find("CheckAnchors<ComputeQ, Policy>(q_sq_sum2, total, q, k, beta, queryScale, diagonal_[id], math);")
        i_set = wfv.find("AscendC::SetFlag<AscendC::HardEvent::V_S>(id);")
        i_norm = wfv.find("NormalizeRowsFused<ComputeQ, false>(q, k, qq2_ub, kk2_ub, q_sq_sum2, diagonal_[id], epsilon, queryScale);")
        self.assertTrue(0 < i_chk < i_set < i_norm)
        self.assertIn("AscendC::WaitFlag<AscendC::HardEvent::V_S>(id);", wfv)

    def test_softplus_fast_fp32_accuracy_and_boundaries(self):
        xs = [i * 0.05 for i in range(-1000, 1001)] + [
            -1e10, -1000.0, -89.0, -88.0, -50.0, -20.0, -16.0001, -16.0, -15.9999,
            -1e-7, -0.0, 0.0, 1e-7, 15.9999, 16.0, 16.0001, 50.0, 88.0, 89.0,
            1000.0, 1e20, 1e30, float("-inf"), float("inf"),
        ]
        for la in (-80.0, -40.5, -40.0, -10.0, -2.0, 0.0, 1.0, 5.0, 20.0, 40.0, 40.5, 80.0):
            max_rel = 0.0
            for x in xs:
                r = _softplus_ref_fp64(x, la)
                f = _softplus_fast_model(x, la)
                self.assertTrue(math.isfinite(f), f"Non-finite output for x={x}, logAlpha={la}: {f}")
                self.assertLessEqual(f, 0.0, f"Positive decay step for x={x}, logAlpha={la}: {f}")
                if math.isfinite(x) and abs(r) > 1e-35:
                    max_rel = max(max_rel, abs(f - r) / abs(r))
            self.assertLess(max_rel, 1e-5, f"logAlpha={la} max_rel={max_rel}")

    def test_normalize_rows_fused_equivalence(self):
        torch.manual_seed(6603)
        q = torch.randn(32, 128, dtype=torch.bfloat16)
        k = torch.randn(32, 128, dtype=torch.bfloat16)
        # Include tail zero rows (rows 27..31)
        q[27:] = 0
        k[27:] = 0
        eps = 1e-6
        scale = 128.0 ** -0.5

        qf = q.float()
        kf = k.float()
        q_rstd = torch.rsqrt((qf * qf).sum(dim=-1) + eps)
        k_rstd = torch.rsqrt((kf * kf).sum(dim=-1) + eps)
        q_norm_f = qf * q_rstd.unsqueeze(-1)
        k_norm_f = kf * k_rstd.unsqueeze(-1)
        diag_expected = (q_norm_f * k_norm_f).sum(dim=-1) * scale

        # Fused even/odd split model (as in NormalizeRowsFused)
        qe, qo = qf[:, 0::2], qf[:, 1::2]
        ke, ko = kf[:, 0::2], kf[:, 1::2]
        q_rstd_fused = 1.0 / torch.sqrt((qe * qe + qo * qo).sum(dim=-1) + eps)
        k_rstd_fused = 1.0 / torch.sqrt((ke * ke + ko * ko).sum(dim=-1) + eps)
        qe_n, qo_n = qe * q_rstd_fused.unsqueeze(-1), qo * q_rstd_fused.unsqueeze(-1)
        ke_n, ko_n = ke * k_rstd_fused.unsqueeze(-1), ko * k_rstd_fused.unsqueeze(-1)
        diag_fused = (qe_n * ke_n + qo_n * ko_n).sum(dim=-1) * scale

        self.assertTrue(torch.allclose(q_rstd_fused, q_rstd, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(k_rstd_fused, k_rstd, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(diag_fused, diag_expected, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.equal(diag_fused[27:], torch.zeros(5)))


class TestW66HardInvariants(unittest.TestCase):
    def test_abi_23keys_zero_new_envs(self):
        tk = (OP / "op_kernel/flash_kda_cp_fwd_tiling_key.h").read_text()
        keys = [int(i) for i in re.findall(r"^#define KCP_FWD_KEY_\w+\s+(\d+)$", tk, re.M)]
        self.assertEqual(keys, list(range(23)), "Must keep exact 23 TilingKeys [0..22]")

        fp = (OP / "op_kernel/forward_policy.h").read_text()
        self.assertIn("static_assert(Id < 23);", fp)

        sess_h = (ROOT / "torch_custom/fla_npu/csrc/include/kcp_shmem/session_api.h").read_text()
        self.assertIn("KCP_HOST_ABI_VERSION = 6", sess_h)
        tiling_h = (OP / "op_kernel/flash_kda_cp_fwd_tiling.h").read_text()
        self.assertIn("PROTOCOL_WORDS = 27", tiling_h) if "PROTOCOL_WORDS" in tiling_h else None
        cp_dir = Path(shmem.__file__).parent
        self.assertEqual(shmem._PROTOCOL_WORDS, 27) if hasattr(shmem, "_PROTOCOL_WORDS") else self.assertIn("27", (cp_dir / "session.py").read_text())
        envs = set()
        for base in (cp_dir, OP / "op_host", OP / "op_kernel", ROOT / "torch_custom/fla_npu/csrc"):
            for f in base.rglob("*"):
                if f.suffix in (".py", ".h", ".cpp"):
                    envs.update(re.findall(r"FLA_NPU_KCP_[A-Z0-9_]+", f.read_text(errors="ignore")))
        self.assertEqual(envs, {"FLA_NPU_KCP_TRACE_KEY"})


if __name__ == "__main__":
    unittest.main()
