# SPDX-License-Identifier: BSD-3-Clause
"""Compare actual session wire words to the native tiling budget helpers."""
from itertools import product
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from test_kcp_contract import ROOT, metadata, shmem
import test_kcp_wave43 as wave43


def native_budgets(rows):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "policy"
        subprocess.run(["c++", "-std=c++17", "-I", ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd",
                        ROOT / "tests/kcp_forward_policy.cpp", "-o", exe], check=True)
        result = subprocess.run([exe, "--budgets"], input="".join(rows), text=True,
                                stdout=subprocess.PIPE, check=True)
        return result.stdout.splitlines()


class Wave45(unittest.TestCase):
    def test_full_core_first(self):
        for t, width, mb in ((16384, 64, 1166), (32768, 64, 2302),
                             (65536, 64, 4574), (131072, 32, 4574), (262144, 16, 4574)):
            actual = shmem._compute_mr_batch_heads(t, 64, 4, workers=32)
            self.assertEqual(actual, width)
            self.assertEqual((30 << 20) + actual * (t // 64) * 72704, mb << 20)
        for t, width, mb in ((16384, 128, 2302), (32768, 128, 4574),
                             (65536, 32, 2302), (131072, 32, 4574), (262144, 16, 4574)):
            actual = shmem._compute_mr_batch_heads(t, 128, 4, workers=32)
            self.assertEqual(actual, width)
            self.assertEqual((30 << 20) + actual * (t // 64) * 72704, mb << 20)
        for t in (4096, 8192, 16384, 32768, 65536):
            self.assertEqual(shmem._compute_mr_batch_heads(t, 64, 4, workers=32), 64)
        for t, mb, width in ((16384, 1280, 64), (32768, 768, 16), (32768, 512, 12),
                             (32768, 1165, 16), (32768, 1166, 32), (32768, 2560, 64), (32768, 5120, 64)):
            self.assertEqual(shmem._compute_mr_batch_heads(t, 64, 4, workers=32, max_total_ws_mb=mb), width)
        self.assertEqual(shmem._compute_mr_batch_heads(131072, 64, 4, workers=24), 24)
        self.assertEqual(shmem._compute_mr_batch_heads(131072, 64, 4, workers=22), 20)

    def test_inclusive_soft_limit_and_guarded_scratch(self):
        # 128 heads at 32K use 4544 MiB. Add 14 MiB tail and a 562 MiB reserve -> 5120 MiB exact limit.
        args = dict(reserve_bytes=562 << 20)
        self.assertEqual(shmem._compute_mr_batch_heads(32768, 128, 4, workers=32, **args), 128)
        self.assertEqual(shmem._compute_mr_batch_heads(32768, 128, 4, workers=32, guarded=True, **args), 32)
        self.assertEqual(shmem._compute_mr_batch_heads(32768, 64, 4, workers=32, max_total_ws_mb=1166, guarded=True), 16)
        self.assertEqual(shmem._compute_mr_batch_heads(32768, 64, 4, workers=32, max_total_ws_mb=1167, guarded=True), 32)

    def bootstrap(self):
        fixture = wave43.Bootstrap()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        return fixture

    def test_auto_and_explicit_limit_must_disagree(self):
        fixture = self.bootstrap()
        fixture.peer = lambda signature: dict(signature, max_cache_mb=5120)
        with self.assertRaisesRegex(ValueError, "disagree.*max_cache_mb"):
            fixture.create()
        fixture.host.uid.assert_not_called()

    def test_native_parity(self):
        fixture = self.bootstrap()
        rows, expected = [], []
        budgets = (64, 512, 768, 1165, 1166, 1280, 2560, 5120, 8192)
        shapes = list(product((16, 32, 48, 64, 96, 128), (2, 4, 8),
                              (2048, 4096, 8192, 16384, 32768, 65536, 131072),
                              ("plain", "recompute", "intermediate", "saved", "flat")))
        for mb in (None, *budgets):
            cp = fixture.create(multiroot=True, max_cache_mb=mb, exchange_mode="hierarchical_scan")
            self.assertEqual(cp._auto_cache, mb is None)
            cp.num_heads = 128
            for heads, k, tokens, mode in shapes:
                # CP2 has too few MR slots. Use CP4 with two nodes to exercise K=2 MR.
                world = k if mode == "flat" else max(4, k)
                cp.local_world_size, cp.world_size = k, world
                meta = metadata.build_contiguous_metadata([0, tokens * world], rank=1, world_size=world)
                batch = SimpleNamespace(session=cp, metadata=meta, exchange_mode=2 if mode == "flat" else 6)
                wire, chunks, sig = cp._shmem.resolve_protocol(
                    heads, batch, save_training=mode in ("recompute", "saved"),
                    disable_recompute=mode == "saved", return_intermediate_states=mode == "intermediate",
                    safe_gate=True, lower_bound=-5., use_gate_in_kernel=True,
                    use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
                mr, saved_state = mode != "flat", mode in ("intermediate", "saved")
                self.assertEqual(sig[2], mr)
                self.assertEqual(wire >> 50, mb - 1 if mb else 0)
                workers = sig[22]
                limit = mb
                if saved_state and limit is not None:
                    limit = min(limit, 768)
                fit = min(heads, shmem._cache_capacity(tokens, workers, 16 << 20, limit, bool(chunks),
                                                       mr_heads=heads if mr else 0))
                self.assertEqual(sig[13:16], tuple(fit >= min(heads, n) for n in (heads, workers, 2 * workers)))
                width = (wire >> 20) & 255
                self.assertEqual(width, sig[5])
                if not mr:
                    stream = (wire >> 37) & 15 == shmem._STREAM
                    width = heads if sig[13] else 0
                    if stream and not sig[13]:
                        width = 2 * workers if sig[15] else workers
                    self.assertEqual(bool(wire & (1 << 47)), stream or sig[13])
                rows.append(f"{wire} {heads} {tokens} {int(saved_state)} {int(bool(chunks))}\n")
                expected.append((fit, width))
        # Restore the compiler environment cleared by the distributed fixture.
        fixture.doCleanups()
        answers = native_budgets(rows)
        self.assertEqual(len(answers), len(expected))
        for row, actual, wanted in zip(rows, answers, expected):
            self.assertEqual(tuple(map(int, actual.split())), wanted, row)
