# SPDX-License-Identifier: BSD-3-Clause
"""Wave 62 ABI v6 dynamic core decoupling and legacy AllGather/Key23 cleanup CPU tests."""

from itertools import product
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import ROOT, ascendc, metadata, shmem
import _kcp_test_helpers as kcp_helpers
from _kcp_test_helpers import native_budgets

CSRC = ROOT / "torch_custom/fla_npu/csrc"
OP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
COMMON = ROOT / "fla/ops/ascendc/common"


def _build_plan_so(tmp: Path) -> Path:
    for header in ("acl/acl_rt.h", "aclnn/opdev/platform.h", "shmem.h"):
        (tmp / header).parent.mkdir(parents=True, exist_ok=True)
        (tmp / header).touch()
    so = tmp / "plan.so"
    subprocess.run(
        ["c++", "-std=c++17", "-pthread", "-shared", "-fPIC", "-I", tmp,
         "-I", CSRC, "-I", CSRC / "include", "-I", COMMON,
         ROOT / "tests/kcp_forward_plan.cpp", "-o", so],
        check=True,
    )
    return so


def _build_native_probe(tmp: Path) -> Path:
    src = tmp / "probe_w62.cpp"
    src.write_text(
        '#include <cstdint>\n'
        '#include <iostream>\n'
        '#include "op_host/forward_plan.h"\n'
        'using namespace KcpShmem;\n'
        'int main() {\n'
        '    char kind;\n'
        '    while (std::cin >> kind) {\n'
        '        if (kind == \'W\') {\n'
        '            int64_t word; std::cin >> word;\n'
        '            WirePlan p{word};\n'
        '            std::cout << p.valid() << " " << p.agreed() << " " << p.workers()\n'
        '                      << " " << p.mode() << " " << p.twoWave() << " " << p.batch() << "\\n";\n'
        '        } else if (kind == \'F\') {\n'
        '            uint32_t h, w, k, slots, sig; std::cin >> h >> w >> k >> slots >> sig;\n'
        '            std::cout << FitsTwoWave(h, w, k, slots, sig) << "\\n";\n'
        '        }\n'
        '    }\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    exe = tmp / "probe_w62"
    subprocess.run(["c++", "-std=c++17", "-I", OP, src, "-o", exe], check=True)
    return exe


def _resolve_for_cores(world, k_local, heads, tokens, aic_cores, *, mr_2wave=False,
                       max_cache_mb=None, exchange_mode=6, multiroot=True):
    with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
        state = shmem._ShmemState(
            7, Mock(npu_stream=1), "cpu", None, tuple(range(world)),
            exchange_mode=exchange_mode, host=Mock(), supports_training_caches=True,
            platform_limits=(True, aic_cores, 16 << 20, 0, True, False),
            saved_mr_level=2,
        )
    session = shmem.FlashKdaCpSession(
        state, 0, world, max(heads, 1), local_world_size=k_local,
        mr_tree=multiroot, mr_2wave=mr_2wave, max_cache_mb=max_cache_mb,
    )
    meta = metadata.build_contiguous_metadata([0, tokens * world], rank=0, world_size=world)
    mode = metadata._select_batch_exchange_mode(session, state, meta)
    batch = metadata.FlashKdaCpContext(session, meta, Mock(), (0,), (0,), exchange_mode=mode)
    return state.resolve_protocol(
        heads, batch, save_training=False, disable_recompute=False,
        return_intermediate_states=False, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )


class Wave62DynamicCores(unittest.TestCase):
    def test_shmem_window_decoupled_from_cores_and_matches_native_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = shmem.HostLibrary(_build_plan_so(Path(tmp)))
            self.assertEqual(host._version(), 6)
            cfg = shmem.Config(0, 0, 8, 64, 1, 6, 0)
            plan = host.plan_forward(cfg)
            self.assertEqual((plan.arch, plan.layout_version, plan.supported_exchange_mask), (3510, 3, 0x64))
            self.assertEqual(plan.heap_bytes, 40 << 20)

            for num_nodes in (1, 2, 4, 8):
                world = 8 * num_nodes
                for heads in (16, 24, 32, 48, 64, 96, 128):
                    with patch.object(shmem, "host_library", return_value=host):
                        native = shmem.estimate_flash_kda_cp_memory_bytes(
                            world_size=world, num_heads=heads, local_world_size=8,
                            max_tokens_per_rank=128, aic_cores=32,
                        )
                    for cores in (16, 20, 24, 32, 48, 64):
                        with patch.object(shmem, "host_library", return_value=None):
                            offline = shmem.estimate_flash_kda_cp_memory_bytes(
                                world_size=world, num_heads=heads, local_world_size=8,
                                max_tokens_per_rank=128, aic_cores=cores,
                            )
                        self.assertEqual(offline["shmem_window_bytes"], native["shmem_window_bytes"])
                        self.assertEqual(offline["shmem_heap_bytes"], native["shmem_heap_bytes"])

            # CP4/CP8/CP16 log-slot heap reduction: 40/48/56 MiB -> 32/40/48 MiB (-8 MiB each).
            for world, expected_mb in ((4, 32), (8, 40), (16, 48)):
                with patch.object(shmem, "host_library", return_value=host):
                    est = shmem.estimate_flash_kda_cp_memory_bytes(
                        world_size=world, num_heads=64, local_world_size=min(8, world),
                        max_tokens_per_rank=128,
                    )
                self.assertEqual(est["shmem_heap_bytes"], expected_mb << 20)

    def test_wire_plan_bias1_workers_1_to_64_and_native_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = _build_native_probe(Path(tmp))
            queries = []
            expected = []
            for workers in (1, 2, 16, 20, 24, 32, 48, 63, 64):
                heads = workers
                word, _, sig = _resolve_for_cores(
                    world=8, k_local=8, heads=heads, tokens=128, aic_cores=workers,
                    exchange_mode=2, multiroot=False,
                )
                self.assertEqual(sig[22], workers)
                self.assertEqual(((word >> 41) & 63) + 1, workers)
                queries.append(f"W {word}\n")
                expected.append((1, 1, workers, 2, 0))
            out = subprocess.run([exe], input="".join(queries), text=True,
                                 stdout=subprocess.PIPE, check=True).stdout.splitlines()
            for line, exp in zip(out, expected):
                valid, agreed, w, mode, two_wave, _ = map(int, line.split())
                self.assertEqual((valid, agreed, w, mode, two_wave), exp)

    def test_two_wave_threshold_isomorphic_across_cores_and_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = _build_native_probe(Path(tmp))
            # N=4, K=8, world=32 -> signals=5, b_slots=2.
            # Exact threshold: H >= 2 * workers.
            for cores, h_pass, h_fail in ((16, 32, 30), (24, 48, 46), (32, 64, 62),
                                          (48, 96, 94), (64, 128, 126)):
                w_pass, _, sig_pass = _resolve_for_cores(
                    world=32, k_local=8, heads=h_pass, tokens=256, aic_cores=cores, mr_2wave=True,
                )
                self.assertTrue(sig_pass[4], f"expected 2-Wave pass for cores={cores}, H={h_pass}")
                self.assertTrue(w_pass & (1 << 18))
                self.assertEqual(sig_pass[22], cores)

                w_fail, _, sig_fail = _resolve_for_cores(
                    world=32, k_local=8, heads=h_fail, tokens=256, aic_cores=cores, mr_2wave=True,
                )
                self.assertFalse(sig_fail[4], f"expected 2-Wave reject for cores={cores}, H={h_fail}")
                self.assertFalse(w_fail & (1 << 18))

            # Full matrix parity between Python _fits_two_wave and C++ FitsTwoWave.
            queries, py_results = [], []
            for cores, heads, k_local, num_nodes in product(
                (16, 20, 24, 32, 48, 64), (16, 24, 32, 48, 64, 96, 128), (2, 4, 8), (1, 2, 4, 8)
            ):
                world = k_local * num_nodes
                if world < 2:
                    continue
                workers = min(cores, heads, 64)
                signals = (world - 1).bit_length()
                b_slots = (num_nodes - 1).bit_length() if num_nodes >= 2 else 0
                py_ok = shmem._fits_two_wave(heads, workers, k_local, b_slots, signals)
                queries.append(f"F {heads} {workers} {k_local} {b_slots} {signals}\n")
                py_results.append(int(py_ok))
            out = subprocess.run([exe], input="".join(queries), text=True,
                                 stdout=subprocess.PIPE, check=True).stdout.splitlines()
            self.assertEqual([int(x) for x in out], py_results)

    def test_mr_batch_heads_dynamic_alignment_and_native_budget_parity(self):
        with self.assertRaises(TypeError):
            shmem._compute_mr_batch_heads(8192, 64, 8)  # workers keyword is mandatory

        rows, expected = [], []
        for cores in (16, 20, 24, 32, 48, 64):
            for heads in (16, 24, 32, 48, 64, 96, 128):
                for tokens in (4096, 16384, 32768):
                    for limit in (None, 512, 1024):
                        word, _, sig = _resolve_for_cores(
                            world=32, k_local=8, heads=heads, tokens=tokens,
                            aic_cores=cores, max_cache_mb=limit,
                        )
                        workers = sig[22]
                        fit = shmem._cache_capacity(
                            tokens, workers, 16 << 20, limit, False, mr_heads=heads if sig[2] else 0,
                        )
                        if sig[2]:
                            rows.append(f"{word} {heads} {tokens} 0 0\n")
                            expected.append(f"{min(fit, heads)} {sig[5]}")
        self.assertEqual(native_budgets(rows), expected)

    def test_fallback_scratch_workspace_lower_bound(self):
        for cores in (16, 20, 24, 32, 48, 64):
            est = shmem.estimate_flash_kda_cp_memory_bytes(
                world_size=4, num_heads=64, max_tokens_per_rank=32768,
                local_world_size=1, return_intermediate_states=True, aic_cores=cores,
            )
            workers = min(cores, 64)
            expected = (16 << 20) + workers * (32 << 10) + workers * (256 << 10)
            self.assertEqual(est["workspace_bytes_est"], expected)

    def test_platform_limits_aic_cores_mismatch_rejected_collectively(self):
        boot = kcp_helpers.Bootstrap()
        self.addCleanup(boot.doCleanups)
        boot.setUp()
        boot.peer = lambda sig: dict(sig, platform_limits=(True, 24, 16 << 20, 0, True, False))
        with self.assertRaisesRegex(ValueError, "disagree.*platform_limits"):
            boot.create()
        boot.host.uid.assert_not_called()

    def test_legacy_exchange_modes_rejected_across_python_and_native_host(self):
        self.assertEqual(shmem.KCP_FORWARD_MODES, {
            "ptp_scan_em": 2,
            "intra_direct_relay": 5,
            "hierarchical_scan": 6,
        })
        for legacy in ("all_gather_em", "ptp_direct_em", "all_gather_pruned_em"):
            with self.assertRaises(ValueError):
                shmem.estimate_flash_kda_cp_memory_bytes(
                    world_size=4, num_heads=64, max_tokens_per_rank=128, exchange_mode=legacy,
                )
        boot = kcp_helpers.Bootstrap()
        self.addCleanup(boot.doCleanups)
        boot.setUp()
        for legacy in ("all_gather_em", "ptp_direct_em", "all_gather_pruned_em"):
            with self.assertRaisesRegex(ValueError, "exchange_mode"):
                boot.create(exchange_mode=legacy)
        boot.host.uid.assert_not_called()
        boot.doCleanups()  # Restore compiler PATH before invoking c++.

        with tempfile.TemporaryDirectory() as tmp:
            host = shmem.HostLibrary(_build_plan_so(Path(tmp)))
            for raw_mode in (1, 3, 4):
                with self.assertRaisesRegex(RuntimeError, "invalid KCP forward configuration"):
                    host.plan_forward(shmem.Config(0, 0, 8, 64, 1, raw_mode, 0))


if __name__ == "__main__":
    unittest.main()
