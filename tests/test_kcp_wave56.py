# SPDX-License-Identifier: BSD-3-Clause
"""Wave 56 Architecture D (A-Lite + B2 Inline Prologue, Host ABI v5) verification suite."""

from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import ROOT, ascendc, flash, metadata, shmem
import test_kcp_wave43 as wave43

OP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
COMMON = ROOT / "fla/ops/ascendc/common/kcp_shmem"
CSRC = ROOT / "torch_custom/fla_npu/csrc"


def _batch(cp, cuts, *, mode_override=None):
    meta = metadata.build_contiguous_metadata(cuts, rank=cp.rank, world_size=cp.world_size)
    mode = metadata._select_batch_exchange_mode(cp, cp._shmem, meta) if mode_override is None else mode_override
    return metadata.FlashKdaCpContext(cp, meta, Mock(), (0,), (0,), exchange_mode=mode)


def _gloo_arch_d_rank(rank, url):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=8, timeout=timedelta(seconds=45))
    try:
        stream = NS(npu_stream=1)
        npu = NS(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.object(torch, "npu", npu, create=True),
              patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True),
              patch.object(torch.Tensor, "record_stream"),
              patch.object(flash, "_validate_fast_inputs", return_value=(64, 0.1)),
              patch.object(flash, "_forward_input_signature", return_value=(None, [])),
              patch.object(dist, "all_reduce", side_effect=AssertionError("unexpected Gloo all_reduce")),
              patch.object(dist, "all_gather", wraps=dist.all_gather) as agree):
            for strict in (False, True):
                state = shmem._ShmemState(7, stream, torch.device("cpu"), dist.group.WORLD, range(8),
                                          exchange_mode=6, host=Mock(), supports_training_caches=True,
                                          strict_agree=strict, saved_mr_level=2)
                state.launch = Mock(return_value=(None,) * len(flash.FlashKdaCpFwdResult._fields))
                cp = shmem.FlashKdaCpSession(state, rank, 8, 64, mr_tree=True)
                # Step 0: MR Normal (T=128, H=64) -> bit7=0
                # Step 1: MR Normal (T=2048, H=64) -> same stride A-Lite 0 us -> bit7=0
                # Step 2: MR Range (T=131072, stride changes) -> B2 switch -> bit7=1
                # Step 3: MR Range (T=131072, same stride) -> steady -> bit7=0
                # Step 4: MR Normal (T=128, stride changes back) -> B2 switch -> bit7=1
                # Step 5: Flat (mode=2, T=128) -> B2 switch -> bit7=1
                # Step 6: Flat (mode=2, T=128) -> steady -> bit7=0
                # Step 7: MR Normal (T=128) -> B2 switch -> bit7=1
                seq = [
                    _batch(cp, [0, 8 * 128]),
                    _batch(cp, [0, 8 * 2048]),
                    _batch(cp, [0, 8 * 131072]),
                    _batch(cp, [0, 8 * 131072]),
                    _batch(cp, [0, 8 * 128]),
                    _batch(cp, [0, 8 * 128], mode_override=2),
                    _batch(cp, [0, 8 * 128], mode_override=2),
                    _batch(cp, [0, 8 * 128]),
                ]
                expected_reset = [False, False, True, False, True, True, False, True]
                agree.reset_mock()
                wires = []
                for ctx in seq:
                    if rank % 2:
                        ctx._protocol_cache.clear()
                    q = torch.empty(ctx.metadata.num_tokens, 64, 128, dtype=torch.bfloat16)
                    flash.flash_kda_cp(q, q, q, q, q[..., 0], layout="TND", cp_context=ctx)
                    wires.append(state.launch.call_args.args[16])
                assert [bool(w & shmem._WIRE_SWITCH_RESET) for w in wires] == expected_reset
                assert agree.call_count == (len(seq) if strict else 0)
                state.host.drain.assert_not_called()
                plans = [None] * 8
                dist.all_gather_object(plans, wires)
                assert all(p == plans[0] for p in plans)
    finally:
        dist.destroy_process_group()


class Wave56ArchD(unittest.TestCase):
    def test_abi_v5_and_host_reset_removed(self):
        api_h = (CSRC / "include/kcp_shmem/session_api.h").read_text()
        api_cpp = (CSRC / "kcp_shmem/session_api.cpp").read_text()
        fwd_h = (CSRC / "kcp_shmem/forward_host.h").read_text()
        fwd_cpp = (CSRC / "kcp_shmem/forward_host.cpp").read_text()
        self.assertIn("KCP_HOST_ABI_VERSION = 6", api_h)
        self.assertNotIn("kcp_host_reset_window", api_h)
        self.assertNotIn("kcp_host_reset_window", api_cpp)
        self.assertNotIn("resetPermitted", api_cpp)
        self.assertNotIn("ResetForward", fwd_h)
        self.assertNotIn("ResetForward", fwd_cpp)
        self.assertFalse(hasattr(shmem, "_switch_reports"))
        self.assertFalse(hasattr(shmem.HostLibrary, "reset_window"))
        fp = shmem._build_fingerprint(NS(get_device_name=lambda _: "A5"), NS(index=0), ("abi", "on"))
        self.assertEqual(fp[-1], "window-v6-decoupled")

    def test_gather_window_v5_alignment_and_zero_heap_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for header in ("acl/acl_rt.h", "aclnn/opdev/platform.h", "shmem.h"):
                (path / header).parent.mkdir(parents=True, exist_ok=True)
                (path / header).touch()
            subprocess.run(
                ["c++", "-std=c++17", "-pthread", "-shared", "-fPIC", "-I", path,
                 "-I", CSRC, "-I", CSRC / "include", "-I", ROOT / "fla/ops/ascendc/common",
                 ROOT / "tests/kcp_forward_plan.cpp", "-o", path / "plan.so"],
                check=True,
            )
            host = shmem.HostLibrary(path / "plan.so")
            self.assertEqual(host._version(), 6)
            for world in (2, 4, 8, 16, 32, 64, 128):
                for mode_name, mode_id in shmem.KCP_FORWARD_MODES.items():
                    with patch.object(shmem, "host_library", return_value=None):
                        offline = shmem.estimate_flash_kda_cp_memory_bytes(
                            world_size=world, num_heads=64, local_world_size=min(8, world),
                            max_tokens_per_rank=128, exchange_mode=mode_name,
                        )
                    with patch.object(shmem, "host_library", return_value=host):
                        native = shmem.estimate_flash_kda_cp_memory_bytes(
                            world_size=world, num_heads=64, local_world_size=min(8, world),
                            max_tokens_per_rank=128, exchange_mode=mode_name,
                        )
                    self.assertEqual(offline, native)
                    signals = (world - 1).bit_length()
                    v5_bytes = ((signals + 1) * 64 * 131072 + 64 * 65536 + 32 * 262144
                                + (5 * signals + 5) * 32)
                    v5_heap = ((v5_bytes - 1) // (2 << 20) + 2) * (2 << 20)
                    self.assertEqual(native["shmem_heap_bytes"], v5_heap - (8 << 20))
                    self.assertEqual(native["shmem_window_bytes"] % 64, 0)
                    v6_base = ((signals + 1) * 64 * 131072 + 64 * 65536 + 49152
                               + (5 * signals + 5) * 32)
                    if mode_id == 6 and world == 8:
                        self.assertEqual(native["shmem_window_bytes"] - v6_base, 448)
                    if mode_id == 6 and world == 128:
                        self.assertEqual(native["shmem_window_bytes"] - v6_base, 960)

    def test_wire_plan_bit7_and_wave_plan_bit17(self):
        self.assertEqual(shmem._WIRE_SWITCH_RESET, 1 << 7)
        tiling_h = (OP / "op_kernel/flash_kda_cp_fwd_tiling.h").read_text()
        tiling_cpp = (OP / "op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text()
        aclnn_cpp = (OP / "op_host/op_api/aclnn_flash_kda_cp_fwd.cpp").read_text()
        stable_cpp = (CSRC / "src/stable_flash_kda_cp_fwd.cpp").read_text()
        self.assertIn("kFlagSwitchReset = 1U << 17", tiling_h)
        self.assertIn("wire.switchReset() ? kFlagSwitchReset : 0U", tiling_cpp)
        self.assertIn("wirePlan.switchReset() && epoch == 1", aclnn_cpp)
        self.assertIn("exchange_mode & 0x7F", stable_cpp)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "policy"
            subprocess.run(
                ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", OP,
                 ROOT / "tests/kcp_forward_policy.cpp", "-o", exe],
                check=True,
            )
            subprocess.run([exe], check=True)

    def test_kernel_prologue_static_contracts(self):
        prologue = (OP / "op_kernel/switch_reset_prologue.h").read_text()
        entry = (OP / "op_kernel/flash_kda_cp_fwd.cpp").read_text()
        self.assertIn("__attribute__((noinline)) bool RunSwitchResetPrologue", prologue)
        self.assertIn("__attribute__((noinline)) void PropagateSwitchResetError", prologue)
        self.assertNotIn("aclshmem_barrier_all", prologue)
        self.assertNotIn("aclshmemx_barrier_all", prologue)
        self.assertIn("WaitMonotonic(", prologue)
        self.assertIn("Publish(", prologue)
        self.assertIn("kBarrierStride", prologue)
        self.assertIn("CrossCoreSetFlag<4, PIPE_MTE3>(kSwitchPrologueReady)", prologue)
        self.assertIn("CrossCoreWaitFlag<4, PIPE_MTE2>(kSwitchPrologueReady)", prologue)
        self.assertIn("CrossCoreWaitFlag<4, PIPE_MTE2>(kSwitchPrologueReady + 16U)", prologue)
        self.assertIn("DataCacheCleanAndInvalid", prologue)
        reset_fn = prologue.split("void ResetLocalControlPlane", 1)[1].split("void PropagateSwitchResetError", 1)[0]
        self.assertNotIn("window.completed", reset_fn)
        self.assertNotIn("window.barrierA", reset_fn)
        self.assertNotIn("window.barrierB", reset_fn)
        self.assertIn("RunSwitchResetPrologue(gather)", entry)
        self.assertIn("PropagateSwitchResetError(gather)", entry)
        self.assertLess(entry.index("RunSwitchResetPrologue(gather)"), entry.index("RunFamily<T>(gather, workspace)"))

    def test_a_lite_and_b2_switch_matrix(self):
        need = shmem._needs_window_switch_reset
        # key = (base_mode, alg, k_local, actual_heads, mr_r4, range_width, span, dual_bridge, waves, relay, half, r0)
        mr_n1_norm_64 = (6, shmem._NORMAL, 8, 64, False, 0, 0, False, 0, False, False, False)
        mr_n1_rng_32 = (6, shmem._RANGE, 8, 64, False, 32, 0, False, 0, False, False, False)
        mr_n1_norm_32 = (6, shmem._NORMAL, 8, 32, False, 0, 0, False, 0, False, False, False)
        local_only = (0, shmem._BASIC, 0, 0, False, 0, 0, False, 0, False, False, False)
        flat_fast = (2, shmem._FAST, 0, 0, False, 0, 0, False, 0, True, False, False)
        flat_r0 = (2, shmem._FAST, 0, 0, False, 0, 0, False, 0, True, False, True)
        flat_stream = (2, shmem._STREAM, 0, 0, False, 0, 0, False, 2, True, False, False)
        hier = (6, shmem._HIER, 8, 0, False, 0, 0, False, 0, False, False, False)
        mr_2w = (6, shmem._TWO_WAVE, 8, 64, False, 0, 0, False, 0, False, False, False)

        # First epoch / identical / local-only never reset.
        self.assertFalse(need(None, mr_n1_norm_64, 8))
        self.assertFalse(need(mr_n1_norm_64, mr_n1_norm_64, 8))
        self.assertFalse(need(mr_n1_norm_64, local_only, 8))

        # P0-1 stride-invariant A-Lite: identical per-rank entryStride is 0 us;
        # changing stripeCapacity (H=64 <-> range_width=32 or H=64 <-> H=32) MUST B2 reset!
        self.assertTrue(need(mr_n1_norm_64, mr_n1_rng_32, 8))
        self.assertTrue(need(mr_n1_rng_32, mr_n1_norm_64, 8))
        self.assertTrue(need(mr_n1_norm_64, mr_n1_norm_32, 8))
        self.assertFalse(need(mr_n1_norm_32, mr_n1_rng_32, 8))
        self.assertFalse(need(mr_n1_rng_32, mr_n1_norm_32, 8))
        # Non-divisible H % K != 0: Normal per-rank myStripe differs from Range CeilDiv -> B2 reset!
        mr_n1_norm_12 = (6, shmem._NORMAL, 8, 12, False, 0, 0, False, 0, False, False, False)
        mr_n1_rng_12 = (6, shmem._RANGE, 8, 12, False, 12, 0, False, 0, False, False, False)
        self.assertTrue(need(mr_n1_norm_12, mr_n1_rng_12, 8))

        # N=4 (CP32, K=8): shrinking span with identical stride is A-Lite (0 us);
        # growing span or changing stride triggers B2.
        n4_s4 = (6, shmem._NORMAL, 8, 64, False, 0, 0, False, 0, False, False, False)
        n4_s2 = (6, shmem._RANGE, 8, 64, False, 64, 2, False, 0, False, False, False)
        n4_s1 = (6, shmem._NORMAL, 8, 64, False, 0, 1, False, 0, False, False, False)
        n4_s2_narrow = (6, shmem._RANGE, 8, 64, False, 32, 2, False, 0, False, False, False)
        n4_r4 = (6, shmem._NORMAL, 8, 64, True, 0, 0, False, 0, False, False, False)
        n4_br = (6, shmem._NORMAL, 8, 64, False, 0, 0, True, 0, False, False, False)
        self.assertFalse(need(n4_s4, n4_s2, 32))
        self.assertFalse(need(n4_s2, n4_s1, 32))
        self.assertFalse(need(n4_s4, n4_s1, 32))
        self.assertTrue(need(n4_s4, n4_s2_narrow, 32))
        self.assertTrue(need(n4_s2_narrow, n4_s4, 32))
        self.assertTrue(need(n4_s1, n4_s2, 32))
        self.assertTrue(need(n4_s2, n4_s4, 32))
        self.assertTrue(need(n4_s1, n4_s4, 32))
        self.assertTrue(need(n4_s4, n4_r4, 32))
        self.assertTrue(need(n4_s4, n4_br, 32))

        # Cross-family / TwoWave / Stream / Hier / r0_pipeline require B2.
        for a, b in ((mr_n1_norm_64, flat_fast), (flat_fast, mr_n1_norm_64),
                     (flat_fast, flat_r0), (flat_fast, flat_stream),
                     (mr_n1_norm_64, hier), (mr_n1_norm_64, mr_2w)):
            self.assertTrue(need(a, b, 32))

    def test_multistep_state_machine_and_poison_propagation(self):
        w = wave43.Window()
        w.setUp()
        self.addCleanup(w.doCleanups)
        # MR Normal -> mode 0 (local-only) -> MR Normal: 0 B2 switches; mode 0 never sets bit 7
        w.submit(128, mode=6)
        w.submit(128, mode=0)
        self.assertEqual(w.state.launch.call_args.args[16], 0)
        w.submit(128, mode=6)
        w.switches(0)
        # MR Normal -> mode 0 -> Flat (mode 2): mode 0 preserved MR key, so Flat gets bit 7!
        w.submit(128, mode=0)
        self.assertEqual(w.state.launch.call_args.args[16], 0)
        w.submit(128, mode=2)
        self.assertTrue(w.state.launch.call_args.args[16] & shmem._WIRE_SWITCH_RESET)
        w.switches(1)
        # Completion check failure (-3 / kIncomplete) poisons session and blocks future switches.
        import torch
        w.state.host.drain.return_value = -3
        with patch.object(torch, "npu", NS(device=lambda _: nullcontext()), create=True):
            with self.assertRaisesRegex(RuntimeError, "status -3"):
                w.cp.check_completion()
        self.assertTrue(w.state._poisoned)
        w.state.host.poison.assert_called_once_with(7)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            w.submit(128, mode=6)

    def test_eight_rank_gloo_arch_d_contract(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
            mp.spawn(_gloo_arch_d_rank, args=((Path(tmp) / "store").as_uri(),), nprocs=8)


if __name__ == "__main__":
    unittest.main()
