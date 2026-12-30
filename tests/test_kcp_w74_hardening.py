# SPDX-License-Identifier: BSD-3-Clause
"""Wave 74 host/build/packaging/runtime/docs hardening regression tests."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

from test_kcp_contract import ROOT, shmem
import _kcp_test_helpers as kcp_helpers

OP_ROOT = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
OP_KERNEL = OP_ROOT / "op_kernel"
COMMON_INC = ROOT / "fla/ops/ascendc/common"
VENDOR_HEADERS = {
    "kernel_operator.h",
    "kernel_tensor.h",
    "ascendc/host_api/tiling/template_argument.h",
    "shmem.h",
}


class TestWave74BuildAndPackaging(unittest.TestCase):
    def test_cmake_installs_arch35_v2_and_all_op_kernel_includes_resolve(self):
        cm = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        fc = (ROOT / "cmake/func.cmake").read_text(encoding="utf-8")
        self.assertIn("install(DIRECTORY ${op_dir}/arch35_v2", cm)
        self.assertIn('item MATCHES "^(arch[0-9]+)(_.*)?$"', fc)
        self.assertIn('list(FIND ARCH_DIRECTORY "${CMAKE_MATCH_1}" idx)', fc)

        # Simulate filter_copy_files() with ARCH_DIRECTORY = ["arch35"] for ascend950.
        arch_directory = {"arch35"}
        installed_dirs = set()
        for entry in sorted(OP_KERNEL.iterdir()):
            if not entry.is_dir():
                continue
            m = re.match(r"^(arch[0-9]+)(_.*)?$", entry.name)
            if m:
                if m.group(1) not in arch_directory:
                    continue
            elif entry.name.startswith("arch"):
                if entry.name not in arch_directory:
                    continue
            installed_dirs.add(entry.name)
        self.assertIn("arch35", installed_dirs)
        self.assertIn("arch35_v2", installed_dirs)
        self.assertFalse(list((OP_KERNEL / "fallback").glob("*.h")))

        # Every local #include "..." across op_kernel/ must resolve inside the installed tree.
        inc_re = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
        installed_files = {p.resolve() for p in OP_KERNEL.glob("*.h")} | {
            p.resolve() for p in OP_KERNEL.glob("*.cpp")
        }
        for d in installed_dirs:
            installed_files |= {p.resolve() for p in (OP_KERNEL / d).rglob("*") if p.is_file()}
        common_files = {p.resolve() for p in COMMON_INC.rglob("*") if p.is_file()}
        valid_targets = installed_files | common_files

        checked = 0
        for src in sorted(installed_files):
            if src.suffix not in (".h", ".cpp"):
                continue
            for inc in inc_re.findall(src.read_text(encoding="utf-8")):
                if inc in VENDOR_HEADERS:
                    continue
                checked += 1
                candidates = [
                    (src.parent / inc).resolve(),
                    (OP_KERNEL / inc).resolve(),
                    (COMMON_INC / inc).resolve(),
                ]
                self.assertTrue(
                    any(c in valid_targets for c in candidates),
                    f"dangling local #include \"{inc}\" in {src.relative_to(OP_KERNEL)}",
                )
        self.assertGreater(checked, 40)

    def test_build_op_sh_23_key_header_parser_and_lf_line_endings(self):
        tk_path = OP_KERNEL / "flash_kda_cp_fwd_tiling_key.h"
        self.assertNotIn(b"\r\n", tk_path.read_bytes(), "tiling_key.h must use LF line endings")

        build_op = (OP_ROOT / "build_op.sh").read_text(encoding="utf-8")
        m = re.search(r"python3 - \"\$keys\" <<'PY'\n(.*?)\nPY", build_op, re.S)
        self.assertIsNotNone(m, "could not extract inline python snippet from build_op.sh")
        snippet = m.group(1)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            dst_hdr = work / "source/fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/flash_kda_cp_fwd_tiling_key.h"
            dst_hdr.parent.mkdir(parents=True, exist_ok=True)
            for arg, expected_ids in (
                ("all", list(range(23))),
                ("0..22", list(range(23))),
                ("0,12,15,22", [0, 12, 15, 22]),
            ):
                dst_hdr.write_bytes(tk_path.read_bytes())
                subprocess.run(
                    [sys.executable, "-c", snippet, arg],
                    cwd=work / "source",
                    check=True,
                )
                self.assertEqual(
                    (work / "keys").read_text(encoding="utf-8").strip(),
                    ",".join(map(str, expected_ids)),
                )
            for bad_arg in ("0..23", "23", "0,0"):
                dst_hdr.write_bytes(tk_path.read_bytes())
                proc = subprocess.run(
                    [sys.executable, "-c", snippet, bad_arg],
                    cwd=work / "source",
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(proc.returncode, 0, f"expected failure for --keys {bad_arg}")

    def test_example_check_kcp_shmem_batches_uses_abi_v6_modes(self):
        src = (ROOT / "examples/cp/check_kcp_shmem_batches.py").read_text(encoding="utf-8")
        self.assertIn("descriptor[0] in (2, 5, 6)", src)
        self.assertIn("descriptor[0] not in (2, 5, 6)", src)
        self.assertNotIn("descriptor[0] not in (1, 2, 3, 4)", src)
        self.assertIn("received_offset = ((signals + 1) * head_cap * 131072", src)

    def test_dual_chassis_warning_only_when_bridge_explicitly_requested(self):
        import torch.distributed as dist

        boot = kcp_helpers.Bootstrap()
        self.addCleanup(boot.doCleanups)
        boot.setUp()
        # 4 ranks on 3 distinct chassis inside same SuperPoD -> is_superpod=True, same_chassis=False, dual_chassis=False
        probes = [(0, 1, 0), (0, 2, 1), (0, 3, 2), (0, 3, 2)]
        hosts = ["A", "B", "C", "C"]
        phys = [0, 0, 0, 1]
        topo_reports = [((f"boot-{h}", h), i, ph, sp, True) for i, (h, ph, sp) in enumerate(zip(hosts, phys, probes))]

        def run_create(bridge_flag):
            round_idx = [0]

            def gather(out, value, group):
                round_idx[0] += 1
                if round_idx[0] == 1:
                    sig, _topo, err = value
                    self.assertIsNone(err)
                    out[:] = [(sig, t, None) for t in topo_reports]
                else:
                    out[:] = [None] * 4

            def broadcast(packet, src, group):
                packet[0] = b"uid"

            with (patch.object(dist, "get_world_size", return_value=4),
                  patch.object(dist, "get_rank", return_value=0),
                  patch.object(dist, "all_gather_object", side_effect=gather),
                  patch.object(dist, "broadcast_object_list", side_effect=broadcast),
                  patch.object(shmem, "_node_identity", return_value=("boot-A", "A")),
                  patch.object(shmem, "_probe_superpod_topology", return_value=(0, 1, 0, 0)),
                  warnings.catch_warnings(record=True) as rec):
                warnings.simplefilter("always")
                boot.create(mr_dual_chassis_bridge=bridge_flag, engine="mte-udma")
            return [w for w in rec if "dual_chassis disabled" in str(w.message)]

        self.assertEqual(run_create(False), [])
        warns = run_create(True)
        self.assertEqual(len(warns), 1)
        self.assertIs(warns[0].category, RuntimeWarning)



class TestWave74RuntimeAndLifecycle(unittest.TestCase):
    def test_closed_session_raises_runtime_error_consistently_in_kda_and_session(self):
        import threading
        from types import SimpleNamespace as NS
        import torch
        from test_kcp_contract import flash, metadata

        closed_state = NS(handle=None, strict_agree=False, _submit_lock=threading.Lock())
        cp = shmem.FlashKdaCpSession(closed_state, 0, 2, 16)
        ctx = metadata.FlashKdaCpContext(
            session=cp,
            metadata=metadata.build_contiguous_metadata([0, 64], rank=0, world_size=2),
            local_cu_seqlens=torch.tensor([0, 32], dtype=torch.int32),
            pre_num_ranks_by_part=(0,),
            post_num_ranks_by_part=(1,),
            batch_id=1,
            exchange_mode=2,
        )
        t = torch.zeros((1, 32, 16, 128), dtype=torch.bfloat16)
        b = torch.zeros((1, 32, 16), dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "FlashKdaCpSession is closed"):
            flash.flash_kda_cp(t, t, t, t, b, cp_context=ctx)
        with self.assertRaisesRegex(RuntimeError, "FlashKdaCpSession is closed"):
            _ = cp.current_epoch

    def test_close_clears_bounds_h2d_after_drain_and_locks_concurrent_forward(self):
        import threading
        from types import SimpleNamespace as NS
        import torch

        cleared = []

        class _Pool:
            def clear(self):
                cleared.append(True)

        class _FailState:
            handle = None
            def close(self):
                raise RuntimeError("boom during close")

        cp = shmem.FlashKdaCpSession(_FailState(), 0, 2, 16)
        cp._bounds_h2d = _Pool()
        with self.assertRaisesRegex(RuntimeError, "boom during close"):
            cp.close()
        self.assertEqual(cleared, [True])

        # Verify real multithreaded serialization on _submit_lock between close() and check_completion().
        from test_kcp_contract import ascendc
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            state = shmem._ShmemState(
                1, NS(npu_stream=1), torch.device("cpu"), object(), (0, 1),
                exchange_mode=6, host=NS(), supports_training_caches=True,
            )
        entered = threading.Event()
        release = threading.Event()
        done_chk = threading.Event()
        err_chk = []

        def worker_check():
            try:
                state.check_completion()
            except Exception as exc:
                err_chk.append(exc)
            finally:
                done_chk.set()

        # Hold _submit_lock (simulating in-flight _forward or close) -> check_completion must block until released.
        with state._submit_lock:
            t_chk = threading.Thread(target=worker_check)
            t_chk.start()
            self.assertFalse(done_chk.wait(timeout=0.05), "check_completion bypassed _submit_lock")
            state.handle = None
        t_chk.join(timeout=2.0)
        self.assertTrue(done_chk.is_set())
        self.assertEqual(len(err_chk), 1)
        self.assertIsInstance(err_chk[0], RuntimeError)
        self.assertIn("closed", str(err_chk[0]))

        # Verify _forward() re-checks self.handle is None inside _submit_lock, and drain timeout is 120000 ms.
        src = (ROOT / "torch_custom/fla_npu/fla_npu/cp/session.py").read_text(encoding="utf-8")
        self.assertIn("with self._submit_lock:\n            if self.handle is None:", src)
        common_cpp = (ROOT / "torch_custom/fla_npu/csrc/kcp_shmem/shmem_session_common.cpp").read_text(encoding="utf-8")
        self.assertIn("aclrtSynchronizeStreamWithTimeout(stream, 120000)", common_cpp)

    def test_cp64_mte_udma_emits_runtime_warning(self):
        import torch.distributed as dist

        boot = kcp_helpers.Bootstrap()
        self.addCleanup(boot.doCleanups)
        boot.setUp()
        world = 64
        topo_reports = [((f"boot-{i // 8}", f"node-{i // 8}"), i % 8, i % 8, (0, i // 32, i // 8), True) for i in range(world)]
        round_idx = [0]

        def gather(out, value, group):
            round_idx[0] += 1
            if round_idx[0] == 1:
                sig, _topo, err = value
                self.assertIsNone(err)
                out[:] = [(sig, t, None) for t in topo_reports]
            else:
                out[:] = [None] * world

        def broadcast(packet, src, group):
            packet[0] = b"uid"

        with (patch.object(dist, "get_world_size", return_value=world),
              patch.object(dist, "get_rank", return_value=0),
              patch.object(dist, "all_gather_object", side_effect=gather),
              patch.object(dist, "broadcast_object_list", side_effect=broadcast),
              patch.object(shmem, "_node_identity", return_value=("boot-0", "node-0")),
              patch.object(shmem, "_probe_superpod_topology", return_value=(0, 0, 0, 0)),
              warnings.catch_warnings(record=True) as rec):
            warnings.simplefilter("always")
            boot.create(engine="mte-udma")
        udma_warns = [w for w in rec if "O(P^2)" in str(w.message) and "4032" in str(w.message)]
        self.assertEqual(len(udma_warns), 1)
        self.assertIs(udma_warns[0].category, RuntimeWarning)



class TestWave74DocHygiene(unittest.TestCase):
    def test_docs_and_readmes_free_of_stale_v5_24key_allgather_arch22_markers(self):
        doc_files = [
            OP_ROOT / "README.md",
            OP_ROOT / "docs/api.md",
            OP_ROOT / "docs/design.md",
            OP_ROOT / "docs/validation.md",
            OP_ROOT / "docs/code-review.md",
            ROOT / "examples/cp/README.md",
        ]
        stale_patterns = (
            "ABI v5",
            "24-Key",
            "flaKcpForward24KeyAbi",
            "L0_C >= 128 KiB",
            "arch22",
            "AllGather",
        )
        for p in doc_files:
            self.assertTrue(p.is_file(), f"missing doc file: {p}")
            text = p.read_text(encoding="utf-8")
            for marker in stale_patterns:
                self.assertNotIn(marker, text, f"stale marker {marker!r} found in {p.relative_to(ROOT)}")

        api_doc = (OP_ROOT / "docs/api.md").read_text(encoding="utf-8")
        design_doc = (OP_ROOT / "docs/design.md").read_text(encoding="utf-8")
        val_doc = (OP_ROOT / "docs/validation.md").read_text(encoding="utf-8")
        self.assertIn("Host ABI v6", api_doc)
        self.assertIn("2560 MiB", api_doc)
        self.assertIn("errcode:11003", api_doc)
        self.assertIn("GLOO_SOCKET_IFNAME=data0.172", api_doc)
        self.assertIn("L0_C >= 256 KiB", design_doc)
        self.assertIn("arch35_v2", design_doc)
        self.assertIn("444.1M tok/s", val_doc)
        self.assertIn("NPU 0/1 Critical", val_doc)
        self.assertNotRegex(val_doc, r"\b\d{1,3}(?:\.\d{1,3}){3}\b")


if __name__ == "__main__":
    unittest.main()
