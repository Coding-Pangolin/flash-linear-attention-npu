# SPDX-License-Identifier: BSD-3-Clause
"""Wave 76 host bootstrap timeout, UDMA/status -3 diagnostics, and docs regression tests."""
from __future__ import annotations

import re
import unittest
from unittest.mock import patch
import warnings

from test_kcp_contract import ROOT, shmem
import _kcp_test_helpers as kcp_helpers

OP_DOCS = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/docs"
COMMON_CPP = ROOT / "torch_custom/fla_npu/csrc/kcp_shmem/shmem_session_common.cpp"
SESSION_API_CPP = ROOT / "torch_custom/fla_npu/csrc/kcp_shmem/session_api.cpp"


class TestWave76BootstrapAndDiagnostics(unittest.TestCase):
    def test_shmem_bootstrap_timeout_120s_and_qp1_locked(self) -> None:
        src = COMMON_CPP.read_text(encoding="utf-8")
        m = re.search(r"constexpr\s+uint32_t\s+kBootstrapSeconds\s*=\s*(\d+)\s*;", src)
        self.assertIsNotNone(m, "kBootstrapSeconds definition missing from shmem_session_common.cpp")
        timeout_s = int(m.group(1))
        self.assertGreaterEqual(timeout_s, 120)
        self.assertEqual(timeout_s, 120)
        self.assertIn("aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1U)", src)
        self.assertIn("aclrtSynchronizeStreamWithTimeout(stream, 120000)", src)

    def test_session_api_initialize_shmem_diagnostics(self) -> None:
        src = SESSION_API_CPP.read_text(encoding="utf-8")
        self.assertIn("kShmemSmemError = -3", src)
        for tr in ("0U", "2U", "3U", "5U"):
            self.assertIn(f"c.transport == {tr}", src)
        self.assertIn("initialize SHMEM (check /etc/hccl_rootinfo.json", src)
        self.assertIn("HcommEndpointCreate/errcode:11003", src)
        self.assertIn(': "initialize SHMEM";', src)

    def test_cp64_udma_and_mte_udma_warnings_include_rootinfo_and_scaling(self) -> None:
        import torch.distributed as dist

        world = 64
        # 8 nodes x 8 cards inside one chassis so engine="mte" is also valid.
        topo_reports = [
            ((f"boot-{i // 8}", f"node-{i // 8}"), i % 8, i % 8, (0, 0, i // 8), True)
            for i in range(world)
        ]

        def run_create(engine: str):
            boot = kcp_helpers.Bootstrap()
            self.addCleanup(boot.doCleanups)
            boot.setUp()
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
                boot.create(engine=engine)
            return rec

        for engine in ("mte-udma", "udma"):
            rec = run_create(engine)
            warns = [w for w in rec if "/etc/hccl_rootinfo.json" in str(w.message)]
            self.assertEqual(len(warns), 1, f"expected 1 CP64 warning for engine={engine!r}")
            self.assertIs(warns[0].category, RuntimeWarning)
            msg = str(warns[0].message)
            self.assertIn(f"engine='{engine}'", msg)
            self.assertIn("O(P^2)", msg)
            self.assertIn("4032", msg)
            self.assertIn("338 + 88.6*(P-1)", msg)
            self.assertIn("DCMI", msg)
            self.assertIn("engine='mte'", msg)

        mte_rec = run_create("mte")
        self.assertEqual([w for w in mte_rec if "O(P^2)" in str(w.message)], [])

    def test_docs_record_w76_handshake_scaling_and_rootinfo_mitigation(self) -> None:
        api_doc = (OP_DOCS / "api.md").read_text(encoding="utf-8")
        val_doc = (OP_DOCS / "validation.md").read_text(encoding="utf-8")
        for name, text in (("api.md", api_doc), ("validation.md", val_doc)):
            for token in (
                "120",
                "/etc/hccl_rootinfo.json",
                "337.8 + 88.62",
                "HcommEndpointCreate",
                "WaitHcommChannelReady",
                "4,032 -> 236",
            ):
                self.assertIn(token, text, f"missing {token!r} in {name}")


if __name__ == "__main__":
    unittest.main()
