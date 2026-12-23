# SPDX-License-Identifier: BSD-3-Clause
"""CPU coverage for mixed SuperPoD probes and native poison propagation."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from test_kcp_contract import ROOT, shmem
import test_kcp_wave43 as wave43


GOOD = (0, 1, 2)
MISSING = (None, None, None)


class Placement(unittest.TestCase):
    def setUp(self):
        self.boot = wave43.Bootstrap()
        self.addCleanup(self.boot.doCleanups)
        self.boot.setUp()

    def create(self, probes, *, rank=0, hosts="AAAAAAAA", physical=None, identities=None, **opts):
        import torch.distributed as dist

        world = len(probes)
        if physical is None:
            physical = [hosts[:i].count(h) for i, h in enumerate(hosts)]
        if identities is None:
            identities = [(h, f"container-{i}") for i, h in enumerate(hosts)]
        reports = [(identities[i], i, physical[i], p, None not in p) for i, p in enumerate(probes)]
        self.rounds = []
        self.boot.host.uid.reset_mock()

        def gather(out, value, group):
            self.rounds.append("gather")
            if len(self.rounds) == 1:
                signature, topo, error = value
                self.assertIsNone(error)
                self.assertEqual(topo, reports[rank])
                out[:] = [(signature, t, None) for t in reports]
            else:
                self.assertIsNone(value)
                out[:] = [None] * world

        def broadcast(packet, src, group):
            self.rounds.append("broadcast")
            self.root = src - 4  # Bootstrap maps CP rank i to global rank 4+i.
            packet[0] = b"uid"

        with (patch.object(dist, "get_world_size", return_value=world),
              patch.object(dist, "get_rank", return_value=rank),
              patch.object(dist, "all_gather_object", side_effect=gather),
              patch.object(dist, "broadcast_object_list", side_effect=broadcast),
              patch("torch.npu.current_device", return_value=rank),
              patch("torch.device", return_value=SimpleNamespace(index=rank)),
              patch.object(shmem, "_node_identity", return_value=identities[rank]),
              patch.object(shmem, "_probe_superpod_topology", return_value=(*probes[rank], physical[rank]))):
            cp = self.boot.create(**opts)
        self.assertEqual(self.rounds, ["gather", "broadcast", "gather"])
        self.assertEqual(cp.rank, rank)
        self.assertEqual(self.boot.host.uid.call_count, int(rank == self.root))
        self.assertEqual(self.root, tuple(self.boot.host.create.call_args.args[1]).index(0))
        return cp

    def test_mixed_timeouts_fill_from_same_host(self):
        for n in (4, 7):
            for rank in range(8):
                with self.subTest(successes=n, rank=rank):
                    cp = self.create([GOOD] * n + [MISSING] * (8 - n), rank=rank)
                    self.assertEqual(cp.local_world_size, 8)
                    self.assertTrue(cp.topology_info["single_host"] and cp.topology_info["same_chassis"])
                    self.assertEqual(cp.topology_info["server_indices"], [2])
                    self.assertEqual(cp.topology_info["transport"], 1)
                    self.assertEqual(tuple(self.boot.host.create.call_args.args[1]), tuple(range(8)))

    def test_all_missing_or_partial_preserves_k_and_falls_back(self):
        for p in (MISSING, (0, 1, None)):
            cp = self.create([p] * 8)
            self.assertEqual(cp.local_world_size, 8)
            self.assertTrue(cp.topology_info["single_host"])
            self.assertFalse(cp.topology_info["is_superpod"])
            self.assertEqual(cp.topology_info["transport"], 5)
        self.assertEqual(self.create([MISSING] * 8, engine="mte").topology_info["transport"], 1)

    def test_no_cross_host_repair_and_same_physical_numbers_allowed(self):
        cp = self.create([GOOD] * 4 + [MISSING] * 4, hosts="AAAABBBB")
        self.assertEqual(cp.local_world_size, 4)
        self.assertFalse(cp.topology_info["same_chassis"])
        self.assertEqual(cp.topology_info["transport"], 5)
        probes = [GOOD] + [MISSING] * 6 + [(0, 1, 0)]
        cp = self.create(probes, hosts="AAAABBBB")
        self.assertEqual(cp.topology_info["transport"], 1)
        self.assertEqual(cp.topology_info["server_indices"], [0, 2])
        self.assertEqual(self.root, 4)

    def test_uniform_hostname_fallback(self):
        for missing in (None, ""):
            identities = [(missing, "host")] + [("boot", "host")] * 7
            cp = self.create([GOOD] * 8, identities=identities)
            self.assertEqual(cp.local_world_size, 8)
            self.assertEqual(cp._shmem.devices[0][0], ("host", "host"))

    def test_matching_partial_report_repaired_independent_of_order(self):
        for i in (0, 7):
            probes = [(0, None, 2)] * 8
            probes[i] = GOOD
            cp = self.create(probes)
            self.assertEqual(cp.topology_info["transport"], 1)
            self.assertEqual(cp.topology_info["chassis_ids"], [1])
            self.assertEqual(tuple(self.boot.host.create.call_args.args[1]), tuple(range(8)))

    def test_interleaved_placement_falls_back_or_uses_virtual_grouping(self):
        for hosts in ("ABAB", "ABBA"):
            probes = [(0, 1, int(h == "B")) for h in hosts]
            for options, expected in (({}, 1), (dict(local_world_size=1), 1),
                                      (dict(_virtual_local_world_size=2), 2)):
                with self.subTest(hosts=hosts, options=options):
                    cp = self.create(probes, hosts=hosts, **options)
                    self.assertEqual(cp.local_world_size, expected)
            with self.assertRaisesRegex(ValueError, "contiguous"):
                self.create(probes, hosts=hosts, local_world_size=2)
            self.assertEqual(self.rounds, ["gather"])

    def test_poisoned_close_destroys_before_raising(self):
        cp = self.create([GOOD] * 8)
        state = cp._shmem
        state._poison()
        state.host.drain.return_value = -101

        def reports(group, value):
            if value == -101:
                state.host.destroy.assert_called_once_with(7)
                self.assertIsNone(state.handle)
            return [value] + [None if value is None else 0] * 7

        with patch.object(state, "_flush"), patch.object(shmem, "_reports", side_effect=reports):
            with self.assertRaisesRegex(RuntimeError, "rank 0.*status -101"):
                cp.close()
            cp.close()
        state.host.destroy.assert_called_once_with(7)

    def test_invalid_placement_stops_every_rank_before_uid(self):
        mixed = [GOOD] * 4 + [MISSING] * 4
        for reason, probes, opts in (
            ("distinct physical", mixed, dict(physical=[0, 1, 2, 3, 0, 5, 6, 7])),
            ("conflicting SuperPoD", mixed[:-1] + [(0, 1, 3)], {}),
            ("same complete SuperPoD", [GOOD] * 8, dict(hosts="AAAABBBB")),
            ("conflicting boot IDs", [MISSING] * 8,
             dict(identities=[("a", "shared"), ("b", "shared")] + [(None, "other")] * 6)),
            ("conflicting boot IDs", [MISSING] * 8,
             dict(identities=[("", "other")] * 6 + [("a", "shared"), ("b", "shared")])),
            ("conflicting hostnames", [MISSING] * 8,
             dict(identities=[("boot", "a"), ("boot", "b")] + [(None, "other")] * 6,
                  physical=[0, 0, 1, 2, 3, 4, 5, 6])),
            ("conflicting partial", [(0, 1, None), (0, 2, None)] + [MISSING] * 6, {}),
            ("conflicting partial", [(0, None, 3)] + [GOOD] * 7, {}),
            ("conflicting partial", [GOOD] * 7 + [(1, None, 2)], {}),
            ("conflicting partial", [GOOD] * 7 + [(None, 0, 2)], {}),
        ):
            for rank in range(8):
                with self.subTest(reason=reason, rank=rank):
                    with self.assertRaisesRegex(ValueError, reason):
                        self.create(probes, rank=rank, **opts)
                    self.assertEqual(self.rounds, ["gather"])
        self.boot.host.uid.assert_not_called()
        self.boot.host.create.assert_not_called()


class NativeDrain(unittest.TestCase):
    def test_poison_survives_successful_stream_drain_and_allows_destroy(self):
        # Compile the real host implementation with CPU stand-ins for the vendor APIs.
        csrc = ROOT / "torch_custom/fla_npu/csrc"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for header in ("acl/acl_rt.h", "aclnn/opdev/platform.h", "shmem.h"):
                (path / header).parent.mkdir(parents=True, exist_ok=True)
                (path / header).touch()
            subprocess.run(["c++", "-std=c++17", "-pthread", "-I", path, "-I", csrc, "-I", csrc / "include",
                            "-I", ROOT / "fla/ops/ascendc/common", ROOT / "tests/kcp_forward_plan.cpp",
                            "-o", path / "drain"], check=True)
            subprocess.run([path / "drain"], check=True)
