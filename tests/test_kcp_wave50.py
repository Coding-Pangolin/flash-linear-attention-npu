# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only checks for CANN SuperPoD attributes and the physical-ID CLI fallback."""
import ctypes as C
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import shmem


def spod_text(pod, chassis, server):
    return f"Super Pod ID : {pod}\r\nChassis ID : {chassis}\r\nServer Index : {server}\r\n"


class TopologyProbe(unittest.TestCase):
    def setUp(self):
        self.physical = 7
        self.values = {405: 0, 410: 7, 404: 60}
        self.failed_attr = None

        def lookup(user, result):
            result._obj.value = self.physical
            return 0

        def info(user, attr, result):
            result._obj.value = self.values[attr]
            return 1 if attr == self.failed_attr else 0

        self.acl = SimpleNamespace(aclrtGetPhyDevIdByUserDevId=Mock(side_effect=lookup),
                                   aclrtGetDeviceInfo=Mock(side_effect=info))
        self.load = Mock(return_value=self.acl)
        self.cli = Mock(return_value=spod_text(9, 8, 0))
        for guard in (patch.object(shmem.C, "CDLL", self.load), patch.object(subprocess, "check_output", self.cli)):
            guard.start()
            self.addCleanup(guard.stop)

    def test_negative_index_rejected_before_acl(self):
        with self.assertRaisesRegex(ValueError, "^invalid NPU device index -1$"):
            shmem._probe_superpod_topology(-1)
        self.load.assert_not_called()
        self.acl.aclrtGetPhyDevIdByUserDevId.assert_not_called()
        self.acl.aclrtGetDeviceInfo.assert_not_called()
        self.cli.assert_not_called()

    def test_user_id_and_zero_pod_skip_cli(self):
        self.assertEqual(shmem._probe_superpod_topology(1), (0, 7, 60, 7))
        self.load.assert_called_once_with("libascendcl.so")
        self.assertEqual(self.acl.aclrtGetPhyDevIdByUserDevId.call_args.args[0], 1)
        info = self.acl.aclrtGetDeviceInfo
        self.assertEqual(info.argtypes, (C.c_uint32, C.c_int32, C.POINTER(C.c_int64)))
        self.assertIs(info.restype, C.c_int32)
        self.assertEqual([call.args[:2] for call in info.call_args_list], [(1, 405), (1, 410), (1, 404)])
        self.cli.assert_not_called()

    def test_missing_symbol_uses_physical_id(self):
        del self.acl.aclrtGetDeviceInfo
        self.assertEqual(shmem._probe_superpod_topology(1), (9, 8, 0, 7))
        self.cli.assert_called_once_with(["npu-smi", "info", "-t", "spod-info", "-i", "7"],
                                         stderr=subprocess.DEVNULL, text=True, timeout=3.0)

    def test_failed_chassis_discards_partial_acl_result(self):
        self.failed_attr = 410
        self.assertEqual(shmem._probe_superpod_topology(1), (9, 8, 0, 7))
        self.cli.assert_called_once()

    def test_sentinels_in_each_field_on_both_paths(self):
        for i, attr in enumerate((405, 410, 404)):
            for sentinel in (-1, 0xffff, 0xffffffff):
                with self.subTest(attr=attr, sentinel=sentinel), patch.dict(self.values, {attr: sentinel}):
                    self.cli.reset_mock()
                    self.cli.return_value = spod_text(9, 8, 0)
                    self.assertEqual(shmem._probe_superpod_topology(1), (9, 8, 0, 7))
                    self.cli.assert_called_once()
                    fields = [9, 8, 0]
                    fields[i] = sentinel
                    self.cli.return_value = spod_text(*fields)
                    fields[i] = None
                    self.assertEqual(shmem._probe_superpod_topology(1), (*fields, 7))

    def test_exception_and_double_failure(self):
        self.acl.aclrtGetDeviceInfo.side_effect = OSError("unsupported")
        self.assertEqual(shmem._probe_superpod_topology(1), (9, 8, 0, 7))
        self.cli.side_effect = subprocess.TimeoutExpired("npu-smi", 3)
        self.assertEqual(shmem._probe_superpod_topology(1), (None, None, None, 7))

    def test_mapping_failure_never_guesses(self):
        self.physical = -1
        self.assertEqual(shmem._probe_superpod_topology(1), (None,) * 4)
        self.acl.aclrtGetPhyDevIdByUserDevId.side_effect = None
        self.acl.aclrtGetPhyDevIdByUserDevId.return_value = 107001
        with self.assertRaisesRegex(RuntimeError, "device 1 .*ACL error 107001"):
            shmem._probe_superpod_topology(1)
        self.acl.aclrtGetDeviceInfo.assert_not_called()
        self.cli.assert_not_called()
