# SPDX-License-Identifier: BSD-3-Clause
"""Failed completion ends admission, even when the window protocol is unchanged."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_kcp_contract import shmem
import test_kcp_wave43 as wave43


class Completion(unittest.TestCase):
    def setUp(self):
        import torch

        device = patch.object(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), create=True)
        device.start()
        self.addCleanup(device.stop)
        self.window = wave43.Window()
        self.window.setUp()
        self.addCleanup(self.window.doCleanups)
        self.state = self.window.state
        self.window.submit(128)

    def refused(self):
        self.assertTrue(self.state._poisoned)
        self.state.host.poison.assert_called_once_with(7)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            self.window.submit(128)
        self.state.launch.assert_called_once()

    def test_flush_failure(self):
        self.state._flush.side_effect = RuntimeError("queue flush failed")
        with self.assertRaisesRegex(RuntimeError, "queue flush failed"):
            self.window.cp.check_completion()
        self.state.host.drain.assert_not_called()
        self.refused()

    def test_sync_failure(self):
        self.state.host.drain.side_effect = TimeoutError("stream timeout")
        with self.assertRaisesRegex(TimeoutError, "stream timeout"):
            self.window.cp.check_completion()
        self.refused()

    def test_wrong_epoch(self):
        self.state.host.drain.return_value = -3
        with self.assertRaisesRegex(RuntimeError, "status -3"):
            self.window.cp.check_completion()
        self.refused()

    def test_peer_refusal_prevents_reset(self):
        self.window.vote.side_effect = lambda flag, **kwargs: flag.fill_(1)
        with patch.object(shmem, "_reports", return_value=[None, "wrong epoch"]):
            with self.assertRaisesRegex(RuntimeError, "protocol-switch drain.*rank 1.*wrong epoch"):
                self.window.submit(128, saved=True)
        self.state.host.reset_window.assert_not_called()
        self.refused()

    def test_failed_close_wait_retains_handle(self):
        self.state.host.drain.side_effect = TimeoutError("stream timeout")
        with self.assertRaisesRegex(RuntimeError, "stream timeout"):
            self.window.cp.close()
        self.assertEqual(self.state.handle, 7)
        self.state.host.destroy.assert_not_called()
        self.refused()

    def test_clean_check_and_local_validation_allow_reuse(self):
        self.window.switches(0)
        self.window.cp.check_completion()
        with self.assertRaisesRegex(ValueError, "partition"):
            self.window.submit(128, partition=1)
        self.window.submit(128)
        self.state.host.drain.assert_called_once_with(7)
        self.state.host.reset_window.assert_not_called()
        self.state.host.poison.assert_not_called()
        self.assertEqual(self.state.launch.call_count, 2)
