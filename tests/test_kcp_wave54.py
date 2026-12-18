# SPDX-License-Identifier: BSD-3-Clause
"""A failed switch vote must never authorize a reset or a launch."""
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from test_kcp_contract import shmem
import test_kcp_wave43 as wave43


class SwitchVote(unittest.TestCase):
    def test_status_reduction(self):
        group = object()
        calls = []

        def vote(flag, **kw):
            self.assertIs(kw["group"], group)
            self.assertEqual(kw["op"], dist.ReduceOp.MAX)
            self.assertEqual(flag.device.type, "cpu")
            self.assertEqual(flag.dtype, torch.int32)
            self.assertFalse(flag.is_inference())
            calls.append(flag.item())

        with torch.inference_mode(), patch.object(dist, "all_reduce", side_effect=vote), \
                patch.object(shmem, "_reports", return_value=["", None]) as reports:
            self.assertFalse(shmem._switch_reports(group, None))
            reports.assert_not_called()
            self.assertEqual(shmem._switch_reports(group, ""), ["", None])
            reports.assert_called_once_with(group, "")
        self.assertEqual(calls, [0, 1])

    def window(self):
        w = wave43.Window()
        w.setUp()
        self.addCleanup(w.doCleanups)
        w.submit(128)
        return w

    def test_two_checks_only_on_change(self):
        w = self.window()
        w.submit(128)
        w.vote.assert_not_called()
        w.submit(128, saved=True)
        w.submit(128, saved=True)
        self.assertEqual(w.vote.call_count, 2)
        w.state.host.reset_window.assert_called_once_with(7)

    def test_peer_reset_error_prevents_launch(self):
        w = self.window()
        def remote_reset_error(flag, **kw):
            if w.state.host.reset_window.called:
                flag.fill_(1)
        w.vote.side_effect = remote_reset_error
        with patch.object(shmem, "_reports", return_value=[None, "bad reset"]):
            with self.assertRaisesRegex(RuntimeError, "protocol-switch reset.*rank 1.*bad reset"):
                w.submit(128, saved=True)
        w.state.launch.assert_called_once()
        w.state.host.poison.assert_called_once_with(7)

    def test_vote_failure_preserves_local_error(self):
        w = self.window()
        w.state.host.drain.return_value = -3
        w.vote.side_effect = RuntimeError("vote timed out")
        with self.assertRaisesRegex(RuntimeError, "exchanging rank status.*status -3"):
            w.submit(128, saved=True)
        w.state.launch.assert_called_once()
        w.state.host.reset_window.assert_not_called()
        w.state.host.poison.assert_called_once_with(7)
