# SPDX-License-Identifier: BSD-3-Clause
"""Arch D in-stream switch signaling replaces host drain/reset Gloo votes."""
import unittest

from test_kcp_contract import shmem
import test_kcp_wave43 as wave43


class SwitchInlineB2(unittest.TestCase):
    def window(self):
        w = wave43.Window()
        w.setUp()
        self.addCleanup(w.doCleanups)
        w.submit(128)
        return w

    def test_zero_gloo_and_bit7_only_on_incompatible_switch(self):
        w = self.window()
        w.submit(128)
        w.submit(128, saved=True)
        w.switches(0)
        w.submit(128, mode=2)
        self.assertTrue(w.state.launch.call_args.args[16] & shmem._WIRE_SWITCH_RESET)
        w.submit(128, mode=2)
        self.assertFalse(w.state.launch.call_args.args[16] & shmem._WIRE_SWITCH_RESET)
        w.switches(1)

    def test_failed_switch_launch_poisons_and_keeps_prior_key(self):
        w = self.window()
        prior = w.state._last_window_key
        w.state.launch.side_effect = RuntimeError("bad launch")
        with self.assertRaisesRegex(RuntimeError, "bad launch"):
            w.submit(128, mode=2)
        self.assertEqual(w.state._last_window_key, prior)
        w.state.host.poison.assert_called_once_with(7)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            w.submit(128, mode=2)
