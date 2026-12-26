# SPDX-License-Identifier: BSD-3-Clause
"""Shared CPU test helpers for KCP forward policy, budget, and session suites.

Exposes `Bootstrap`, `Window`, and `native_budgets` for cross-module reuse
without triggering duplicate unittest discovery.
"""
from pathlib import Path
import subprocess
import tempfile

from test_kcp_contract import ROOT


def native_budgets(rows):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "policy"
        subprocess.run(
            ["c++", "-std=c++17", "-I", ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd",
             ROOT / "tests/kcp_forward_policy.cpp", "-o", exe],
            check=True,
        )
        result = subprocess.run(
            [exe, "--budgets"], input="".join(rows), text=True,
            stdout=subprocess.PIPE, check=True,
        )
        return result.stdout.splitlines()


def Bootstrap():
    from test_kcp_policy_and_tiling import Bootstrap as _Bootstrap
    return _Bootstrap()


def Window():
    from test_kcp_policy_and_tiling import Window as _Window
    return _Window()
