# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for forward agreement, MR worker widths and OPP selection."""
from contextlib import nullcontext
from datetime import timedelta
from itertools import product
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_kcp_contract import ascendc, flash, metadata, shmem
from test_kcp_wave45 import native_budgets
import test_w35c_hardening as hardening


def _layouts(rank, rendezvous):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        stream = NS(npu_stream=1)
        npu = NS(device=lambda _: nullcontext(), current_stream=lambda _: stream)
        with (patch.object(torch, "npu", npu, create=True),
              patch.dict(sys.modules, {"torch_npu": NS(get_npu_format=lambda _: 0)}),
              patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True),
              patch.object(flash, "_forward_input_signature", return_value=(None, [])),
              patch.object(dist, "all_gather", wraps=dist.all_gather) as gather,
              patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as report):
            state = shmem._ShmemState(7, stream, torch.device("cpu"), dist.group.WORLD, range(2),
                                      exchange_mode=2, host=None, supports_training_caches=True)
            state._forward = Mock(return_value=(None,) * len(flash.FlashKdaCpFwdResult._fields))
            cp = shmem.FlashKdaCpSession(state, rank, 2, 3)
            meta = metadata.build_contiguous_metadata([0, 10], rank=rank, world_size=2)
            ctx = metadata.FlashKdaCpContext(cp, meta, None, (), (), exchange_mode=2)
            shapes = {"BNSD": (1, 3, 5), "BSND": (1, 5, 3), "TND": (5, 3), "NTD": (3, 5)}

            def submit(layout):
                shape = shapes.get(layout, (5, 3))
                q = torch.zeros(*shape, 128, dtype=torch.bfloat16)
                return flash.flash_kda_cp(q, q, q, q, torch.zeros(shape), layout=layout, cp_context=ctx)

            for layout in shapes:
                submit(layout)
            gather.assert_not_called()
            report.assert_not_called()
            assert state._forward.call_count == 4
            state.strict_agree = True
            for pair in [*product(shapes, repeat=2), ("TND", "invalid")]:
                layout = pair[rank]
                gather.reset_mock()
                report.reset_mock()
                state._forward.reset_mock()
                if pair[0] == pair[1]:
                    submit(layout)
                    state._forward.assert_called_once()
                    report.assert_not_called()
                else:
                    message = "rank 1: layout must be" if "invalid" in pair else "CP ranks disagree"
                    with unittest.TestCase().assertRaisesRegex(ValueError, message):
                        submit(layout)
                    state._forward.assert_not_called()
                    report.assert_called_once()
                gather.assert_called_once()
                packet = gather.call_args.args[1]
                assert packet.numel() == 10 + shmem.PROTOCOL_WORDS
                assert packet[0].item() == int(layout == "invalid")
                assert packet[8].item() == (list(shapes).index(layout) << 9 if layout in shapes else 0)
    finally:
        dist.destroy_process_group()


class Wave49(unittest.TestCase):
    def test_layout_agreement_on_both_gloo_ranks(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
            mp.spawn(_layouts, args=((Path(tmp) / "store").as_uri(),), nprocs=2)

    def test_auto_mr_workers(self):
        # At T=131072 one head costs 142 MiB. All 64 exceed 5120 MiB,
        # while one wave fits 5120 MiB. Round down to stripes of K=2,4,8.
        golden = {22: (22, 20, 16), 24: (24, 24, 24), 32: (32, 32, 32)}
        rows, expected = [], []
        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            for workers, widths in golden.items():
                state = shmem._ShmemState(7, NS(npu_stream=1), "cpu", None, (), exchange_mode=6,
                                          host=None, supports_training_caches=True,
                                          platform_limits=(True, workers, 16 << 20))
                for k, width in zip((2, 4, 8), widths):
                    world = max(k, 4)
                    cp = shmem.FlashKdaCpSession(state, 0, world, 64, local_world_size=k, mr_tree=True)
                    meta = metadata.build_contiguous_metadata([0, 131072 * world], rank=0, world_size=world)
                    batch = NS(session=cp, metadata=meta, exchange_mode=6)
                    wire, _, sig = state.resolve_protocol(
                        64, batch, save_training=False, disable_recompute=False, return_intermediate_states=False,
                        safe_gate=True, lower_bound=-5., use_gate_in_kernel=True,
                        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
                    self.assertEqual((sig[22], sig[5], (wire >> 20) & 255), (workers, width, width))
                    rows.append(f"{wire} 64 131072 0 0\n")
                    expected.append(f"{workers} {width}")
        self.assertEqual(native_budgets(rows), expected)

    def test_single_scan_per_create_and_first_provider(self):
        probe = hardening.session._probe_kcp_forward_caps
        fixture = hardening.SessionTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        op, other = "/vendor/op_api/lib/op.so", "/vendor/op_api/lib/other.so"
        os.environ["FLA_NPU_OP_API_LIBS"] = os.pathsep.join((op, other, op))
        wave, saved = "flaKcpForwardWave35BAbi", "flaKcpForwardSavedMrA2"
        exports = fixture.elf.return_value | {wave, saved}
        fixture.elf.side_effect = lambda path, **kw: exports if path == Path(op) else {wave, saved}

        def limits(cores, reserve, l2):
            cores._obj.value = 32
            return 1

        with (patch.object(hardening.session, "_probe_kcp_forward_caps", probe),
              patch.object(Path, "glob", return_value=[Path("opmaster.so")]),
              patch.object(hardening.session.C, "CDLL") as lib):
            lib.return_value.flaKcpForward24KeyLimits.side_effect = limits
            for level in (2, 0):
                fixture.elf.reset_mock()
                fixture.change = lambda sig: self.assertEqual(sig["saved_mr_level"], level) or sig
                fixture.create("AA")
                self.assertEqual([call.args[0] for call in fixture.elf.call_args_list], [Path(op), Path(other)])
                exports.discard(saved)
            exports.remove(wave)
            with self.assertRaisesRegex(ValueError, "KCP requires Wave 35-B and initial-state support"):
                fixture.create("AA")
            exports.remove(hardening.MARKER)
            with self.assertRaisesRegex(ValueError, "Missing: flaKcpForward24KeyAbi"):
                fixture.create("AA")
