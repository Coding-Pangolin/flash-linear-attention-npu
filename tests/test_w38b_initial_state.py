"""CPU-only CP forward contract checks, including the private Stable call boundary."""

from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
CP = ROOT / "torch_custom/fla_npu/fla_npu/cp"
OP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
DEVICE = NS(type="npu", index=0)
CUTS = (0, 2, 6, 7, 11, 12)
MARKER = "flaKcpForwardInitialStateAbi"


def load(name):
    spec = importlib.util.spec_from_file_location("_w38b.cp." + name, CP / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


context, session, kda = map(load, ("context", "session", "kda"))


class Tensor:
    def __init__(self, shape, dtype="bf16", *, device=DEVICE, contiguous=True, fmt=2, grad=False):
        self.shape, self.ndim, self.dtype = shape, len(shape), dtype
        self.device, self.contiguous, self.fmt = device, contiguous, fmt
        self.requires_grad = grad
        self.stream = None

    def is_contiguous(self):
        return self.contiguous

    def record_stream(self, stream):
        self.stream = stream

    def stride(self):
        size, strides = 1, []
        for dim in reversed(self.shape):
            strides.append(size)
            size *= dim
        return strides[::-1]

    def transpose(self, i, j):
        dims = list(self.shape)
        dims[i], dims[j] = dims[j], dims[i]
        return Tensor(tuple(dims), self.dtype)

    def unsqueeze(self, axis):
        return Tensor(self.shape[:axis] + (1,) + self.shape[axis:], self.dtype)

    def detach(self):
        return Tensor(self.shape, self.dtype)


class InitialStateTests(unittest.TestCase):
    def setUp(self):
        self.stream = NS(npu_stream=42)
        npu = NS(current_device=lambda: 0, current_stream=lambda _: self.stream, device=lambda _: nullcontext())
        dist = NS(get_backend=lambda _: "gloo", get_world_size=lambda _: 2, all_gather=self.gather_packet,
                  all_gather_object=self.gather)
        torch = NS(Tensor=Tensor, float32="fp32", bfloat16="bf16", npu=npu, distributed=dist,
                   tensor=lambda data, **kw: data, empty_like=lambda _: None, int64="i64",
                   is_grad_enabled=lambda: True, is_inference_mode_enabled=lambda: False,
                   inference_mode=lambda _: nullcontext())
        self.peer_differs = False
        self.flags = []
        self.libs = {"opp": {"aclnnFlashKdaCpFwdGetWorkspaceSize", "aclnnFlashKdaCpFwd",
                             MARKER, "flaKcpForward24KeyAbi", "flaKcpForwardReuseZeroTailOn", "flaKcpForwardWave35BAbi"}}
        stable = NS(_nowait_allowed=lambda: False, _layer_context=lambda: {"libraries": tuple(self.libs)})
        abi = NS(elf_exported_symbols=lambda path, prefixes: self.libs[str(path)])
        modules = {"torch": torch, "torch.distributed": dist, "torch_npu": NS(get_npu_format=lambda t: t.fmt),
                   "_w38b.ops.ascendc": NS(_stable=stable), "_w38b._op_abi": abi}
        for guard in (patch.dict(sys.modules, modules), patch.object(kda, "_TORCH", None)):
            guard.start()
            self.addCleanup(guard.stop)
        self.state = session._ShmemState(1, self.stream, DEVICE, object(), (0, 1, 2), exchange_mode=2,
                                         host=Mock(), supports_training_caches=True)
        self.state._batch_protocol = Mock(return_value=(2, 0, (1,), (1,)))
        self.state.launch = Mock(return_value=(None,) * 16)

    def gather_packet(self, peers, local, group):
        self.flags.append(local[8])
        remote = local.copy()
        if self.peer_differs:
            remote[8] ^= 1 << 8
        peers[:] = [NS(tolist=lambda: local), NS(tolist=lambda: remote)]

    def gather(self, reports, packet, group):
        signature, error = packet
        peer = signature
        if error is None:
            options = signature[-1]
            if self.peer_differs:
                peer = (*signature[:-1], (*options[:-1], options[-1] ^ (1 << 8)))
        reports[:] = [packet, (peer, error)]

    def run_forward(self, seed, *, strict=False, layout="TND", cuts=CUTS, rank=1, grad=False,
                    partition_layout=0, front_num_seqs=0, **kwargs):
        self.state.strict_agree = strict
        meta = context.build_contiguous_metadata(cuts, rank=rank, world_size=3)
        batch = context.FlashKdaCpContext(NS(_shmem=self.state, num_heads=4), meta,
                                          Tensor((meta.num_segments + 1,), "i32"),
                                          (meta.pre_num_ranks,), (meta.post_num_ranks,), exchange_mode=2,
                                          partition_layout=partition_layout, front_num_seqs=front_num_seqs)
        shape = {"TND": (4, 2), "NTD": (2, 4), "BNSD": (1, 2, 4), "BSND": (1, 4, 2)}[layout]
        q = Tensor(shape + (128,), grad=grad)
        kda.flash_kda_cp(q, q, q, q, Tensor(shape), cp_context=batch, layout=layout, initial_state=seed, **kwargs)
        return self.state.launch.call_args.args

    def test_dense_and_packed_both_state_layouts(self):
        for layout in ("TND", "NTD", "BNSD", "BSND"):
            for vk in (False, True):
                for strict in (False, True):
                    with self.subTest(layout=layout, vk=vk, strict=strict):
                        packed = layout in ("TND", "NTD")
                        seed = Tensor((5 if packed else 1, 2, 128, 128), "fp32")
                        args = self.run_forward(seed, strict=strict, layout=layout, state_v_first=vk,
                                                cuts=CUTS if packed else (0, 12))
                        self.assertIs(args[12], seed)
                        self.assertEqual(args[13], int(packed))
                        self.assertIs(args[20], vk)
                        self.assertIs(seed.stream, self.stream)

    def test_packed_batch_one_views_use_global_intervals(self):
        for layout in ("BSND", "BNSD"):
            with self.assertRaisesRegex(ValueError, "initial_state"):
                self.run_forward(Tensor((1, 2, 128, 128), "fp32"), layout=layout)
            seed = Tensor((5, 2, 128, 128), "fp32")
            for rank, first in enumerate((0, 1, 3)):
                args = self.run_forward(seed, layout=layout, rank=rank)
                self.assertEqual(args[12:14], (seed, first))

    def test_validation_before_launch(self):
        shape = (5, 2, 128, 128)
        invalid = [object(), Tensor(shape), Tensor(shape, "fp32", contiguous=False),
                   Tensor(shape, "fp32", fmt=29), Tensor(shape, "fp32", device=NS(type="npu", index=1))]
        invalid += [Tensor(s, "fp32") for s in ((3, 2, 128, 128), (5, 1, 128, 128),
                                                (5, 2, 127, 128), (5, 2, 128, 127), (5, 2, 128))]
        for strict in (False, True):
            for seed in invalid:
                with self.assertRaisesRegex((ValueError, TypeError), "initial_state"):
                    self.run_forward(seed, strict=strict, state_v_first=True)
            with self.assertRaisesRegex(NotImplementedError, "initial_state"):
                self.run_forward(Tensor(shape, "fp32", grad=True), strict=strict)
            with self.assertRaisesRegex(NotImplementedError, "allow_neg_eigval"):
                self.run_forward(None, strict=strict, allow_neg_eigval=True)
        self.state.launch.assert_not_called()

    def test_bad_seed_does_not_poison_next_request(self):
        for strict in (False, True):
            with self.assertRaisesRegex(ValueError, "initial_state"):
                self.run_forward(Tensor((1, 2, 128, 128), "fp32"), strict=strict)
            self.assertFalse(self.state._poisoned)
            self.assertIsNone(self.run_forward(None, strict=strict)[12])
        self.state.host.poison.assert_not_called()
        self.assertEqual(self.state.launch.call_count, 2)

    def test_strict_partition_and_poison_fail_before_agreement(self):
        dist = sys.modules["torch.distributed"]
        with patch.object(dist, "all_gather", wraps=dist.all_gather) as gather:
            for kwargs in (dict(partition_layout=1), dict(front_num_seqs=1)):
                with self.assertRaisesRegex(ValueError, "rank 0.*continuous partition"):
                    self.run_forward(None, strict=True, **kwargs)
                self.assertFalse(self.state._poisoned)
            self.state._poisoned = True
            with self.assertRaisesRegex(ValueError, "rank 0.*poisoned"):
                self.run_forward(None, strict=True)
            self.assertEqual([call.args[1][0] for call in gather.call_args_list], [1, 1, 1])
        self.state.launch.assert_not_called()
        self.state.host.poison.assert_not_called()

    def test_strict_presence_and_mismatch(self):
        seed = Tensor((5, 2, 128, 128), "fp32")
        self.run_forward(seed)
        self.assertEqual(self.flags, [])
        self.assertEqual(self.run_forward(None, strict=True)[12:14], (None, 0))
        self.run_forward(seed, strict=True, state_v_first=True)
        self.assertEqual(self.flags, [2 << 9, (2 << 9) | 257])
        self.peer_differs = True
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.run_forward(seed, strict=True)
        self.assertEqual(self.state.launch.call_count, 3)

    def test_training_policy_preserves_seed(self):
        seed = Tensor((5, 2, 128, 128), "fp32")
        for strict in (False, True):
            for full in (False, True):
                args = self.run_forward(seed, strict=strict, grad=True, disable_recompute=full)
                self.assertIs(args[12], seed)
                self.assertEqual(args[-3:-1], (True, full))

    def test_global_index_including_continuation_and_aligned_cut(self):
        for cuts, expected in [(CUTS, [[0, 1], [None, 2, 3], [None, 4]]),
                               ((0, 4, 5, 12), [[0], [1, 2], [None]]),
                               ((0, 12), [[0], [None], [None]])]:
            for rank, indices in enumerate(expected):
                meta = context.build_contiguous_metadata(cuts, rank=rank, world_size=3)
                actual = [None if i == 0 and meta.pre_num_ranks else meta.global_seq_start + i
                          for i in range(meta.num_segments)]
                self.assertEqual(actual, indices)

    def test_abi_marker_required_in_query_library(self):
        version = "flaKcpForward24KeyAbi"
        self.assertEqual(session._check_kcp_forward_abi()[0], version)
        self.libs["opp"].remove(version)
        with self.assertRaisesRegex(RuntimeError, version):
            session._check_kcp_forward_abi()
        self.libs["opp"].add(version)
        self.libs["opp"].remove(MARKER)
        self.libs["opp"].add("flaKcpForwardPreprocessedInputsAbi")
        with self.assertRaisesRegex(RuntimeError, MARKER):
            session._check_kcp_forward_abi()
        self.libs["other"] = {MARKER}
        with self.assertRaisesRegex(RuntimeError, "same OPP"):
            session._check_kcp_forward_abi()
        stable = (CP.parents[1] / "csrc/src/stable_flash_kda_cp_fwd.cpp").read_text()
        self.assertIn(f'runtime.symbol("{MARKER}")', stable)
        self.assertIn(f'void {MARKER}()', (OP / "op_host/op_api/aclnn_flash_kda_cp_fwd.cpp").read_text())


if __name__ == "__main__":
    unittest.main()
