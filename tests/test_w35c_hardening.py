"""CPU-only Wave 35-C regressions. No torch, torch_npu, or device runtime needed."""

from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
CP = ROOT / "torch_custom/fla_npu/fla_npu/cp"
OP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
KERNEL = OP / "op_kernel"
SCAN = (KERNEL / "arch35/scan_parallel_exchange.h").read_text()
SCHEDULE = (KERNEL / "forward_schedule.h").read_text()
EXEC = (ROOT / "torch_custom/fla_npu/csrc/include/stable/exec.h").read_text()
TILING = (OP / "op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp").read_text()
MARKER = "flaKcpForward24KeyAbi"


def load(name):
    spec = importlib.util.spec_from_file_location("_w35c.cp." + name, CP / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# Avoid package initialization, which loads torch. Only the context type is
# referenced by kda.py at import time.
with patch.dict(sys.modules, {"_w35c.cp.context": NS(FlashKdaCpContext=object)}):
    session = load("session")
    kda = load("kda")


def mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2))
                 for i in range(2))


def prefix(matrices):
    state = ((1, 0), (0, 1))
    for matrix in matrices:
        state = mul(matrix, state)
    return state


class StreamingScan(unittest.TestCase):
    def test_cp10_cp11_rank_nine(self):
        # Rank 1 relays E(0..1) to rank 9. Both CP10 (post=0) and CP11
        # (post=1) can precompose 6..7 into 8 while waiting on 2..5.
        for world in (10, 11):
            for head in (0, 31, 32, 47):  # full wave and deferred tail, W=32
                with self.subTest(world=world, head=head):
                    rank = 9
                    ops = [((1, i + 1), (head + 1, 1 + (i + 1) * (head + 1))) for i in range(world)]
                    self.assertNotEqual(mul(ops[6], ops[7]), mul(ops[7], ops[6]))
                    slots = [prefix(ops[max(0, rank - 2 * d + 1):rank - d + 1])
                             for d in (1, 2, 4, 8)]
                    first_e = len(slots) - 1
                    folded = first_e > 1 and rank >= 4 and world - 1 - rank <= 1
                    self.assertTrue(folded and first_e >= 3)
                    slots[0] = mul(slots[0], slots[1])

                    def merge(fixed):
                        summary = first_e - 1 - int(folded and first_e == 2)
                        state = mul(slots[summary], slots[first_e])
                        for s in reversed(range(summary)):
                            if fixed and folded and s == 1:
                                continue
                            state = mul(slots[s], state)
                        return state

                    expected = prefix(ops[:rank])
                    self.assertEqual(merge(False), prefix(ops[:8] + ops[6:9]))
                    self.assertNotEqual(merge(False), expected)
                    self.assertEqual(merge(True), expected)

    def test_both_native_merges_skip_consumed_slot(self):
        self.assertIn("preComposed01 ? kScanFolded01", SCAN)
        self.assertIn("wave0SummarySlot & kScanFolded01", SCHEDULE)
        self.assertIn("wave0SummarySlot &= ~kScanFolded01", SCHEDULE)
        for source, start in ((SCAN, "summarySlot"), (SCHEDULE, "wave0SummarySlot")):
            loop = source.split("for (uint32_t s = " + start + ";", 1)[1]
            before_apply = loop.split("work.template ScanApply<false>(s - 1U, head);", 1)[0]
            self.assertRegex(before_apply, r"if \(preComposed01 && \(s - 1U\) == 1U\) \{\s+continue;")


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.group = object()
        self.device = NS(type="npu", index=0)
        self.props = NS(name="A5", cube_core_num=32, vector_core_num=64)
        self.npu = NS(current_device=lambda: 0, get_device_properties=lambda _: self.props,
                      device=lambda _: nullcontext(), current_stream=lambda _: NS(npu_stream=123))
        self.dist = ModuleType("torch.distributed")
        self.dist.is_initialized = lambda: True
        self.dist.get_rank = lambda _: 0
        self.dist.get_world_size = lambda _: self.world
        self.dist.all_gather_object = self.gather
        self.world = 2
        self.change = lambda signature: signature
        torch = ModuleType("torch")
        torch.npu = self.npu
        torch.device = lambda kind, index: self.device
        torch.inference_mode = lambda _: nullcontext()
        torch.distributed = self.dist
        self.stable = NS(_nowait_allowed=lambda: False, _layer_context=lambda: None)
        self.elf = Mock(return_value={"aclnnFlashKdaCpFwdGetWorkspaceSize", "aclnnFlashKdaCpFwd",
                                     "flaKcpForwardInitialStateAbi", MARKER})
        modules = {"torch": torch, "torch.distributed": self.dist,
                   "_w35c.ops.ascendc": NS(_stable=self.stable),
                   "_w35c._op_abi": NS(elf_exported_symbols=self.elf)}
        for p in (patch.dict(sys.modules, modules), patch.object(session, "_control_group", lambda g, control=None: g if control is None else control),
                  patch.object(session, "_probe_kcp_forward_caps", return_value=((True, 32, 16 << 20, 0), 2)),
                  patch.dict(os.environ, {"FLA_NPU_OP_API_LIBS": "op.so"}, clear=True)):
            p.start()
            self.addCleanup(p.stop)

    def gather(self, reports, packet, group):
        self.assertIs(group, self.group)
        signature, _, error = packet
        reports[:] = [(signature, topo, error) for topo in self.topology]
        if error is None:
            reports[-1] = (self.change(signature), self.topology[-1], error)

    def create(self, hosts, **kwargs):
        self.world = len(hosts)
        self.topology = [((h, h), i, hosts[:i].count(h), (None, None, None), False)
                         for i, h in enumerate(hosts)]
        self.state = session._ShmemState(7, NS(npu_stream=123), self.device, self.group, hosts,
                                         exchange_mode=2, host=Mock(), supports_training_caches=True)
        self.state._on_creation_stream = lambda: True
        self.state.launch = Mock(return_value="ok")
        with patch.object(session, "_probe_superpod_topology", return_value=(None, None, None, 0)), \
                patch.object(session, "_prepare_shmem", return_value=(None, None, None, NS(arch=3510, supports_training_caches=True))), \
                patch.object(session, "open_shmem_session", return_value=self.state) as opener:
            self.opener = opener
            fields = session._FlashKdaCpSessionConfig.__dataclass_fields__
            config_kwargs = {k: kwargs.pop(k) for k in fields if k in kwargs}
            if config_kwargs or "engine" in kwargs or "_virtual_local_world_size" in kwargs:
                self.cp = session._create_flash_kda_cp_session(
                    cp_group=self.group, num_heads=48,
                    config=session._FlashKdaCpSessionConfig(**config_kwargs), **kwargs,
                )
            else:
                self.cp = session.create_flash_kda_cp_session(cp_group=self.group, num_heads=48, **kwargs)
        return self.cp

    def submit(self):
        t = NS(shape=(1, 48, 1024, 128), record_stream=lambda _: None)
        batch = NS(local_cu_seqlens=t, pre_num_ranks_by_part=(0,), post_num_ranks_by_part=(1,),
                   partition_layout=0, front_num_seqs=0, exchange_mode=2, session=self.cp,
                   metadata=NS(global_cu_seqlens=(0, 2048), num_tokens=1024, span_all_ranks_tolerant=True),
                   _protocol_cache={})
        return self.state.forward(t, t, t, t, t, None, None, False, batch, scale=0.1, lower_bound=-5.,
                                  layout=0, save_training=False, disable_recompute=False, state_v_first=False,
                                  return_intermediate_states=False, safe_gate=True, use_gate_in_kernel=True,
                                  use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)

    def test_topology_sentinels_and_valid_zero(self):
        def physical_id(index, result):
            result._obj.value = index + 3
            return 0

        with patch.object(session.C, "CDLL") as acl:
            lookup = acl.return_value.aclrtGetPhyDevIdByUserDevId
            lookup.side_effect = physical_id
            for value, expected in (("-1", None), ("-42", None), ("N/A", None), ("3.5", None), ("0", 0)):
                out = "".join(k + " : " + value + "\r\n" for k in ("Super Pod ID", "Chassis ID", "Server Index"))
                with patch("subprocess.check_output", return_value=out) as probe:
                    self.assertEqual(session._probe_superpod_topology(0), (expected, expected, expected, 3))
                    self.assertEqual(probe.call_args.args[0][-1], "3")
            lookup.side_effect = None
            lookup.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "ACL error"):
                session._probe_superpod_topology(0)

    def test_k8s_identity_precedence(self):
        with patch("socket.gethostname", return_value="worker"), \
                patch.object(Path, "read_text", side_effect=["boot1\n", "boot2", OSError()]):
            self.assertEqual(session._node_identity(), ("boot1", "worker"))
            self.assertEqual(session._node_identity(), ("boot2", "worker"))
            self.assertEqual(session._node_identity(), (None, "worker"))
        cp = self.create("AB")  # Same local device number, separate boots
        self.assertFalse(cp.topology_info["single_host"])
        self.assertFalse(cp.topology_info["same_chassis"])
        self.assertEqual(cp.topology_info["transport"], 5)

    def test_contiguous_physical_blocks(self):
        for hosts, expected in (("ABAB", 1), ("AABB", 2), ("ABBA", 1), ("AAAB", 1), ("AAAA", 4)):
            with self.subTest(hosts=hosts):
                self.assertEqual(self.create(hosts).local_world_size, expected)
        for hosts in ("ABAB", "AAAA"):
            with self.assertRaisesRegex(ValueError, "contiguous"):
                self.create(hosts, local_world_size=2)
            self.opener.assert_not_called()
        self.assertEqual(self.create("AABB", local_world_size=2).local_world_size, 2)
        self.assertEqual(self.create("ABAB", local_world_size=1).local_world_size, 1)
        self.assertEqual(self.create("AAAA", _virtual_local_world_size=2).local_world_size, 2)

    def test_build_capabilities_and_core_count_must_agree(self):
        version = "window-v6-decoupled"
        for other in ((("otherAbi",), "A5", 32, 64, version), ((MARKER,), "A5", 16, 64, version),
                      ((MARKER,), "A5", 32, 64, "switch-v5-inline-b2"), ((MARKER,), "A5", 32, 64)):
            def change(signature):
                self.assertEqual(signature["fingerprint"], ((MARKER,), "A5", 32, 64, version))
                return dict(signature, fingerprint=other)
            self.change = change
            with self.assertRaisesRegex(ValueError, "disagree.*build fingerprint"):
                self.create("AA")
            self.opener.assert_not_called()
        self.change = lambda signature: signature
        self.assertEqual(session._check_kcp_forward_abi(), (MARKER,))

    def test_agreed_cache_budget(self):
        self.change = lambda signature: dict(signature, max_cache_mb=768)
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.create("AA", max_cache_mb=512)
        self.opener.assert_not_called()
        self.change = lambda signature: signature
        self.assertEqual(self.create("AA", max_cache_mb=512)._max_cache_mb, 512)
        self.assertEqual(self.submit(), "ok")
        self.state.launch.assert_called_once()

    def test_commit_after_launch_and_poison_on_failure(self):
        self.create("AA")
        prior = ("prior",)
        self.state._last_window_key = prior
        self.state.host.drain.return_value = 0
        self.state._flush = Mock()
        self.state.launch.side_effect = RuntimeError("launch failed")
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            self.submit()
        self.assertTrue(self.state.launch.call_args.args[16] & session._WIRE_SWITCH_RESET)
        self.assertIs(self.state._last_window_key, prior)
        self.assertTrue(self.state._poisoned)
        self.state.host.poison.assert_called_once_with(7)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            self.submit()
        self.state.launch.assert_called_once()

    def test_success_has_no_forward_collective(self):
        self.create("AA")
        self.state.launch.side_effect = lambda *args: self.state._last_window_key
        with patch.object(session, "_agree", side_effect=AssertionError), \
                patch.object(session, "_collective", side_effect=AssertionError):
            self.assertIsNone(self.submit())
            self.assertIsNotNone(self.state._last_window_key)
            self.assertEqual(self.submit(), self.state._last_window_key)

    def test_inline_accessor_registration_and_failure(self):
        register = Mock()
        self.stable._launcher_lib = lambda: NS(fla_npu_stable_set_kcp_barrier_stream=register)
        accessor = Mock(return_value=123)
        self.stable._barrier_stream_fn = lambda: accessor
        session._register_barrier_stream()
        callback = register.call_args.args[0]
        accessor.assert_not_called()
        self.assertEqual(callback(0), 123)
        accessor.assert_called_once_with(0)
        accessor.side_effect = RuntimeError("queue failed")
        self.assertEqual(callback(0), -1)


class NativeContracts(unittest.TestCase):
    def test_enqueue_returns_before_barrier_and_direct_launch(self):
        body = EXEC.split("if (detail::enqueue_launch(", 1)[1]
        early, inline = body.split("return;", 1)
        self.assertRegex(early, r"executor, held, on_failure\)\) \{\s*$")
        self.assertNotIn("barrier_stream", early)
        drain, _ = inline.split("const int launch_ret = launch(", 1)
        self.assertIn('std::strcmp(api, "aclnnFlashKdaCpFwd")', drain)
        self.assertIn("barrier_stream(workspace_meta.device_index)", drain)
        self.assertNotIn("enqueue_enabled()", drain)
        self.assertNotIn("synchronize_after_refusal", drain)

    def test_transport_fallbacks_in_both_schedules(self):
        self.assertEqual(SCAN.count("HierPullStripe(p,"), 2)
        self.assertEqual(SCAN.count("HierPushStripe(p,"), 2)
        pull, push = SCAN.split("void HierPullStripe(", 1)[1].split("void HierPushStripe(", 1)
        self.assertLess(pull.index("IsMtePeer(peer)"), pull.index("GetRangeMtePingPong"))
        self.assertLess(pull.index("aclshmem_getmem_nbi"), pull.index("aclshmem_quiet"))
        self.assertLess(push.index("IsMtePeer(peer)"), push.index("PutRangeMtePingPong"))
        self.assertLess(push.index("IsUdmaPeer(peer)"), push.index("PutRangeUdmaParallel"))
        self.assertIn("PutBytes(", push.split("void HierB0AckTree", 1)[0])

    def test_receive_snapshot_survives_late_ready(self):
        exchange = (KERNEL / "forward_exchange.h").read_text()
        latch = exchange.split("bool LatchScanRound(", 1)[1].split("#endif", 1)[0]
        self.assertIn("DataCopy(snapshot, line, words)", latch)
        self.assertIn("Mark(ScanLatch(p, index), kError)", latch)
        self.assertNotIn("SyncAll", latch)
        for source in (SCAN, SCHEDULE):
            reads = re.findall(r"ReadSignalKind\((.*?)\);", source, re.S)
            self.assertTrue(reads)
            self.assertTrue(all(arg.startswith("ScanLatch(") for arg in reads))
            self.assertNotRegex(source, r"lane == 1 && \w+\) \{\s+\w+ = LatchScanRound")
        self.assertIn("ScanLatch(p, w * kBits + slot)", SCAN)
        self.assertIn("ScanLatch(p, 4U * kBits + cw * nBits + r)", SCAN)


class Tensor:
    def __init__(self, shape, strides, contiguous=True, dtype="bf16"):
        self.shape, self.strides = shape, strides
        self.ndim = len(shape)
        self.contiguous, self.dtype = contiguous, dtype
        self.device, self.format = "npu:0", 2

    def is_contiguous(self):
        return self.contiguous

    def stride(self):
        return self.strides


class FastInputs(unittest.TestCase):
    def setUp(self):
        runtime = NS(get_npu_format=lambda t: t.format)
        for p in (patch.dict(sys.modules, {"torch_npu": runtime}),
                  patch.multiple(kda, _TORCH_TENSOR=Tensor, _TORCH_BF16="bf16", _TORCH_FP32="fp32")):
            p.start()
            self.addCleanup(p.stop)
        self.args = [Tensor((4, 1, 128), (128, 0, 1)) for _ in range(4)]
        self.args.extend([Tensor((4, 1), (1, 0)), Tensor((1,), (0,), dtype="fp32"),
                          Tensor((1, 128), (0, 1), dtype="fp32")])

    def validate(self):
        return kda._validate_fast_inputs(2, "npu:0", 8, 4, *self.args, None)

    def test_private_formats_including_optional_inputs(self):
        for i, tensor in enumerate(self.args):
            with self.subTest(index=i):
                for fmt in (0, 2, 30, 47):
                    tensor.format = fmt
                    self.assertEqual(self.validate()[0], 1)
                tensor.format = 29
                with self.assertRaisesRegex(ValueError, "public NPU formats"):
                    self.validate()
                tensor.format = 2

    def test_zero_singleton_stride_only(self):
        self.assertEqual(self.validate()[0], 1)
        self.args[0] = Tensor((4, 1, 128), (256, 0, 1), False)
        self.assertEqual(self.validate()[0], 1)
        self.assertIn("dim == 1 && raw == 0", TILING)
        for strides in ((0, 0, 1), (64, 0, 1), (256, -1, 1)):
            self.args[0].strides = strides
            with self.assertRaisesRegex(ValueError, "non-overlapping"):
                self.validate()


if __name__ == "__main__":
    unittest.main()
