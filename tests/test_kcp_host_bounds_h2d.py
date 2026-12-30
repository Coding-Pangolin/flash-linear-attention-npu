# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for pinned async bounds H2D staging and caching in fla_npu.cp.context."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_kcp_contract import metadata, shmem


class _FakeEvent:
    def __init__(self, *, ready=True, fail_record=False):
        self.ready = ready
        self.fail_record = fail_record
        self.recorded_streams = []
        self.sync_calls = 0

    def record(self, stream):
        if self.fail_record:
            raise RuntimeError("record failed")
        self.recorded_streams.append(stream)

    def query(self):
        return self.ready

    def synchronize(self):
        self.sync_calls += 1
        self.ready = True


class _FakeDeviceTensor:
    def __init__(self, shape, dtype, device):
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.data = None
        self.copy_calls = []

    def copy_(self, src, non_blocking=False):
        self.copy_calls.append((src, non_blocking))
        self.data = src.clone()
        return self

    def tolist(self):
        return self.data.tolist()


class _FakeNpuTorch:
    int32 = torch.int32
    int64 = torch.int64
    inference_mode = staticmethod(torch.inference_mode)

    def __init__(self, stream, *, event_ready=True, fail_record=False):
        self.stream = stream
        self.event_ready = event_ready
        self.fail_record = fail_record
        self.events = []
        self.pinned_allocs = []
        self.device_allocs = []
        self.sync_device_tensor_calls = 0
        self.npu = SimpleNamespace(
            current_stream=lambda _: stream,
            Event=self._make_event,
        )

    def _make_event(self):
        ev = _FakeEvent(ready=self.event_ready, fail_record=self.fail_record)
        self.events.append(ev)
        return ev

    @staticmethod
    def device(dev):
        return dev

    def empty(self, size, *, dtype=None, device=None, pin_memory=False):
        if device is not None and getattr(device, "type", str(device).split(":", 1)[0]) != "cpu":
            t = _FakeDeviceTensor(size, dtype, device)
            self.device_allocs.append(t)
            return t
        t = torch.empty(size, dtype=dtype)
        if pin_memory:
            self.pinned_allocs.append(("empty", size, t))
        return t

    def tensor(self, data, *, dtype=None, device=None, pin_memory=False):
        if device is not None and getattr(device, "type", str(device).split(":", 1)[0]) != "cpu":
            self.sync_device_tensor_calls += 1
        t = torch.tensor(data, dtype=dtype)
        if pin_memory:
            self.pinned_allocs.append(("tensor", len(data), t))
        return t


class BoundsH2DPoolTest(unittest.TestCase):
    def _make_session(self, device, stream, *, world=4, strict_agree=False, close_fn=None):
        state = SimpleNamespace(
            handle=1, device=device, stream=stream, group=object(),
            exchange_mode=2, strict_agree=strict_agree,
            close=close_fn if close_fn is not None else (lambda: setattr(state, "handle", None)),
        )
        return shmem.FlashKdaCpSession(state, 0, world, 64)

    def test_npu_unseen_bounds_uses_pinned_async_copy_and_caches_hits(self):
        stream = object()
        npu_dev = SimpleNamespace(type="npu", index=0)
        fake = _FakeNpuTorch(stream, event_ready=True)
        pool = metadata._BoundsH2DPool()

        # First unseen bounds: allocates one 2D pinned slab, copies non_blocking=True, records event.
        local1, is_new1 = pool.transfer((0, 128, 1024), npu_dev, stream, fake)
        self.assertTrue(is_new1)
        self.assertEqual(fake.sync_device_tensor_calls, 0)
        self.assertEqual(len(fake.pinned_allocs), 1)
        self.assertEqual(fake.pinned_allocs[0][0], "empty")
        self.assertEqual(local1.tolist(), [0, 128, 1024])
        self.assertEqual(len(local1.copy_calls), 1)
        self.assertTrue(local1.copy_calls[0][1])  # non_blocking=True
        self.assertEqual(len(fake.events), 1)
        self.assertEqual(fake.events[0].recorded_streams, [stream])

        pool.commit((0, 128, 1024), local1)

        # Second call with same bounds: cache hit, zero extra copies or allocations.
        local2, is_new2 = pool.transfer((0, 128, 1024), npu_dev, stream, fake)
        self.assertFalse(is_new2)
        self.assertIs(local2, local1)
        self.assertEqual(len(fake.device_allocs), 1)
        self.assertEqual(len(fake.pinned_allocs), 1)

        # New unseen bounds: reuses existing pinned slab without new pinned alloc.
        local3, is_new3 = pool.transfer((0, 256, 1024), npu_dev, stream, fake)
        self.assertTrue(is_new3)
        self.assertEqual(local3.tolist(), [0, 256, 1024])
        self.assertEqual(len(fake.pinned_allocs), 1)
        self.assertTrue(local3.copy_calls[0][1])

    def test_inflight_ring_slots_never_overwritten_and_overflow_retained(self):
        stream = object()
        npu_dev = SimpleNamespace(type="npu", index=0)
        fake = _FakeNpuTorch(stream, event_ready=False)  # All DMAs stay in-flight!
        pool = metadata._BoundsH2DPool()

        ring_n = metadata._PINNED_RING_SLOTS
        for i in range(ring_n):
            cu = (0, i + 1, 4096)
            t, is_new = pool.transfer(cu, npu_dev, stream, fake)
            self.assertTrue(is_new)
            self.assertEqual(t.tolist(), list(cu))
        for i in range(ring_n):
            self.assertEqual(pool._slab[i, :3].tolist(), [0, i + 1, 4096])
        self.assertEqual(len(pool._pending), 0)

        # Overflow to dedicated pinned tensor retained in _pending.
        cu_over = (0, 999, 4096)
        t_over, _ = pool.transfer(cu_over, npu_dev, stream, fake)
        self.assertEqual(t_over.tolist(), [0, 999, 4096])
        self.assertEqual(len(pool._pending), 1)
        self.assertEqual(pool._pending[0][1].tolist(), [0, 999, 4096])
        for i in range(ring_n):
            self.assertEqual(pool._slab[i, :3].tolist(), [0, i + 1, 4096])

        # Mark all events complete -> drains _pending and reuses ring slot cleanly.
        for ev in fake.events:
            ev.ready = True
        cu_after = (0, 777, 4096)
        t_after, _ = pool.transfer(cu_after, npu_dev, stream, fake)
        self.assertEqual(t_after.tolist(), [0, 777, 4096])
        self.assertEqual(len(pool._pending), 0)

    def test_oversized_bounds_and_pending_cap_sync(self):
        stream = object()
        npu_dev = SimpleNamespace(type="npu", index=0)
        fake = _FakeNpuTorch(stream, event_ready=False)
        pool = metadata._BoundsH2DPool()

        big_n = metadata._PINNED_SLOT_CAP + 8
        for i in range(metadata._MAX_PENDING_PINNED + 3):
            cu = tuple(range(0, big_n * 4, 4))[:-1] + (big_n * 4 + i,)
            t, _ = pool.transfer(cu, npu_dev, stream, fake)
            self.assertEqual(t.tolist(), list(cu))
            self.assertTrue(t.copy_calls[0][1])

        self.assertEqual(len(pool._pending), metadata._MAX_PENDING_PINNED)
        synced = sum(ev.sync_calls for ev in fake.events)
        self.assertEqual(synced, 3)

    def test_inference_mode_transition_keeps_slab_and_cache_normal(self):
        stream = object()
        npu_dev = SimpleNamespace(type="npu", index=0)
        fake = _FakeNpuTorch(stream, event_ready=True)
        pool = metadata._BoundsH2DPool()

        # First transfer inside torch.inference_mode(True) must create non-inference slab & tensor.
        with torch.inference_mode(True):
            t1, _ = pool.transfer((0, 64, 512), npu_dev, stream, fake)
            pool.commit((0, 64, 512), t1)
        self.assertFalse(pool._slab.is_inference())
        self.assertFalse(t1.data.is_inference())

        # Exiting inference_mode and writing to the reused slab must succeed with zero RuntimeError.
        with torch.inference_mode(False):
            t2, _ = pool.transfer((0, 128, 512), npu_dev, stream, fake)
            pool.commit((0, 128, 512), t2)
            # Also verify CPU fallback creates normal non-inference tensor.
            cpu_pool = metadata._BoundsH2DPool()
            with torch.inference_mode(True):
                c1, _ = cpu_pool.transfer((0, 64, 512), torch.device("cpu"), stream, torch)
            self.assertFalse(c1.is_inference())
        self.assertEqual(t2.tolist(), [0, 128, 512])

    def test_failed_event_record_does_not_store_unrecorded_event(self):
        stream = object()
        npu_dev = SimpleNamespace(type="npu", index=0)
        fake = _FakeNpuTorch(stream, event_ready=True, fail_record=True)
        pool = metadata._BoundsH2DPool()
        with self.assertRaisesRegex(RuntimeError, "record failed"):
            pool.transfer((0, 64, 512), npu_dev, stream, fake)
        self.assertTrue(all(ev is None for ev in pool._events))

    def test_lru_move_to_end_order_strict_agree_and_direct_session_close(self):
        stream = object()
        session = self._make_session(torch.device("cpu"), stream, strict_agree=True)
        npu = SimpleNamespace(current_stream=lambda _: stream)

        with (patch.object(torch, "npu", npu, create=True),
              patch.object(shmem, "_agree", side_effect=ValueError("rank mismatch"))):
            with self.assertRaisesRegex(ValueError, "rank mismatch"):
                metadata.build_flash_kda_cp_context([0, 8, 32], session=session)
        self.assertEqual(len(session._bounds_h2d._cache), 0)

        # Verify exact LRU move_to_end eviction order.
        order_log = []
        session_local = self._make_session(
            "cpu", stream, strict_agree=False,
            close_fn=lambda: (order_log.append("shmem_close"), setattr(session_local._shmem, "handle", None)),
        )
        with patch.object(torch, "npu", npu, create=True):
            keys = []
            for i in range(metadata._LOCAL_CU_CACHE_MAX):
                cu = [0, (i + 1) * 4, (i + 1) * 16]
                ctx = metadata.build_flash_kda_cp_context(cu, session=session_local)
                keys.append(ctx.metadata.cu_seqlens)
            # Re-access oldest key[0] -> promotes it to MRU; key[1] becomes LRU.
            ctx_hit = metadata.build_flash_kda_cp_context([0, 4, 16], session=session_local)
            self.assertEqual(ctx_hit.metadata.cu_seqlens, keys[0])
            # Insert one new key -> must evict keys[1], keeping keys[0]!
            metadata.build_flash_kda_cp_context([0, 999 * 4, 999 * 16], session=session_local)
        self.assertEqual(len(session_local._bounds_h2d._cache), metadata._LOCAL_CU_CACHE_MAX)
        self.assertIn(keys[0], session_local._bounds_h2d._cache)
        self.assertNotIn(keys[1], session_local._bounds_h2d._cache)

        # Direct session.close() must drain shmem first and then clear _bounds_h2d!
        orig_clear = metadata._BoundsH2DPool.clear
        def tracked_clear(self_pool):
            order_log.append("bounds_clear")
            orig_clear(self_pool)
        with patch.object(metadata._BoundsH2DPool, "clear", tracked_clear):
            session_local.close()
        self.assertEqual(order_log, ["shmem_close", "bounds_clear"])
        self.assertEqual(len(session_local._bounds_h2d._cache), 0)
        self.assertIsNone(session_local._bounds_h2d._slab)
        self.assertEqual(len(session_local._bounds_h2d._pending), 0)



class Cp8MaxChainThresholdTest(unittest.TestCase):
    def _mode(self, cuts, *, world=8, local_world=8, force_mr=False):
        state = SimpleNamespace(handle=1, device="cpu", stream=object(), group=object(),
                                exchange_mode=6, strict_agree=False)
        session = shmem.FlashKdaCpSession(
            state, 0, world, 64, local_world_size=local_world, mr_tree=True, mr_force=force_mr,
        )
        meta = metadata.build_contiguous_metadata(cuts, rank=0, world_size=world)
        return metadata._select_batch_exchange_mode(session, state, meta)

    def test_single_node_cp8_tightens_max_chain_4_to_mr_above_sticky_tail(self):
        # T_local=1024 (>64): max_chain=2,3 stay Flat (2); max_chain=4,5,8 use MR (6).
        L = 1024
        self.assertEqual(self._mode([0, 2 * L, 4 * L, 6 * L, 8 * L]), 2)
        self.assertEqual(self._mode([0, 3 * L, 6 * L, 8 * L]), 2)
        self.assertEqual(self._mode([0, 4 * L, 8 * L]), 6)
        self.assertEqual(self._mode([0, 5 * L, 8 * L]), 6)
        self.assertEqual(self._mode([0, 8 * L]), 6)

        # Boundary at T_local=64 vs T_local=65 for max_chain=4:
        # T_local<=64 stays mode 2 (Wave 55 sticky MR preserves rolling width); T_local>=65 uses mode 6.
        self.assertEqual(self._mode([0, 4 * 64, 8 * 64]), 2)
        self.assertEqual(self._mode([0, 4 * 65, 8 * 65]), 6)

        # Multi-node 2x4 (local_world=4, world=8) keeps original max_chain>4 threshold.
        self.assertEqual(self._mode([0, 4 * L, 8 * L], world=8, local_world=4), 5)
        self.assertEqual(self._mode([0, L, 5 * L, 8 * L], world=8, local_world=4), 2)
        self.assertEqual(self._mode([0, 5 * L, 8 * L], world=8, local_world=4), 6)

if __name__ == "__main__":
    unittest.main()
