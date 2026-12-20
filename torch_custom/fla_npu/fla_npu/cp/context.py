# SPDX-License-Identifier: BSD-3-Clause
"""Host encoders for the SHMEM KCP session and continuous CP batch descriptors."""

from bisect import bisect_left, bisect_right
from collections import OrderedDict, deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from operator import index
import sys


KCP_EXCHANGE_NONE = 0
KCP_EXCHANGE_ALL_GATHER = 1
MAX_I32 = (1 << 31) - 1
MAX_I64 = (1 << 63) - 1
_LOCAL_CU_CACHE_MAX = 64
_PINNED_RING_SLOTS = 16
_PINNED_SLOT_CAP = 64
_MAX_PENDING_PINNED = 64


@dataclass(frozen=True, **({"slots": True} if sys.version_info >= (3, 10) else {}))
class KcpBatchMetadata:
    global_cu_seqlens: tuple[int, ...]
    cu_seqlens: tuple[int, ...]
    rank: int
    pre_num_ranks: int
    post_num_ranks: int
    num_chunks: int
    exchange_mode: int
    span_all_ranks_tolerant: bool
    global_seq_start: int  # Includes a leading continuation, if any.

    @property
    def local_seg_seq_ids(self) -> tuple[int, ...]:
        """Global request IDs in final_state row order, including continuations."""
        return tuple(range(self.global_seq_start, self.global_seq_start + self.num_segments))

    @property
    def local_seg_is_final(self) -> tuple[bool, ...]:
        """Only the last local segment can extend beyond this shard."""
        return tuple(i + 1 < self.num_segments or self.is_last_rank for i in range(self.num_segments))

    @property
    def num_tokens(self):
        return self.cu_seqlens[-1]

    @property
    def num_segments(self):
        return len(self.cu_seqlens) - 1

    @property
    def is_first_rank(self):
        return self.pre_num_ranks == 0

    @property
    def is_last_rank(self):
        return self.post_num_ranks == 0

def global_boundary_offsets(cu_seqlens):
    """Read and validate packed boundaries already available on the host."""
    tolist = getattr(cu_seqlens, "tolist", None)
    try:
        values = tuple(cu_seqlens if tolist is None else tolist())
        if any(isinstance(value, bool) for value in values):
            raise TypeError("boolean offset")
        offsets = tuple(index(value) for value in values)
    except TypeError as exc:
        raise ValueError("cu_seqlens must be one-dimensional and integral") from exc
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] > MAX_I64 or any(
        left >= right for left, right in zip(offsets, offsets[1:])
    ):
        raise ValueError("cu_seqlens must start at 0 and be strictly increasing")
    return offsets


def compute_max_node_span(offsets, local_tokens, local_world):
    """Compute max cross-node document span S = max_doc(floor((b-1)/L_node) - floor(a/L_node) + 1)."""
    if local_tokens <= 0 or local_world <= 0:
        return 1
    node_tokens = local_tokens * local_world
    max_span = 1
    for left, right in zip(offsets, offsets[1:]):
        span = (right - 1) // node_tokens - left // node_tokens + 1
        if span > max_span:
            max_span = span
    return max_span


def build_contiguous_metadata(cu_seqlens, *, rank, world_size, partition_layout="contiguous"):
    """Build local metadata for one continuous part of nonempty packed sequences."""
    if partition_layout != "contiguous":
        raise NotImplementedError("KCP v1 only executes contiguous partitions")
    if not (0 < world_size <= MAX_I32 and 0 <= rank < world_size):
        raise ValueError("invalid CP rank or group")
    offsets = global_boundary_offsets(cu_seqlens)
    local_tokens, remainder = divmod(offsets[-1], world_size)
    if remainder or not 0 < local_tokens <= MAX_I32 - 13:
        raise ValueError("CP requires equal, nonempty slices with INT32 local boundaries")
    start = rank * local_tokens
    stop = start + local_tokens
    first = bisect_right(offsets, start) - 1
    last = bisect_left(offsets, stop) - 1
    local = (0, *(offset - start for offset in offsets[first + 1:last + 1]), local_tokens)
    total_chunks = sum((right - left + 31) // 32 for left, right in zip(local, local[1:]))
    sequence_ends = set(offsets[1:])
    has_remote_dependency = any(boundary * local_tokens not in sequence_ends for boundary in range(1, world_size))
    # The last sequence touching rank 0 must extend into the final rank.
    span_all_ranks_tolerant = offsets[bisect_left(offsets, local_tokens)] > offsets[-1] - local_tokens
    return KcpBatchMetadata(
        offsets, local, rank, rank - offsets[first] // local_tokens,
        (offsets[last + 1] - 1) // local_tokens - rank, total_chunks,
        KCP_EXCHANGE_ALL_GATHER if has_remote_dependency else KCP_EXCHANGE_NONE,
        span_all_ranks_tolerant, first,
    )


@dataclass(frozen=True)
class FlashKdaCpContext:
    """Packed boundaries and dependencies for one CP batch.

    ``local_cu_seqlens`` is a read-only device tensor that may be shared across
    batches via the per-session bounds cache; callers must never mutate it in place.
    """

    session: "FlashKdaCpSession"
    metadata: object
    local_cu_seqlens: object  # Read-only cached device tensor; do not mutate in place.
    pre_num_ranks_by_part: object
    post_num_ranks_by_part: object
    partition_layout: int = 0
    front_num_seqs: int = 0
    exchange_mode: int = 0
    batch_id: int = 0
    _protocol_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def local_seg_seq_ids(self) -> tuple[int, ...]:
        return self.metadata.local_seg_seq_ids

    @property
    def local_seg_is_final(self) -> tuple[bool, ...]:
        return self.metadata.local_seg_is_final

    @property
    def cu_seqlens(self):
        return self.metadata.cu_seqlens


def _context_cpu_boundaries(cu_seqlens, cu_seqlens_cpu):
    import torch

    primary_is_tensor = isinstance(cu_seqlens, torch.Tensor)
    if primary_is_tensor and (cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64)):
        raise ValueError("cu_seqlens must be a one-dimensional INT32 or INT64 tensor")
    on_device = primary_is_tensor and cu_seqlens.device.type != "cpu"
    if cu_seqlens_cpu is None:
        return cu_seqlens.cpu() if on_device else cu_seqlens
    if isinstance(cu_seqlens_cpu, torch.Tensor) and (
        cu_seqlens_cpu.device.type != "cpu" or cu_seqlens_cpu.ndim != 1
        or cu_seqlens_cpu.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens_cpu must be a one-dimensional CPU INT32 or INT64 tensor")
    mirror = global_boundary_offsets(cu_seqlens_cpu)
    if on_device:
        if len(mirror) != cu_seqlens.numel():
            raise ValueError("cu_seqlens_cpu must have the same length as cu_seqlens")
        return mirror
    primary = global_boundary_offsets(cu_seqlens)
    if primary != mirror:
        raise ValueError("cu_seqlens_cpu must match CPU cu_seqlens")
    return primary


def _select_batch_exchange_mode(session, state, metadata):
    """Automatically choose the per-batch exchange mode compatible with the session window."""
    if not metadata.exchange_mode:
        return KCP_EXCHANGE_NONE
    session_mode = state.exchange_mode
    if session_mode not in (2, 5, 6):
        return session_mode
    world = session.world_size
    local_world = getattr(session, "local_world_size", world)
    local_tokens = metadata.num_tokens
    sequence_ends = set(metadata.global_cu_seqlens[1:])
    crosses_node = (
        any(
            (boundary * local_tokens) not in sequence_ends
            for boundary in range(local_world, world, local_world)
        )
        if world > local_world
        else False
    )
    if getattr(session, "_mr_tree", False) and session_mode == 6:
        # P1-06: H < K cannot stripe across K ranks; fall back cleanly to FastScan (mode 2).
        if session.num_heads < local_world:
            return 2
        force_mr = getattr(session, "_mr_force", False)
        # P1-07: On multi-node batches that never cross a node boundary, stay intra-node (mode 5).
        if world > local_world and not crosses_node and not force_mr:
            return 5
        offsets = metadata.global_cu_seqlens
        max_chain = 1
        for left, right in zip(offsets, offsets[1:]):
            r0 = left // local_tokens
            r1 = (right - 1) // local_tokens
            if (r1 - r0 + 1) > max_chain:
                max_chain = r1 - r0 + 1
        # Calibrated on Ascend 950DT single-node CP8 (H=64, T_local=1024..16384):
        # max_chain==4 beats Flat on 9/10 steady (+141.8 us med) and 10/10 mixed
        # (+196.3 us med) with zero regression. Keep T_local<=64 short tails on
        # mode 2 so Wave 55 sticky MR preserves active rolling width (0 switches).
        mr_chain_thresh = 3 if (world == 8 and local_world == 8 and local_tokens > 64) else 4
        if (world == 4 and max_chain == 4) or (force_mr and world >= 4) or (
                (world >= 8 or local_world < world) and (max_chain > mr_chain_thresh or force_mr)):
            return 6
        return 2
    if world <= local_world:
        return 2
    return 6 if crosses_node else 5



def _fill_int32_host(buf, values, torch_mod):
    try:
        buf.numpy()[:] = values
        return
    except (AttributeError, ImportError, RuntimeError, TypeError):
        pass
    buf.copy_(torch_mod.tensor(values, dtype=torch_mod.int32))


class _BoundsH2DPool:
    """Per-session bounded cache + event-guarded pinned async H2D staging pool."""

    __slots__ = ("_cache", "_slab", "_events", "_cursor", "_pending")

    def __init__(self):
        self._cache = OrderedDict()
        self._slab = None
        self._events = [None] * _PINNED_RING_SLOTS
        self._cursor = 0
        self._pending = deque()

    def clear(self):
        self._cache.clear()
        self._pending.clear()
        self._events = [None] * _PINNED_RING_SLOTS
        self._slab = None
        self._cursor = 0

    def _drain_pending(self):
        while self._pending and self._pending[0][0].query():
            self._pending.popleft()

    def lookup(self, cu_seqlens, device, torch_mod):
        cached = self._cache.get(cu_seqlens)
        if cached is None:
            return None
        target = torch_mod.device(device)
        if getattr(cached, "device", None) != target:
            self._cache.pop(cu_seqlens, None)
            return None
        self._cache.move_to_end(cu_seqlens)
        return cached

    def transfer(self, cu_seqlens, device, stream, torch_mod):
        cached = self.lookup(cu_seqlens, device, torch_mod)
        if cached is not None:
            return cached, False
        dev_type = getattr(device, "type", str(device).split(":", 1)[0])
        npu_mod = getattr(torch_mod, "npu", None)
        event_cls = getattr(npu_mod, "Event", None)
        infer_mode = getattr(torch_mod, "inference_mode", None)
        ctx_mgr = infer_mode(False) if callable(infer_mode) else nullcontext()

        with ctx_mgr:
            if dev_type == "cpu" or event_cls is None:
                return torch_mod.tensor(cu_seqlens, dtype=torch_mod.int32, device=device), True

            self._drain_pending()
            n = len(cu_seqlens)
            if n <= _PINNED_SLOT_CAP:
                if self._slab is None:
                    self._slab = torch_mod.empty(
                        (_PINNED_RING_SLOTS, _PINNED_SLOT_CAP), dtype=torch_mod.int32, pin_memory=True,
                    )
                for offset in range(_PINNED_RING_SLOTS):
                    idx = (self._cursor + offset) % _PINNED_RING_SLOTS
                    ev = self._events[idx]
                    if ev is None or ev.query():
                        host_view = self._slab[idx, :n]
                        _fill_int32_host(host_view, cu_seqlens, torch_mod)
                        local = torch_mod.empty(n, dtype=torch_mod.int32, device=device)
                        local.copy_(host_view, non_blocking=True)
                        if ev is None:
                            ev = event_cls()
                            ev.record(stream)
                            self._events[idx] = ev
                        else:
                            ev.record(stream)
                        self._cursor = (idx + 1) % _PINNED_RING_SLOTS
                        return local, True

            # Oversized bounds (n > _PINNED_SLOT_CAP) or all ring slots still in-flight:
            # keep the pinned source tensor alive in _pending until its stream Event completes.
            pinned = torch_mod.tensor(cu_seqlens, dtype=torch_mod.int32, pin_memory=True)
            local = torch_mod.empty(n, dtype=torch_mod.int32, device=device)
            local.copy_(pinned, non_blocking=True)
            ev = event_cls()
            ev.record(stream)
            self._pending.append((ev, pinned))
            while len(self._pending) > _MAX_PENDING_PINNED:
                old_ev, old_pinned = self._pending.popleft()
                old_ev.synchronize()
                del old_pinned
            return local, True

    def commit(self, cu_seqlens, tensor):
        self._cache[cu_seqlens] = tensor
        self._cache.move_to_end(cu_seqlens)
        while len(self._cache) > _LOCAL_CU_CACHE_MAX:
            self._cache.popitem(last=False)


def _get_bounds_pool(session):
    pool = getattr(session, "_bounds_h2d", None)
    if pool is None:
        pool = _BoundsH2DPool()
        session._bounds_h2d = pool
    return pool


def _build_context(session, cu_seqlens, partition_layout, *, cu_seqlens_cpu=None, tokens_per_rank=None):
    """Bind this batch without rebuilding the communication window."""
    import torch

    from .session import _require_eager

    state = session._shmem
    if state.handle is None:
        pool = getattr(session, "_bounds_h2d", None)
        if pool is not None:
            pool.clear()
        raise RuntimeError("FlashKdaCpSession is closed")
    metadata = local = pre = post = error = None
    pool = None
    local_is_new = False
    try:
        _require_eager(torch.npu)
        if cu_seqlens is None:
            length = session.max_tokens_per_rank if tokens_per_rank is None else tokens_per_rank
            if type(length) is not int or length <= 0 or cu_seqlens_cpu is not None:
                raise ValueError("dense context needs positive tokens_per_rank and no packed mirror")
            boundaries = (0, length * session.world_size)
        else:
            if tokens_per_rank is not None:
                raise ValueError("tokens_per_rank applies only to dense contexts")
            boundaries = _context_cpu_boundaries(cu_seqlens, cu_seqlens_cpu)
        metadata = build_contiguous_metadata(
            boundaries, rank=session.rank, world_size=session.world_size, partition_layout=partition_layout,
        )
        if torch.npu.current_stream(state.device) != state.stream:
            raise ValueError("KCP batch metadata must be created on the context's stream")
        pool = _get_bounds_pool(session)
        local, local_is_new = pool.transfer(metadata.cu_seqlens, state.device, state.stream, torch)
        pre = torch.tensor((metadata.pre_num_ranks,), dtype=torch.int64, device="cpu")
        post = torch.tensor((metadata.post_num_ranks,), dtype=torch.int64, device="cpu")
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        if not state.strict_agree:
            raise
        error = exc if isinstance(exc, NotImplementedError) else str(exc)
    if state.strict_agree:
        from .session import _agree

        _agree(state.group, metadata.global_cu_seqlens if metadata is not None else None, error)
    if local_is_new and pool is not None and metadata is not None and local is not None:
        pool.commit(metadata.cu_seqlens, local)
    session._batch_id += 1
    batch_exchange_mode = _select_batch_exchange_mode(session, state, metadata)
    return FlashKdaCpContext(
        session, metadata, local_cu_seqlens=local, pre_num_ranks_by_part=pre,
        post_num_ranks_by_part=post, exchange_mode=batch_exchange_mode,
        batch_id=session._batch_id,
    )


def build_flash_kda_cp_context(cu_seqlens, *, session, partition_layout="contiguous",
                               cu_seqlens_cpu=None, tokens_per_rank=None):
    """Bind host boundaries or a device tensor with an optional CPU mirror.

    For one dense sequence pass None and tokens_per_rank. Omitting the length
    selects a full session.max_tokens_per_rank shard when configured.
    Ranks must supply identical global boundaries. Only strict sessions
    compare them collectively and report validation errors across ranks.
    """
    from .session import FlashKdaCpSession

    if not isinstance(session, FlashKdaCpSession):
        raise TypeError("session must come from create_flash_kda_cp_session")
    return _build_context(session, cu_seqlens, partition_layout, cu_seqlens_cpu=cu_seqlens_cpu,
                          tokens_per_rank=tokens_per_rank)
