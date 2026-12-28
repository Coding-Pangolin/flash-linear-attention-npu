"""SHMEM Host C ABI and collective lifetime of a KDA CP session."""

from __future__ import annotations

from contextlib import nullcontext
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import threading
from weakref import WeakKeyDictionary

KCP_FORWARD_MODES = {
    "ptp_scan_em": 2,
    "intra_direct_relay": 5,
    "hierarchical_scan": 6,
}
KCP_LOG_SLOT_MODES = (2, 5, 6)
_MAX_FORWARD_WORKERS = 64
# Wire v1, in lockstep with forward_plan.h. Algorithm zero is reserved for
# legacy native callers. Never renegotiate after submission.
_BASIC, _FAST, _STREAM, _HIER, _HIER_WAVE, _NORMAL, _RANGE, _TWO_WAVE = range(1, 9)
PROTOCOL_WORDS = 27
_STICKY_MR_TOKENS = 64
_WIRE_SWITCH_RESET = 1 << 7
MAX_I32 = (1 << 31) - 1

_FULL_MR_MB = 5120
_SAVED_MR_AUTO_MB = 2560
_AUTO_CACHE_MB = 5120

_V2_PAIR_BYTES = 72192
_V2_WORKER_SCRATCH_BYTES = 920 << 10
_V2_RANK0_RING_PAIRS = 16
_V2_RANK0_RING_TAIL_SCRATCH_BYTES = 728 << 10
_V2_RANK0_RING_LIGHT_SCRATCH_BYTES = 136 << 10


class Config(C.Structure):
    _fields_ = [
        ("device", C.c_int32),
        ("rank", C.c_uint32),
        ("world", C.c_uint32),
        ("heads", C.c_uint32),
        ("transport", C.c_uint32),
        ("exchange_mode", C.c_uint32),
        ("stream", C.c_size_t),
    ]


class ForwardPlan(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in (
        "arch", "layout_version", "default_exchange_mode", "supported_exchange_mask",
        "supported_transport_mask", "supports_training_caches", "descriptor_words", "alignment_bytes",
    )] + [("window_bytes", C.c_uint64), ("heap_bytes", C.c_uint64)]


class HostLibrary:
    def __init__(self, path):
        self._library = C.CDLL(str(path))
        byte_ptr = C.POINTER(C.c_uint8)
        words_ptr = C.POINTER(C.c_int64)
        config_ptr = C.POINTER(Config)
        self._version = self._bind("abi_version", C.c_uint32)
        if self._version() != 6:
            raise RuntimeError(f"incompatible KCP Host ABI in {path}")
        self._error = self._bind("last_error", C.c_char_p)
        self._plan = self._bind("plan_forward", C.c_int, config_ptr, C.POINTER(ForwardPlan))
        self._uid_size = self._bind("uid_size", C.c_size_t)
        self._uid = self._bind("get_uid", C.c_int, byte_ptr, C.c_size_t)
        self._preflight = self._bind("preflight", C.c_int, config_ptr, words_ptr)
        self._create = self._bind("create", C.c_int, config_ptr, words_ptr, byte_ptr, C.c_size_t, words_ptr)
        self._stats = self._bind("stats", C.c_int, C.c_int64, C.POINTER(C.c_uint64))
        self._seal = self._bind("seal", C.c_int, C.c_int64)
        self._drain = self._bind("drain", C.c_int, C.c_int64, C.POINTER(C.c_int))
        self._poison = self._bind("poison", None, C.c_int64)
        self._destroy = self._bind("destroy", C.c_int, C.c_int64)
        self._read_context = self._bind("read_context", C.c_int, C.c_int64, words_ptr, C.c_size_t)

    def _bind(self, name, result, *args):
        call = getattr(self._library, "kcp_host_" + name)
        call.restype = result
        call.argtypes = args
        return call

    def _check(self, status):
        if status:
            detail = self._error().decode("utf-8", "replace")
            raise RuntimeError(f"KCP Host: {detail or status}")

    def preflight(self, config, peers):
        self._check(self._preflight(C.byref(config), peers))

    def plan_forward(self, config):
        plan = ForwardPlan()
        status = self._plan(C.byref(config), C.byref(plan))
        if status and plan.arch == 2201:
            raise NotImplementedError("A3 forward OPP backend not installed")
        self._check(status)
        return plan

    def uid(self):
        data = (C.c_uint8 * self._uid_size())()
        self._check(self._uid(data, len(data)))
        return bytes(data)

    def create(self, config, peers, uid):
        if not isinstance(uid, bytes) or len(uid) != self._uid_size():
            raise ValueError("invalid KCP SHMEM UID")
        data = (C.c_uint8 * len(uid)).from_buffer_copy(uid)
        handle = C.c_int64()
        self._check(self._create(C.byref(config), peers, data, len(data), C.byref(handle)))
        return handle.value

    def stats(self, handle):
        values = (C.c_uint64 * 4)()
        self._check(self._stats(handle, values))
        return tuple(values)

    def seal(self, handle):
        self._check(self._seal(handle))

    def drain(self, handle):
        completion = C.c_int()
        self._check(self._drain(handle, C.byref(completion)))
        return completion.value

    def poison(self, handle):
        self._poison(handle)

    def destroy(self, handle):
        self._check(self._destroy(handle))

    def read_context(self, handle, world):
        words = (C.c_int64 * (world + 5))()
        self._check(self._read_context(handle, words, len(words)))
        return tuple(words)


@lru_cache(maxsize=None)
def _load(path):
    return HostLibrary(path)


def host_library(*, optional=False):
    try:
        from ..ops.ascendc import _stable

        launcher = _stable._lib_path()
    except (ImportError, RuntimeError):
        if optional:  # Source-only CPU planning without a Stable launcher.
            return None
        raise
    # Follow the effective launcher, including external installations. ABI errors must propagate.
    path = Path(launcher).resolve().with_name("libkcp_shmem_forward_host.so")
    return None if optional and not path.is_file() else _load(path)


def peer_array(ranks):
    return (C.c_int64 * len(ranks))(*ranks)


_companion_groups = WeakKeyDictionary()


def _control_group(cp_group, control_group=None):
    import torch.distributed as dist

    members = dist.get_process_group_ranks(cp_group)
    if control_group is not None:
        if (dist.get_backend(control_group) != "gloo" or
                dist.get_process_group_ranks(control_group) != members):
            raise ValueError("control_group must be Gloo with identical CP members in CP rank order")
        return control_group
    for group in (cp_group, dist.group.WORLD):
        if dist.get_backend(group) == "gloo" and dist.get_process_group_ranks(group) == members:
            return group
    if members != sorted(members):
        raise ValueError("KDA CP needs a pre-created Gloo group in CP rank order")
    if cp_group not in _companion_groups:
        _companion_groups[cp_group] = dist.new_group(
            ranks=members, backend="gloo", use_local_synchronization=True,
        )
    return _companion_groups[cp_group]


def _kcp_forward_libraries():
    from pathlib import Path
    from ..ops.ascendc import _stable
    from .._op_abi import elf_exported_symbols

    context = _stable._layer_context()
    paths = (context["libraries"] if context else
             os.environ.get("FLA_NPU_OP_API_LIBS", "").split(os.pathsep))
    libraries = {}
    for path in dict.fromkeys(paths):
        if path:
            for symbol in elf_exported_symbols(Path(path), prefixes=(b"aclnn", b"flaKcpForward")):
                libraries.setdefault(symbol, path)
    return libraries


def _check_kcp_forward_abi(libraries=None):
    if libraries is None:
        libraries = _kcp_forward_libraries()
    marker = "flaKcpForwardInitialStateAbi"
    required = ("aclnnFlashKdaCpFwdGetWorkspaceSize", "aclnnFlashKdaCpFwd", marker, "flaKcpForward24KeyAbi")
    missing = set(required) - libraries.keys()
    if missing:
        raise RuntimeError("install a matching KCP forward OPP. Missing: " + ", ".join(sorted(missing)))
    if len({libraries[name] for name in required}) != 1:
        raise RuntimeError("KCP forward requires its workspace query, launch and ABI marker in the same OPP")
    return ("flaKcpForward24KeyAbi",)


def _probe_kcp_forward_caps(libraries):
    from pathlib import Path

    marker = "flaKcpForwardInitialStateAbi"
    wave = "flaKcpForwardWave35BAbi"
    saved_mr = "flaKcpForwardSavedMrA2"
    saved_mr_level = 2 if marker in libraries and libraries.get(saved_mr) == libraries[marker] else 0
    if marker not in libraries or libraries.get(wave) != libraries[marker]:
        raise RuntimeError("KCP requires Wave 35-B and initial-state support")
    vendor_root = Path(libraries[wave]).resolve().parents[2]
    opmasters = sorted(vendor_root.glob("op_impl/ai_core/tbe/op_tiling/lib/linux/*/libcust_opmaster_rt2.0.so"))
    if not opmasters:
        raise RuntimeError("KCP forward could not locate libcust_opmaster_rt2.0.so in OPP")
    probe = getattr(C.CDLL(str(opmasters[0])), "flaKcpForward24KeyLimits")
    probe.argtypes = (C.POINTER(C.c_uint32), C.POINTER(C.c_uint64), C.POINTER(C.c_uint64))
    probe.restype = C.c_int
    cores, reserve, l2 = C.c_uint32(), C.c_uint64(), C.c_uint64()
    supported = probe(C.byref(cores), C.byref(reserve), C.byref(l2))
    if supported < 0 or not cores.value:
        raise RuntimeError("KCP forward could not query Ascend platform limits")
    return (bool(supported), cores.value, max(reserve.value, 16 << 20), l2.value), saved_mr_level


def _build_fingerprint(npu, device, abi):
    properties = getattr(npu, "get_device_properties", None)
    props = properties(device.index) if properties else None
    cores = getattr(props, "cube_core_num", None) or getattr(props, "ai_core_num", None)
    name = getattr(props, "name", None)
    if not name and hasattr(npu, "get_device_name"):
        name = npu.get_device_name(device.index)
    # Mixed control protocols must fail the existing preflight on every rank.
    return abi, name, cores, getattr(props, "vector_core_num", None), "window-v6-decoupled"


def _agree(group, signature, error=None):
    import torch
    import torch.distributed as dist

    reports = [None] * dist.get_world_size(group)
    with torch.inference_mode(False):
        dist.all_gather_object(reports, (signature, error), group=group)
    errors = [f"rank {i}: {failure}" for i, (_, failure) in enumerate(reports) if failure is not None]
    if any(value != reports[0][0] for value, _ in reports):
        errors.append("CP ranks disagree on plan metadata, forward options or build fingerprint")
    if errors:
        exception = NotImplementedError if any(isinstance(failure, NotImplementedError) for _, failure in reports) else ValueError
        raise exception("Flash KDA CP preflight failed: " + "; ".join(errors))


def _require_eager(npu):
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    if is_capturing is not None and is_capturing():
        raise NotImplementedError("flash_kda_cp does not support NPU graph capture")


def _prepare_bytes(chunks):
    return chunks * 35328 + (chunks // 2) * 2048


def _v2_cache_head_stride_pairs(total_pairs):
    return total_pairs + 17 if total_pairs >= 16 and (total_pairs & 7) == 0 else total_pairs


def _v2_cache_3zone_workspace_bytes(cache_heads, chunks, workers):
    total_pairs = (chunks + 1) // 2
    max_pairs = _v2_cache_head_stride_pairs(total_pairs)
    return cache_heads * max_pairs * _V2_PAIR_BYTES + workers * _V2_WORKER_SCRATCH_BYTES


def _v2_rank0_ring_workspace_bytes(heads, workers):
    ring_cache = workers * (2 * _V2_RANK0_RING_PAIRS) * _V2_PAIR_BYTES
    has_tail_heads = workers != 0 and (heads % workers) != 0
    scratch = workers * (_V2_RANK0_RING_TAIL_SCRATCH_BYTES if has_tail_heads else _V2_RANK0_RING_LIGHT_SCRATCH_BYTES)
    return ring_cache + scratch


def _cache_capacity(tokens, workers, reserve_bytes, max_total_ws_mb, guarded, *,
                    mr_heads=0, saved_state_mr=False):
    per_head = _prepare_bytes((tokens + 31) // 32)
    fixed = reserve_bytes + workers * (448 + (32 if guarded else 0)) * 1024
    if not per_head:
        return 0
    # None is auto. Explicit max_cache_mb is honored directly without silent clamping.
    if max_total_ws_mb is None:
        auto_mb = _SAVED_MR_AUTO_MB if saved_state_mr else _AUTO_CACHE_MB
        full_mb = _SAVED_MR_AUTO_MB if saved_state_mr else _FULL_MR_MB
        fit = max(0, (auto_mb << 20) - fixed) // per_head
        if mr_heads and fixed + mr_heads * per_head > full_mb << 20:
            return min(workers, fit)
        return fit
    return max(0, (max_total_ws_mb << 20) - fixed) // per_head


def _stream_plan(tokens, heads, workers, world, l2, saved_chunks):
    chunks = (tokens + 31) // 32
    size = _prepare_bytes(chunks)
    budget = l2 * 64 // 100 if l2 else 72 << 20
    half = (not saved_chunks and heads // workers == 1 and workers % 2 == 0 and
            chunks >= 16 and workers // 2 * size <= budget)
    total = heads / workers
    first = 0.5 if half else 1 / (workers // heads) if heads < workers else 1.0
    stream = (2.2 * (1.0 if half else first) + (1.25 if half and world >= 4 else 0.0) +
              (world - 1) * (1.14 * first + 0.03) + max(0.0, total - first))
    doubling = (3.2 * total + (world - 1).bit_length() * (0.35 * total + 0.05) +
                (1.55 * total if world > 2 else 0.0))
    return stream <= doubling, half and stream <= doubling


def _mr_slots(world, heads, k):
    if k not in (2, 4, 8) or world % k or heads < k:
        return -1
    nodes, stripe = world // k, (heads + k - 1) // k
    signals = (world - 1).bit_length()
    slots = min(8, signals, signals * heads // stripe - (2 * k - 1))
    if (k + 1) * stripe > 2 * heads or (nodes > 2 and 2 * stripe > heads):
        return -1
    return slots if (nodes - 1).bit_length() <= slots else -1


def _mr_stage_b_slots(nodes, radix4):
    radix = 4 if radix4 and nodes >= 4 else 2
    slots, remaining = 0, nodes - 1
    while remaining:
        slots += min(radix - 1, remaining)
        remaining //= radix
    return slots


def _fits_two_wave(heads, workers, k, slots, signals):
    if not k or not workers or heads < 2 * workers or heads % 2 or heads // 2 < k or slots > 8:
        return False
    stripe = (heads // 2 + k - 1) // k
    return (4 * signals >= 2 * (k - 1 + slots)
            and 2 * (2 * k - 1 + slots) * stripe <= signals * heads
            and (k + 1) * stripe <= 2 * heads)


def _compute_mr_batch_heads(tokens, heads, k_local, *, workers, reserve_bytes=16 * 1024 * 1024,
                            max_total_ws_mb=None, guarded=False, saved_state_mr=False):
    """Choose a collective MR width, including fixed scratch in both limits."""
    fit_heads = _cache_capacity(tokens, workers, reserve_bytes, max_total_ws_mb, guarded,
                                mr_heads=heads, saved_state_mr=saved_state_mr)
    if fit_heads >= heads:
        return heads
    align = workers
    half_align = max(k_local, workers // 2)
    if max_total_ws_mb is None and fit_heads == workers:
        bh = (workers // k_local) * k_local
    elif align > 0 and fit_heads >= align:
        bh = (fit_heads // align) * align
    elif fit_heads >= half_align:
        bh = half_align
    else:
        bh = (fit_heads // k_local) * k_local
    if bh < k_local:
        return 0
    num_batches = (heads + bh - 1) // bh
    if num_batches > 16 or (heads // num_batches) < k_local:
        return 0
    return bh


def _workspace_peak(tokens, heads, world, k, mode, mr, limit, training, full, intermediate, guarded, cores, reserve):
    # For fixed workers and width, storage increases up to each cache-fit boundary.
    # Invert PrepareBytesPerHead in chunk pairs (including odd last chunk) and include
    # Clean-Sheet V2 3-Zone (+17 stride / 920 KiB scratch) and V2Rank0Ring peaks.
    saved = full or intermediate
    hierarchical = (world > k if mode != 6 or not mr else
                    heads >= k and (world == 4 or (world > 4 and (world >= 8 or world > k))))
    mr = mode == 6 and mr and hierarchical and _mr_slots(world, heads, k) >= 0
    hier = hierarchical and not mr and world > k and k >= 2 and not (k & (k - 1))
    repair = guarded or saved or (hier and not ((world // k) & (world // k - 1)))
    # Parity with KcpShmem::IsSavedStateMrPolicy + ResolveCacheBudget (op_kernel/v2_routing_policy.h).
    saved_state_mr = mr and saved
    auto_mb = _SAVED_MR_AUTO_MB if saved_state_mr else _AUTO_CACHE_MB
    full_mb = _SAVED_MR_AUTO_MB if saved_state_mr else _FULL_MR_MB
    ceiling = (auto_mb if limit is None else limit) << 20
    chunks = (tokens + 31) // 32
    v2_common = (not saved) and (not hier)
    # SubWave adds a split every four chunks, up to _MAX_FORWARD_WORKERS workers. Scan cache
    # boundaries separately in each interval, including its last chunk.
    worker_limit = min(_MAX_FORWARD_WORKERS, cores)
    splits = 1
    if not full:
        splits = max(1, min(cores // heads, chunks // 4, (worker_limit + heads - 1) // heads))
    peak = 0
    for sub in range(1, splits + 1):
        start = 1 if sub == 1 else 4 * sub
        end = chunks if sub == splits else 4 * (sub + 1) - 1
        workers = min(worker_limit, sub * heads)
        scratch = workers * (32 << 10) if repair else 0
        fixed = reserve + scratch + workers * (448 << 10)
        if fixed > ceiling:
            raise ValueError("workspace budget below system and worker scratch reserve")
        peak = max(peak, reserve + scratch + workers * (256 << 10))
        v2_fixed = reserve + scratch + workers * _V2_WORKER_SCRATCH_BYTES
        r0_ws = reserve + scratch + _v2_rank0_ring_workspace_bytes(heads, workers)

        candidates = {end}
        widths = range(1, heads + 1) if mr else (heads, workers, 2 * workers)
        limits = [(ceiling, width) for width in widths]
        if mr and limit is None:
            limits.append((full_mb << 20, heads))
        for budget, width in limits:
            pairs, tail = divmod(max(0, budget - fixed) // width, _prepare_bytes(2))
            n = min(end, pairs * 2 + int(tail >= _prepare_bytes(1)))
            if n >= start:
                candidates.add(n)
            if v2_common and heads * 2 > workers and ceiling >= v2_fixed:
                max_stride = (ceiling - v2_fixed) // (width * _V2_PAIR_BYTES)
                p_plain = min((end + 1) // 2, max_stride)
                if p_plain >= 16 and (p_plain & 7) == 0:
                    p_plain -= 1
                if p_plain >= 1:
                    n_plain = min(end, p_plain * 2)
                    if n_plain >= start:
                        candidates.add(n_plain)
                if max_stride >= 33:
                    p_m8 = (max_stride - 17) & ~7
                    if p_m8 >= 16:
                        n_m8 = min(end, p_m8 * 2)
                        if n_m8 >= start:
                            candidates.add(n_m8)

        for n in list(candidates):
            p_m8 = ((n + 1) // 2) & ~7
            if p_m8 >= 16:
                for cand_n in (p_m8 * 2, p_m8 * 2 - 1, (p_m8 - 1) * 2):
                    if start <= cand_n <= n:
                        candidates.add(cand_n)

        for n in candidates:
            size = _prepare_bytes(n)
            stream = False
            if mr:
                batch = _compute_mr_batch_heads(n * 32, heads, k, workers=workers, reserve_bytes=reserve,
                                                max_total_ws_mb=limit, guarded=repair,
                                                saved_state_mr=saved_state_mr)
            else:
                fit = (ceiling - fixed) // size
                waves = (heads + workers - 1) // workers
                cp2_v2_fast = (
                    world == 2 and not saved and not guarded and fit >= heads
                    and heads * 2 > workers and heads % workers == 0
                )
                stream = (not hierarchical and not cp2_v2_fast and world <= 4 and fit >= min(heads, workers)
                          and (fit >= heads or waves <= 4 * (world - 1).bit_length())
                          and _stream_plan(n * 32, heads, workers, world, 0, saved)[0])
                wave = hier and world == 2 * k and heads <= 4 * workers and not (training or saved)
                batch = (heads if fit >= heads else 2 * workers if (stream or wave) and fit >= 2 * workers
                         else workers if stream and fit >= workers else 0)
                if saved and not training and (not stream or heads % workers):
                    batch = 0
            if batch and fixed + batch * size <= ceiling:
                peak = max(peak, fixed + batch * size)
            if v2_common:
                if batch and heads * 2 > workers:
                    v2_ws = reserve + scratch + _v2_cache_3zone_workspace_bytes(batch, n, workers)
                    if v2_ws <= ceiling:
                        peak = max(peak, v2_ws)
                r0_wave_heads = batch if (mr and 0 < batch < heads) else heads
                r0_eligible = (
                    not stream and (mr or heads % workers == 0)
                    and r0_wave_heads > 0 and r0_wave_heads * 2 > workers
                    and r0_wave_heads % workers == 0
                )
                if r0_eligible and r0_ws <= ceiling:
                    peak = max(peak, r0_ws)
    return peak


def estimate_flash_kda_cp_memory_bytes(*, world_size, num_heads, max_tokens_per_rank=None,
                                      local_world_size=None, exchange_mode=None, multiroot=None,
                                      max_cache_mb=None, enable_training=False, disable_recompute=False,
                                      return_intermediate_states=False, safe_gate=True, aic_cores=32,
                                      mix_reserve_bytes=16 << 20):
    """Per-rank forward memory for a spanning batch (layout-agnostic). No stream or SHMEM initialization.

    The peak covers token lengths through the cap. Growth models doubling from
    half the cap. safe_gate=True assumes fused gate, Q/K normalization and beta.
    """
    w, h = world_size, num_heads
    if type(w) is not int or not 2 <= w <= MAX_I32:
        raise ValueError("world_size must be an integer in [2, INT32_MAX]")
    k = (8 if w % 8 == 0 else w) if local_world_size is None else local_world_size
    t = MAX_I32 - 13 if max_tokens_per_rank is None else max_tokens_per_rank
    name = "hierarchical_scan" if exchange_mode is None else exchange_mode
    if type(name) is not str or name not in KCP_FORWARD_MODES:
        raise ValueError("unsupported exchange_mode")
    mode = KCP_FORWARD_MODES[name]
    mr = mode == 6 if multiroot is None else multiroot
    if (any(type(x) is not int for x in (h, k, t, aic_cores, mix_reserve_bytes)) or
            not 1 <= h <= 128 or k < 1 or w % k or not 1 <= t <= MAX_I32 - 13 or
            aic_cores < 1 or mix_reserve_bytes < 0 or
            (max_cache_mb is not None and (type(max_cache_mb) is not int or not 64 <= max_cache_mb <= 8192)) or
            any(type(x) is not bool for x in (mr, enable_training, disable_recompute, return_intermediate_states, safe_gate))
            or (disable_recompute and not enable_training)):
        raise ValueError("invalid forward memory configuration")
    host = host_library(optional=True)
    if host is not None:
        plan = host.plan_forward(Config(0, 0, w, h, 0, mode, 0))
        if plan.arch != 3510:
            raise NotImplementedError(f"unsupported forward memory backend {plan.arch}")
        window, heap = plan.window_bytes, plan.heap_bytes
    else:
        signals = (w - 1).bit_length()
        barrier_rounds = signals
        after_completed = ((signals + 1) * h * 131072 + h * 65536 + 49152
                           + (5 * signals + 5) * 32)
        barrier_a = (after_completed + 63) & ~63
        window = barrier_a + (2 * barrier_rounds + 1) * 64
        heap = ((window - 1) // (2 << 20) + 2) * (2 << 20)
    args = (h, w, k, mode, mr, max_cache_mb, enable_training, disable_recompute, return_intermediate_states,
            not safe_gate, aic_cores, max(16 << 20, mix_reserve_bytes))
    steady = _workspace_peak(t, *args)
    # A plateau reuses the same block. Find the last smaller capacity in the doubling history.
    old = steady
    while t > 1 and old == steady and steady:
        t //= 2
        old = _workspace_peak(t, *args)
    growth = steady + old if old < steady else steady
    return dict(arch=3510, exchange_mode=name, multiroot=mr, shmem_window_bytes=window,
                shmem_heap_bytes=heap, workspace_bytes_est=steady, workspace_growth_peak_bytes=growth,
                total_steady_bytes=heap + steady, total_growth_peak_bytes=heap + growth)


def _reports(group, value):
    import torch.distributed as dist

    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, value, group=group)
    return reports


def _mr_same_physical_stride(prev_key, curr_key):
    """Return True iff every rank has identical MR payload entryStride across prev_key -> curr_key."""
    p_alg, p_k, p_h, p_rw = prev_key[1], prev_key[2], prev_key[3], prev_key[5]
    c_alg, c_k, c_h, c_rw = curr_key[1], curr_key[2], curr_key[3], curr_key[5]
    if p_k != c_k or p_k <= 0 or p_h <= 0 or c_h <= 0:
        return False
    if p_alg == _NORMAL and c_alg == _NORMAL:
        return p_h == c_h
    p_bh = p_rw if (p_alg == _RANGE and 0 < p_rw < p_h) else p_h
    c_bh = c_rw if (c_alg == _RANGE and 0 < c_rw < c_h) else c_h
    if p_alg == _RANGE and c_alg == _RANGE:
        return ((p_bh + p_k - 1) // p_k) == ((c_bh + c_k - 1) // c_k)
    norm_h = p_h if p_alg == _NORMAL else c_h
    rng_bh = c_bh if c_alg == _RANGE else p_bh
    return (norm_h % p_k == 0) and (norm_h // p_k == (rng_bh + p_k - 1) // p_k)


def _needs_window_switch_reset(prev_key, curr_key, world):
    """Return True iff prev_key -> curr_key requires in-stream B2 barrier+reset.

    window_reset_key = (
        base_mode, algorithm, k_local, actual_heads, mr_r4,
        range_width, mr_max_node_span, dual_bridge,
        ready_waves, relay, half, r0_pipeline,
    )
    """
    if prev_key is None or curr_key[0] == 0 or prev_key == curr_key:
        return False
    # A-Lite causal elision (0 us): MR Normal/Range transitions whose per-rank
    # physical payload entryStride, Stage B topology (K, mr_r4, dual_bridge),
    # and effective node span are WAR-compatible (curr_span <= prev_span).
    if (prev_key[0] == 6 and curr_key[0] == 6
            and prev_key[1] in (_NORMAL, _RANGE) and curr_key[1] in (_NORMAL, _RANGE)
            and prev_key[2] == curr_key[2]
            and prev_key[4] == curr_key[4]
            and prev_key[7] == curr_key[7]  # MR entryStride/layout guard (see _mr_same_physical_stride for key[8:])
            and _mr_same_physical_stride(prev_key, curr_key)):
        num_nodes = world // curr_key[2]
        prev_span = prev_key[6] or num_nodes
        curr_span = curr_key[6] or num_nodes
        if curr_span <= prev_span:
            return False
    return True


def _collective(group, devices, phase, operation):
    value = None
    try:
        value = operation()
        error = None
    except Exception as exc:
        error = str(exc)
    try:
        errors = _reports(group, error)
    except RuntimeError as exc:
        message = f"KCP SHMEM {phase} failed while exchanging rank status"
        if error is not None:
            message += f". Local operation failed with {error}"
        raise RuntimeError(message) from exc
    failed = [f"rank {rank} device {devices[rank]}: {reason}"
              for rank, reason in enumerate(errors) if reason is not None]
    if failed:
        raise RuntimeError(f"KCP SHMEM {phase} failed: " + "; ".join(failed))
    return value


# Stable deliberately has no torch_npu C++ ABI dependency. Keep this callback
# alive for the lifetime of the module and invoke it only on inline fallback.
@C.CFUNCTYPE(C.c_int64, C.c_int32)
def _barrier_stream(device_index):
    try:
        from ..ops.ascendc import _stable
        accessor = _stable._barrier_stream_fn()
        if accessor is not None:
            return int(accessor(device_index))
        import torch
        return int(torch.npu.current_stream(device_index).npu_stream)
    except BaseException:
        return -1  # ctypes callbacks cannot propagate exceptions across the ABI.


def _register_barrier_stream():
    from ..ops.ascendc import _stable
    library = _stable._launcher_lib()
    if library is None:
        raise RuntimeError("cannot load KCP Stable launcher")
    register = library.fla_npu_stable_set_kcp_barrier_stream
    register.argtypes = (type(_barrier_stream),)
    register.restype = None
    register(_barrier_stream)


class _ShmemState:
    def __init__(self, handle, stream, device, group, devices, *, exchange_mode, host, supports_training_caches,
                 platform_limits=(True, 32, 16 << 20), strict_agree=False, saved_mr_level=0):
        self.handle = handle
        self.stream = stream
        self.stream_ptr = int(stream.npu_stream)
        # Resolve the accessor once. Only the creation pointer is session state.
        from ..ops.ascendc import _stable
        self._nowait = _stable._nowait_stream_fn() if _stable._nowait_allowed() else None
        self.device = device
        self.group = group
        self.devices = devices
        self.exchange_mode = exchange_mode
        self.host = host
        self.supports_training_caches = supports_training_caches
        self.wave35b_supported, self.aic_cores, self.mix_reserve = platform_limits[:3]
        self.l2_bytes = platform_limits[3] if len(platform_limits) > 3 else 0
        self.reuse_zero_tail = platform_limits[4] if len(platform_limits) > 4 else True
        self.force_fast = platform_limits[5] if len(platform_limits) > 5 else False
        self.strict_agree = strict_agree
        self.saved_mr_level = saved_mr_level if supports_training_caches else 0
        self.launch = None
        self._submit_lock = threading.Lock()
        self._last_window_key = None
        self._last_saved = False
        self._poisoned = False

    def _on_creation_stream(self):
        nowait = self._nowait
        if nowait is not None:
            try:
                return int(nowait(self.device.index)) == self.stream_ptr
            except Exception:
                pass
        import torch
        return int(torch.npu.current_stream(self.device).npu_stream) == self.stream_ptr

    def _poison(self):
        self._poisoned = True
        if self.handle is not None:
            self.host.poison(self.handle)

    def _batch_protocol(self, batch, actual_heads, layout, save_training, disable_recompute,
                        return_intermediate_states, safe_gate, use_gate_in_kernel,
                        use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, lower_bound):
        # Called under _submit_lock. The context freezes metadata and exchange_mode.
        # Include mutable session fields and topology read by resolve_protocol.
        session = batch.session
        bounded = use_gate_in_kernel and (safe_gate or bool(lower_bound))
        if bounded and not (lower_bound is not None and -5.0 <= lower_bound < 0.0):
            raise ValueError("safe gate requires a negative lower bound")
        key = (actual_heads, layout, save_training, disable_recompute, return_intermediate_states,
               bounded, use_gate_in_kernel, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel,
               self, self.saved_mr_level, session.num_heads, session.world_size, session.local_world_size, session._mr_tree,
               getattr(session, "_mr_auto", False), getattr(session, "_mr_force", False),
               session._mr_radix4, session._mr_2wave, session._mr_stageb_prune,
               session._mr_dual_chassis_bridge, bool(session.topology_info.get("dual_chassis")),
               session._max_cache_mb, session._auto_cache,
               self._last_window_key if batch.exchange_mode == 2 and batch.metadata.num_tokens <= _STICKY_MR_TOKENS and not self._last_saved else None)
        cache = batch._protocol_cache
        result = cache.get(key)
        if result is None:
            result = self._resolve_protocol(
                actual_heads, batch, layout=layout, lower_bound=lower_bound,
                save_training=save_training, disable_recompute=disable_recompute,
                return_intermediate_states=return_intermediate_states, safe_gate=safe_gate,
                use_gate_in_kernel=use_gate_in_kernel, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            )
            if len(cache) >= 16:
                cache.clear()
            cache[key] = result
        return result

    def resolve_protocol(self, actual_heads, batch, **options):
        """Preserve the three-value inspection API used by benchmarks."""
        return self._resolve_protocol(actual_heads, batch, **options)[:3]

    def _resolve_protocol(self, actual_heads, batch, *, layout=2, save_training, disable_recompute,
                         return_intermediate_states, safe_gate, use_gate_in_kernel,
                         use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, lower_bound):
        saved_chunks = batch.metadata.num_chunks if (disable_recompute or return_intermediate_states) else 0
        if disable_recompute and not save_training:
            raise ValueError("disable_recompute requires training")
        if not 1 <= actual_heads <= batch.session.num_heads:
            raise ValueError("head count outside session window")
        bounded = use_gate_in_kernel and (safe_gate or bool(lower_bound))
        if bounded and not (lower_bound is not None and -5.0 <= lower_bound < 0.0):
            raise ValueError("safe gate requires a negative lower bound")
        dynamic = not (bounded and use_qk_l2norm_in_kernel and use_beta_sigmoid_in_kernel)
        fast_a5 = self.wave35b_supported
        relative_scores = not fast_a5 and dynamic
        session = batch.session
        world = session.world_size
        k_local = session.local_world_size
        base_mode = batch.exchange_mode
        mr_tree = self.reuse_zero_tail and bool(getattr(session, "_mr_tree", False))
        # P0-13: Use actual tensor heads (not session capacity) for MR stripe eligibility.
        if base_mode == 6 and (self.force_fast or (mr_tree and actual_heads < k_local)):
            base_mode = 2
        tokens = batch.metadata.num_tokens
        cores = self.aic_cores
        worker_limit = min(cores, _MAX_FORWARD_WORKERS)
        workers = min(worker_limit, actual_heads)
        if fast_a5 and base_mode in KCP_LOG_SLOT_MODES and not disable_recompute:
            sub = min(cores // actual_heads, ((tokens + 31) // 32) // 4)
            if sub >= 2:
                workers = min(worker_limit, sub * actual_heads)
        max_ws_mb = None if getattr(session, "_auto_cache", False) else getattr(session, "_max_cache_mb", None)
        # Encode the requested ceiling before applying any saved-MR cap.
        # Bits 50..62 reserve zero for auto. Bias by one so 8192 fits.
        cache_bits = 0 if max_ws_mb is None else (max_ws_mb - 1) << 50
        guarded = dynamic or bool(saved_chunks) or (base_mode == 6 and not mr_tree)
        # The context's short-chain Flat choice is a heuristic. Only a live
        # single-node MR window can override it. Its accepted rolling width
        # already passed the stripe and phase checks for this exact K and H.
        sticky_width = 0
        old = getattr(self, "_last_window_key", None)
        if (tokens <= _STICKY_MR_TOKENS and old and old[0] == 6 and old[1] in (_NORMAL, _RANGE)
                and world == k_local and world in (4, 8) and old[2:4] == (k_local, actual_heads)
                and self.exchange_mode == 6 and base_mode == 2 and fast_a5 and mr_tree and not self.force_fast
                and not (self._last_saved or save_training or saved_chunks)):
            # K == world excludes Stage B, pruning, bridge and radix-4.
            width = old[5] or actual_heads
            if width <= _cache_capacity(tokens, workers, self.mix_reserve, max_ws_mb, guarded, mr_heads=actual_heads):
                base_mode, sticky_width = 6, width
        span_all_ranks = (len(batch.metadata.global_cu_seqlens) == 2)
        enhanced = False
        mr_active = False
        mr_r4 = False
        mr_2w = False
        mr_batch_heads = 0
        mr_max_node_span = 0  # Zero keeps the full Stage B schedule.
        bridge_requested = bool(getattr(session, "_mr_dual_chassis_bridge", False))
        dual_chassis = bool(getattr(session, "topology_info", {}).get("dual_chassis", False))
        dual_bridge = False
        mr_flags = 0
        saved_state_mr = False
        if base_mode == 6 and k_local <= world:
            # Bit 19 marks an explicit hierarchical plan.
            mr_flags = 1 << 19
            plain = not save_training and saved_chunks == 0
            intermediate = not save_training and saved_chunks > 0
            recompute = save_training and not disable_recompute
            full = save_training and disable_recompute and saved_chunks > 0
            enhanced = self.saved_mr_level >= 1 and (
                intermediate or recompute or (self.saved_mr_level >= 2 and full)
            )
            max_slots = _mr_slots(world, actual_heads, k_local) if mr_tree and fast_a5 and (plain or enhanced) else -1
            if max_slots >= 0:
                num_nodes = world // k_local
                signals = (world - 1).bit_length()
                b_slots = (num_nodes - 1).bit_length()
                mr_active = True
                mr_flags |= 1 << 16
                if bool(getattr(session, "_mr_radix4", False)) and num_nodes >= 4:
                    r4_slots = _mr_stage_b_slots(num_nodes, True)
                    if r4_slots <= max_slots:
                        b_slots = r4_slots
                        mr_r4 = True
                        mr_flags |= 1 << 17
                saved_state_mr = self.saved_mr_level >= 1 and (
                    intermediate or (self.saved_mr_level >= 2 and full)
                )
                mr_batch_heads = sticky_width or _compute_mr_batch_heads(
                    tokens, actual_heads, k_local, workers=workers, reserve_bytes=self.mix_reserve,
                    max_total_ws_mb=max_ws_mb, guarded=guarded, saved_state_mr=saved_state_mr,
                )
                if mr_batch_heads > 0:
                    mr_flags |= (mr_batch_heads & 0xFF) << 20
                # Bridge and packed distance pruning occupy independent exchange bits.
                dual_bridge = bridge_requested and dual_chassis and num_nodes >= 4 and num_nodes % 2 == 0
                if dual_bridge:
                    dual_bridge = _mr_stage_b_slots(num_nodes // 2, mr_r4) < b_slots
                if dual_bridge:
                    mr_flags |= 1 << 36
                if getattr(session, "_mr_stageb_prune", True):
                    from .context import compute_max_node_span
                    max_node_span = compute_max_node_span(
                        batch.metadata.global_cu_seqlens, batch.metadata.num_tokens, k_local
                    )
                    if 1 <= max_node_span < num_nodes and max_node_span <= 255:
                        mr_max_node_span = max_node_span
                        mr_flags |= mr_max_node_span << 28
                # Disable 2-Wave whenever rolling (mr_batch_heads < actual_heads) or uncached fallback (0).
                if (plain and not dual_bridge and mr_batch_heads == actual_heads and
                        bool(getattr(session, "_mr_2wave", False)) and span_all_ranks and
                        num_nodes >= 4 and
                        _fits_two_wave(actual_heads, workers, k_local, b_slots, signals) and
                        _cache_capacity(tokens, workers, self.mix_reserve, max_ws_mb, True, mr_heads=actual_heads) >= actual_heads):
                    mr_2w = True
                    mr_flags |= 1 << 18
            exchange_arg = base_mode | (k_local << 8) | mr_flags
        else:
            exchange_arg = base_mode
        if base_mode == 6 and (not mr_active or mr_2w):
            guarded = True
        eff_fit = _cache_capacity(tokens, workers, self.mix_reserve, max_ws_mb, guarded,
                                  mr_heads=actual_heads if mr_active else 0,
                                  saved_state_mr=saved_state_mr)
        full_cache_fits = actual_heads <= eff_fit
        stream_cache_fits = min(actual_heads, workers) <= eff_fit
        two_wave_cache_fits = min(actual_heads, 2 * workers) <= eff_fit
        algorithm, relay, half = _BASIC, False, False
        span = batch.metadata.span_all_ranks_tolerant
        nodes = world // k_local
        waves = (actual_heads + workers - 1) // workers
        if mr_active:
            rolling = 0 < mr_batch_heads < actual_heads
            algorithm = _TWO_WAVE if mr_2w else _RANGE if enhanced or rolling else _NORMAL
        elif base_mode in KCP_LOG_SLOT_MODES and self.reuse_zero_tail:
            algorithm = _FAST
            if (base_mode == 6 and span and k_local >= 2 and not k_local & (k_local - 1)
                    and nodes >= 2 and not nodes & (nodes - 1) and nodes * k_local == world):
                algorithm = _HIER
                if (nodes == 2 and not save_training and not saved_chunks and
                        2 <= waves <= 4 and two_wave_cache_fits):
                    algorithm = _HIER_WAVE
            elif base_mode != 6 and span:
                relay = full_cache_fits and (save_training or not saved_chunks)
                # Saved inference uses whole, unsplit head waves only. Keep FastScan relay off.
                can_stream = (save_training or not saved_chunks or
                              (fast_a5 and span_all_ranks and actual_heads % workers == 0))
                # On dense CP2 (non-saved, static-math, V2Rank0Ring-eligible), keep _FAST where
                # Rank0Ring beats Stream wave-overlap: RECOMPUTE (-26.5%) and long-T <=2-wave INFER
                # (T>=16K, H<=2*workers, -2.0%..-3.2%). Keep _STREAM for short-T INFER (T<16K),
                # multi-wave H>2*workers, H=16/48, TRAIN_SAVED/INFER_H, dynamic math, or overflow.
                cp2_v2_fast = (
                    world == 2 and fast_a5 and span_all_ranks and full_cache_fits
                    and not saved_chunks and not dynamic and not relative_scores
                    and actual_heads * 2 > workers and actual_heads % workers == 0
                    and (save_training or (tokens >= 16384 and actual_heads <= 2 * workers))
                )
                if (can_stream and not cp2_v2_fast and world <= 4 and not self.force_fast and stream_cache_fits and
                        (full_cache_fits or waves <= 4 * (world - 1).bit_length())):
                    stream, half = _stream_plan(tokens, actual_heads, workers, world, self.l2_bytes, saved_chunks)
                    if stream:
                        algorithm, relay = _STREAM, True
        if base_mode in KCP_LOG_SLOT_MODES:
            exchange_arg |= ((1 << 19) | (algorithm << 37) | ((workers - 1) << 41) |
                             (relay << 47) | (half << 48) | (1 << 49))
        exchange_arg |= cache_bits
        # FastScan's extra ready[signals] publication belongs to the whole
        # group. A single R0 segment must continue beyond the first shard.
        # Mirror IsWavePipelinedTailSplit and TailSplitGroup without reading
        # rank-local offsets. Relay already requires full cache residency.
        r0_pipeline = False
        if (algorithm == _FAST and relay and not save_training and not saved_chunks
                and workers < actual_heads < 2 * workers and batch.metadata.global_cu_seqlens[1] > tokens):
            split = workers // (actual_heads - workers)
            r0_pipeline = split >= 2 and (tokens + 31) // 32 >= 4 * split
        # MR stripes scale with H. Range additionally partitions them into
        # balanced batches. Normal and TwoWave do not consume the cache width.
        # Stream and HierWave publish per wave. Other scans use distance slots
        # independent of worker count, except FastScan's extra R0 publication.
        # RunMultiRootStripedTree maps uncached saved Range width 0 to H.
        # Stream folds any excess waves into its last available ready slot.
        range_width = (mr_batch_heads or actual_heads) if algorithm == _RANGE else 0
        ready_waves = min(waves, 4 * (world - 1).bit_length()) if algorithm == _STREAM else (
            waves if algorithm == _HIER_WAVE else 0)
        window_reset_key = (
            base_mode, algorithm, k_local if base_mode == 6 else 0,
            actual_heads if mr_active else 0, mr_r4,
            range_width, mr_max_node_span, dual_bridge,
            ready_waves, relay, half, r0_pipeline,
        )
        strict_protocol_id = (
            base_mode,
            k_local if base_mode == 6 else 0,
            mr_active,
            mr_r4,
            mr_2w,
            mr_batch_heads,
            bool(save_training),
            bool(disable_recompute),
            bool(saved_chunks != 0),
            bool(relative_scores),
            int(actual_heads),
            bool(span_all_ranks),
            batch.metadata.span_all_ranks_tolerant,
            bool(full_cache_fits),
            bool(stream_cache_fits),
            bool(two_wave_cache_fits),
            mr_max_node_span,
            bridge_requested,
            dual_chassis,
            dual_bridge,
            1, exchange_arg, workers, session.num_heads, world, waves, r0_pipeline,
        )
        assert len(strict_protocol_id) == PROTOCOL_WORDS
        return exchange_arg, saved_chunks, strict_protocol_id, window_reset_key

    def forward(self, q, k, v, gate, beta, alpha, bias, save_final, batch, *,
                       scale, lower_bound, layout, save_training, disable_recompute, state_v_first,
                       return_intermediate_states, safe_gate, use_gate_in_kernel, use_qk_l2norm_in_kernel,
                       use_beta_sigmoid_in_kernel, initial_state=None):
        return self._forward(q, k, v, gate, beta, alpha, bias, save_final, batch, None,
                             scale, lower_bound, layout, save_training, disable_recompute, state_v_first,
                             return_intermediate_states, safe_gate, use_gate_in_kernel,
                             use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, initial_state=initial_state)

    def _forward(self, q, k, v, gate, beta, alpha, bias, save_final, batch, actual_heads,
                 scale, lower_bound, layout, save_training, disable_recompute, state_v_first,
                 return_intermediate_states, safe_gate, use_gate_in_kernel,
                 use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, agreed_protocol=None, initial_state=None):
        # Also recheck after strict agreement, which may run arbitrary collective code.
        if self.handle is None or not self._on_creation_stream():
            raise RuntimeError("KCP SHMEM requires an open session on its creation stream")
        stream = self.stream
        q.record_stream(stream)
        k.record_stream(stream)
        v.record_stream(stream)
        gate.record_stream(stream)
        beta.record_stream(stream)
        if alpha is not None:
            alpha.record_stream(stream)
        if bias is not None:
            bias.record_stream(stream)
        global_seq_start = 0
        if initial_state is not None:
            initial_state.record_stream(stream)
            # A local, segment-aligned seed starts at row zero. A global
            # tensor of the same length necessarily starts there too.
            if initial_state.shape[0] != batch.metadata.num_segments:
                global_seq_start = batch.metadata.global_seq_start
        local_cu = batch.local_cu_seqlens
        local_cu.record_stream(stream)
        launch = self.launch
        if launch is None:
            from ..ops.ascendc import _stable
            packet = _stable._op("_kcp_fwd")
            launch = getattr(packet, "default", packet)
            self.launch = launch
        if actual_heads is None:  # Direct forward, without the model-facing validator.
            if layout not in (0, 1, 2, 3):
                raise ValueError("Q/V rank does not match the input layout")
            expected_ndim = 4 if layout < 2 else 3
            if len(q.shape) != expected_ndim or len(v.shape) != expected_ndim:
                raise ValueError("Q/V rank does not match the input layout")
            if (layout < 2 and (q.shape[0] != 1 or v.shape[0] != 1)) or q.shape[-1] != 128 or v.shape[-1] != 128:
                raise ValueError("Q/V require B=1 and K=V=128")
            head_axis = 1 if layout in (0, 2) else (2 if layout == 1 else 0)
            tok_axis = -2 if layout in (0, 3) else -3
            if q.shape[tok_axis] != batch.metadata.num_tokens or v.shape[tok_axis] != batch.metadata.num_tokens:
                raise ValueError("Q/V tokens must match the CP batch")
            actual_heads = v.shape[head_axis]
            qk_heads = q.shape[head_axis]
            if not (1 <= qk_heads <= actual_heads <= 128) or actual_heads % qk_heads != 0:
                raise ValueError("GVA requires 1 <= H <= HV <= 128 and HV % H == 0")
        with self._submit_lock:
            if self.handle is None:
                raise RuntimeError("KCP SHMEM requires an open session on its creation stream")
            if self._poisoned:
                raise RuntimeError("KCP SHMEM session is poisoned after a prior protocol or collective failure")
            if agreed_protocol is None:
                agreed_protocol = self._batch_protocol(
                    batch, actual_heads, layout, save_training, disable_recompute, return_intermediate_states,
                    safe_gate, use_gate_in_kernel, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel,
                    lower_bound,
                )
            exchange_arg, saved_chunks, _, window_reset_key = agreed_protocol
            # Read all Python-owned inputs before touching the old window. Even
            # attribute access on a malformed context may raise. Once inside the
            # Stable op, ValueError alone cannot tell us whether begin ran.
            pre = batch.pre_num_ranks_by_part
            post = batch.post_num_ranks_by_part
            partition_layout = batch.partition_layout
            front_num_seqs = batch.front_num_seqs
            if partition_layout != 0 or front_num_seqs != 0:
                raise ValueError("KCP requires a continuous partition")
            # Arch D (A-Lite + B2): causally safe MR transitions elide switch reset (0 us);
            # incompatible switches set kWireFlagSwitchReset (bit 7) for in-stream device
            # dissemination barrier + local control-plane reset with 0 host sync and 0 Gloo.
            if _needs_window_switch_reset(self._last_window_key, window_reset_key, batch.session.world_size):
                exchange_arg |= _WIRE_SWITCH_RESET
            try:
                result = launch(
                    self.handle, self.stream_ptr, q, k, v, gate, beta, alpha, bias, local_cu,
                    pre, post, initial_state, global_seq_start,
                    partition_layout, front_num_seqs, exchange_arg,
                    layout, scale, lower_bound, state_v_first, safe_gate, use_gate_in_kernel,
                    use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, save_final, save_training, disable_recompute,
                    saved_chunks,
                )
            except BaseException:
                self._poison()
                raise
            if window_reset_key[0] != 0:
                self._last_window_key = window_reset_key
                self._last_saved = save_training or return_intermediate_states
            return result

    def check_completion(self):
        import torch

        lock = getattr(self, "_submit_lock", None)
        with (lock if lock is not None else nullcontext()):
            if self.handle is None:
                raise RuntimeError("KCP SHMEM session is closed")
            with torch.npu.device(self.device):
                try:
                    self._drain_and_verify()
                except BaseException:
                    self._poison()
                    raise

    def _drain_and_verify(self):
        self._flush()
        status = self.host.drain(self.handle)
        if status:
            raise RuntimeError(f"KCP SHMEM forward did not complete (status {status})")

    def _flush(self):
        from ..ops.ascendc import _stable

        # Stable launches can still be on the torch_npu host queue. An ACL
        # stream wait can otherwise return before the queued work is submitted.
        # A session with no launches can be closed before Stable is loaded.
        flush = _stable._barrier_stream_fn() if self.launch is not None else None
        if flush is None:
            self.stream.synchronize()
        else:
            flush(self.device.index)

    def close(self):
        import torch

        lock = getattr(self, "_submit_lock", None)
        with (lock if lock is not None else nullcontext()):
            if self.handle is None:
                return
            with torch.npu.device(self.device):
                handle = self.handle
                _collective(self.group, self.devices, "seal", lambda: self.host.seal(handle))
                try:
                    _collective(self.group, self.devices, "flush submissions", self._flush)
                    status = _collective(self.group, self.devices, "drain", lambda: self.host.drain(handle))
                except BaseException:
                    self._poison()
                    raise
                self.handle = None
                _collective(self.group, self.devices, "finalize", lambda: self.host.destroy(handle))
                errors = _reports(self.group, status)
                failed = [f"rank {rank} device {self.devices[rank]}: status {code}"
                          for rank, code in enumerate(errors) if code]
                if failed:
                    raise RuntimeError("KCP SHMEM forward did not complete on " + "; ".join(failed))


def _prepare_shmem(device, rank, heads, transport, exchange_mode, rank_to_pe):
    import torch

    _register_barrier_stream()
    host = host_library()
    stream = torch.npu.current_stream(device)
    config = Config(device.index, rank, len(rank_to_pe), heads, transport, exchange_mode,
                    int(stream.npu_stream))
    plan = host.plan_forward(config)
    host.preflight(config, peer_array(rank_to_pe))
    return host, stream, config, plan


def open_shmem_session(device, rank, group, devices, *, heads, transport, rank_to_pe,
                       exchange_mode, platform_limits=(True, 32, 16 << 20), strict_agree=False,
                       saved_mr_level=0, prepared=None):
    """Broadcast PE zero's UID or its error, then agree on native creation status."""
    import torch
    import torch.distributed as dist

    # Public preflight already validated the current device before rank agreement.
    device_context = torch.npu.device(device) if prepared is None else nullcontext()
    with torch.inference_mode(False), device_context:
        if prepared is None:
            prepared = _collective(group, devices, "preflight", lambda: _prepare_shmem(
                device, rank, heads, transport, exchange_mode, rank_to_pe))
            if saved_mr_level:
                _agree(group, (saved_mr_level, prepared[3].arch, prepared[3].supports_training_caches))
        host, stream, config, plan = prepared
        config.transport = transport
        peers = peer_array(rank_to_pe)
        root = rank_to_pe.index(0)
        broadcast = [None]
        if rank == root:
            try:
                broadcast[0] = host.uid()
            except Exception as exc:
                broadcast[0] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(broadcast, src=dist.get_global_rank(group, root), group=group)
        if not isinstance(broadcast[0], bytes):
            raise RuntimeError(f"KCP SHMEM bootstrap ID failed: rank {root} device {devices[root]}: {broadcast[0]}")
        handle = _collective(
            group, devices, "create session (restart group on failure)",
            lambda: host.create(config, peers, broadcast[0]),
        )
        return _ShmemState(handle, stream, device, group, devices, exchange_mode=exchange_mode, host=host,
                           supports_training_caches=bool(plan.supports_training_caches),
                           platform_limits=platform_limits,
                           strict_agree=strict_agree, saved_mr_level=saved_mr_level)


def _probe_superpod_topology(device_index):
    """Best-effort A5 SuperPoD (SuperPod ID, Chassis ID, Server Index, physical NPU ID) probe."""
    if device_index < 0:
        raise ValueError(f"invalid NPU device index {device_index}")
    # ACL takes user IDs. Only the npu-smi fallback needs the physical ID.
    acl = C.CDLL("libascendcl.so")
    lookup = acl.aclrtGetPhyDevIdByUserDevId
    lookup.argtypes = (C.c_int32, C.POINTER(C.c_int32))
    lookup.restype = C.c_int32
    physical = C.c_int32(-1)
    status = lookup(device_index, C.byref(physical))
    if status:
        raise RuntimeError(f"cannot resolve physical NPU for device {device_index} (ACL error {status})")
    phys_id = physical.value
    if phys_id < 0:
        return (None, None, None, None)

    def valid(value):
        return value >= 0 and value not in (0xffff, 0xffffffff)

    try:
        info = getattr(acl, "aclrtGetDeviceInfo", None)
        if info is not None:
            info.argtypes = (C.c_uint32, C.c_int32, C.POINTER(C.c_int64))
            info.restype = C.c_int32
            ids = []
            for attr in (405, 410, 404):  # ACL_DEV_ATTR_SUPER_POD_{ID, CHASSIS_ID, SERVER_ID}
                value = C.c_int64(-1)
                if info(device_index, attr, C.byref(value)) or not valid(value.value):
                    break
                ids.append(value.value)
            else:
                return (*ids, phys_id)
    except Exception:
        pass  # Retry the entire tuple via the CLI on older or unsupported runtimes.

    import re
    import subprocess

    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-t", "spod-info", "-i", str(phys_id)],
            stderr=subprocess.DEVNULL, text=True, timeout=3.0,
        )
        def _grab(key):
            m = re.search(rf"^[ \t]*{re.escape(key)}[ \t]*:[ \t]*([0-9]+)[ \t\r]*$", out, re.MULTILINE)
            value = int(m.group(1)) if m else -1
            return value if valid(value) else None
        sp_id = _grab("Super Pod ID")
        ch_id = _grab("Chassis ID")
        srv_idx = _grab("Server Index")
        return (sp_id, ch_id, srv_idx, phys_id)
    except Exception as exc:
        import warnings
        warnings.warn(f"KCP spod-info probe failed for physical NPU {phys_id} ({exc}); falling back to mte-udma / no mr_radix4", RuntimeWarning, stacklevel=2)
        return (None, None, None, phys_id)


def _node_identity():
    import socket

    # Gather both so every rank can select the same identity source.
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except (OSError, UnicodeError):
        boot_id = None
    return boot_id, socket.gethostname()


def _local_world_size(hosts, requested, virtual):
    from collections import Counter

    if virtual:
        return requested
    k = requested
    if k is None:
        counts = set(Counter(hosts).values())
        k = counts.pop() if len(counts) == 1 else 1
    if k > 1:
        starts = hosts[::k]
        if len(set(starts)) != len(starts) or any(node != starts[i // k] for i, node in enumerate(hosts)):
            if requested is not None:
                raise ValueError("local_world_size requires contiguous blocks on distinct physical nodes")
            return 1
    return k


class FlashKdaCpSession:
    """Own a SHMEM session across batches on the creation stream."""

    def __init__(self, shmem, rank, world_size, num_heads, *,
                 local_world_size=None, max_tokens_per_rank=None, enable_training=False,
                 mr_tree=False, mr_auto=False, mr_radix4=False, mr_2wave=False, mr_force=False,
                 max_cache_mb=None, topology_info=None, mr_stageb_prune=True,
                 mr_dual_chassis_bridge=False, control_group=None):
        if control_group is not None and shmem.group is not control_group:
            raise ValueError("control_group must be the group used to open the SHMEM window")
        self._shmem = shmem
        self.rank = rank
        self.world_size = world_size
        self.num_heads = num_heads
        self.local_world_size = world_size if local_world_size is None else local_world_size
        self.node_rank = rank // self.local_world_size
        self.local_rank = rank % self.local_world_size
        self.max_tokens_per_rank = max_tokens_per_rank
        self.enable_training = enable_training
        self._mr_tree = bool(mr_tree)
        self._mr_auto = bool(mr_auto)
        self._mr_radix4 = bool(mr_radix4)
        self._mr_2wave = bool(mr_2wave)
        self._mr_force = bool(mr_force)
        self._mr_stageb_prune = bool(mr_stageb_prune)
        self._mr_dual_chassis_bridge = bool(mr_dual_chassis_bridge)
        self._auto_cache = max_cache_mb is None
        self._max_cache_mb = _AUTO_CACHE_MB if self._auto_cache else int(max_cache_mb)
        self.topology_info = topology_info or {}
        self._batch_id = 0

    @property
    def capacity_heads(self):
        """Maximum H supported by this session across batches."""
        return self.num_heads

    def _stats(self):
        state = self._shmem
        with state._submit_lock:
            if state.handle is None:
                raise RuntimeError("FlashKdaCpSession is closed")
            return state.host.stats(state.handle)

    @property
    def current_epoch(self):
        """Last accepted submission, independent of device completion."""
        return self._stats()[0]

    @property
    def max_safe_epoch(self):
        return self._stats()[1]

    @property
    def epoch_headroom(self):
        current, limit, _, _ = self._stats()
        return limit - current

    def check_completion(self):
        self._shmem.check_completion()

    def close(self):
        try:
            self._shmem.close()
        finally:
            bounds_h2d = getattr(self, "_bounds_h2d", None)
            if bounds_h2d is not None:
                bounds_h2d.clear()


def create_flash_kda_cp_session(*, cp_group, num_heads, local_world_size=None,
                                max_tokens_per_rank=None, enable_training=False, control_group=None,
                                engine: str | None = None, exchange_mode: str | None = None,
                                max_cache_mb: int | None = None, multiroot: bool | None = None,
                                strict_agree: bool = False, mr_radix4: bool | None = None,
                                mr_2wave: bool = False, mr_force: bool = False,
                                mr_dual_chassis_bridge: bool = False, mr_stageb_prune: bool = True,
                                force_fast_scan: bool = False, _virtual_local_world_size: int | None = None):
    """Create a window for up to num_heads. An explicit Gloo control_group stays caller-owned.

    A5 defaults to hierarchical_scan with multiroot enabled. engine,
    exchange_mode, multiroot, mr_* and force_fast_scan tune A5 scheduling.
    max_cache_mb accepts 64..8192 MiB. None selects the full-core-first
    policy with a 5120 MiB ceiling. strict_agree enables strict agreement
    checks (default False). Schedule options are session-local.
    """
    import torch
    import torch.distributed as dist

    if not dist.is_initialized() or cp_group is None or dist.get_rank(cp_group) < 0:
        raise ValueError("an initialized CP process group containing this process is required")
    group = _control_group(cp_group, control_group)
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    mode = "auto" if engine is None else engine
    if exchange_mode is None:
        exchange_mode = "hierarchical_scan"
    virtual = _virtual_local_world_size is not None
    prepared = topology = signature = error = None
    try:
        if type(mode) is not str or type(exchange_mode) is not str:
            raise ValueError("engine and exchange_mode must be strings")
        mr_tree = exchange_mode == "hierarchical_scan" if multiroot is None else multiroot
        mr_auto = (multiroot is None and mr_tree)
        switches = dict(multiroot=mr_tree, mr_auto=mr_auto, strict_agree=strict_agree, mr_2wave=mr_2wave, mr_force=mr_force,
                        mr_stageb_prune=mr_stageb_prune, mr_dual_chassis_bridge=mr_dual_chassis_bridge,
                        force_fast_scan=force_fast_scan)
        for name, value in switches.items():
            if type(value) is not bool:
                raise ValueError(f"{name} must be bool")
        if mr_radix4 is not None and type(mr_radix4) is not bool:
            raise ValueError("mr_radix4 must be bool or None")
        exchange_mode = KCP_FORWARD_MODES.get(exchange_mode)
        transport = None if mode == "auto" else {
            "udma": 0, "mte": 1, "rdma": 2, "mte-roce": 3, "sdma": 4, "mte-udma": 5, "mte-sdma": 6
        }.get(mode)
        if max_cache_mb is not None and (type(max_cache_mb) is not int or not 64 <= max_cache_mb <= 8192):
            raise ValueError("max_cache_mb must be an integer in [64, 8192]")
        if virtual:
            if local_world_size is not None:
                raise ValueError("specify only one of local_world_size and _virtual_local_world_size")
            local_world_size = _virtual_local_world_size
        if mode != "auto" and transport is None:
            raise ValueError("engine must be auto, udma, mte, rdma, mte-roce, sdma, mte-udma or mte-sdma")
        if exchange_mode is None:
            raise ValueError("exchange_mode must select a supported SHMEM forward mode")
        if local_world_size is not None and (
            type(local_world_size) is not int or not (1 <= local_world_size <= world) or world % local_world_size != 0
        ):
            raise ValueError("local_world_size must be a positive divisor of CP world size")
        if max_tokens_per_rank is not None and (type(max_tokens_per_rank) is not int or max_tokens_per_rank <= 0):
            raise ValueError("max_tokens_per_rank must be a positive int")
        if type(enable_training) is not bool:
            raise ValueError("enable_training must be bool")
        _require_eager(torch.npu)
        if world < 2 or type(num_heads) is not int or not 1 <= num_heads <= 128:
            raise ValueError("KCP SHMEM context needs multiple ranks and 1–128 value heads")
        device = torch.device("npu", torch.npu.current_device())
        sp_id, ch_id, srv_idx, phys_id = _probe_superpod_topology(device.index)
        spod = (sp_id, ch_id, srv_idx)
        probe_ok = all(v is not None and v >= 0 for v in spod)
        topology = (_node_identity(), device.index, phys_id, spod, probe_ok)
        # Socket setup can fail locally. Report it before peers enter the UID broadcast.
        if not os.environ.get("SHMEM_UID_SOCK_IFNAME"):
            for name in ("GLOO_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME"):
                fallback_if = os.environ.get(name, "").strip()
                if fallback_if and fallback_if not in ("lo", "lo0"):
                    os.environ["SHMEM_UID_SOCK_IFNAME"] = fallback_if
                    break
        # Preflight validates geometry, transport range and PE bijection.
        # Probe with a legal placeholder before topology is known. Native create
        # repeats ValidateCreate with the agreed transport and affinity permutation.
        with torch.inference_mode(False), torch.npu.device(device):
            prepared = _prepare_shmem(device, rank, num_heads, 1 if transport is None else transport,
                                      exchange_mode, range(world))
        plan = prepared[3]
        if plan.arch == 2201:
            raise NotImplementedError("A3 forward OPP backend not installed")
        if plan.arch != 3510:
            raise ValueError(f"unsupported KCP forward architecture {plan.arch}")
        libraries = _kcp_forward_libraries()
        fingerprint = _build_fingerprint(torch.npu, device, _check_kcp_forward_abi(libraries))
        platform_limits, saved_mr_level = _probe_kcp_forward_caps(libraries)
        platform_limits += (True, force_fast_scan)
        signature = dict(arch=plan.arch, engine=mode, num_heads=num_heads, exchange_mode=exchange_mode,
                         local_world_size=local_world_size, max_tokens_per_rank=max_tokens_per_rank,
                         enable_training=enable_training,
                         mr_radix4=mr_radix4, max_cache_mb=max_cache_mb, virtual=virtual,
                         platform_limits=platform_limits, saved_mr_level=saved_mr_level,
                         supports_training_caches=bool(plan.supports_training_caches), fingerprint=fingerprint, **switches)
    except Exception as exc:
        kind = NotImplementedError if isinstance(exc, NotImplementedError) else (
            RuntimeError if topology is not None and prepared is None else ValueError)
        error = (kind, f"{type(exc).__name__}: {exc}")

    with torch.inference_mode(False):
        reports = _reports(group, (signature, topology, error))
    failures = [f"rank {i} device {topo[1] if topo else '?'}: {err[1]}"
                for i, (_, topo, err) in enumerate(reports) if err is not None]
    if failures:
        kinds = {err[0] for _, _, err in reports if err}
        exception = next(t for t in (NotImplementedError, RuntimeError, ValueError) if t in kinds)
        raise exception("Flash KDA CP preflight failed: " + "; ".join(failures))
    reference = reports[0][0]
    differences = [f"rank {i} {key}={other[key]!r} (rank 0: {value!r})"
                   for i, (other, _, _) in enumerate(reports[1:], 1)
                   for key, value in reference.items() if other[key] != value]
    if differences:
        raise ValueError("CP ranks disagree on configuration or build fingerprint: " + "; ".join(differences))
    probes = [topo for _, topo, _ in reports]
    use_boot = all(identity[0] for identity, *_ in probes)
    if not use_boot:
        boots, names = {}, {}
        for (boot, name), *_ in probes:
            if boot and boots.setdefault(name, boot) != boot:
                raise ValueError(f"conflicting boot IDs for hostname {name!r}")
            if boot and names.setdefault(boot, name) != name:
                raise ValueError(f"conflicting hostnames for boot ID {boot!r}")
    hosts = [("boot", boot) if use_boot else ("host", name) for (boot, name), *_ in probes]
    placement = [(host, probe[2]) for host, probe in zip(hosts, probes)]
    # Only complete, consistent samples from this host may repair a failed probe.
    by_host, fields = {}, {}
    for peer_rank, (host, (_, _, _, spod, ok)) in enumerate(zip(hosts, probes)):
        if ok and by_host.setdefault(host, spod) != spod:
            raise ValueError(f"conflicting SuperPoD reports for {host} at rank {peer_rank}: {by_host[host]} vs {spod}")
        for i, value in enumerate(spod):
            if value is not None and fields.setdefault((host, i), value) != value:
                raise ValueError(f"conflicting partial SuperPoD reports for {host} at rank {peer_rank}: "
                                 f"field {i} has values {fields[host, i]} and {value}")
    if len(set(by_host.values())) != len(by_host):
        raise ValueError("distinct hosts reported the same complete SuperPoD tuple")
    topo_reports = [(host, device, *by_host.get(host, (None, None, None)), phys)
                    for host, (_, device, phys, _, _) in zip(hosts, probes)]
    single_host = len(set(hosts)) == 1
    is_superpod = len(by_host) == len(set(hosts)) and len({r[2] for r in topo_reports}) == 1
    same_chassis = is_superpod and len({r[3] for r in topo_reports}) == 1

    # Unknown transport domains require MTE-UDMA even on one host.
    if mode == "auto":
        transport = 1 if same_chassis else 5
    if any(phys is None or phys < 0 for _, phys in placement) or len(set(placement)) != world:
        raise ValueError("KCP SHMEM needs distinct physical devices")
    if transport == 1 and not single_host and not same_chassis:
        raise ValueError("multi-node MTE requires a confirmed shared chassis")
    if transport in (0, 5) and world >= 64:
        import warnings
        engine_label = "udma" if transport == 0 else "mte-udma"
        warnings.warn(
            f"KCP engine='{engine_label}' at world_size={world}: SHMEM 1.7.0 full-mesh UDMA creates "
            f"O(P^2) QPs ({world * (world - 1)} QPs, scaling as ~338 + 88.6*(P-1) ms, ~6-9s at CP64) "
            "and missing /etc/hccl_rootinfo.json adds ~12s DCMI stall; "
            "provision /etc/hccl_rootinfo.json or use engine='mte' on single-chassis SuperPoD",
            RuntimeWarning,
            stacklevel=2,
        )
    local_world_size = _local_world_size(hosts, local_world_size, virtual)
    num_nodes = world // local_world_size
    # The bridge splits logical CP ranks in half. Physical PE sorting cannot fix
    # interleaved ranks, so check both halves of the same all-gather on every rank.
    dual_chassis = (
        is_superpod and not same_chassis and world % 2 == 0
        and len({r[3] for r in topo_reports[:world // 2]}) == 1
        and len({r[3] for r in topo_reports[world // 2:]}) == 1
    )
    if mr_dual_chassis_bridge and is_superpod and not same_chassis and not dual_chassis:
        import warnings
        warnings.warn("KCP dual_chassis disabled: topology is not two uniform single-chassis halves", RuntimeWarning, stacklevel=2)
    # P0-2: Radix-4 auto-gating: default ON only in confirmed SuperPoD UB domain with N >= 4.
    if mr_radix4 is None:
        mr_radix4 = bool(is_superpod and num_nodes >= 4)
    # P0-2: Physical affinity PE ordering by (Chassis ID, Server Index, host, physical NPU ID, local index).
    affinity_keys = {
        (r[0], r[5]): (-1 if r[3] is None else r[3], -1 if r[4] is None else r[4], r[0], r[5], r[1])
        for r in topo_reports
    }
    physical_order = {member: pe for pe, member in enumerate(sorted(placement, key=lambda m: affinity_keys[m]))}
    rank_to_pe = tuple(physical_order[member] for member in placement)
    shmem = open_shmem_session(
        device, rank, group, tuple(placement), heads=num_heads, transport=transport,
        rank_to_pe=rank_to_pe, exchange_mode=exchange_mode, platform_limits=platform_limits,
        strict_agree=strict_agree, saved_mr_level=saved_mr_level if mr_tree else 0, prepared=prepared,
    )
    return FlashKdaCpSession(
        shmem, rank, world, num_heads, control_group=control_group,
        local_world_size=local_world_size, max_tokens_per_rank=max_tokens_per_rank,
        enable_training=enable_training,
        mr_tree=mr_tree, mr_auto=mr_auto, mr_radix4=mr_radix4, mr_2wave=mr_2wave, mr_force=mr_force,
        mr_stageb_prune=mr_stageb_prune,
        mr_dual_chassis_bridge=mr_dual_chassis_bridge,
        max_cache_mb=max_cache_mb,
        topology_info={
            "single_host": single_host,
            "is_superpod": is_superpod,
            "same_chassis": same_chassis,
            "dual_chassis": dual_chassis,
            "chassis_ids": sorted({r[3] for r in topo_reports}) if is_superpod else [],
            "server_indices": sorted({r[4] for r in topo_reports if r[4] is not None}),
            "transport": transport,
            "mr_radix4": mr_radix4,
        },
    )
