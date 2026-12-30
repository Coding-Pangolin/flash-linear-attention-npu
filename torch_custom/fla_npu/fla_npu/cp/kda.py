"""Model-facing forward for continuous KDA context parallelism."""

import math
import struct
import sys
from typing import TYPE_CHECKING, NamedTuple

from .context import FlashKdaCpContext
from .session import PROTOCOL_WORDS, _WIRE_SWITCH_RESET, _agree, _needs_window_switch_reset, _require_eager

_LAYOUT_IDS = {"BNSD": 0, "BSND": 1, "TND": 2, "NTD": 3}
_DEFAULT_SCALE = 128 ** -0.5
_TORCH = None
_TORCH_TENSOR = None
_TORCH_BF16 = None
_TORCH_FP32 = None
_PUBLIC_FORMATS = (0, 2, 30, 47)

if TYPE_CHECKING:
    from torch import Tensor


class FlashKdaCpFwdResult(NamedTuple):
    """Local attention output, optional end state and the paired backward caches."""

    out: "Tensor"
    final_state: "Tensor | None"
    H0: "Tensor | None"
    aqk: "Tensor | None"
    akk: "Tensor | None"
    gk: "Tensor | None"
    w: "Tensor | None"
    qg: "Tensor | None"
    kg: "Tensor | None"
    v_new: "Tensor | None"
    h: "Tensor | None"
    q_hat: "Tensor | None"
    k_hat: "Tensor | None"
    q_rstd: "Tensor | None"
    k_rstd: "Tensor | None"
    beta_eff: "Tensor | None"


def _normalize_gate(enabled, safe, bound, alpha, bias):
    if not enabled:
        return None, None, 0.0
    if bound is None:
        if safe:
            raise ValueError("lower_bound is required when safe_gate and use_gate_in_kernel are True")
        if alpha is None:
            raise ValueError("A_log is required for the raw Softplus gate")
        return alpha, bias, 0.0
    # Half the smallest positive FP32 subnormal rounds to zero (ties to even).
    if type(bound) not in (float, int) or not -5 <= bound < -(2.0 ** -150):
        raise ValueError("lower_bound must be in [-5, 0) and remain negative in FP32")
    return alpha, bias, float(bound)


def _agree_forward(group, options, error, *, batch_id=0, exchange_mode=0, save_policy=0, protocol_id=None):
    import torch
    import torch.distributed as dist

    if dist.get_backend(group) == "gloo":
        scale, save_final, heads, lower_bound = (0.0, False, 0, 0.0) if options is None else options[:4]
        # Match Python equality for the two signed zero representations.
        scale_bits, = struct.unpack("=q", struct.pack("=d", scale or 0.0))
        bound_bits, = struct.unpack("=q", struct.pack("=d", lower_bound))
        # Match resolve_protocol even when local validation fails before agreement.
        proto_words = [int(x) for x in protocol_id] if protocol_id is not None else [0] * PROTOCOL_WORDS
        packet = [int(error is not None), scale_bits, int(save_final), heads, bound_bits,
                  batch_id, exchange_mode, save_policy, int(options[4]) if options and len(options) > 4 else 0,
                  len(proto_words), *proto_words]
        with torch.inference_mode(False):
            local = torch.tensor(packet, dtype=torch.int64, device="cpu")
            peers = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
            dist.all_gather(peers, local, group=group)
        if error is None and all(peer.tolist() == packet for peer in peers):
            return
    # A mismatch is visible to every rank. Use the same collective to report
    # the original options and error strings before anyone launches the op.
    _agree(group, (batch_id, exchange_mode, save_policy, protocol_id, options), error)


def _validate_views(tensors):
    # Match GatherStrides in host tiling. Size-one axes may have zero stride.
    for tensor in tensors:
        if tensor.is_contiguous():
            continue
        span = 1
        for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
            if stride < 0 or (size > 1 and stride < span):
                raise ValueError("Q/K/V/g/beta require positive strides and non-overlapping axes")
            span += (size - 1) * stride


def _gather_bnsd_inputs(layout, q, k, v, g, beta):
    import torch

    tensors = (q, k, v, g, beta)
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("q, k, v, g and beta must be tensors")
    _validate_views(tensors)
    if layout in ("BNSD", "BSND"):
        if any(tensor.ndim != ndim for tensor, ndim in zip(tensors, (4, 4, 4, 4, 3))):
            raise ValueError(f"{layout} requires rank-4 Q/K/V/g and rank-3 beta")
        return tensors if layout == "BNSD" else tuple(tensor.transpose(1, 2) for tensor in tensors)
    if layout not in ("TND", "NTD"):
        raise ValueError("layout must be BSND, BNSD, TND or NTD")
    if any(tensor.ndim != ndim for tensor, ndim in zip(tensors, (3, 3, 3, 3, 2))):
        raise ValueError("TND/NTD require rank-3 Q/K/V/g and rank-2 beta")
    if layout == "TND":
        tensors = tuple(tensor.transpose(0, 1) for tensor in tensors)
    return tuple(tensor.unsqueeze(0) for tensor in tensors)


def _validate_fast_inputs(layout_id, device, max_heads, tokens, q, k, v, g, beta, A_log, dt_bias, scale):
    tensor_cls = _TORCH_TENSOR
    if not (isinstance(q, tensor_cls) and isinstance(k, tensor_cls) and
            isinstance(v, tensor_cls) and isinstance(g, tensor_cls) and
            isinstance(beta, tensor_cls)):
        raise TypeError("q, k, v, g and beta must be tensors")
    if (A_log is not None and not isinstance(A_log, tensor_cls)) or (
            dt_bias is not None and not isinstance(dt_bias, tensor_cls)):
        raise TypeError("A_log and dt_bias must be tensors or None")

    q_shape = q.shape
    v_shape = v.shape
    head_limit = 128 if max_heads > 128 else max_heads
    if layout_id < 2:  # BNSD (0) or BSND (1)
        if (len(q_shape) != 4 or len(v_shape) != 4 or q_shape[0] != 1 or v_shape[0] != 1 or
                q_shape[3] != 128 or v_shape[3] != 128):
            raise ValueError("BNSD/BSND requires rank-4 Q/K/V/g with B=1 and K=V=128")
        qk_heads = q_shape[1] if layout_id == 0 else q_shape[2]
        q_tok = q_shape[2] if layout_id == 0 else q_shape[1]
        heads = v_shape[1] if layout_id == 0 else v_shape[2]
        tok = v_shape[2] if layout_id == 0 else v_shape[1]
        if tok != tokens or q_tok != tokens or not (1 <= heads <= head_limit):
            raise ValueError("v/q shape must match the CP batch and session head capacity (1..min(128, num_heads))")
        if not (1 <= qk_heads <= heads) or heads % qk_heads != 0:
            raise ValueError("GVA requires 1 <= H <= HV <= session.num_heads and HV % H == 0")
        if k.shape != q_shape or g.shape != v_shape or beta.shape != v_shape[:3]:
            raise ValueError("q/k shapes must match and v/g/beta shapes must match")
    else:  # TND (2) or NTD (3)
        if len(q_shape) != 3 or len(v_shape) != 3 or q_shape[2] != 128 or v_shape[2] != 128:
            raise ValueError("TND/NTD requires rank-3 Q/K/V/g with K=V=128")
        qk_heads = q_shape[1] if layout_id == 2 else q_shape[0]
        q_tok = q_shape[0] if layout_id == 2 else q_shape[1]
        heads = v_shape[1] if layout_id == 2 else v_shape[0]
        tok = v_shape[0] if layout_id == 2 else v_shape[1]
        if tok != tokens or q_tok != tokens or not (1 <= heads <= head_limit):
            raise ValueError("v/q shape must match the CP batch and session head capacity (1..min(128, num_heads))")
        if not (1 <= qk_heads <= heads) or heads % qk_heads != 0:
            raise ValueError("GVA requires 1 <= H <= HV <= session.num_heads and HV % H == 0")
        if k.shape != q_shape or g.shape != v_shape or beta.shape != v_shape[:2]:
            raise ValueError("q/k shapes must match and v/g/beta shapes must match")

    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and
            g.is_contiguous() and beta.is_contiguous()):
        _validate_views((q, k, v, g, beta))

    bf16 = _TORCH_BF16
    fp32 = _TORCH_FP32
    gate_dtype, beta_dtype = g.dtype, beta.dtype
    if (q.dtype != bf16 or k.dtype != bf16 or v.dtype != bf16 or
            (gate_dtype != bf16 and gate_dtype != fp32) or (beta_dtype != bf16 and beta_dtype != fp32)):
        raise ValueError("unsupported q/k/v/g/beta dtype")
    if (q.device != device or k.device != device or v.device != device or
            g.device != device or beta.device != device):
        raise ValueError("all inputs must be on the session NPU device")
    if A_log is not None:
        if (A_log.dtype != fp32 or A_log.ndim != 1 or A_log.shape[0] != heads or
                A_log.device != device or not A_log.is_contiguous()):
            raise ValueError("A_log must be contiguous FP32 [H] on the session NPU")
    if dt_bias is not None:
        bias_shape = dt_bias.shape
        if (dt_bias.dtype != fp32 or not (
                (len(bias_shape) == 2 and bias_shape[0] == heads and bias_shape[1] == 128) or
                (len(bias_shape) == 1 and bias_shape[0] == heads * 128)) or
                dt_bias.device != device or not dt_bias.is_contiguous()):
            raise ValueError("dt_bias must be contiguous FP32 [H,128] or [H*128] on the session NPU")
    # Resolve the accessor once per call. A tensor's storage can change in
    # place, so never cache format results by object identity or data pointer.
    try:
        get_format = sys.modules["torch_npu"].get_npu_format
        public = _PUBLIC_FORMATS
        valid = (get_format(q) in public and get_format(k) in public and get_format(v) in public and
                 get_format(g) in public and get_format(beta) in public and
                 (A_log is None or get_format(A_log) in public) and
                 (dt_bias is None or get_format(dt_bias) in public))
    except Exception as exc:
        raise ValueError(f"cannot inspect physical NPU formats: {exc}") from exc
    if not valid:
        raise ValueError("all inputs must use public NPU formats")
    if scale is None:
        scale_val = _DEFAULT_SCALE
    elif type(scale) is float:
        scale_val = scale
    elif isinstance(scale, bool) or not isinstance(scale, (float, int)):
        raise ValueError("scale must be a finite number")
    else:
        scale_val = float(scale)
    if not (-3.4028234663852886e38 <= scale_val <= 3.4028234663852886e38):
        if not math.isfinite(scale_val):
            raise ValueError("scale must be finite")
        struct.pack("=f", scale_val)
    return heads, scale_val


def _prepare_initial_state(state, mask, metadata, heads, device, stream=None):
    if not isinstance(state, _TORCH_TENSOR):
        raise TypeError("initial_state tensor required with has_initial_state")
    total = len(metadata.global_cu_seqlens) - 1
    lead = int(metadata.pre_num_ranks > 0)
    starts = metadata.num_segments - lead
    if (state.ndim != 4 or state.shape[0] not in (total, starts) or
            state.shape[1:] != (heads, 128, 128) or state.dtype != _TORCH_FP32 or
            state.device != device or not state.is_contiguous()):
        raise ValueError("initial_state must be contiguous FP32 [global sequences or local starts,H,128,128] "
                         "on the session NPU")
    try:
        fmt = sys.modules["torch_npu"].get_npu_format(state)
    except Exception as exc:
        raise ValueError(f"cannot inspect initial_state NPU format: {exc}") from exc
    if fmt not in _PUBLIC_FORMATS:
        raise ValueError("initial_state must use a public NPU format")
    if state.requires_grad and _TORCH.is_grad_enabled() and not _TORCH.is_inference_mode_enabled():
        raise NotImplementedError("flash_kda_cp has no initial_state backward. Pass initial_state.detach()")

    if mask is None and (state.shape[0] == total or not lead):
        return state
    first = metadata.global_seq_start + lead
    if mask is not None:
        if (not isinstance(mask, _TORCH_TENSOR) or mask.dtype != _TORCH.bool or
                mask.device != device or mask.ndim != 1 or mask.shape[0] not in (total, starts)):
            raise ValueError("has_initial_state must be a bool vector of global sequences or local starts "
                             "on the session NPU")
        try:
            mask_format = sys.modules["torch_npu"].get_npu_format(mask)
        except Exception as exc:
            raise ValueError(f"cannot inspect has_initial_state NPU format: {exc}") from exc
        if mask_format not in _PUBLIC_FORMATS:
            raise ValueError("has_initial_state must be a public bool vector of global sequences or local starts "
                             "on the session NPU")
        if stream is not None:
            mask.record_stream(stream)
        if mask.shape[0] == total:
            mask = mask[first:first + starts]
    if stream is not None:
        state.record_stream(stream)
    # Native addressing includes a leading continuation slot even though the
    # exchanged prefix wins there. Never copy non-local rows or inspect mask values.
    aligned = state.new_zeros((metadata.num_segments, heads, 128, 128))
    if starts:
        src = state[first:first + starts] if state.shape[0] == total else state
        dst = aligned[lead:]
        if mask is None:
            dst.copy_(src)
        else:
            _TORCH.where(mask[:, None, None, None], src, dst, out=dst)
    return aligned


def flash_kda_cp(q, k, v, g, beta, *, cp_context, A_log=None, dt_bias=None,
                 initial_state=None, has_initial_state=None, scale=None, layout="BSND",
                 use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                 use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, lower_bound=None,
                 output_final_state=False, return_intermediate_states=False,
                 disable_recompute=False, state_v_first=False, safe_gate=False) -> FlashKdaCpFwdResult:
    """Run the explicit SHMEM forward.

    Q/K/V/g/beta can be non-overlapping split, slice or transpose views.
    All five pass by stride without packing. Supply log-space g and effective
    beta by default. Enable use_gate_in_kernel and/or use_beta_sigmoid_in_kernel
    for raw gate inputs and/or beta logits.

    Supply contiguous FP32 initial_state [N,H,K,V] (V,K with state_v_first)
    on every rank or omit on all. N counts global requests or local starts in
    request order, excluding a leading continuation (possibly N=0). Optional
    has_initial_state is a device bool vector in either order. False starts
    from zero. Unmasked global seeds and aligned local starts pass by reference.
    Masking or padding local starts creates one local segment buffer on stream.
    No device readback. final_state and seeded training H0 are local, including
    a leading continuation. Use cp_context.local_seg_is_final for cache writes.
    """
    global _TORCH, _TORCH_TENSOR, _TORCH_BF16, _TORCH_FP32
    torch = _TORCH
    if torch is None:
        import torch as _t
        _TORCH = _t
        _TORCH_TENSOR = _t.Tensor
        _TORCH_BF16 = _t.bfloat16
        _TORCH_FP32 = _t.float32
        torch = _t

    if not isinstance(cp_context, FlashKdaCpContext):
        raise TypeError("cp_context must come from build_flash_kda_cp_context")
    session = cp_context.session
    shmem = session._shmem
    if shmem.handle is None:
        raise RuntimeError("FlashKdaCpSession is closed")

    if not shmem.strict_agree:
        layout_id = _LAYOUT_IDS.get(layout)
        if layout_id is None:
            raise ValueError("layout must be BSND, BNSD, TND or NTD")
        if (type(use_qk_l2norm_in_kernel) is not bool or type(use_gate_in_kernel) is not bool or
                type(use_beta_sigmoid_in_kernel) is not bool or type(allow_neg_eigval) is not bool or
                type(output_final_state) is not bool or type(return_intermediate_states) is not bool or
                type(disable_recompute) is not bool or type(state_v_first) is not bool or
                type(safe_gate) is not bool):
            raise ValueError("flash_kda_cp activation and output flags must be bool")
        if allow_neg_eigval:
            raise NotImplementedError("flash_kda_cp requires allow_neg_eigval=False")
        A_log, dt_bias, lower_bound_val = _normalize_gate(
            use_gate_in_kernel, safe_gate, lower_bound, A_log, dt_bias)

        npu = torch.npu
        device = shmem.device
        dev_index = getattr(device, "index", None)
        current_device = getattr(npu, "current_device", None)
        need_switch = dev_index is None or current_device is None or current_device() != dev_index
        if need_switch:
            dev_ctx = npu.device(device)
            dev_ctx.__enter__()
        try:
            _require_eager(npu)
            if not shmem._on_creation_stream():
                raise RuntimeError("KCP SHMEM requires an open session on its creation stream")
            heads, scale_val = _validate_fast_inputs(
                layout_id, device, session.num_heads, cp_context.metadata.num_tokens,
                q, k, v, g, beta, A_log, dt_bias, scale,
            )
            if initial_state is not None or has_initial_state is not None:
                initial_state = _prepare_initial_state(
                    initial_state, has_initial_state, cp_context.metadata, heads, device, shmem.stream)
            save_policy = 0
            if not torch.is_inference_mode_enabled() and torch.is_grad_enabled():
                if (q.requires_grad or k.requires_grad or v.requires_grad or g.requires_grad or beta.requires_grad or
                        (A_log is not None and A_log.requires_grad) or (dt_bias is not None and dt_bias.requires_grad)):
                    if not shmem.supports_training_caches:
                        raise NotImplementedError("KCP training caches currently require Ascend 950")
                    save_policy = 2 if disable_recompute else 1
                    q, k, v, g, beta = q.detach(), k.detach(), v.detach(), g.detach(), beta.detach()
                    if A_log is not None:
                        A_log = A_log.detach()
                    if dt_bias is not None:
                        dt_bias = dt_bias.detach()
            if disable_recompute and not save_policy:
                raise ValueError("disable_recompute requires training")
            bias = None if dt_bias is None else (dt_bias if dt_bias.ndim == 2 else dt_bias.reshape(heads, 128))
            result = shmem._forward(
                q, k, v, g, beta, A_log, bias, output_final_state, cp_context, heads,
                scale_val, lower_bound_val, layout_id, save_policy != 0, save_policy == 2,
                state_v_first, return_intermediate_states, safe_gate, use_gate_in_kernel,
                use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, None, initial_state,
            )
            return FlashKdaCpFwdResult(*result)
        finally:
            if need_switch:
                dev_ctx.__exit__(None, None, None)

    error = None
    save_policy = 0
    with torch.npu.device(shmem.device):
        agreed = None
        resolved_exchange = cp_context.exchange_mode
        resolved_protocol = None
        try:
            _require_eager(torch.npu)
            flags = (use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
                     allow_neg_eigval, output_final_state, return_intermediate_states, disable_recompute, state_v_first,
                     safe_gate)
            if any(type(flag) is not bool for flag in flags):
                raise ValueError("flash_kda_cp activation and output flags must be bool")
            if allow_neg_eigval:
                raise NotImplementedError("flash_kda_cp requires allow_neg_eigval=False")
            A_log, dt_bias, lower_bound = _normalize_gate(
                use_gate_in_kernel, safe_gate, lower_bound, A_log, dt_bias)
            if not shmem._on_creation_stream():
                raise ValueError("flash_kda_cp requires the SHMEM session's creation stream")
            raw_inputs = (q, k, v, g, beta)
            q, k, v, g, beta = _gather_bnsd_inputs(layout, *raw_inputs)
            layout_id = _LAYOUT_IDS[layout]
            qk_heads = q.shape[1]
            heads = v.shape[1]
            if not 1 <= heads <= min(128, session.num_heads):
                raise ValueError("value heads exceed the SHMEM session capacity")
            if not 1 <= qk_heads <= heads or heads % qk_heads != 0:
                raise ValueError("GVA requires 1 <= H <= HV <= session.num_heads and HV % H == 0")
            tensors, scale = _prepare_inputs(
                shmem.device, heads, cp_context.metadata.num_tokens,
                q, k, v, g, beta, A_log, dt_bias, scale, output_final_state,
                allow_strided_inputs=True,
            )
            if initial_state is not None or has_initial_state is not None:
                initial_state = _prepare_initial_state(
                    initial_state, has_initial_state, cp_context.metadata, heads, shmem.device, shmem.stream)
            needs_backward = (not torch.is_inference_mode_enabled() and torch.is_grad_enabled() and
                              any(tensor is not None and tensor.requires_grad
                                  for tensor in (*raw_inputs, A_log, dt_bias)))
            if needs_backward:
                if not shmem.supports_training_caches:
                    raise NotImplementedError("KCP training caches currently require Ascend 950")
                save_policy = 2 if disable_recompute else 1
            if disable_recompute and not save_policy:
                raise ValueError("disable_recompute requires training")
            struct.pack("=f", scale)
            with shmem._submit_lock:
                if shmem._poisoned:
                    raise RuntimeError("KCP SHMEM session is poisoned after a prior protocol or collective failure")
                if cp_context.partition_layout != 0 or cp_context.front_num_seqs != 0:
                    raise ValueError("KCP requires a continuous partition")
                agreed = shmem._batch_protocol(
                    cp_context, heads, layout_id, save_policy != 0, save_policy == 2,
                    return_intermediate_states, safe_gate, use_gate_in_kernel, use_qk_l2norm_in_kernel,
                    use_beta_sigmoid_in_kernel, lower_bound,
                )
                resolved_exchange, _, resolved_protocol, resolved_window_key = agreed
                if _needs_window_switch_reset(getattr(shmem, "_last_window_key", None),
                                              resolved_window_key, session.world_size):
                    resolved_exchange |= _WIRE_SWITCH_RESET
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            error = exc if isinstance(exc, NotImplementedError) else str(exc)
        forward_flags = (int(state_v_first is True) | (int(return_intermediate_states is True) << 1) |
                         (int(safe_gate is True) << 2) | (int(use_gate_in_kernel is True) << 3) |
                         (int(A_log is not None) << 4) | (int(dt_bias is not None) << 5) |
                         (int(use_qk_l2norm_in_kernel is True) << 6) |
                         (int(use_beta_sigmoid_in_kernel is True) << 7) | (int(initial_state is not None) << 8))
        options = None if error is not None else (float(scale), output_final_state, heads, float(lower_bound),
                                                  forward_flags | (layout_id << 9) | (((heads // qk_heads) - 1) << 11))
        _agree_forward(shmem.group, options, error, batch_id=cp_context.batch_id,
                       exchange_mode=resolved_exchange, save_policy=save_policy,
                       protocol_id=resolved_protocol)
        alpha, bias = tensors[-2:]
        bias = None if bias is None else bias.reshape(heads, 128)
        inputs = tuple(tensor.detach() for tensor in raw_inputs)
        result = shmem._forward(
            *inputs, alpha, bias, output_final_state, cp_context, heads,
            float(scale), float(lower_bound), layout_id, save_policy != 0, save_policy == 2,
            state_v_first, return_intermediate_states, safe_gate, use_gate_in_kernel,
            use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, agreed, initial_state,
        )
        return FlashKdaCpFwdResult(*result)


def _prepare_inputs(device, heads, tokens, q, k, v, g, beta, A_log, dt_bias, scale, output_final_state, *,
                    allow_strided_inputs=False):
    import torch

    inputs = (q, k, v, g, beta)
    if (any(not isinstance(value, torch.Tensor) for value in inputs) or
            any(value is not None and not isinstance(value, torch.Tensor) for value in (A_log, dt_bias))):
        raise TypeError("q, k, v, g, beta must be tensors and A_log/dt_bias must be tensors or None")
    if (v.shape != (1, heads, tokens, 128) or q.ndim != 4 or q.shape[0] != 1 or
            q.shape[2] != tokens or q.shape[3] != 128 or
            not (1 <= q.shape[1] <= heads) or heads % q.shape[1] != 0 or
            str(q.device) != str(device) or str(v.device) != str(device)):
        raise ValueError("q/v shape and device must match the CP batch and GVA head ratio")
    q, k, v, g, beta = (value.detach() for value in inputs)
    A_log = None if A_log is None else A_log.detach()
    dt_bias = None if dt_bias is None else dt_bias.detach()
    default_scale = 128 ** -0.5
    scale = default_scale if scale is None else scale
    _, errors = _forward_input_signature(
        q, k, v, g, beta, A_log, dt_bias, scale, output_final_state, allow_bf16_gate=True,
        allow_strided_inputs=allow_strided_inputs,
    )
    if errors:
        raise ValueError("flash_kda_cp: " + "; ".join(errors))
    return (q, k, v, g, beta, A_log, dt_bias), scale


def _forward_input_signature(q, k, v, g, beta, a_log, bias, scale, final, *,
                             allow_bf16_gate=False, allow_strided_inputs=False):
    import torch
    errors = []
    shapes = [tuple(x.shape) for x in (q, k, v, g)]
    if any(x.ndim != 4 for x in (q, k, v, g)):
        errors.append("q/k/v/g must be rank-4 BNSD tensors")
    elif shapes[0] != shapes[1] or shapes[2] != shapes[3]:
        errors.append("q/k shapes must match and v/g shapes must match")
    elif (q.shape[0] != 1 or v.shape[0] != 1 or q.shape[2] != v.shape[2] or
          q.shape[-1] != 128 or v.shape[-1] != 128 or
          min(q.shape[1:3]) < 1 or v.shape[1] < 1 or v.shape[1] > 128):
        errors.append("expected B=1, 1<=H<=HV<=128, T>0, K=V=128")
    elif q.shape[1] > v.shape[1] or v.shape[1] % q.shape[1] != 0:
        errors.append("HV must be a positive integer multiple of H (HV % H == 0)")
    if v.ndim != 4 or tuple(beta.shape) != tuple(v.shape[:-1]):
        errors.append("beta must be BNS matching v")
    heads = v.shape[1] if v.ndim == 4 else 0
    if a_log is not None and tuple(a_log.shape) != (heads,):
        errors.append("A_log must be [HV]")
    if bias is not None and tuple(bias.shape) not in ((heads, 128), (heads * 128,)):
        errors.append("dt_bias must be [HV,128] or [HV*128]")
    for name, tensor in zip(("q", "k", "v", "g", "beta", "A_log"),
                            (q, k, v, g, beta, a_log)):
        if tensor is None:
            continue
        dtype = torch.bfloat16 if name in ("q", "k", "v") else torch.float32
        if tensor.dtype != dtype and not (allow_bf16_gate and name in ("g", "beta") and tensor.dtype == torch.bfloat16):
            errors.append(f"{name} has unsupported dtype")
    tensors = (q, k, v, g, beta) + tuple(x for x in (a_log, bias) if x is not None)
    if any(x.device != q.device for x in tensors) or q.device.type not in ("npu", "privateuseone"):
        errors.append("all tensors must be on the same NPU")
    if any(not x.is_contiguous() for x in tensors[5 if allow_strided_inputs else 0:]):
        errors.append("all inputs must be contiguous")
    formats = None
    if q.device.type in ("npu", "privateuseone"):
        runtime = sys.modules.get("torch_npu")
        if runtime is None:
            errors.append("initialize the torch_npu runtime before KDA CP")
        else:
            try:
                formats = tuple(int(runtime.get_npu_format(x)) for x in tensors)
                if any(value not in _PUBLIC_FORMATS for value in formats):
                    errors.append(f"all inputs must use public NPU formats, got {formats}")
            except Exception as exc:
                errors.append(f"cannot inspect physical NPU formats: {exc}")
    if bias is not None and bias.dtype != torch.float32:
        errors.append("dt_bias must be FP32")
    if any(x.requires_grad for x in tensors):
        errors.append("explicit-forward API requires detached inputs; use saved cache for explicit backward")
    if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not math.isfinite(scale):
        errors.append("scale must be finite")
    if type(final) is not bool:
        errors.append("output_final_state must be bool")
    signature = (tuple(shapes), tuple(beta.shape), str(q.dtype), str(g.dtype),
                 str(beta.dtype), None if a_log is None else tuple(a_log.shape), None if bias is None else tuple(bias.shape),
                 float(scale) if isinstance(scale, (float, int)) else repr(scale), final, formats)
    return signature, errors
