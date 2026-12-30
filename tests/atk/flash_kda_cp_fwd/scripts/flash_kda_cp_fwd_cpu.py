"""Single-source CPU dual-benchmark reference for flash_kda_cp_fwd (Wave 62, ABI v6, 23-Key, GVA).

Calibrated against upstream fla-org/flash-linear-attention@4c36185f Triton chunk_kda
on NVIDIA L4 (CUDA 13.0, Triton 3.8.0, PyTorch 2.14.1+cu130):
  - high_precision=True  -> Exact chunk-wise FP64 golden (verified 0.0 max_abs vs sequential FP64)
  - high_precision=False -> Contract same-precision FP32-accum + BF16-operand benchmark

Supports all 23 Ascend 950DT (DAV_3510) TilingKeys [0..22]:
  - Native GVA (1 <= H <= HV <= 128, HV % H == 0, qk_group = HV // H)
    * q, k have H heads; v, g, beta, A_log, dt_bias, initial_state have HV heads
    * Training saved q_hat/k_hat are [1, H, T, 128], q_rstd/k_rstd are [1, H, T]
    * beta_eff and all other outputs have HV heads
  - All 12 math modes: gate in {bounded, direct, softplus} x l2norm in {T, F} x beta_sig in {T, F}
  - Explicit initial_state (optional has_initial_state bool mask) and state_v_first
  - Intermediate chunk states (return_intermediate_states=True -> h [C_local, HV, 128, 128] BF16)
  - Training recompute (save_training=True, disable_recompute=False) and full cache (disable_recompute=True)
"""

from __future__ import annotations

import os
from typing import Any

import torch

K_DIM = 128
V_DIM = 128
BT_TRAIN = 32
DEFAULT_SCALE = K_DIM ** -0.5

_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp64": torch.float64,
}


def configure_cpu_threads(default_threads: int = 8) -> None:
    threads = int(os.environ.get("OMP_NUM_THREADS", str(default_threads)))
    torch.set_num_threads(max(1, min(threads, default_threads)))


def parse_dtype(name: str) -> torch.dtype:
    return _DTYPE_MAP[str(name).lower()]


def parse_cu_seqlens(raw: Any, total_t: int) -> list[int]:
    if raw is None:
        return [0, int(total_t)]
    if isinstance(raw, str):
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    else:
        vals = [int(x) for x in raw]
    if len(vals) < 2 or vals[0] != 0 or vals[-1] != int(total_t):
        raise ValueError(f"Invalid cu_seqlens={vals} for total_t={total_t}")
    for a, b in zip(vals, vals[1:]):
        if b <= a:
            raise ValueError(f"cu_seqlens must be strictly increasing: {vals}")
    return vals


def local_segments_for_rank(cu_global: list[int], rank: int, t_local: int) -> tuple[list[int], list[int]]:
    """Return (local_cu, global_seg_ids) for rank covering [rank*t_local, (rank+1)*t_local)."""
    lo = rank * t_local
    hi = lo + t_local
    local_cu = [0]
    seg_ids = []
    for seg_idx in range(len(cu_global) - 1):
        s0, s1 = cu_global[seg_idx], cu_global[seg_idx + 1]
        ov0 = max(lo, s0)
        ov1 = min(hi, s1)
        if ov1 > ov0:
            local_cu.append(ov1 - lo)
            seg_ids.append(seg_idx)
    assert local_cu[-1] == t_local, f"rank {rank} local_cu {local_cu} != {t_local}"
    return local_cu, seg_ids


def make_kda_cp_inputs(spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic model-isomorphic CPU input generator shared by DUT / Golden / Benchmark."""
    t_local = int(spec["T_local"])
    world = int(spec.get("world", 4))
    t_global = t_local * world
    qk_heads = int(spec["H"])
    v_heads = int(spec.get("HV", qk_heads))
    if not (1 <= qk_heads <= v_heads <= 128) or v_heads % qk_heads != 0:
        raise ValueError(f"Invalid GVA heads H={qk_heads}, HV={v_heads}")

    gate_mean = float(spec.get("gate_mean", -6.0))
    gate_std = float(spec.get("gate_std", 0.5))
    slow_mixed = bool(spec.get("slow_mixed", False))
    v_scale = float(spec.get("v_scale", 0.5))
    nonzero_gate_params = bool(spec.get("nz", spec.get("nonzero_gate_params", False)))
    seed = int(spec.get("seed", 1001))
    gate_dtype = parse_dtype(spec.get("gate_dtype", "fp32"))
    beta_dtype = parse_dtype(spec.get("beta_dtype", "fp32"))
    cu_global = parse_cu_seqlens(spec.get("cu", spec.get("cu_seqlens")), t_global)

    use_qk_l2norm = bool(spec.get("use_qk_l2norm", True))
    use_gate_in_kernel = bool(spec.get("use_gate_in_kernel", True))
    use_beta_sigmoid = bool(spec.get("use_beta_sigmoid", True))
    safe_gate = bool(spec.get("safe_gate", True))
    lower_bound = spec.get("lower_bound", -5.0 if (use_gate_in_kernel and safe_gate) else None)
    if lower_bound is not None:
        lower_bound = float(lower_bound)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    # When L2 norm is disabled, scale q/k so ||k||_2 ~ 1.0 to match normalized conditioning.
    qk_scale = 0.5 if use_qk_l2norm else 0.088
    q = (torch.randn((t_global, qk_heads, K_DIM), generator=gen, dtype=torch.float32) * qk_scale).to(torch.bfloat16)
    k = (torch.randn((t_global, qk_heads, K_DIM), generator=gen, dtype=torch.float32) * qk_scale).to(torch.bfloat16)
    v = (torch.randn((t_global, v_heads, V_DIM), generator=gen, dtype=torch.float32) * v_scale).to(torch.bfloat16)

    g = torch.randn((t_global, v_heads, K_DIM), generator=gen, dtype=torch.float32) * gate_std + gate_mean
    if slow_mixed:
        g[:, 0::2, :] = -8.0 + 0.4 * torch.randn((t_global, (v_heads + 1) // 2, K_DIM), generator=gen)
        g[:, 1::2, :] = -1.0 + 0.5 * torch.randn((t_global, v_heads // 2, K_DIM), generator=gen)
    if not use_gate_in_kernel:
        # Direct precomputed log-decay must be non-positive (<= 0).
        g = -torch.nn.functional.softplus(g * 0.5 + 1.0) - 0.02

    beta = torch.randn((t_global, v_heads), generator=gen, dtype=torch.float32) * 0.5
    if not use_beta_sigmoid:
        # Raw effective beta must be in (0, 1) for stable Householder / WY recurrence.
        beta = torch.sigmoid(beta)

    if use_gate_in_kernel:
        if nonzero_gate_params or not safe_gate:
            a_log = torch.randn((v_heads,), generator=gen, dtype=torch.float32) * 0.35 - 0.1
            dt_bias = torch.randn((v_heads, K_DIM), generator=gen, dtype=torch.float32) * 0.5
        else:
            a_log = torch.zeros((v_heads,), dtype=torch.float32)
            dt_bias = torch.zeros((v_heads, K_DIM), dtype=torch.float32)
    else:
        a_log = None
        dt_bias = None

    has_init_flag = bool(spec.get("initial_state", False))
    init_state_kv = None
    init_mask = None
    if has_init_flag:
        n_seqs = len(cu_global) - 1
        init_state_kv = (
            torch.randn((n_seqs, v_heads, K_DIM, V_DIM), generator=gen, dtype=torch.float32) * 0.1
        ).contiguous()
        raw_mask = spec.get("initial_state_mask", None)
        if raw_mask is not None:
            init_mask = torch.tensor([bool(x) for x in raw_mask], dtype=torch.bool)
            assert init_mask.numel() == n_seqs, f"initial_state_mask len {init_mask.numel()} != n_seqs {n_seqs}"

    g = g.to(gate_dtype)
    beta = beta.to(beta_dtype)
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "A_log": a_log,
        "dt_bias": dt_bias,
        "initial_state_kv": init_state_kv,
        "has_initial_state": init_mask,
        "cu_global": cu_global,
        "T_local": t_local,
        "world": world,
        "H": qk_heads,
        "HV": v_heads,
        "scale": float(spec.get("scale", DEFAULT_SCALE)),
        "lower_bound": lower_bound,
        "state_v_first": bool(spec.get("svf", spec.get("state_v_first", False))),
        "output_final_state": bool(spec.get("output_final_state", True)),
        "return_intermediate_states": bool(spec.get("return_intermediate_states", False)),
        "layout": str(spec.get("layout", "TND")),
        "view_mode": str(spec.get("view_mode", "contig")),
        "save_training": bool(spec.get("save_training", False)),
        "disable_recompute": bool(spec.get("disable_recompute", False)),
        "use_qk_l2norm": use_qk_l2norm,
        "use_gate_in_kernel": use_gate_in_kernel,
        "use_beta_sigmoid": use_beta_sigmoid,
        "safe_gate": safe_gate,
    }


def _mm(x: torch.Tensor, y: torch.Tensor, *, mirror_bf16: bool, dtype: torch.dtype) -> torch.Tensor:
    if mirror_bf16:
        return torch.matmul(x.to(torch.bfloat16).to(dtype), y.to(torch.bfloat16).to(dtype))
    return torch.matmul(x, y)


@torch.no_grad()
def run_kda_cp_reference(
    inputs: dict[str, Any],
    *,
    high_precision: bool,
    device: torch.device | str = "cpu",
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Single-source reference returning the EXACT visible output tuple matching multi-rank NPU DUT.

    Output tuple convention (FlashKdaCpFwdResult non-None field order, all ranks concatenated):
      - out          : [T_g, HV, 128] (BF16)
      - final_state  : [sum(S_local), HV, 128, 128] (FP32) if output_final_state
      - H0           : [sum(S_local if has_init else 1), HV, 128, 128] (FP32) if save_training
      - aqk          : [1, HV, T_g, 32] (BF16) if save_training
      - akk          : [1, HV, T_g, 32] (BF16) if save_training
      - gk           : [1, HV, T_g, 128] (FP32) if save_training and disable_recompute
      - w            : [1, HV, T_g, 128] (BF16) if save_training and disable_recompute
      - qg           : [1, HV, T_g, 128] (BF16) if save_training and disable_recompute
      - kg           : [1, HV, T_g, 128] (BF16) if save_training and disable_recompute
      - v_new        : [1, HV, T_g, 128] (BF16) if save_training and disable_recompute
      - h            : [sum(C_local), HV, 128, 128] (BF16) if disable_recompute or return_intermediate_states
      - q_hat        : [1, H, T_g, 128] (BF16) if save_training and use_qk_l2norm
      - k_hat        : [1, H, T_g, 128] (BF16) if save_training and use_qk_l2norm
      - q_rstd       : [1, H, T_g] (FP32) if save_training and use_qk_l2norm
      - k_rstd       : [1, H, T_g] (FP32) if save_training and use_qk_l2norm
      - beta_eff     : [1, HV, T_g] (FP32) if save_training and use_beta_sigmoid
    """
    dev = torch.device(device)
    dtype = torch.float64 if high_precision else torch.float32
    mirror_bf16 = not high_precision

    save_training = bool(inputs["save_training"])
    disable_recompute = bool(inputs["disable_recompute"])
    return_intermediate = bool(inputs.get("return_intermediate_states", False))
    save_h = disable_recompute or return_intermediate
    out_final = bool(inputs["output_final_state"])
    svf = bool(inputs["state_v_first"])
    scale = float(inputs["scale"])
    lower_bound = inputs["lower_bound"]
    cu_global: list[int] = list(inputs["cu_global"])
    t_local = int(inputs["T_local"])
    world = int(inputs["world"])

    # Training caches (aqk/akk/h) and intermediate state h are strictly chunk_size=32 in flash_kda_cp_fwd;
    # plain inference is mathematically invariant to chunk_size: FP64 golden uses bt=32 for long T
    # (4x smaller L^2*D working set, exact to 1e-15), while BF16 contract benchmark keeps bt=64.
    if save_training or save_h:
        bt = BT_TRAIN
    elif chunk_size is not None:
        bt = int(chunk_size)
    elif high_precision and t_local >= 512:
        bt = 32
    else:
        bt = 64

    q_ = inputs["q"].to(dev, dtype=dtype)
    k_ = inputs["k"].to(dev, dtype=dtype)
    v_ = inputs["v"].to(dev, dtype=dtype)
    g_ = inputs["g"].to(dev, dtype=dtype)
    b_ = inputs["beta"].to(dev, dtype=dtype)
    a_log = None if inputs["A_log"] is None else inputs["A_log"].to(dev, dtype=dtype)
    dt_bias = None if inputs["dt_bias"] is None else inputs["dt_bias"].to(dev, dtype=dtype)
    init_state_kv = inputs.get("initial_state_kv", None)
    init_mask = inputs.get("has_initial_state", None)
    has_explicit_init = init_state_kv is not None

    t_global, qk_heads, dim = q_.shape
    _, v_heads, _ = v_.shape
    qk_group = v_heads // qk_heads
    eps = 1e-6

    if inputs["use_qk_l2norm"]:
        q_rstd = torch.rsqrt((q_ * q_).sum(dim=-1) + eps)  # [T_g, H]
        k_rstd = torch.rsqrt((k_ * k_).sum(dim=-1) + eps)  # [T_g, H]
        q_hat = q_ * q_rstd.unsqueeze(-1)                  # [T_g, H, 128]
        k_hat = k_ * k_rstd.unsqueeze(-1)                  # [T_g, H, 128]
    else:
        q_rstd = None
        k_rstd = None
        q_hat = q_
        k_hat = k_

    if inputs["use_gate_in_kernel"]:
        a = torch.ones((1, v_heads, 1), dtype=dtype, device=dev) if a_log is None else torch.exp(a_log).view(1, v_heads, 1)
        x = g_ if dt_bias is None else (g_ + dt_bias.unsqueeze(0))
        if inputs["safe_gate"] or (lower_bound is not None and lower_bound < 0.0):
            gk_tok = float(lower_bound) * torch.sigmoid(a * x)
        else:
            gk_tok = -a * torch.nn.functional.softplus(x)
    else:
        gk_tok = g_

    beta_eff = torch.sigmoid(b_) if inputs["use_beta_sigmoid"] else b_

    if mirror_bf16:
        q_work_h = q_hat.to(torch.bfloat16).to(dtype)
        k_work_h = k_hat.to(torch.bfloat16).to(dtype)
    else:
        q_work_h = q_hat
        k_work_h = k_hat

    if qk_group > 1:
        q_work = q_work_h.repeat_interleave(qk_group, dim=1)
        k_work = k_work_h.repeat_interleave(qk_group, dim=1)
    else:
        q_work = q_work_h
        k_work = k_work_h

    out_global = torch.zeros((t_global, v_heads, dim), dtype=dtype, device=dev)

    all_rank_fs: list[torch.Tensor] = []
    all_rank_h0: list[torch.Tensor] = []
    all_rank_aqk: list[torch.Tensor] = []
    all_rank_akk: list[torch.Tensor] = []
    all_rank_gk: list[torch.Tensor] = []
    all_rank_w: list[torch.Tensor] = []
    all_rank_qg: list[torch.Tensor] = []
    all_rank_kg: list[torch.Tensor] = []
    all_rank_v_new: list[torch.Tensor] = []
    all_rank_h: list[torch.Tensor] = []

    seg_states: dict[int, torch.Tensor] = {}

    for rank in range(world):
        lo = rank * t_local
        local_cu, seg_ids = local_segments_for_rank(cu_global, rank, t_local)

        if save_training:
            aqk_r = torch.zeros((1, v_heads, t_local, BT_TRAIN), dtype=dtype, device=dev)
            akk_r = torch.zeros((1, v_heads, t_local, BT_TRAIN), dtype=dtype, device=dev)
            if disable_recompute:
                gk_r = torch.zeros((1, v_heads, t_local, dim), dtype=dtype, device=dev)
                w_r = torch.zeros((1, v_heads, t_local, dim), dtype=dtype, device=dev)
                qg_r = torch.zeros((1, v_heads, t_local, dim), dtype=dtype, device=dev)
                kg_r = torch.zeros((1, v_heads, t_local, dim), dtype=dtype, device=dev)
                v_new_r = torch.zeros((1, v_heads, t_local, dim), dtype=dtype, device=dev)
        if save_h:
            h_chunks_r: list[torch.Tensor] = []

        for local_seg_idx, seg_id in enumerate(seg_ids):
            l0 = local_cu[local_seg_idx]
            l1 = local_cu[local_seg_idx + 1]
            if seg_id in seg_states:
                state = seg_states[seg_id]
            else:
                use_seed = has_explicit_init and (init_mask is None or bool(init_mask[seg_id].item()))
                if use_seed:
                    state = init_state_kv[seg_id].to(dev, dtype=dtype).clone()
                else:
                    state = torch.zeros((v_heads, dim, dim), dtype=dtype, device=dev)

            # With explicit initial_state, H0 records every local segment entry;
            # without it, only local_seg_idx == 0 is recorded (matches stable_flash_kda_cp_fwd.cpp).
            if save_training and (local_seg_idx == 0 or has_explicit_init):
                h0_entry = state.transpose(-1, -2) if svf else state
                all_rank_h0.append(h0_entry.unsqueeze(0).clone())

            for c0 in range(l0, l1, bt):
                c1 = min(c0 + bt, l1)
                L = c1 - c0
                g0 = lo + c0
                g1 = lo + c1

                if save_h:
                    h_entry = state.transpose(-1, -2) if svf else state
                    h_chunks_r.append(h_entry.clone())

                qc = q_work[g0:g1].permute(1, 0, 2) * scale        # [HV, L, D]
                kc = k_work[g0:g1].permute(1, 0, 2)                # [HV, L, D]
                vc = v_[g0:g1].permute(1, 0, 2)                    # [HV, L, D]
                gc = gk_tok[g0:g1].permute(1, 0, 2)                # [HV, L, D]
                bc = beta_eff[g0:g1].permute(1, 0).unsqueeze(-1)   # [HV, L, 1]

                g_cum = torch.cumsum(gc, dim=1)                    # [HV, L, D]
                idx = torch.arange(L, device=dev)
                mask_strict = idx[:, None] > idx[None, :]
                mask_le = idx[:, None] >= idx[None, :]

                dg = g_cum[:, :, None, :] - g_cum[:, None, :, :]
                exp_le = torch.where(
                    mask_le[None, :, :, None],
                    torch.exp(torch.where(mask_le[None, :, :, None], dg, torch.zeros_like(dg))),
                    torch.zeros_like(dg),
                )
                exp_strict = torch.where(mask_strict[None, :, :, None], exp_le, torch.zeros_like(exp_le))

                if mirror_bf16:
                    # Mirror BF16 Cube/Tensor Core anchored intra-chunk dot product
                    # exp(g_i - g_j) = exp(g_i - g_mid) * exp(g_mid - g_j) when within normal BF16 range.
                    g_mid = g_cum[:, L // 2 : L // 2 + 1, :]
                    dg_hi = g_cum - g_mid
                    dg_lo = g_mid - g_cum
                    if dg_hi.abs().max().item() <= 60.0 and dg_lo.abs().max().item() <= 60.0:
                        k_hi = (kc * torch.exp(dg_hi)).to(torch.bfloat16).to(dtype)
                        k_lo = (kc * torch.exp(dg_lo)).to(torch.bfloat16).to(dtype)
                        q_hi = (qc * torch.exp(dg_hi)).to(torch.bfloat16).to(dtype)
                        zeros_ll = torch.zeros((v_heads, L, L), dtype=dtype, device=dev)
                        a_kk = torch.where(mask_strict[None, :, :], torch.matmul(k_hi, k_lo.transpose(-1, -2)), zeros_ll) * bc
                        a_qk = torch.where(mask_le[None, :, :], torch.matmul(q_hi, k_lo.transpose(-1, -2)), zeros_ll)
                    else:
                        a_kk = (kc[:, :, None, :] * kc[:, None, :, :] * exp_strict.to(torch.bfloat16).to(dtype)).sum(dim=-1) * bc
                        a_qk = (qc[:, :, None, :] * kc[:, None, :, :] * exp_le.to(torch.bfloat16).to(dtype)).sum(dim=-1)
                else:
                    a_kk = (kc[:, :, None, :] * kc[:, None, :, :] * exp_strict).sum(dim=-1) * bc
                    a_qk = (qc[:, :, None, :] * kc[:, None, :, :] * exp_le).sum(dim=-1)

                eye = torch.eye(L, dtype=dtype, device=dev).unsqueeze(0)
                a_inv = torch.linalg.solve_triangular(eye + a_kk, eye.expand(v_heads, L, L), upper=False)

                kb = kc * bc
                vb = vc * bc
                exp_g = torch.exp(g_cum)
                w_c = _mm(a_inv, kb * exp_g, mirror_bf16=mirror_bf16, dtype=dtype)
                u_c = _mm(a_inv, vb, mirror_bf16=mirror_bf16, dtype=dtype)

                z_c = u_c - _mm(w_c, state, mirror_bf16=mirror_bf16, dtype=dtype)
                qg_c = qc * exp_g
                o_c = _mm(qg_c, state, mirror_bf16=mirror_bf16, dtype=dtype) + _mm(
                    a_qk, z_c, mirror_bf16=mirror_bf16, dtype=dtype
                )
                out_global[g0:g1] = o_c.permute(1, 0, 2)

                g_last = g_cum[:, -1:, :]
                kg_c = kc * torch.exp(g_last - g_cum)
                state = state * torch.exp(g_last).transpose(-1, -2) + _mm(
                    kg_c.transpose(-1, -2), z_c, mirror_bf16=mirror_bf16, dtype=dtype
                )

                if save_training:
                    aqk_r[0, :, c0:c1, :L] = a_qk
                    akk_r[0, :, c0:c1, :L] = a_inv
                    if disable_recompute:
                        gk_r[0, :, c0:c1, :] = g_cum
                        w_r[0, :, c0:c1, :] = w_c
                        qg_r[0, :, c0:c1, :] = qg_c
                        kg_r[0, :, c0:c1, :] = kg_c
                        v_new_r[0, :, c0:c1, :] = z_c

            seg_states[seg_id] = state
            if out_final:
                fs_entry = state.transpose(-1, -2) if svf else state
                all_rank_fs.append(fs_entry.clone())

        if save_training:
            all_rank_aqk.append(aqk_r)
            all_rank_akk.append(akk_r)
            if disable_recompute:
                all_rank_gk.append(gk_r)
                all_rank_w.append(w_r)
                all_rank_qg.append(qg_r)
                all_rank_kg.append(kg_r)
                all_rank_v_new.append(v_new_r)
        if save_h:
            all_rank_h.append(torch.stack(h_chunks_r, dim=0))

    # Assemble outputs in exact FlashKdaCpFwdResult non-None field order:
    # (out, final_state, H0, aqk, akk, gk, w, qg, kg, v_new, h, q_hat, k_hat, q_rstd, k_rstd, beta_eff)
    out_bf16_dt = torch.float64 if high_precision else torch.bfloat16
    out_fp32_dt = torch.float64 if high_precision else torch.float32

    outs: list[torch.Tensor] = [out_global.to(out_bf16_dt)]
    if out_final:
        outs.append(torch.stack(all_rank_fs, dim=0).to(out_fp32_dt))

    if save_training:
        outs.append(torch.cat(all_rank_h0, dim=0).to(out_fp32_dt))      # H0
        outs.append(torch.cat(all_rank_aqk, dim=2).to(out_bf16_dt))     # aqk
        outs.append(torch.cat(all_rank_akk, dim=2).to(out_bf16_dt))     # akk
        if disable_recompute:
            outs.append(torch.cat(all_rank_gk, dim=2).to(out_fp32_dt))     # gk
            outs.append(torch.cat(all_rank_w, dim=2).to(out_bf16_dt))      # w
            outs.append(torch.cat(all_rank_qg, dim=2).to(out_bf16_dt))     # qg
            outs.append(torch.cat(all_rank_kg, dim=2).to(out_bf16_dt))     # kg
            outs.append(torch.cat(all_rank_v_new, dim=2).to(out_bf16_dt))  # v_new

    if save_h:
        outs.append(torch.cat(all_rank_h, dim=0).to(out_bf16_dt))          # h

    if save_training:
        if inputs["use_qk_l2norm"]:
            # GVA contract: q_hat/k_hat are [1, H, T_g, 128]; q_rstd/k_rstd are [1, H, T_g]
            outs.append(q_hat.permute(1, 0, 2).unsqueeze(0).to(out_bf16_dt))
            outs.append(k_hat.permute(1, 0, 2).unsqueeze(0).to(out_bf16_dt))
            outs.append(q_rstd.permute(1, 0).unsqueeze(0).to(out_fp32_dt))
            outs.append(k_rstd.permute(1, 0).unsqueeze(0).to(out_fp32_dt))
        if inputs["use_beta_sigmoid"]:
            outs.append(beta_eff.permute(1, 0).unsqueeze(0).to(out_fp32_dt))

    return tuple(outs)


def double_benchmark_metrics(
    dut: torch.Tensor, benchmark: torch.Tensor, golden: torch.Tensor, *, round_values: bool = True
) -> dict[str, float | bool]:
    """Compare DUT and benchmark errors against the CPU FP64 golden."""
    if round_values:
        d, b, g = (tensor.detach().float().cpu().double() for tensor in (dut, benchmark, golden))
    else:
        d, b, g = (tensor.detach().to(device="cpu", dtype=torch.float64) for tensor in (dut, benchmark, golden))
    if not all(torch.isfinite(tensor).all().item() for tensor in (d, b, g)):
        return {
            "finite": False, "max_abs": float("nan"), "rel_l2": float("nan"),
            "max_re_ratio": float("inf"), "avg_re_ratio": float("inf"), "rms_ratio": float("inf"),
        }
    diff_d = (d - g).abs()
    diff_b = (b - g).abs()
    denom = g.abs().clamp_min(1e-5)
    re_d = diff_d / denom
    re_b = diff_b / denom
    eps = 1e-7
    errors = {
        "max_abs": diff_d.max().item(),
        "bm_max_abs": diff_b.max().item(),
        "rel_l2": (torch.linalg.norm(diff_d) / (torch.linalg.norm(g) + 1e-12)).item(),
        "bm_rel_l2": (torch.linalg.norm(diff_b) / (torch.linalg.norm(g) + 1e-12)).item(),
        "max_re_ratio": ((re_d.max() + eps) / (re_b.max() + eps)).item(),
        "avg_re_ratio": ((re_d.mean() + eps) / (re_b.mean() + eps)).item(),
        "rms_ratio": ((diff_d.square().mean().sqrt() + eps) / (diff_b.square().mean().sqrt() + eps)).item(),
    }
    if round_values:
        errors = {name: round(value, 3 if name.endswith("_ratio") else 6) for name, value in errors.items()}
    return {"finite": True, **errors}
