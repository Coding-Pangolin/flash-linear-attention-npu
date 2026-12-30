#!/usr/bin/env python3
"""Persistent multi-card Ascend 950DT SHMEM worker process for ATK executor (ABI v6).

Zero deprecated environment variables: scheduling, multiroot, cache budget, and
virtual local world parameters pass explicitly via _FlashKdaCpSessionConfig / private session API.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import fla_npu.cp as fla_cp
from fla_npu.cp import session as sess_mod

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flash_kda_cp_fwd_cpu import configure_cpu_threads, make_kda_cp_inputs, parse_cu_seqlens, parse_dtype

_LIBC = ctypes.CDLL(None)


def _flush_stdio() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        _LIBC.fflush(None)
    except Exception:  # noqa: BLE001
        pass


def _make_local_npu_inputs(spec: dict[str, Any], rank: int, world: int, dev: torch.device) -> dict[str, Any]:
    """Fast deterministic rank-local NPU input generator for perf_sweep (avoids T_global CPU RAM)."""
    t_local = int(spec["T_local"])
    t_global = t_local * world
    qk_heads = int(spec["H"])
    v_heads = int(spec.get("HV", qk_heads))
    layout = str(spec.get("layout", "TND"))
    view_mode = str(spec.get("view_mode", "contig"))
    gate_mean = float(spec.get("gate_mean", -6.0))
    gate_std = float(spec.get("gate_std", 0.5))
    slow_mixed = bool(spec.get("slow_mixed", False))
    v_scale = float(spec.get("v_scale", 0.5))
    nz = bool(spec.get("nz", spec.get("nonzero_gate_params", False)))
    seed = int(spec.get("seed", 4001))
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
    svf = bool(spec.get("svf", spec.get("state_v_first", False)))

    # Generate on NPU with deterministic per-rank seed.
    gen = torch.Generator(device=dev).manual_seed(seed * 131 + rank * 17 + 1)
    qk_scale = 0.5 if use_qk_l2norm else 0.088
    q_tnd = (torch.randn((t_local, qk_heads, 128), generator=gen, device=dev, dtype=torch.float32) * qk_scale).to(torch.bfloat16)
    k_tnd = (torch.randn((t_local, qk_heads, 128), generator=gen, device=dev, dtype=torch.float32) * qk_scale).to(torch.bfloat16)
    v_tnd = (torch.randn((t_local, v_heads, 128), generator=gen, device=dev, dtype=torch.float32) * v_scale).to(torch.bfloat16)
    g_tnd = torch.randn((t_local, v_heads, 128), generator=gen, device=dev, dtype=torch.float32) * gate_std + gate_mean
    if slow_mixed:
        g_tnd[:, 0::2, :] = -8.0 + 0.4 * torch.randn((t_local, (v_heads + 1) // 2, 128), generator=gen, device=dev)
        g_tnd[:, 1::2, :] = -1.0 + 0.5 * torch.randn((t_local, v_heads // 2, 128), generator=gen, device=dev)
    if not use_gate_in_kernel:
        g_tnd = -g_tnd.abs().clamp(min=1e-3, max=8.0)
    g_tnd = g_tnd.to(gate_dtype)
    if use_beta_sigmoid:
        b_tnd = (torch.randn((t_local, v_heads), generator=gen, device=dev, dtype=torch.float32) * 0.5 - 1.0).to(beta_dtype)
    else:
        b_tnd = torch.sigmoid(torch.randn((t_local, v_heads), generator=gen, device=dev, dtype=torch.float32) * 0.5 - 1.0).to(beta_dtype)

    if use_gate_in_kernel:
        g_shared = torch.Generator(device="cpu").manual_seed(seed + 777)
        if nz:
            al = (torch.randn((v_heads,), generator=g_shared, dtype=torch.float32) * 0.25 - 0.1).to(dev).contiguous()
            db = (torch.randn((v_heads * 128,), generator=g_shared, dtype=torch.float32) * 0.3).to(dev).contiguous()
        else:
            al = torch.zeros((v_heads,), dtype=torch.float32, device=dev)
            db = torch.zeros((v_heads * 128,), dtype=torch.float32, device=dev)
    else:
        al = None
        db = None

    init_st = None
    has_init = None
    if bool(spec.get("initial_state", False)):
        n_segs = len(cu_global) - 1
        g_init = torch.Generator(device="cpu").manual_seed(seed + 999)
        st = (torch.randn((n_segs, v_heads, 128, 128), generator=g_init, dtype=torch.float32) * 0.1)
        if svf:
            st = st.transpose(-1, -2)
        init_st = st.contiguous().to(dev)
        mask = spec.get("initial_state_mask")
        if mask is not None:
            has_init = torch.tensor([bool(x) for x in mask], dtype=torch.bool, device=dev)

    ql = _make_view(q_tnd, layout, view_mode, dev)
    kl = _make_view(k_tnd, layout, view_mode, dev)
    vl = _make_view(v_tnd, layout, view_mode, dev)
    gl = _make_view(g_tnd, layout, view_mode, dev)
    bl = _make_view(b_tnd, layout, view_mode, dev, is_beta=True)
    del q_tnd, k_tnd, v_tnd, g_tnd, b_tnd
    return {
        "ql": ql, "kl": kl, "vl": vl, "gl": gl, "bl": bl,
        "al": al, "db": db, "init_st": init_st, "has_init": has_init,
        "cu_global": cu_global, "T_local": t_local, "layout": layout,
        "scale": float(spec.get("scale", 128.0 ** -0.5)),
        "use_qk_l2norm": use_qk_l2norm,
        "use_gate_in_kernel": use_gate_in_kernel,
        "use_beta_sigmoid": use_beta_sigmoid,
        "safe_gate": safe_gate,
        "lower_bound": lower_bound,
        "output_final_state": bool(spec.get("output_final_state", True)),
        "return_intermediate_states": bool(spec.get("return_intermediate_states", False)),
        "save_training": bool(spec.get("save_training", False)),
        "disable_recompute": bool(spec.get("disable_recompute", False)),
        "state_v_first": svf,
    }


def _bit_exact_and_finite(res1: Any, res2: Any) -> tuple[bool, float]:
    all_finite = True
    det_max = 0.0
    for fname in res1._fields:
        v1 = getattr(res1, fname)
        v2 = getattr(res2, fname)
        if v1 is None and v2 is None:
            continue
        if (v1 is None) != (v2 is None):
            return False, float("inf")
        t1 = v1.detach()
        t2 = v2.detach()
        if t1.is_floating_point():
            if not (torch.isfinite(t1).all().item() and torch.isfinite(t2).all().item()):
                all_finite = False
        if t1.dtype == torch.bfloat16:
            eq = bool(torch.equal(t1.view(torch.uint16), t2.view(torch.uint16)))
        elif t1.dtype == torch.float32:
            eq = bool(torch.equal(t1.view(torch.uint32), t2.view(torch.uint32)))
        else:
            eq = bool(torch.equal(t1, t2))
        if not eq:
            d = float((t1.float() - t2.float()).abs().max().item())
            det_max = max(det_max, d, 1e-30)
    return all_finite, det_max


def _percentile(values: list[float], pct: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])


def _place_contig(t: torch.Tensor, layout: str, device: torch.device, *, is_beta: bool = False) -> torch.Tensor:
    t = t.to(device)
    if layout == "TND":
        return t.contiguous()
    if layout == "BSND":
        return t.unsqueeze(0).contiguous()
    if layout == "BNSD":
        return (t.permute(1, 0) if is_beta else t.permute(1, 0, 2)).unsqueeze(0).contiguous()
    if layout == "NTD":
        return (t.permute(1, 0) if is_beta else t.permute(1, 0, 2)).contiguous()
    raise ValueError(f"Unsupported layout: {layout}")


def _make_view(
    t_tnd: torch.Tensor, layout: str, view_mode: str, device: torch.device, *, is_beta: bool = False
) -> torch.Tensor:
    """Format local TND slice into requested layout with optional non-contiguous strided view."""
    if view_mode == "contig":
        return _place_contig(t_tnd, layout, device, is_beta=is_beta)
    if view_mode == "transpose":
        # Create contiguous tensor in swapped (H, T) orientation and transpose into target layout.
        x = t_tnd.to(device)
        if layout == "TND":
            return (x.permute(1, 0).contiguous().transpose(0, 1) if is_beta
                    else x.permute(1, 0, 2).contiguous().transpose(0, 1))
        if layout == "NTD":
            return x.contiguous().transpose(0, 1)
        if layout == "BSND":
            return (x.permute(1, 0).unsqueeze(0).contiguous().transpose(1, 2) if is_beta
                    else x.permute(1, 0, 2).unsqueeze(0).contiguous().transpose(1, 2))
        if layout == "BNSD":
            return x.unsqueeze(0).contiguous().transpose(1, 2)
        raise ValueError(f"Unsupported layout: {layout}")
    if view_mode == "qkv_split":
        # Pack into a wider fused head buffer (simulating fused QKV projection split) and slice.
        base = _place_contig(t_tnd, layout, device, is_beta=is_beta)
        head_axis = {"BNSD": 1, "BSND": 2, "TND": 1, "NTD": 0}[layout]
        pad_shape = list(base.shape)
        pad_shape[head_axis] = base.shape[head_axis] * 3 + 2
        fused = torch.full(pad_shape, 3.25, dtype=base.dtype, device=device)
        idx = [slice(None)] * base.ndim
        idx[head_axis] = slice(1, 1 + base.shape[head_axis])
        fused[tuple(idx)] = base
        view = fused[tuple(idx)]
        return view
    raise ValueError(f"Unsupported view_mode: {view_mode}")


def _unformat_out(out: torch.Tensor, layout: str) -> torch.Tensor:
    # flash_kda_cp returns token-major out: [T, HV, 128] for TND/NTD, [1, T, HV, 128] for BSND/BNSD.
    if layout in ("TND", "NTD"):
        return out.contiguous()
    if layout in ("BSND", "BNSD"):
        return out[0].contiguous()
    raise ValueError(f"Unsupported layout: {layout}")


def _recv_line(conn: socket.socket) -> str:
    buf = bytearray()
    while True:
        chunk = conn.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
        if b"\n" in chunk:
            break
    return buf.decode("utf-8").strip()


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _session_key_from_spec(spec: dict[str, Any], world: int) -> tuple[Any, ...]:
    hv = int(spec.get("HV", spec["H"]))
    cap = 64 if hv <= 64 else 128
    exchange_mode = str(spec.get("exchange_mode", "hierarchical_scan"))
    multiroot = spec.get("multiroot", None)
    if multiroot is not None:
        multiroot = bool(multiroot)
    max_cache_mb = spec.get("max_cache_mb", None)
    if max_cache_mb is not None:
        max_cache_mb = int(max_cache_mb)
    mr_2wave = bool(spec.get("mr_2wave", False))
    mr_force = bool(spec.get("mr_force", False))
    force_fast_scan = bool(spec.get("force_fast_scan", False))
    strict_agree = bool(spec.get("strict_agree", False))
    virtual_k = spec.get("_virtual_local_world_size", spec.get("virtual_local_world_size", None))
    if virtual_k is not None:
        virtual_k = int(virtual_k)
        if virtual_k == world:
            virtual_k = None
    engine = spec.get("engine", None)
    return (
        cap, exchange_mode, multiroot, max_cache_mb,
        mr_2wave, mr_force, force_fast_scan, strict_agree, virtual_k, engine,
    )


def main() -> None:
    configure_cpu_threads(8)

    parser = argparse.ArgumentParser()
    parser.add_argument("--cards", type=int, nargs="+", required=True)
    parser.add_argument("--ctrl-port", type=int, required=True)
    parser.add_argument("--owner-pid", type=int, default=0)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert len(args.cards) == world

    device_index = rank if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") else args.cards[rank]
    torch.npu.set_device(device_index)
    dev = torch.device("npu", device_index)

    dist.init_process_group(backend="gloo")
    cp_group = dist.group.WORLD

    sessions: dict[tuple[Any, ...], Any] = {}

    def get_session(spec: dict[str, Any]):
        skey = _session_key_from_spec(spec, world)
        if skey not in sessions:
            # Single active SHMEM session per rank process: cleanly close previous before switching.
            for old_sess in list(sessions.values()):
                old_sess.close()
            sessions.clear()
            (
                cap, exchange_mode, multiroot, max_cache_mb,
                mr_2wave, mr_force, force_fast_scan, strict_agree, virtual_k, engine,
            ) = skey
            cfg = sess_mod._FlashKdaCpSessionConfig(
                exchange_mode=exchange_mode,
                multiroot=multiroot,
                mr_2wave=mr_2wave,
                mr_force=mr_force,
                force_fast_scan=force_fast_scan,
            )
            kwargs: dict[str, Any] = dict(
                cp_group=cp_group,
                num_heads=cap,
                engine=engine,
                max_cache_mb=max_cache_mb,
                strict_agree=strict_agree,
                config=cfg,
            )
            if virtual_k is not None:
                sessions[skey] = sess_mod._create_flash_kda_cp_session(
                    **kwargs, _virtual_local_world_size=virtual_k
                )
            else:
                sessions[skey] = sess_mod._create_flash_kda_cp_session(**kwargs)
        return sessions[skey]

    srv = None
    if rank == 0:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", args.ctrl_port))
        srv.listen(4)
        srv.settimeout(2.0)

    try:
        while True:
            conn = None
            req_list: list[Any] = [None]
            if rank == 0:
                while True:
                    try:
                        conn, _ = srv.accept()
                        conn.settimeout(30.0)
                        line = _recv_line(conn)
                        req_list[0] = json.loads(line) if line else {"cmd": "stop"}
                        break
                    except socket.timeout:
                        if not _pid_alive(args.owner_pid):
                            req_list[0] = {"cmd": "stop"}
                            break
            dist.broadcast_object_list(req_list, src=0, group=cp_group)
            req = req_list[0]
            if not req or req.get("cmd") == "stop":
                if conn is not None:
                    try:
                        conn.sendall(b'{"status":"stopped"}\n')
                    except OSError:
                        pass
                    conn.close()
                break

            cmd = req.get("cmd", "run")
            spec = req["spec"]
            if cmd == "perf_sweep":
                try:
                    t_local = int(spec["T_local"])
                    iters = int(req.get("iters") or (6 if t_local >= 32768 else 10))
                    inp = _make_local_npu_inputs(spec, rank, world, dev)
                    sess = get_session(spec)
                    cu = torch.tensor(inp["cu_global"], dtype=torch.int32)
                    ctx = fla_cp.build_flash_kda_cp_context(cu.to(dev), session=sess, cu_seqlens_cpu=cu)
                    ql, kl, vl, gl, bl = inp["ql"], inp["kl"], inp["vl"], inp["gl"], inp["bl"]
                    al, db, init_st, has_init = inp["al"], inp["db"], inp["init_st"], inp["has_init"]
                    layout = inp["layout"]
                    save_training = inp["save_training"]
                    disable_recompute = inp["disable_recompute"]
                    return_intermediate = inp["return_intermediate_states"]
                    svf = inp["state_v_first"]

                    def _run_sweep_once():
                        if save_training:
                            q_in = ql.detach().requires_grad_(True)
                            return fla_cp.flash_kda_cp(
                                q_in, kl, vl, gl, bl, cp_context=ctx, A_log=al, dt_bias=db,
                                initial_state=init_st, has_initial_state=has_init,
                                scale=inp["scale"], layout=layout,
                                use_qk_l2norm_in_kernel=inp["use_qk_l2norm"],
                                use_gate_in_kernel=inp["use_gate_in_kernel"],
                                use_beta_sigmoid_in_kernel=inp["use_beta_sigmoid"],
                                safe_gate=inp["safe_gate"], lower_bound=inp["lower_bound"],
                                output_final_state=inp["output_final_state"],
                                return_intermediate_states=return_intermediate,
                                disable_recompute=disable_recompute,
                                state_v_first=svf,
                            )
                        with torch.inference_mode():
                            return fla_cp.flash_kda_cp(
                                ql, kl, vl, gl, bl, cp_context=ctx, A_log=al, dt_bias=db,
                                initial_state=init_st, has_initial_state=has_init,
                                scale=inp["scale"], layout=layout,
                                use_qk_l2norm_in_kernel=inp["use_qk_l2norm"],
                                use_gate_in_kernel=inp["use_gate_in_kernel"],
                                use_beta_sigmoid_in_kernel=inp["use_beta_sigmoid"],
                                safe_gate=inp["safe_gate"], lower_bound=inp["lower_bound"],
                                output_final_state=inp["output_final_state"],
                                return_intermediate_states=return_intermediate,
                                disable_recompute=False,
                                state_v_first=svf,
                            )

                    # Phase 1: 2-round Warmup + TRACE_KEY=1 + finite + det==0.0 check
                    os.environ["FLA_NPU_KCP_TRACE_KEY"] = "1"
                    dist.barrier(group=cp_group)
                    if rank == 0:
                        sys.stderr.write(f"=== ATK_CASE_START {spec['name']} ===\n")
                        _flush_stdio()
                    dist.barrier(group=cp_group)
                    res1 = _run_sweep_once()
                    torch.npu.synchronize()
                    res2 = _run_sweep_once()
                    torch.npu.synchronize()
                    local_finite, local_det = _bit_exact_and_finite(res1, res2)
                    del res1, res2
                    sess.check_completion()
                    _flush_stdio()
                    os.environ.pop("FLA_NPU_KCP_TRACE_KEY", None)
                    dist.barrier(group=cp_group)
                    if rank == 0:
                        sys.stderr.write(f"=== ATK_CASE_END {spec['name']} ===\n")
                        _flush_stdio()
                    dist.barrier(group=cp_group)

                    fin_t = torch.tensor([1 if local_finite else 0], dtype=torch.int64)
                    dist.all_reduce(fin_t, op=dist.ReduceOp.MIN, group=cp_group)
                    all_finite = bool(fin_t.item() == 1)
                    det_t = torch.tensor([local_det], dtype=torch.float64)
                    dist.all_reduce(det_t, op=dist.ReduceOp.MAX, group=cp_group)
                    det_max = float(det_t.item())

                    # Phase 2: Formal b2b timing (TRACE OFF, PROFILER OFF)
                    # 1 extra silent warmup with trace OFF, then barrier + 1 lead-in + iters b2b timed
                    w_out = _run_sweep_once()
                    del w_out
                    torch.npu.synchronize()
                    torch.npu.reset_peak_memory_stats(dev)
                    dist.barrier(group=cp_group)

                    lead = _run_sweep_once()
                    del lead
                    evs = [
                        (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                        for _ in range(iters)
                    ]
                    for ev0, ev1 in evs:
                        ev0.record()
                        r_out = _run_sweep_once()
                        ev1.record()
                        del r_out
                    torch.npu.synchronize()
                    sess.check_completion()

                    rank_us = [float(ev0.elapsed_time(ev1)) * 1000.0 for ev0, ev1 in evs]
                    peak_mb = float(torch.npu.max_memory_allocated(dev)) / (1024.0 * 1024.0)

                    all_rank_us: list[Any] = [None] * world
                    dist.all_gather_object(all_rank_us, rank_us, group=cp_group)
                    peak_t = torch.tensor([peak_mb], dtype=torch.float64)
                    dist.all_reduce(peak_t, op=dist.ReduceOp.MAX, group=cp_group)
                    max_peak_mb = float(peak_t.item())

                    del ql, kl, vl, gl, bl, al, db, init_st, has_init, inp, ctx
                    torch.npu.empty_cache()

                    if rank == 0:
                        iter_max = [max(all_rank_us[r][i] for r in range(world)) for i in range(iters)]
                        per_rank_med = [float(statistics.median(all_rank_us[r])) for r in range(world)]
                        r0_us = per_rank_med[0]
                        last_us = per_rank_med[-1]
                        mid_max_us = max(per_rank_med[1:-1]) if world > 2 else max(r0_us, last_us)
                        resp = {
                            "status": "ok",
                            "finite": all_finite,
                            "det": det_max,
                            "iters": iters,
                            "median_us": round(float(statistics.median(iter_max)), 2),
                            "p90_us": round(float(_percentile(iter_max, 90.0)), 2),
                            "min_us": round(float(min(iter_max)), 2),
                            "max_us": round(float(max(iter_max)), 2),
                            "r0_us": round(r0_us, 2),
                            "mid_max_us": round(mid_max_us, 2),
                            "last_us": round(last_us, 2),
                            "per_rank_med_us": [round(x, 2) for x in per_rank_med],
                            "peak_hbm_mb": round(max_peak_mb, 1),
                        }
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                        conn.close()
                except Exception as exc:  # noqa: BLE001
                    os.environ.pop("FLA_NPU_KCP_TRACE_KEY", None)
                    torch.npu.empty_cache()
                    if rank == 0 and conn is not None:
                        conn.sendall((json.dumps({"status": "err", "error": repr(exc)}) + "\n").encode("utf-8"))
                        conn.close()
                continue

            out_file = req["out_file"]
            check_det = bool(req.get("check_det", False))
            try:
                inp = make_kda_cp_inputs(spec)
                t_local = inp["T_local"]
                lo, hi = rank * t_local, (rank + 1) * t_local
                layout = inp["layout"]
                view_mode = inp["view_mode"]
                save_training = inp["save_training"]
                disable_recompute = inp["disable_recompute"]
                return_intermediate = inp["return_intermediate_states"]
                svf = inp["state_v_first"]

                sess = get_session(spec)
                cu = torch.tensor(inp["cu_global"], dtype=torch.int32)
                ctx = fla_cp.build_flash_kda_cp_context(cu.to(dev), session=sess, cu_seqlens_cpu=cu)

                ql = _make_view(inp["q"][lo:hi], layout, view_mode, dev)
                kl = _make_view(inp["k"][lo:hi], layout, view_mode, dev)
                vl = _make_view(inp["v"][lo:hi], layout, view_mode, dev)
                gl = _make_view(inp["g"][lo:hi], layout, view_mode, dev)
                bl = _make_view(inp["beta"][lo:hi], layout, view_mode, dev, is_beta=True)
                al = None if inp["A_log"] is None else inp["A_log"].to(dev).contiguous()
                db = None if inp["dt_bias"] is None else inp["dt_bias"].to(dev).contiguous()

                init_st = None
                has_init = None
                if inp["initial_state_kv"] is not None:
                    st = inp["initial_state_kv"]
                    if svf:
                        st = st.transpose(-1, -2)
                    init_st = st.contiguous().to(dev)
                    if inp["has_initial_state"] is not None:
                        has_init = inp["has_initial_state"].to(dev).contiguous()

                def _run_once():
                    if save_training:
                        q_in = ql.detach().requires_grad_(True)
                        return fla_cp.flash_kda_cp(
                            q_in, kl, vl, gl, bl, cp_context=ctx, A_log=al, dt_bias=db,
                            initial_state=init_st, has_initial_state=has_init,
                            scale=inp["scale"], layout=layout,
                            use_qk_l2norm_in_kernel=inp["use_qk_l2norm"],
                            use_gate_in_kernel=inp["use_gate_in_kernel"],
                            use_beta_sigmoid_in_kernel=inp["use_beta_sigmoid"],
                            safe_gate=inp["safe_gate"], lower_bound=inp["lower_bound"],
                            output_final_state=inp["output_final_state"],
                            return_intermediate_states=return_intermediate,
                            disable_recompute=disable_recompute,
                            state_v_first=svf,
                        )
                    with torch.inference_mode():
                        return fla_cp.flash_kda_cp(
                            ql, kl, vl, gl, bl, cp_context=ctx, A_log=al, dt_bias=db,
                            initial_state=init_st, has_initial_state=has_init,
                            scale=inp["scale"], layout=layout,
                            use_qk_l2norm_in_kernel=inp["use_qk_l2norm"],
                            use_gate_in_kernel=inp["use_gate_in_kernel"],
                            use_beta_sigmoid_in_kernel=inp["use_beta_sigmoid"],
                            safe_gate=inp["safe_gate"], lower_bound=inp["lower_bound"],
                            output_final_state=inp["output_final_state"],
                            return_intermediate_states=return_intermediate,
                            disable_recompute=False,
                            state_v_first=svf,
                        )

                dist.barrier(group=cp_group)
                if rank == 0:
                    sys.stderr.write(f"=== ATK_CASE_START {spec['name']} ===\n")
                    sys.stderr.flush()
                res = _run_once()
                torch.npu.synchronize()

                det_max = 0.0
                if check_det:
                    res2 = _run_once()
                    torch.npu.synchronize()
                    for fname in res._fields:
                        v1 = getattr(res, fname)
                        v2 = getattr(res2, fname)
                        if v1 is None and v2 is None:
                            continue
                        if (v1 is None) != (v2 is None):
                            det_max = float("inf")
                            continue
                        t1 = v1.detach().cpu()
                        t2 = v2.detach().cpu()
                        d = float((t1.float() - t2.float()).abs().max().item())
                        if d > det_max:
                            det_max = d
                        if t1.dtype == torch.bfloat16 and not torch.equal(t1.view(torch.uint16), t2.view(torch.uint16)):
                            det_max = max(det_max, 1e-30)
                        elif t1.dtype == torch.float32 and not torch.equal(t1.view(torch.uint32), t2.view(torch.uint32)):
                            det_max = max(det_max, 1e-30)
                    det_t = torch.tensor([det_max], dtype=torch.float64)
                    dist.all_reduce(det_t, op=dist.ReduceOp.MAX, group=cp_group)
                    det_max = float(det_t.item())

                sess.check_completion()
                if rank == 0:
                    sys.stderr.write(f"=== ATK_CASE_END {spec['name']} ===\n")
                    sys.stderr.flush()

                local_fields: dict[str, torch.Tensor] = {}
                for fname in res._fields:
                    val = getattr(res, fname)
                    if val is not None:
                        t_cpu = val.detach().cpu()
                        if fname == "out":
                            t_cpu = _unformat_out(t_cpu, layout)
                        local_fields[fname] = t_cpu

                gathered = [None] * world
                dist.all_gather_object(gathered, local_fields, group=cp_group)

                if rank == 0:
                    outs = []
                    field_names = []
                    for fname in res._fields:
                        if fname not in gathered[0]:
                            continue
                        parts = [g[fname] for g in gathered]
                        outs.append(
                            torch.cat(parts, dim=0 if fname in ("out", "final_state", "H0", "h") else 2)
                        )
                        field_names.append(fname)
                    torch.save(tuple(outs), out_file)
                    resp = {"status": "ok", "det": det_max, "field_names": field_names}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                    conn.close()
            except Exception as exc:  # noqa: BLE001
                if rank == 0 and conn is not None:
                    conn.sendall((json.dumps({"status": "err", "error": repr(exc)}) + "\n").encode("utf-8"))
                    conn.close()
    finally:
        if srv is not None:
            srv.close()
        for sess in sessions.values():
            try:
                sess.close()
            except Exception:  # noqa: BLE001
                pass
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
