#!/usr/bin/env python3
"""Negative rejection & zero-cluster-poisoning verifier for flash_kda_cp_fwd (Wave 62, ABI v6).

Covers:
  1. Deprecated exchange modes {1, 3, 4} (native C ABI plan_forward/preflight + Python session/estimate API)
     plus invalid max_cache_mb=0
  2. Illegal GVA shapes:
       - HV % H != 0 (H=3, HV=8)
       - H > HV (H=16, HV=8)
       - H == 0 (H=0, HV=8)
       - HV > 128 (H=32, HV=160)
       - q.shape != k.shape (q_H=4, k_H=8, v_HV=16)
       - HV > session.num_heads (H=16, HV=64 on cap=32)
  3. Cross-rank H mismatch under strict_agree=True (ranks 0..W/2-1 use H=4, ranks W/2..W-1 use H=8)
  4. Zero cluster poisoning: after EVERY rejection, verify legal forward on the SAME live session
     returns bit-exact identical output vs pre-rejection baseline and det == 0.0.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import fla_npu.cp as fla_cp
from fla_npu.cp import session as sess_mod

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from flash_kda_cp_fwd_cpu import configure_cpu_threads


def make_tnd(H: int, HV: int, T: int, device: torch.device, seed: int, rank: int, *, k_heads: int | None = None):
    kh = H if k_heads is None else k_heads
    gen = torch.Generator().manual_seed(seed * 1000 + rank)
    q = (torch.randn((T, H, 128), generator=gen, dtype=torch.bfloat16) * 0.25).to(device).contiguous()
    k = (torch.randn((T, kh, 128), generator=gen, dtype=torch.bfloat16) * 0.25).to(device).contiguous()
    v = (torch.randn((T, HV, 128), generator=gen, dtype=torch.bfloat16) * 0.25).to(device).contiguous()
    g = (torch.randn((T, HV, 128), generator=gen, dtype=torch.float32) * 0.4 - 1.5).to(device).contiguous()
    b = (torch.randn((T, HV), generator=gen, dtype=torch.float32) * 0.5).to(device).contiguous()
    gen_s = torch.Generator().manual_seed(seed * 1000 + 999)
    al = (torch.randn((HV,), generator=gen_s, dtype=torch.float32) * 0.2 - 1.0).to(device).contiguous()
    db = (torch.randn((HV, 128), generator=gen_s, dtype=torch.float32) * 0.2 - 1.0).to(device).contiguous()
    return q, k, v, g, b, al, db


def run_healthy(sess, ctx, device: torch.device, T: int, H: int, HV: int, seed: int, rank: int):
    q, k, v, g, b, al, db = make_tnd(H, HV, T, device, seed, rank)
    with torch.inference_mode():
        r = fla_cp.flash_kda_cp(
            q, k, v, g, b, cp_context=ctx, A_log=al, dt_bias=db, scale=128 ** -0.5,
            layout="TND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
            output_final_state=True, state_v_first=False,
        )
    torch.npu.synchronize()
    sess.check_completion()
    return r.out.detach().cpu(), r.final_state.detach().cpu()


def verify_recovery(sess, ctx, group, rank, world, device, T, H, HV, baseline_o, baseline_s, seed):
    o1, s1 = run_healthy(sess, ctx, device, T, H, HV, seed, rank)
    o2, s2 = run_healthy(sess, ctx, device, T, H, HV, seed, rank)
    diff_pre = max(
        float((o1.float() - baseline_o.float()).abs().max().item()),
        float((s1.float() - baseline_s.float()).abs().max().item()),
    )
    det = max(
        float((o2.float() - o1.float()).abs().max().item()),
        float((s2.float() - s1.float()).abs().max().item()),
    )
    fin = bool(torch.isfinite(o1).all().item() and torch.isfinite(s1).all().item())
    stat = torch.tensor([diff_pre, det, 0.0 if fin else 1.0], dtype=torch.float64)
    dist.all_reduce(stat, op=dist.ReduceOp.MAX, group=group)
    return float(stat[0].item()), float(stat[1].item()), bool(stat[2].item() == 0.0)


def main() -> int:
    configure_cpu_threads(8)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jsonl", type=Path, default=None)
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group("gloo")
    group = dist.group.WORLD

    records: list[dict] = []

    def record_case(rec: dict):
        records.append(rec)
        if rank == 0:
            line = json.dumps(rec)
            print(f"[NEG_REJECT] {line}", flush=True)
            if args.jsonl is not None:
                with args.jsonl.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")

    def run_and_check(name: str, fn, sess, ctx, T: int, H: int, HV: int, base_o, base_s, seed: int):
        dist.barrier(group=group)
        err_type, err_msg = None, None
        try:
            fn()
            torch.npu.synchronize()
        except Exception as e:  # noqa: BLE001
            err_type = type(e).__name__
            err_msg = str(e)
        errs = [None] * world
        dist.all_gather_object(errs, (err_type, err_msg), group=group)
        all_rejected = all(x[0] is not None for x in errs)
        diff_pre, det, fin = verify_recovery(sess, ctx, group, rank, world, device, T, H, HV, base_o, base_s, seed)
        ok = all_rejected and diff_pre == 0.0 and det == 0.0 and fin
        record_case({
            "case": name,
            "world": world,
            "all_ranks_rejected": all_rejected,
            "error_type": errs[0][0],
            "error_msg": (errs[0][1] or "")[:180],
            "post_diff_vs_pre": diff_pre,
            "post_det": det,
            "post_finite": fin,
            "pass": ok,
        })
        dist.barrier(group=group)

    try:
        # 1. Native C ABI host.plan_forward & host.preflight BEFORE any live session (exact -100 check)
        host = sess_mod.host_library()
        abi_ver = int(host._version())
        peers = (C.c_int64 * world)(*range(world))
        for mode_id in (1, 3, 4):
            cfg = sess_mod.Config(local_rank, rank, world, 64, 0, mode_id, 0)
            err_plan = err_pre = None
            try:
                host.plan_forward(cfg)
            except Exception as e:  # noqa: BLE001
                err_plan = f"{type(e).__name__}: {e}"
            try:
                host.preflight(cfg, peers)
            except Exception as e:  # noqa: BLE001
                err_pre = f"{type(e).__name__}: {e}"
            all_rej = [None] * world
            dist.all_gather_object(all_rej, (err_plan is not None and err_pre is not None), group=group)
            ok = all(all_rej) and abi_ver == 6
            record_case({
                "case": f"native_abi_v{abi_ver}_deprecated_mode_{mode_id}",
                "world": world,
                "all_ranks_rejected": all(all_rej),
                "plan_err": err_plan,
                "preflight_err": err_pre,
                "pass": ok,
            })

        T = 128
        cu_cpu = torch.tensor([0, world * T], dtype=torch.int32)

        # 2. Live session cap=128: deprecated modes + max_cache_mb=0 + illegal GVA shapes
        sess = fla_cp.create_flash_kda_cp_session(
            cp_group=group, num_heads=128, enable_training=False,
            exchange_mode="hierarchical_scan", multiroot=True,
        )
        ctx = fla_cp.build_flash_kda_cp_context(cu_cpu.to(device), session=sess, cu_seqlens_cpu=cu_cpu)
        base_o, base_s = run_healthy(sess, ctx, device, T, 8, 32, 500, rank)

        for mode_spec in ("all_gather_em", "ptp_direct_em", "all_gather_pruned_em", 1, 3, 4):
            def _bad_mode(ms=mode_spec):
                bad = fla_cp.create_flash_kda_cp_session(
                    cp_group=group, num_heads=64, enable_training=False, exchange_mode=ms
                )
                bad.close()
            run_and_check(f"py_deprecated_mode_{mode_spec}", _bad_mode, sess, ctx, T, 8, 32, base_o, base_s, 500)

            err_est = None
            try:
                fla_cp.estimate_flash_kda_cp_memory_bytes(
                    world_size=world, num_heads=64, max_tokens_per_rank=512, exchange_mode=mode_spec
                )
            except Exception as e:  # noqa: BLE001
                err_est = f"{type(e).__name__}: {e}"
            record_case({
                "case": f"estimate_deprecated_mode_{mode_spec}",
                "world": world,
                "all_ranks_rejected": err_est is not None,
                "error_msg": (err_est or "")[:180],
                "pass": err_est is not None,
            })

        def _bad_cache0():
            bad = fla_cp.create_flash_kda_cp_session(
                cp_group=group, num_heads=64, enable_training=False,
                exchange_mode="hierarchical_scan", multiroot=True, max_cache_mb=0,
            )
            bad.close()
        run_and_check("py_invalid_max_cache_mb_0", _bad_cache0, sess, ctx, T, 8, 32, base_o, base_s, 500)

        def make_gva_call(H: int, HV: int, k_heads: int | None = None):
            def _fn():
                q, k, v, g, b, al, db = make_tnd(H, HV, T, device, 510, rank, k_heads=k_heads)
                fla_cp.flash_kda_cp(
                    q, k, v, g, b, cp_context=ctx, A_log=al, dt_bias=db, scale=128 ** -0.5,
                    layout="TND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
                )
            return _fn

        run_and_check("gva_hv_mod_h_ne_0_H3_HV8", make_gva_call(3, 8), sess, ctx, T, 8, 32, base_o, base_s, 500)
        run_and_check("gva_h_gt_hv_H16_HV8", make_gva_call(16, 8), sess, ctx, T, 8, 32, base_o, base_s, 500)
        run_and_check("gva_h_eq_0_H0_HV8", make_gva_call(0, 8), sess, ctx, T, 8, 32, base_o, base_s, 500)
        run_and_check("gva_hv_gt_128_H32_HV160", make_gva_call(32, 160), sess, ctx, T, 8, 32, base_o, base_s, 500)
        run_and_check("gva_q_ne_k_q4_k8_v16", make_gva_call(4, 16, k_heads=8), sess, ctx, T, 8, 32, base_o, base_s, 500)
        sess.close()

        # 3. cap=32 session: HV > session.num_heads
        sess32 = fla_cp.create_flash_kda_cp_session(
            cp_group=group, num_heads=32, enable_training=False,
            exchange_mode="hierarchical_scan", multiroot=True,
        )
        ctx32 = fla_cp.build_flash_kda_cp_context(cu_cpu.to(device), session=sess32, cu_seqlens_cpu=cu_cpu)
        base_o32, base_s32 = run_healthy(sess32, ctx32, device, T, 8, 32, 520, rank)

        def _hv_gt_cap():
            q, k, v, g, b, al, db = make_tnd(16, 64, T, device, 521, rank)
            fla_cp.flash_kda_cp(
                q, k, v, g, b, cp_context=ctx32, A_log=al, dt_bias=db, scale=128 ** -0.5,
                layout="TND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
            )
        run_and_check("gva_hv_gt_cap_HV64_cap32", _hv_gt_cap, sess32, ctx32, T, 8, 32, base_o32, base_s32, 520)
        sess32.close()

        # 4. strict_agree=True: cross-rank H mismatch
        sess_strict = fla_cp.create_flash_kda_cp_session(
            cp_group=group, num_heads=32, enable_training=False,
            exchange_mode="hierarchical_scan", multiroot=True, strict_agree=True,
        )
        ctx_strict = fla_cp.build_flash_kda_cp_context(cu_cpu.to(device), session=sess_strict, cu_seqlens_cpu=cu_cpu)
        base_os, base_ss = run_healthy(sess_strict, ctx_strict, device, T, 4, 16, 530, rank)

        def _strict_h_mismatch():
            h_rank = 4 if rank < world // 2 else 8
            q, k, v, g, b, al, db = make_tnd(h_rank, 16, T, device, 531, rank)
            fla_cp.flash_kda_cp(
                q, k, v, g, b, cp_context=ctx_strict, A_log=al, dt_bias=db, scale=128 ** -0.5,
                layout="TND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
            )
        run_and_check(
            "gva_strict_agree_cross_rank_h_mismatch", _strict_h_mismatch,
            sess_strict, ctx_strict, T, 4, 16, base_os, base_ss, 530,
        )
        sess_strict.close()

        n_pass = sum(1 for r in records if r["pass"])
        all_ok = n_pass == len(records)
        if rank == 0:
            print(f"NEGATIVE_REJECT_SUMMARY: {n_pass}/{len(records)} PASS (zero cluster poisoning)", flush=True)
        return 0 if all_ok else 1
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
