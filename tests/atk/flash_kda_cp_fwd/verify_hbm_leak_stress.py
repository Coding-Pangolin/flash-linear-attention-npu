#!/usr/bin/env python3
"""Multi-card HBM memory leak & stability stress test for flash_kda_cp_fwd (Wave 62, ABI v6).

Runs 80 consecutive rounds mixing:
  - Dynamic variable lengths (T_local in 32..768)
  - Unseen packed cu_seqlens every round (triggering _BoundsH2DPool 16-slot ring wrap & 64-entry LRU eviction)
  - GVA ratios G in {1, 2, 4}
  - Protocol switches (MR Normal k0, MR Direct k6, Flat k16, intermediate h k12, B2 inline window switches)
  - Mid-stress illegal GVA rejection + recovery (verifying zero leak & zero poisoning on error path)

Measures:
  - SHMEM heap via host.plan_forward (CP4 H=64 = 32 MiB, CP8 H=64 = 40 MiB) & actual HBM delta across session create
  - Per-rank torch.npu.memory_allocated / max_memory_allocated / memory_reserved / mem_get_info
    at baseline, warmup (round 10), mid (round 40), end (round 80), and post-close.
"""

from __future__ import annotations

import argparse
import gc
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


def _make_unseen_cu(t_local: int, world: int, round_idx: int, want_flat: bool) -> list[int]:
    tot = t_local * world
    if want_flat:
        # Short chains (max_chain <= 2) -> Flat (k16_flat)
        c1 = max(1, t_local - 1 - (round_idx % max(1, min(17, t_local - 1))))
        c2 = t_local + max(1, (round_idx * 7) % max(1, t_local - 1))
        c3 = 2 * t_local + max(1, (round_idx * 11) % max(1, t_local - 1))
        cuts = sorted({0, c1, c2, c3, tot})
        return [x for x in cuts if 0 <= x <= tot]
    # Spanning sequence + unique unseen small leading/trailing cuts -> MR (k0/k6/k12) with unique tuple every round!
    if t_local <= 32:
        return [0, tot]
    lead = 1 + (round_idx % (t_local - 2))
    # Segment [lead, tot) spans rank 0 through rank world-1 -> max_chain == world -> MR!
    return [0, lead, tot]


def _snap_mem(device: torch.device) -> dict[str, int]:
    torch.npu.synchronize()
    free_b, total_b = torch.npu.mem_get_info(device)
    return {
        "alloc": int(torch.npu.memory_allocated(device)),
        "max_alloc": int(torch.npu.max_memory_allocated(device)),
        "reserved": int(torch.npu.memory_reserved(device)),
        "free": int(free_b),
        "used_total": int(total_b - free_b),
    }


def main() -> int:
    configure_cpu_threads(8)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--jsonl", type=Path, default=None)
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group("gloo")
    group = dist.group.WORLD

    try:
        # 1. Verify ABI v6 SHMEM heap plan for both CP4 H=64 (32 MiB) and CP8 H=64 (40 MiB)
        host = sess_mod.host_library()
        abi_ver = int(host._version())
        plan_cur = host.plan_forward(sess_mod.Config(local_rank, rank, world, args.heads, 0, 6, 0))
        plan_cp4 = host.plan_forward(sess_mod.Config(local_rank, 0, 4, 64, 0, 6, 0))
        plan_cp8 = host.plan_forward(sess_mod.Config(local_rank, 0, 8, 64, 0, 6, 0))

        gc.collect()
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats(device)
        dist.barrier(group=group)
        mem_pre_sess = _snap_mem(device)

        sess = sess_mod._create_flash_kda_cp_session(
            cp_group=group,
            num_heads=args.heads,
            config=sess_mod._FlashKdaCpSessionConfig(
                exchange_mode="hierarchical_scan",
                multiroot=True,
            ),
        )
        dist.barrier(group=group)
        mem_post_sess = _snap_mem(device)
        sess_hbm_delta_mib = round((mem_pre_sess["free"] - mem_post_sess["free"]) / (1024 * 1024), 3)

        t_schedule = [32, 63, 64, 65, 97, 128, 193, 256, 384, 512, 768]
        gva_schedule = [(64, 64), (32, 64), (16, 64), (8, 32)]
        snapshots: dict[str, list[dict[str, int]]] = {}
        all_finite = True
        reject_recoveries = 0

        # Warm up peak workspace shape (T_local=768, HV=64, k12) once so steady-state drift measures pure leak.
        for warm_slot in (0, 3):
            cu_w = torch.tensor([0, 768 * world], dtype=torch.int32)
            ctx_w = fla_cp.build_flash_kda_cp_context(cu_w.to(device), session=sess, cu_seqlens_cpu=cu_w)
            qw = torch.randn((768, 64, 128), dtype=torch.bfloat16, device=device) * 0.25
            kw = torch.randn((768, 64, 128), dtype=torch.bfloat16, device=device) * 0.25
            vw = torch.randn((768, 64, 128), dtype=torch.bfloat16, device=device) * 0.25
            gw = torch.randn((768, 64, 128), dtype=torch.float32, device=device) * 0.4 - 1.5
            bw = torch.randn((768, 64), dtype=torch.float32, device=device) * 0.5
            alw = torch.zeros((64,), dtype=torch.float32, device=device)
            dbw = torch.zeros((64, 128), dtype=torch.float32, device=device)
            with torch.inference_mode():
                rw = fla_cp.flash_kda_cp(
                    qw, kw, vw, gw, bw, cp_context=ctx_w, A_log=alw, dt_bias=dbw, scale=128 ** -0.5,
                    layout="TND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
                    output_final_state=True, return_intermediate_states=(warm_slot == 3),
                )
            torch.npu.synchronize()
            sess.check_completion()
            del cu_w, ctx_w, qw, kw, vw, gw, bw, alw, dbw, rw
        gc.collect()
        torch.npu.reset_peak_memory_stats(device)

        for r_idx in range(1, args.rounds + 1):
            t_local = t_schedule[(r_idx * 3) % len(t_schedule)]
            H, HV = gva_schedule[r_idx % len(gva_schedule)]
            mode_slot = r_idx % 4  # 0: k0_mr, 1: k6_mr, 2: k16_flat, 3: k12_infer_h
            want_flat = (mode_slot == 2)
            cu_list = _make_unseen_cu(t_local, world, r_idx, want_flat=want_flat)
            cu_cpu = torch.tensor(cu_list, dtype=torch.int32)
            ctx = fla_cp.build_flash_kda_cp_context(cu_cpu.to(device), session=sess, cu_seqlens_cpu=cu_cpu)

            gen = torch.Generator().manual_seed(7000 + r_idx * 17 + rank)
            q = (torch.randn((t_local, H, 128), generator=gen, dtype=torch.bfloat16) * 0.25).to(device).contiguous()
            k = (torch.randn((t_local, H, 128), generator=gen, dtype=torch.bfloat16) * 0.25).to(device).contiguous()
            v = (torch.randn((t_local, HV, 128), generator=gen, dtype=torch.bfloat16) * 0.25).to(device).contiguous()
            g = (torch.randn((t_local, HV, 128), generator=gen, dtype=torch.float32) * 0.4 - 1.5).to(device).contiguous()
            b = (torch.randn((t_local, HV), generator=gen, dtype=torch.float32) * 0.5).to(device).contiguous()
            al = (torch.randn((HV,), generator=gen, dtype=torch.float32) * 0.2 - 1.0).to(device).contiguous()
            db = (torch.randn((HV, 128), generator=gen, dtype=torch.float32) * 0.2 - 1.0).to(device).contiguous()

            g_dir = None
            with torch.inference_mode():
                if mode_slot == 1:
                    g_dir = (-torch.nn.functional.softplus(g * 0.5 + 1.0) - 0.02).contiguous()
                    res = fla_cp.flash_kda_cp(
                        q, k, v, g_dir, b, cp_context=ctx, A_log=None, dt_bias=None, scale=128 ** -0.5,
                        layout="TND", use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                        use_beta_sigmoid_in_kernel=True, safe_gate=False, lower_bound=None,
                        output_final_state=True, return_intermediate_states=False,
                    )
                else:
                    res = fla_cp.flash_kda_cp(
                        q, k, v, g, b, cp_context=ctx, A_log=al, dt_bias=db, scale=128 ** -0.5,
                        layout="TND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                        use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
                        output_final_state=True, return_intermediate_states=(mode_slot == 3),
                    )
            torch.npu.synchronize()
            sess.check_completion()
            if not (torch.isfinite(res.out).all().item() and torch.isfinite(res.final_state).all().item()):
                all_finite = False

            # Mid-stress error-path rejection + recovery every 20 rounds
            if r_idx in (20, 40, 60):
                bad_q = torch.randn((t_local, 3, 128), dtype=torch.bfloat16, device=device)
                bad_k = torch.randn((t_local, 3, 128), dtype=torch.bfloat16, device=device)
                rejected = False
                try:
                    fla_cp.flash_kda_cp(
                        bad_q, bad_k, v, g, b, cp_context=ctx, A_log=al, dt_bias=db, scale=128 ** -0.5,
                        layout="TND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                        use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
                    )
                except ValueError:
                    rejected = True
                assert rejected, f"Round {r_idx}: illegal GVA H=3 HV={HV} was not rejected!"
                del bad_q, bad_k
                reject_recoveries += 1

            del q, k, v, g, g_dir, b, al, db, res, ctx

            if r_idx in (10, 40, args.rounds):
                gc.collect()
                snap = _snap_mem(device)
                g_snaps = [None] * world
                dist.all_gather_object(g_snaps, snap, group=group)
                snapshots[f"round_{r_idx}"] = g_snaps

        # Inspect _BoundsH2DPool bounded cache invariant (must be <= 64)
        bounds_pool = getattr(sess, "_bounds_h2d", None)
        cache_len = len(bounds_pool._cache) if bounds_pool is not None else 0
        pending_len = len(bounds_pool._pending) if bounds_pool is not None else 0

        sess.close()
        gc.collect()
        torch.npu.empty_cache()
        dist.barrier(group=group)
        mem_post_close = _snap_mem(device)

        g_post_close = [None] * world
        g_fin = [None] * world
        g_pool_stats = [None] * world
        dist.all_gather_object(g_post_close, mem_post_close, group=group)
        dist.all_gather_object(g_fin, all_finite, group=group)
        dist.all_gather_object(g_pool_stats, (cache_len, pending_len), group=group)

        if rank == 0:
            r10_alloc = [s["alloc"] for s in snapshots["round_10"]]
            r40_alloc = [s["alloc"] for s in snapshots["round_40"]]
            rend_alloc = [s["alloc"] for s in snapshots[f"round_{args.rounds}"]]
            r10_max = [s["max_alloc"] for s in snapshots["round_10"]]
            rend_max = [s["max_alloc"] for s in snapshots[f"round_{args.rounds}"]]
            post_alloc = [s["alloc"] for s in g_post_close]

            alloc_drift_bytes = max(abs(e - s) for s, e in zip(r10_alloc, rend_alloc))
            max_cache_entries = max(c for c, _ in g_pool_stats)
            cp4_heap_mib = round(int(plan_cp4.heap_bytes) / (1024 * 1024), 2)
            cp8_heap_mib = round(int(plan_cp8.heap_bytes) / (1024 * 1024), 2)
            cur_heap_mib = round(int(plan_cur.heap_bytes) / (1024 * 1024), 2)

            # Bounded LRU cache <= 64, steady-state allocated drift <= 64 KiB, post-close alloc == 0
            ok = (
                abi_ver == 6
                and all(g_fin)
                and cp4_heap_mib == 32.0
                and cp8_heap_mib == 40.0
                and max_cache_entries <= 64
                and alloc_drift_bytes <= 65536
                and max(post_alloc) == 0
                and reject_recoveries == 3
            )
            summary = {
                "world": world,
                "heads": args.heads,
                "rounds": args.rounds,
                "host_abi_version": abi_ver,
                "cp4_H64_plan_heap_mib": cp4_heap_mib,
                "cp8_H64_plan_heap_mib": cp8_heap_mib,
                "cur_plan_heap_mib": cur_heap_mib,
                "sess_create_hbm_delta_mib_r0": sess_hbm_delta_mib,
                "bounds_pool_max_cache_entries": max_cache_entries,
                "reject_recoveries": reject_recoveries,
                "all_finite": all(g_fin),
                "r10_alloc_bytes_per_rank": r10_alloc,
                "r40_alloc_bytes_per_rank": r40_alloc,
                "rend_alloc_bytes_per_rank": rend_alloc,
                "alloc_drift_r10_to_rend_bytes": alloc_drift_bytes,
                "r10_max_alloc_mib_per_rank": [round(x / (1024 * 1024), 2) for x in r10_max],
                "rend_max_alloc_mib_per_rank": [round(x / (1024 * 1024), 2) for x in rend_max],
                "post_close_alloc_bytes_per_rank": post_alloc,
                "pass": ok,
            }
            line = json.dumps(summary)
            print(f"HBM_LEAK_STRESS_SUMMARY: {line}", flush=True)
            if args.jsonl is not None:
                args.jsonl.write_text(line + "\n", encoding="utf-8")
            return 0 if ok else 1
        return 0
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
