#!/usr/bin/env python3
"""Verify flash_kda_cp_fwd NPU build directly against the Colab L4 fla-org Triton + GPU FP64 pack.

Zero deprecated environment variables: passes explicit _FlashKdaCpSessionConfig to
_create_flash_kda_cp_session(...).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import fla_npu.cp as fla_cp
import fla_npu.cp.session as sess_mod

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from flash_kda_cp_fwd_cpu import (
    configure_cpu_threads,
    double_benchmark_metrics,
    local_segments_for_rank,
    make_kda_cp_inputs,
)


def main() -> None:
    configure_cpu_threads(8)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True, help="path to kda_cp_gpu_ref_compact.pt")
    parser.add_argument("--cards", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--exchange-mode", default="hierarchical_scan")
    parser.add_argument("--no-multiroot", action="store_true")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert len(args.cards) == world, f"cards {args.cards} != world {world}"

    device_index = rank if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") else args.cards[rank]
    torch.npu.set_device(device_index)
    dev = torch.device("npu", device_index)
    dist.init_process_group(backend="gloo")
    cp_group = dist.new_group(ranks=list(range(world)), backend="gloo")

    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    if rank == 0:
        print(f"Loaded GPU pack: meta={pack['meta']} cases={len(pack['cases'])}", flush=True)

    max_h = max(int(e["spec"]["H"]) for e in pack["cases"])
    sess = sess_mod._create_flash_kda_cp_session(
        cp_group=cp_group,
        num_heads=max_h,
        config=sess_mod._FlashKdaCpSessionConfig(
            exchange_mode=args.exchange_mode,
            multiroot=(not args.no_multiroot) if args.exchange_mode == "hierarchical_scan" else False,
        ),
    )
    all_ok = True
    results = []
    try:
        for entry in pack["cases"]:
            spec = dict(entry["spec"])
            assert int(spec["world"]) == world, f"case {spec['name']} expects world={spec['world']}"
            inp = make_kda_cp_inputs(spec)
            t_local = inp["T_local"]
            lo, hi = rank * t_local, (rank + 1) * t_local
            cu = torch.tensor(inp["cu_global"], dtype=torch.int32)
            ctx = fla_cp.build_flash_kda_cp_context(cu.to(dev), session=sess, cu_seqlens_cpu=cu)

            ql = inp["q"][lo:hi].contiguous().to(dev)
            kl = inp["k"][lo:hi].contiguous().to(dev)
            vl = inp["v"][lo:hi].contiguous().to(dev)
            gl = inp["g"][lo:hi].contiguous().to(dev)
            bl = inp["beta"][lo:hi].contiguous().to(dev)
            al = inp["A_log"].to(dev)
            db = inp["dt_bias"].to(dev)

            with torch.inference_mode():
                res = fla_cp.flash_kda_cp(
                    ql, kl, vl, gl, bl, cp_context=ctx,
                    A_log=al, dt_bias=db, scale=inp["scale"], layout="TND",
                    use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=inp["lower_bound"],
                    output_final_state=True, state_v_first=inp["state_v_first"],
                )
                torch.npu.synchronize()
                res2 = fla_cp.flash_kda_cp(
                    ql, kl, vl, gl, bl, cp_context=ctx,
                    A_log=al, dt_bias=db, scale=inp["scale"], layout="TND",
                    use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=inp["lower_bound"],
                    output_final_state=True, state_v_first=inp["state_v_first"],
                )
            torch.npu.synchronize()
            sess.check_completion()

            det_local = max(
                float((res.out.detach().cpu().float() - res2.out.detach().cpu().float()).abs().max().item()),
                float((res.final_state.detach().cpu().float() - res2.final_state.detach().cpu().float()).abs().max().item()),
            )
            det_t = torch.tensor([det_local], dtype=torch.float64)
            dist.all_reduce(det_t, op=dist.ReduceOp.MAX, group=cp_group)
            det_val = float(det_t.item())

            sidx = entry["sample_idx"]
            if sidx is None:
                out_part = res.out.detach().cpu()
            else:
                local_toks = [t - lo for t in sidx if lo <= t < hi]
                if local_toks:
                    ti = torch.tensor(local_toks, dtype=torch.long, device=dev)
                    out_part = res.out.index_select(0, ti).detach().cpu()
                else:
                    out_part = torch.empty((0, inp["HV"], 128), dtype=res.out.dtype)
            fs_part = res.final_state.detach().float().cpu()

            g_out = [None] * world
            g_fs = [None] * world
            dist.all_gather_object(g_out, out_part, group=cp_group)
            dist.all_gather_object(g_fs, fs_part, group=cp_group)

            if rank == 0:
                got_out = torch.cat(g_out, dim=0)
                cu_g = inp["cu_global"]
                got_seg_fs = []
                for seg_idx in range(len(cu_g) - 1):
                    end_tok = cu_g[seg_idx + 1]
                    end_rank = (end_tok - 1) // t_local
                    _, r_seg_ids = local_segments_for_rank(cu_g, end_rank, t_local)
                    local_pos = r_seg_ids.index(seg_idx)
                    got_seg_fs.append(g_fs[end_rank][local_pos])
                got_fs = torch.stack(got_seg_fs, dim=0)

                out_m = double_benchmark_metrics(got_out, entry["out_triton"], entry["out_fp64_as_f32"])
                fs_m = double_benchmark_metrics(got_fs, entry["fs_triton"], entry["fs_fp64_as_f32"])

                ok_out = (
                    out_m["finite"] and out_m["max_re_ratio"] <= 5.0
                    and out_m["avg_re_ratio"] <= 1.5 and out_m["rms_ratio"] <= 1.5
                )
                ok_fs = (
                    fs_m["finite"] and fs_m["max_re_ratio"] <= 5.0
                    and fs_m["avg_re_ratio"] <= 1.5 and fs_m["rms_ratio"] <= 1.5
                )
                ok = ok_out and ok_fs and det_val == 0.0
                all_ok = all_ok and ok
                rec = dict(
                    name=spec["name"], ok=ok, det=det_val,
                    out_max_abs=out_m["max_abs"], tri_out_max_abs=out_m["bm_max_abs"],
                    out_rms_ratio=out_m["rms_ratio"], out_avg_re_ratio=out_m["avg_re_ratio"], out_max_re_ratio=out_m["max_re_ratio"],
                    fs_max_abs=fs_m["max_abs"], tri_fs_max_abs=fs_m["bm_max_abs"],
                    fs_rms_ratio=fs_m["rms_ratio"], fs_avg_re_ratio=fs_m["avg_re_ratio"], fs_max_re_ratio=fs_m["max_re_ratio"],
                )
                results.append(rec)
                print(json.dumps(rec), flush=True)
    finally:
        sess.close()

    if rank == 0:
        n_pass = sum(1 for r in results if r["ok"])
        w_max = max(max(r["out_max_re_ratio"], r["fs_max_re_ratio"]) for r in results)
        w_avg = max(max(r["out_avg_re_ratio"], r["fs_avg_re_ratio"]) for r in results)
        w_rms = max(max(r["out_rms_ratio"], r["fs_rms_ratio"]) for r in results)
        print(
            f"GPU_PACK_SUMMARY: {n_pass}/{len(results)} PASSED "
            f"(worst max_re={w_max:.3f}, avg_re={w_avg:.3f}, rms={w_rms:.3f}, "
            f"vs fla-org@{pack['meta']['fla_org_head'][:8]} L4 Triton + FP64)",
            flush=True,
        )
    dist.destroy_process_group()
    if rank == 0 and not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
