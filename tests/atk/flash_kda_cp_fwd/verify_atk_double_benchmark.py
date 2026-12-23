#!/usr/bin/env python3
"""Run frozen ATK cases against calibrated CPU dual-benchmark + FP64 golden (Wave 62, ABI v6).

Verifies:
  - max_re_ratio <= 5.0, avg_re_ratio <= 1.5, rms_ratio <= 1.5
  - Anti-NaN / Anti-Inf / Anti-All-Zero
  - Determinism: det == 0.0 (bit-exact across repeated NPU launches)
  - Optional FLA_NPU_KCP_TRACE_KEY=1 verification of exact KCP_KERNEL_ID [0..22] & KEY>=23 == 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import torch

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_THIS_DIR / "scripts"))

from flash_kda_cp_fwd_cpu import (
    configure_cpu_threads,
    double_benchmark_metrics,
    make_kda_cp_inputs,
    run_kda_cp_reference,
)
from executor_flash_kda_cp_fwd import _SubprocessNpuPool

_CASE_START_RE = re.compile(r"=== ATK_CASE_START (\S+) ===")
_CASE_END_RE = re.compile(r"=== ATK_CASE_END (\S+) ===")
_TRACE_KEY_RE = re.compile(
    r"KCP_KERNEL_ID=(\d+)\s+encoded=(\d+)\s+protocol=(\d+)\s+math=(\d+)\s+save=(\d+)\s+cache=(\d+)\s+workers=(\d+)"
)


def _parse_trace_log(log_path: Path) -> dict[str, list[dict[str, int]]]:
    if not log_path.exists():
        return {}
    by_case: dict[str, list[dict[str, int]]] = {}
    cur_case: str | None = None
    for line in log_path.read_text(errors="replace").splitlines():
        m_start = _CASE_START_RE.search(line)
        if m_start:
            cur_case = m_start.group(1)
            by_case.setdefault(cur_case, [])
            continue
        if _CASE_END_RE.search(line):
            cur_case = None
            continue
        m_key = _TRACE_KEY_RE.search(line)
        if m_key and cur_case is not None:
            by_case[cur_case].append({
                "kernel_id": int(m_key.group(1)),
                "encoded": int(m_key.group(2)),
                "protocol": int(m_key.group(3)),
                "math": int(m_key.group(4)),
                "save": int(m_key.group(5)),
                "cache": int(m_key.group(6)),
                "workers": int(m_key.group(7)),
            })
    return by_case


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=str(_THIS_DIR / "atk_flash_kda_cp_fwd.json"))
    parser.add_argument("--case", help="select one exact case name")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=9999)
    parser.add_argument("--max-re-ratio", type=float, default=5.0)
    parser.add_argument("--avg-re-ratio", type=float, default=1.5)
    parser.add_argument("--rms-ratio", type=float, default=1.5)
    parser.add_argument("--cards", default=None, help="physical card list, e.g. 0,1,2,3 or 0,1,2,3,4,5,6,7")
    parser.add_argument("--max-world", type=int, default=None, help="skip cases with world > max_world")
    parser.add_argument("--no-det", action="store_true", help="skip back-to-back determinism check")
    parser.add_argument("--trace-key", action="store_true", help="enable FLA_NPU_KCP_TRACE_KEY=1 and verify keys")
    parser.add_argument("--resume", action="store_true", help="skip cases already PASS in --jsonl and append")
    parser.add_argument("--jsonl", type=Path)
    args = parser.parse_args()

    configure_cpu_threads(8)
    cards = args.cards or os.environ.get("KCP_ATK_CARDS", "0,1,2,3")
    card_list = [c.strip() for c in cards.split(",") if c.strip()]
    os.environ["KCP_ATK_CARDS"] = ",".join(card_list)
    max_world = args.max_world if args.max_world is not None else len(card_list)
    trace_key = args.trace_key or os.environ.get("FLA_NPU_KCP_TRACE_KEY") == "1"

    items = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    selected: list[tuple[int, dict[str, Any]]] = []
    skipped_cp8: list[str] = []
    for item in items[args.start:args.end]:
        spec = next(json.loads(entry["range_values"]) for entry in item["inputs"] if entry["name"] == "case_spec")
        if args.case is not None and spec["name"] != args.case:
            continue
        if int(spec.get("world", 4)) > max_world:
            skipped_cp8.append(spec["name"])
            continue
        selected.append((item["id"], spec))
    if not selected:
        parser.error("no cases matched")

    # Group by SHMEM session signature to minimize costly SHMEM session recreations across large suites.
    def _group_key(item: tuple[int, dict[str, Any]]):
        _, s = item
        hv = int(s.get("HV", s["H"]))
        cap = 64 if hv <= 64 else 128
        return (
            int(s.get("world", 4)),
            cap,
            bool(s.get("save_training", False)),
            str(s.get("exchange_mode", "hierarchical_scan")),
            str(s.get("multiroot", None)),
            -1 if s.get("max_cache_mb") is None else int(s["max_cache_mb"]),
            bool(s.get("mr_2wave", False)),
            int(s.get("_virtual_local_world_size", 0) or 0),
        )

    selected.sort(key=_group_key)

    thresholds = {"max_re_ratio": args.max_re_ratio, "avg_re_ratio": args.avg_re_ratio, "rms_ratio": args.rms_ratio}
    prior_records: dict[str, dict[str, Any]] = {}
    if args.resume and args.jsonl and args.jsonl.exists():
        for raw_line in args.jsonl.read_text(encoding="utf-8").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
                if rec.get("ok") and rec.get("name"):
                    prior_records[rec["name"]] = rec
            except json.JSONDecodeError:
                pass

    to_run = [(cid, spec) for cid, spec in selected if spec["name"] not in prior_records]
    passed = 0
    by_key: dict[int, list[int]] = {}
    global_worst = dict.fromkeys(thresholds, 0.0)
    worst_det = 0.0
    all_trace_keys: set[int] = set()
    ge23_keys: set[int] = set()
    for cid, spec in selected:
        prev = prior_records.get(spec["name"])
        if prev is None:
            continue
        k = int(spec["tiling_key"])
        passed += 1
        bucket = by_key.setdefault(k, [0, 0])
        bucket[0] += 1
        bucket[1] += 1
        for field in thresholds:
            global_worst[field] = max(global_worst[field], float(prev.get(f"worst_{field}", 0.0)))
        worst_det = max(worst_det, float(prev.get("det", 0.0)))
        for tk in prev.get("observed_keys", []):
            all_trace_keys.add(int(tk))
            if int(tk) >= 23:
                ge23_keys.add(int(tk))

    pool = _SubprocessNpuPool(trace_key=trace_key)
    observed_log_paths: set[Path] = set()
    case_specs_by_name: dict[str, dict[str, Any]] = {}
    log_mode = "a" if (args.resume and args.jsonl and args.jsonl.exists()) else "w"
    log = args.jsonl.open(log_mode, encoding="utf-8") if args.jsonl else None

    try:
        for case_id, spec in to_run:
            key = int(spec["tiling_key"])
            case_specs_by_name[spec["name"]] = spec
            command = [
                "python3", str(Path(__file__).resolve()), "--cases", str(Path(args.cases).resolve()),
                "--case", spec["name"], "--cards", ",".join(card_list),
                "--max-re-ratio", str(args.max_re_ratio),
                "--avg-re-ratio", str(args.avg_re_ratio),
                "--rms-ratio", str(args.rms_ratio),
            ]
            if trace_key:
                command.append("--trace-key")
            record: dict[str, Any] = {
                "id": case_id,
                "name": spec["name"],
                "world": int(spec.get("world", 4)),
                "H": int(spec["H"]),
                "HV": int(spec.get("HV", spec["H"])),
                "T_local": int(spec["T_local"]),
                "key": key,
                "metrics": {},
                "bad_fields": [],
            }
            worst = dict.fromkeys(thresholds, 0.0)
            det_val = 0.0
            try:
                inp = make_kda_cp_inputs(spec)
                dut, meta = pool.run_with_meta(spec, check_det=not args.no_det)
                det_val = float(meta["det"])
                observed_log_paths.add(Path(meta["log_path"]))
                field_names = meta.get("field_names") or [str(i) for i in range(len(dut))]
                bm = run_kda_cp_reference(inp, high_precision=False)
                golden = run_kda_cp_reference(inp, high_precision=True)
                if len(dut) != len(bm) or len(dut) != len(golden):
                    raise ValueError(f"field count mismatch DUT={len(dut)} BM={len(bm)} golden={len(golden)}")
                if det_val != 0.0:
                    record["bad_fields"].append(("det", f"non-zero determinism diff={det_val}"))
                worst_det = max(worst_det, det_val)

                for idx, (d, b, g) in enumerate(zip(dut, bm, golden)):
                    fname = field_names[idx] if idx < len(field_names) else str(idx)
                    if d.shape != g.shape or b.shape != g.shape:
                        record["bad_fields"].append(
                            (fname, f"shape mismatch DUT={tuple(d.shape)} BM={tuple(b.shape)} golden={tuple(g.shape)}")
                        )
                        continue
                    metrics = double_benchmark_metrics(d, b, g)
                    all_zero = g.abs().max().item() > 1e-3 and d.abs().max().item() == 0
                    near_exact = metrics["max_abs"] < 5e-5 and metrics["rel_l2"] < 1e-4
                    failed = (
                        not metrics["finite"]
                        or all_zero
                        or (not near_exact and any(metrics[field] > limit for field, limit in thresholds.items()))
                    )
                    if metrics["finite"] and not near_exact:
                        for field in worst:
                            worst[field] = max(worst[field], metrics[field])
                            global_worst[field] = max(global_worst[field], metrics[field])
                    metrics = {
                        field: value if isinstance(value, bool) or math.isfinite(value) else None
                        for field, value in metrics.items()
                    }
                    metrics.update(ok=not failed, all_zero=all_zero, near_exact=near_exact)
                    record["metrics"][fname] = metrics
                    if failed:
                        record["bad_fields"].append((fname, metrics))
                record["fields"] = len(dut)
                record["det"] = det_val
            except Exception as exc:  # noqa: BLE001
                record["error"] = f"{type(exc).__name__}: {exc}"

            if trace_key:
                trace_hits = []
                for lp in observed_log_paths:
                    trace_hits.extend(_parse_trace_log(lp).get(spec["name"], []))
                if trace_hits:
                    k_ids = sorted({h["kernel_id"] for h in trace_hits})
                    caches = sorted({h["cache"] for h in trace_hits})
                    record["observed_keys"] = k_ids
                    record["observed_caches"] = caches
                    if any(k >= 23 for k in k_ids):
                        record["bad_fields"].append(("trace_key", f"illegal KEY>=23 observed: {k_ids}"))
                    if key not in k_ids:
                        record["bad_fields"].append(("trace_key", f"expected key {key} not in observed {k_ids}"))
                    if spec.get("expect_nocache") and any(c != 0 for c in caches):
                        record["bad_fields"].append(("nocache", f"expected all-rank cache=0 fallback, got caches={caches}"))

            ok = not record["bad_fields"] and "error" not in record
            record.update(
                ok=ok,
                status="PASS" if ok else "FAIL",
                **{f"worst_{field}": round(value, 3) for field, value in worst.items()},
            )
            if not ok:
                record["repro"] = shlex.join(command)
            passed += int(ok)
            bucket = by_key.setdefault(key, [0, 0])
            bucket[0] += int(ok)
            bucket[1] += 1
            line = json.dumps(record, allow_nan=False)
            if log:
                log.write(line + "\n")
                log.flush()
            print(line, flush=True)
            if not ok:
                print(f"FAIL {spec['name']} Min-Repro: {record['repro']}", flush=True)
    finally:
        pool.close_all()
        if log:
            log.close()

    if trace_key:
        for lp in observed_log_paths:
            parsed = _parse_trace_log(lp)
            for cname, hits in parsed.items():
                if cname in case_specs_by_name:
                    for h in hits:
                        all_trace_keys.add(h["kernel_id"])
                        if h["kernel_id"] >= 23:
                            ge23_keys.add(h["kernel_id"])

    print(
        f"ATK_DOUBLE_BM_SUMMARY: {passed}/{len(selected)} PASS "
        f"(worst max_re={global_worst['max_re_ratio']:.3f}, avg_re={global_worst['avg_re_ratio']:.3f}, "
        f"rms={global_worst['rms_ratio']:.3f}, worst_det={worst_det:.1e})",
        flush=True,
    )
    print("PER_KEY: " + " ".join(f"K{k}={v[0]}/{v[1]}" for k, v in sorted(by_key.items())), flush=True)
    if trace_key:
        print(
            f"TRACE_KEYS_HIT: {len(all_trace_keys)}/23 sorted={sorted(all_trace_keys)} KEY>=23={len(ge23_keys)}",
            flush=True,
        )
    if skipped_cp8:
        print(f"SKIPPED_NEED_CP8 ({len(skipped_cp8)}): {skipped_cp8}", flush=True)
    return int(passed != len(selected) or len(ge23_keys) > 0)


if __name__ == "__main__":
    sys.exit(main())
