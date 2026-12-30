#!/usr/bin/env python3
"""Full 23-Key 63-Case Boundary Performance Sweep & Automated R1-R5 Anomaly Engine.

Suite capabilities:
  - Persistent multi-card torchrun NPU worker pool (zero deprecated env vars)
  - Per-case 2-round Warmup (FLA_NPU_KCP_TRACE_KEY=1, finite=True, bit-exact det=0.0)
  - Formal b2b timing (TRACE OFF, PROFILER OFF): 10 iters (6 iters for T_local>=32768)
  - Normalized unit throughput latency: c = median_us / (HV * (T_local / 1024)) [us/(head*1K)]
  - 5 automated anomaly redlines R1-R5 -> PASS / WARN / WARN/KNOWN / PERF_CLIFF / HARD_FAIL
  - Structured JSON + Markdown report generation (plus --analyze-only offline mode)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_THIS_DIR / "scripts"))

_CASE_START_RE = re.compile(r"=== ATK_CASE_START (\S+) ===")
_CASE_END_RE = re.compile(r"=== ATK_CASE_END (\S+) ===")
_TRACE_KEY_RE = re.compile(
    r"KCP_KERNEL_ID=(\d+)\s+encoded=(\d+)\s+protocol=(\d+)\s+math=(\d+)\s+save=(\d+)\s+cache=(\d+)\s+workers=(\d+)"
)


def _parse_trace_log(log_path: Path) -> tuple[dict[str, list[dict[str, int]]], int]:
    if not log_path.exists():
        return {}, 0
    by_case: dict[str, list[dict[str, int]]] = {}
    cur_case: str | None = None
    outside_hits = 0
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
        if m_key:
            hit = {
                "kernel_id": int(m_key.group(1)),
                "encoded": int(m_key.group(2)),
                "protocol": int(m_key.group(3)),
                "math": int(m_key.group(4)),
                "save": int(m_key.group(5)),
                "cache": int(m_key.group(6)),
                "workers": int(m_key.group(7)),
            }
            if cur_case is not None:
                by_case[cur_case].append(hit)
            else:
                outside_hits += 1
    return by_case, outside_hits


def _unit_cost(median_us: float, hv: int, t_local: int) -> float:
    denom = float(hv) * (float(t_local) / 1024.0)
    return float(median_us) / denom if denom > 0 else float("inf")


def _session_group_key(item: tuple[int, dict[str, Any]]) -> tuple[Any, ...]:
    _, s = item
    hv = int(s.get("HV", s["H"]))
    cap = 64 if hv <= 64 else 128
    world = int(s.get("world", 4))
    vk = s.get("_virtual_local_world_size", s.get("virtual_local_world_size", None))
    if vk is not None and int(vk) == world:
        vk = None
    mr = s.get("multiroot", None)
    mr_key = -1 if mr is None else (1 if mr else 0)
    mc = s.get("max_cache_mb", None)
    mc_key = -1 if mc is None else int(mc)
    vk_key = -1 if vk is None else int(vk)
    eng = s.get("engine", None)
    eng_key = "" if eng is None else str(eng)
    return (
        world,
        cap,
        int(bool(s.get("save_training", False))),
        str(s.get("exchange_mode", "hierarchical_scan")),
        mr_key,
        mc_key,
        int(bool(s.get("mr_2wave", False))),
        int(bool(s.get("mr_force", False))),
        int(bool(s.get("force_fast_scan", False))),
        int(bool(s.get("strict_agree", False))),
        vk_key,
        eng_key,
    )


def evaluate_rules(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_name: dict[str, dict[str, Any]] = {r["name"]: r for r in records}
    findings: list[dict[str, Any]] = []

    def add_finding(
        rule: str,
        check_id: str,
        status: str,
        value: float | str,
        threshold: str,
        cases: list[str],
        detail: str,
    ) -> None:
        findings.append({
            "rule": rule,
            "check_id": check_id,
            "status": status,
            "value": round(value, 4) if isinstance(value, float) else value,
            "threshold": threshold,
            "cases": cases,
            "detail": detail,
        })

    def get_c(name: str) -> float | None:
        r = by_name.get(name)
        if r is None or r.get("hard_fail") or r.get("unit_c") is None:
            return None
        return float(r["unit_c"])

    # --- R5: Per-case integrity & Last/Mid symmetry ---
    for r in records:
        reasons: list[str] = []
        if r.get("error"):
            reasons.append(f"error={r['error']}")
        if not r.get("finite", False):
            reasons.append("finite=False")
        if r.get("det", 1.0) != 0.0:
            reasons.append(f"det={r.get('det')}")
        exp_k = int(r["expected_key"])
        obs_keys = r.get("observed_keys", [])
        if not obs_keys:
            reasons.append("missing TRACE_KEY hits")
        else:
            if any(k >= 23 for k in obs_keys):
                reasons.append(f"KEY>=23 observed: {obs_keys}")
            if any(k != exp_k for k in obs_keys):
                reasons.append(f"key mismatch exp=K{exp_k} obs={obs_keys}")
        if r.get("expect_nocache"):
            caches = r.get("observed_caches", [])
            if not caches or any(c != 0 for c in caches):
                reasons.append(f"expect_nocache failed caches={caches}")
        if reasons:
            r["hard_fail"] = True
            r["r5_status"] = "HARD_FAIL"
            add_finding("R5", f"integrity:{r['name']}", "HARD_FAIL", "; ".join(reasons),
                        "key==exp & finite & det==0", [r["name"]], "; ".join(reasons))
        else:
            r["hard_fail"] = False
            is_single_seg = len(r.get("cu", [0, 1])) == 2
            mid_max = float(r.get("mid_max_us", 0.0))
            last_us = float(r.get("last_us", 0.0))
            lm_ratio = (last_us / mid_max) if mid_max > 0 else 0.0
            r["last_over_mid"] = round(lm_ratio, 4)
            if is_single_seg and lm_ratio > 1.08:
                r["r5_status"] = "WARN"
                add_finding("R5", f"last_mid:{r['name']}", "WARN", lm_ratio, "<= 1.08",
                            [r["name"]], f"last={last_us:.1f}us vs mid_max={mid_max:.1f}us (ratio={lm_ratio:.3f}x)")
            else:
                r["r5_status"] = "PASS"

    # --- R1: Same-family Key consistency (Tier A H=64, 8K) ---
    r1_plain_families = [
        ("mr_bnd", ["sw_a_k00_mr_bnd_l2_sig_8k", "sw_a_k01_mr_bnd_l2_raw_8k",
                    "sw_a_k02_mr_bnd_raw_sig_8k", "sw_a_k03_mr_bnd_raw_raw_8k"]),
        ("mr_dir", ["sw_a_k04_mr_dir_l2_sig_8k", "sw_a_k05_mr_dir_l2_raw_8k",
                    "sw_a_k06_mr_dir_raw_sig_8k", "sw_a_k07_mr_dir_raw_raw_8k"]),
        ("mr_sp",  ["sw_a_k08_mr_sp_l2_sig_8k", "sw_a_k09_mr_sp_l2_raw_8k",
                    "sw_a_k10_mr_sp_raw_sig_8k", "sw_a_k11_mr_sp_raw_raw_8k"]),
    ]
    for fam, names in r1_plain_families:
        vals = [(n, get_c(n)) for n in names if get_c(n) is not None]
        if len(vals) >= 2:
            lo_n, lo_v = min(vals, key=lambda x: x[1])
            hi_n, hi_v = max(vals, key=lambda x: x[1])
            ratio = hi_v / lo_v
            st = "PERF_CLIFF" if ratio > 1.15 else "PASS"
            add_finding("R1", f"family:{fam}", st, ratio, "<= 1.15",
                        [hi_n, lo_n], f"max={hi_n}({hi_v:.3f}) / min={lo_n}({lo_v:.3f}) = {ratio:.3f}x")

    # R1 Softplus-calibrated pairs: K13..14 and K19..20
    c_k00 = get_c("sw_a_k00_mr_bnd_l2_sig_8k")
    c_k08 = get_c("sw_a_k08_mr_sp_l2_sig_8k")
    sp_premium = max(0.0, (c_k08 - c_k00)) if (c_k00 is not None and c_k08 is not None) else 0.0
    for fam, fused_n, flex_n in (
        ("mr_tr_rec",   "sw_a_k13_mr_tr_rec_fused_8k",   "sw_a_k14_mr_tr_rec_flex_8k"),
        ("flat_tr_rec", "sw_a_k19_flat_tr_rec_fused_8k", "sw_a_k20_flat_tr_rec_flex_8k"),
    ):
        cf, cx = get_c(fused_n), get_c(flex_n)
        if cf is not None and cx is not None:
            raw_ratio = cx / cf
            cal_base = cf + sp_premium
            cal_ratio = max(cx / cal_base, cf / cx)
            st = "PERF_CLIFF" if cal_ratio > 1.15 else "PASS"
            add_finding("R1", f"family:{fam}", st, cal_ratio, "<= 1.15 (SP-calibrated)",
                        [fused_n, flex_n],
                        f"fused={cf:.3f}, flex={cx:.3f}, sp_prem={sp_premium:.3f}, raw={raw_ratio:.3f}x, cal={cal_ratio:.3f}x")

    # --- R2: Length linearity / >768 MiB Rolling inflection ---
    r2_16k_pairs = [
        ("K00", "sw_a_k00_mr_bnd_l2_sig_8k",      "sw_b_k00_16k"),
        ("K04", "sw_a_k04_mr_dir_l2_sig_8k",      "sw_b_k04_16k"),
        ("K08", "sw_a_k08_mr_sp_l2_sig_8k",       "sw_b_k08_16k"),
        ("K12", "sw_a_k12_mr_infer_h_8k",         "sw_b_k12_16k"),
        ("K13", "sw_a_k13_mr_tr_rec_fused_8k",    "sw_b_k13_16k"),
        ("K14", "sw_a_k14_mr_tr_rec_flex_8k",     "sw_b_k14_16k"),
        ("K15", "sw_a_k15_mr_tr_saved_8k",        "sw_b_k15_16k"),
        ("K16", "sw_a_k16_flat_infer_fused_8k",   "sw_b_k16_bnsd_16k"),
        ("K19", "sw_a_k19_flat_tr_rec_fused_8k",  "sw_b_k19_bnsd_16k"),
        ("K21", "sw_a_k21_flat_tr_saved_8k",      "sw_b_k21_bnsd_16k"),
    ]
    for label, n8, n16 in r2_16k_pairs:
        c8, c16 = get_c(n8), get_c(n16)
        if c8 is not None and c16 is not None:
            ratio = c16 / c8
            st = "PERF_CLIFF" if ratio > 1.15 else ("WARN" if ratio > 1.10 else "PASS")
            add_finding("R2", f"rolling_16k_vs_8k:{label}", st, ratio, "<= 1.15 (WARN>1.10)",
                        [n16, n8], f"c(16K)={c16:.3f} / c(8K)={c8:.3f} = {ratio:.3f}x")

    r2_cp8_pairs = [
        ("CP8_K00", "sw_e_cp8_k00_h64_16k", "sw_e_cp8_k00_h64_32k"),
        ("CP8_K13", "sw_e_cp8_k13_h64_16k", "sw_e_cp8_k13_h64_32k"),
    ]
    for label, n16, n32 in r2_cp8_pairs:
        c16, c32 = get_c(n16), get_c(n32)
        if c16 is not None and c32 is not None:
            ratio = c32 / c16
            st = "PERF_CLIFF" if ratio > 1.12 else ("WARN" if ratio > 1.08 else "PASS")
            add_finding("R2", f"cp8_32k_vs_16k:{label}", st, ratio, "<= 1.12 (WARN>1.08)",
                        [n32, n16], f"c(32K)={c32:.3f} / c(16K)={c16:.3f} = {ratio:.3f}x")

    # --- R3: Head scaling & SameHead (Tier C vs same-length H=64 anchor) ---
    r3_checks = [
        ("K00_H16_8K",  "sw_c_k00_h16_8k",       "sw_a_k00_mr_bnd_l2_sig_8k",     1.40, ""),
        ("K00_H32_8K",  "sw_c_k00_h32_8k",       "sw_a_k00_mr_bnd_l2_sig_8k",     1.18, ""),
        ("K00_H48_16K", "sw_c_k00_h48_16k",      "sw_b_k00_16k",                  1.40, ""),
        ("K00_H96_8K",  "sw_c_k00_h96_8k",       "sw_a_k00_mr_bnd_l2_sig_8k",     1.18, ""),
        ("K00_H128_8K", "sw_c_k00_h128_8k",      "sw_a_k00_mr_bnd_l2_sig_8k",     1.12, ""),
        ("K13_H16_8K",  "sw_c_k13_h16_8k",       "sw_a_k13_mr_tr_rec_fused_8k",   1.40, ""),
        ("K13_H32_16K", "sw_c_k13_h32_16k",      "sw_b_k13_16k",                  1.18, ""),
        ("K13_H48_16K", "sw_c_k13_h48_16k",      "sw_b_k13_16k",                  1.40, ""),
        ("K13_H96_8K",  "sw_c_k13_h96_8k",       "sw_a_k13_mr_tr_rec_fused_8k",   1.18, ""),
        ("K19_H32_16K", "sw_c_k19_bnsd_h32_16k", "sw_b_k19_bnsd_16k",             1.25, "known_protocol_boundary"),
        ("K19_H96_8K",  "sw_c_k19_bnsd_h96_8k",  "sw_a_k19_flat_tr_rec_fused_8k", 1.18, "known no ThreeHead"),
    ]
    for label, target, anchor, thresh, known_tag in r3_checks:
        ct, ca = get_c(target), get_c(anchor)
        if ct is not None and ca is not None:
            ratio = ct / ca
            if label == "K19_H32_16K":
                if ratio > thresh:
                    st = "PERF_CLIFF"
                elif ratio > 1.18:
                    st = "WARN/KNOWN"
                else:
                    st = "PASS"
                th_str = f"<= {thresh:.2f} ({known_tag}; >1.18 WARN/KNOWN)"
                note = f" ({known_tag})"
            elif known_tag:
                st = "WARN/KNOWN" if ratio > thresh else "PASS"
                th_str = f"<= {thresh:.2f} ({known_tag})"
                note = f" ({known_tag})"
            else:
                st = "PERF_CLIFF" if ratio > thresh else "PASS"
                th_str = f"<= {thresh:.2f}"
                note = ""
            add_finding("R3", f"head_scale:{label}", st, ratio, th_str,
                        [target, anchor], f"c({target})={ct:.3f} / c({anchor})={ca:.3f} = {ratio:.3f}x{note}")

    # --- R4: Cross-family structural symmetry ---
    # R4-1: FLAT vs MR (> 1.18 -> PERF_CLIFF)
    for label, flat_n, mr_n in (
        ("K16_vs_K00_8K",  "sw_a_k16_flat_infer_fused_8k",  "sw_a_k00_mr_bnd_l2_sig_8k"),
        ("K16_vs_K00_16K", "sw_b_k16_bnsd_16k",             "sw_b_k00_16k"),
        ("K19_vs_K13_8K",  "sw_a_k19_flat_tr_rec_fused_8k", "sw_a_k13_mr_tr_rec_fused_8k"),
        ("K19_vs_K13_16K", "sw_b_k19_bnsd_16k",             "sw_b_k13_16k"),
    ):
        cf, cm = get_c(flat_n), get_c(mr_n)
        if cf is not None and cm is not None:
            ratio = cf / cm
            st = "PERF_CLIFF" if ratio > 1.18 else "PASS"
            add_finding("R4", f"flat_vs_mr:{label}", st, ratio, "<= 1.18",
                        [flat_n, mr_n], f"c(FLAT)={cf:.3f} / c(MR)={cm:.3f} = {ratio:.3f}x")

    # R4-1b: Same-protocol control for known K19_H32_16K protocol boundary
    cf_sp, cm_sp = get_c("sw_c_k19_bnsd_h32_16k"), get_c("sw_c_k13_h32_16k")
    if cf_sp is not None and cm_sp is not None:
        ratio_sp = cf_sp / cm_sp
        st_sp = "PERF_CLIFF" if ratio_sp > 1.10 else "PASS"
        add_finding("R4", "same_proto_flat_vs_mr:K19_vs_K13_H32_16K", st_sp, ratio_sp, "<= 1.10",
                    ["sw_c_k19_bnsd_h32_16k", "sw_c_k13_h32_16k"],
                    f"c(FLAT)={cf_sp:.3f} / c(MR)={cm_sp:.3f} = {ratio_sp:.3f}x (same-protocol control)")

    # R4-2: RECOMPUTE vs INFER delta (c(rec) - c(inf) > 1.65 -> PERF_CLIFF)
    for label, rec_n, inf_n in (
        ("MR_8K",    "sw_a_k13_mr_tr_rec_fused_8k",   "sw_a_k00_mr_bnd_l2_sig_8k"),
        ("MR_16K",   "sw_b_k13_16k",                  "sw_b_k00_16k"),
        ("FLAT_8K",  "sw_a_k19_flat_tr_rec_fused_8k", "sw_a_k16_flat_infer_fused_8k"),
        ("FLAT_16K", "sw_b_k19_bnsd_16k",             "sw_b_k16_bnsd_16k"),
        ("CP8_16K",  "sw_e_cp8_k13_h64_16k",          "sw_e_cp8_k00_h64_16k"),
        ("CP8_32K",  "sw_e_cp8_k13_h64_32k",          "sw_e_cp8_k00_h64_32k"),
    ):
        cr, ci = get_c(rec_n), get_c(inf_n)
        if cr is not None and ci is not None:
            delta = cr - ci
            st = "PERF_CLIFF" if delta > 1.65 else "PASS"
            add_finding("R4", f"rec_vs_inf:{label}", st, delta, "<= 1.65 us/(H*K)",
                        [rec_n, inf_n], f"c(rec)={cr:.3f} - c(inf)={ci:.3f} = {delta:+.3f} us/(H*K)")

    # R4-3: GVA (16->64) vs MHA (64->64) (> 1.05 -> PERF_CLIFF)
    for label, gva_n, mha_n in (
        ("CP4_K00_16K", "sw_d_k00_gva4_16k",     "sw_b_k00_16k"),
        ("CP4_K13_16K", "sw_d_k13_gva4_16k",     "sw_b_k13_16k"),
        ("CP8_K00_32K", "sw_e_cp8_k00_gva4_32k", "sw_e_cp8_k00_h64_32k"),
    ):
        cg, cm = get_c(gva_n), get_c(mha_n)
        if cg is not None and cm is not None:
            ratio = cg / cm
            st = "PERF_CLIFF" if ratio > 1.05 else "PASS"
            add_finding("R4", f"gva_vs_mha:{label}", st, ratio, "<= 1.05",
                        [gva_n, mha_n], f"c(GVA)={cg:.3f} / c(MHA)={cm:.3f} = {ratio:.3f}x")

    # R4-4: BSND / NTD vs BNSD (> 1.12 -> PERF_CLIFF)
    for label, lay_n, bnsd_n in (
        ("K16_BSND_8K",  "sw_d_k16_bsnd_8k",  "sw_a_k16_flat_infer_fused_8k"),
        ("K19_BSND_16K", "sw_d_k19_bsnd_16k", "sw_b_k19_bnsd_16k"),
        ("K19_NTD_16K",  "sw_d_k19_ntd_16k",  "sw_b_k19_bnsd_16k"),
    ):
        cl, cb = get_c(lay_n), get_c(bnsd_n)
        if cl is not None and cb is not None:
            ratio = cl / cb
            st = "PERF_CLIFF" if ratio > 1.12 else "PASS"
            add_finding("R4", f"layout_vs_bnsd:{label}", st, ratio, "<= 1.12",
                        [lay_n, bnsd_n], f"c({lay_n})={cl:.3f} / c(BNSD)={cb:.3f} = {ratio:.3f}x")

    # R4-5: Non-64 tail T=8224 vs 8192
    for label, tail_n, base_n, cliff_th, warn_th in (
        ("K00_8224",     "sw_d_k00_tail_8224",          "sw_a_k00_mr_bnd_l2_sig_8k",   1.20, 1.15),
        ("K13_8224",     "sw_d_k13_tail_8224",          "sw_a_k13_mr_tr_rec_fused_8k", 1.35, 1.20),
        ("K19_H32_8224", "sw_d_k19_bnsd_h32_tail_8224", "sw_c_k19_bnsd_h32_16k",       1.20, 1.15),
    ):
        ct, cb = get_c(tail_n), get_c(base_n)
        if ct is not None and cb is not None:
            ratio = ct / cb
            st = "PERF_CLIFF" if ratio > cliff_th else ("WARN" if ratio > warn_th else "PASS")
            extra = ""
            if label == "K19_H32_8224":
                c_k19_8k = get_c("sw_a_k19_flat_tr_rec_fused_8k")
                if c_k19_8k is not None:
                    extra = f" (vs K19 H64 8K: {ct / c_k19_8k:.3f}x)"
            add_finding("R4", f"tail_8224:{label}", st, ratio, f"<= {cliff_th:.2f}",
                        [tail_n, base_n], f"c(8224)={ct:.3f} / c(base)={cb:.3f} = {ratio:.3f}x{extra}")

    # Informational observations for Packed / init_state / nocache
    for label, obs_n, ref_n in (
        ("packed_k00_even",    "sw_d_k00_packed_4seg_even_8k",      "sw_a_k00_mr_bnd_l2_sig_8k"),
        ("packed_k00_unalign", "sw_d_k00_packed_4seg_unaligned_8k", "sw_a_k00_mr_bnd_l2_sig_8k"),
        ("packed_k13_even",    "sw_d_k13_packed_4seg_even_8k",      "sw_a_k13_mr_tr_rec_fused_8k"),
        ("init_state_k13",     "sw_d_k13_init_state_8k",            "sw_a_k13_mr_tr_rec_fused_8k"),
        ("nocache_k00",        "sw_d_k00_nocache_8k",               "sw_a_k00_mr_bnd_l2_sig_8k"),
    ):
        co, cr = get_c(obs_n), get_c(ref_n)
        if co is not None and cr is not None:
            ratio = co / cr
            add_finding("OBS", f"info:{label}", "INFO", ratio, "observe",
                        [obs_n, ref_n], f"c({obs_n})={co:.3f} / c({ref_n})={cr:.3f} = {ratio:.3f}x")

    hard_fails = [f for f in findings if f["status"] == "HARD_FAIL"]
    perf_cliffs = [f for f in findings if f["status"] == "PERF_CLIFF"]
    warns = [f for f in findings if f["status"] == "WARN"]
    known_warns = [f for f in findings if f["status"] == "WARN/KNOWN"]
    keys_hit = sorted({k for r in records for k in r.get("observed_keys", [])})
    ge23 = [k for k in keys_hit if k >= 23]

    return {
        "total_cases": len(records),
        "keys_hit_count": len(keys_hit),
        "keys_hit": keys_hit,
        "key_ge23_count": len(ge23),
        "hard_fail_count": len(hard_fails),
        "perf_cliff_count": len(perf_cliffs),
        "warn_count": len(warns),
        "warn_known_count": len(known_warns),
        "findings": findings,
    }


def render_markdown(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    build_dir: str,
    cards: str,
    outside_trace_hits: int,
    elapsed_s: float,
) -> str:
    now_str = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S CST")
    verdict = "CLEAN PASS (0 HARD_FAIL / 0 PERF_CLIFF)"
    if summary["hard_fail_count"] > 0:
        verdict = f"HARD_FAIL ({summary['hard_fail_count']} HARD_FAIL, {summary['perf_cliff_count']} PERF_CLIFF)"
    elif summary["perf_cliff_count"] > 0:
        verdict = f"PERF_CLIFF DETECTED ({summary['perf_cliff_count']} PERF_CLIFF, {summary['warn_count']} WARN)"

    lines: list[str] = [
        "# ATK Full 23-Key 63-Case Performance Sweep Report",
        "",
        f"- **Generated**: {now_str}",
        f"- **Target Artifact**: `{build_dir or 'env'}`, ABI v6 (23-Key `[0..22]`)",
        f"- **Hardware**: Ascend 950DT (`cards={cards}`, exclusive CP4 / CP8 execution, Profiler OFF & Trace OFF during timing)",
        f"- **Execution Summary**: `{summary['total_cases']}/63` cases, `{summary['keys_hit_count']}/23` Keys hit (`[0..22]`, `KEY>=23={summary['key_ge23_count']}`), trace-leak outside warmup=`{outside_trace_hits}`, wall time=`{elapsed_s:.1f}s`",
        f"- **Automated Redline Counts**: **`HARD_FAIL = {summary['hard_fail_count']}`** | **`PERF_CLIFF = {summary['perf_cliff_count']}`** | `WARN = {summary['warn_count']}` | `WARN/KNOWN = {summary['warn_known_count']}`",
        f"- **Overall Verdict**: **`{verdict}`**",
        "",
        "---",
        "",
        "## 1. Automated Anomaly Findings (`HARD_FAIL` / `PERF_CLIFF` / `WARN`)",
        "",
    ]

    red_items = [f for f in summary["findings"] if f["status"] in ("HARD_FAIL", "PERF_CLIFF", "WARN", "WARN/KNOWN")]
    if not red_items:
        lines.append("All 5 automated redlines (`R1–R5`) passed with **0 `HARD_FAIL`**, **0 `PERF_CLIFF`**, and **0 `WARN`**.")
    else:
        lines.extend([
            "| Status | Rule | Check ID | Value | Threshold | Detail |",
            "| :---: | :---: | :--- | ---: | :--- | :--- |",
        ])
        for f in red_items:
            lines.append(
                f"| **{f['status']}** | `{f['rule']}` | `{f['check_id']}` | `{f['value']}` | `{f['threshold']}` | {f['detail']} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Full R1–R4 Rule Audit Table",
        "",
        "| Rule | Check ID | Status | Value | Threshold | Detail |",
        "| :---: | :--- | :---: | ---: | :--- | :--- |",
    ])
    for f in summary["findings"]:
        if f["rule"] in ("R1", "R2", "R3", "R4", "OBS"):
            lines.append(
                f"| `{f['rule']}` | `{f['check_id']}` | `{f['status']}` | `{f['value']}` | `{f['threshold']}` | {f['detail']} |"
            )

    # Tier tables
    tier_titles = [
        ("A", "Tier A — Full 23-Key Spine (`CP4, H=HV=64, T_local=8192`)"),
        ("B", "Tier B — `>768 MiB` Rolling Inflection (`CP4, H=HV=64, T_local=16384`)"),
        ("C", "Tier C — Head Geometry & `SameHead / Last Rank / Tail` (`CP4`)"),
        ("D", "Tier D — Non-64 Tail, Multi-Layout, Packed, GVA, `init_state`, `!usePrepareCache` (`CP4`)"),
        ("E", "Tier E — Production `CP8` North-Star Anchors (`CP8`)"),
    ]
    lines.extend(["", "---", "", "## 3. Per-Tier Silicon Measurements", ""])
    for tier_code, title in tier_titles:
        t_recs = [r for r in records if r.get("tier") == tier_code]
        if not t_recs:
            continue
        lines.extend([
            f"### {title}",
            "",
            "| # | Case Name | W | H→HV | T | Layout | Exp/Obs Key | Cache | Med (µs) | P90 (µs) | Unit `c` (µs/H·K) | R0 (µs) | MidMax (µs) | Last (µs) | Last/Mid | HBM (MiB) | R5 |",
            "| -: | :--- | -: | :---: | -: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ])
        for r in sorted(t_recs, key=lambda x: x["id"]):
            obs_k = ",".join(f"K{k}" for k in r.get("observed_keys", [])) or "NONE"
            caches = ",".join(str(c) for c in r.get("observed_caches", [])) or "-"
            hv = r.get("HV", r["H"])
            h_str = f"{r['H']}" if r["H"] == hv else f"{r['H']}→{hv}"
            c_val = f"{r['unit_c']:.3f}" if r.get("unit_c") is not None else "ERR"
            lm_val = f"{r['last_over_mid']:.3f}" if r.get("last_over_mid") is not None else "-"
            lines.append(
                f"| {r['id']:02d} | `{r['name']}` | {r['world']} | {h_str} | {r['T_local']} | {r['layout']} "
                f"| `K{r['expected_key']:02d}/{obs_k}` | `{caches}` "
                f"| {r.get('median_us', 0):.1f} | {r.get('p90_us', 0):.1f} | **{c_val}** "
                f"| {r.get('r0_us', 0):.1f} | {r.get('mid_max_us', 0):.1f} | {r.get('last_us', 0):.1f} "
                f"| {lm_val} | {r.get('peak_hbm_mb', 0):.0f} | `{r.get('r5_status', 'ERR')}` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=str(_THIS_DIR / "atk_flash_kda_cp_fwd_perf_sweep.json"))
    parser.add_argument("--case", help="run only one exact case name")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=9999)
    parser.add_argument("--cards", default=None, help="physical cards, e.g. 0,1,2,3,4,5,6,7")
    parser.add_argument("--max-world", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None, help="override timed b2b iters")
    parser.add_argument("--build-dir", default=os.environ.get("INST", ""))
    parser.add_argument("--jsonl", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze-only", type=Path, default=None, help="re-grade existing JSON/JSONL without NPU")
    args = parser.parse_args()

    t0 = time.time()
    outside_trace_hits = 0

    if args.analyze_only is not None:
        raw_text = args.analyze_only.read_text(encoding="utf-8").strip()
        if raw_text.startswith("{"):
            data = json.loads(raw_text)
            records = data["records"]
            outside_trace_hits = int(data.get("outside_trace_hits", 0))
        else:
            records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        cards_str = args.cards or "0,1,2,3,4,5,6,7"
    else:
        from executor_flash_kda_cp_fwd import _SubprocessNpuPool

        cards_str = args.cards or os.environ.get("KCP_ATK_CARDS", "0,1,2,3,4,5,6,7")
        card_list = [c.strip() for c in cards_str.split(",") if c.strip()]
        os.environ["KCP_ATK_CARDS"] = ",".join(card_list)
        max_world = args.max_world if args.max_world is not None else len(card_list)

        items = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        selected: list[tuple[int, dict[str, Any]]] = []
        for item in items[args.start:args.end]:
            spec = next(
                json.loads(entry["range_values"]) for entry in item["inputs"] if entry["name"] == "case_spec"
            )
            if args.case is not None and spec["name"] != args.case:
                continue
            if int(spec.get("world", 4)) > max_world:
                continue
            selected.append((int(item["id"]), spec))
        if not selected:
            parser.error("no cases matched")

        done_by_name: dict[str, dict[str, Any]] = {}
        if args.resume and args.jsonl and args.jsonl.exists():
            for line in args.jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not rec.get("hard_fail") and rec.get("median_us"):
                    done_by_name[rec["name"]] = rec

        # Order cleanly by (world, session signature) to minimize SHMEM session rebuilds
        # and guarantee CP4 pool closes cleanly before CP8 pool starts.
        ordered = sorted(selected, key=lambda x: (_session_group_key(x), x[0]))

        log_f = None
        if args.jsonl:
            args.jsonl.parent.mkdir(parents=True, exist_ok=True)
            log_f = args.jsonl.open("a" if args.resume else "w", encoding="utf-8")

        pool = _SubprocessNpuPool(trace_key=False)
        observed_logs: set[Path] = set()
        records_by_name: dict[str, dict[str, Any]] = dict(done_by_name)
        try:
            for case_id, spec in ordered:
                cname = spec["name"]
                if cname in done_by_name:
                    print(f"[RESUME SKIP] {cname} med={done_by_name[cname]['median_us']}us", flush=True)
                    continue
                rec: dict[str, Any] = {
                    "id": case_id,
                    "name": cname,
                    "tier": spec.get("tier", "?"),
                    "family": spec.get("family", "?"),
                    "anomaly_group": spec.get("anomaly_group", "?"),
                    "world": int(spec.get("world", 4)),
                    "H": int(spec["H"]),
                    "HV": int(spec.get("HV", spec["H"])),
                    "T_local": int(spec["T_local"]),
                    "layout": str(spec.get("layout", "TND")),
                    "cu": spec.get("cu", [0, int(spec["T_local"]) * int(spec.get("world", 4))]),
                    "expected_key": int(spec.get("expected_key", spec.get("tiling_key", 0))),
                    "expect_nocache": bool(spec.get("expect_nocache", False)),
                }
                try:
                    resp = pool.run_perf_sweep(spec, iters=args.iters)
                    lp = Path(resp["log_path"])
                    observed_logs.add(lp)
                    parsed, _ = _parse_trace_log(lp)
                    hits = parsed.get(cname, [])
                    rec.update({
                        "finite": bool(resp["finite"]),
                        "det": float(resp["det"]),
                        "iters": int(resp["iters"]),
                        "median_us": float(resp["median_us"]),
                        "p90_us": float(resp["p90_us"]),
                        "min_us": float(resp["min_us"]),
                        "max_us": float(resp["max_us"]),
                        "r0_us": float(resp["r0_us"]),
                        "mid_max_us": float(resp["mid_max_us"]),
                        "last_us": float(resp["last_us"]),
                        "per_rank_med_us": resp["per_rank_med_us"],
                        "peak_hbm_mb": float(resp["peak_hbm_mb"]),
                        "unit_c": round(_unit_cost(resp["median_us"], rec["HV"], rec["T_local"]), 4),
                        "observed_keys": sorted({h["kernel_id"] for h in hits}),
                        "observed_caches": sorted({h["cache"] for h in hits}),
                        "observed_protocols": sorted({h["protocol"] for h in hits}),
                        "observed_workers": sorted({h["workers"] for h in hits}),
                        "trace_hit_count": len(hits),
                    })
                except Exception as exc:  # noqa: BLE001
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                    rec["finite"] = False
                    rec["det"] = float("inf")
                    rec["observed_keys"] = []
                    rec["observed_caches"] = []

                records_by_name[cname] = rec
                line = json.dumps(rec, allow_nan=False)
                if log_f:
                    log_f.write(line + "\n")
                    log_f.flush()
                print(
                    f"[{len(records_by_name):02d}/{len(selected):02d}] {cname:34s} "
                    f"K{rec['expected_key']:02d}/{rec.get('observed_keys')} "
                    f"cache={rec.get('observed_caches')} "
                    f"med={rec.get('median_us', -1):8.1f}us "
                    f"c={rec.get('unit_c', -1):6.3f} "
                    f"fin={rec.get('finite')} det={rec.get('det')}",
                    flush=True,
                )
        finally:
            pool.close_all()
            if log_f:
                log_f.close()

        for lp in observed_logs:
            _, out_hits = _parse_trace_log(lp)
            outside_trace_hits += out_hits
            try:
                lp.unlink()
            except OSError:
                pass

        records = sorted(records_by_name.values(), key=lambda x: x["id"])

    elapsed_s = time.time() - t0
    summary = evaluate_rules(records)

    full_payload = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "build_dir": args.build_dir,
        "cards": cards_str,
        "outside_trace_hits": outside_trace_hits,
        "elapsed_s": round(elapsed_s, 2),
        "summary": summary,
        "records": records,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(full_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        md = render_markdown(
            records,
            summary,
            build_dir=args.build_dir,
            cards=cards_str,
            outside_trace_hits=outside_trace_hits,
            elapsed_s=elapsed_s,
        )
        args.md_out.write_text(md, encoding="utf-8")

    print(
        f"ATK_PERF_SWEEP_SUMMARY: cases={summary['total_cases']} "
        f"keys={summary['keys_hit_count']}/23 ge23={summary['key_ge23_count']} "
        f"HARD_FAIL={summary['hard_fail_count']} PERF_CLIFF={summary['perf_cliff_count']} "
        f"WARN={summary['warn_count']} WARN_KNOWN={summary['warn_known_count']} "
        f"outside_trace={outside_trace_hits} elapsed={elapsed_s:.1f}s",
        flush=True,
    )
    if summary["hard_fail_count"] > 0:
        return 1
    if summary["perf_cliff_count"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
