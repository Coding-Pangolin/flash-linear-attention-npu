"""ATK case generator for flash_kda_cp_fwd (Wave 62: ABI v6, 23-Key [0..22], Native GVA).

Generates 3 frozen JSON suites:
  - atk_flash_kda_cp_fwd_mss.json  : 27-case MSS covering ALL 23/23 TilingKeys [0..22]
                                     (26 CP4 cases hitting [0..22] + 1 CP8 k22_twowave,
                                      including k0_mr/k6_mr/k16_flat/k22_twowave, all 7 train keys
                                      [13..15, 19..21] + K22, 1-Pass/2-Pass, !usePrepareCache, GVA)
  - atk_flash_kda_cp_fwd.json      : Comprehensive frozen accuracy matrix covering all 23/23 keys,
                                     unaligned tails T in {1,31,32,33,63,64,65,193,257,4096},
                                     Wave 61 GVA (G in {1,2,3,4,8} x 4 layouts x non-contig views x
                                     Dense/Packed x initial_state x infer/train), and Wave 62 ABI v6
                                     (CP4/CP8, H=64/128 multi-wave, max_cache_mb !usePrepareCache)
  - atk_flash_kda_cp_fwd_perf.json : Representative perf baseline suite (G=1 and G=4, CP4 and CP8)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
    from atk.configs.case_config import CaseConfig
except ModuleNotFoundError as exc:
    if exc.name != "atk":
        raise
    CaseGenerator = None
    GENERATOR_REGISTRY = None
    CaseConfig = None

OP_NAME = "flash_kda_cp_fwd"
ACLNN_NAME = "FlashKdaCpFwd"
SOC = "ascend950"
SEED0 = 20261221

DOUBLE_BENCHMARK_STANDARD = {
    "acc": {
        "cv_fused_double_benchmark": {
            "max_re_ratio": 5,
            "avg_re_ratio": 1.5,
            "root_mean_squared_ratio": 1.5,
        }
    },
    "perf": "not_key",
}

MIXED_TOLERANCE_STANDARD = {
    "acc": "mixed_tolerance_bm",
    "perf": "not_key",
}


def _spec(
    name: str,
    *,
    t_local: int,
    h: int,
    hv: int | None = None,
    world: int = 4,
    cu: list[int] | None = None,
    layout: str = "TND",
    view_mode: str = "contig",
    gate_mean: float = -6.0,
    slow_mixed: bool = False,
    v_scale: float = 0.5,
    nz: bool = False,
    svf: bool = False,
    gate_dtype: str = "fp32",
    beta_dtype: str = "fp32",
    use_qk_l2norm: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid: bool = True,
    safe_gate: bool = True,
    lower_bound: float | None = -5.0,
    save_training: bool = False,
    disable_recompute: bool = False,
    output_final_state: bool = True,
    return_intermediate_states: bool = False,
    initial_state: bool = False,
    initial_state_mask: list[bool] | None = None,
    exchange_mode: str = "hierarchical_scan",
    multiroot: bool | None = True,
    max_cache_mb: int | None = None,
    mr_2wave: bool = False,
    mr_force: bool = False,
    force_fast_scan: bool = False,
    strict_agree: bool = False,
    virtual_local_world_size: int | None = None,
    tiling_key: int = 0,
    expect_nocache: bool = False,
    seed: int = SEED0,
    tier: str | None = None,
    family: str | None = None,
    anomaly_group: str | None = None,
) -> dict[str, Any]:
    hv_val = h if hv is None else hv
    assert 1 <= h <= hv_val <= 128 and hv_val % h == 0, f"bad GVA ({h}, {hv_val}) for {name}"
    t_global = t_local * world
    cu_list = cu if cu is not None else [0, t_global]
    assert cu_list[0] == 0 and cu_list[-1] == t_global, f"bad cu {cu_list} for {name}"
    if not use_gate_in_kernel or not safe_gate:
        lower_bound = None
    spec: dict[str, Any] = {
        "name": name,
        "op": OP_NAME,
        "T_local": t_local,
        "world": world,
        "H": h,
        "HV": hv_val,
        "K": 128,
        "V": 128,
        "cu": cu_list,
        "layout": layout,
        "view_mode": view_mode,
        "gate_mean": gate_mean,
        "gate_std": 0.5,
        "slow_mixed": slow_mixed,
        "v_scale": v_scale,
        "nz": nz,
        "svf": svf,
        "gate_dtype": gate_dtype,
        "beta_dtype": beta_dtype,
        "use_qk_l2norm": use_qk_l2norm,
        "use_gate_in_kernel": use_gate_in_kernel,
        "use_beta_sigmoid": use_beta_sigmoid,
        "safe_gate": safe_gate,
        "lower_bound": lower_bound,
        "save_training": save_training,
        "disable_recompute": disable_recompute,
        "output_final_state": output_final_state,
        "return_intermediate_states": return_intermediate_states,
        "initial_state": initial_state,
        "exchange_mode": exchange_mode,
        "multiroot": multiroot,
        "max_cache_mb": max_cache_mb,
        "mr_2wave": mr_2wave,
        "mr_force": mr_force,
        "force_fast_scan": force_fast_scan,
        "strict_agree": strict_agree,
        "scale": 128.0 ** -0.5,
        "tiling_key": tiling_key,
        "expected_key": tiling_key,
        "expect_nocache": expect_nocache,
        "soc": SOC,
        "seed": seed,
    }
    if initial_state_mask is not None:
        spec["initial_state_mask"] = initial_state_mask
    if virtual_local_world_size is not None:
        spec["_virtual_local_world_size"] = virtual_local_world_size
    if tier is not None:
        spec["tier"] = tier
    if family is not None:
        spec["family"] = family
    if anomaly_group is not None:
        spec["anomaly_group"] = anomaly_group
    return spec


# =============================================================================
# 1. MSS Suite: Minimum Full-Key Suite covering ALL 23/23 TilingKeys [0..22]
#    (26 CP4 cases prove all 23/23 keys [0..22] + GVA + !usePrepareCache + init_state;
#     plus 1 CP8 k22_twowave case when 8 cards are available.)
# =============================================================================
FROZEN_MSS_SPECS: list[dict[str, Any]] = [
    # --- Keys 0..3: MR Infer Bounded (gate=0) x {L2, Raw} x {Sig, Raw} ---
    _spec("mss_k00_mr_bnd_l2_sig",  t_local=65, h=28, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=True,  use_beta_sigmoid=True,  tiling_key=0, seed=3000),
    _spec("mss_k01_mr_bnd_l2_raw",  t_local=65, h=28, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=True,  use_beta_sigmoid=False, tiling_key=1, seed=3001),
    _spec("mss_k02_mr_bnd_raw_sig", t_local=65, h=28, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=False, use_beta_sigmoid=True,  tiling_key=2, seed=3002),
    _spec("mss_k03_mr_bnd_raw_raw", t_local=65, h=28, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=False, use_beta_sigmoid=False, tiling_key=3, seed=3003),
    # --- Keys 4..7: MR Infer Direct (gate=1, includes k6_mr) ---
    _spec("mss_k04_mr_dir_l2_sig",  t_local=65, h=28, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=True,  tiling_key=4, seed=3004),
    _spec("mss_k05_mr_dir_l2_raw",  t_local=65, h=28, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=False, tiling_key=5, seed=3005),
    _spec("mss_k06_mr_dir_raw_sig", t_local=65, h=28, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,  tiling_key=6, seed=3006),
    _spec("mss_k07_mr_dir_raw_raw", t_local=65, h=28, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=False, tiling_key=7, seed=3007),
    # --- Keys 8..11: MR Infer Softplus (gate=2) ---
    _spec("mss_k08_mr_sp_l2_sig",   t_local=65, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=True,  tiling_key=8, seed=3008),
    _spec("mss_k09_mr_sp_l2_raw",   t_local=65, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=False, tiling_key=9, seed=3009),
    _spec("mss_k10_mr_sp_raw_sig",  t_local=65, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,  tiling_key=10, seed=3010),
    _spec("mss_k11_mr_sp_raw_raw",  t_local=65, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=False, tiling_key=11, seed=3011),
    # --- Key 12: MR Infer with intermediate states h ---
    _spec("mss_k12_mr_infer_h",     t_local=64, h=28, slow_mixed=True, nz=True,
          return_intermediate_states=True, tiling_key=12, seed=3012),
    # --- Keys 13..15: MR Training (Recompute Fused, Recompute Flex, Train Saved Flex) ---
    _spec("mss_k13_mr_tr_rec_fused", t_local=64, h=28, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, tiling_key=13, seed=3013),
    _spec("mss_k14_mr_tr_rec_flex",  t_local=64, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True, safe_gate=False, lower_bound=None,
          save_training=True, disable_recompute=False, tiling_key=14, seed=3014),
    _spec("mss_k15_mr_tr_saved",     t_local=64, h=28, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True, tiling_key=15, seed=3015),
    # --- Keys 16..18: Flat Infer (Fused = k16_flat, Flex, H-Flex) ---
    _spec("mss_k16_flat_infer_fused", t_local=65, h=32, slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=16, seed=3016),
    _spec("mss_k17_flat_infer_flex",  t_local=65, h=32, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=17, seed=3017),
    _spec("mss_k18_flat_infer_h",     t_local=64, h=32, slow_mixed=True, nz=True,
          return_intermediate_states=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=18, seed=3018),
    # --- Keys 19..21: Flat Training (Recompute Fused, Recompute Flex, Train Saved Flex) ---
    _spec("mss_k19_flat_tr_rec_fused", t_local=64, h=28, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=19, seed=3019),
    _spec("mss_k20_flat_tr_rec_flex",  t_local=64, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True, safe_gate=False, lower_bound=None,
          save_training=True, disable_recompute=False,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=20, seed=3020),
    _spec("mss_k21_flat_tr_saved",     t_local=64, h=28, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=21, seed=3021),
    # --- Key 22: COMM_FALLBACK (HierWave on CP4 -> 2-Pass; plus TwoWave on CP8) ---
    _spec("mss_k22_comm_hierwave_cp4", t_local=64, h=64, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=False, virtual_local_world_size=2,
          tiling_key=22, seed=3022),
    # --- MSS Special Representatives: GVA Infer, !usePrepareCache (cache=0), GVA Train + init_state ---
    _spec("mss_k00_gva_g4_rep",        t_local=65, h=8, hv=32, slow_mixed=True, nz=True,
          tiling_key=0, seed=3023),
    _spec("mss_k16_nocache_fallback",  t_local=1024, h=32, slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False, max_cache_mb=64,
          tiling_key=16, expect_nocache=True, seed=3024),
    _spec("mss_k13_train_gva_init",    t_local=64, h=8, hv=32, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, initial_state=True,
          tiling_key=13, seed=3025),
    _spec("mss_k22_twowave_cp8",       t_local=256, h=64, world=8, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=True, mr_2wave=True, virtual_local_world_size=2,
          tiling_key=22, seed=3026),
]


# =============================================================================
# 2. Full Accuracy Matrix (68 cases: 61 CP4 + 7 CP8)
#    Covers ALL 23/23 TilingKeys [0..22], unaligned tails {1,31,32,33,63,64,65,193,257,4096},
#    Wave 61 GVA (G in {1,2,3,4,8} x 4 layouts x non-contig views x Dense/Packed x init x infer/train),
#    and Wave 62 ABI v6 (CP4/CP8, H=64/128 multi-wave, max_cache_mb !usePrepareCache).
# =============================================================================
FROZEN_ACCURACY_SPECS: list[dict[str, Any]] = [
    # --- Section A: Unaligned Tail Lengths T in {1, 31, 32, 33, 63, 64, 65, 193, 257, 4096} ---
    _spec("acc_k00_T1_H28",              t_local=1,    h=28, tiling_key=0, seed=1001),
    _spec("acc_k00_T31_H28",             t_local=31,   h=28, tiling_key=0, seed=1002),
    _spec("acc_k00_T32_H28",             t_local=32,   h=28, tiling_key=0, seed=1003),
    _spec("acc_k00_T33_H28",             t_local=33,   h=28, tiling_key=0, seed=1004),
    _spec("acc_k00_T63_H28_nz",          t_local=63,   h=28, slow_mixed=True, nz=True, tiling_key=0, seed=1005),
    _spec("acc_k00_T64_H28_nz",          t_local=64,   h=28, slow_mixed=True, nz=True, tiling_key=0, seed=1006),
    _spec("acc_k00_T65_H28_nz",          t_local=65,   h=28, slow_mixed=True, nz=True, tiling_key=0, seed=1007),
    _spec("acc_k00_T193_H28",            t_local=193,  h=28, slow_mixed=True, nz=True, tiling_key=0, seed=1008),
    _spec("acc_k00_T257_H28_ultraslow",  t_local=257,  h=28, gate_mean=-10.0, v_scale=2.0, nz=True, tiling_key=0, seed=1009),
    _spec("acc_k00_T4096_H16_long",      t_local=4096, h=16, slow_mixed=True, nz=True, tiling_key=0, seed=1010),

    # --- Section B: Dtypes, state_v_first, output_final_state=False, Packed & Local-Only ---
    _spec("acc_k00_T193_H28_vfirst",     t_local=193, h=28, slow_mixed=True, nz=True, svf=True, tiling_key=0, seed=1011),
    _spec("acc_k00_T193_H28_nofinal",    t_local=193, h=28, slow_mixed=True, nz=True, output_final_state=False, tiling_key=0, seed=1012),
    _spec("acc_k00_T193_bf16g_bf16b",    t_local=193, h=28, slow_mixed=True, nz=True, gate_dtype="bf16", beta_dtype="bf16", tiling_key=0, seed=1013),
    _spec("acc_k00_T193_fp32g_bf16b",    t_local=193, h=28, slow_mixed=True, nz=True, gate_dtype="fp32", beta_dtype="bf16", tiling_key=0, seed=1014),
    _spec("acc_k00_T193_bf16g_fp32b",    t_local=193, h=28, slow_mixed=True, nz=True, gate_dtype="bf16", beta_dtype="fp32", tiling_key=0, seed=1015),
    _spec("acc_k16_T193_packed_3seg",    t_local=193, h=28, cu=[0, 210, 612, 772], slow_mixed=True, nz=True, tiling_key=16, seed=1016),
    _spec("acc_k00_T193_packed_span4",   t_local=193, h=28, cu=[0, 20, 772], slow_mixed=True, nz=True, tiling_key=0, seed=1017),
    _spec("acc_k16_T128_nocomm",         t_local=128, h=28, cu=[0, 128, 256, 384, 512], slow_mixed=True, nz=True, tiling_key=16, seed=1018),

    # --- Section C: Complete 12 MR Math Keys [0..11] + K12..K22 Full Coverage ---
    _spec("acc_k01_mr_bnd_l2_raw",       t_local=97, h=28, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=True,  use_beta_sigmoid=False, tiling_key=1, seed=1019),
    _spec("acc_k02_mr_bnd_raw_sig",      t_local=97, h=28, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=False, use_beta_sigmoid=True,  tiling_key=2, seed=1020),
    _spec("acc_k03_mr_bnd_raw_raw",      t_local=97, h=28, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=False, use_beta_sigmoid=False, tiling_key=3, seed=1021),
    _spec("acc_k04_mr_dir_l2_sig",       t_local=97, h=28, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=True,  tiling_key=4, seed=1022),
    _spec("acc_k05_mr_dir_l2_raw",       t_local=97, h=28, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=False, tiling_key=5, seed=1023),
    _spec("acc_k06_mr_dir_raw_sig",      t_local=129, h=32, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,  tiling_key=6, seed=1024),
    _spec("acc_k07_mr_dir_raw_raw",      t_local=97, h=28, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=False, tiling_key=7, seed=1025),
    _spec("acc_k08_mr_sp_l2_sig",        t_local=97, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=True,  tiling_key=8, seed=1026),
    _spec("acc_k09_mr_sp_l2_raw",        t_local=97, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=False, tiling_key=9, seed=1027),
    _spec("acc_k10_mr_sp_raw_sig",       t_local=97, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,  tiling_key=10, seed=1028),
    _spec("acc_k11_mr_sp_raw_raw",       t_local=97, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=False, tiling_key=11, seed=1029),
    _spec("acc_k12_mr_infer_h_dense",    t_local=128, h=28, slow_mixed=True, nz=True,
          return_intermediate_states=True, tiling_key=12, seed=1030),
    _spec("acc_k13_mr_tr_rec_fused",     t_local=128, h=32, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, tiling_key=13, seed=1031),
    _spec("acc_k14_mr_tr_rec_flex",      t_local=128, h=28, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True, safe_gate=False, lower_bound=None,
          save_training=True, disable_recompute=False, tiling_key=14, seed=1032),
    _spec("acc_k15_mr_tr_saved_full",    t_local=128, h=32, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True, tiling_key=15, seed=1033),
    _spec("acc_k16_flat_infer_fused",    t_local=129, h=32, slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=16, seed=1034),
    _spec("acc_k17_flat_infer_flex",     t_local=129, h=32, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=17, seed=1035),
    _spec("acc_k18_flat_infer_h",        t_local=128, h=32, slow_mixed=True, nz=True,
          return_intermediate_states=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=18, seed=1036),
    _spec("acc_k19_flat_tr_rec_fused",   t_local=128, h=32, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=19, seed=1037),
    _spec("acc_k20_flat_tr_rec_flex",    t_local=128, h=28, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          save_training=True, disable_recompute=False,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=20, seed=1038),
    _spec("acc_k21_flat_tr_saved_full",  t_local=128, h=32, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=21, seed=1039),
    _spec("acc_k22_comm_hier_cp4",       t_local=128, h=28, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=False, virtual_local_world_size=2,
          tiling_key=22, seed=1040),
    _spec("acc_k22_comm_hierwave_cp4",   t_local=128, h=64, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=False, virtual_local_world_size=2,
          tiling_key=22, seed=1041),

    # --- Section D: Wave 61 Native GVA Matrix ---
    # G in {1, 2, 3, 4, 8} x 4 layouts (TND/BSND/BNSD/NTD) x non-contig views (qkv_split/transpose)
    # x Dense/Packed x initial_state (+ mask) x Infer/Train (K13/K15/K19/K21)
    _spec("acc_gva_G1_TND_qkvsplit",     t_local=97, h=32, hv=32, layout="TND",  view_mode="qkv_split", slow_mixed=True, nz=True, tiling_key=0, seed=1101),
    _spec("acc_gva_G2_BSND_contig",      t_local=97, h=16, hv=32, layout="BSND", view_mode="contig",    slow_mixed=True, nz=True, tiling_key=0, seed=1102),
    _spec("acc_gva_G2_BNSD_transpose",   t_local=97, h=16, hv=32, layout="BNSD", view_mode="transpose", slow_mixed=True, nz=True, tiling_key=0, seed=1103),
    _spec("acc_gva_G3_TND_contig",       t_local=97, h=8,  hv=24, layout="TND",  view_mode="contig",    slow_mixed=True, nz=True, tiling_key=0, seed=1104),
    _spec("acc_gva_G3_NTD_qkvsplit",     t_local=97, h=16, hv=48, layout="NTD",  view_mode="qkv_split", slow_mixed=True, nz=True, tiling_key=0, seed=1105),
    _spec("acc_gva_G4_BSND_transpose",   t_local=97, h=8,  hv=32, layout="BSND", view_mode="transpose", slow_mixed=True, nz=True, tiling_key=0, seed=1106),
    _spec("acc_gva_G4_TND_qkvsplit",     t_local=97, h=16, hv=64, layout="TND",  view_mode="qkv_split", slow_mixed=True, nz=True, tiling_key=0, seed=1107),
    _spec("acc_gva_G8_BNSD_qkvsplit",    t_local=97, h=4,  hv=32, layout="BNSD", view_mode="qkv_split", slow_mixed=True, nz=True, tiling_key=0, seed=1108),
    _spec("acc_gva_G8_NTD_transpose",    t_local=97, h=8,  hv=64, layout="NTD",  view_mode="transpose", slow_mixed=True, nz=True, tiling_key=0, seed=1109),
    _spec("acc_gva_G4_k6_direct",        t_local=97, h=8,  hv=32, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          tiling_key=6, seed=1110),
    _spec("acc_gva_G4_packed_init_mask", t_local=97, h=8,  hv=32, cu=[0, 120, 290, 388],
          initial_state=True, initial_state_mask=[True, False, True], slow_mixed=True, nz=True,
          tiling_key=16, seed=1111),
    _spec("acc_gva_G4_dense_init_svf",   t_local=97, h=8,  hv=32, initial_state=True, svf=True,
          slow_mixed=True, nz=True, tiling_key=0, seed=1112),
    _spec("acc_gva_G4_train_k13_mr",     t_local=96, h=8,  hv=32, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, initial_state=True, tiling_key=13, seed=1113),
    _spec("acc_gva_G4_train_k15_mr",     t_local=96, h=8,  hv=32, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True, tiling_key=15, seed=1114),
    _spec("acc_gva_G8_train_k19_flat",   t_local=96, h=4,  hv=32, layout="BSND", view_mode="transpose",
          slow_mixed=True, nz=True, save_training=True, disable_recompute=False,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=19, seed=1115),
    _spec("acc_gva_G3_train_k21_flat",   t_local=96, h=8,  hv=24, layout="BNSD", view_mode="qkv_split",
          slow_mixed=True, nz=True, save_training=True, disable_recompute=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=21, seed=1116),

    # --- Section E: Wave 62 ABI v6 Specials (H=64/128 multi-wave, !usePrepareCache, CP4 & CP8) ---
    _spec("acc_v6_cp4_H64_2wave",        t_local=193, h=64,  slow_mixed=True, nz=True, tiling_key=0, seed=1201),
    _spec("acc_v6_cp4_H128_4wave",       t_local=128, h=128, slow_mixed=True, nz=True, tiling_key=0, seed=1202),
    _spec("acc_v6_cp4_gva_G4_HV128",     t_local=128, h=32,  hv=128, slow_mixed=True, nz=True, tiling_key=0, seed=1203),
    _spec("acc_v6_cp4_k16_nocache_H64",  t_local=1024, h=64, slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False, max_cache_mb=64,
          tiling_key=16, expect_nocache=True, seed=1204),
    _spec("acc_v6_cp4_k0_lowcache_H64",  t_local=1024, h=64, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=True, max_cache_mb=64,
          tiling_key=0, seed=1205),
    _spec("acc_v6_cp4_k6_lowcache_H64",  t_local=1024, h=64, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          exchange_mode="hierarchical_scan", multiroot=True, max_cache_mb=64,
          tiling_key=6, seed=1206),

    # --- CP8 Cases (executed when 8 idle NPUs are available; explicitly tracked if 4-card only) ---
    _spec("acc_v6_cp8_k00_mr_H64",       t_local=256, h=64, world=8, slow_mixed=True, nz=True, tiling_key=0, seed=1301),
    _spec("acc_v6_cp8_k06_mr_H64",       t_local=256, h=64, world=8, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          tiling_key=6, seed=1302),
    _spec("acc_v6_cp8_k16_flat_H64",     t_local=256, h=64, world=8, slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=16, seed=1303),
    _spec("acc_v6_cp8_k22_twowave_H64",  t_local=256, h=64, world=8, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=True, mr_2wave=True, virtual_local_world_size=2,
          tiling_key=22, seed=1304),
    _spec("acc_v6_cp8_k22_twowave_H128", t_local=256, h=128, world=8, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=True, mr_2wave=True, virtual_local_world_size=2,
          tiling_key=22, seed=1305),
    _spec("acc_v6_cp8_gva_G4_HV64",      t_local=256, h=16, hv=64, world=8, slow_mixed=True, nz=True,
          initial_state=True, tiling_key=0, seed=1306),
    _spec("acc_v6_cp8_train_gva_G4_k13", t_local=128, h=16, hv=64, world=8, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, tiling_key=13, seed=1307),
]


# =============================================================================
# 3. Performance Baseline Suite (G=1 and G=4, CP4 and CP8)
# =============================================================================
FROZEN_PERF_SPECS: list[dict[str, Any]] = [
    _spec("perf_cp4_G1_H28_4K_mr",      t_local=4096, h=28, hv=28,  world=4, slow_mixed=True, nz=True, tiling_key=0, seed=2001),
    _spec("perf_cp4_G1_H32_4K_mr",      t_local=4096, h=32, hv=32,  world=4, slow_mixed=True, nz=True, tiling_key=0, seed=2002),
    _spec("perf_cp4_G1_H64_4K_mr",      t_local=4096, h=64, hv=64,  world=4, slow_mixed=True, nz=True, tiling_key=0, seed=2003),
    _spec("perf_cp4_G1_H64_4K_flat",    t_local=4096, h=64, hv=64,  world=4, slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False, tiling_key=16, seed=2004),
    _spec("perf_cp4_G1_H32_8K_mr",      t_local=8192, h=32, hv=32,  world=4, slow_mixed=True, nz=True, tiling_key=0, seed=2005),
    _spec("perf_cp4_G1_H32_4K_tr13",    t_local=4096, h=32, hv=32,  world=4, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, tiling_key=13, seed=2006),
    _spec("perf_cp4_G1_H32_4K_tr15",    t_local=4096, h=32, hv=32,  world=4, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True, tiling_key=15, seed=2007),
    _spec("perf_cp4_G4_H8_HV32_4K_mr",  t_local=4096, h=8,  hv=32,  world=4, slow_mixed=True, nz=True, tiling_key=0, seed=2008),
    _spec("perf_cp4_G4_H16_HV64_4K_mr", t_local=4096, h=16, hv=64,  world=4, slow_mixed=True, nz=True, tiling_key=0, seed=2009),
    _spec("perf_cp4_G4_H16_HV64_4K_tr", t_local=4096, h=16, hv=64,  world=4, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, tiling_key=13, seed=2010),
    _spec("perf_cp8_G1_H64_4K_mr",      t_local=4096, h=64, hv=64,  world=8, slow_mixed=True, nz=True, tiling_key=0, seed=2011),
    _spec("perf_cp8_G4_H16_HV64_4K_mr", t_local=4096, h=16, hv=64,  world=8, slow_mixed=True, nz=True, tiling_key=0, seed=2012),
]


# =============================================================================
# 4. Full 23-Key 63-Case Boundary Performance Sweep Suite
#    Tiers A (23) + B (10) + C (11) + D (13) + E (6) = 63 cases covering [0..22] x 5 inflections.
# =============================================================================
FROZEN_PERF_SWEEP_SPECS: list[dict[str, Any]] = [
    # --- Tier A: Full 23-Key Spine (23 cases, CP4, H=HV=64, T_local=8192, single-wave batchW=64) ---
    _spec("sw_a_k00_mr_bnd_l2_sig_8k",    t_local=8192, h=64, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=True,  use_beta_sigmoid=True,
          tiling_key=0,  seed=4001, tier="A", family="mr_bnd",          anomaly_group="R1_mr_bnd"),
    _spec("sw_a_k01_mr_bnd_l2_raw_8k",    t_local=8192, h=64, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=True,  use_beta_sigmoid=False,
          tiling_key=1,  seed=4002, tier="A", family="mr_bnd",          anomaly_group="R1_mr_bnd"),
    _spec("sw_a_k02_mr_bnd_raw_sig_8k",   t_local=8192, h=64, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=False, use_beta_sigmoid=True,
          tiling_key=2,  seed=4003, tier="A", family="mr_bnd",          anomaly_group="R1_mr_bnd"),
    _spec("sw_a_k03_mr_bnd_raw_raw_8k",   t_local=8192, h=64, slow_mixed=True, nz=True,
          use_gate_in_kernel=True,  safe_gate=True,  lower_bound=-5.0, use_qk_l2norm=False, use_beta_sigmoid=False,
          tiling_key=3,  seed=4004, tier="A", family="mr_bnd",          anomaly_group="R1_mr_bnd"),
    _spec("sw_a_k04_mr_dir_l2_sig_8k",    t_local=8192, h=64, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=True,
          tiling_key=4,  seed=4005, tier="A", family="mr_dir",          anomaly_group="R1_mr_dir"),
    _spec("sw_a_k05_mr_dir_l2_raw_8k",    t_local=8192, h=64, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=False,
          tiling_key=5,  seed=4006, tier="A", family="mr_dir",          anomaly_group="R1_mr_dir"),
    _spec("sw_a_k06_mr_dir_raw_sig_8k",   t_local=8192, h=64, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          tiling_key=6,  seed=4007, tier="A", family="mr_dir",          anomaly_group="R1_mr_dir"),
    _spec("sw_a_k07_mr_dir_raw_raw_8k",   t_local=8192, h=64, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=False,
          tiling_key=7,  seed=4008, tier="A", family="mr_dir",          anomaly_group="R1_mr_dir"),
    _spec("sw_a_k08_mr_sp_l2_sig_8k",     t_local=8192, h=64, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=True,
          tiling_key=8,  seed=4009, tier="A", family="mr_sp",           anomaly_group="R1_mr_sp"),
    _spec("sw_a_k09_mr_sp_l2_raw_8k",     t_local=8192, h=64, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=True,  use_beta_sigmoid=False,
          tiling_key=9,  seed=4010, tier="A", family="mr_sp",           anomaly_group="R1_mr_sp"),
    _spec("sw_a_k10_mr_sp_raw_sig_8k",    t_local=8192, h=64, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          tiling_key=10, seed=4011, tier="A", family="mr_sp",           anomaly_group="R1_mr_sp"),
    _spec("sw_a_k11_mr_sp_raw_raw_8k",    t_local=8192, h=64, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True,  safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=False,
          tiling_key=11, seed=4012, tier="A", family="mr_sp",           anomaly_group="R1_mr_sp"),
    _spec("sw_a_k12_mr_infer_h_8k",       t_local=8192, h=64, slow_mixed=True, nz=True,
          return_intermediate_states=True,
          tiling_key=12, seed=4013, tier="A", family="mr_saved_h",      anomaly_group="R2_rolling_base"),
    _spec("sw_a_k13_mr_tr_rec_fused_8k",  t_local=8192, h=64, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4014, tier="A", family="mr_tr_rec",       anomaly_group="R1_mr_tr_rec"),
    _spec("sw_a_k14_mr_tr_rec_flex_8k",   t_local=8192, h=64, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True, safe_gate=False, lower_bound=None,
          save_training=True, disable_recompute=False,
          tiling_key=14, seed=4015, tier="A", family="mr_tr_rec",       anomaly_group="R1_mr_tr_rec"),
    _spec("sw_a_k15_mr_tr_saved_8k",      t_local=8192, h=64, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True,
          tiling_key=15, seed=4016, tier="A", family="mr_tr_saved",     anomaly_group="R2_rolling_base"),
    _spec("sw_a_k16_flat_infer_fused_8k", t_local=8192, h=64, layout="BNSD", slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=16, seed=4017, tier="A", family="flat_infer",      anomaly_group="R4_flat_vs_mr"),
    _spec("sw_a_k17_flat_infer_flex_8k",  t_local=8192, h=64, layout="BNSD", gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=False, use_beta_sigmoid=True,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=17, seed=4018, tier="A", family="flat_infer_flex", anomaly_group="R5_integrity"),
    _spec("sw_a_k18_flat_infer_h_8k",     t_local=8192, h=64, layout="BNSD", slow_mixed=True, nz=True,
          return_intermediate_states=True,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=18, seed=4019, tier="A", family="flat_saved_h",    anomaly_group="R5_integrity"),
    _spec("sw_a_k19_flat_tr_rec_fused_8k", t_local=8192, h=64, layout="BNSD", slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=19, seed=4020, tier="A", family="flat_tr_rec",     anomaly_group="R1_flat_tr_rec"),
    _spec("sw_a_k20_flat_tr_rec_flex_8k", t_local=8192, h=64, layout="BNSD", gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True, safe_gate=False, lower_bound=None,
          save_training=True, disable_recompute=False,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=20, seed=4021, tier="A", family="flat_tr_rec",     anomaly_group="R1_flat_tr_rec"),
    _spec("sw_a_k21_flat_tr_saved_8k",    t_local=8192, h=64, layout="BNSD", slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=21, seed=4022, tier="A", family="flat_tr_saved",   anomaly_group="R2_rolling_base"),
    _spec("sw_a_k22_comm_hierwave_8k",    t_local=8192, h=64, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=False, virtual_local_world_size=2,
          tiling_key=22, seed=4023, tier="A", family="comm_fallback",   anomaly_group="R5_integrity"),

    # --- Tier B: >768 MiB Rolling Inflection Sweep (10 cases, CP4, H=HV=64, T_local=16384) ---
    _spec("sw_b_k00_16k",      t_local=16384, h=64, slow_mixed=True, nz=True,
          tiling_key=0,  seed=4101, tier="B", family="mr_bnd",      anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k04_16k",      t_local=16384, h=64, gate_mean=-1.5,
          use_gate_in_kernel=False, safe_gate=False, lower_bound=None, use_qk_l2norm=True, use_beta_sigmoid=True,
          tiling_key=4,  seed=4102, tier="B", family="mr_dir",      anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k08_16k",      t_local=16384, h=64, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True, safe_gate=False, lower_bound=None, use_qk_l2norm=True, use_beta_sigmoid=True,
          tiling_key=8,  seed=4103, tier="B", family="mr_sp",       anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k12_16k",      t_local=16384, h=64, slow_mixed=True, nz=True,
          return_intermediate_states=True,
          tiling_key=12, seed=4104, tier="B", family="mr_saved_h",  anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k13_16k",      t_local=16384, h=64, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4105, tier="B", family="mr_tr_rec",   anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k14_16k",      t_local=16384, h=64, gate_mean=-1.5, nz=True,
          use_gate_in_kernel=True, safe_gate=False, lower_bound=None,
          save_training=True, disable_recompute=False,
          tiling_key=14, seed=4106, tier="B", family="mr_tr_rec",   anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k15_16k",      t_local=16384, h=64, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True,
          tiling_key=15, seed=4107, tier="B", family="mr_tr_saved", anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k16_bnsd_16k", t_local=16384, h=64, layout="BNSD", slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=16, seed=4108, tier="B", family="flat_infer",  anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k19_bnsd_16k", t_local=16384, h=64, layout="BNSD", slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=19, seed=4109, tier="B", family="flat_tr_rec", anomaly_group="R2_rolling_16k"),
    _spec("sw_b_k21_bnsd_16k", t_local=16384, h=64, layout="BNSD", slow_mixed=True, nz=True,
          save_training=True, disable_recompute=True,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=21, seed=4110, tier="B", family="flat_tr_saved", anomaly_group="R2_rolling_16k"),

    # --- Tier C: Head Geometry & SameHead / Last Rank / Tail (11 cases, CP4) ---
    _spec("sw_c_k00_h16_8k",       t_local=8192,  h=16,  slow_mixed=True, nz=True,
          tiling_key=0,  seed=4201, tier="C", family="mr_bnd",      anomaly_group="R3_head_scale"),
    _spec("sw_c_k00_h32_8k",       t_local=8192,  h=32,  slow_mixed=True, nz=True,
          tiling_key=0,  seed=4202, tier="C", family="mr_bnd",      anomaly_group="R3_head_scale"),
    _spec("sw_c_k00_h48_16k",      t_local=16384, h=48,  slow_mixed=True, nz=True,
          tiling_key=0,  seed=4203, tier="C", family="mr_bnd",      anomaly_group="R3_head_scale"),
    _spec("sw_c_k00_h96_8k",       t_local=8192,  h=96,  slow_mixed=True, nz=True,
          tiling_key=0,  seed=4204, tier="C", family="mr_bnd",      anomaly_group="R3_head_scale"),
    _spec("sw_c_k00_h128_8k",      t_local=8192,  h=128, slow_mixed=True, nz=True,
          tiling_key=0,  seed=4205, tier="C", family="mr_bnd",      anomaly_group="R3_head_scale"),
    _spec("sw_c_k13_h16_8k",       t_local=8192,  h=16,  slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4206, tier="C", family="mr_tr_rec",   anomaly_group="R3_head_scale"),
    _spec("sw_c_k13_h32_16k",      t_local=16384, h=32,  slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4207, tier="C", family="mr_tr_rec",   anomaly_group="R3_head_scale"),
    _spec("sw_c_k13_h48_16k",      t_local=16384, h=48,  slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4208, tier="C", family="mr_tr_rec",   anomaly_group="R3_head_scale"),
    _spec("sw_c_k13_h96_8k",       t_local=8192,  h=96,  slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4209, tier="C", family="mr_tr_rec",   anomaly_group="R3_head_scale"),
    _spec("sw_c_k19_bnsd_h32_16k", t_local=16384, h=32,  layout="BNSD", slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=19, seed=4210, tier="C", family="flat_tr_rec", anomaly_group="R3_head_scale"),
    _spec("sw_c_k19_bnsd_h96_8k",  t_local=8192,  h=96,  layout="BNSD", slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=19, seed=4211, tier="C", family="flat_tr_rec", anomaly_group="R3_head_scale_known"),

    # --- Tier D: Non-64 Tail, Multi-Layout, Packed, GVA, initial_state, !usePrepareCache (13 cases, CP4) ---
    _spec("sw_d_k00_tail_8224",               t_local=8224,  h=64, slow_mixed=True, nz=True,
          tiling_key=0,  seed=4301, tier="D", family="mr_bnd",      anomaly_group="R4_tail_unaligned"),
    _spec("sw_d_k13_tail_8224",               t_local=8224,  h=64, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4302, tier="D", family="mr_tr_rec",   anomaly_group="R4_tail_unaligned"),
    _spec("sw_d_k19_bnsd_h32_tail_8224",      t_local=8224,  h=32, layout="BNSD", slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=19, seed=4303, tier="D", family="flat_tr_rec", anomaly_group="R4_tail_unaligned"),
    _spec("sw_d_k16_bsnd_8k",                 t_local=8192,  h=64, layout="BSND", slow_mixed=True, nz=True,
          exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=16, seed=4304, tier="D", family="flat_infer",  anomaly_group="R4_layout"),
    _spec("sw_d_k19_bsnd_16k",                t_local=16384, h=64, layout="BSND", slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=19, seed=4305, tier="D", family="flat_tr_rec", anomaly_group="R4_layout"),
    _spec("sw_d_k19_ntd_16k",                 t_local=16384, h=64, layout="NTD",  slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, exchange_mode="ptp_scan_em", multiroot=False,
          tiling_key=19, seed=4306, tier="D", family="flat_tr_rec", anomaly_group="R4_layout"),
    _spec("sw_d_k00_packed_4seg_even_8k",     t_local=8192,  h=64,
          cu=[0, 2048, 4096, 6144, 26624, 28672, 30720, 32768], slow_mixed=True, nz=True,
          tiling_key=0,  seed=4307, tier="D", family="mr_bnd",      anomaly_group="R4_packed"),
    _spec("sw_d_k00_packed_4seg_unaligned_8k", t_local=8192, h=64,
          cu=[0, 1500, 4000, 5777, 26991, 28768, 31268, 32768], slow_mixed=True, nz=True,
          tiling_key=0,  seed=4308, tier="D", family="mr_bnd",      anomaly_group="R4_packed"),
    _spec("sw_d_k13_packed_4seg_even_8k",     t_local=8192,  h=64,
          cu=[0, 2048, 4096, 6144, 26624, 28672, 30720, 32768], slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4309, tier="D", family="mr_tr_rec",   anomaly_group="R4_packed"),
    _spec("sw_d_k00_gva4_16k",                t_local=16384, h=16, hv=64, slow_mixed=True, nz=True,
          tiling_key=0,  seed=4310, tier="D", family="mr_bnd",      anomaly_group="R4_gva"),
    _spec("sw_d_k13_gva4_16k",                t_local=16384, h=16, hv=64, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4311, tier="D", family="mr_tr_rec",   anomaly_group="R4_gva"),
    _spec("sw_d_k13_init_state_8k",           t_local=8192,  h=64, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False, initial_state=True,
          tiling_key=13, seed=4312, tier="D", family="mr_tr_rec",   anomaly_group="R4_init_state"),
    _spec("sw_d_k00_nocache_8k",              t_local=8192,  h=64, slow_mixed=True, nz=True,
          max_cache_mb=64, expect_nocache=True,
          tiling_key=0,  seed=4313, tier="D", family="mr_bnd",      anomaly_group="R5_nocache"),

    # --- Tier E: Production CP8 North-Star Anchors (6 cases, CP8) ---
    _spec("sw_e_cp8_k00_h64_16k",       t_local=16384, h=64, hv=64, world=8, slow_mixed=True, nz=True,
          tiling_key=0,  seed=4401, tier="E", family="mr_bnd",        anomaly_group="R2_cp8_base"),
    _spec("sw_e_cp8_k00_h64_32k",       t_local=32768, h=64, hv=64, world=8, slow_mixed=True, nz=True,
          tiling_key=0,  seed=4402, tier="E", family="mr_bnd",        anomaly_group="R2_cp8_32k"),
    _spec("sw_e_cp8_k00_gva4_32k",      t_local=32768, h=16, hv=64, world=8, slow_mixed=True, nz=True,
          tiling_key=0,  seed=4403, tier="E", family="mr_bnd",        anomaly_group="R4_gva_cp8"),
    _spec("sw_e_cp8_k13_h64_16k",       t_local=16384, h=64, hv=64, world=8, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4404, tier="E", family="mr_tr_rec",     anomaly_group="R2_cp8_base"),
    _spec("sw_e_cp8_k13_h64_32k",       t_local=32768, h=64, hv=64, world=8, slow_mixed=True, nz=True,
          save_training=True, disable_recompute=False,
          tiling_key=13, seed=4405, tier="E", family="mr_tr_rec",     anomaly_group="R2_cp8_32k"),
    _spec("sw_e_cp8_k22_twowave_h64_8k", t_local=8192, h=64, hv=64, world=8, slow_mixed=True, nz=True,
          exchange_mode="hierarchical_scan", multiroot=True, mr_2wave=True, virtual_local_world_size=2,
          tiling_key=22, seed=4406, tier="E", family="comm_fallback", anomaly_group="R5_integrity"),
]


def _mixed_standard_for_spec(spec: dict[str, Any]) -> dict[str, Any]:
    overrides = {}
    if spec.get("output_final_state", True):
        overrides["1"] = "bf16"
        if spec.get("save_training", False):
            overrides["2"] = "bf16"
    elif spec.get("save_training", False):
        overrides["1"] = "bf16"
    if overrides:
        return {"acc": {"mixed_tolerance_bm": {"output_dtype_overrides": overrides}}, "perf": "not_key"}
    return MIXED_TOLERANCE_STANDARD


def _make_atk_case(case_id: int, spec: dict[str, Any], standard_name: str) -> dict[str, Any]:
    standard = (
        DOUBLE_BENCHMARK_STANDARD
        if standard_name == "cv_fused_double_benchmark"
        else _mixed_standard_for_spec(spec)
    )
    return {
        "id": case_id,
        "default_seed": int(spec["seed"]),
        "name": f"{OP_NAME}_{case_id:02d}_{spec['name']}",
        "aclnn_name": ACLNN_NAME,
        "version": "v2.1",
        "api": "pytorch",
        "api_type": f"executor_{OP_NAME}",
        "expected_error_msg": None,
        "backward": False,
        "standard": standard,
        "outputs": None,
        "inputs": [
            {
                "name": "low_precision_marker",
                "type": "tensor",
                "required": True,
                "dtype": "bf16",
                "shape": [1],
                "range_values": [0, 0],
                "backward": False,
            },
            {
                "name": "fp32_marker",
                "type": "tensor",
                "required": True,
                "dtype": "fp32",
                "shape": [1],
                "range_values": [0, 0],
                "backward": False,
            },
            {
                "name": "case_spec",
                "type": "attr",
                "required": True,
                "dtype": "string",
                "shape": None,
                "range_values": json.dumps(spec, sort_keys=True),
                "backward": False,
            },
            {
                "name": "soc",
                "type": "attr",
                "required": True,
                "dtype": "string",
                "shape": None,
                "range_values": SOC,
                "backward": False,
            },
        ],
    }


def _verify_suite_invariants() -> None:
    mss_keys = {int(s["tiling_key"]) for s in FROZEN_MSS_SPECS}
    acc_keys = {int(s["tiling_key"]) for s in FROZEN_ACCURACY_SPECS}
    sweep_keys = {int(s["tiling_key"]) for s in FROZEN_PERF_SWEEP_SPECS}
    expected = set(range(23))
    assert mss_keys == expected, f"MSS missing keys: {sorted(expected - mss_keys)}, extra: {sorted(mss_keys - expected)}"
    assert acc_keys == expected, f"ACC missing keys: {sorted(expected - acc_keys)}, extra: {sorted(acc_keys - expected)}"
    assert sweep_keys == expected, f"PERF_SWEEP missing keys: {sorted(expected - sweep_keys)}, extra: {sorted(sweep_keys - expected)}"
    assert len(FROZEN_PERF_SWEEP_SPECS) == 63, f"Expected 63 perf_sweep cases, got {len(FROZEN_PERF_SWEEP_SPECS)}"
    for suite_name, specs in (
        ("MSS", FROZEN_MSS_SPECS),
        ("ACC", FROZEN_ACCURACY_SPECS),
        ("PERF", FROZEN_PERF_SPECS),
        ("PERF_SWEEP", FROZEN_PERF_SWEEP_SPECS),
    ):
        names = [s["name"] for s in specs]
        assert len(names) == len(set(names)), f"Duplicate case names in {suite_name}"
        assert all(0 <= int(s["tiling_key"]) <= 22 for s in specs), f"Out-of-range key in {suite_name}"


def build_suites(standard_name: str = "cv_fused_double_benchmark", out_dir: Path | None = None) -> None:
    _verify_suite_invariants()
    target_dir = out_dir or Path(__file__).resolve().parent
    suites = [
        (f"atk_{OP_NAME}.json", FROZEN_ACCURACY_SPECS),
        (f"atk_{OP_NAME}_perf.json", FROZEN_PERF_SPECS),
        (f"atk_{OP_NAME}_perf_sweep.json", FROZEN_PERF_SWEEP_SPECS),
        (f"atk_{OP_NAME}_mss.json", FROZEN_MSS_SPECS),
    ]
    for fname, specs in suites:
        cases = [_make_atk_case(i, s, standard_name) for i, s in enumerate(specs)]
        path = target_dir / fname
        path.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        keys = sorted({int(s["tiling_key"]) for s in specs})
        print(f"Wrote {path.name}: {len(cases)} cases, keys={len(keys)} {keys[:3]}..{keys[-1]} (standard={standard_name})")


if CaseGenerator is not None and GENERATOR_REGISTRY is not None:
    @GENERATOR_REGISTRY.register(f"generator_{OP_NAME}")
    class FlashKdaCpFwdGenerator(CaseGenerator):
        def generate(self, case_config: CaseConfig):
            return [_make_atk_case(idx, spec, "mixed_tolerance_bm") for idx, spec in enumerate(FROZEN_ACCURACY_SPECS)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--standard",
        choices=("cv_fused_double_benchmark", "mixed_tolerance_bm"),
        default="cv_fused_double_benchmark",
    )
    args = parser.parse_args()
    build_suites(args.standard)
