# KDA CP Distributed Validation & ATK Deliverables (`flash_kda_cp_fwd`)

## CPU Contract Oracle (`reference.py`)

`reference.py` provides the independent FP64 CPU oracle for KDA with gate activation, beta sigmoid, and Q/K L2 normalization. It also preserves autograd for the input and parameter gradients.

Run the CPU contract checks from the repository root:

```bash
python3 -m unittest discover -s tests -p test_kcp_contract.py -v
```

The [distributed SHMEM runners](../../../examples/cp/README.md) check the wheel on real NPUs. They compare local output, optional final state, and saved forward caches to the CPU reference. CPU tests check gradients reconstructed from the caches. Include CP4 to exercise ordered prefix composition across multiple sources.

[Interface](../../../fla/ops/ascendc/cp/flash_kda_cp_fwd/docs/api.md) ·
[Validation](../../../fla/ops/ascendc/cp/flash_kda_cp_fwd/docs/validation.md)

---

## PR #29-Style ATK Suite (`HOST_ABI=6`, 23-Key `[0..22]`, Native GVA)

Upgraded ATK v2.1 test suite, CPU dual-benchmark verifier, GPU pack verifier, negative rejection suite, HBM leak stress suite, and 63-case boundary performance sweep engine for `aclnnFlashKdaCpFwd` on Ascend 950DT (`DAV_3510`).

### Architecture & Guarantees

- **Minimal runtime env surface**: Public callers use the 5-arg `create_flash_kda_cp_session(...)`; internal ATK schedule overrides pass explicitly via private `_create_flash_kda_cp_session(..., config=_FlashKdaCpSessionConfig(...))`; C++ host locks `QP=1`, `HOST_ABI=6`, `layout_version=3`, `window.latch=48 KiB`. `FLA_NPU_KCP_TRACE_KEY` is the sole KCP runtime env var.
- **Full 23/23 TilingKeys `[0..22]`** (`KEY>=23 == 0`):
  - `0..11`: MR Infer (`gate in {bounded, direct, softplus}` × `l2norm` × `beta_sig`)
  - `12`: MR Infer intermediate states `h` (`MR_INFER_H_FLEX`)
  - `13..15`: MR Training (`MR_RECOMPUTE_FUSED`, `MR_RECOMPUTE_FLEX`, `MR_TRAIN_SAVED_FLEX`)
  - `16..18`: Flat Infer (`FLAT_INFER_FUSED`, `FLAT_INFER_FLEX`, `FLAT_INFER_H_FLEX`)
  - `19..21`: Flat Training (`FLAT_RECOMPUTE_FUSED`, `FLAT_RECOMPUTE_FLEX`, `FLAT_TRAIN_SAVED_FLEX`)
  - `22`: `COMM_FALLBACK` (`Hier`, `HierWave`, and CP8 `k22_twowave`)
- **Native GVA (`1 <= H <= HV <= 128`, `HV % H == 0`)**: Verified for `G in {1, 2, 3, 4, 8}` × 4 layouts (`TND/BSND/BNSD/NTD`) × strided views (`qkv_split`, `transpose`) × Dense/Packed × `initial_state` (+ mask) × Infer/Train.

### Verified Silicon Results (Ascend 950DT, `HOST_ABI=6`)

| Suite | Scope | Result | Keys Hit | Key Metrics |
| --- | --- | --- | --- | --- |
| `atk_flash_kda_cp_fwd_mss.json` | 26 CP4 + 1 CP8 | **27/27 PASS** | **23/23 `[0..22]`**, `>=23: 0` | `max_re<=1.953`, `avg_re<=1.410`, `rms<=1.386`, `det=0.0` |
| `atk_flash_kda_cp_fwd.json` | 63 CP4 + 7 CP8 | **70/70 PASS** | **23/23 `[0..22]`**, `>=23: 0` | `max_re<=2.157`, `avg_re<=1.403`, `rms<=1.385`, `det=0.0` |
| GPU Reference Pack (Colab L4) | 10 CP4 (Triton+FP64) | **10/10 PASS** | `K0/K16` | `max_re<=2.218`, `avg_re<=1.188`, `rms<=1.226`, `det=0.0` |
| `verify_negative_rejection.py` | 23 cases (legacy modes, GVA, `strict_agree`) | **23/23 PASS** | Zero cluster poisoning | `post_diff=0.0`, `det=0.0` |
| `verify_hbm_leak_stress.py` | 80 mixed rounds | **PASS** | `CP4 H=64: 32 MiB`, `CP8 H=64: 40 MiB` | `r10->r80` drift `27.1 KiB`, `post_close=0 B`, `cache<=64` |
| `atk_flash_kda_cp_fwd_perf_sweep.json` | 63 cases (Wave 65 Option B) | **63/63 PASS** | **23/23 `[0..22]`**, `>=23: 0` | `HARD_FAIL=0`, `PERF_CLIFF=0`, `WARN/KNOWN=1` (`K19_H32_16K` `1.198x`, same-proto `K19/K13=1.021x`) |
| `mssanitizer 26.3.0` (4 tools) | W62 / W63 / W64 | **40/40 + 48/48 + 56/56 PASS** | `0 ERROR` | `memcheck`, `racecheck`, `initcheck(all)`, `synccheck` |

### Suite Files

- `flash_kda_cp_fwd.yaml`: ATK v2.1 operator spec (`cv_fused_double_benchmark` thresholds `5.0 / 1.5 / 1.5`).
- `gen_flash_kda_cp_fwd.py`: Deterministic generator for the 4 frozen JSON suites.
- `atk_flash_kda_cp_fwd_mss.json` (27 cases), `atk_flash_kda_cp_fwd.json` (70 cases), `atk_flash_kda_cp_fwd_perf.json` (12 cases), `atk_flash_kda_cp_fwd_perf_sweep.json` (63 cases).
- `executor_flash_kda_cp_fwd.py`, `scripts/npu_pool_worker.py`, `scripts/flash_kda_cp_fwd_cpu.py`: ATK executor, persistent worker pool, and dual-benchmark CPU reference (FP64 golden + calibrated contract benchmark).
- `verify_atk_double_benchmark.py`, `verify_atk_perf_sweep.py`, `verify_gpu_pack_on_npu.py`, `verify_negative_rejection.py`, `verify_hbm_leak_stress.py`, `run_atk_kcp.sh`.

### Usage (with installed wheel/OPP in `$INST` and optional `$SHMEM_ROOT`)

```bash
export INST=/path/to/installed/fla_npu_bundle
export SHMEM_ROOT=/path/to/shmem

# 23/23 TilingKey MSS (CP4: 0,1,2,3; add 4,5,6,7 for CP8 k22_twowave)
./run_atk_kcp.sh --cards 0,1,2,3 --scope mss --trace-key 1

# Full 70-case accuracy matrix
./run_atk_kcp.sh --cards 0,1,2,3,4,5,6,7 --scope double_bm --trace-key 1

# 63-case 23-Key boundary performance sweep + automated R1-R5 grading
./run_atk_kcp.sh --cards 0,1,2,3,4,5,6,7 --scope perf_sweep

# Re-grade an existing sweep JSON/JSONL offline (no NPU required)
python3 verify_atk_perf_sweep.py --analyze-only /path/to/sweep_raw.json --md-out /path/to/report.md

# GPU Triton + FP64 reference pack (10 cases)
./run_atk_kcp.sh --cards 0,1,2,3 --scope gpu_pack --gpu-pack /path/to/kda_cp_gpu_ref_compact.pt

# Negative rejection + zero cluster poisoning (23 assertions)
./run_atk_kcp.sh --cards 0,1,2,3 --scope negative

# 80-round HBM leak & stability stress
./run_atk_kcp.sh --cards 0,1,2,3 --scope hbm_stress --rounds 80

# Official ATK CLI (requires atk + celery + redis + pydantic + rich + click + redis-server)
./run_atk_kcp.sh --cards 0,1,2,3 --scope atk_mss --standard mixed_tolerance_bm
./run_atk_kcp.sh --cards 0,1,2,3 --scope atk_accuracy --standard cv_fused_double_benchmark
```
