# FlashKdaCpFwd 接口

## Python 与 ACLNN 参数

`create_flash_kda_cp_session(cp_group=..., num_heads=...)` owns a
forward SHMEM window on the current NPU and stream. `num_heads` is the
slot capacity. Each forward uses the same actual head count on all CP ranks
and may use fewer heads than the session reserves. Read the ceiling from
`session.capacity_heads`. An optional `control_group=` must be a CPU Gloo
group with the same ranks in CP order. The caller retains ownership.

All ranks must agree on the seven keyword arguments shown below. The frozen
`FlashKdaCpSessionConfig` is exported by both `fla_npu.cp` and `fla_npu.ops.ascendc`.
Omitting `config` selects its defaults. The context manager closes the session on exit.

```python
from fla_npu.cp import (
    FlashKdaCpSessionConfig, build_flash_kda_cp_context, create_flash_kda_cp_session,
)

config = FlashKdaCpSessionConfig(exchange_mode="hierarchical_scan", mr_stageb_prune=True)
with create_flash_kda_cp_session(
    cp_group=group, num_heads=64, control_group=gloo_group, engine="auto",
    max_cache_mb=None, strict_agree=False, config=config,
) as session:
    dense = build_flash_kda_cp_context(session=session, tokens_per_rank=T)
    packed = build_flash_kda_cp_context(cu_seqlens, session=session, cu_seqlens_cpu=host_cuts)
    # Submit forwards on the session stream before leaving this block.
```

| Keyword | Default | Effect |
| --- | --- | --- |
| `max_cache_mb` | `None` | Automatic sizing: `5120 MiB` for `INFER` / `RECOMPUTE` and `2560 MiB` for saved-state MR (`TRAIN_SAVED` / `INFER_H`). An integer in `[64, 8192]` sets an explicit workspace ceiling in MiB that is honored directly without silent clamping. |
| `strict_agree` | `False` | Explicit `bool` (`None` raises `ValueError`). `False` validates locally with zero per-batch Gloo; `True` enables cross-rank agreement on context build and forward protocol (`PROTOCOL_WORDS = 27`). |
| `engine` | `"auto"` | Select transport from physical topology (`mte` on confirmed single-chassis SuperPoD, otherwise `mte-udma`). |
| `config.exchange_mode` | `"hierarchical_scan"` | Choose a session window from the ABI v6 Log-Slot strategy table below. |
| `config.multiroot` | `None` | Enable MultiRoot (`MR`) for `hierarchical_scan` by default (single-node `CP4`/`CP8` and multi-node `CP>=4`). Other modes default to off. |
| `config.local_world_size` | inferred | Specify a positive divisor of CP size for contiguous physical node groups. |

### Workspace budget & routing defaults

- **Automatic cache budget (`max_cache_mb=None`, wire code `0`)**:
  - `INFER` and `RECOMPUTE` use `kAutoCacheMb = kFullMrMb = 5120 MiB`. When full-width MR fits in `5120 MiB` (e.g. `H=128 T=32K` or `H=64 T=64K`), MR runs single-batch full width; above `5120 MiB` it rolls at one worker wave (`min(workers, fit)`).
  - Saved-state MR (`TRAIN_SAVED` Key 15 and `INFER_H` Key 12) uses `kSavedMrAutoMb = 2560 MiB`: `H=64 T=16K/32K` and `H=128 T=16K` stay single-batch full width, while `H=128 T=32K` rolls into `bh=32 x 4` (`1,167 MiB` workspace) for optimal L2 residency and HBM efficiency.
- **Explicit cache budget (`max_cache_mb in [64, 8192]`)**: Honored directly (`limit = max_cache_mb MiB`) for both plain and saved-state MR without silent downward clamping. Create a new session to change the budget.
- **Topology routing**:
  - Single-node `CP4` and `CP8` dense batches (`multiroot=None`) stay on `MR` (`mode 6`) across `INFER`, `INFER_H`, `RECOMPUTE`, and `TRAIN_SAVED`.
  - Dense `CP2` routes V2Rank0Ring-eligible non-saved static-math shapes (`H * 2 > workers` and `H % workers == 0`) to `Protocol::Fast` for `RECOMPUTE` and long-sequence `<= 2`-wave `INFER` (`T >= 16K`, `H <= 2 * workers`, unlocking `V2Rank0Ring` on Rank 0 + `V2Cache3Zone` on Rank 1), while keeping `Protocol::Stream` for short-`T` `INFER` (`T < 16K`), multi-wave `INFER` (`H > 2 * workers`), `H=16/48`, `TRAIN_SAVED`/`INFER_H`, dynamic math, and cache-overflow shapes.
  - `mr_radix4=None` defaults `True` in confirmed SuperPoD UB domains with `num_nodes >= 4`. `mr_stageb_prune=True` enables Stage B node-span pruning. `mr_2wave`, `mr_dual_chassis_bridge`, `mr_force`, and `force_fast_scan` default to `False`. `mr_dual_chassis_bridge=True` warns only when the topology is not two uniform single-chassis halves.

### Runtime environment

| Variable | Purpose |
| --- | --- |
| `FLA_NPU_KCP_TRACE_KEY` | `1` prints the kernel ID and protocol during host tiling (the sole `op_host` runtime env var). |
| `SHMEM_UID_SOCK_IFNAME` | Explicit SHMEM bootstrap interface. Takes precedence over both fallbacks. |
| `GLOO_SOCKET_IFNAME` | First bootstrap fallback (skipping `lo`/`lo0`). On multi-NIC 950DT nodes, set explicitly (e.g. `GLOO_SOCKET_IFNAME=data0.172`) so `torchrun` and `sess.close()` return cleanly in `~2s`. |
| `HCCL_SOCKET_IFNAME` | Second bootstrap fallback, also skipping `lo` and `lo0`. |
| `FLA_NPU_OP_API_LIBS` | Library search list for operator ABI and capability checks. |

### Forward planning before session creation

The forward-only **Host ABI v6** (`KCP_HOST_ABI_VERSION = 6`) uses `kcp_host_plan_forward` for both planning
and creation. A query accepts a zero stream and resolves mode zero to the
backend default (`6 = hierarchical_scan`). A5 (`DAV_3510`) uses the **23-Key `[0..22]`** OPP.
A3 (`DAV_2201`) requires a separate window and OPP backend and fails before UID broadcast.
Keep the host library, Stable launcher, OPP, and Python package from the same build together.

```python
from fla_npu.cp import estimate_flash_kda_cp_memory_bytes

plan = estimate_flash_kda_cp_memory_bytes(
    world_size=8, num_heads=64, local_world_size=8, max_tokens_per_rank=65536,
)
```

This read-only query needs no process group, SHMEM initialization, or device
allocation. Source-only CPU estimates use the A5 ABI v6 formula. The SHMEM symmetric
heap equals the window rounded up to 2 MiB plus 2 MiB headroom. Because ABI v6 moves
uncached fallback scratch into CANN User Workspace and keeps a fixed 48 KiB
core-independent `window.latch`, **H64 requires `32 MiB` at CP4, `40 MiB` at CP8,
and `48 MiB` at CP16** across all Log-Slot modes.

`workspace_bytes_est` takes the largest per-rank request through the token cap,
including cache-width transitions and **Clean-Sheet V2.2** allocations:
- V1 `KcpCache32` (`35,328 B/chunk + 2,048 B/pair`, `448 KiB/worker` scratch);
- V2 `V2Cache3Zone` (`72,192 B/pair` with `+17` non-pow2 pair stride when `pairs >= 16` and `pairs % 8 == 0`, `920 KiB/worker` scratch);
- V2 `V2Rank0Ring` (`90.75 MiB` at `W=32` aligned heads, `109.25 MiB` with tail split, including `16 MiB` mix reserve).

The model assumes a spanning batch at the specified head count, `32` AICs and
`16 MiB` reserve by default. Set `aic_cores` and `mix_reserve_bytes` to match
the platform, `safe_gate=False` for dynamic math, and training/saved-state flags
matching the forward call. Without an explicit `local_world_size`, the estimate
assumes 8 ranks per node for multiples of 8 and one node otherwise.
`workspace_growth_peak_bytes` models doubling the token capacity (holding the old
allocation until the new one succeeds). These estimates exclude inputs, outputs,
the small device descriptor, and allocator overhead.

### Session and batch lifetime

One submission thread per worker owns the session from creation through
context construction, forward submission, completion checks, and close.
`_forward()`, `check_completion()`, and `close()` serialize on `_submit_lock`
(re-checking `handle is None` inside the lock); `close()` clears `_bounds_h2d`
in a `finally:` block once `handle` is cleared (retaining the pool if drain
fails with a live handle). Calling `flash_kda_cp`, session properties, `check_completion`,
or `build_flash_kda_cp_context` on a closed session consistently raises `RuntimeError`.

The native **Host ABI v6** lends the Stable launcher an exclusive workspace slot
during submission. Storage grows on the creation stream and is released after
sealing and draining the session (`aclrtSynchronizeStreamWithTimeout` uses a
`120,000 ms` / 2 min drain timeout). Calls on a different device or stream are
rejected before borrowing the slot. `current_epoch`, `max_safe_epoch`, and
`epoch_headroom` read host state without synchronizing the device.

`build_flash_kda_cp_context(cu_seqlens=None, *, session, tokens_per_rank=None, cu_seqlens_cpu=None)`
requires a positive integer `tokens_per_rank` when `cu_seqlens` is omitted or `None`.
Use `build_flash_kda_cp_context(session=session, tokens_per_rank=T)`
for a single dense sequence spanning all ranks, or pass `cu_seqlens` (and optional
host mirror `cu_seqlens_cpu`) for equal contiguous packed batches.
The caller must ensure the mirror matches the device boundaries. Only the memory
estimator takes `max_tokens_per_rank` and `enable_training`.

The Torch entry is `flash_kda_cp(..., cp_context=batch)` and returns
`FlashKdaCpFwdResult` (`out`, `final_state`, and 14 optional cache fields:
`H0, aqk, akk, gk, w, qg, kg, v_new, h, q_hat, k_hat, q_rstd, k_rstd, beta_eff`).
Default layout is `BSND`; output `out` is `BSND` (`[1, T, H, D]`) for 4D inputs
and `TND` (`[T, H, D]`) for 3D inputs. Stable dispatches zero-allocation to
`aclnnFlashKdaCpFwdGetWorkspaceSize` and `aclnnFlashKdaCpFwd` (verified against
the matching 23-Key OPP ABI marker exported by `libcust_opapi.so`).

The wheel loads private **Host ABI v6** in `libkcp_shmem_forward_host.so` through
ctypes. Creation uses three Gloo collectives (config/topology gather, PE 0 UID
broadcast, native creation status gather). The device descriptor is
`INT64[5 + ranks]`: `windowFormat, logicalRank, arenaBase, arenaBytes, headCapacity, rankToPe[]`.

| Value | Strategy | Window and exchange |
| --- | --- | --- |
| 2 | `ptp_scan_em` | Round-indexed Log-Slot window and doubling scan / `FastScan` / `Stream` |
| 5 | `intra_direct_relay` | Log-Slot window with intra-node relay |
| 6 | `hierarchical_scan` (default) | Log-Slot window with topology-aware `MultiRoot` (`mr_radix4` default on SuperPoD `N>=4`) or hierarchical scan |

A batch without a cross-rank dependency uses `0=NONE`. All supported strategies
share the unified ABI v6 Log-Slot SHMEM window layout.

### Transport modes & known SHMEM 1.7.0 / CANN limits

Transport choices are `auto`, `mte`, `udma`, `rdma`, `mte-roce`, `sdma`,
`mte-udma`, and `mte-sdma`. `auto` selects `mte` when every host has a confirmed
SuperPoD identity in the same chassis, and `mte-udma` otherwise. On Ascend 950,
`shmem_session_common.cpp` locks `aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1U)` (`UDMA QP = 1`) and sets `kBootstrapSeconds = 120` (aligning with ACLSHMEM's `120 s` channel-poll timeout and KCP's `120,000 ms` stream drain timeout).

- **Same-process transport switch guard (`errcode:11003`)**: CANN `libhcomm.so`
  aborts the ACL runtime (`errcode:11003` -> `507018`) if `aclshmemx_init_attr`
  is re-invoked with a different transport after `aclshmem_finalize`. Host ABI v6
  tracks `lastTransport` process-wide under the session mutex and fails fast in
  `kcp_host_create()` **before** calling `aclshmemx_init_attr` and **without**
  poisoning the ACL runtime, preserving subsequent sessions on the original
  transport. Start a fresh worker process to switch transports.
- **SHMEM 1.7.0 `UDMA` / `MTE-UDMA` handshake scaling & `/etc/hccl_rootinfo.json`**:
  Controlled 50-group Ascend 950DT measurements (`P = 2..16`, `QP = 1..4`, anchored
  on `CP32`) show `aclshmemx_init_attr` accounts for `95.8–99.8%` of `UDMA` / `MTE-UDMA`
  open latency (whereas `MTE` / `SDMA` bypass `WaitHcommChannelReady` and stay at
  `33–130 ms` cold / `27–55 ms` warm, independent of heap size across `H = 16/64/128`):
  - **Linear channel scaling (`WaitHcommChannelReady`)**: warm init follows
    `T_warm(C) = 337.8 + 88.62 * C ms` with `C = (P - 1) * QP` per rank (`R^2 = 0.9955`;
    `QP = 1` fit anchored on `CP32`: `276.8 + 100.19 * (P - 1) ms`, `R^2 = 0.99982`),
    giving a clean `CP64 QP=1` (`4,032` cluster QPs) baseline of `~5.9–6.6 s` warm /
    `~8.7–9.2 s` cold.
  - **Cold first-call `HcommEndpointCreate` tax**: `+1.31–1.35 s` on `P = 8` (up to
    `5.53 s` straggler tail under 8-proc/node contention on `P = 16`), dropping `~240×`
    to `5.5 ms` on subsequent EIDs and warm re-opens.
  - **Missing `/etc/hccl_rootinfo.json` DCMI fallback**: absent `/etc/hccl_rootinfo.json`
    triggers `topo_reader.cpp:199` (`topo_addr_info_get`), stalling `+11.6–11.9 s` under
    multi-node concurrent launch and causing `24–38+ s` `CP64` spikes that breached the
    former `30 s` timeout.
  - **Wave 76 mitigations**: `shmem_session_common.cpp` raises `kBootstrapSeconds` to
    `120 s` (keeping `UDMA QP = 1` locked); `session_api.cpp` enriches `InitializeShmem`
    failures on UDMA/RoCE transports or `status -3` (`ACLSHMEM_SMEM_ERROR`) with
    `/etc/hccl_rootinfo.json` and `HcommEndpointCreate`/`errcode:11003` log guidance;
    `create_flash_kda_cp_session` emits a `RuntimeWarning` for both `udma` and `mte-udma`
    at `world_size >= 64`. In production, provision/mount `/etc/hccl_rootinfo.json`
    read-only into containers, or use `engine="mte"` on single-chassis SuperPoD
    topologies (verified up to `CP64` at `98.7–98.9%` weak scaling). Future upstream
    SHMEM 1.7.0 sparse-peer UDMA tree support will shrink `CP64` QPs from `4,032 -> 236`.

### Window switching, initial state, caches & gate options

Under Architecture D (`A-Lite + B2`), causally safe `MR Normal <-> Range`
transitions elide switching completely (`0 us`); remaining incompatible switches
set `WirePlan` bit 7 (`kWireFlagSwitchReset`) -> `td.wavePlan` bit 17
(`kFlagSwitchReset`) for an in-stream `noinline` device dissemination barrier +
local control-plane reset (`< 5 us`, zero host sync, zero Gloo).

`initial_state=None` starts each sequence at zero; otherwise pass contiguous FP32
`[N, H, K, V]` (`[N, H, V, K]` with `state_v_first=True`), `K=V=128`, with optional
device bool `has_initial_state`. Q/K/V/g/beta views must satisfy the non-overlapping
axis-span rule with positive strides.

Without gradients, request `return_intermediate_states=True` to save `h`.
With gradients enabled and a differentiable input, `RECOMPUTE` saves `H0`, `aqk`,
`akk` (plus `q_hat/k_hat/q_rstd/k_rstd` and `beta_eff` when in-kernel preprocessing
is enabled); `disable_recompute=True` (`TRAIN_SAVED`) additionally saves
`gk, w, qg, kg, v_new, h`.

## 返回值和诊断

ACLNN 第一段建立 executor 与 workspace 请求，第二段在传入 stream 上执行。必传指针为空返回
`ACLNN_ERR_PARAM_NULLPTR`；非法布局、属性、通信描述符、边界与缓存组合返回 `ACLNN_ERR_PARAM_INVALID`。
创建会话时全组交换预检结果；批次构建与前向默认本地校验，仅 `strict_agree=True` 时执行跨 rank 校验。

## 前向 gate 和状态布局

| Torch | ACLNN 查询段 | 含义 |
| --- | --- | --- |
| `state_v_first=False` | `stateVFirst` | `initial_state`、`final_state`、`H0` 和 `h` 的最后两轴为 `[K,V]` 或 `[V,K]`，均返回连续张量。 |
| `safe_gate=False` | `safeGate` | 无下界时允许 Softplus，开启后必须提供负下界。预计算 gate 不受影响。 |
| `use_gate_in_kernel=False` | `useGateInKernel` | 默认 `g` 是逐 token 非正对数衰减；开启后核内计算激活。 |
| `use_qk_l2norm_in_kernel=False` | `useQkL2NormInKernel` | 默认直接消费 Q/K；开启后核内执行 L2Norm。 |
| `use_beta_sigmoid_in_kernel=False` | `useBetaSigmoidInKernel` | 默认直接消费有效 beta；开启后核内应用 sigmoid。 |
| `lower_bound=None` | `lowerBound` | `safe_gate=True` 且 `use_gate_in_kernel=True` 时需显式传 `[-5, 0)` 下界；空下界编码为 `0`（Softplus）。 |
| `A_log=None` | 可空 `aLog` | 有界激活省略时使用单位缩放；Softplus 需要 `A_log`；预计算路径直接消费 `g`。 |
| `return_intermediate_states=False` | 可空 `h` 输出 | 单独申请 BF16 `[C_local, HV, K, V]` 或 `[C_local, HV, V, K]`，为每 chunk 真实入口状态。 |

## 示例

见 [实卡检查说明](../../../../../../examples/cp/README.md)。
