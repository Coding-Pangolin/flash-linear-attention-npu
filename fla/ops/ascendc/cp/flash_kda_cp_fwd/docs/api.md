# FlashKdaCpFwd 接口

## Python 与 ACLNN 参数

`create_flash_kda_cp_session(cp_group=..., num_heads=...)` owns a
forward SHMEM window on the current NPU and stream. `num_heads` is the
slot capacity. Each forward uses the same actual head count on all CP ranks
and may use fewer heads than the session reserves. Read the ceiling from
`session.capacity_heads`. An optional `control_group=` must be a CPU Gloo
group with the same ranks in CP order. The caller retains ownership.

All ranks must agree on the session policy. The core options are
`cp_group`, `num_heads`, `control_group`, `max_cache_mb` and `strict_agree`.

```python
session = create_flash_kda_cp_session(
    cp_group=group, num_heads=64, control_group=gloo_group,
    max_cache_mb=None, strict_agree=False,
)
```

| Keyword | Default | Effect |
| --- | --- | --- |
| `max_cache_mb` | `None` | Full-core-first automatic sizing. An integer from 64 to 8192 sets a fixed workspace ceiling in MiB. |
| `strict_agree` | `None` | Read the debug switch once at creation. Explicit `True` or `False` takes precedence. |
| `engine` | `"auto"` | Select transport from physical topology. |
| `exchange_mode` | `"hierarchical_scan"` | Choose a session window from the strategy table below. |
| `multiroot` | `None` | Enable MR for hierarchical scan by default. Other modes default to off. |
| `local_world_size` | inferred | Specify a positive divisor of CP size for contiguous physical node groups. |

Automatic MR keeps full width through 768 MiB, then targets one worker
wave under a 2560 MiB ceiling. An explicit `max_cache_mb=2560` permits
full width up to that limit. Saved MR clamps explicit limits to 768 MiB.
Algorithm and budget settings come exclusively from the session.

For A5 schedule validation, `mr_radix4=None` selects by topology. Pass a
boolean to request or disable radix 4. `mr_stageb_prune=True` enables
span pruning. `mr_2wave`, `mr_dual_chassis_bridge` and `mr_force` default
to `False`. They request two waves, a bridge or MR routing for short
chains respectively. Eligibility and workspace checks still apply.
`force_fast_scan=True` disables Stream and routes hierarchical scans
through flat scan. It defaults to `False`.

### Runtime environment

| Variable | Purpose |
| --- | --- |
| `FLA_NPU_KCP_STRICT_AGREE` | `1` enables Gloo validation of contexts and forwards by default. |
| `FLA_NPU_KCP_TRACE_KEY` | `1` prints the kernel ID and protocol during host tiling. |
| `ACLSHMEM_UDMA_QPS` | SHMEM queue pairs. Use 1 for validation. |
| `FLA_NPU_KCP_UDMA_QPS` | KCP queue pairs. Keep aligned with SHMEM, default 1. |
| `SHMEM_UID_SOCK_IFNAME` | Explicit SHMEM bootstrap interface. Takes precedence over both fallbacks. |
| `GLOO_SOCKET_IFNAME` | First bootstrap fallback, skipping `lo` and `lo0`. |
| `HCCL_SOCKET_IFNAME` | Second bootstrap fallback, also skipping `lo` and `lo0`. |
| `FLA_NPU_OP_API_LIBS` | Library search list for operator ABI and capability checks. |

### Forward planning before session creation

The forward-only Host ABI v5 uses `kcp_host_plan_forward` for both planning
and creation. A query accepts a zero stream and resolves mode zero to the
backend default. A5 (DAV_3510) uses the 24-Key OPP. A3 (DAV_2201) requires
a separate window and OPP backend. It currently fails before UID broadcast.
Keep the host library, Stable launcher and Python package together.

```python
from fla_npu.cp import estimate_flash_kda_cp_memory_bytes

plan = estimate_flash_kda_cp_memory_bytes(
    world_size=8, num_heads=64, local_world_size=8, max_tokens_per_rank=65536,
)
```

This read-only query needs no process group, SHMEM initialization or device
allocation. Source-only CPU estimates use the A5 formula. The heap includes
the window rounded up to 2 MiB plus 2 MiB headroom. At H64, CP4 requires
40 MiB for hierarchical scan and 48 MiB for source slots. CP8 uses 48 and
80 MiB respectively. A full CP4 chain can use MR without forcing it.

`workspace_bytes_est` takes the largest per-rank request through the token
cap, including cache-width transitions. The model assumes a spanning TND
batch at the specified head count, 32 AICs and 16 MiB reserve by default.
Set `aic_cores` and `mix_reserve_bytes` to match the platform. Set
`safe_gate=False` for dynamic math without the fused bounded gate, Q/K
normalization and beta path. Supply the training and saved-state flags
used by the forward. Without an explicit local size the estimate assumes
eight ranks per node for multiples of eight and one node otherwise.
Omitting the token cap scans through the supported local length limit.

`workspace_growth_peak_bytes` models doubling the token capacity, including
the old allocation until the new one succeeds. For CP8 H64, 32K to 64K
uses 1,166 + 2,302 = 3,468 MiB. For arbitrary growth steps, budget up to
twice the steady workspace. Each total adds the heap once. These estimates
exclude inputs, outputs, the small device descriptor and allocator overhead.

### Session and batch lifetime

One submission thread per worker owns the session from creation through
context construction, forward submission, completion checks and close.

The native host ABI is version 5. It lends the Stable launcher an exclusive
workspace slot during submission. Storage grows on the creation stream and
is released after sealing and draining the session. Calls on a different
device or stream are rejected before they can borrow the slot.
`current_epoch` counts accepted submissions. `max_safe_epoch` is the native
limit for this window and `epoch_headroom` counts remaining submissions.
These properties read host state without synchronizing the device.
Drain and collectively close the session before replacing an exhausted window.

Use `build_flash_kda_cp_context(None, session=session, tokens_per_rank=T)`
for a single dense sequence spanning all ranks. Omitting T uses a full
`max_tokens_per_rank` shard when configured. All ranks must agree on
`max_tokens_per_rank` at session creation. Lists, tuples and CPU tensors
also keep boundary processing on the host.

`build_flash_kda_cp_context(cu_seqlens, session=...)` binds one equal
contiguous packed batch to that window. Build a new batch context when the
global cuts change. All ranks submit forwards in the same order.
An optional `cu_seqlens_cpu` supplies a trusted host copy of device
boundaries. Its length must match the one-dimensional INT32 or INT64
device tensor. When the primary input is already on the host, the
builder checks that both inputs contain the same offsets.

The Torch entry is `flash_kda_cp(..., cp_context=batch)` and returns
`FlashKdaCpFwdResult`. Use `fwd.out` and `fwd.final_state`. The batch is
a required keyword argument. The fourteen remaining fields are
`H0, aqk, akk, gk, w, qg, kg, v_new, h, q_hat, k_hat, q_rstd, k_rstd, beta_eff`.
The default layout is BSND. Stable forwards
the caller's layout to ACLNN and describes each input with its original
storage offset and strides. TND and NTD take three-dimensional Q/K/V and
return token-major output. Native row loads consume the view in window-sized
tiles. The private Stable `_kcp_fwd` receives the session ID and stream,
then the local inputs, boundaries, counts and forward options. The session
verifies the local PE and world size after SHMEM initialization and supplies
its immutable device communication descriptor. Reusing a descriptor from
another session is unsupported. A cached host-derived chunk
count sizes `h` whenever it is requested, without reading back device offsets.
Stable dispatches to
`aclnnFlashKdaCpFwdGetWorkspaceSize` and `aclnnFlashKdaCpFwd`.
The scoped operator build target for these symbols is `flash_kda_cp_fwd`.
With `SHMEM_ROOT` pointing to SHMEM 1.7.0, the scoped wheel also builds
the C++ host companion `libkcp_shmem_forward_host.so`.
The query receives device INT32 `localCuSeqlens`, Host aclIntArray
`preNumRanksByPart` and `postNumRanksByPart`, and
`partitionLayout`, `frontNumSeqs`, `exchangeMode` and `epoch`.
The query takes `useQkL2NormInKernel` and `useBetaSigmoidInKernel` after
`useGateInKernel`, then `disableRecompute` and the existing outputs.
Use a matching Stable library and OPP. The query, launch, `flaKcpForwardInitialStateAbi` and
`flaKcpForward24KeyAbi` must come from one library. Recompile native callers against the installed header.
The two arrays each contain a single local count for contiguous CP.
The device session descriptor is `INT64[5 + ranks]` with fields
`windowFormat, logicalRank, arenaBase, arenaBytes, headCapacity, rankToPe[]`.
The wheel loads the private Host ABI v5 in `libkcp_shmem_forward_host.so`
through ctypes when creating a session. With the control group established,
creation uses three Gloo object collectives. One gather exchanges configuration,
topology, ABI and platform capabilities, and local preflight errors. Every rank
derives the same physical PE mapping. PE 0 broadcasts either the UID or its
error. A final gather checks native creation status before returning any
session. Restart the worker group on partial native creation failure.
The Host library initializes SHMEM with the PE map, reserves the forward
arena and owns the device descriptor. Python passes the current NPU and
stream when opening the session. The Host preflight queries the current
NPU architecture through CANN and records whether forward caches are
available. The library links to SHMEM and CANN and can also be called
from a native C++ program.
Stable resolves the same installed library and borrows the live device
descriptor for ACLNN. The Host session assigns the epoch and manages the forward window.
The `exchange_mode` keyword selects a strategy at
session creation. The descriptor carries the strategy value and the corresponding
window size.

| Value | Strategy | Window and exchange |
| --- | --- | --- |
| 1 | `all_gather_em` | Source-indexed window, full READY/FREE exchange and all active summaries sent to all peers |
| 2 | `ptp_scan_em` | Round-indexed window and doubling scan |
| 3 | `ptp_direct_em` | Comparison mode with payload and READY/FREE only on dependency edges |
| 4 | `all_gather_pruned_em` | Source-indexed window, payload only on dependency edges and full READY/FREE exchange |
| 5 | `intra_direct_relay` | Log slots with intra-node relay |
| 6 | `hierarchical_scan` (default) | Log slots with topology-aware hierarchical or multiroot scan |

A batch without a cross-rank dependency uses `0=NONE`. The Host session
generates `epoch` independently of the batch. The source-indexed paths use
the same ACLNN signature and support the existing forward cache policies.

The session reserves fixed-size worker scratch based on head capacity,
with up to 32 groups at 256 KiB each. A5 schedules up to 32 groups over
the available AICs. When all groups have head work, one group's two
AIVs handle communication before returning to their local forward work.
The scratch size is independent of the token count.

Transport choices are `auto`, `mte`, `udma`, `rdma`, `mte-roce`, `sdma`,
`mte-udma` and `mte-sdma`. Auto selects MTE only when every host has a
confirmed SuperPoD identity in the same chassis. A complete report can
fill missing fields for peers on the same host. Contradictory reports
fail session creation. Unknown topology selects MTE-UDMA even on one
host. On a single host, `engine="mte"` still selects MTE explicitly.
RoCE modes require a matching SHMEM runtime with RDMA enabled and
working device links. The session reports bootstrap or connection
failures before it can dispatch the forward operator.
On Ascend950, build the wheel against the SHMEM library for the deployed
RoCE NIC. KCP uses the backend recorded by the linked SHMEM build. For a
prebuilt library without a CMake cache, set `FLA_KCP_A5_RDMA_BACKEND`
to the library's `XSCALE` or `HNS_1825` backend when building the wheel.
Deploy that same SHMEM backend with the wheel.
See [forward validation](validation.md) for the platform test matrix.
The query scale defaults to `1/sqrt(128)` and is finite in FP32.
By default, `build_flash_kda_cp_context` and `flash_kda_cp` validate
locally without Gloo agreement. The serving framework must coordinate batch
admission and rejection before any rank submits work. All ranks must use
the same global boundaries, layout, options and submission order. A local
error reaches only that rank. With `strict_agree=True`, each context build
gathers the global boundaries and validation errors once. Each forward
compares layout, options and the full protocol before submission.

A change in token count, layout, save policy or cache eligibility alone
does not require resetting the window. Under Architecture D (A-Lite + B2),
causally safe MR Normal <-> MR Range transitions (all single-node `N=1`
transitions and multi-node transitions whose effective Stage B node span
does not grow with unchanged `K`, `mr_r4` and `dual_bridge`) elide window
switching completely (0 us). All remaining incompatible protocol switches
(such as growing Stage B span, `MR <-> Flat/Stream/Hier`, `TwoWave`, or an
R0 tail publication change) set `WirePlan` bit 7 (`kWireFlagSwitchReset`)
so the device kernel executes an in-stream `noinline` two-phase
dissemination barrier + local control-plane reset with zero host sync and
zero CPU Gloo collectives, preserving the host epoch and completion marker.

A Python validation failure before submission leaves the session usable
if all ranks stayed at the same epoch. A failed switch or submission
poisons the session. A nonzero queued ACLNN launch status poisons that
native session on the consumer thread. Subsequent submissions fail at
host begin. Already submitted work is still asynchronous. The Stable call can already have acquired the native
submission even when it raises a validation exception. If some ranks may
have submitted while others rejected a request, stop the group and
recreate the session before resuming.

In `ptp_scan_em` mode on Ascend 950 (when `pre_num_ranks > 0` and the segment
shape qualifies), the forward caches prepared chunk operands in operator
workspace to overlap preparation with cross-rank scan. Auto mode allows up to
2560 MiB of total workspace including system and worker scratch. Plain and
saved multiroot (MR) cache all heads when they fit in 768 MiB. Above that
threshold they target one worker wave, reducing the width if needed.
Flat scan retains its full-cache and eligible streaming schedules within
2560 MiB. Explicit budgets from either source retain the previous sizing
rules, including the 768 MiB upper bound for saved MR. Create a new session
to change the budget.
`initial_state=None` starts each sequence at zero. Otherwise pass a read-only,
contiguous, public-format FP32 tensor on the session NPU. All ranks supply a tensor or all omit it.
Use [N,H,K,V] or [N,H,V,K] with `state_v_first=True`, K=V=128.
N counts global requests or requests starting on this rank in global order.
A leading continuation is excluded from local starts. Supply zero rows on a
rank without starts when using local seeds. Optional `has_initial_state` is
a device bool vector in global or local-start order. False selects zero,
including for nonfinite cache contents. Masking or aligning local starts after
a continuation allocates one local segment buffer. Otherwise the seed passes
by reference. For a state pool shared across streams, the caller must use
device events to order writes before reads and reads before slot reuse.
`record_stream` protects storage lifetime but does not order these accesses.

Q/K/V/g/beta views must meet the same axis-span rule in all four layouts.
Ignore size-one axes (zero stride allowed) and sort the other axes by
increasing element stride. Start with `span = 1`. Each stride must be at
least `span`, then add `(size - 1) * stride` to `span`. Negative strides
are unsupported.
The ACLNN query takes `initialState, globalSeqStart` after `commContext`.
Use offset zero for segment-aligned buffers and the global offset otherwise.
Local segment s maps to global interval `metadata.global_seq_start + s`. Only a
sequence start reads its row. A continuation takes the exchanged prefix.
`final_state` always has one row per local segment. Both the context and
its metadata expose host tuples `local_seg_seq_ids` and `local_seg_is_final`.
Persist row i for request `local_seg_seq_ids[i]` only if `local_seg_is_final[i]`
is true. The metadata supports CP=1. Native SHMEM still requires at least
two ranks and equal, nonempty slices. With an explicit seed,
training `H0` also records every local segment entry in FP32. Without it,
the existing single first-segment row is preserved. Pass a detached seed
when gradients are enabled. This forward provides no initial-state gradient.

The default consumes caller-provided Q/K, log-space gate and effective beta.
The Python session and batch builders and the forward reject active NPU
graph capture during collective validation when the runtime reports it.
Without gradients, request `return_intermediate_states=True` to save `h`.
With gradients enabled and a differentiable input, the A5 forward saves
`H0` and the two chunk matrices. It saves
`q_hat/k_hat/q_rstd/k_rstd` only when in-kernel Q/K normalization is enabled, and
`beta_eff` only when in-kernel beta sigmoid is enabled. The other slots are null.
`disable_recompute=True` requires training and also saves
`gk, w, qg, kg, v_new, h`. All non-state caches use their fixed layouts. State layout follows the argument below.
The per-layer group check compares the selected save policy. The other
device and communication paths currently support inference.
The forward exposes caches so that an external backward implementation
can consume or recompute intermediates. Gradient execution is outside
this operator's scope.
A failed queue flush, stream wait or completion check blocks further
submissions. Pre-submission input errors remain recoverable. An
incompatible protocol switch verifies prior completion and propagates any
in-band `kError` across all ranks inside the device prologue (< 5 us)
without host synchronization; poisoned windows are never reset or healed.
Close seals submissions and waits for every rank's stream to drain. A
failed wait keeps resources alive. Once all streams are quiescent, close
releases the windows and descriptors before reporting any protocol error.
Normal forward submission remains asynchronous.
Each worker supports one live SHMEM session on its bound stream.



## 返回值和诊断

ACLNN 的第一段建立 executor 和 workspace 请求，第二段在传入的 stream
上执行。必传指针为空时返回 `ACLNN_ERR_PARAM_NULLPTR`。非法布局、
属性、通信描述符、边界与缓存组合返回 `ACLNN_ERR_PARAM_INVALID`。
查询或执行失败时记录失败阶段和返回状态。创建会话时，各 rank 交换本地预检结果，
任意 rank 的配置校验失败由整组报告。构建批次和执行前向时默认只做本地校验，
仅在 `strict_agree=True` 时进行跨 rank 一致性检查。

## 前向 gate 和状态布局

| Torch | ACLNN 查询段 | 含义 |
| --- | --- | --- |
| `state_v_first=False` | `stateVFirst` | `initial_state`、`final_state`、`H0` 和 `h` 的最后两轴为 `[K,V]` 或 `[V,K]`。两种布局都返回连续张量。 |
| `safe_gate=False` | `safeGate` | 无下界时允许 Softplus，开启后必须提供负下界。预计算 gate 不受此开关影响。 |
| `use_gate_in_kernel=False` | `useGateInKernel` | 默认 `g` 是逐 token 的非正对数衰减。核内按 chunk 累加。 |
| `use_qk_l2norm_in_kernel=False` | `useQkL2NormInKernel` | 默认直接消费 Q/K。开启后核内应用 Q/K L2Norm。 |
| `use_beta_sigmoid_in_kernel=False` | `useBetaSigmoidInKernel` | 默认直接消费有效 beta。开启后核内应用 sigmoid。 |
| `lower_bound=None` | `lowerBound` | `safe_gate=True` 且 `use_gate_in_kernel=True` 时必须显式传 `[-5,0)` 的下界。通用 raw gate 的空下界编码为原生 `0`，使用 Softplus。 |
| `A_log=None` | 可空 `aLog` | 有界激活省略时使用单位缩放。Softplus 需要 `A_log`。预计算 gate 路径直接消费 `g`。 |
| `return_intermediate_states=False` | 可空 `h` 输出 | 可单独申请 BF16 `[C_local,HV,K,V]` 或 `[C_local,HV,V,K]`。每个元素矩阵是该本地 chunk 开始前的真实入口状态。 |

当 `use_gate_in_kernel=True` 时，有下界的激活是
`lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`，无下界的激活是
`-exp(A_log) * softplus(g + dt_bias)`。关闭 `safe_gate` 同时显式提供负下界时，
使用该下界的有界 sigmoid。预计算 gate 直接使用原始对数衰减，尾行补零。
A5 的所有预处理组合均可使用窗口流水。超出安全范围的 chunk 在本地重算区间衰减，不改变通信协议。

`C_local = sum(ceil(segment_length / 32))`，按本地段、段内 chunk 顺序排列。
推理请求 `h` 时，余下训练缓存保持为空。C++ 调用方按当前 ACLNN 头文件重新编译，
并安装同一份构建产物中的 OPP。查询段参数顺序以头文件为准。

原生调用可用 `useGateInKernel=false`、`safeGate=false`、`lowerBound=0`、
`aLog=nullptr` 和 `bias=nullptr` 输入预计算 gate。将
`useQkL2NormInKernel` 和 `useBetaSigmoidInKernel` 一并置为 `false` 即与 Torch 默认一致。提供 BF16 的 `h` 输出描述符
即可获取逐 chunk 状态，其余训练缓存槽传空。传 `stateVFirst=true` 时，
按 `[C_local,HV,V,K]` 分配 `h`，按 `[S_local,HV,V,K]` 分配可选 FP32 `finalState`。

## 示例

见 [双卡多批实卡示例](../../../../../../examples/cp/README.md)。
