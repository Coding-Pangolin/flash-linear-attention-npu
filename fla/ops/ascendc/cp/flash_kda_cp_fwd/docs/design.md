# FlashKdaCpFwd 设计文档

## Wave 77/78 session and batch contract

The five public session arguments (`cp_group`, `num_heads`, `control_group`,
`max_cache_mb`, `strict_agree`) keep group ownership, capacity, workspace ceiling
and agreement clean while internal transport/scheduling overrides (`engine`,
`_FlashKdaCpSessionConfig`) stay on private `_create_flash_kda_cp_session`.
The five batch arguments (`cu_seqlens`, `session`, `partition_layout="contiguous"`,
`tokens_per_rank`, `cu_seqlens_cpu`) describe packed boundaries or an explicit
dense shard length (with `"zigzag"` rejected as `NotImplementedError`).
See [the context manager example](api.md). A failed drain with a live handle retains
the pinned bounds pool. Each asynchronous copy requires an event before submission.

For training, requesting intermediate states selects `TRAIN_SAVED` even when
`disable_recompute=False`. Saved MR then requires capability level 2 and uses the
2560 MiB automatic budget. The hierarchical workspace path requires both a power-of-two
local group and a power-of-two node count of at least two.

## Host contract

The signed exchange attribute keeps protocol bits `0–49` (bit 7 carries
`kWireFlagSwitchReset` for in-stream B2 window switching). Bits `50–62` carry
an explicit total workspace ceiling in MiB minus one (codes `63–8191`, covering
`64..8192 MiB`). Code `0` selects automatic sizing. Stable masks off the budget
for protocol checks and forwards the full value. ACLNN and tiling validate it
through `WirePlan`. Only decoded protocol fields reach device tiling.

- **Automatic sizing (`wire.cacheMb() == 0`)**:
  - `INFER` and `RECOMPUTE` use `kAutoCacheMb = kFullMrMb = 5120 MiB`. Plain and
    recompute MR keep full head width whenever the total workspace fits in
    `5120 MiB`, and roll to `min(workers, fit)` otherwise.
  - Saved-state MR (`TRAIN_SAVED` Key 15 and `INFER_H` Key 12, classified by
    `KcpShmem::IsSavedStateMrPolicy`) uses `kSavedMrAutoMb = 2560 MiB` for both
    `limit` and `fullMrLimit`: `H=64 T=16K/32K` and `H=128 T=16K` remain
    single-batch full width while `H=128 T=32K` rolls cleanly into `bh=32 x 4`
    (`1,167 MiB` workspace).
- **Explicit limits (`wire.cacheMb() > 0`)**: Honored directly (`limit = mb MiB`)
  without silent downward clamping for both plain and saved-state MR. Session
  agreement distinguishes automatic sizing (code `0`) from explicit `5120 MiB`
  (code `5119`).

The session gathers schedule options and capabilities at creation (Host ABI v6,
`PROTOCOL_WORDS = 27`, creation fingerprint `window-v6-decoupled`). CANN maps
visible device indices to physical IDs before the SuperPoD probe. The only
`op_host` environment variable read is `FLA_NPU_KCP_TRACE_KEY`. See the
[complete runtime list](api.md#runtime-environment).

Context construction validates boundaries and stream ownership locally
(`strict_agree=False` default). Incompatible window transitions require zero
host sync and zero CPU Gloo collectives: causally safe `MR Normal <-> Range`
transitions with non-growing Stage B span are elided (`A-Lite`, `0 us`), while
remaining switches set `WirePlan` bit 7 (`kWireFlagSwitchReset`) -> `td.wavePlan`
bit 17 (`kFlagSwitchReset`) to run `SwitchResetPrologue` (`noinline` MIX-symmetric
dissemination `barrierA` -> local control reset preserving `completed` -> `barrierB`
-> `switchLatch` broadcast to AICs, `< 5 us` with in-band `kError` propagation).

Single-node A5 `CP4` and `CP8` dense batches (`multiroot=None`) stay on `MR`
(`mode 6`) across `INFER`, `INFER_H`, `RECOMPUTE`, and `TRAIN_SAVED`. Dense `CP2`
keeps `Protocol::Fast` for V2Rank0Ring-eligible static-math non-saved shapes
(`H * 2 > workers` and `H % workers == 0`, full cache fit) in `RECOMPUTE` and
long-`T` `<= 2`-wave `INFER` (`T >= 16K`, `H <= 2 * workers`) so Rank 0 enters
`V2Rank0Ring` and Rank 1 enters `V2Cache3Zone`, while retaining `Protocol::Stream`
for short-`T` `INFER`, multi-wave `INFER` (`H > 2 * workers`), `H=16/48`, saved
states, dynamic math, and cache-overflow shapes. Sticky MR
keeps `T <= 64` single-node `CP4/CP8` inference batches on a live MR window.

Queued KCP submissions capture a session ID and its resolved host poison function
by value. `session_api.cpp` enforces a process-wide `lastTransport` guard in
`kcp_host_create()` before `poisoned = true` so same-process transport switches
fail cleanly (`errcode:11003` guard) without corrupting ACL state. Stream drain
timeout in `shmem_session_common.cpp` is `120,000 ms` (2 min), and `UDMA QP` is
hard-locked to `1U`.

## 1. 概述与数学建模

`aclnnFlashKdaCpFwd` 是面向 Ascend 950（`DAV_3510` / `arch35` + `arch35_v2`）的 KDA Context
Parallelism（CP）通算融合前向算子，在单次核函数启动内融合本地块计算、跨卡前缀交换与状态接力前向。

### 1.1 仿射状态递推与跨卡线缆精度红线

在 `chunk_size = 32`、头维 `K = V = 128` 约束下，任意连续 token 区间对入口状态 `H_in`（`128 x 128`）严格满足线性仿射关系：`H_out = M @ H_in + E`，其中 `(E, M)` 为 `128 x 256`。相邻区间 `A, B` 满足结合律复合：`M_AB = M_B @ M_A`、`E_AB = M_B @ E_A + E_B`。

- **跨卡精度红线**：所有跨卡状态 `H`（`64 KiB / head`）与仿射摘要 `[E | M]`（`128 KiB / head`）严格采用全 IEEE FP32。
- **片上块粒度**：保持 `chunk_size = 32` 局部求逆，通过片上融合合并为 `Block64` 接力前向与 `BlockSummary128` / `V2Sum128Em` 4-chunk 摘要归约（保存态路径采用 `V2Sum64Em` 2-chunk `E||M` 归约）。

### 1.2 序列入口初态（`initial_state`）

每个 rank 只可能在第 0 段接收上游前缀，只有最后一段可能跨出本卡。Host 用全局边界右侧二分得到首段编号，kernel 按 64 位字节偏移定位。带外部初态的起始段一次生成本地输出与 `E' = M @ initial_state + E`，`state_v_first=True` 支持 `[V, K]` 原地转置加载与连续写出，不增加额外 TilingKey。

## 2. Host Tiling、23-Key 单源分派与硬件抽象

### 2.1 平台宏与硬件信息动态查询

- **Host 侧**：通过 `PlatformAscendC` 动态校验 `GetCurNpuArch() == NpuArch::DAV_3510`、AIC 核数 `GetCoreNumAic()`、片上容量（`UB >= 248 KiB`、`L1 >= 512 KiB`、`L0_A/L0_B >= 64 KiB`、**`L0_C >= 256 KiB`**、`L2` 半波预算）及 `GetLibApiWorkSpaceSize()`（下限 `16 MiB`）。
- **Kernel 侧**：`#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` 门控，MIX 1:2（1 AIC + 2 AIV）启动，使用 `ASCENDC_TPL_SEL` + `GET_TPL_TILING_KEY` 模板分派。

### 2.2 23-Key `[0..22]` TilingKey 与 Host/Device 单一真理源

单一 5-bit `KERNEL_ID`（**`0..22` 共 23 个键，`23–31` 未注册**）。令 `M = 4 * gate + 2 * !norm + !beta`（`gate`: 有界 `0`、直通 `1`、Softplus `2`）。`op_kernel/v2_routing_policy.h` 作为 Host/Device 单一真理源，通过编译期 `static_assert(CheckAllV2KeyParity())` 锁定 `V2RouteForKey(0..22)` 与设备 `KeyTraits<0..22>` 完全一致：

| ID | `KCP_FWD_KEY_` 后缀 | V2 路由类别 |
| --- | --- | --- |
| `0..11` | `MR_INFER_{BOUNDED,DIRECT,SOFTPLUS}_{L2,RAW}_{SIG,RAW}` | `Cache3ZoneOrRing` |
| `12` | `MR_INFER_H_FLEX` | `Sum64Em` |
| `13` | `MR_RECOMPUTE_FUSED` | `Cache3ZoneOrRing` |
| `14` | `MR_RECOMPUTE_FLEX` | `Cache3ZoneOrRing` |
| `15` | `MR_TRAIN_SAVED_FLEX` | `Sum64Em` |
| `16` | `FLAT_INFER_FUSED` | `Cache3ZoneOrRing` |
| `17` | `FLAT_INFER_FLEX` | `Cache3ZoneOrRing` |
| `18` | `FLAT_INFER_H_FLEX` | `Sum64Em` |
| `19` | `FLAT_RECOMPUTE_FUSED` | `Cache3ZoneOrRing` |
| `20` | `FLAT_RECOMPUTE_FLEX` | `Cache3ZoneOrRing` |
| `21` | `FLAT_TRAIN_SAVED_FLEX` | `Sum64Em` |
| `22` | `COMM_FALLBACK` | `Cache3ZoneOrRing`（仅 CP32 `TwoWave` `INFER` `M0`） |

`WirePlan` 在 `exchangeMode` 中编码：位 `0–6` 交换模式、位 `7` `kWireFlagSwitchReset`、位 `8–15` `k_local`、位 `16–19` MR/Radix4/2Wave/agreed、位 `20–27` 协商滚动宽度 `batchHeads`、位 `28–35` Stage B `maxNodeSpan`、位 `36` 双框桥接、位 `37–40` 协议 `1..8`（`Basic, Fast, Stream, Hier, HierWave, MR Normal, MR Range, MR 2Wave`）、位 `41–46` bias-1 workers（`1..64` 核）、位 `47` relay、位 `48` half-wave、位 `49` 版本 `1`、位 `50–62` 显式缓存上限（`mb - 1`，`0` 为自动）。

### 2.3 Host 连续调度与 V2 资格门控（`flash_kda_cp_fwd_tiling.cpp`）

1. **低头数扩核（`SubWave`）**：当 `heads < availCores` 且非全缓存模式时，`pSub = min(availCores / H, chunks / 4)`、`workers = min(workerLimit, pSub * H)`，全核参与 `SyncAll`。
2. **V2 标志位选择**：
   - `kFlagV2Cache3Zone`（`wavePlan` bit 18）：非 `Rank 0` 接收卡或 MR 根卡，单段、非相对衰减、stride 满足 `V2StridesSupported`，且 `V2Cache3ZoneWorkspaceBytes <= maxTotalWorkspaceBytes`。
   - `kFlagV2Rank0Ring`（`wavePlan` bit 19）：`preNumRanks == 0 && postNumRanks > 0`、非 Stream、`r0WaveHeads * 2 > workers && r0WaveHeads % workers == 0` 且 `V2Rank0RingWorkspaceBytes <= maxTotalWorkspaceBytes`。满足 `V2CanReclaimRank0PrepCache` 时将 `prepareCacheHeads/Chunks` 归零，回收全部 Rank 0 PrepareCache HBM（32K 场景从 `~2.33 GiB` 降至 `~90.75 MiB`）。

## 3. 内存布局：SHMEM Arena（ABI v6）与 User Workspace

### 3.1 SHMEM 跨卡共享 Arena（`forward_window.h`）

统一 Log-Slot 布局（`signals = ceil(log2(R))`，`slots = signals + 1`，`kLine = 32 B`，`kBarrierStride = 64 B`）：

| 区域 | 大小 | 职责 |
| --- | --- | --- |
| `Slot[0..signals-1]` | `signals * H_cap * 128 KiB` | 跨卡接收槽（MR Stage A/B/C 条带槽、倍增按轮槽、Stream `Slot(0)`） |
| `Slot[signals]` (`sendSlot`) | `H_cap * 128 KiB` | 本地出站暂存槽（UDMA/RDMA 或 `TailSplit` 汇集发送；MTE 满波直接从 UB 零拷贝直发） |
| `window.states` | `H_cap * 64 KiB` | 本卡每头归约后的真实入口初态 `H_0(h)` |
| `window.latch` | `48 KiB`（64B 对齐，与核数无关） | `[0..16 KiB)` 互斥 `ScanLatch`/`MultiRootLatch`，`[16..48 KiB)` 可选 `stage_trace`；非缓存回退工作区统一迁入 User Workspace（CP4/CP8 堆降至 `32 / 40 MiB`） |
| `window.ready[0..4*signals-1]` | `4 * signals * 32 B` | 独立 `32 B` 到达信号槽 `(epoch, payloadKind)` |
| `window.free[0..signals-1]` | `signals * 32 B` | 独立 `32 B` 槽位流控信用（初值 `1`） |
| `staging / received / sent / completed` | `5 * 32 B` | 信号源暂存、错误传播与 epoch 完成标志（`completed` 切窗期间永不重置） |
| `barrierA / barrierB / switchLatch` | `(2 * ceil(log2(R)) + 1) * 64 B` | 64B 对齐单调 Dissemination Barrier 双槽与 AIV->AIC 切窗结果锁存（0 B heap 增量） |

### 3.2 User Workspace：Clean-Sheet V2.2 3-Zone 与 V1 `KcpCache32`

1. **V2.2 3-Zone 布局（`arch35_v2/cache_3zone_v2.h` + `op_host/cache_budget.h`）**：
   - 每 Pair64 固定 `72,192 B`（`70.5 KiB`：`32.0 KiB` H-Cube + `16.5 KiB` H-AIV + `22.0 KiB` C-Fwd），按 `V2CacheHeadStridePairs(totalPairs)`（当 `totalPairs >= 16 && (totalPairs & 7) == 0` 时追加 `+17` 非 2 次幂步长）消除 16 MiB L2 set-associativity 冲突。
   - 每 worker V2 暂存区固定 `920 KiB`（`128K tailSubSum + 64K tailInit + 128K halfSubSum + 64K halfInit + 528K sumScratch (aliased by 128K fwdScratch) + 4K prep + 4K args`）。
   - **`V2Rank0Ring`（`S = 16` 双缓冲环形槽）**：总缓存 `workers * 32 * 72,192 B`（`70.50 MiB @ W=32`）+ 每 worker `136 KiB`（无尾分波，`90.75 MiB` 含 16 MiB 系统保留）或 `728 KiB`（含尾分波，`109.25 MiB`）。
2. **V1 `KcpCache32`（`arch35/prepare_cache.h`，用于 `Sum64Em` 保存态 Keys 12/15/18/21、Packed 多段及相对衰减）**：
   - 每头 `chunks * 35,328 B + (chunks / 2) * 2,048 B` + 每 worker `448 KiB` 尾段/摘要暂存区（guarded 路径加 `32 KiB/worker` 修复缓冲）。

## 4. Clean-Sheet V2.2 计算栈、MultiRoot 通信与 Host 低开销派发

### 4.1 Clean-Sheet V2.2 执行引擎（`op_kernel/arch35_v2/`）

所有 4 个热阶段入口均在 `v2_compute_bridge.h` 中标记为 `static __aicore__ __attribute__((noinline))`，彻底消除跨 TU MIX COMDAT 碰撞并确保 4/4 fatbin 零栈溢出（`0-Spill`）与零热循环 `VLOOP/CALL`：

1. **`V2PrepTile`**（`prep_tile_v2.h` + `prep_v2_{layout,cube,vec_p0,vec_p2}.h`）：单遍融合块准备（有界/直通/Softplus/Flex 预处理 + 局部求逆 + 32->64 预合并），直接写入 3-Zone 缓存或 `V2Rank0Ring`。
2. **`V2Sum128Em`**（`sum128_em_v2.h`）：以 4-chunk（128 token）为单位流式消费 3-Zone H-Cube / H-AIV 产出全 FP32 `[E | M]` 仿射摘要。
3. **`V2FwdTile`**（`fwd_tile_v2.h`）：消费 3-Zone C-Fwd 与合并初态 `H0` 执行双缓冲 Block64 前向，支持 Rank 0 L2 环直通（`V2Rank0Ring`）免 HBM PrepareCache 往返。
4. **`V2Sum64Em`**（`sum64_em_v2.h`）：服务 4 个保存态键（Keys `12, 15, 18, 21`），在 V1 `KcpCache32` 上以 2-chunk 粒度并发归约 `E || M`（与保存逐 chunk 状态 `h` 解耦兼容）。
5. **V1 兼容栈（`op_kernel/arch35/`）**：`WindowForward`、`KcpSummary32`、`KcpBlockSummary128`、`KcpCachedForward` 与 `AffineMerge` 继续支撑 Packed 多段、相对衰减与非对齐尾头场景。

### 4.2 MultiRoot 条带化前缀树与跨卡协议

- **MultiRoot（`arch35/multiroot_striped_tree.h`，默认 `mode 6`）**：
  - **Stage A（机内 `K` 卡条带归约）**：每个 head 按 `h % K` 归属不同根卡，消除单主卡瓶颈；
  - **Stage B（跨机 `N` 节点前缀扫描）**：确认 SuperPoD `N >= 4` 默认启用紧凑 Radix-4（`mr_radix4`，`N=8` 仅 2 轮 4 槽），集成 **L1-Opt 1 Stage B 接收缓冲就地折叠**（`MultiRootStageBFoldReceived`）、**L1-Opt 2 MTE 流水广播**（`PutBroadcastMtePipelined` + `PublishMtePeersBatch`）、可选双框桥接（`DualChassisBridge`）与 Packed `mr_stageb_prune` 跨度裁剪；
  - **Stage C（机内分发、仿射合并与前向）**：按条带归约 `H0` 并直接衔接 `V2FwdTile` / `KcpCachedForward`。
- **Flat 协议（`arch35/scan_parallel_exchange.h`，`mode 2/5`）**：包含 `RunFastScanForward`（`O(log P)` 倍增扫描，CP2 V2Rank0Ring 默认路由）与 `RunMultiWaveStream`（单机多波流式，服务 `H=16/48`、保存态与缓存溢出场景）。
- **传输层（`slot_transport.h`）**：支持 MTE（UB 零拷贝直发 / 广播）与 UDMA（固定 `QP = 1` + `O(1)` 定向 64B `UdmaFlushQpCtx`）。

### 4.3 Host Stable-ABI 低开销派发（`torch_custom/fla_npu/`）

C++ 适配层（`acl_meta.h`、`exec.h`、`stable_flash_kda_cp_fwd.cpp`）对 `aclnnGetWorkspaceSize` 与 `Launch` 指针做调用点 `static` 缓存并全程零堆分配；Python 入口缓存 `torch` 类型并在推理态跳过 `.detach()` 分配。

## 5. 工程门禁与验证约束

1. **构建与打包门禁**：`build_op.sh` 校验 23-Key `[0..22]`；`CMakeLists.txt` 与 `cmake/func.cmake` 完整打包 `arch35/` + `arch35_v2/`，wheel 内 OPP 源码 `0` 悬空 `#include "..."`。
2. **二进制质量红线**：4/4 dtype fatbin 经 `llvm-objdump` 核验 `0` 栈溢出（`0-Spill`）、`MIX ELF = 0`（无 AIC 误含 AIV 指令、无未定义符号）、`V2_FUNCS 160 == 160`。
3. **内存与同步门禁**：`mssanitizer` 4 工具（`memcheck` / `racecheck` / `synccheck` / `initcheck`）`0 ERROR`。
4. **精度与确定性门禁**：23-Key 70-case ATK FP64 精度矩阵全通过 + 20-case L4 脏 HBM 确定性 `det == 0.0`。
