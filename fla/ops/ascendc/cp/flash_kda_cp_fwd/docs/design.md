# FlashKdaCpFwd 设计文档

## Host contract

The signed exchange attribute keeps protocol bits 0–49 (bit 7 carries
`kWireFlagSwitchReset` for in-stream B2 window switching). Bits 50–62 carry
an explicit total workspace ceiling in MiB minus one (codes 63–8191).
Zero selects automatic sizing. Stable masks off the budget for protocol
checks and forwards the full value. ACLNN and tiling validate it through
`WirePlan`. Only decoded protocol fields reach device tiling. In automatic mode,
plain and saved MR use the actual head count if the full workspace fits
in 768 MiB. Otherwise the agreed width is limited to one worker wave
and the capacity left under 2560 MiB after system, repair and tail scratch.
The existing stripe and 16-phase checks still apply. Flat uses the hard
limit with its own streaming eligibility. Explicit budgets keep the previous
full-width preference and saved MR ceiling of 768 MiB. Session agreement
distinguishes automatic sizing (code 0) from explicit 2560 MiB (code 2559).

The session gathers schedule options and capabilities at creation. CANN
maps visible device indices to physical IDs before the SuperPoD probe.
The host planner encodes the budget and the agreed scan algorithm in
`exchange_arg`. Tiling validates the plan without sampling process policy.
The only tiling environment read is `FLA_NPU_KCP_TRACE_KEY`. See the
[complete runtime list](api.md#runtime-environment) for transport settings.

Context construction validates boundaries and stream ownership locally.
Strict agreement adds one Gloo gather of global cuts and local failures
before the batch ID advances. The same session flag gates forward
agreement (including `kWireFlagSwitchReset`). Session creation retains
its collective preflight and creation fingerprint (`switch-v5-inline-b2`)
so mixed versions reject before opening a window. Incompatible window
transitions require zero host sync and zero CPU Gloo collectives:
causally safe MR Normal <-> Range transitions with non-growing Stage B
span are elided (A-Lite, 0 us), while remaining switches set `WirePlan`
bit 7 (`kWireFlagSwitchReset`) -> `td.wavePlan` bit 17 (`kFlagSwitchReset`).
Before `RunFamily<T>`, a `noinline` MIX-symmetric device prologue runs
`barrierA` (`O(log2 P)` transport-agnostic dissemination with monotonic
epoch and `< 5 us` in-band `kError` propagation), resets local `ready[]`,
`free[]`, `staging`, `received` and `sent` while preserving `completed`,
`barrierA` and `barrierB`, runs `barrierB`, and latches status to AICs
via `switchLatch` + `CrossCoreSetFlag/WaitFlag`.

For single-node A5 CP4 and CP8, up to 64 tokens per rank (two chunks)
whose context heuristic falls back to Flat (`exchange_mode == 2`) can reuse
the preceding plain inference MR Normal or Range window instead of dropping
out of MR (batches already selecting MR Normal follow normal cache sizing). The session must use
hierarchical MR, H and K must match, and the previous width must still fit
the current budget. Single-node windows have no Stage B, bridge or pruning.
Local-only batches, forced FastScan, saved states, training and larger
batches follow ordinary selection. The short-batch plan cache includes the
previous window. The creation fingerprint distinguishes this policy before
any rank can skip a switch. Strict agreement checks the resolved wire plan.

A continuous shard intersects consecutive global intervals. Only the first
may continue from a predecessor and only the last may continue to a successor.
The host reports the global ID and terminal flag for each local row. Masked
seeds are selected on device into local segment order, with an unused slot
for an incoming prefix. The recurrence and the FP64 reference are unchanged.
All five projected inputs retain their independent strides.

Queued KCP submissions capture a session ID and its resolved host poison
function by value. Failure marks that ID under the existing host mutex.
The next host begin rejects the handle. Successful submissions add no
synchronization. Non-KCP operators keep their deferred error reporter.

## 1. 概述与数学建模

`aclnnFlashKdaCpFwd` 是面向 Ascend 950（`DAV_3510` / `arch35`）的 KDA（Key-Driven Attention）Context Parallelism（CP）通算融合前向算子。算子在单次核函数启动内融合本地块计算、跨卡前缀交换与状态接力前向，消除传统拼接方案的多轮核启动与 HBM 往返。

### 1.1 仿射状态递推与跨卡线缆精度红线

在 `chunk_size = 32`、头维 `K = V = 128` 约束下，任意连续 token 区间对入口状态 `H_in`（`128 x 128`）严格满足线性仿射关系：`H_out = M @ H_in + E`，其中 `(E, M)` 为 `128 x 256`。相邻区间 `A, B` 的仿射摘要满足结合律复合：`M_AB = M_B @ M_A`、`E_AB = M_B @ E_A + E_B`。

- **跨卡精度红线**：所有跨卡传输的状态 `H`（`64 KiB / head`）与仿射摘要 `[E | M]`（`128 KiB / head`）严格采用全 IEEE FP32，避免慢衰减长序列下低精度压缩带来的误差放大。
- **片上块粒度**：保持 `chunk_size = 32` 局部求逆，通过片上融合 `PreMerge64` 合并为 `Block64` 接力前向与 `BlockSummary128` 4-chunk 摘要归约，避免大块求逆开销与多段 GM 往返。

### 1.2 Wave 38-B 序列入口（V2）

每个 rank 只可能在第 0 段接收前缀，只有最后一段可能跨出本卡。
Host 用全局边界右侧二分得到首段编号，kernel 按头以 64 位字节偏移定位。
对于带初态的起始段，Arch35 由 WindowForward 一次生成本地结果与
`E' = M @ initial_state + E`，发送紧凑 E 或完整 `[E' | 0]`。
分波保留原头范围，尾波按整头执行。延续段的 Chunk32 / BlockSummary 仍从
零计算仿射映射，实际执行时只消费 SHMEM 前缀。

Arch35 每个 AIV 负责 64 个 K 行。KV 直接加载至 g0 的 32 KiB 暂存区。
VK 在首个 chunk 前借用 UB [16,48) KiB，按 128 行各读 64 列，
MTE2_V(6) 后 Gather 转为 KV，再由原有 BF16 scatter 写入 s1。
借用前后执行 PIPE_ALL，V_MTE2(0/1) 保护 g0，沿用原有导出和通信同步。
不增加 UB、L1、workspace 或 TilingKey。

## 2. Host Tiling、模板 TilingKey 与硬件抽象

### 2.1 平台宏与硬件信息动态查询

- **Host 侧**：通过 `PlatformAscendC` 动态获取芯片架构（`GetCurNpuArch() == NpuArch::DAV_3510`）、AIC 核数（`GetCoreNumAic()`）、片上各层级内存容量（`GetCoreMemSize` 校验 `UB >= 248 KiB`、`L1 >= 512 KiB`、`L0_A/L0_B >= 64 KiB`、`L0_C >= 128 KiB`，并按 `CoreMemType::L2` 动态计算半波缓存预算）及系统工作区下限（`GetLibApiWorkSpaceSize()`），避免写死单型号核数或片上内存常量。
- **Kernel 侧**：使用 `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` 进行架构门控，以 MIX 1:2（1 AIC + 2 AIV）模式启动；严格使用 `ASCENDC_TPL_SEL` + `GET_TPL_TILING_KEY` 模板编程分派。

### 2.2 TilingKey 定义（`flash_kda_cp_fwd_tiling_key.h`）

单一 5-bit `KERNEL_ID`，24–31 未注册。令 M = 4 × gate + 2 × !norm + !beta，
gate 按有界、直接输入、Softplus 顺序编码为 0、1、2。FUSED 为 M0。FLEX 在 VF 外选预处理。
训练带 h（包括完整保存）共用 TRAIN_SAVED，只有关闭重算才绑定完整激活。

| ID | KCP_FWD_KEY_ 后缀 |
| --- | --- |
| 0 | `MR_INFER_BOUNDED_L2_SIG` |
| 1 | `MR_INFER_BOUNDED_L2_RAW` |
| 2 | `MR_INFER_BOUNDED_RAW_SIG` |
| 3 | `MR_INFER_BOUNDED_RAW_RAW` |
| 4 | `MR_INFER_DIRECT_L2_SIG` |
| 5 | `MR_INFER_DIRECT_L2_RAW` |
| 6 | `MR_INFER_DIRECT_RAW_SIG` |
| 7 | `MR_INFER_DIRECT_RAW_RAW` |
| 8 | `MR_INFER_SOFTPLUS_L2_SIG` |
| 9 | `MR_INFER_SOFTPLUS_L2_RAW` |
| 10 | `MR_INFER_SOFTPLUS_RAW_SIG` |
| 11 | `MR_INFER_SOFTPLUS_RAW_RAW` |
| 12 | `MR_INFER_H_FLEX` |
| 13 | `MR_RECOMPUTE_FUSED` |
| 14 | `MR_RECOMPUTE_FLEX` |
| 15 | `MR_TRAIN_SAVED_FLEX` |
| 16 | `FLAT_INFER_FUSED` |
| 17 | `FLAT_INFER_FLEX` |
| 18 | `FLAT_INFER_H_FLEX` |
| 19 | `FLAT_RECOMPUTE_FUSED` |
| 20 | `FLAT_RECOMPUTE_FLEX` |
| 21 | `FLAT_TRAIN_SAVED_FLEX` |
| 22 | `COMM_FALLBACK` |
| 23 | `GENERIC` |

Session 以协商后的核数、L2、缓存预算、全局边界决定协议。Log 窗口 exchangeMode 的
低 37 位保留，37–40 为协议，41–46 为 workers，47 为 relay，48 为 half-wave，49 起为版本 1。
协议顺序为 Basic、Fast、Stream、Hier、HierWave、MR Normal、MR Range、MR 2Wave（1–8）。
A-Lite 因果安全 MR 切换免切窗（0 us），其余跨协议或 Stage B 扩张切换通过 `WirePlan` bit 7 -> `wavePlan` bit 17 触发设备侧 `noinline` B2 内联切窗（零 Host 同步、零 Gloo）。MR 保存态始终走 Range。
版本不匹配应整组停止提交并重建 Session，轮换完整 wheel 与 OPP。

### 2.3 Host 连续调度公式（`flash_kda_cp_fwd_tiling.cpp`）

1. **低头数扩核（`H < W SubWave`）**：当 `heads < availCores` 且非全缓存模式时，每头分配 `pSub = min(availCores / H, chunks / 4)` 个计算组，令 `blocks = workers = min(workerLimit, pSub * H)`、`controlWorker = workers - 1`，确保所有启动核全部参与 `SyncAll`，无孤儿核死锁。
2. **滚动缓存头数（`prepareCacheHeads`）**：单头缓存 `bytesPerHead = chunks * 35328 + (chunks / 2) * 2048` 字节；总需求超预算时在单机流式模式依次降级为 `min(H, 2W)`（双波 Ping-Pong）或 `min(H, W)`（单波滚动），通过 `head % cacheHeads` 复用槽位。
3. **流式与倍增** 在 CP2–4 的连续跨度与缓存资格满足时比较两种代价。传统分层及 HierWave 与显式 MR 2Wave 归入 22。Basic Scan、Gather 与跨卡 Direct 使用 23。

4. **Flat 保存分块状态**。Key 18 仅在全局单序列、整波（`H % W == 0`）且协商选中 Stream 时启用缓存。强制 FastScan、预算不足或不满足整波时保留原路径，FastScan 不启用 relay。发送端无外部初态时，Key 18 和 Key 21 的单段 Stream 首卡按波准备缓存，再发送紧凑 E。有外部初态的首卡仍由 WindowForward 读取初态。Key 18 的收发双方使用与保存态 MR 相同的无拆分 Chunk32 生产与消费顺序，每 32 个 token 保存一次入口 h，不能合并为 Block64。沿用原缓存上限、槽位及 ready/free 同步。

### 2.4 Gather 与 MR 重算的缓存边界

- Key 23 的跨卡 Gather 或 Direct 在本卡只含一个有前驱的段、无需 relative scores、
  token 数为 64 的倍数、头数为 2W 的倍数且工作区可容纳全部头时准备缓存。其他情况沿用原调度。
  无前驱的发送端仍通过 WindowForward 生成带步长的 [E | 0]，保持初态语义和远端槽位布局。
- 需要 h 时保留每个 Chunk32 的入口状态，用 BlockSummary64 生成摘要。其余情况合并相邻块，
  使用 BlockSummary128 和 DualHead，训练重算仍写 H0。尾卡只准备和消费缓存，无需发送摘要。
- 有下游、至少两个 worker、至多八个 rank 且所有远端均支持 MTE 时，控制 lane 先取得本轮
  全部发送 credit，包含仅发信号的 peer。各 AIV 按 256 字节对齐分摊完整 FP32 载荷，
  写回完成并同步后再由控制 lane 发布 READY。其余传输沿用 GatherSend。接收和归还 credit 的协议不变。
- Key 14 与 Key 13 共用单段重算的合并条件。每波须包含完整的 2W 头倍数且能放入缓存，
  token 数须为 64 的倍数。带外部初态的首卡保留原路径，Flex 数值修复保持启用。
  Key 12 和 Key 15 仍须保存中间 h，不能省略每对块中第二个块的入口。

## 3. 内存布局：SHMEM Arena 与 User Workspace

### 3.1 SHMEM 跨卡共享 Arena（`forward_window.h`）

Log-Slot 布局（`signals = ceil(log2(R))`，`slots = signals + 1`）支持跨 epoch 零重启复用：

| 区域 | 大小 | 职责 |
| --- | --- | --- |
| `Slot[0..signals-1]` | `signals * H_cap * 128 KiB` | 跨卡接收槽（流式用 `Slot(0)`；倍增按轮用 `Slot(0..signals-1)`；`2 x K` 组内/跨组分槽） |
| `Slot[signals]` (`sendSlot`) | `H_cap * 128 KiB` | 本地出站暂存槽（RDMA 或 `TailSplit` 汇集发送；MTE 满波直接从 UB 零拷贝直发） |
| `window.states` | `H_cap * 64 KiB` | 本卡每头归约后的真实入口初态 `H_0(h)` |
| `window.scratch` | `min(H_cap, 32) * 256 KiB` | 非缓存回退路径的仿射合并工作区（A5 缓存路径由 User Workspace 独立接管以支持任意核数） |
| `window.ready[0..4*signals-1]` | `4 * signals * 64 B` | 独立 Cache Line 到达信号 `(epoch, payloadKind)`，支持多波并发发信 |
| `window.free[0..signals-1]` | `signals * 64 B` | 槽位流控信用（初值 `1`，发前清 `0`，下游消费毕远程置 `1`） |
| `staging / received / sent / completed` | `5 * 32 B` | 信号源暂存、错误传播与 epoch 完成标志（`completed` 切窗期间永不重置） |
| `barrierA / barrierB / switchLatch` | `(2 * ceil(log2(R)) + 1) * 64 B` | 64B 对齐单调递增 Dissemination Barrier 双槽与 AIV->AIC 切窗结果锁存（落入现有 2 MiB 对齐松弛，heap 增量 0 B） |

### 3.2 User Workspace（`prepare_cache.h::KcpCache32`）

```text
[systemWorkspace (max(GetLibApiWorkSpaceSize(), 16 MiB) on A5 MIX)]
  + [ChunkCache:       cacheHeads * maxChunks * 35,328 B]  (512 B aligned per chunk)
      +0      kOffW     : [32, 128] BF16 ND  (8,192 B)
      +8192   kOffU     : [32, 128] BF16 ND  (8,192 B)
      +16384  kOffKbar  : [32, 128] BF16 NZ  (8,192 B)
      +24576  kOffQbar  : [32, 128] BF16 NZ  (8,192 B)
      +32768  kOffAqk   : [32, 32]  BF16 NZ  (2,048 B)
      +34816  kOffDecay : [128]     FP32     (512 B)
  + [PairB10:          cacheHeads * (maxChunks / 2) * 2,048 B]
  + [TailSubSummary:   workers * 128 KiB]
  + [TailSubInitState: workers * 64 KiB]
  + [SummaryScratch:   workers * 256 KiB]
```

## 4. 五大核内执行引擎与三级流水

### 4.1 五大执行引擎（`op_kernel/arch35/`）

1. **`WindowForward`**（`window_forward*.h`）：`rank 0` 无上游依赖时的单遍 128-token 窗口直算引擎，不落 ChunkCache 直接产出 `Out` 与终态 `E0`；推理态通过编译期 `if constexpr (!SaveTraining)` 将 `queryScale` 折叠至 `q_rstd`，配合静态 `RegQueue` 与 `STEADY` 同步压缩标量与向量开销。
2. **`KcpSummary32::CacheOnly + PreMerge64`**（`chunk32_l1_summary.h`）：非 `rank 0` 在等待上游期间提前计算局部因子并在 Cube L1 / AIV UB 片上完成 32->64 预合并；`ExportOperands` 采用 4× `DIST_E2B_B32` 消除 `bTileUb` 与 `LocalMemBar`，并将 `FinishPreMergeAiv` 拆分为 `FinishPreMergeScaleSavedAiv`（位于 `WaitCubeV<kStateStored>()` 前，与 Cube `FormWu1AndPreMergeFused` 完全重叠）和 `FinishPreMergeWuAiv`（以 `MTE3_V(4)` 保护 `kPmOutUb`）；推理态通过编译期 `FoldQueryScale` 消除逐行 `queryScale` 乘法。
3. **`KcpBlockSummary128`**（`block_summary_128.h`）：以 4-chunk（128 token）为单位归约局部仿射摘要 `[E | M]`，支持零额外开销导出半段中点摘要（`saveHalfMidpoint`）。
   每个完整 quad 沿输出列把 FP32 `dS` 分成两个 128 × 128 面板。每个面板按 `KA @ ZA`、`KB @ ZB` 顺序累加。第一半经 FIX 写回后，两条 AIV 分别更新 64 行并打包下一轮状态，与第二半的 Cube 计算重叠。尾部仍走整宽路径。
   L0B 低、高半区各放两个 16 KiB 面板。L0C 沿用 [128, 256) KiB，每条 AIV 复用两份 32 KiB 的 dS 视图和两份 16 KiB 的 S 打包视图。两条 ZAReady 均到达后，第一半复用已消费的 WS_A 标志 3/19，第二半使用 7/23。写 S 前等待两次 Z 的 MTE3 读取完成，两个面板都完成后才导出中点或终态、发布下一轮 SReady。
4. **`KcpCachedForward`**（`cached_forward.h`）：消费 `PrepareCache` 与入口初态执行 `Block64` 双缓冲前向，支持同头双流乒乓（`RunDualStreamSameHead`，`kDsHPackUbA/B` 与 `kDsZPackUbA/B` 双缓冲常驻 `244/248 KiB <= 248 KiB` UB，独立 `MTE3_V(1..4)`）；状态 `H` 常驻 `UB[0..32 KiB)` 供末块 MTE 零拷贝直发，冷缓存与只写训练输出启用 `CACHE_MODE_DISABLE`。
5. **`AffineMerge`**（`gather_forward.h`）：实现 UB 拆 lane 仿射状态合成（`ApplyAffineToCompactStateUb`）与摘要复合（`ComposeAffineSummary`）。

### 4.2 多核协作与跨卡协议（`forward_schedule.h` & `scan_parallel_exchange.h`）

- **单机多波流式（`RunMultiWaveStream`）**：发送方计算 AIV 并行 `PutUbSliceMteDirect` 推送 `UB[0..32 KiB)` 至下游 `Slot(0)`，`SyncAll` 后由控制核发 `ready[w]`；`r1..r_{W-1}` 在等待 Wave 0 期间执行 `prePrepLookahead` 提前准备 Wave 1，`H >= 96` 时在 MTE 推送后启动 `nextPrepWave` 保护 `UB[0..32 KiB)`。
- **倍增扫描（`RunFastScanForward`）**：`O(log R)` 轮多核并行 MTE 推送；Wave 57-lite（expB）起关闭 `r1` 串行 `directRelay` 及 `skipR0ToR2` 以消除 `CP>=4` 级联堵死，全员执行 `O(log R)` 倍增扫描；在 `CP8` 的 `r6/r7` 上利用 `dist=4` 等待窗口提前完成 `Slot(0) = Slot(0) o Slot(1)` 预复合。
- **分层扫描（`RunHierWaveOverlap` / `RunHierarchicalScanForward`）**：支持单机虚拟 `2 x K MTE` 与多机 `N x K`（Stage A 机内 MTE 倍增 -> Stage B 跨机条带化 RoCE/UDMA 倍增 -> Stage C 机内 MTE/UDMA 拼装 + 仿射合并 + `KcpCachedForward`）。
- **多引擎与 Multi-QP UDMA 传输（`slot_transport.h` / `session.py`）**：默认根据拓扑选择传输引擎，支持通过 `engine="mte-udma"` 启用硬件 UDMA（C++ 初始化固定 `aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1U)` 锁死 `QP=1`，无需环境变量），采用 `UdmaLaneId` 1:1 核-QP 映射与定向 64B `UdmaFlushQpCtx` + `O(1)` `UdmaQpPutAndQuiet`，彻底消除 `O(world)` 静默开销以支撑超节点 CP128。
- **Packed 变长与训练边界防护**：`ready[0]` 携带线缆自描述载荷类型防跨卡半波错位；`RunCachedSegment` 在 `h0 != nullptr` 时严格关闭半段双流快路径。

### 4.3 Host Stable-ABI 低开销派发（`torch_custom/fla_npu/`）

- C++ 适配层（`acl_meta.h` / `exec.h` / `stable_flash_kda_cp_fwd.cpp`）对 `aclnnGetWorkspaceSize` 与 `Launch` 指针做调用点 `static` 缓存（免互斥锁与 `unordered_map` 查表），`AclTensorView(AtenTensorHandle)`、`IntArray1`、`CStrView`、`nd_tensor(context)` 与 `partition_count` 全程零堆分配；Python 入口（`kda.py`）缓存 `torch` 类型对象并在推理态跳过 `.detach()` 分配。

## 5. 工程门禁与验证约束

1. **静态与寄存器红线**：`static_review.py` 保持 `0 errors, 0 warnings`；所有 `.vector.thread` 符号经 `llvm-objdump` 核验零 BiSheng VF 寄存器溢出（禁止在 `__VEC_SCOPE__` 内引入运行期分支）。
2. **内存与同步门禁**：通过 `mssanitizer` 4 工具（`memcheck` / `racecheck` / `synccheck` / `initcheck`）与 `msprof op simulator` 零事件重复校验。
3. **精度与确定性门禁**：CP2/CP4/CP8 全矩阵（`H < W`、`H = 28/32/40/64/96`、非 32 对齐、Packed、训练重计算/全缓存、脏内存注入）对标 FP64 参考误差 `< 5e-3`，连续多轮比特级确定性漂移 `== 0.0`。
