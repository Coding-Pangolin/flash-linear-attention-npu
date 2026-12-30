# FlashKdaCpFwd 验证记录

当前验证以 Ascend 950DT（`DAV_3510`、CANN `9.3.0.P257`、SHMEM `1.7.0`）单算子 `FLA_NPU_OPS=flash_kda_cp_fwd` Release wheel（Host ABI v6、23-Key `[0..22]`、Clean-Sheet V2.2 + MultiRoot）为基准。复跑命令见 [examples/cp](../../../../../../examples/cp/README.md)，CPU FP64 参考与用例覆盖见 [ATK 测试说明](../../../../../../tests/atk/flash_kda_cp_fwd/README.md)。

> **硬件排障与环境注解**：存在 NPU 0/1 Critical 退化硬件的异常节点（曾在历史 CP32 归档日志中诱发单次 `173.0 ms` 尾延迟异常，健康节点同构复测为 `5.09–5.16 ms`）已从所有性能与精度基线中剔除。多网卡 950DT 节点使用 `torchrun` 运行时需显式设置 `GLOO_SOCKET_IFNAME=data0.172`，确保 `sess.close()` 在 `~2 s` 内退出。

## 1. 静态门禁、CPU 契约与二进制质量（Wave 73–76）

| 验证门禁 | 覆盖范围与关键指标 | 结果 |
| --- | --- | --- |
| CPU 单元与契约测试 | `python3 -m unittest discover -s tests -t tests -p 'test_kcp_*.py'`（`204/204`）：覆盖 23-Key Host/Device 单源编译期锁、6,300+ 组 C++/Python `ResolveCacheBudget` 预算对照、V2-aware 内存估算暴力扫对齐、CP2/CP4/CP8..CP64 路由契约、ABI v6 / `PROTOCOL_WORDS=27` / `UDMA QP=1` / `kBootstrapSeconds=120` / `KCP_L1_OPT4_UDMA_MQP_BATCH=0` / 唯一 env `FLA_NPU_KCP_TRACE_KEY`、C++ 同进程 `lastTransport` (`11003`) 拦截与 `InitializeShmem` UDMA/RoCE/`status -3` 诊断契约、线程安全 `close()`/`check_completion()`、`CMakeLists.txt`+`cmake/func.cmake` `arch35_v2/` 打包闭环、`build_op.sh` 23-Key 校验、`vintlv` 蝶形转置与零拷贝契约及文档卫生检查 | **204/204 PASS** |
| 4/4 Release Fatbin 二进制检查 | 全部 4 个 `(gate, beta)` dtype 组合（FP32/BF16）fatbin 经 `llvm-objdump` / `nm` 审计：`WEAK_KCPV2_SYMS = 0`、`CROSS_ROLE_CALLS = 0`、`AIV_AIC_INSNS = 0`、`UNDEF = 0`、`AIC_AIV = 0`、`SP_5151_5951 = 0/0`、`SP_ST/LD = 0/0`、`V2_HOT_CALL = 0`、`vec_x30 = 0/0`、`V2_FUNCS 160 == 160`、`V2_PREP_AIV 70 == 70`、`SYNC_MTE3_V = 0`、`WHOLE_OBJ_VLOOP = 0`、Wave 75 净缩减 `.text = -338,356 B`（`-330.4 KiB`）、wheel OPP 源码 `arch35_v2/` `10` 个头文件 `0` 悬空 `#include` | **4/4 PASS** |
| 4-Tool `mssanitizer`（单卡 + 4-Rank 真实 SHMEM） | `memcheck` / `racecheck` / `initcheck --initcheck-address-space=all` / `synccheck`：22 用例 × 4 工具 = `88/88`（覆盖 `K15 svf1` Dense/Packed、`K15 svf0`、`K12 svf1`、`K18 svf0/svf1`、`K13 Chunked`、`K22 2Wave r4/r2`、`K00 MR`、`K01/K06/K17`、`a93f29a5` BF16 gate/beta、GVA、非连续 strided 视图、B2 `SwitchResetPrologue`）+ 4-Rank 真实 SHMEM MTE `K00 <-> K15` B2 协议切换 55/55 已完成 `FlashKdaCpFwd` 核实例零报错 | **88/88 + Live 4-Rank 0 ERROR** |
| 23-Key 冻结 ATK + 扩展 FP64 精度矩阵 | `70/70` 官方冻结 ATK（`63/63` CP<=4 + `7/7` CP8，Keys `0..22` 全覆盖、`worst_det = 0.0`）+ `8/8` Long-`T=4096` FP64（`out_rel <= 0.00470, st_rel <= 0.00371, h_rel <= 0.00377`）+ `7/7` CP8 4-Node `lw=2`（`mr_radix4`/`Chunked`/`2Wave`/`svf1`）FP64（`out_max <= 0.000659, det = 0.0`） | **85/85 PASS (`det = 0.0`)** |
| Colab L4 GPU 对比包与脏内存确定性门禁 | `20/20` 实硅用例（`10/10 MR + 10/10 FLAT`）对照上游 GPU 基线并注入非零脏 workspace 连续复跑，最大比特漂移 `det == 0.0` | **20/20 PASS** |

## 2. Ascend 950DT 超节点实硅性能（CP2 → CP64，Clean-Sheet V2.2 + MultiRoot）

### 2.1 CP64 全尺寸超节点吞吐与 vs PR #866 基线（8×8 MTE，SuperPoD）

| 规模与配置 | KCP V2.2 + MR (`mr_radix4`) | 吞吐 / 对比结果 |
| --- | ---: | --- |
| **4M-Token 极限长序列**（`CP64`, `T_local=64K`, `H=64`, `INFER`） | **`9.443 ms`** | **`444.1M tok/s`** |
| **CP64 全矩阵 vs PR #866 小算子基线** | — | **`3.52×` 几何均值加速（GM）** |
| **CP8 → CP64 MTE 弱扩展效率**（固定 `T_local`） | `CP8 -> CP64` | **`98.7% – 98.9%` 弱扩展效率**（`det = 0.0`） |

### 2.2 Wave 73 实硅收益（`5120 MiB` 自动预算 + L1-Opt 1/2，CP4 & CP8 MTE）

- **`H=128, T=32K` / `H=64, T=64K`（`INFER` / `RECOMPUTE`）**：自动预算提升至 `5120 MiB` 后免去 2-batch / 4-batch 滚动切换，单批全宽进入 `V2Cache3Zone` / `V2Rank0Ring`；CP4 `H=128 T=32K` packed FLAT 脱离 `cache=0` 悬崖，实测 **`24,772 us -> 10,088 us`（`2.46×` 加速）**。
- **Stage B 折叠与 MTE 广播（L1-Opt 1 + 2）**：显著压缩多节点 Stage B 通信同步尾延，4/4 fatbin 零溢出通过。

### 2.3 Wave 74 主机策略、预算与运行时加固实硅验收（Ascend 950DT 单机 8/8 空卡对称 ABBA）

1. **单机 CP4 / CP2 Dense 默认路由修复（`[A-3]`，vs `3aed4a4` 对称 ABBA，全员 `det = 0.0`）**：
   - **CP4 默认 `multiroot=None -> MR (mode 6)`（19/19 零回退）**：`RECOMPUTE H=64 16K` **`4,264.5 -> 2,677.8 us`（`-37.21%`）**；`INFER H=64 32K` **`6,170.9 -> 4,639.3 us`（`-24.82%`）**；`INFER H=64 16K` **`3,282.7 -> 2,503.7 us`（`-23.73%`）**；`INFER H=48 16K/4K/2K` **`-22.34% / -19.33% / -17.22%`**；`INFER H=128 16K/32K` **`-10.82% / -10.25%`**；`TRAIN_SAVED H=64 16K` **`-9.33%`**；`H=16/32`（`2K/4K/16K`）零回退（`-5.97% .. +0.69%`）。
   - **CP2 实硅标定路由（`RECOMPUTE` 与 `T>=16K, H<=2W` 走 `FastScan`，短序列/多波/保存态保留 `Stream`）**：`RECOMPUTE H=64 16K` **`3,381.9 -> 2,484.5 us`（`-26.54%`）**；`INFER H=32/64 16K` **`-3.20% / -2.02%`**；短序列 `T=2K/4K`、多波 `H=128`、`H=16/48` 与 `TRAIN_SAVED` 保留 `Stream` 零回退。
2. **`TRAIN_SAVED (Key 15)` `2560 MiB` 自动预算与显式上限直通（`[A-4]`，CP4 & CP8 对称 ABBA）**：
   - **`k15_H128_32K_auto`**：CP4 **`21,352.3 -> 19,695.9 us`（`-7.76%`）**、CP8 **`21,371.3 -> 19,737.7 us`（`-7.64%`）**，接收卡工作区 **`4,575 -> 1,167 MiB`**（`bh=32 x 4`），实测 HBM 增量直降 **`-3.33 GiB`**（`18.00 -> 14.67 GiB`），`det = 0.0`。
   - **`k15_H64_16K/32K` & `H128_16K`（auto）**：100% 维持单批全宽，零回退（`+0.03%..+0.14%`）。
   - **显式 `max_cache_mb=2048`（不再静默截断至 `768 MiB`）**：`k15_H128_32K_exp2048` 在 CP4 **`38,041.2 -> 19,679.8 us`（`-48.27%` / `1.93×`）**、CP8 **`38,209.4 -> 19,708.0 us`（`-48.42%` / `1.94×`）**。
3. **同进程 `mte -> mte-udma` `errcode:11003` 防护、实卡示例与 FP64 精度（`[A-6]` / `[A-9]`）**：
   - **Sil-3（CP2）**：同进程 `mte` 前向 PASS -> 切换 `mte-udma` 被 `kcp_host_create` 干净拦截并报 `CANN errcode:11003` -> 同进程重建 `mte` 前向 **PASS（`det = 0.0`）**，证明 ACL 上下文零污染。
   - **Sil-4（CP2 & CP4）**：`examples/cp/check_kcp_shmem_batches.py` 默认 `hierarchical_scan` 在 CP2（4 epochs）与 CP4（8 epochs）全部 PASS（`out_max_abs <= 0.000941`）；全部 15/15 变更路由用例（CP4 8/8 + CP2 7/7）对照 CPU FP64 精度 100% PASS（`out_max <= 0.000460`, `st_max <= 0.004925`, `h_max <= 0.006378`, `det = 0.0`）。

### 2.4 Wave 75 设备内核优化与全门禁实硅验收（单机 8/8 空卡对称 ABBA vs Wave 74 `2b5cad4`）

1. **`[A-5]` 根治 `state_v_first=True` `2.93×` 延迟悬崖与 `K18` L2 合并写（`vk_transpose.h`、`cached_forward.h`、`window_forward_vector.h`）**：
   - **实硅根因定位与修复**：旧实现 `TransposeHalfStateNdBf16` 使用 `64 × Gather(key << 7)` 在 UB 上触发 64-way Bank 冲突，阻塞 `PIPE_V` 并拖慢 Cube `kZReady` 流水（贡献几乎全部 `+20.35 ms` 悬崖）。Wave 75 改用纯向量寄存器 4 级 `Interleave`（`vintlv` B16）蝶形转置配合 `DATA_BLOCK_COPY stride=4` 直读 `kHPackUb`；实硅四变体对照同时证实 `svf1` 跨 lane 128B 交错写回保留 `CACHE_MODE_DISABLE` 可避免跨核 L2 伪共享（节省 `-404 us` on `K15`、`-1.68 ms / -11.4%` on `K18 svf1`），而 `K18 !state_v_first_` 单 lane `512 × 32B` 跨步写启用 `CACHE_MODE_NORMAL` 可触发 L2 合并写提速 **`1.28×–1.31×`**。
   - **对称 ABBA（`B1-A1-A2-B2`，`A = W74 2b5cad4` vs `B = W75 d34a8bf`，CP4 `19/19` & CP8 `20/20` 100% 比特一致 `BITEXACT_DIFFS = []`, `det = 0.0`）**：

| 用例（Hero 目标与零回退护栏） | CP4 `W74` (us) | CP4 `W75` (us) | CP4 收益 / 加速 | CP8 `W74` (us) | CP8 `W75` (us) | CP8 收益 / 加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`k12_H64_16K_infh_svf1`**（Hero） | 14,883.75 | **4,766.66** | **`-67.97%` (`3.12×`)** | 14,892.70 | **4,788.55** | **`-67.85%` (`3.11×`)** |
| **`k15_H64_32K_trsav_svf1`**（Hero） | 31,173.48 | **10,892.25** | **`-65.06%` (`2.86×`)** | 31,213.83 | **10,873.82** | **`-65.16%` (`2.87×`)** |
| **`k15_H64_16K_trsav_svf1`**（Hero） | 15,841.82 | **5,623.48** | **`-64.50%` (`2.82×`)** | 15,908.19 | **5,657.86** | **`-64.43%` (`2.81×`)** |
| **`k15_H128_32K_trsav_svf1`**（Hero） | 45,142.78 | **19,764.33** | **`-56.22%` (`2.28×`)** | 45,148.30 | **19,793.45** | **`-56.16%` (`2.28×`)** |
| **`k18_H64_16K_flat_infh_svf0`**（Hero） | 11,466.21 | **8,733.37** | **`-23.83%` (`1.31×`)** | 11,545.12 | **9,026.28** | **`-21.82%` (`1.28×`)** |
| `k15_H64_32K_trsav_svf0`（对照基线） | 10,776.65 | **10,579.91** | **`-1.83%`**（`svf1` 仅 `+2.9%`） | 10,807.97 | **10,610.12** | **`-1.83%`**（`svf1` 仅 `+2.5%`） |
| `k15_H64_16K / H128_32K_svf0` | 5,612.1 / 19,663.8 | **5,472.4 / 19,212.2** | **`-2.49%` / `-2.30%`** | 5,604.0 / 19,665.8 | **5,483.5 / 19,235.6** | **`-2.15%` / `-2.19%`** |
| `k18_H64_16K_flat_infh_svf1`（防伪共享） | 14,638.19 | 14,792.49 | `+1.05%` | 14,778.70 | 14,943.60 | `+1.12%` |
| `k00_H64_16K / 32K`（MR 护栏） | 2,463.3 / 4,614.3 | 2,469.7 / 4,619.4 | `+0.26%` / `+0.11%` | 2,507.5 / 4,641.7 | 2,520.3 / 4,671.2 | `+0.51%` / `+0.64%` |
| `k00_H128_32K_dense / packed` | 9,118.4 / 8,790.1 | 9,131.9 / 8,796.6 | `+0.15%` / `+0.07%` | 9,165.6 / 9,093.7 | 9,271.8 / 9,170.8 | `+1.16%` / `+0.85%` |
| `k13_H64_16K / 32K_rec` & `k13_4node_chunked` | 2,643.2 / 4,922.3 / — | 2,649.1 / 4,924.3 / — | `+0.22%` / `+0.04%` / — | 2,696.2 / 4,969.2 / 5,956.8 | 2,754.7 / 4,980.5 / 5,974.4 | `+2.17%` / `+0.23%` / `+0.29%` |
| `k16 / k17 / k20_dir_raw_16K` | 2,634.1 / 2,777.8 / 2,884.4 | 2,620.6 / 2,811.1 / 2,867.6 | `-0.51%` / `+1.20%` / `-0.58%` | 2,865.5 / 3,018.5 / 3,122.7 | 2,904.3 / 3,089.8 / 3,155.9 | `+1.35%` / `+2.36%` / `+1.06%` |
| `k22_hier_16K` (CP4) / `k22_twowave_4node` (CP8) | 3,301.49 | 3,285.07 | `-0.50%` | 2,886.76 | 2,901.22 | `+0.50%` |

   - **`[B-5]` `.text` 64B 对齐单轮实硅评估**：在 4 个 `V2*Stage` 函数尝试 `__attribute__((aligned(64)))` 的单轮实硅 A/B 显示 `k17_dir_raw_16K`（`2,806 -> 2,838 us`）、`k15_H64_32K_svf1`（`10,926 -> 11,184 us`）与 `svf0`（`10,571 -> 10,803 us`）均退化；同时最终 CP4 对称 ABBA 中 `k17_dir_raw_16K` 仅 `+1.20%`（低于 `1.5%` 阈值），按门禁决策干净跳过。
2. **`[A-11]` 死代码裁剪、Chunked/2Wave 零拷贝与注释卫生**：
   - 在 `UDMA QP = 1` 不变量下将 `KCP_L1_OPT4_UDMA_MQP_BATCH` 关闭为 `0`，消除 5 处不可达代码路径，使全部 4/4 Release fatbin `.text` 净缩减 **`-338,356 B`（`-330.4 KiB`）**。
   - 将 `RunMultiRootStripedTree` 的 Step 3 零拷贝优化完整移植至 `RunMultiRoot2Wave` 与 `RunMultiRootChunked`（严格保留 D15 `inBypass = firstApply` 与 `else if (!hasLater)` `kScanPayloadFull` 不变量），同步清理 `v2_routing_policy.h` 过时 `768 MiB` 注释与 `scan_parallel_exchange.h` 死变量 `skipR0ToR2`。
3. **`[A-12]` 盲区清零精度与实卡 `mssanitizer` 覆盖**：
   - **多卡 / 长序列 FP64 精度**：CP8 4-Node `lw=2`（`mr_radix4` `K00`、`Chunked` `K13`、`2Wave r4/r2` `K22`、`svf1` `K15/K12/K18`）`7/7 PASS`（`out_max <= 0.000659, st_max <= 0.006343, h_max <= 0.007055, det = 0.0`）；CP4 Long-`T=4096` 8 路由（`K00/K13/K15 svf1/K12 svf1/K16/K18 svf0/K18 svf1/K22`）`8/8 PASS`（`out_rel <= 0.00470, st_rel <= 0.00371, h_rel <= 0.00377, det = 0.0`）。
   - **实卡 4-Tool `mssanitizer`**：`88/88 PASS`（`22` 用例 × `memcheck`/`racecheck`/`initcheck --initcheck-address-space=all`/`synccheck`，`0 ERROR`），首次覆盖静态数学键（`K01`/`K06`）、`K17`、`a93f29a5` BF16 gate/beta fatbin、GVA（`qkGroup > 1`）、非连续 strided 视图（`useInputStrides=1`）及 B2 `SwitchResetPrologue`；实卡 4-Rank 真实 SHMEM MTE `K00 <-> K15 svf1 <-> K15 svf0` 切换验证原生 `5/5 PASS`，全部 4 工具下 55/55 已完成 `FlashKdaCpFwd` 核实例均报告 **`No error detected`（`0 ERROR`）**。

### 2.5 Wave 76 SHMEM 1.7.0 50 组握手拆解、主机超时加固与诊断验收（纯 Host 变更，4/4 Fatbin 字节零变更）

1. **50 组 C 级 `LD_PRELOAD` + `SHMEM_LOG_LEVEL=DEBUG` 实硅握手拆解（双节点 Ascend 950DT，`P = 2/4/8/16`, `QP = 1/2/4`, `H = 16/64/128`）**：
   - **`MTE` / `SDMA` 零 UDMA 建链税**：完全绕过 `WaitHcommChannelReady`，在 `P = 2..16` 维持 **`33–130 ms` Cold / `27–55 ms` Warm**；对称堆大小控制实验（`H = 16/64/128`，`9 -> 72 MiB`，`8×`）曲线完全平坦（`aclshmem_malloc` `0.2–0.3 ms`）。
   - **稳态线性扩展律（`WaitHcommChannelReady`）**：全连接 `UDMA` / `MTE-UDMA` 中 `aclshmemx_init_attr` 占 `open_total` 的 `95.8%–99.8%`，稳态严格服从 `T_warm = 337.8 + 88.62 * C ms`（`C = (P - 1) * QP`，`R^2 = 0.9955`，`RMSE = 56.2 ms`；锚定归档 `CP32` 的 `QP = 1` 拟合为 `276.8 + 100.19 * (P - 1) ms`，`R^2 = 0.99982`，`RMSE = 14.6 ms`），干净 `CP64 QP=1`（`4,032 QPs`）基线为 `5.92–6.59 s` Warm / `8.66–9.19 s` Cold。
   - **冷启动 `HcommEndpointCreate` 与缺失 `/etc/hccl_rootinfo.json` DCMI 回退根因**：进程首次 `HcommEndpointCreate` 固定消耗 **`+1.31–1.35 s`**（`P = 16` 8 进程竞争尾延最高 `5.53 s`），暖态骤降 `~240×` 至 **`5.5 ms`**；缺失 `/etc/hccl_rootinfo.json` 触发 `topo_reader.cpp:199`（`topo_addr_info_get`）DCMI ioctl 回退，在多机并发启动时造成 **`+11.6–11.9 s`** 卡顿，叠加 `O(P^2)` 竞争引发 `24–38+ s` `CP64` 尖刺并击穿旧 `30 s` 超时。
2. **Wave 76 纯 Host 加固与契约闭环**：
   - 零设备核改动（`op_kernel/`、`op_host/` 零变更，4/4 `FlashKdaCpFwd_*.o` fatbin 与 Wave 75 100% 字节一致）；`shmem_session_common.cpp` 将 `kBootstrapSeconds` 提升至 **`120 s`**（锁死 `UDMA QP = 1` 与 `120,000 ms` 流排空超时）；`session_api.cpp` 对 UDMA/RoCE 传输或 `status -3`（`ACLSHMEM_SMEM_ERROR`）的 `InitializeShmem` 失败补充 `/etc/hccl_rootinfo.json` 与 `HcommEndpointCreate`/`errcode:11003` 排障指引；`session.py` 在 `world_size >= 64` 同时覆盖 `udma` 与 `mte-udma` 告警。

### 2.6 Wave 77 接口精简、死代码清理、非连续末维竞态根治与多机实硅验收

1. **Gate G1 全通过（`be8d92d`，Ascend 950DT，Release `-j64`，CANN `9.3.0.P257`，SHMEM `1.7.0`）**：
   - **CPU & C++ 契约**：CPU `unittest` **`236/236 PASS`**、`pytest` **`236/236 PASS`**、C++ Host 测试 **`4/4 PASS`**；新增 `tests/test_kcp_w77_api_and_bugs.py` 锁定 7 参会话 / 4 参批次 / `FlashKdaCpSessionConfig` / 上下文管理器、非 2 的幂节点工作区上界、训练+中间态 `2560 MiB` 自动预算对齐、`bool scale` 与 `mask` 格式一致校验、异步 H2D 池事件顺序与失败保活、7 个不可达内核头文件/分支裁剪以及 `LoadViewRows` 同步契约。
   - **4/4 Release Fatbin 门禁**：全部 4 份 fatbin 通过 **`0-Spill`**（`SP_5151_5951 = 0/0`、`SP_ST/LD = 0/0`）、**`MIX ELF = 0`**（`WEAK_KCPV2_SYMS = 0`、`CROSS_ROLE_CALLS = 0`、`AIV_AIC_INSNS = 0`）、`UNDEF = 0`、`AIC_AIV = 0`、`V2_FUNCS 160 == 160`、`V2_PREP_AIV 70 == 70`、`SYNC_MTE3_V = 0`、`WHOLE_OBJ_VLOOP = 0`、`V2_HOT_CALL = 0`、`vec_x30 = 0/0`，wheel 含 `arch35_v2` `10/10` 头文件、`72` 条本地 `#include` 零悬空。相对 Wave 76（`64472bf`），全部 `160` 个 Clean-Sheet V2.2 函数体保持 **100% 字节一致（`v2_diffs = 0`）**；V1 `LoadViewRows` 新增非连续末维 `PIPE_MTE2` `PaddingMode::Compact` 路径及回退栅栏后 `.text` 为 `36,088,908 B`（`+1,461,296 B`，零溢出）。

2. **Sil-1 实硅发现并根治预存 `LoadViewRows` `PIPE_S/PIPE_V` 硬件数据竞态（单机 CP4，Chassis 7 MTE）**：
   - **问题根因与修复**：`WindowForward::LoadViewRows`（`op_kernel/arch35/window_forward_vector.h`）在 `dimStride > 1` 时回退到 `PIPE_S` 标量读取循环，但所有调用点仅同步 `V_MTE2 / MTE2_V` 而不阻塞 `PIPE_S`，导致 `--cce-auto-sync=off` 下 `PIPE_S` 与 `PIPE_V` 并发读写同一 UB 槽并读入未失效标量缓存，在 `NTD` 末维步长 `2/3/5`（偏移 `1/2/3`）下于 Wave 76 / 77 初测中均复现非确定性（`det_out = 0.0366`）及状态误差 `0.6904`；同时 `examples/cp/check_kcp_shmem_batches.py` 仍沿用 V2 前的跨策略 `atol=0, rtol=0` 断言（`RECOMPUTE` 走 V2 与 `TRAIN_SAVED` 走 V1 存在 ~1 BF16 ULP `0.000977` 正常舍入差）。修复将 `dimStride > 1` 迁入纯 `PIPE_MTE2` `DataCopyPad<Elem, PaddingMode::Compact>`、在超大步长标量兜底前补齐 `PipeBarrier<PIPE_ALL>()` + `DataCacheCleanAndInvalid`，并在示例脚本中同时对 `RECOMPUTE` 与 `TRAIN_SAVED` 做全量 FP64 校验及紧跨策略 BF16/FP32 对齐。
   - **Sil-1a（默认 `BNSD H=17`，`hierarchical_scan` + `ptp_scan_em`）**：开启 `--check-h0 --check-training-caches --state-v-first --return-intermediate-states` 双模式 **100% PASS**（各 `32/32` 推理、`16/16` 双训练缓存策略、`4/4` 镜像校验；最大 FP64 误差 `out = 0.001020`, `state = 0.012188`, `h = 0.011947`）。
   - **Sil-1b（非连续末维 `NTD H=17`，`dimStride=2/3/5`，偏移 `1/2/3`，双模式）**：开启相同全量训练缓存与 `H0` 校验 **100% PASS**（各 `32/32` 推理、`16/16` 双训练缓存策略、`4/4` 镜像校验；最大 FP64 误差 `out = 0.001020`, `state = 0.012188`, `h = 0.011947`，与连续 `BNSD H=17` 精确一致）。
   - **Sil-1c（`NTD H=16` `dimStride=2/3/5` 独立复跑确定性与跨策略/布局诊断）**：`RECOMPUTE (K13)` `det_out = 0.00000000`（原 `0.036621`）、`det_state = 0.00000000`、`fp64_out = 0.000767`、`fp64_state = 0.011858`（原 `0.690422`）；`TRAIN_SAVED (K15)` `det_out = 0.00000000`（原 `0.034668`）、`det_state = 0.00000000`、`fp64_out = 0.000839`、`fp64_state = 0.008248`（原 `0.689995`），双策略间 `out_max_abs = 0.000977`、`state_max_abs = 0.009719`。诊断对照 `NTD H=16` 与连续 `BNSD H=16` 综合 `max_abs = 0.012652`（差异全部来自 `RECOMPUTE (K13)` 在 `dimStride>1` 走 V1、连续布局走 V2：`small.out = 0.000977`、`small.final_state = 0.012652`；`TRAIN_SAVED (K15)` 双布局均走 V1 且 rank 0 零差）。另注：在 `--heads 16` 随机流下，`tests/atk/flash_kda_cp_fwd/reference.py` 的 `check_saved_w` `from_cache` 项在连续 `BNSD` 与非连续 `NTD` 均以同一单元素（`1 / 133,120`，`0.002590` vs 限值 `0.002286`，同时通过 FP64 `expected` 校验）复现预存阈值边界，默认 `--heads 17` 在双布局下全部通过。

3. **Sil-2 至 Sil-4 多机专项与最终 wheel 回归（`engine="auto"`，Chassis 7 MTE，`GLOO_SOCKET_IFNAME=data0.172`）**：
   - 表内为各 rank 对 CPU FP64 的最大相对 L2 误差（按列取最大值，未请求 `h` 记为 `—`，误差阈值 `0.015`）；全部 `27/27` 组复跑确定性 **`det = 0.0`**。单机 CP4/CP8（18 组）与 Bug 2 实卡 Trace 均已在最终 `be8d92d` wheel 上复验通过；多机 CP16（2 节点 × 8 卡，6 组）与非 2 的幂 3 节点 CP24（3 节点 × 8 卡，3 组）在同系列 `4fc3e36` wheel 上验证通过（与 `be8d92d` 的 160 个 V2 函数体 100% 字节一致）。单机用同一会话依次执行 `MR -> NONE -> Flat -> MR`，GVA 使用 `Hq=16 / Hv=64`、切点 `137 / 165`、全局与本地种子及掩码交叉组合（含前序延续且本地无起点 rank）。

| 节点与场景 | 组数 | out_rel | st_rel | h_rel |
| --- | ---: | ---: | ---: | ---: |
| 单机 CP4 协议切换（`be8d92d`） | 4 | 0.004977 | 0.003817 | — |
| CP4 K18（`be8d92d`） | 1 | 0.003934 | 0.003816 | 0.003737 |
| CP4 GVA 非连续 BSND/NTD，`svf 0/1`（`be8d92d`） | 4 | 0.004017 | 0.003839 | 0.003761 |
| 单机 CP8 协议切换（`be8d92d`） | 4 | 0.005027 | 0.003836 | — |
| CP8 K18（`be8d92d`） | 1 | 0.003932 | 0.003838 | 0.003844 |
| CP8 GVA 非连续 BSND/NTD，`svf 0/1`（`be8d92d`） | 4 | 0.003964 | 0.003820 | 0.003575 |
| 双机 CP16 K00 `svf0` | 1 | 0.004152 | 0.002962 | — |
| CP16 K15 `svf0/1` | 2 | 0.003663 | 0.003042 | 0.003477 |
| CP16 K12 `svf1` | 1 | 0.003663 | 0.003042 | 0.003477 |
| CP16 K13 | 1 | 0.004152 | 0.002962 | — |
| CP16 Packed 强制 MR，Stage B `span=1` | 1 | 0.005175 | 0.003764 | — |
| 三机 CP24，`K=8`，MR K00 / Flat K16 | 2 | 0.004150 | 0.002982 | — |
| CP24 Packed MR，Stage B `span=2` | 1 | 0.004920 | 0.003836 | — |

   - **训练 + 中间态 `2560 MiB` 自动预算实卡 Trace（`be8d92d`，单机 CP8，`H=128`, `T_local=32768`, `disable_recompute=False`, `return_intermediate_states=True`）**：**`8/8` rank** 全部命中 `KCP_KERNEL_ID=15 encoded=15 protocol=7 math=0 save=3 cache=32 workers=32`，返回有限 `h`（`[1024, 128, 128, 128]`）与 `aqk`。

### 2.7 Wave 78 对外公开接口终态收口与实硅冒烟验收（纯 Python，4/4 Fatbin 字节零变更）

1. **Gate G1 全通过（`6dd74b6`，Release `-j64`，CANN `9.3.0.P257`，SHMEM `1.7.0`）**：
   - **公开契约收口**：`create_flash_kda_cp_session` 进一步收窄至 5 个生产参数（`cp_group, num_heads, control_group, max_cache_mb, strict_agree`），`engine` 与 9 项内部拓扑/调度旋钮（`_FlashKdaCpSessionConfig`）整体下沉至私有 `_create_flash_kda_cp_session` 且不再在 `fla_npu.cp` / `fla_npu.ops.ascendc` 公开导出 `FlashKdaCpSessionConfig`；`build_flash_kda_cp_context` 恢复 `partition_layout="contiguous"` 5 参兼容（传 `"zigzag"` 等非连续值抛 `NotImplementedError`）。
   - **CPU & C++ 契约**：CPU `unittest` **`236/236 PASS`**（`test_kcp_w77_api_and_bugs` `8/8 PASS`）、`pytest` **`236 passed`**、C++ Host 测试 **`4/4 PASS`**。
   - **Clean Wheel 与 4/4 Fatbin 逐字节等价**：完整重编 `.whl`（`flash_linear_attention_npu_a5-26.10.0+feat.w78.public.api.polish.dev6dd74b6-py3-none-manylinux_2_34_aarch64.whl`，`62,915,636 B`，SHA-256 `41f49bc1de17a28720b767be68e270ee0e182860945572a3e765086debfd472f`）内全部 **4/4 `FlashKdaCpFwd_*.o` Fatbin 与 Wave 77（`be8d92d`）100% SHA-256 逐字节一致**、`arch35_v2` `10/10` 完整入包、`72` 条本地 `#include` 零悬空；已安装 wheel 公开导出与 5 参签名检查全部通过。

2. **实硅冒烟验收（健康 Ascend 950DT 空闲卡，Chassis 7 MTE，`GLOO_SOCKET_IFNAME=data0.172`）**：
   - 采用已证 4/4 Fatbin 100% 逐字节一致的 Wave 77 基线 `.whl`（`2b8d7459...`）叠加 SHA-256 逐一核对一致的 `6dd74b6` 4 份纯 Python 源码（`cp/__init__.py`、`cp/session.py`、`cp/context.py`、`ops/ascendc/__init__.py`）在临时 `--rm` 容器内完成：
     - **`sil_smoke_public_bsnd`（CP2 公开 5 参 `BSND H=5`）**：`8/8` 推理 rank-epoch 对 FP64 PASS（`out_max_abs <= 0.000774`, `state_max_abs <= 0.010385`）+ `6/6` 双训练缓存策略（`RECOMPUTE K19` + `TRAIN_SAVED K21` + `H0` + `w/akk/k_hat/gk/beta_eff` 对 FP64）PASS；
     - **`sil_smoke_private_ntd`（CP2 私有 `_create_flash_kda_cp_session` + `_FlashKdaCpSessionConfig` 非连续 `NTD H=5`）**：`8/8` rank-epoch 对 FP64 PASS（`out_max_abs <= 0.000782`, `state_max_abs <= 0.010385`）；
     - **`sil_smoke_contract`（CP2 公开 5 参 `with` 生命周期与 `partition_layout` 契约）**：双 rank 均验证公开 `create_flash_kda_cp_session` 拒绝 `engine=`/`config=`（`TypeError`）、`with` 退出自动关闭会话、`partition_layout="contiguous"`（Dense `tokens_per_rank=64` 与 Packed `[0, 64, 128]`）真实前向通过 FP64（`out_max_abs <= 0.000722`, `state_max_abs <= 0.010129`）、`partition_layout="zigzag"` 抛 `NotImplementedError`。

### 2.8 Wave 79 V1 `WindowForward` FP32 递推状态保真、ATK 仓内合入与实硅回归验收

1. **根因与最小外科修复（`988caab` / `58146c6` / `b9bbe0b`）**：
   - 在万级商用 L1 实硅双标杆评估中定位并根治 V1 `WindowForward`（`op_kernel/arch35/window_forward.h`、`window_forward_vector.h`、`window_sync.h`、`gather_forward.h`）跨 chunk 递推状态仅以 BF16 `s_ub` 驻留导致的每 32-token 量化截断缺陷（与 Clean-Sheet V2.2 及 `KcpCachedForward` 已具备的 FP32 主状态存在跨路由精度偏差）。
   - 修复直接复用各 worker 既有 256 KiB L2 驻留暂存区 `WorkerScratchAddr(p, workspace, worker)` 存放 `[8, 64, 16]` FP32 NZ 主状态 `s_fp32_gm_`（每 lane 32 KiB、每 worker 64 KiB，**零额外 HBM workspace、零新增 UB 占用、零 Cube 与 `arch35_v2/` 改动**），在 `InitState` / `LoadInitState` / `vec_iter_half`（借用既有 1 KiB `state_export_ub_` 以独立事件槽 7 + 入口 `V_MTE2/MTE3_MTE2` 栅栏流式读写，并将 VEC 侧 `SyncCV::Init/Finalize` 的 `V_MTE2` 预置范围收窄至实际使用的 `0..3` 槽以保证 `V_MTE2(7)` 严格零初始化成对同步）与 `StoreFinalState` 保持全程 FP32 递推并同步刷新 BF16 `s_ub` 供 Cube 与 `h` 缓存使用。
   - 同步完成 Wave 77 R3 P2-1 死分支清理（删除 `gather_forward.h` 不可达 `#else`）、将 PR #7 全部 15 个 ATK 验证交付物适配 Wave 78 公开/私有接口并合入 `tests/atk/flash_kda_cp_fwd/`、清理文档中遗留的内网短名与 IPv4 痕迹并收紧 `tests/test_kcp_w74_hardening.py` 正则断言，以及将 KCP 作用域 52 个历史 CRLF/混行文件统一归一化为 LF 并在 `.gitattributes` 锁定。

2. **Gate G1 全通过（`b9bbe0b`，Ascend 950DT，Release `-j64`，CANN `9.3.0.P257`，SHMEM `1.7.0`）**：
   - **CPU & C++ 契约**：CPU `unittest` **`238/238 PASS`**、`pytest` **`238 passed`**（含新增 `tests/test_kcp_w79_window_fp32_state.py` 2 项源码与事件槽不变量测试）、C++ Host **`4/4 PASS`**。
   - **4/4 Release Fatbin & 公开 API 门禁**：新编 `.whl`（`flash_linear_attention_npu_a5-26.10.0+w79.fp32.unify.devb9bbe0b-py3-none-manylinux_2_34_aarch64.whl`，SHA-256 `d5a3d7db028ead0daa25aa9b963e2a806933e06131a60713f568e3a4fb6e983f`）全部 4/4 Fatbin 逐份通过 **`0-Spill`**（`SP_5151_5951 = 0/0`, `SP_ST/LD = 0/0`, `V2_HOT_CALL = 0`, `vec_x30 = 0/0`）、**`MIX ELF = 0`**、`UNDEF = 0`、`AIC_AIV = 0`、`V2_PREP_AIV = 70`、`SYNC_MTE3_V = 0`、`WHOLE_OBJ_VLOOP = 0`、`WARNINGS_IN_MODIFIED_FILES = 0`、`arch35_v2 10/10` 完整入包、`72` 条本地 `#include` 零悬空；4/4 Fatbin 中全部 `160` 个 Clean-Sheet V2.2 函数体积相对 Wave 78 为 **`0 B` 增量**（`max_v2_aic = 4137`, `max_v2_aiv = 11633` 完全不变，`.text = 36,648,096 B`、`+559,188 B`）；已安装 wheel 公开 5 参会话/批次签名与私有导出校验全部通过，`POST_BUILD_DIRTY = 0`。

3. **实硅回归与仓内 ATK 交付物验收（Ascend 950DT 空闲卡，MTE）**：
   - **FP32 状态精度根治取证（CP2，`58146c6` 全量复测 + `b9bbe0b` 重编包复验逐位一致）**：`K18 INFER_H` 典型退化样本 `POS_L1_01019` rank1 `final_state` `rel_l2` 由 `0.005788`（`RMSE_r = 37.769`）骤降至 **`0.000195`（`RMSE_r = 1.289`，误差缩减 29.7×）**，`POS_L1_05894` 降至 **`RMSE_r = 0.886 / 0.908`**（优于 CPU 标杆），Packed `normal_std025` `POS_L1_03990` `H0` 由 `RMSE_r = 1.68` 降至 **`1.272` PASS**；全量复测原 970 条 L1 单种子失败用例直接转绿 **`+354` 条**（CP2 `347/946` + CP4 `7/24`，其中 CP4 `INFER_H` `6/6` 100% 转绿、CP2 `INFER` 失败由 `159 -> 16`、CP2 `out` 失败仅余 `2` 条），叠加 73 条小尺寸随机分布用例 §5.5 32 种子 Bootstrap 复检再转绿 `+10` 条（累计 **`+364` 条**）。
   - **仓内 ATK 套件实卡验证（CP4，适配 Wave 78/79 接口）**：`verify_negative_rejection.py` **`23/23 PASS`**（零会话污染，`post_diff = 0.0, post_det = 0.0`）；`run_atk_kcp.sh --scope mss --trace-key 1` **`26/26 PASS`**（`worst max_re = 2.018, avg_re = 1.162, rms = 1.147, det = 0.0`），`FLA_NPU_KCP_TRACE_KEY=1` 实证 **`23/23` TilingKey `[0..22]` 全命中且 `KEY >= 23` 为 `0`**。
   - **训练缓存、非连续视图与性能确定性回归（CP2，`H=17`，`b9bbe0b` 终版包同步复验通过）**：`examples/cp/check_kcp_shmem_batches.py` 双模式（`hierarchical_scan` / `ptp_scan_em`）× 双布局（连续 `BNSD` / 非连续末维 `NTD`）开启 `--state-v-first --return-intermediate-states` 全部 **`32/32` rank-epoch PASS**（`out_max_abs <= 0.000756, state_max_abs <= 0.008511, h_max_abs <= 0.008869` 且 `BNSD/NTD` 逐位一致）；Packed `[0, 19, 97, 194]` 双策略（`RECOMPUTE` vs `TRAIN_SAVED`）在 `BNSD/NTD × svf 0/1` 上 `out/final_state/H0` 差异均为 `0.000000` 且 `det = 0.0`；`T=2048, H=16` 性能抽测 `V2_INFER (K00) = 0.323 ms/call`、`V1_WindowFwd_INFER_H (K18) = 0.923 ms/call`（`b9bbe0b` 复测 `det = 0.0`）。

## 3. 已知边界与外部依赖跟踪

- **SHMEM 1.7.0 `CP64` UDMA 建链与 `/etc/hccl_rootinfo.json`**：Wave 76 已将 `kBootstrapSeconds` 提升至 `120 s`（锁死 `QP = 1`）并覆盖 `udma`/`mte-udma` `RuntimeWarning`；生产容器需挂载/预置 `/etc/hccl_rootinfo.json` 以消除 `+11.6–11.9 s` DCMI 回退（单框全互联 SuperPoD 优先使用 `engine="mte"`），待上游 SHMEM 1.7.0 稀疏 peer UDMA 树落地后可将 `CP64` QP 数从 `4,032 -> 236` 进一步压缩建链耗时。
- **CANN 9.3 `mssanitizer` 多进程 SHMEM 运行时限制**：在多卡 `torchrun` + 真实 SHMEM 下，`FlashKdaCpFwd` 算子核本身在全部 4 工具中均为 `0 ERROR`，但 `memcheck` 会将 `libshmem.so` 自身绕过 `aclrtMalloc` 映射的对称堆初始化（`code in <unknown>`）误报为未登记地址写入，`initcheck` 在 PyTorch 辅助 `ReduceAll` 核上存在框架侧告警；因此完整 4 工具回归门禁采用 `sim_runner` 单卡隔离（`88/88`）叠加多卡真实 SHMEM 核级审计（`0 ERROR`）与原生压力测试。
