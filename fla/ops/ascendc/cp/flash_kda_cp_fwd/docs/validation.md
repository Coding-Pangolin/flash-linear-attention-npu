# FlashKdaCpFwd 验证记录

当前验证以 Ascend 950DT（`DAV_3510`、CANN `9.3.0.P257`、SHMEM `1.7.0`）单算子 `FLA_NPU_OPS=flash_kda_cp_fwd` Release wheel（Host ABI v6、23-Key `[0..22]`、Clean-Sheet V2.2 + MultiRoot）为基准。复跑命令见 [examples/cp](../../../../../../examples/cp/README.md)，CPU FP64 参考与用例覆盖见 [ATK 测试说明](../../../../../../tests/atk/flash_kda_cp_fwd/README.md)。

> **硬件排障与环境注解**：集群节点 `177.31.24.1`（NPU 0/1 Critical 退化硬件，曾在历史 CP32 归档日志中诱发单次 `173.0 ms` 尾延迟异常，健康节点同构复测为 `5.09–5.16 ms`）已从所有性能与精度基线中剔除。多网卡 950DT 节点使用 `torchrun` 运行时需显式设置 `GLOO_SOCKET_IFNAME=data0.172`，确保 `sess.close()` 在 `~2 s` 内退出。

## 1. 静态门禁、CPU 契约与二进制质量（Wave 73–74）

| 验证门禁 | 覆盖范围与关键指标 | 结果 |
| --- | --- | --- |
| CPU 单元与契约测试 | `python3 -m unittest discover -s tests -t tests -p 'test_kcp_*.py'`：覆盖 23-Key Host/Device 单源编译期锁、6,300+ 组 C++/Python `ResolveCacheBudget` 预算对照、V2-aware 内存估算暴力扫对齐、CP2/CP4/CP8..CP64 路由契约、ABI v6 / `PROTOCOL_WORDS=27` / `UDMA QP=1` / 唯一 env `FLA_NPU_KCP_TRACE_KEY`、C++ 同进程 `lastTransport` (`11003`) 拦截、线程安全 `close()`/`check_completion()`、`CMakeLists.txt`+`cmake/func.cmake` `arch35_v2/` 打包闭环、`build_op.sh` 23-Key 校验与文档卫生检查 | **100% PASS** |
| 4/4 Release Fatbin 二进制检查 | 全部 4 个 `(gate, beta)` dtype 组合（FP32/BF16）fatbin 经 `llvm-objdump` / `nm` 审计：`0-Spill`、`UNDEF = 0`、`AIC_AIV = 0`、`V2_FUNCS 160 == 160`、wheel OPP 源码 `arch35_v2/` `0` 悬空 `#include` | **4/4 PASS** |
| 4-Tool `mssanitizer` | `memcheck` / `racecheck` / `synccheck` / `initcheck` 覆盖代表性 V2 3-Zone / `V2Rank0Ring` / `V2Sum64Em` / `COMM_FALLBACK` 键 | **0 ERROR** |
| 23-Key ATK 精度矩阵 | `70/70` 实硅用例对照 CPU FP64 参考（覆盖 Keys `0..22`、4 种布局 `BSND/BNSD/TND/NTD`、KV/VK、`initial_state` 掩码、Packed 多段、GVA、两档训练缓存与独立 `h`） | **70/70 PASS** |
| L4 脏内存与确定性门禁 | `20/20` 实硅用例注入非零脏 workspace 连续复跑，最大比特漂移 `det == 0.0`、50 轮压力运行 `0.0 B` HBM 泄漏 | **20/20 PASS** |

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

### 2.3 Wave 74 主机策略、预算与运行时加固实硅验收（CP2 / CP4 / CP8 MTE）

1. **单机 CP4 / CP2 Dense 默认路由修复（`[A-3]`）**：
   - 移除 V2.2 之前遗留的 CP4 Stream 覆写后，默认单机 `CP4`（`multiroot=None`）保持 `MR`（`mode 6`），在 `H=64 T=16K/32K` 上消除 `+32.4%..+34.2%` 的 V1 发送端回退税（`3,324 -> 2,511 us`，`6,221 -> 4,636 us`）。
   - 默认 `CP2` 对 `V2Rank0Ring` 合格形状（`H in {28, 32, 64, 96, 128}` 非保存态静态数学）直走 `FastScan` 解锁 Rank 0 `V2Rank0Ring` + Rank 1 `V2Cache3Zone`，同时为 `H=16/48` 与 `TRAIN_SAVED`/`INFER_H` 保留 `Stream` 重叠优势。
2. **`TRAIN_SAVED (Key 15)` / `INFER_H (Key 12)` `2560 MiB` 自动预算与显式上限直通（`[A-4]`）**：
   - 自动模式对 `H=64 T=16K/32K` 与 `H=128 T=16K` 维持单批全宽，对 `H=128 T=32K` 落入 `bh=32 x 4`（`1,167 MiB` 工作区），消除 W73 的 `+3.33 GiB` HBM 膨胀与 `+7.79%` 延迟回退；显式 `max_cache_mb` 直接生效不再静默截断。
3. **同进程 `mte -> mte-udma` `errcode:11003` 防护与实卡示例验收（`[A-6]` / `[A-9]`）**：
   - 同进程切换 transport 在 `kcp_host_create()` 阶段快速返回清晰异常且不污染 ACL 上下文，随后在同一进程重建原 transport 会话与前向仍 100% 通过。
   - `examples/cp/check_kcp_shmem_batches.py` 默认 `hierarchical_scan` 实卡直接通过 FP64 对照。

## 3. 已知边界与外部依赖跟踪

- **SHMEM 1.7.0 `CP64` UDMA 建链**：全连接 `4,032 QPs` 超出 `30 s` bootstrap 超时（已加 `RuntimeWarning` 提示在全互联 SuperPoD 选用 `engine="mte"`），待上游 SHMEM 稀疏 peer API 落地后开放。
- **`Key 15` `state_v_first=True` 写回带宽**：当前未缓存 128B 跨步 MTE3 写回在 `H=64 T=32K` 存在约 `2.93×` 写回开销，已列入下一轮独立内核优化波次（Wave 75）。
