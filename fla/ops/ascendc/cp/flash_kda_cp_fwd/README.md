# FlashKdaCpFwd

## 功能

对连续 CP 切分的 KDA（Key-Driven Attention）序列计算本地前向。占有同一条序列的 rank 通过
SHMEM 1.7.0 交换全 FP32 仿射摘要 `[E | M]`，并按逻辑序计算本地真实初态 `H0` 完成单次核函数通算融合前向。

## 输入

每 rank 的 Q/K/V、gate、beta、可选 `A_log` / `dt_bias`、可选 `initial_state` / `has_initial_state`，以及由全局序列边界派生出的 `FlashKdaCpContext`。Q/K/V 为 BF16，gate 和 beta 可分别为 FP32 或 BF16。

## 输出

本地 token 顺序下的 BF16 attention 输出 `out`（4D 输入输出 `BSND`，3D 输入输出 `TND`），按请求写出的 FP32 `final_state`，以及可选前向缓存与逐 chunk 入口状态 `h`。各槽顺序与传空规则见 [接口文档](docs/api.md)。

## 属性

支持 `BSND`、`BNSD`、`TND` 和 `NTD`。默认 `BSND`、`scale = 1/sqrt(128)`；默认输入对齐 FLA v0.6.0 预处理语义（`use_gate_in_kernel=False`、`use_qk_l2norm_in_kernel=False`、`use_beta_sigmoid_in_kernel=False`），亦支持开启核内有界/Softplus gate、Q/K L2Norm 与 beta sigmoid 融合计算。

## 支持范围

仅支持 Ascend 950（`DAV_3510` / `arch35` + Clean-Sheet V2.2 `arch35_v2`），23-Key `[0..22]` 单一真理源模板分派、Host ABI v6 与统一 Log-Slot 通信窗口（默认 `hierarchical_scan` + `MultiRoot` 条带化前缀树，支持 `ptp_scan_em` 与 `intra_direct_relay`；无跨卡依赖批次自动走 `0=NONE`）。需使用 CANN 9.3.0 与 SHMEM 1.7.0。设备与大规模实测验收范围见 [验证记录](docs/validation.md)。

## 已知限制

- 当前只提供前向执行入口（含重计算与全保存两档训练缓存）。保存策略与协议资格见 [设计文档](docs/design.md)。
- Zigzag 切分与 NPU 图捕获暂未开放。
- 同一进程内不支持切换 SHMEM 传输引擎（`mte -> mte-udma` 等受 CANN `errcode:11003` 限制，Host ABI v6 会在调用 `aclshmemx_init_attr` 前快速拒绝并保持 ACL 上下文完好）。
- SHMEM 1.7.0 `UdmaTransportManager` 按 `O(P^2)` 建全连接 QP，CP>=64 请在全互联 SuperPoD 使用 `engine="mte"`。

## Shape 变量

| 变量 | 含义 |
| --- | --- |
| CP | 同组逻辑 rank 数（单机 CP2..CP8，超节点多机已验证至 CP64） |
| HV | 每 rank 输入持有的 value head 数（1..128，支持 GVA `HV % H_qk == 0`） |
| T_local | 本 rank 的 token 数 |
| S_local | 本 rank 的连续片段数 |
| K、V | head 宽度，当前均为 128 |
| BT | 每 chunk token 数，当前为 32 |

[接口](docs/api.md) · [设计](docs/design.md) · [验证记录](docs/validation.md) · [代码导读](docs/code-review.md) ·
[实卡示例](../../../../../examples/cp/README.md)
