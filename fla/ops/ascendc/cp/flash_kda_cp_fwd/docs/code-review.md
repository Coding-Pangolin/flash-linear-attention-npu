# 前向代码导读

Wave 77/78 的 [接口示例](api.md) 展示了 5 参会话（`with` 上下文管理，内部传输与调度旋钮下沉至私有 `_create_flash_kda_cp_session` / `_FlashKdaCpSessionConfig`）和 5 参批次（保留 `partition_layout="contiguous"` 兼容）。审查时可用 `tests/test_kcp_w77_api_and_bugs.py`
核对 5 参会话、5 参批次、保存策略与异步池生命周期。设备端只保留 L1 summary
路径，移除了未编译的旧头文件及多 QP 分支，保留 Stage B 折叠和 MTE 广播。

1. **Python CP 包**（[torch_custom/fla_npu/fla_npu/cp](../../../../../../torch_custom/fla_npu/fla_npu/cp)）：
   - `session.py` 管理 wheel 内的原生 Host ABI v6 SHMEM 会话、27-word 协议协商、`MultiRoot` / `FastScan` / `Stream` 路由、V2-aware 内存估算（`estimate_flash_kda_cp_memory_bytes`）以及线程安全的提交与关闭生命周期。
   - `context.py` 计算每批连续/Packed CP 切分、`local_cu_seqlens` 异步 H2D 池与批次通信策略。
   - `kda.py` 暴露模型调用入口 `flash_kda_cp`、输入校验、初态准备与两档训练前向缓存选项。
2. **Host C ABI 与 Stable 适配层**：
   - [session_api.h](../../../../../../torch_custom/fla_npu/csrc/include/kcp_shmem/session_api.h) 与 [session_api.cpp](../../../../../../torch_custom/fla_npu/csrc/kcp_shmem/session_api.cpp) 拥有 Host ABI v6 共享窗口、epoch、同进程 `lastTransport`（`errcode:11003`）防护与排空销毁状态机；[shmem_session_common.cpp](../../../../../../torch_custom/fla_npu/csrc/kcp_shmem/shmem_session_common.cpp) 锁死 `UDMA QP=1` 与 `120 s` 流排空超时。
   - [stable_flash_kda_cp_fwd.cpp](../../../../../../torch_custom/fla_npu/csrc/src/stable_flash_kda_cp_fwd.cpp) 持有本次提交，零堆分配转发至两段式 [ACLNN](../op_host/op_api/aclnn_flash_kda_cp_fwd.h)。
3. **Host Tiling 与单源路由策略**：
   - [cache_budget.h](../op_host/cache_budget.h) 统一定义 `kAutoCacheMb = kFullMrMb = 5120 MiB`、`kSavedMrAutoMb = 2560 MiB`、显式上限直通以及 Clean-Sheet V2.2 3-Zone / `V2Rank0Ring` 工作区字节公式。
   - [v2_routing_policy.h](../op_kernel/v2_routing_policy.h) 为 Host/Device 共享的 23-Key `[0..22]` V2 单一真理源（编译期 `static_assert(CheckAllV2KeyParity())` 锁定）。
   - [flash_kda_cp_fwd_tiling.cpp](../op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp) 解码 `WirePlan` 并校验协议、缓存宽度与 V2 标志位（唯一环境变量 `FLA_NPU_KCP_TRACE_KEY`）。
4. **设备入口、切窗与通信编排**：
   - [flash_kda_cp_fwd.cpp](../op_kernel/flash_kda_cp_fwd.cpp) 仅面向 `arch35`（`DAV_3510`）派发 23-Key 模板核；跨协议切换由 [switch_reset_prologue.h](../op_kernel/switch_reset_prologue.h) 在设备流内执行 `noinline` Dissemination Barrier + 本地控制面重置。
   - [forward_schedule.h](../op_kernel/forward_schedule.h)、[forward_exchange.h](../op_kernel/forward_exchange.h) 与 [slot_transport.h](../op_kernel/slot_transport.h) 实现 Log-Slot 窗口传输（MTE 零拷贝直发 / 广播与 UDMA 单 QP 推送）；[forward_window.h](../../../common/kcp_shmem/forward_window.h) 同时服务 Host 与设备。
   - [multiroot_striped_tree.h](../op_kernel/arch35/multiroot_striped_tree.h) 实现 `MultiRoot` 三阶段（Stage A 机内 -> Stage B 跨机 Radix-2/Radix-4 + Stage B 折叠 + 可选双框桥接与跨度裁剪 -> Stage C 机内应用）；[scan_parallel_exchange.h](../op_kernel/arch35/scan_parallel_exchange.h) 实现 `FastScan` / `Stream` / `Hier`。
5. **计算引擎（Clean-Sheet V2.2 与 V1 兼容栈）**：
   - [arch35_v2/](../op_kernel/arch35_v2/) 实现 V2.2 3-Zone 缓存（`cache_3zone_v2.h`）、模块化 `V2PrepTile`（`prep_tile_v2.h`、`prep_v2_{layout,cube,vec_p0,vec_p2}.h`）、`V2Sum128Em`（`sum128_em_v2.h`）、`V2FwdTile`（`fwd_tile_v2.h`）、`V2Rank0Ring`、`V2Sum64Em`（`sum64_em_v2.h`，用于 Keys `12, 15, 18, 21`）以及 `static __aicore__ __attribute__((noinline))` COMDAT 隔离桥接 [v2_compute_bridge.h](../op_kernel/arch35_v2/v2_compute_bridge.h)。
   - [arch35/](../op_kernel/arch35/) 保留 `WindowForward`、`KcpCache32` / `KcpSummary32`、`KcpBlockSummary128` 与 `KcpCachedForward` 供 Packed 多段、相对衰减与保存态路径使用。
