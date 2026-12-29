# KCP SHMEM 实卡检查

使用安装后的 FLA-NPU wheel（Host ABI v6、23-Key OPP）及匹配的 CANN 9.3.0、SHMEM 1.7.0 运行。启动前将 `SHMEM_ROOT/lib` 加入 `LD_LIBRARY_PATH`，并确认所选设备均为空闲卡。多网卡 950DT 节点建议显式设置 `GLOO_SOCKET_IFNAME=data0.172`（替换为实际集群数据网卡名），确保 `sess.close()` 在 ~2 s 内干净回收。下面的 `0 1` 代表本机两张空闲卡。

```bash
GLOO_SOCKET_IFNAME=data0.172 torchrun --standalone --nproc-per-node=2 \
  examples/cp/check_kcp_shmem_batches.py 0 1 \
  --heads 5 --gather-layout BSND

GLOO_SOCKET_IFNAME=data0.172 torchrun --standalone --nproc-per-node=2 \
  examples/cp/check_kcp_shmem_batches.py 0 1 \
  --engine mte --exchange-mode ptp_scan_em \
  --heads 5 --gather-layout NTD

GLOO_SOCKET_IFNAME=data0.172 torchrun --standalone --nproc-per-node=2 \
  examples/cp/check_kcp_shmem_batches.py 0 1 \
  --heads 5 --gather-layout BSND --check-h0 --check-training-caches
```

默认采用 `exchange_mode="hierarchical_scan"`（ABI v6 Log-Slot 窗口，支持 `MultiRoot` 条带树、`intra_direct_relay` 与 `ptp_scan_em`）。最后一条在 A5 上核对两档训练前向缓存，CPU FP64 参考校验缓存重建的状态与梯度。

### 会话与批次

下例展示 7 个会话参数和 4 个批次参数。`with` 退出时自动关闭会话。
Dense 批次必须给出正整数长度，Packed 批次的 `cu_seqlens_cpu` 由调用方保证与设备边界一致。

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

### 与 FLA v0.6.0 对齐的默认输入

```python
# q/k 已按模型要求预处理，g 是逐 token 的对数衰减，beta 已生效。
fwd = flash_kda_cp(q, k, v, g, beta, cp_context=cp_context)

# 开启核内有界 raw gate、Q/K L2Norm 与 beta sigmoid 融合路径。
fwd_raw = flash_kda_cp(
    q_raw, k_raw, v, g_raw, beta_raw, cp_context=cp_context, A_log=A_log,
    safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
    use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
)
```

默认输入和独立 `h` 的双卡检查使用如下命令：

```bash
torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
  --heads 3 --forward-mode precomputed --pre-normalized-qk --pre-activated-beta \
  --state-v-first --return-intermediate-states
```

状态布局、独立 `h` 和五种 gate 模式检查使用同一个 runner，可在 `hierarchical_scan`（默认）与 `ptp_scan_em` 下分别复跑，按实际空闲卡替换 `0 1`：

```bash
for ex in hierarchical_scan ptp_scan_em; do
  for mode in bounded no-alpha softplus precomputed general-bounded; do
    torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
      --exchange-mode "$ex" --heads 3 --gather-layout BSND --forward-mode "$mode" \
      --state-v-first --return-intermediate-states
  done
done
```
