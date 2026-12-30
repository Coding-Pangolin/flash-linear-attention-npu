// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Implement Init for set/wait flag mechanism in Cube
// Implement Cube-side set/wait_intra_block with the "pseudo-set method"

#include "kernel_operator.h"  // SetFlag/WaitFlag/CrossCoreSetFlag/CrossCoreWaitFlag(AscendC 基础 API)

#ifdef __DAV_C310_VEC__

#include "kernel_operator.h"
#include "kernel_tensor.h"
#include "vk_transpose.h"

namespace KcpShmem::Arch35 {

using namespace AscendC;
using namespace MicroAPI;

constexpr static AscendC::MicroAPI::CastTrait castTraitZero = {
	AscendC::MicroAPI::RegLayout::ZERO,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitOne = {
	AscendC::MicroAPI::RegLayout::ONE,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitTwo = {
	AscendC::MicroAPI::RegLayout::TWO,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitThree = {
	AscendC::MicroAPI::RegLayout::THREE,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitRintZero = {
	AscendC::MicroAPI::RegLayout::ZERO,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitRintOne = {
	AscendC::MicroAPI::RegLayout::ONE,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitRintTwo = {
	AscendC::MicroAPI::RegLayout::TWO,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitRintThree = {
	AscendC::MicroAPI::RegLayout::THREE,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait bf2fZero = {
	AscendC::MicroAPI::RegLayout::ZERO,
		AscendC::MicroAPI::SatMode::UNKNOWN,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait bf2fOne = {
	AscendC::MicroAPI::RegLayout::ONE,
		AscendC::MicroAPI::SatMode::UNKNOWN,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait f2bfZero = {
	AscendC::MicroAPI::RegLayout::ZERO,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait f2bfOne = {
	AscendC::MicroAPI::RegLayout::ONE,
		AscendC::MicroAPI::SatMode::SAT,
		AscendC::MicroAPI::MaskMergeMode::ZEROING,
		AscendC::RoundMode::CAST_RINT,
};

// UB/L1 整片句柄(无 TPipe 的轻量裸地址包装)
// LocalTensor(TPosition, addr, size) 官方裸地址构造,地址表数值不变
// 本 kernel 的 UB/L1 窗口字节数(LocalTensor 长度上限,非硬件总量)
constexpr uint32_t ub_window_bytes = 192 * 1024;

__aicore__ inline AscendC::LocalTensor<uint8_t> Ub(uint32_t byteOff)
{
	return AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, byteOff, ub_window_bytes);
}

__aicore__ inline AscendC::LocalTensor<uint8_t> L1b(uint32_t byteOff)
{
	return AscendC::LocalTensor<uint8_t>(AscendC::TPosition::A1, byteOff, l1_window_bytes);
}

// KDA 形状常量(与 aic 侧一致;数值相同的轴按语义分开命名)
constexpr uint32_t tokens_per_prepare_pair = 2 * chunk_size;  // 两个 V 各备一个 chunk:同 AIV 相邻两次准备的行距
// vec_prepare_g3 变换/归一化的布局常量(数值巧合的轴不共用名字):
constexpr uint32_t half_channels = key_dim / 2;      // Cast 偶/奇通道拆分的半宽(数值上恰为 fp32 寄存器 64 lane)
constexpr uint32_t row_pair = 2;                // 行对:变换/修正类循环每次迭代处理的一对相邻行
constexpr uint32_t fp32_lanes = 64;                // 一个 fp32 向量寄存器的 lane 数(= 4 行 x 16 列分形表)
constexpr uint32_t tmp_slot_elems = fp32_lanes;    // tmp_ub 内暂存数组(q_sq/k_sq/gamma1/gamma2)的间隔:一个 fp32 寄存器宽
constexpr uint32_t block_elems_16b = 16;           // 一个 32B 数据块容纳的 16 位元素数(DATA_BLOCK_COPY 的地址粒度)
constexpr uint32_t bits_per_16b_elem = 16;         // 16 位元素的位宽(bf16 位技巧:零扩展后左移成 fp32 位模式)
constexpr uint32_t block_bytes = 32;               // DataCopy 的块粒度字节数
constexpr uint32_t block_words32 = block_bytes / 4;  // 一个 32B 块的 uint32 字数(PACK_B32 跨步粒度)
// state IO(s_ub NZ 分形):
constexpr uint32_t state_half_elems = state_k_half * value_dim;  // 本 AIV 半幅 state 的 fp32 元素数
constexpr uint32_t fv_block_bytes = state_k_half * fractal_len * 2;  // 一个 fv 分形块字节数(64k x 16v x 2B;2 = 16 位元素字节)
constexpr uint32_t state_fill_unroll = 4;          // InitState 清零每次迭代写的行数

// UB/L1 槽位表(addrUB/addrL1)的地址单位:表项值 x 单位 = 字节偏移

// T 使用 bf16,g/beta 可为 bf16 或 fp32,内部状态与计算视图跟随对应类型。
// g/beta 可为 bf16 或 fp32,由 gate_flags 选择原生视图;内部 s_ub/masked_qk 等跟随 T,
// a_log/dt_bias/state GM 恒为 fp32,不随 T 变。

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <typename U>
	__aicore__ inline uint32_t WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::KdaAddrV(U *p)
	{
		return static_cast<uint32_t>(reinterpret_cast<uint64_t>(p));
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::InitState(__ubuf__ void *s_ub)
	{
		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
			RegTensor<uint16_t> vreg;
			Duplicate(vreg, (uint16_t)0);
			for(uint16_t i = 0; i < (uint16_t)state_k_half; i += state_fill_unroll) {
				DataCopy((__ubuf__ uint16_t *)s_ub + (i + 0)*value_dim, vreg, preg_all);
				DataCopy((__ubuf__ uint16_t *)s_ub + (i + 1)*value_dim, vreg, preg_all);
				DataCopy((__ubuf__ uint16_t *)s_ub + (i + 2)*value_dim, vreg, preg_all);
				DataCopy((__ubuf__ uint16_t *)s_ub + (i + 3)*value_dim, vreg, preg_all);
			}
		}
		if (has_fp32_state_) {
			AscendC::LocalTensor<float> zero1k(AscendC::TPosition::VECCALC, state_export_ub_, fractal_elems);
			AscendC::Duplicate(zero1k, 0.0f, fractal_elems);
			AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(7);
			AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(7);
			for (uint32_t blk = 0U; blk < state_half_elems; blk += fractal_elems) {
				AscendC::DataCopy(s_fp32_gm_[blk], zero1k, fractal_elems);
			}
			AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(7);
			AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(7);
			AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
			AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::LoadStateNdScatter(__ubuf__ void *s_ub, __ubuf__ void *stage_f32)
	{
		__VEC_SCOPE__{
			MaskReg preg_f32 = CreateMask<uint16_t, MaskPattern::ALL>();
			MaskReg preg_bf16 = CreateMask<uint16_t, MaskPattern::ALL>();
			for(uint16_t r = 0; r < (uint16_t)state_k_half; r ++) {
				RegTensor<float> vreg_f0, vreg_f1;
				RegTensor<T> vreg_b;
				DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_f0, vreg_f1, (__ubuf__ float *)stage_f32 + r*value_dim);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_f0, vreg_f0, preg_f32);
				Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_f1, vreg_f1, preg_f32);
				Or((RegTensor<uint16_t> &)vreg_b, (RegTensor<uint16_t> &)vreg_f0, (RegTensor<uint16_t> &)vreg_f1, preg_bf16);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
					(__ubuf__ T *)s_ub + r * fractal_len, vreg_b, fv_block_bytes / block_bytes, preg_bf16);
			}
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::StoreStateGatherCast(__ubuf__ void *stage_f32, __ubuf__ void *s_ub)
	{
		__VEC_SCOPE__{
			MaskReg preg_f32 = CreateMask<uint16_t, MaskPattern::ALL>();
			MaskReg preg_bf16 = CreateMask<uint16_t, MaskPattern::ALL>();
			for(uint16_t r = 0; r < (uint16_t)state_k_half; r ++) {
				RegTensor<T> vreg_b;
				RegTensor<float> vreg_f0, vreg_f1;
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
					vreg_b, (__ubuf__ T *)s_ub + r * fractal_len, fv_block_bytes / block_bytes, preg_bf16);
				Cast<float, T, bf2fZero>(vreg_f0, vreg_b, preg_f32);
				Cast<float, T, bf2fOne >(vreg_f1, vreg_b, preg_f32);
				DataCopy<float, StoreDist::DIST_INTLV_B32>((__ubuf__ float *)stage_f32 + r*value_dim, vreg_f0, vreg_f1, preg_f32);
			}
		}
	}


template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <typename State, bool Nz>
__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::StoreVFirstHalf(
    const AscendC::GlobalTensor<State>& output, const AscendC::LocalTensor<State>& state, bool useFullScratch)
{
    static_assert(state_k_half == 64U && value_dim == 128U && key_dim == 128U,
                  "StoreVFirstHalf expects 64x128 half-state layout");
    if constexpr (sizeof(State) == 4U && !Nz) {
        constexpr uint16_t kFp32Blocks = static_cast<uint16_t>(state_k_half * sizeof(float) / block_bytes);
        if (useFullScratch) {
            // Borrow dead [16, 48) KiB scratch (disjoint from s_ub [118, 134) and stage g_ub[0] [200.25, 232.25)).
            AscendC::LocalTensor<float> trans(AscendC::TPosition::VECCALC, 16U * 1024U, state_half_elems);
            // Drain any in-flight PIPE_MTE3 reads from [16, 48) KiB (e.g. out2_ub_auto_unroll_id_1 at 24.5 KiB).
            AscendC::PipeBarrier<PIPE_ALL>();
            TransposeHalfStateNdFp32(reinterpret_cast<__ubuf__ float*>(trans.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr()));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            const AscendC::DataCopyParams copy{static_cast<uint16_t>(value_dim), kFp32Blocks, 0U, kFp32Blocks};
            AscendC::DataCopy(output, trans, copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            return;
        }
        // Safe 1 KiB strip fallback when firstPairReady keeps low UB live (4 FP32 rows = 1 KiB).
        AscendC::LocalTensor<float> strip(AscendC::TPosition::VECCALC, state_export_ub_, 4U * state_k_half);
        const AscendC::DataCopyParams stripCopy{4U, kFp32Blocks, 0U, kFp32Blocks};
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t v0 = 0U; v0 < value_dim; v0 += 4U) {
            TransposeHalfStateNdFp32Rows4(reinterpret_cast<__ubuf__ float*>(strip.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr()), v0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(output[v0 * key_dim], strip, stripCopy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }
        return;
    } else if constexpr (sizeof(State) == 2U && Nz) {
        // Active pipeline export: 16 vectorized 8-row strips using the existing 1 KiB state_export_ub_.
        constexpr uint16_t kBf16Blocks = static_cast<uint16_t>(state_k_half * sizeof(State) / block_bytes);
        AscendC::LocalTensor<State> strip(AscendC::TPosition::VECCALC, state_export_ub_, 8U * state_k_half);
        const AscendC::DataCopyParams stripCopy{8U, kBf16Blocks, 0U, kBf16Blocks};
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t v0 = 0U; v0 < value_dim; v0 += 8U) {
            TransposeHalfStateNz16Bf16Rows8(reinterpret_cast<__ubuf__ uint16_t*>(strip.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ uint16_t*>(state.GetPhyAddr()), v0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(output[v0 * key_dim], strip, stripCopy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }
        return;
    } else {
        constexpr uint32_t columns = block_bytes / sizeof(State);
        auto row = Ub(state_export_ub_).template ReinterpretCast<State>();
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t value = 0; value < value_dim; ++value) {
            for (uint32_t key = 0; key < state_k_half; ++key) {
                const uint32_t index = Nz
                    ? (value / columns * state_k_half + key) * columns + value % columns
                    : key * value_dim + value;
                row.SetValue(key, state.GetValue(index));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(output[value * key_dim], row, state_k_half);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::StoreInitState(
		const AscendC::LocalTensor<float>& stage, GM_ADDR savedH0, bool useFullScratch)
	{
		AscendC::GlobalTensor<float> saved;
		saved.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(savedH0) +
			subid * (state_v_first_ ? state_k_half : state_half_elems));
		if (state_v_first_) {
			StoreVFirstHalf(saved, stage, useFullScratch);
			return;
		}
		AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
		AscendC::DataCopy(saved, stage, state_half_elems);
		AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
		AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::LoadInitState(__ubuf__ void *s_ub, GM_ADDR savedH0, bool useFullScratch)
	{
		// 初始状态的 FP32 ND 暂存区,借用从 g_ub[0] 开始的连续 32KiB 输入区
		// (指针别名,不分配新 UB;范围可覆盖多个输入 buffer,借用期靠下方
		// V_MTE2(0/1) 预支/归还挡住 prologue 装数)。
		__ubuf__ void *istate_ub = g_ub[0];
		AscendC::LocalTensor<float> stage(AscendC::TPosition::VECCALC, KdaAddrV(istate_ub), state_half_elems);
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
		if (has_istate == kInputVk) {
			// A caller seed always precedes pair 0. Drain out2_ub before
			// borrowing [16,48) KiB, then release it before H0 export.
			static_assert(state_half_elems == 8192U && state_k_half == 64U);
			AscendC::LocalTensor<float> vk(AscendC::TPosition::VECCALC, 16U * 1024U, state_half_elems);
			constexpr uint16_t blocks = state_k_half * sizeof(float) / block_bytes;
			const AscendC::DataCopyParams load{value_dim, blocks, blocks, 0U};
			AscendC::PipeBarrier<PIPE_ALL>();
			AscendC::DataCopy(vk, istate_gm[0], load);
			AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
			AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
			LoadVkHalfStateNdFp32(reinterpret_cast<__ubuf__ float*>(stage.GetPhyAddr()),
			                      reinterpret_cast<__ubuf__ float*>(vk.GetPhyAddr()));
			AscendC::PipeBarrier<PIPE_ALL>();
		} else {
			AscendC::DataCopy(stage, istate_gm[0], state_half_elems);
			AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
			AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
		}
		LoadStateNdScatter(s_ub, (__ubuf__ void *)stage.GetPhyAddr());
		if (has_fp32_state_) {
			// Preserve full FP32 initial state in [8, 64, 16] NZ L2 scratch (0 extra UB).
			constexpr uint16_t kNzBlocks = static_cast<uint16_t>(fractal_len * sizeof(float) / block_bytes);
			constexpr uint16_t kNdGap = static_cast<uint16_t>((value_dim - fractal_len) * sizeof(float) / block_bytes);
			const AscendC::DataCopyParams ndToNz{static_cast<uint16_t>(state_k_half), kNzBlocks, kNdGap, 0U};
			AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(7);
			AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(7);
			for (uint32_t st = 0U; st < value_dim / fractal_len; ++st) {
				AscendC::DataCopy(s_fp32_gm_[st * state_k_half * fractal_len], stage[st * fractal_len], ndToNz);
			}
			AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(7);
			AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(7);
			AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
			AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
		}
		if (savedH0 != nullptr) {
			StoreInitState(stage, savedH0, useFullScratch);
		}
		AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
		AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::FixTailBetaF32(__ubuf__ void *beta_ub, float valid_cnt)
	{
		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
			RegTensor<float> vreg_col, vreg_rv, vreg_beta, vreg_zero;
			MaskReg preg_keep;
			Arange(vreg_col, 0.0f);
			Duplicate(vreg_rv, valid_cnt, preg_all);
			Duplicate(vreg_zero, (float)0.0, preg_all);
			DataCopy(vreg_beta, (__ubuf__ float *)beta_ub);
			Compare<float, CMPMODE::LT>(preg_keep, vreg_col, vreg_rv, preg_all);
			Select(vreg_beta, vreg_beta, vreg_zero, preg_keep);
			DataCopy((__ubuf__ float *)beta_ub, vreg_beta, preg_all);
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::StoreFinalState(__ubuf__ void *s_ub, GM_ADDR outgoing, bool compactOutgoing)
	{
		AscendC::LocalTensor<float> stage(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[0]), state_half_elems);
		if (has_fp32_state_) {
			constexpr uint16_t kNzBlocks = static_cast<uint16_t>(fractal_len * sizeof(float) / block_bytes);
			constexpr uint16_t kNdGap = static_cast<uint16_t>((value_dim - fractal_len) * sizeof(float) / block_bytes);
			const AscendC::DataCopyParams nzToNd{static_cast<uint16_t>(state_k_half), kNzBlocks, 0U, kNdGap};
			AscendC::PipeBarrier<PIPE_ALL>();
			for (uint32_t st = 0U; st < value_dim / fractal_len; ++st) {
				AscendC::DataCopy(stage[st * fractal_len], s_fp32_gm_[st * state_k_half * fractal_len], nzToNd);
			}
			AscendC::PipeBarrier<PIPE_ALL>();
		} else {
			StoreStateGatherCast((__ubuf__ void *)stage.GetPhyAddr(), s_ub);
			AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
			AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
		}
		if (out_fstate) {
			if (state_v_first_) {
				StoreVFirstHalf(fstate_gm, stage, true);
			} else {
				AscendC::DataCopy(fstate_gm[0], stage, state_half_elems);
			}
		}
		if (outgoing != nullptr && compactOutgoing) {
			AscendC::GlobalTensor<float> state;
			state.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outgoing) + subid * state_half_elems);
			state.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
			AscendC::DataCopy(state, stage, state_half_elems);
		} else if (outgoing != nullptr) {
			constexpr uint32_t rowBlocks = value_dim * sizeof(float) / 32;
			AscendC::GlobalTensor<float> summary;
			summary.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outgoing)
				+ subid * state_k_half * 2 * value_dim);
			summary.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
			const AscendC::DataCopyParams scatter{state_k_half, rowBlocks, 0, rowBlocks};
			AscendC::DataCopy(summary, stage, scatter);
			AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
			AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
			AscendC::Duplicate(stage, 0.0f, state_half_elems);
			AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
			AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
			AscendC::DataCopy(summary[value_dim], stage, scatter);
		}
		// 多任务执行时必须自排干:stage 借用 g_ub[0],MTE3 读未完成时下一任务
		// 的 MTE2 装载会冲掉它(单任务靠 kernel 退出隐式排干,多任务无此保障)
		AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
		AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint64_t m, uint64_t n, uint64_t element_size>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_gm_single(const AscendC::GlobalTensor<typename AscendC::Std::conditional<element_size == 4, float, T>::type> &mem,
		__ubuf__ void * ub)
	{
		using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
		AscendC::LocalTensor<EleT> src(AscendC::TPosition::VECCALC, KdaAddrV(ub), m * n);
		AscendC::DataCopy(mem, src, m * n);   // 原 copy_ubuf_to_gm_align_v2 单 burst 连续
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint64_t m, uint64_t n, uint64_t element_size>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::gm_ub_single(__ubuf__ void * ub,
		const AscendC::GlobalTensor<typename AscendC::Std::conditional<element_size == 4, float, T>::type> &mem)
	{
		using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
		AscendC::LocalTensor<EleT> dst(AscendC::TPosition::VECCALC, KdaAddrV(ub), m * n);
		AscendC::DataCopy(dst, mem, m * n);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<bool CacheOnly, bool Summary>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::Init(uint64_t N_, uint64_t scale_, uint64_t gate_scale_, GM_ADDR a_gm_, GM_ADDR g_gm_, GM_ADDR q_gm_,
		GM_ADDR k_gm_, GM_ADDR v_gm_, GM_ADDR b_gm_, GM_ADDR dt_gm_, GM_ADDR tmp_gm_, GM_ADDR o_gm_,
		GM_ADDR istate_gm_, GM_ADDR fstate_gm_,
		uint64_t has_istate_, uint64_t out_fstate_, uint64_t seq_len_,
		uint64_t qk_group_,
		uint64_t task_count_, uint64_t hv_real_, uint64_t block_num_,
		uint64_t is_varlen_, uint64_t cu_base_, uint64_t epsilon_bits_,
		uint64_t gate_flags_)
	{
		coreid = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
		subid = AscendC::GetSubBlockIdx() & 1;
		// GVA(issue #829):一核一 value head,q/k 头按组映射 qk_head = head / (HV/H);
		// qk_group_=1 时退化为 H==HV 原契约。batch 拍平后 fh/qk_group 恰为
		// batch*H + qk 头(HV = H*qk_group 整除),见 BindTask。
		qk_group = (uint32_t)qk_group_;
		task_count = task_count_;
		hv_real = hv_real_;
		block_num = block_num_;
		is_varlen = is_varlen_;
		cu_base = cu_base_;
		nheads_qk = hv_real_ / qk_group_;   // varlen 下 q/k 的行距头数(H);dense 不用

		group_count = N_;
		// 头间 GM 步长用真实 T(尾块时 < group_count*tokens_per_group);legacy 入口不传 seq_len 则无尾块
		seq_len = seq_len_ ? seq_len_ : (uint64_t)N_*tokens_per_group;
		total_tokens = seq_len;   // varlen 下 BindTask 逐任务改写 seq_len,此行距保持不变
		has_tail_ = (seq_len % tokens_per_group != 0) ? 1 : 0;
		union { uint32_t bits; float value; } scaleBits{static_cast<uint32_t>(static_cast<uint16_t>(scale_)) << 16};
		queryScale = scaleBits.value;
		gate_scale = *((float *)(&gate_scale_));
		epsilon = *((float *)(&epsilon_bits_));
		gate_flags = gate_flags_;
		// 只存基址;按任务的视图偏移全在 BindTask(Process 每个任务开头调用)
		a_base = (uint64_t)a_gm_; g_base = (uint64_t)g_gm_; q_base = (uint64_t)q_gm_; k_base = (uint64_t)k_gm_;
		v_base = (uint64_t)v_gm_; b_base = (uint64_t)b_gm_; dt_base = (uint64_t)dt_gm_;
		tmp_base = (uint64_t)tmp_gm_; o_base = (uint64_t)o_gm_;
		istate_base = (uint64_t)istate_gm_; fstate_base = (uint64_t)fstate_gm_;
		if (Gate() != GateKind::DirectLog) {
			a_gm.SetGlobalBuffer((__gm__ float *)a_gm_);
		}
		has_istate = (uint32_t)has_istate_;
		out_fstate = (uint32_t)out_fstate_;

		using Layout = WindowUbLayout<CacheOnly, chunk_size, key_dim, value_dim, sizeof(T)>;
		static_assert(Layout::tableOffset + fractal_elems * sizeof(float) <= Layout::tmpBytes);
		q_ub[0] = (__ubuf__ void *)Ub(Layout::q).GetPhyAddr();
		q_ub[1] = (__ubuf__ void *)Ub(Layout::q + Layout::qkgBytes).GetPhyAddr();
		g_ub[0] = (__ubuf__ void *)Ub(Layout::g0).GetPhyAddr();
		g_ub[1] = (__ubuf__ void *)Ub(Layout::g1).GetPhyAddr();
		k_ub[0] = (__ubuf__ void *)Ub(Layout::k).GetPhyAddr();
		k_ub[1] = (__ubuf__ void *)Ub(Layout::k + Layout::qkgBytes).GetPhyAddr();
		v_ub[0] = (__ubuf__ void *)Ub(Layout::v).GetPhyAddr();
		v_ub[1] = (__ubuf__ void *)Ub(Layout::v + Layout::vBytes).GetPhyAddr();
		b_ub[0] = (__ubuf__ void *)Ub(Layout::beta).GetPhyAddr();
		b_ub[1] = (__ubuf__ void *)Ub(Layout::beta + Layout::betaBytes).GetPhyAddr();
		b_ub[2] = (__ubuf__ void *)Ub(Layout::beta + 2 * Layout::betaBytes).GetPhyAddr();
		b_ub[3] = (__ubuf__ void *)Ub(Layout::beta + 3 * Layout::betaBytes).GetPhyAddr();
		dt_ub = (__ubuf__ void *)Ub(Layout::dt).GetPhyAddr();
		tmp_ub[0] = (__ubuf__ void *)Ub(Layout::tmp).GetPhyAddr();
		tmp_ub[1] = (__ubuf__ void *)Ub(Layout::tmp + Layout::tmpBytes).GetPhyAddr();
		state_export_ub_ = Layout::stateExport;

		strict_tril_mask = (__ubuf__ void *)((__ubuf__ uint8_t *)tmp_ub[0] + Layout::tableOffset);
		identity = (__ubuf__ void *)((__ubuf__ uint8_t *)tmp_ub[1] + Layout::tableOffset);

		if constexpr (Policy::kGuard) {
			// The last register before each mask table is free through score consumption.
			// In summaries Delta reuses high UB. Use the gap after padded KplusB
			// [79.25,79.5) KiB instead, below the diagonal state scratch at 79.75 KiB.
			constexpr uint32_t afterPlusB = 75 * 1024 + 17 * key_dim * sizeof(T);
			static_assert(afterPlusB + 2 * chunk_size * sizeof(float) <= 80 * 1024 - 256);
			diagonal_[0] = Summary ? (__ubuf__ float*)Ub(afterPlusB).GetPhyAddr()
			                       : (__ubuf__ float*)tmp_ub[0] + 5 * tmp_slot_elems;
			diagonal_[1] = Summary ? diagonal_[0] + chunk_size
			                       : (__ubuf__ float*)tmp_ub[1] + 5 * tmp_slot_elems;
		}
		if constexpr (Summary) {
			// Delta aliases [184,248) KiB after factor construction. Keep persistent data
			// between the two beta banks and decay, and between decay and RHS.
			dt_ub = (__ubuf__ void*)Ub(80 * 1024 + 512).GetPhyAddr();
			strict_tril_mask = (__ubuf__ void*)Ub(82 * 1024).GetPhyAddr();
			identity = (__ubuf__ void*)Ub(83 * 1024).GetPhyAddr();
		}
		{
			AscendC::LocalTensor<float> id_t(AscendC::TPosition::VECCALC, KdaAddrV(identity), fractal_len * fractal_len);
			AscendC::LocalTensor<float> tril_t(AscendC::TPosition::VECCALC, KdaAddrV(strict_tril_mask), fractal_len * fractal_len);
			AscendC::Duplicate(id_t, 0.0f, fractal_len * fractal_len);
			AscendC::Duplicate(tril_t, 0.0f, fractal_len * fractal_len);
			AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
			AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
			for (int i = 0; i < (int)fractal_len; i++) {
				((__ubuf__ float *)identity)[i * fractal_len + i] = 1.0f;
				for (int j = 0; j < i; j++) {
					((__ubuf__ float *)strict_tril_mask)[i * fractal_len + j] = 1.0f;
				}
			}
			AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
			AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
		}

		// UB2GM Init
		//SPR.LOOP_SIZE_UBTOOUT
		uint64_t loop_size = 0;
		//[20:0]: loop1_size, set to 1
		loop_size = 1;
		//[42:21]: loop2_size, set to 1
		loop_size += (1 << 21);
		set_loop_size_ubtoout(loop_size);

		//SPR.LOOP1_STRIDE_UBTOOUT, set to 0
		//[39:0]: dst loop1 stride, in unit of Byte
		//[60:40]: src loop1 stride, in unit of byte
		set_loop1_stride_ubtoout(0);

		//SPR.LOOP2_STRIDE_UBTOOUT
		//[39:0]: dst loops stride, in unit of Byte
		//[60:40]: src loop2 stride, in unit of Byte
		set_loop2_stride_ubtoout(0);

		// GM2UB Init
		// SPR.PAD_VAL_OUTTOUB
		set_pad_val_outtoub(0);

		//SPR.LOOP_SIZE_OUTTOUB
		//loop_size = 0;
		//[20:0]: loop1_size, set to 1
		loop_size = 1;
		//[42:21]: loop2_size, set to 1
		loop_size += (1 << 21);
		set_loop_size_outtoub(loop_size);

		//SPR.LOOP1_STRIDE_OUTTOUB, set to 0
		//[39:0]: dst loop1 stride, in unit of Byte
		//[60:40]: src loop1 stride, in unit of byte
		set_loop1_stride_outtoub(0);

		//SPR.LOOP2_STRIDE_OUTTOUB
		//[39:0]: dst loops stride, in unit of Byte
		//[60:40]: src loop2 stride, in unit of Byte
		set_loop2_stride_outtoub(0);

		// Legacy DMA/SPR setup: no identical public AscendC replacement on Ascend950.
		//set SPR
		AscendC::SetAtomicNone();
		set_pcie_wr_ctrl(0);
		set_pcie_rd_ctrl(0);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint32_t Cols, typename Elem>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::LoadViewRows(
		const AscendC::LocalTensor<Elem>& dst, const AscendC::GlobalTensor<Elem>& src,
		uint32_t input, uint64_t row, uint32_t rows)
	{
		const auto tokenStride = inputStrides[input][1];
		const auto dimStride = inputStrides[input][2];
		const auto offset = row * tokenStride;
		const AscendC::DataCopyPadExtParams<Elem> padding{false, 0, 0, 0};
		if (dimStride == 1 && tokenStride == Cols) {
			const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(rows * Cols * sizeof(Elem)), 0, 0, 0};
			AscendC::DataCopyPad(dst, src[offset], copy, padding);
			return;
		}
		if constexpr (Cols == 1) {
			if (tokenStride > 1 && tokenStride - 1 <= 0xffffffffU / sizeof(Elem)) {
				const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows), sizeof(Elem),
					static_cast<uint32_t>((tokenStride - 1) * sizeof(Elem)), 0, 0};
				// Compact keeps the beta values adjacent in their existing UB slot.
				AscendC::DataCopyPad<Elem, AscendC::PaddingMode::Compact>(dst, src[offset], copy, padding);
				return;
			}
		} else {
			if (dimStride == 1 && tokenStride >= Cols && tokenStride - Cols <= 0xffffffffU / sizeof(Elem)) {
				const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows), Cols * sizeof(Elem),
					static_cast<uint32_t>((tokenStride - Cols) * sizeof(Elem)), 0, 0};
				AscendC::DataCopyPad(dst, src[offset], copy, padding);
				return;
			}
			if (dimStride > 1 && dimStride - 1 <= 0xffffffffU / sizeof(Elem)) {
				const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(Cols), sizeof(Elem),
					static_cast<uint32_t>((dimStride - 1) * sizeof(Elem)), 0, 0};
				// Keep non-unit last-dim strided loads on PIPE_MTE2 so callers' V_MTE2/MTE2_V fences stay valid.
				for (uint32_t i = 0; i < rows; ++i) {
					AscendC::DataCopyPad<Elem, AscendC::PaddingMode::Compact>(
						dst[i * Cols], src[offset + i * tokenStride], copy, padding);
				}
				return;
			}
		}
		AscendC::PipeBarrier<PIPE_ALL>();
		AscendC::DataCacheCleanAndInvalid<Elem, AscendC::CacheLine::ENTIRE_DATA_CACHE,
			AscendC::DcciDst::CACHELINE_OUT>(src);
		for (uint32_t i = 0; i < rows; ++i) {
			for (uint32_t j = 0; j < Cols; ++j) {
				dst.SetValue(i * Cols + j, src.GetValue(offset + i * tokenStride + j * dimStride));
			}
		}
		AscendC::PipeBarrier<PIPE_ALL>();
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<typename Offset, bool LogAlpha>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::BindTaskVarlen(uint32_t fh)
	{
		const uint32_t hv = (uint32_t)hv_real;
		const uint32_t seq = fh / hv;
		const __gm__ Offset *cu = (const __gm__ Offset *)cu_base;
		const int64_t len = cu[seq + 1] - cu[seq];
		BindTaskVarlenSlice<Offset, LogAlpha>(fh, 0U, len > 0 ? static_cast<uint32_t>(len) : 0U);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<typename Offset, bool LogAlpha>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::BindTaskVarlenSlice(
		uint32_t fh, uint32_t tokenStartOff, uint32_t sliceLen)
	{
		const uint32_t hv = (uint32_t)hv_real;
		const uint32_t seq = fh / hv;
		const uint32_t head = fh - seq * hv;
		const uint32_t qk_head = head / qk_group;
		const __gm__ Offset *cu = (const __gm__ Offset *)cu_base;
		const int64_t tok0 = cu[seq] + static_cast<int64_t>(tokenStartOff);
		const int64_t len = static_cast<int64_t>(sliceLen);
		task_empty = (len <= 0) ? 1 : 0;
		task_tokens = (uint64_t)tok0;
		seq_len = task_empty ? 1 : (uint64_t)len;
		group_count = task_empty ? 0 : (uint32_t)((len + tokens_per_group - 1) / tokens_per_group);
		has_tail_ = (seq_len % tokens_per_group != 0) ? 1 : 0;
		const uint64_t qkOffset = is_varlen == 2
			? ((uint64_t)qk_head * total_tokens + (uint64_t)tok0) * key_dim
			: ((uint64_t)tok0 * nheads_qk + qk_head) * key_dim;
		const uint64_t gOffset = is_varlen == 2
			? ((uint64_t)head * total_tokens + (uint64_t)tok0) * key_dim
			: ((uint64_t)tok0 * hv + head) * key_dim;
		const uint64_t vOffset = is_varlen == 2
			? ((uint64_t)head * total_tokens + (uint64_t)tok0) * value_dim
			: ((uint64_t)tok0 * hv + head) * value_dim;
		uint64_t boundQ = qkOffset;
		uint64_t boundK = qkOffset;
		uint64_t boundV = vOffset;
		uint64_t boundGate = gOffset;
		uint64_t boundBeta = (uint64_t)head * total_tokens + (uint64_t)tok0;
		if (inputStrides != nullptr) {
			boundQ = qk_head * inputStrides[0][0] + tok0 * inputStrides[0][1];
			boundK = qk_head * inputStrides[1][0] + tok0 * inputStrides[1][1];
			boundV = head * inputStrides[2][0] + tok0 * inputStrides[2][1];
			boundGate = head * inputStrides[3][0] + tok0 * inputStrides[3][1];
			boundBeta = head * inputStrides[4][0] + tok0 * inputStrides[4][1];
		}
		g_gm.SetGlobalBuffer((__gm__ T *)g_base + boundGate);
		q_gm.SetGlobalBuffer((__gm__ T *)q_base + boundQ);
		k_gm.SetGlobalBuffer((__gm__ T *)k_base + boundK);
		v_gm.SetGlobalBuffer((__gm__ T *)v_base + boundV);
		// beta 由 host 整调用一次转置为头连续 [HV, T_total](
		// 淘汰标量环):本头行基 = head*T_total + tok0
		b_gm.SetGlobalBuffer((__gm__ T *)b_base + boundBeta);
		tmp_gm.SetGlobalBuffer((__gm__ T *)tmp_base + ((uint64_t)tok0*hv + head)*value_dim);
		o_gm.SetGlobalBuffer((__gm__ T *)o_base + ((uint64_t)tok0*hv + head)*value_dim);
		if (has_istate) {
			istate_gm.SetGlobalBuffer((__gm__ float *)istate_base + uint64_t{fh} * key_dim * value_dim + (uint64_t)subid*(key_dim/2)*value_dim);
		}
		if (out_fstate) {
			fstate_gm.SetGlobalBuffer((__gm__ float *)fstate_base + uint64_t{fh} * key_dim * value_dim + (uint64_t)subid *
				(state_v_first_ ? state_k_half : state_half_elems));
		}
		if (Gate() != GateKind::DirectLog) {
			a = a_base == 0 ? (LogAlpha ? 0.0f : 1.0f) : a_gm.GetValue(head);
			if (Gate() == GateKind::BoundedSigmoid) {
				if constexpr (LogAlpha) {
					auto alpha = Ub(0).template ReinterpretCast<float>();
					AscendC::Duplicate(alpha, a, 8);
					AscendC::PipeBarrier<PIPE_V>();
					AscendC::Exp(alpha, alpha, 8);
					AscendC::PipeBarrier<PIPE_ALL>();
					a = alpha.GetValue(0);
				}
				a = -a;
				// exp(A_log) 下溢成 +0(A_log < -87.3)时 a = -0:-inf 尾行填充
				// 会算 0×(-inf)=NaN。钳到最小正规负数即可(-FLT_MIN × -inf = +inf,仍得
				// step_gate=-0),对有效行的扰动 ~1e-38 量级,可忽略。
				if (a == 0.0f) {
					a = -1.17549435e-38f;
				}
			} else if (Gate() == GateKind::Softplus) {
				softplus_fast_ = (a >= -40.0f && a <= 40.0f);
				if (softplus_fast_) {
					auto alpha = Ub(0).template ReinterpretCast<float>();
					AscendC::Duplicate(alpha, a, 8);
					AscendC::PipeBarrier<PIPE_V>();
					AscendC::Exp(alpha, alpha, 8);
					AscendC::PipeBarrier<PIPE_ALL>();
					softplus_alpha_ = alpha.GetValue(0);
					// Guard against FP32 overflow on sp * alpha when a > 0; avoid division overflow when a <= 0.
					softplus_cap_ = a > 0.0f ? (3.4028190e+38f / softplus_alpha_) : 3.4028190e+38f;
				}
			}
		}
		if (gate_flags & 1) {
			g32_gm.SetGlobalBuffer((__gm__ float *)g_base + boundGate);
		}
		if (gate_flags & 2) {
			b32_gm.SetGlobalBuffer((__gm__ float *)b_base + boundBeta);
		}
		if (Gate() != GateKind::DirectLog) {
			if (!task_empty) {
				if (dt_base != 0) {
					dt_gm.SetGlobalBuffer((__gm__ float *)dt_base + key_dim*head);
					gm_ub_single<1, key_dim, 4>(dt_ub, dt_gm);
				} else {
					auto bias = Ub(KdaAddrV(dt_ub)).template ReinterpretCast<float>();
					AscendC::Duplicate(bias, 0.0f, key_dim);
					AscendC::PipeBarrier<PIPE_ALL>();
				}
			}
		}
		gqkdb_cnt = 0; v_cnt = 0; out_cnt = 0; arrive_cnt = 0;
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint64_t m, uint64_t n, uint64_t element_size>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_l1_single(const AscendC::LocalTensor<uint8_t> &ub, const AscendC::LocalTensor<uint8_t> &l1)
	{
		using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
		AscendC::LocalTensor<EleT> dst = l1.template ReinterpretCast<EleT>();
		AscendC::LocalTensor<EleT> src = ub.template ReinterpretCast<EleT>();
		AscendC::DataCopy(dst, src, m * n);   // 原 copy_ubuf_to_cbuf 1 burst
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint64_t m, uint64_t n, uint64_t element_size>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_l1_src_strided_nz(const AscendC::LocalTensor<uint8_t> &ub, const AscendC::LocalTensor<uint8_t> &l1)
	{
		using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
		AscendC::LocalTensor<EleT> dst = l1.template ReinterpretCast<EleT>();
		AscendC::LocalTensor<EleT> src = ub.template ReinterpretCast<EleT>();
		AscendC::DataCopyParams p;   // 原 cfg:bursts=(n*es)>>5, len=m(32B), srcGap=1, dstGap=0
		p.blockCount = (n * element_size) >> 5;
		p.blockLen = m;
		p.srcStride = 1;
		p.dstStride = 0;
		AscendC::DataCopy(dst, src, p);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint64_t m, uint64_t n, uint64_t element_size>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_l1_dst_strided_nz(const AscendC::LocalTensor<uint8_t> &ub, const AscendC::LocalTensor<uint8_t> &l1)
	{
		using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
		AscendC::LocalTensor<EleT> dst = l1.template ReinterpretCast<EleT>();
		AscendC::LocalTensor<EleT> src = ub.template ReinterpretCast<EleT>();
		AscendC::DataCopyParams p;   // 原 cfg:bursts=(n*es)>>5, len=m, srcGap=0, dstGap=m
		p.blockCount = (n * element_size) >> 5;
		p.blockLen = m;
		p.srcStride = 0;
		p.dstStride = m;
		AscendC::DataCopy(dst, src, p);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint64_t m, uint64_t n, uint64_t element_size>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_l1_src_strided_dst_strided_nz(const AscendC::LocalTensor<uint8_t> &ub, const AscendC::LocalTensor<uint8_t> &l1)
	{
		using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
		AscendC::LocalTensor<EleT> dst = l1.template ReinterpretCast<EleT>();
		AscendC::LocalTensor<EleT> src = ub.template ReinterpretCast<EleT>();
		AscendC::DataCopyParams p;   // 原 cfg:bursts=(n*es)>>5, len=m, srcGap=1, dstGap=m
		p.blockCount = (n * element_size) >> 5;
		p.blockLen = m;
		p.srcStride = 1;
		p.dstStride = m;
		AscendC::DataCopy(dst, src, p);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint32_t id, bool gate_f32, bool beta_f32, bool varlen, bool tail, bool ComputeQ>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::PrefetchGqkBeta()
	{
		const int64_t row_base = tokens_per_prepare_pair*(int64_t)gqkdb_cnt + chunk_size*(int64_t)subid;
		uint32_t valid_rows = chunk_size;
		if (tail && has_tail_) {
			const int64_t rows_left = (int64_t)seq_len - row_base;
			valid_rows = rows_left <= 0 ? 0 : (rows_left >= chunk_size ? chunk_size : (uint32_t)rows_left);
		}
		prefetched_row_base_[id] = row_base;
		prefetched_valid_rows_[id] = valid_rows;
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(id);

		if (inputStrides != nullptr) {
			if (valid_rows > 0) {
				if constexpr (gate_f32) {
					AscendC::LocalTensor<float> dst(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size*key_dim);
					LoadViewRows<key_dim>(dst, g32_gm, 3, row_base, valid_rows);
				} else {
					AscendC::LocalTensor<T> dst(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size*key_dim);
					LoadViewRows<key_dim>(dst, g_gm, 3, row_base, valid_rows);
				}
				if (ComputeQ || !Normalize()) {
					AscendC::LocalTensor<T> dst(AscendC::TPosition::VECCALC, KdaAddrV(q_ub[id]), chunk_size*key_dim);
					LoadViewRows<key_dim>(dst, q_gm, 0, row_base, valid_rows);
				}
				AscendC::LocalTensor<T> keys(AscendC::TPosition::VECCALC, KdaAddrV(k_ub[id]), chunk_size*key_dim);
				LoadViewRows<key_dim>(keys, k_gm, 1, row_base, valid_rows);
				if constexpr (beta_f32) {
					AscendC::LocalTensor<float> dst(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
					LoadViewRows<1>(dst, b32_gm, 4, row_base, valid_rows);
				} else {
					AscendC::LocalTensor<T> dst(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
					LoadViewRows<1>(dst, b_gm, 4, row_base, valid_rows);
				}
			}
		} else if constexpr (varlen) {
			// token-major packed 布局:g/q/k 行宽按各自 dtype 取 32B 整数倍,行距 = 头数*行宽;
			// 尾块只装有效行(无效行由下方 raw 填充兜底);beta 走 DataCopyPad。
			if (valid_rows > 0) {
				AscendC::LocalTensor<T> g_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size*key_dim);
				AscendC::LocalTensor<float> g32_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size*key_dim);
				AscendC::LocalTensor<T> q_t(AscendC::TPosition::VECCALC, KdaAddrV(q_ub[id]), chunk_size*key_dim);
				AscendC::LocalTensor<T> k_t(AscendC::TPosition::VECCALC, KdaAddrV(k_ub[id]), chunk_size*key_dim);
				AscendC::DataCopyParams sp;
				sp.blockCount = (uint16_t)valid_rows;
				sp.dstStride = 0;
				if constexpr (gate_f32) {
					sp.blockLen = key_dim*sizeof(float)/block_bytes;
					sp.srcStride = is_varlen == 2 ? 0 : (uint32_t)(hv_real - 1)*key_dim*sizeof(float)/block_bytes;
					AscendC::DataCopy(g32_t, g32_gm[row_base*(is_varlen == 2 ? key_dim : hv_real*key_dim)], sp);
				} else {
					sp.blockLen = key_dim*sizeof(T)/block_bytes;
					sp.srcStride = is_varlen == 2 ? 0 : (uint32_t)(hv_real - 1)*key_dim*sizeof(T)/block_bytes;
					AscendC::DataCopy(g_t, g_gm[row_base*(is_varlen == 2 ? key_dim : hv_real*key_dim)], sp);
				}
				sp.blockLen = key_dim*sizeof(T)/block_bytes;
				sp.srcStride = is_varlen == 2 ? 0 : (uint32_t)(nheads_qk - 1)*key_dim*sizeof(T)/block_bytes;
				if (ComputeQ || !Normalize()) {
					AscendC::DataCopy(q_t, q_gm[row_base*(is_varlen == 2 ? key_dim : nheads_qk*key_dim)], sp);
				}
				AscendC::DataCopy(k_t, k_gm[row_base*(is_varlen == 2 ? key_dim : nheads_qk*key_dim)], sp);
				// beta 由 host 转置为头连续 [HV,T_total];任意字节对齐走 DataCopyPad
				AscendC::DataCopyParams bp;
				bp.blockCount = 1; bp.srcStride = 0; bp.dstStride = 0;
				AscendC::DataCopyPadParams pad{false, 0, 0, 0};
				if constexpr (beta_f32) {
					AscendC::LocalTensor<float> b32_t(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
					bp.blockLen = (uint16_t)(valid_rows*sizeof(float));
					AscendC::DataCopyPad(b32_t, b32_gm[row_base], bp, pad);
				} else {
					AscendC::LocalTensor<T> b_t(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
					bp.blockLen = (uint16_t)(valid_rows*sizeof(T));
					AscendC::DataCopyPad(b_t, b_gm[row_base], bp, pad);
				}
			}
		} else if (valid_rows == chunk_size) {
			if constexpr (gate_f32) {
				gm_ub_single<chunk_size, key_dim, 4>(g_ub[id], g32_gm[row_base*key_dim]);
			} else {
				gm_ub_single<chunk_size, key_dim, 2>(g_ub[id], g_gm[row_base*key_dim]);
			}
			if (ComputeQ || !Normalize()) {
				gm_ub_single<chunk_size, key_dim, 2>(q_ub[id], q_gm[row_base*key_dim]);
			}
			gm_ub_single<chunk_size, key_dim, 2>(k_ub[id], k_gm[row_base*key_dim]);
			if constexpr (beta_f32) {
				gm_ub_single<1, chunk_size, 4>(b_ub[id], b32_gm[row_base]);
			} else {
				gm_ub_single<1, chunk_size, 2>(b_ub[id], b_gm[row_base]);
			}
		} else if (valid_rows > 0) {
			// 尾块:g 按 dtype 钳到 valid_rows;q/k 仍为 16 位;beta 任意字节长走 DataCopyPad
			AscendC::LocalTensor<T> g_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size*key_dim);
			AscendC::LocalTensor<float> g32_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size*key_dim);
			AscendC::LocalTensor<T> q_t(AscendC::TPosition::VECCALC, KdaAddrV(q_ub[id]), chunk_size*key_dim);
			AscendC::LocalTensor<T> k_t(AscendC::TPosition::VECCALC, KdaAddrV(k_ub[id]), chunk_size*key_dim);
			if constexpr (gate_f32) {
				AscendC::DataCopy(g32_t, g32_gm[row_base*key_dim], valid_rows*key_dim);
			} else {
				AscendC::DataCopy(g_t, g_gm[row_base*key_dim], valid_rows*key_dim);
			}
			if (ComputeQ || !Normalize()) {
				AscendC::DataCopy(q_t, q_gm[row_base*key_dim], valid_rows*key_dim);
			}
			AscendC::DataCopy(k_t, k_gm[row_base*key_dim], valid_rows*key_dim);
			AscendC::DataCopyParams bp;
			bp.blockCount = 1; bp.srcStride = 0; bp.dstStride = 0;
			AscendC::DataCopyPadParams pad{false, 0, 0, 0};
			if constexpr (beta_f32) {
				AscendC::LocalTensor<float> b32_t(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
				bp.blockLen = (uint16_t)(valid_rows*sizeof(float));
				AscendC::DataCopyPad(b32_t, b32_gm[row_base], bp, pad);
			} else {
				AscendC::LocalTensor<T> b_t(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
				bp.blockLen = (uint16_t)(valid_rows*sizeof(T));
				AscendC::DataCopyPad(b_t, b_gm[row_base], bp, pad);
			}
		}
		// valid_rows == 0:整块无效,跳过装载(下方 raw 清零兜底)

		gqkdb_cnt ++;

		AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(id);

	}

// Dynamic entries dispatch these small VFs once per tile. Keep gate, beta and
// norm independent so their registers and specializations do not multiply.
template<GateKind Kind, bool Fp32, typename T>
__aicore__ inline void SplitSteps(__ubuf__ T* raw, __ubuf__ float* odd, __ubuf__ float* bias,
	__ubuf__ float* tmp, __ubuf__ float* total, float alpha, float bound)
{
	__ubuf__ float* even = (__ubuf__ float*)raw;
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		RegTensor<float> be, bo, lower, pe, po, peak;
		if constexpr (Kind == GateKind::BoundedSigmoid) {
			DataCopy<float, LoadDist::DIST_DINTLV_B32>(be, bo, bias);
			Duplicate(lower, bound);
		}
		if constexpr (Kind == GateKind::DirectLog) {
			Duplicate(peak, 0.f);
		}
		if constexpr (Kind != GateKind::Softplus) {
			Duplicate(pe, 0.f);
			Duplicate(po, 0.f);
		}
		if constexpr (Kind == GateKind::DirectLog) {
			RegTensor<float> peak1;
			Duplicate(peak1, 0.f);
			for (uint16_t i = 0; i < static_cast<uint16_t>(chunk_size); i += 2) {
				RegTensor<float> e0, o0, e1, o1;
				if constexpr (Fp32) {
					DataCopy<float, LoadDist::DIST_DINTLV_B32>(e0, o0, even + i * key_dim);
					DataCopy<float, LoadDist::DIST_DINTLV_B32>(e1, o1, even + (i + 1) * key_dim);
				} else {
					RegTensor<T> row0, row1;
					DataCopy(row0, raw + i * key_dim);
					DataCopy(row1, raw + (i + 1) * key_dim);
					Cast<float, T, bf2fZero>(e0, row0, all);
					Cast<float, T, bf2fOne>(o0, row0, all);
					Cast<float, T, bf2fZero>(e1, row1, all);
					Cast<float, T, bf2fOne>(o1, row1, all);
				}
				Max(peak, peak, e0, all);
				Max(peak1, peak1, e1, all);
				Max(peak, peak, o0, all);
				Max(peak1, peak1, o1, all);
				DataCopy(even + i * half_channels, e0, all);
				DataCopy(odd + i * half_channels, o0, all);
				DataCopy(even + (i + 1) * half_channels, e1, all);
				DataCopy(odd + (i + 1) * half_channels, o1, all);
				Add(pe, pe, e0, all);
				Add(po, po, o0, all);
				Add(pe, pe, e1, all);
				Add(po, po, o1, all);
				if (i == chunk_half_rows - 2) {
					DataCopy(tmp + 2 * tmp_slot_elems, pe, all);
					DataCopy(tmp + 3 * tmp_slot_elems, po, all);
				}
			}
			Max(peak, peak, peak1, all);
		} else {
			for (uint16_t i = 0; i < static_cast<uint16_t>(chunk_size); ++i) {
				RegTensor<float> e, o;
				if constexpr (Fp32) {
					DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, even + i * key_dim);
				} else {
					RegTensor<T> row;
					DataCopy(row, raw + i * key_dim);
					Cast<float, T, bf2fZero>(e, row, all);
					Cast<float, T, bf2fOne>(o, row, all);
				}
				if constexpr (Kind == GateKind::BoundedSigmoid) {
					Add(e, e, be, all);
					Add(o, o, bo, all);
					Muls(e, e, alpha, all);
					Muls(o, o, alpha, all);
					Exp(e, e, all);
					Exp(o, o, all);
					Adds(e, e, 1.f, all);
					Adds(o, o, 1.f, all);
					Div(e, lower, e, all);
					Div(o, lower, o, all);
				}
				// In-place compaction never overwrites a later input row.
				DataCopy(even + i * half_channels, e, all);
				DataCopy(odd + i * half_channels, o, all);
				if constexpr (Kind != GateKind::Softplus) {
					Add(pe, pe, e, all);
					Add(po, po, o, all);
					if (i == chunk_half_rows - 1) {
						DataCopy(tmp + 2 * tmp_slot_elems, pe, all);
						DataCopy(tmp + 3 * tmp_slot_elems, po, all);
					}
				}
			}
		}
		if constexpr (Kind == GateKind::DirectLog) {
			DataCopy(tmp + 4 * tmp_slot_elems, peak, all);
		}
		if constexpr (Kind != GateKind::Softplus) {
			DataCopy(total, pe, all);
			DataCopy(total + half_channels, po, all);
		}
	}
}

template<bool Fp32, bool Sigmoid>
__aicore__ inline void PrepareBeta(__ubuf__ void* raw, __ubuf__ float* beta)
{
	__VEC_SCOPE__ {
		auto all = CreateMask<float, MaskPattern::ALL>();
		RegTensor<float> x;
		if constexpr (Fp32) {
			DataCopy(x, (__ubuf__ float*)raw);
		} else {
			DataCopy<uint16_t, LoadDist::DIST_US_B16>((RegTensor<uint16_t>&)x, (__ubuf__ uint16_t*)raw);
			ShiftLefts((RegTensor<uint32_t>&)x, (RegTensor<uint32_t>&)x, (int16_t)bits_per_16b_elem, all);
		}
		if constexpr (Sigmoid) {
			RegTensor<float> zero, one;
			Duplicate(zero, 0.f);
			Duplicate(one, 1.f);
			FusedExpSub(x, zero, x, all);
			Adds(x, x, 1.f, all);
			Div(x, one, x, all);
		}
		DataCopy(beta, x, all);
	}
}

// Keep BF16 rows intact until the second pass. Only one reduction and
// one row of unpacked inputs need to be live at a time.
template<typename T>
__aicore__ inline void RowRstd(__ubuf__ T* rows, __ubuf__ float* inv, float eps)
{
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		UnalignReg store;
		__ubuf__ float* cursor = inv;
		for (uint16_t i = 0; i < chunk_size; ++i) {
			RegTensor<T> row;
			RegTensor<float> e, o;
			DataCopy(row, rows + i * key_dim);
			Cast<float, T, bf2fZero>(e, row, all);
			Cast<float, T, bf2fOne>(o, row, all);
			Mul(e, e, e, all);
			AscendC::Reg::MulAddDst(e, o, o, all);
			ReduceSum(e, e, all);
			DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(cursor, e, store, 1);
		}
		vstas(store, cursor, 0, POST_UPDATE);
		LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
		RegTensor<float> x, one;
		Duplicate(one, 1.f);
		DataCopy(x, inv);
		uint32_t count = chunk_size;
		auto valid = UpdateMask<float>(count);
		Select(x, x, one, valid);
		Adds(x, x, eps, all);
		Sqrt(x, x, all);
		Div(x, one, x, all);
		DataCopy(inv, x, all);
	}
}

// W66 T2: Single-VF 2-row-unrolled L2 normalization reusing qAux/kAux FP32 scratch
// (zero second BF16->FP32 cast, zero inter-VF PipeBarrier<PIPE_V>, 2x ReduceSum/dot ILP).
template<bool ComputeQ, bool Fold, typename T>
__aicore__ inline void NormalizeRowsFused(__ubuf__ T* q, __ubuf__ T* k,
	__ubuf__ void* qAux, __ubuf__ void* kAux, __ubuf__ float* tmp,
	__ubuf__ float* diagonal, float eps, float scale)
{
	__ubuf__ float* kEvenBuf = (__ubuf__ float*)k;
	__ubuf__ float* kOddBuf = (__ubuf__ float*)kAux;
	__ubuf__ float* qEvenBuf = (__ubuf__ float*)q;
	__ubuf__ float* qOddBuf = (__ubuf__ float*)qAux;
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		UnalignReg storeK, storeQ;
		__ubuf__ float* curK = tmp + tmp_slot_elems;
		__ubuf__ float* curQ = tmp;
		for (uint16_t i = 0; i < static_cast<uint16_t>(chunk_size); i += 2) {
			{
				RegTensor<T> rk0, rk1;
				RegTensor<float> ke0, ko0, ke1, ko1;
				DataCopy(rk0, k + i * key_dim);
				DataCopy(rk1, k + (i + 1) * key_dim);
				Cast<float, T, bf2fZero>(ke0, rk0, all);
				Cast<float, T, bf2fOne>(ko0, rk0, all);
				Cast<float, T, bf2fZero>(ke1, rk1, all);
				Cast<float, T, bf2fOne>(ko1, rk1, all);
				DataCopy(kEvenBuf + i * half_channels, ke0, all);
				DataCopy(kEvenBuf + (i + 1) * half_channels, ke1, all);
				DataCopy(kOddBuf + i * half_channels, ko0, all);
				DataCopy(kOddBuf + (i + 1) * half_channels, ko1, all);
				Mul(ke0, ke0, ke0, all);
				Mul(ke1, ke1, ke1, all);
				AscendC::Reg::MulAddDst(ke0, ko0, ko0, all);
				AscendC::Reg::MulAddDst(ke1, ko1, ko1, all);
				ReduceSum(ke0, ke0, all);
				ReduceSum(ke1, ke1, all);
				DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curK, ke0, storeK, 1);
				DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curK, ke1, storeK, 1);
			}
			if constexpr (ComputeQ) {
				RegTensor<T> rq0, rq1;
				RegTensor<float> qe0, qo0, qe1, qo1;
				DataCopy(rq0, q + i * key_dim);
				DataCopy(rq1, q + (i + 1) * key_dim);
				Cast<float, T, bf2fZero>(qe0, rq0, all);
				Cast<float, T, bf2fOne>(qo0, rq0, all);
				Cast<float, T, bf2fZero>(qe1, rq1, all);
				Cast<float, T, bf2fOne>(qo1, rq1, all);
				DataCopy(qEvenBuf + i * half_channels, qe0, all);
				DataCopy(qEvenBuf + (i + 1) * half_channels, qe1, all);
				DataCopy(qOddBuf + i * half_channels, qo0, all);
				DataCopy(qOddBuf + (i + 1) * half_channels, qo1, all);
				Mul(qe0, qe0, qe0, all);
				Mul(qe1, qe1, qe1, all);
				AscendC::Reg::MulAddDst(qe0, qo0, qo0, all);
				AscendC::Reg::MulAddDst(qe1, qo1, qo1, all);
				ReduceSum(qe0, qe0, all);
				ReduceSum(qe1, qe1, all);
				DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curQ, qe0, storeQ, 1);
				DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curQ, qe1, storeQ, 1);
			}
		}
		vstas(storeK, curK, 0, POST_UPDATE);
		if constexpr (ComputeQ) {
			vstas(storeQ, curQ, 0, POST_UPDATE);
		}
		LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
		{
			RegTensor<float> xk, one;
			Duplicate(one, 1.f);
			uint32_t count = chunk_size;
			auto valid = UpdateMask<float>(count);
			DataCopy(xk, tmp + tmp_slot_elems);
			Select(xk, xk, one, valid);
			Adds(xk, xk, eps, all);
			Sqrt(xk, xk, all);
			if constexpr (ComputeQ) {
				RegTensor<float> xq;
				DataCopy(xq, tmp);
				Select(xq, xq, one, valid);
				Adds(xq, xq, eps, all);
				Sqrt(xq, xq, all);
				Div(xk, one, xk, all);
				Div(xq, one, xq, all);
				DataCopy(tmp + tmp_slot_elems, xk, all);
				DataCopy(tmp, xq, all);
			} else {
				Div(xk, one, xk, all);
				DataCopy(tmp + tmp_slot_elems, xk, all);
			}
		}
		LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
		UnalignReg storeDiag;
		__ubuf__ float* curDiag = diagonal;
		for (uint16_t i = 0; i < static_cast<uint16_t>(chunk_size); i += 2) {
			RegTensor<float> ke0, ko0, ke1, ko1, kn0, kn1;
			RegTensor<T> lo, hi, outRow;
			DataCopy(ke0, kEvenBuf + i * half_channels);
			DataCopy(ke1, kEvenBuf + (i + 1) * half_channels);
			DataCopy(ko0, kOddBuf + i * half_channels);
			DataCopy(ko1, kOddBuf + (i + 1) * half_channels);
			DataCopy<float, LoadDist::DIST_BRC_B32>(kn0, tmp + tmp_slot_elems + i);
			DataCopy<float, LoadDist::DIST_BRC_B32>(kn1, tmp + tmp_slot_elems + i + 1);
			Mul(ke0, ke0, kn0, all);
			Mul(ko0, ko0, kn0, all);
			Mul(ke1, ke1, kn1, all);
			Mul(ko1, ko1, kn1, all);
			Cast<T, float, f2bfZero>(lo, ke0, all);
			Cast<T, float, f2bfOne>(hi, ko0, all);
			Or((RegTensor<uint16_t>&)outRow, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
			DataCopy(k + i * key_dim, outRow, all);
			Cast<T, float, f2bfZero>(lo, ke1, all);
			Cast<T, float, f2bfOne>(hi, ko1, all);
			Or((RegTensor<uint16_t>&)outRow, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
			DataCopy(k + (i + 1) * key_dim, outRow, all);
			if constexpr (ComputeQ) {
				RegTensor<float> qe0, qo0, qe1, qo1, qn0, qn1, dot0, dot1;
				DataCopy(qe0, qEvenBuf + i * half_channels);
				DataCopy(qe1, qEvenBuf + (i + 1) * half_channels);
				DataCopy(qo0, qOddBuf + i * half_channels);
				DataCopy(qo1, qOddBuf + (i + 1) * half_channels);
				DataCopy<float, LoadDist::DIST_BRC_B32>(qn0, tmp + i);
				DataCopy<float, LoadDist::DIST_BRC_B32>(qn1, tmp + i + 1);
				if constexpr (Fold) {
					Muls(qn0, qn0, scale, all);
					Muls(qn1, qn1, scale, all);
				}
				Mul(qe0, qe0, qn0, all);
				Mul(qo0, qo0, qn0, all);
				Mul(qe1, qe1, qn1, all);
				Mul(qo1, qo1, qn1, all);
				// Empty decay interval. Capture exact FP32 dot before rounding either row.
				Mul(dot0, qe0, ke0, all);
				Mul(dot1, qe1, ke1, all);
				AscendC::Reg::MulAddDst(dot0, qo0, ko0, all);
				AscendC::Reg::MulAddDst(dot1, qo1, ko1, all);
				ReduceSum(dot0, dot0, all);
				ReduceSum(dot1, dot1, all);
				if constexpr (!Fold) {
					Muls(dot0, dot0, scale, all);
					Muls(dot1, dot1, scale, all);
				}
				DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curDiag, dot0, storeDiag, 1);
				DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curDiag, dot1, storeDiag, 1);
				Cast<T, float, f2bfZero>(lo, qe0, all);
				Cast<T, float, f2bfOne>(hi, qo0, all);
				Or((RegTensor<uint16_t>&)outRow, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
				DataCopy(q + i * key_dim, outRow, all);
				Cast<T, float, f2bfZero>(lo, qe1, all);
				Cast<T, float, f2bfOne>(hi, qo1, all);
				Or((RegTensor<uint16_t>&)outRow, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
				DataCopy(q + (i + 1) * key_dim, outRow, all);
			}
		}
		if constexpr (ComputeQ) {
			vstas(storeDiag, curDiag, 0, POST_UPDATE);
		}
	}
}

template<bool ComputeQ, bool Fold, typename T>
__aicore__ inline void NormalizeRows(__ubuf__ T* q, __ubuf__ T* k, __ubuf__ float* tmp,
	__ubuf__ float* diagonal, float eps, float scale)
{
	if constexpr (ComputeQ) {
		RowRstd(q, tmp, eps);
	}
	RowRstd(k, tmp + tmp_slot_elems, eps);
	AscendC::PipeBarrier<PIPE_V>();
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		UnalignReg store;
		__ubuf__ float* cursor = diagonal;
		for (uint16_t i = 0; i < chunk_size; ++i) {
			RegTensor<T> row, lo, hi;
			RegTensor<float> ke, ko, inv;
			DataCopy(row, k + i * key_dim);
			Cast<float, T, bf2fZero>(ke, row, all);
			Cast<float, T, bf2fOne>(ko, row, all);
			DataCopy<float, LoadDist::DIST_BRC_B32>(inv, tmp + tmp_slot_elems + i);
			Mul(ke, ke, inv, all);
			Mul(ko, ko, inv, all);
			Cast<T, float, f2bfZero>(lo, ke, all);
			Cast<T, float, f2bfOne>(hi, ko, all);
			Or((RegTensor<uint16_t>&)row, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
			DataCopy(k + i * key_dim, row, all);
			if constexpr (ComputeQ) {
				RegTensor<float> qe, qo, dot;
				DataCopy(row, q + i * key_dim);
				Cast<float, T, bf2fZero>(qe, row, all);
				Cast<float, T, bf2fOne>(qo, row, all);
				DataCopy<float, LoadDist::DIST_BRC_B32>(inv, tmp + i);
				if constexpr (Fold) {
					Muls(inv, inv, scale, all);
				}
				Mul(qe, qe, inv, all);
				Mul(qo, qo, inv, all);
				// Empty decay interval. Capture the dot before rounding either row.
				Mul(dot, qe, ke, all);
				AscendC::Reg::MulAddDst(dot, qo, ko, all);
				ReduceSum(dot, dot, all);
				if constexpr (!Fold) {
					Muls(dot, dot, scale, all);
				}
				DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(cursor, dot, store, 1);
				Cast<T, float, f2bfZero>(lo, qe, all);
				Cast<T, float, f2bfOne>(hi, qo, all);
				Or((RegTensor<uint16_t>&)row, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
				DataCopy(q + i * key_dim, row, all);
			}
		}
		if constexpr (ComputeQ) {
			vstas(store, cursor, 0, POST_UPDATE);
		}
	}
}

// W66 T2: Fused single-VF Split + Softplus for |logAlpha| <= 40 (alpha = exp(logAlpha) finite normal).
// Cuts 5 slow ops (2 Exp + 2 Ln + Div) to 2 (1 Exp + 1 Ln, 0 Div) and eliminates the SplitSteps UB round-trip.
template<bool Fp32, typename T>
__aicore__ inline void SplitSoftplusStepsFast(__ubuf__ T* raw, __ubuf__ float* odd,
	__ubuf__ float* bias, __ubuf__ float* tmp, __ubuf__ float* total,
	float logAlpha, float alpha, float spCap, uint16_t valid)
{
	__ubuf__ float* even = (__ubuf__ float*)raw;
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		RegTensor<float> be, bo, pe, po, zero, threshold, limit, cap;
		DataCopy<float, LoadDist::DIST_DINTLV_B32>(be, bo, bias);
		Duplicate(pe, 0.f);
		Duplicate(po, 0.f);
		Duplicate(zero, 0.f);
		Duplicate(threshold, -16.f);
		Duplicate(limit, 88.72283f);
		Duplicate(cap, spCap);
		for (uint16_t i = 0; i < static_cast<uint16_t>(chunk_size); ++i) {
			RegTensor<float> e, o;
			if (i < valid) {
				if constexpr (Fp32) {
					DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, even + i * key_dim);
				} else {
					RegTensor<T> row;
					DataCopy(row, raw + i * key_dim);
					Cast<float, T, bf2fZero>(e, row, all);
					Cast<float, T, bf2fOne>(o, row, all);
				}
				Add(e, e, be, all);
				Add(o, o, bo, all);
				// Interleave even/odd halves to hide Exp and Ln pipeline latencies (~18 VREGs peak).
				RegTensor<float> argE, argO, exE, exO, sE, sO, resE, resO;
				MaskReg smallE, smallO;
				Compare<float, CMPMODE::LT>(smallE, e, threshold, all);
				Compare<float, CMPMODE::LT>(smallO, o, threshold, all);
				Adds(argE, e, logAlpha, all);
				Adds(argO, o, logAlpha, all);
				Min(argE, argE, limit, all);
				Min(argO, argO, limit, all);
				Abs(exE, e, all);
				Abs(exO, o, all);
				Muls(exE, exE, -1.f, all);
				Muls(exO, exO, -1.f, all);
				Select(argE, argE, exE, smallE);
				Select(argO, argO, exO, smallO);
				Exp(exE, argE, all);
				Exp(exO, argO, all);
				Adds(sE, exE, 1.f, all);
				Adds(sO, exO, 1.f, all);
				Adds(resE, sE, -1.f, all);
				Adds(resO, sO, -1.f, all);
				Sub(resE, exE, resE, all);
				Sub(resO, exO, resO, all);
				Muls(argE, exE, -1.f, all);
				Muls(argO, exO, -1.f, all);
				Adds(argE, argE, 1.f, all);
				Adds(argO, argO, 1.f, all);
				Mul(resE, resE, argE, all);
				Mul(resO, resO, argO, all);
				Ln(sE, sE, all);
				Ln(sO, sO, all);
				Max(argE, e, zero, all);
				Max(argO, o, zero, all);
				Add(sE, sE, resE, all);
				Add(sO, sO, resO, all);
				Add(sE, sE, argE, all);
				Add(sO, sO, argO, all);
				Min(sE, sE, cap, all);
				Min(sO, sO, cap, all);
				Muls(sE, sE, alpha, all);
				Muls(sO, sO, alpha, all);
				Select(e, exE, sE, smallE);
				Select(o, exO, sO, smallO);
				Muls(e, e, -1.f, all);
				Muls(o, o, -1.f, all);
			} else {
				Duplicate(e, 0.f);
				Duplicate(o, 0.f);
			}
			DataCopy(even + i * half_channels, e, all);
			DataCopy(odd + i * half_channels, o, all);
			Add(pe, pe, e, all);
			Add(po, po, o, all);
			if (i == chunk_half_rows - 1) {
				DataCopy(tmp + 2 * tmp_slot_elems, pe, all);
				DataCopy(tmp + 3 * tmp_slot_elems, po, all);
			}
		}
		DataCopy(total, pe, all);
		DataCopy(total + half_channels, po, all);
	}
}

// Compute -exp(A_log) * softplus(x) in log space (fallback for |logAlpha| > 40).
// Below -16, log(softplus(x)) rounds to x even when exp(x) underflows.
template<bool Odd>
__aicore__ inline void SoftplusSteps(__ubuf__ float* steps, __ubuf__ float* bias,
	__ubuf__ float* first, __ubuf__ float* total, float logAlpha, uint16_t valid)
{
	__VEC_SCOPE__ {
		auto all = CreateMask<float, MaskPattern::ALL>();
		RegTensor<float> even, odd, zero, threshold, limit, prefix;
		DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, bias);
		Duplicate(zero, 0.f);
		Duplicate(prefix, 0.f);
		Duplicate(threshold, -16.f);
		Duplicate(limit, 88.72283f); // largest representable FP32 exponential
		for (uint16_t i = 0; i < chunk_size; ++i) {
			RegTensor<float> step;
			Duplicate(step, 0.f);
			if (i < valid) {
				RegTensor<float> x, u, sum, residual, pos;
				DataCopy(x, steps + i * half_channels);
				if constexpr (Odd) {
					Add(x, x, odd, all);
				} else {
					Add(x, x, even, all);
				}
				MaskReg small;
				Compare<float, CMPMODE::LT>(small, x, threshold, all);
				Max(pos, x, zero, all);
				Abs(u, x, all);
				FusedExpSub(u, zero, u, all);
				Adds(sum, u, 1.f, all);
				Adds(residual, sum, -1.f, all);
				Sub(residual, u, residual, all);
				Div(residual, residual, sum, all);
				Ln(u, sum, all);
				Add(u, u, residual, all);
				Add(u, u, pos, all);
				// Avoid evaluating ln(0) on the asymptotic branch.
				Select(u, limit, u, small);
				Ln(u, u, all);
				Select(u, x, u, small);
				Adds(u, u, logAlpha, all);
				Min(u, u, limit, all);
				Exp(u, u, all);
				Muls(step, u, -1.f, all);
			}
			DataCopy(steps + i * half_channels, step, all);
			Add(prefix, prefix, step, all);
			if (i == chunk_half_rows - 1) {
				DataCopy(first, prefix, all);
			}
		}
		DataCopy(total, prefix, all);
	}
}

// tmp[0..3] holds norms and the first anchor. tmp[4..5] is the 512-byte
// gap before the mask table. Leave the scalar read until factor construction.
template<bool ComputeQ, GateKind Gate, bool RawQk, bool RawBeta, typename T>
__aicore__ inline void CheckAnchorsVf(__ubuf__ float* tmp, __ubuf__ float* gamma,
	__ubuf__ T* q, __ubuf__ T* k, __ubuf__ float* beta, float scale, __ubuf__ float* diagonal)
{
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		RegTensor<float> excess, x, y;
		Duplicate(excess, 0.f);
		if constexpr (Gate == GateKind::DirectLog) {
			DataCopy(excess, tmp + 4 * tmp_slot_elems);
		}
		if constexpr (Gate != GateKind::BoundedSigmoid) {
			// Nonpositive steps. The total bounds every prefix of both 16-row
			// halves, and protects cross-half Plus from premature underflow.
			DataCopy(x, gamma);
			DataCopy(y, gamma + half_channels);
			Min(x, x, y, all);
			DataCopy(y, tmp + 2 * tmp_slot_elems);
			Min(x, x, y, all);
			DataCopy(y, tmp + 3 * tmp_slot_elems);
			Min(x, x, y, all);
			Muls(x, x, -1.f, all);
			Adds(x, x, -72.f, all);
			Max(excess, excess, x, all);
		}
		if constexpr (RawQk) {
			UnalignReg store;
			__ubuf__ float* cursor = diagonal;
			RegTensor<float> peak;
			Duplicate(peak, 0.f);
			// Wave 58 Opt #4 v2: 2-row ILP unroll with interleaved loads/casts (zero extra V_S stall).
			RegTensor<float> peak1;
			Duplicate(peak1, 0.f);
			for (uint16_t i = 0; i < chunk_size; i += 2) {
				RegTensor<T> pk0, pk1, pq0, pq1;
				RegTensor<float> ke0, ko0, ke1, ko1, qe0, qo0, qe1, qo1;
				DataCopy(pk0, k + i * key_dim);
				DataCopy(pk1, k + (i + 1) * key_dim);
				DataCopy(pq0, q + i * key_dim);
				DataCopy(pq1, q + (i + 1) * key_dim);
				Cast<float, T, bf2fZero>(ke0, pk0, all);
				Cast<float, T, bf2fOne>(ko0, pk0, all);
				Cast<float, T, bf2fZero>(ke1, pk1, all);
				Cast<float, T, bf2fOne>(ko1, pk1, all);
				Cast<float, T, bf2fZero>(qe0, pq0, all);
				Cast<float, T, bf2fOne>(qo0, pq0, all);
				Cast<float, T, bf2fZero>(qe1, pq1, all);
				Cast<float, T, bf2fOne>(qo1, pq1, all);
				Abs(x, ke0, all); Abs(y, ko0, all);
				Max(peak, peak, x, all); Max(peak, peak, y, all);
				Abs(x, ke1, all); Abs(y, ko1, all);
				Max(peak1, peak1, x, all); Max(peak1, peak1, y, all);
				Muls(qe0, qe0, scale, all); Muls(qo0, qo0, scale, all);
				Muls(qe1, qe1, scale, all); Muls(qo1, qo1, scale, all);
				if constexpr (ComputeQ) {
					Mul(ke0, ke0, qe0, all);
					AscendC::Reg::MulAddDst(ke0, ko0, qo0, all);
					Mul(ke1, ke1, qe1, all);
					AscendC::Reg::MulAddDst(ke1, ko1, qo1, all);
					ReduceSum(ke0, ke0, all);
					ReduceSum(ke1, ke1, all);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(cursor, ke0, store, 1);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(cursor, ke1, store, 1);
				}
				Abs(x, qe0, all); Abs(y, qo0, all);
				Max(peak, peak, x, all); Max(peak, peak, y, all);
				Abs(x, qe1, all); Abs(y, qo1, all);
				Max(peak1, peak1, x, all); Max(peak1, peak1, y, all);
			}
			Max(peak, peak, peak1, all);
			if constexpr (ComputeQ) {
				vstas(store, cursor, 0, POST_UPDATE);
			}
			Adds(peak, peak, -4.f, all);
			Max(excess, excess, peak, all);
		} else {
			Duplicate(x, scale);
			Abs(x, x, all);
			Adds(x, x, -4.f, all);
			Max(excess, excess, x, all);
		}
		if constexpr (RawBeta) {
			uint32_t count = chunk_size;
			auto rows = UpdateMask<float>(count);
			DataCopy(x, beta);
			Duplicate(y, 0.f);
			Select(x, x, y, rows);
			Abs(x, x, all);
			Adds(x, x, -1.f, all);
			Max(excess, excess, x, all);
		}
		ReduceMax(excess, excess, all);
		DataCopy(tmp + 4 * tmp_slot_elems, excess, all);
	}
}

// Dispatch only this guard VF. No runtime flags cross the vector boundary.
template<bool ComputeQ, GateKind Gate, typename T>
__aicore__ inline void CheckInputs(__ubuf__ float* tmp, __ubuf__ float* gamma,
	__ubuf__ T* q, __ubuf__ T* k, __ubuf__ float* beta, float scale, __ubuf__ float* diagonal,
	RuntimeMath math)
{
	if (math.norm) {
		if (math.beta) {
			CheckAnchorsVf<ComputeQ, Gate, false, false>(tmp, gamma, q, k, beta, scale, diagonal);
		} else {
			CheckAnchorsVf<ComputeQ, Gate, false, true>(tmp, gamma, q, k, beta, scale, diagonal);
		}
	} else if (math.beta) {
		CheckAnchorsVf<ComputeQ, Gate, true, false>(tmp, gamma, q, k, beta, scale, diagonal);
	} else {
		CheckAnchorsVf<ComputeQ, Gate, true, true>(tmp, gamma, q, k, beta, scale, diagonal);
	}
}

template<bool ComputeQ, typename Policy, typename T>
__aicore__ inline void CheckAnchors(__ubuf__ float* tmp, __ubuf__ float* gamma,
	__ubuf__ T* q, __ubuf__ T* k, __ubuf__ float* beta, float scale, __ubuf__ float* diagonal,
	RuntimeMath math)
{
	if constexpr (Policy::isStatic) {
		CheckAnchorsVf<ComputeQ, Policy::gate, !Policy::normalizeQK, !Policy::sigmoidBeta>(
			tmp, gamma, q, k, beta, scale, diagonal);
	} else if (math.gate == GateKind::DirectLog) {
		CheckInputs<ComputeQ, GateKind::DirectLog>(tmp, gamma, q, k, beta, scale, diagonal, math);
	} else if (math.gate == GateKind::Softplus) {
		CheckInputs<ComputeQ, GateKind::Softplus>(tmp, gamma, q, k, beta, scale, diagonal, math);
	} else {
		CheckInputs<ComputeQ, GateKind::BoundedSigmoid>(tmp, gamma, q, k, beta, scale, diagonal, math);
	}
}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint32_t id, bool gate_f32, bool beta_f32, bool varlen, bool tail, bool ComputeQ, bool Prefetched>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_prepare_g3(__ubuf__ void *gate_sc1_ub, __ubuf__ void *gamma_ub, __ubuf__ void *beta_ub, __ubuf__ void *qq2_ub, __ubuf__ void *kk2_ub)
	{
		// if(gqkdb_cnt == 0) {
		// 	for(int i = 0; i < 2; i ++) {
		// 		wait_flag(PIPE_V, PIPE_MTE2, i);

		// 		gm_ub_single<32, 128, 2>(g_ub[id], g_gm[64*128*gqkdb_cnt + 32*128*subid]);
		// 		gm_ub_single<32, 128, 2>(q_ub[id], q_gm[64*128*gqkdb_cnt + 32*128*subid]);
		// 		gm_ub_single<32, 128, 2>(k_ub[id], k_gm[64*128*gqkdb_cnt + 32*128*subid]);
		// 		gm_ub_single<1, 32, 2>(b_ub[id], b_gm[1*64*gqkdb_cnt + 1*32*subid]);
		// 		gm_ub_single<1, 32, 4>(dt_ub[id], dt_gm[1*64*gqkdb_cnt + 1*32*subid]);

		// 		gqkdb_cnt ++;

		// 		set_flag(PIPE_MTE2, PIPE_V, i);
		// 	}
		// }

		// 尾块:本 chunk 的头内行基 = tokens_per_prepare_pair*gqkdb_cnt + chunk_size*subid(计数器推出,与流水提前量无关)
		int64_t row_base = 0;
		uint32_t valid_rows = chunk_size;
		if constexpr (Prefetched) {
			row_base = prefetched_row_base_[id];
			valid_rows = prefetched_valid_rows_[id];
			AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(id);
		} else {
			PrefetchGqkBeta<id, gate_f32, beta_f32, varlen, tail, ComputeQ>();
			row_base = prefetched_row_base_[id];
			valid_rows = prefetched_valid_rows_[id];
			AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(id);
		}

		if (valid_rows < chunk_size) {
			// Only bounded sigmoid maps -inf to a zero step. Direct steps are zero;
			// Softplus explicitly zeros the transformed tail before accumulation.
			if constexpr (gate_f32) {
				float ninf;
				*reinterpret_cast<uint32_t *>(&ninf) = Gate() == GateKind::BoundedSigmoid ? 0xFF800000u : 0u;
				AscendC::LocalTensor<float> g32_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size*key_dim);
				AscendC::Duplicate<float>(g32_t[valid_rows*key_dim], ninf, (chunk_size-valid_rows)*key_dim);
			} else {
				const uint16_t ninf_bits = Gate() == GateKind::BoundedSigmoid ? 0xFF80u : 0u;
				T ninf;
				*reinterpret_cast<uint16_t *>(&ninf) = ninf_bits;
				AscendC::LocalTensor<T> g_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size*key_dim);
				AscendC::Duplicate<T>(g_t[valid_rows*key_dim], ninf, (chunk_size-valid_rows)*key_dim);
			}
			AscendC::LocalTensor<T> q_t(AscendC::TPosition::VECCALC, KdaAddrV(q_ub[id]), chunk_size*key_dim);
			AscendC::LocalTensor<T> k_t(AscendC::TPosition::VECCALC, KdaAddrV(k_ub[id]), chunk_size*key_dim);
			if (ComputeQ || !Normalize()) {
				AscendC::Duplicate<T>(q_t[valid_rows*key_dim], (T)0, (chunk_size-valid_rows)*key_dim);
			}
			AscendC::Duplicate<T>(k_t[valid_rows*key_dim], (T)0, (chunk_size-valid_rows)*key_dim);
		}

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(id == 0 && subid == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// }
		// pipe_barrier(PIPE_ALL);

		__ubuf__ float* q_sq_sum2 = (__ubuf__ float*)tmp_ub[id];
		__ubuf__ float* k_sq_sum2 = q_sq_sum2 + tmp_slot_elems;
		if constexpr (Policy::kGuard) {
			__ubuf__ T* raw = (__ubuf__ T*)g_ub[id];
			__ubuf__ float* odd = (__ubuf__ float*)gate_sc1_ub;
			__ubuf__ float* total = (__ubuf__ float*)gamma_ub;
			__ubuf__ float* bias = (__ubuf__ float*)dt_ub;
			__ubuf__ float* beta = (__ubuf__ float*)beta_ub;
			__ubuf__ T* q = (__ubuf__ T*)q_ub[id];
			__ubuf__ T* k = (__ubuf__ T*)k_ub[id];
			const RuntimeMath math{Gate(), Normalize(), ActivateBeta()};
			if (math.gate == GateKind::DirectLog) {
				SplitSteps<GateKind::DirectLog, gate_f32>(raw, odd, bias, q_sq_sum2, total, 0.f, 0.f);
			} else if (math.gate == GateKind::Softplus) {
				if (softplus_fast_) {
					SplitSoftplusStepsFast<gate_f32>(raw, odd, bias, q_sq_sum2, total, a, softplus_alpha_, softplus_cap_, valid_rows);
				} else {
					SplitSteps<GateKind::Softplus, gate_f32>(raw, odd, bias, q_sq_sum2, total, 0.f, 0.f);
					AscendC::PipeBarrier<PIPE_V>();
					SoftplusSteps<false>((__ubuf__ float*)g_ub[id], bias, q_sq_sum2 + 2 * tmp_slot_elems, total, a, valid_rows);
					SoftplusSteps<true>(odd, bias, q_sq_sum2 + 3 * tmp_slot_elems, total + half_channels, a, valid_rows);
				}
			} else {
				SplitSteps<GateKind::BoundedSigmoid, gate_f32>(raw, odd, bias, q_sq_sum2, total, a, gate_scale);
			}
			if (math.beta) {
				PrepareBeta<beta_f32, true>(b_ub[id], beta);
			} else {
				PrepareBeta<beta_f32, false>(b_ub[id], beta);
			}
			if (valid_rows < chunk_size) {
				FixTailBetaF32(beta_ub, (float)valid_rows);
			}
			// Run CheckAnchors before NormalizeRowsFused when math.norm is true so V_S(id)
			// hides completely behind NormalizeRowsFused + StorePrepareCache.
			AscendC::PipeBarrier<PIPE_V>();
			CheckAnchors<ComputeQ, Policy>(q_sq_sum2, total, q, k, beta, queryScale, diagonal_[id], math);
			AscendC::SetFlag<AscendC::HardEvent::V_S>(id);
			if (math.norm) {
				// Fold only in the original VF. A large scale can overflow the
				// reciprocal norm even when the scaled normalized query is finite.
				NormalizeRowsFused<ComputeQ, false>(q, k, qq2_ub, kk2_ub, q_sq_sum2, diagonal_[id], epsilon, queryScale);
			}
		} else {
			// Keep the original fused preparation VF isolated from runtime math.
			__ubuf__ float *q_sq_sum = (__ubuf__ float *)tmp_ub[id];
			__ubuf__ float *k_sq_sum = (__ubuf__ float *)tmp_ub[id] + tmp_slot_elems;
			__VEC_SCOPE__{
				MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();

				{
					RegTensor<float> vreg_scale, vreg_gamma1, vreg_gamma2, vreg_dt1, vreg_dt2;

					UnalignReg ureg_q, ureg_k;

					Duplicate(vreg_scale, gate_scale);

					Duplicate(vreg_gamma1, (float)0.0);
					Duplicate(vreg_gamma2, (float)0.0);

					DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_dt1, vreg_dt2, (__ubuf__ float *)dt_ub);

					uint16_t offset_id = 0;

					for(uint16_t i = 0; i < (uint16_t)(chunk_half_rows / row_pair); i ++) {
						RegTensor<T> vreg_g1, vreg_g2, vreg_q1, vreg_q2, vreg_k1, vreg_k2;
						RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4,
							vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4, vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4;
						// DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_g1, vreg_g2, (__ubuf__ T *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2);
						if constexpr (gate_f32) {
							DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg1, vreg_gg2, (__ubuf__ float *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim));
							DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg3, vreg_gg4, (__ubuf__ float *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim) + key_dim);
						} else {
							DataCopy(vreg_g1, (__ubuf__ T *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim));
							DataCopy(vreg_g2, (__ubuf__ T *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim) + key_dim);
						}
						// DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt1, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16*4);
						// DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt2, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16*4 + 1);
						// DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_q1, vreg_q2, (__ubuf__ T *)q_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2);
						// DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_k1, vreg_k2, (__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2);
						if constexpr (ComputeQ) {
							DataCopy(vreg_q1, (__ubuf__ T *)q_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim));
							DataCopy(vreg_q2, (__ubuf__ T *)q_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim) + key_dim);
						}
						DataCopy(vreg_k1, (__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim));
						DataCopy(vreg_k2, (__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim) + key_dim);

						if constexpr (!gate_f32) {
							Cast<float, T, f2bfZero>(vreg_gg1, vreg_g1, preg_all);
							Cast<float, T, f2bfOne>(vreg_gg2, vreg_g1, preg_all);
							Cast<float, T, f2bfZero>(vreg_gg3, vreg_g2, preg_all);
							Cast<float, T, f2bfOne>(vreg_gg4, vreg_g2, preg_all);
						}

						if constexpr (ComputeQ) {
							Cast<float, T, f2bfZero>(vreg_qq1, vreg_q1, preg_all);
							Cast<float, T, f2bfOne>(vreg_qq2, vreg_q1, preg_all);
							Cast<float, T, f2bfZero>(vreg_qq3, vreg_q2, preg_all);
							Cast<float, T, f2bfOne>(vreg_qq4, vreg_q2, preg_all);
						}

						if constexpr (ComputeQ) {
							DataCopy((__ubuf__ float*)q_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_qq1, preg_all);
							DataCopy((__ubuf__ float*)q_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_qq3, preg_all);
							DataCopy((__ubuf__ float*)qq2_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_qq2, preg_all);
							DataCopy((__ubuf__ float*)qq2_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_qq4, preg_all);
						}

						Cast<float, T, f2bfZero>(vreg_kk1, vreg_k1, preg_all);
						Cast<float, T, f2bfOne>(vreg_kk2, vreg_k1, preg_all);
						Cast<float, T, f2bfZero>(vreg_kk3, vreg_k2, preg_all);
						Cast<float, T, f2bfOne>(vreg_kk4, vreg_k2, preg_all);

						DataCopy((__ubuf__ float*)k_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_kk1, preg_all);
						DataCopy((__ubuf__ float*)k_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_kk3, preg_all);
						DataCopy((__ubuf__ float*)kk2_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_kk2, preg_all);
						DataCopy((__ubuf__ float*)kk2_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_kk4, preg_all);

						Add(vreg_gg1, vreg_gg1, vreg_dt1, preg_all);
						Add(vreg_gg2, vreg_gg2, vreg_dt2, preg_all);
						Add(vreg_gg3, vreg_gg3, vreg_dt1, preg_all);
						Add(vreg_gg4, vreg_gg4, vreg_dt2, preg_all);

						if constexpr (ComputeQ) {
							Mul(vreg_qq1, vreg_qq1, vreg_qq1, preg_all);
							AscendC::Reg::MulAddDst(vreg_qq1, vreg_qq2, vreg_qq2, preg_all);
							Mul(vreg_qq3, vreg_qq3, vreg_qq3, preg_all);
							AscendC::Reg::MulAddDst(vreg_qq3, vreg_qq4, vreg_qq4, preg_all);
						}

						Muls(vreg_gg1, vreg_gg1, a, preg_all);
						Muls(vreg_gg2, vreg_gg2, a, preg_all);
						Muls(vreg_gg3, vreg_gg3, a, preg_all);
						Muls(vreg_gg4, vreg_gg4, a, preg_all);

						Exp(vreg_gg1, vreg_gg1, preg_all);
						Exp(vreg_gg2, vreg_gg2, preg_all);
						Exp(vreg_gg3, vreg_gg3, preg_all);
						Exp(vreg_gg4, vreg_gg4, preg_all);

						Mul(vreg_kk1, vreg_kk1, vreg_kk1, preg_all);
						AscendC::Reg::MulAddDst(vreg_kk1, vreg_kk2, vreg_kk2, preg_all);
						Mul(vreg_kk3, vreg_kk3, vreg_kk3, preg_all);
						AscendC::Reg::MulAddDst(vreg_kk3, vreg_kk4, vreg_kk4, preg_all);

						Adds(vreg_gg1, vreg_gg1, (float)1.0, preg_all);
						Adds(vreg_gg2, vreg_gg2, (float)1.0, preg_all);
						Adds(vreg_gg3, vreg_gg3, (float)1.0, preg_all);
						Adds(vreg_gg4, vreg_gg4, (float)1.0, preg_all);

						Div(vreg_gg1, vreg_scale, vreg_gg1, preg_all);
						Div(vreg_gg2, vreg_scale, vreg_gg2, preg_all);
						Div(vreg_gg3, vreg_scale, vreg_gg3, preg_all);
						Div(vreg_gg4, vreg_scale, vreg_gg4, preg_all);

						if constexpr (ComputeQ) {
							ReduceSum(vreg_qq1, vreg_qq1, preg_all);
							ReduceSum(vreg_qq3, vreg_qq3, preg_all);
						}

						DataCopy((__ubuf__ float *)g_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_gg1, preg_all);
						DataCopy((__ubuf__ float *)g_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_gg3, preg_all);
						DataCopy((__ubuf__ float *)gate_sc1_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_gg2, preg_all);
						DataCopy((__ubuf__ float *)gate_sc1_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_gg4, preg_all);

						ReduceSum(vreg_kk1, vreg_kk1, preg_all);
						ReduceSum(vreg_kk3, vreg_kk3, preg_all);

						if constexpr (ComputeQ) {
							DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq1, ureg_q, 1);
						}
						DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk1, ureg_k, 1);
						if constexpr (ComputeQ) {
							DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq3, ureg_q, 1);
						}
						DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk3, ureg_k, 1);

						Add(vreg_gg1, vreg_gg1, vreg_gg3, preg_all);
						Add(vreg_gg2, vreg_gg2, vreg_gg4, preg_all);
						Add(vreg_gamma1, vreg_gamma1, vreg_gg1, preg_all);
						Add(vreg_gamma2, vreg_gamma2, vreg_gg2, preg_all);

					}

					DataCopy((__ubuf__ float *)tmp_ub[id] + 2*tmp_slot_elems, vreg_gamma1, preg_all);
					DataCopy((__ubuf__ float *)tmp_ub[id] + 3*tmp_slot_elems, vreg_gamma2, preg_all);

					// vstas(ureg_q, (__ubuf__ float *&)q_sq_sum, 0, POST_UPDATE);
					// vstas(ureg_k, (__ubuf__ float *&)k_sq_sum, 0, POST_UPDATE);

					offset_id = 1;

					for(uint16_t i = 0; i < (uint16_t)(chunk_half_rows / row_pair); i ++) {
						RegTensor<T> vreg_g1, vreg_g2, vreg_q1, vreg_q2, vreg_k1, vreg_k2;
						RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4,
							vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4, vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4;
						// DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_g1, vreg_g2, (__ubuf__ T *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2);
						if constexpr (gate_f32) {
							DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg1, vreg_gg2, (__ubuf__ float *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim));
							DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg3, vreg_gg4, (__ubuf__ float *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim) + key_dim);
						} else {
							DataCopy(vreg_g1, (__ubuf__ T *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim));
							DataCopy(vreg_g2, (__ubuf__ T *)g_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim) + key_dim);
						}
						// DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt1, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16);
						// DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt2, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16 + 1);
						// DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_q1, vreg_q2, (__ubuf__ T *)q_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2);
						// DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_k1, vreg_k2, (__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2);
						if constexpr (ComputeQ) {
							DataCopy(vreg_q1, (__ubuf__ T *)q_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim));
							DataCopy(vreg_q2, (__ubuf__ T *)q_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim) + key_dim);
						}
						DataCopy(vreg_k1, (__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim));
						DataCopy(vreg_k2, (__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim) + key_dim);

						if constexpr (!gate_f32) {
							Cast<float, T, f2bfZero>(vreg_gg1, vreg_g1, preg_all);
							Cast<float, T, f2bfOne>(vreg_gg2, vreg_g1, preg_all);
							Cast<float, T, f2bfZero>(vreg_gg3, vreg_g2, preg_all);
							Cast<float, T, f2bfOne>(vreg_gg4, vreg_g2, preg_all);
						}

						if constexpr (ComputeQ) {
							Cast<float, T, f2bfZero>(vreg_qq1, vreg_q1, preg_all);
							Cast<float, T, f2bfOne>(vreg_qq2, vreg_q1, preg_all);
							Cast<float, T, f2bfZero>(vreg_qq3, vreg_q2, preg_all);
							Cast<float, T, f2bfOne>(vreg_qq4, vreg_q2, preg_all);
						}

						if constexpr (ComputeQ) {
							DataCopy((__ubuf__ float*)q_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_qq1, preg_all);
							DataCopy((__ubuf__ float*)q_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_qq3, preg_all);
							DataCopy((__ubuf__ float*)qq2_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_qq2, preg_all);
							DataCopy((__ubuf__ float*)qq2_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_qq4, preg_all);
						}

						Cast<float, T, f2bfZero>(vreg_kk1, vreg_k1, preg_all);
						Cast<float, T, f2bfOne>(vreg_kk2, vreg_k1, preg_all);
						Cast<float, T, f2bfZero>(vreg_kk3, vreg_k2, preg_all);
						Cast<float, T, f2bfOne>(vreg_kk4, vreg_k2, preg_all);

						DataCopy((__ubuf__ float*)k_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_kk1, preg_all);
						DataCopy((__ubuf__ float*)k_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_kk3, preg_all);
						DataCopy((__ubuf__ float*)kk2_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_kk2, preg_all);
						DataCopy((__ubuf__ float*)kk2_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_kk4, preg_all);

						Add(vreg_gg1, vreg_gg1, vreg_dt1, preg_all);
						Add(vreg_gg2, vreg_gg2, vreg_dt2, preg_all);
						Add(vreg_gg3, vreg_gg3, vreg_dt1, preg_all);
						Add(vreg_gg4, vreg_gg4, vreg_dt2, preg_all);

						if constexpr (ComputeQ) {
							Mul(vreg_qq1, vreg_qq1, vreg_qq1, preg_all);
							AscendC::Reg::MulAddDst(vreg_qq1, vreg_qq2, vreg_qq2, preg_all);
							Mul(vreg_qq3, vreg_qq3, vreg_qq3, preg_all);
							AscendC::Reg::MulAddDst(vreg_qq3, vreg_qq4, vreg_qq4, preg_all);
						}

						Muls(vreg_gg1, vreg_gg1, a, preg_all);
						Muls(vreg_gg2, vreg_gg2, a, preg_all);
						Muls(vreg_gg3, vreg_gg3, a, preg_all);
						Muls(vreg_gg4, vreg_gg4, a, preg_all);

						Exp(vreg_gg1, vreg_gg1, preg_all);
						Exp(vreg_gg2, vreg_gg2, preg_all);
						Exp(vreg_gg3, vreg_gg3, preg_all);
						Exp(vreg_gg4, vreg_gg4, preg_all);

						Mul(vreg_kk1, vreg_kk1, vreg_kk1, preg_all);
						AscendC::Reg::MulAddDst(vreg_kk1, vreg_kk2, vreg_kk2, preg_all);
						Mul(vreg_kk3, vreg_kk3, vreg_kk3, preg_all);
						AscendC::Reg::MulAddDst(vreg_kk3, vreg_kk4, vreg_kk4, preg_all);

						Adds(vreg_gg1, vreg_gg1, (float)1.0, preg_all);
						Adds(vreg_gg2, vreg_gg2, (float)1.0, preg_all);
						Adds(vreg_gg3, vreg_gg3, (float)1.0, preg_all);
						Adds(vreg_gg4, vreg_gg4, (float)1.0, preg_all);

						Div(vreg_gg1, vreg_scale, vreg_gg1, preg_all);
						Div(vreg_gg2, vreg_scale, vreg_gg2, preg_all);
						Div(vreg_gg3, vreg_scale, vreg_gg3, preg_all);
						Div(vreg_gg4, vreg_scale, vreg_gg4, preg_all);

						if constexpr (ComputeQ) {
							ReduceSum(vreg_qq1, vreg_qq1, preg_all);
							ReduceSum(vreg_qq3, vreg_qq3, preg_all);
						}

						DataCopy((__ubuf__ float *)g_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_gg1, preg_all);
						DataCopy((__ubuf__ float *)g_ub[id] + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_gg3, preg_all);
						DataCopy((__ubuf__ float *)gate_sc1_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels), vreg_gg2, preg_all);
						DataCopy((__ubuf__ float *)gate_sc1_ub + i*(row_pair*half_channels) + offset_id*(chunk_half_rows*half_channels) + half_channels, vreg_gg4, preg_all);

						ReduceSum(vreg_kk1, vreg_kk1, preg_all);
						ReduceSum(vreg_kk3, vreg_kk3, preg_all);

						if constexpr (ComputeQ) {
							DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq1, ureg_q, 1);
						}
						DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk1, ureg_k, 1);
						if constexpr (ComputeQ) {
							DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq3, ureg_q, 1);
						}
						DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk3, ureg_k, 1);

						Add(vreg_gg1, vreg_gg1, vreg_gg3, preg_all);
						Add(vreg_gg2, vreg_gg2, vreg_gg4, preg_all);
						Add(vreg_gamma1, vreg_gamma1, vreg_gg1, preg_all);
						Add(vreg_gamma2, vreg_gamma2, vreg_gg2, preg_all);

					}

					DataCopy((__ubuf__ float *)gamma_ub, vreg_gamma1, preg_all);
					DataCopy((__ubuf__ float *)gamma_ub + half_channels, vreg_gamma2, preg_all);

					if constexpr (ComputeQ) {
						vstas(ureg_q, (__ubuf__ float *&)q_sq_sum, 0, POST_UPDATE);
					}
					vstas(ureg_k, (__ubuf__ float *&)k_sq_sum, 0, POST_UPDATE);

					{
						RegTensor<float> vreg_qsum, vreg_ksum, vreg_bb, vreg_ones, vreg_zeros;
						Duplicate(vreg_ones, (float)1.0);
						Duplicate(vreg_zeros, (float)0.0);
						if constexpr (beta_f32) {
							DataCopy(vreg_bb, (__ubuf__ float *)b_ub[id]);
						} else {
							// bf16 位技巧:bf16 = fp32 高 16 位,零扩展装载后 <<16 即得 fp32 位模式
							DataCopy<uint16_t, LoadDist::DIST_US_B16>((RegTensor<uint16_t> &)vreg_bb, (__ubuf__ uint16_t *)b_ub[id]);
							ShiftLefts((RegTensor<uint32_t> &)vreg_bb, (RegTensor<uint32_t> &)vreg_bb, (int16_t)bits_per_16b_elem, preg_all);
						}
						FusedExpSub(vreg_bb, vreg_zeros, vreg_bb, preg_all);
						Adds(vreg_bb, vreg_bb, (float)1.0, preg_all);
						Div(vreg_bb, vreg_ones, vreg_bb, preg_all);

						LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
						DataCopy((__ubuf__ float *)beta_ub, vreg_bb, preg_all);
						if constexpr (ComputeQ) {
							DataCopy(vreg_qsum, (__ubuf__ float *)q_sq_sum2);
						}
						DataCopy(vreg_ksum, (__ubuf__ float *)k_sq_sum2);
						// rstd = 1/sqrt(sum + epsilon);
						// 两个 pass 的平方和已先行汇入 tmp_ub,此处是唯一取 rstd 的单点
						if constexpr (ComputeQ) {
							Adds(vreg_qsum, vreg_qsum, epsilon, preg_all);
						}
						Adds(vreg_ksum, vreg_ksum, epsilon, preg_all);
						if constexpr (ComputeQ) {
							Sqrt(vreg_qsum, vreg_qsum, preg_all);
						}
						Sqrt(vreg_ksum, vreg_ksum, preg_all);
						if constexpr (ComputeQ) {
							Div(vreg_qsum, vreg_ones, vreg_qsum, preg_all);
							if constexpr (FoldQueryScale) {
								Muls(vreg_qsum, vreg_qsum, queryScale, preg_all);
							}
						}
						Div(vreg_ksum, vreg_ones, vreg_ksum, preg_all);
						if constexpr (ComputeQ) {
							DataCopy((__ubuf__ float *)q_sq_sum2, vreg_qsum, preg_all);
						}
						DataCopy((__ubuf__ float *)k_sq_sum2, vreg_ksum, preg_all);
						LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
					}

					for(uint16_t i = 0; i < (uint16_t)(chunk_size / row_pair); i ++) {
						RegTensor<float> vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4, vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4;
						RegTensor<float> vreg_kn1, vreg_kn2, vreg_qn1, vreg_qn2;
						//DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_qq1, vreg_qq2, (__ubuf__ float *)q_ub[id] + i*(row_pair*half_channels));
						if constexpr (ComputeQ) {
							DataCopy(vreg_qq1, (__ubuf__ float *)q_ub[id] + i*(row_pair*half_channels));
							DataCopy(vreg_qq3, (__ubuf__ float *)q_ub[id] + i*(row_pair*half_channels) + half_channels);
							DataCopy(vreg_qq2, (__ubuf__ float *)qq2_ub + i*(row_pair*half_channels));
							DataCopy(vreg_qq4, (__ubuf__ float *)qq2_ub + i*(row_pair*half_channels) + half_channels);
						}
						//DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_qq3, vreg_qq4, (__ubuf__ float *)qq2_ub + i*(row_pair*half_channels));
						//DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_kk1, vreg_kk2, (__ubuf__ float *)k_ub[id] + i*(row_pair*half_channels));
						DataCopy(vreg_kk1, (__ubuf__ float *)k_ub[id] + i*(row_pair*half_channels));
						DataCopy(vreg_kk3, (__ubuf__ float *)k_ub[id] + i*(row_pair*half_channels) + half_channels);
						DataCopy(vreg_kk2, (__ubuf__ float *)kk2_ub + i*(row_pair*half_channels));
						DataCopy(vreg_kk4, (__ubuf__ float *)kk2_ub + i*(row_pair*half_channels) + half_channels);
						//DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_kk3, vreg_kk4, (__ubuf__ float *)kk2_ub + i*(row_pair*half_channels));

						if constexpr (ComputeQ) {
							DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_qn1, (__ubuf__ float *)q_sq_sum2 + i*row_pair);
							DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_qn2, (__ubuf__ float *)q_sq_sum2 + i*row_pair + 1);
						}
						DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_kn1, (__ubuf__ float *)k_sq_sum2 + i*row_pair);
						DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_kn2, (__ubuf__ float *)k_sq_sum2 + i*row_pair + 1);

						if constexpr (ComputeQ) {
							Mul(vreg_qq1, vreg_qq1, vreg_qn1, preg_all);
							Mul(vreg_qq2, vreg_qq2, vreg_qn1, preg_all);
							Mul(vreg_qq3, vreg_qq3, vreg_qn2, preg_all);
							Mul(vreg_qq4, vreg_qq4, vreg_qn2, preg_all);
						}

						Mul(vreg_kk1, vreg_kk1, vreg_kn1, preg_all);
						Mul(vreg_kk2, vreg_kk2, vreg_kn1, preg_all);
						Mul(vreg_kk3, vreg_kk3, vreg_kn2, preg_all);
						Mul(vreg_kk4, vreg_kk4, vreg_kn2, preg_all);

						if constexpr (ComputeQ) {
							Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qq1, vreg_qq1, preg_all);
							Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_qq2, vreg_qq2, preg_all);
							Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qq3, vreg_qq3, preg_all);
							Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_qq4, vreg_qq4, preg_all);
						}

						if constexpr (ComputeQ) {
							Or((RegTensor<uint16_t>&)vreg_qq1, (RegTensor<uint16_t>&)vreg_qq1, (RegTensor<uint16_t>&)vreg_qq2, preg_all);
							Or((RegTensor<uint16_t>&)vreg_qq3, (RegTensor<uint16_t>&)vreg_qq3, (RegTensor<uint16_t>&)vreg_qq4, preg_all);
						}

						Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kk1, vreg_kk1, preg_all);
						Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_kk2, vreg_kk2, preg_all);
						Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kk3, vreg_kk3, preg_all);
						Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_kk4, vreg_kk4, preg_all);

						Or((RegTensor<uint16_t>&)vreg_kk1, (RegTensor<uint16_t>&)vreg_kk1, (RegTensor<uint16_t>&)vreg_kk2, preg_all);
						Or((RegTensor<uint16_t>&)vreg_kk3, (RegTensor<uint16_t>&)vreg_kk3, (RegTensor<uint16_t>&)vreg_kk4, preg_all);

						if constexpr (ComputeQ) {
							DataCopy((__ubuf__ T *)q_ub[id] + i*(row_pair*key_dim), (RegTensor<T> &)vreg_qq1, preg_all);
							DataCopy((__ubuf__ T *)q_ub[id] + i*(row_pair*key_dim) + key_dim, (RegTensor<T> &)vreg_qq3, preg_all);
						}
						DataCopy((__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim), (RegTensor<T> &)vreg_kk1, preg_all);
						DataCopy((__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) + key_dim, (RegTensor<T> &)vreg_kk3, preg_all);
					}
				}
			}
		}
		if constexpr (!Policy::kGuard) {
			if (valid_rows < chunk_size) {
				FixTailBetaF32(beta_ub, (float)valid_rows);
			}
		}
		if constexpr (ComputeQ && !FoldQueryScale) {
			if constexpr (!Policy::kGuard) {
				if ((prepare_cache_.qHat != nullptr || prepare_cache_.betaEff != nullptr) && valid_rows != 0) {
					StorePrepareCache(row_base, valid_rows, q_ub[id], k_ub[id], q_sq_sum2, k_sq_sum2, beta_ub);
				}
			} else if (has_prepare_cache_ && valid_rows != 0) {
				StorePrepareCache(row_base, valid_rows, q_ub[id], k_ub[id], q_sq_sum2, k_sq_sum2, beta_ub);
			}
		}
	}

// Repair only this lane. Score images occupy the Kminus slot until their
// private GM write drains. A zero operand keeps all normal Cube events live.
template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint32_t Bank, bool ComputeQ>
__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::RepairFactors(
	__ubuf__ void* qPlus, __ubuf__ void* qPlusB, __ubuf__ void* kPlus, __ubuf__ void* kPlusB,
	__ubuf__ void* kMinus, __ubuf__ void* kRes, __ubuf__ void* odd, __ubuf__ void* gamma, bool save)
{
	constexpr uint32_t matrix = chunk_size * chunk_size;
	static_assert(2 * matrix * sizeof(float) == kRepairBankBytes);
	__ubuf__ float* evenStep = (__ubuf__ float*)g_ub[Bank];
	__ubuf__ float* oddStep = (__ubuf__ float*)odd;
	__ubuf__ T* keys = (__ubuf__ T*)k_ub[Bank];
	__ubuf__ T* queries = (__ubuf__ T*)q_ub[Bank];
	__ubuf__ float* scores = (__ubuf__ float*)kMinus;
	// Before physical factors are packed, Kplus has room for two FP32
	// Chunk32 matrices. Stream the dot products there in descending j order.
	static_assert(2 * matrix * sizeof(float) <= chunk_size * key_dim * sizeof(T));
	__ubuf__ float* reverse = (__ubuf__ float*)kPlus;
	const uint16_t valid = prefetched_valid_rows_[Bank];
	const float scale = queryScale;
	auto image = Ub(KdaAddrV(kMinus)).template ReinterpretCast<float>();
	AscendC::Duplicate(image, 0.f, 2 * matrix);
	AscendC::PipeBarrier<PIPE_V>();
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		for (uint16_t i = 0; i < valid; ++i) {
			RegTensor<T> row;
			RegTensor<float> ke, ko, qe, qo, se, so;
			DataCopy(row, keys + i * key_dim);
			Cast<float, T, bf2fZero>(ke, row, all);
			Cast<float, T, bf2fOne>(ko, row, all);
			if constexpr (ComputeQ) {
				DataCopy(row, queries + i * key_dim);
				Cast<float, T, bf2fZero>(qe, row, all);
				Cast<float, T, bf2fOne>(qo, row, all);
				if constexpr (!FoldQueryScale || Policy::kGuard) {
					Muls(qe, qe, scale, all);
					Muls(qo, qo, scale, all);
				}
			}
			Duplicate(se, 0.f);
			Duplicate(so, 0.f);
			UnalignReg kkStore, qkStore;
			__ubuf__ float* kk = reverse + i * chunk_size;
			__ubuf__ float* qk = kk + matrix;
			const uint16_t nCount = static_cast<uint16_t>(i + 1U);
			for (uint16_t n = 0; n < nCount; ++n) {
				const uint16_t j = i - n;
				RegTensor<float> we, wo, x, y;
				DataCopy(row, keys + j * key_dim);
				Cast<float, T, bf2fZero>(we, row, all);
				Cast<float, T, bf2fOne>(wo, row, all);
				Exp(x, se, all);
				Exp(y, so, all);
				Mul(we, we, x, all);
				Mul(wo, wo, y, all);
				Mul(x, ke, we, all);
				AscendC::Reg::MulAddDst(x, ko, wo, all);
				ReduceSum(x, x, all);
				DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(kk, x, kkStore, 1);
				if constexpr (ComputeQ) {
					Mul(y, qe, we, all);
					AscendC::Reg::MulAddDst(y, qo, wo, all);
					ReduceSum(y, y, all);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(qk, y, qkStore, 1);
				}
				// Exclusive interval (j,i]. Never subtract rounded prefixes.
				DataCopy(x, evenStep + j * half_channels);
				DataCopy(y, oddStep + j * half_channels);
				Add(se, se, x, all);
				Add(so, so, y, all);
			}
			vstas(kkStore, kk, 0, POST_UPDATE);
			if constexpr (ComputeQ) {
				vstas(qkStore, qk, 0, POST_UPDATE);
			}
		}
	}
	AscendC::PipeBarrier<PIPE_V>();
	// Flush each contiguous NZ row from its 64-byte-aligned start. The
	// pre-zeroed upper triangle and invalid rows are never read from scratch.
	__VEC_SCOPE__ {
		for (uint16_t i = 0; i < valid; ++i) {
			const uint16_t blockCount = static_cast<uint16_t>(i / fractal_len + 1U);
			for (uint16_t block = 0; block < blockCount; ++block) {
				const uint16_t first = block * fractal_len;
				const uint32_t nz = (block * chunk_size + i) * fractal_len;
				__ubuf__ float* kk = scores + nz;
				__ubuf__ float* qk = kk + matrix;
				UnalignReg kkStore, qkStore;
				const uint16_t rem = static_cast<uint16_t>(i + 1U - first);
				const uint16_t colCount = rem < fractal_len ? rem : static_cast<uint16_t>(fractal_len);
				for (uint16_t col = 0; col < colCount; ++col) {
					const uint32_t src = i * chunk_size + (i - first - col);
					RegTensor<float> dot;
					DataCopy<float, LoadDist::DIST_BRC_B32>(dot, reverse + src);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(kk, dot, kkStore, 1);
					if constexpr (ComputeQ) {
						DataCopy<float, LoadDist::DIST_BRC_B32>(dot, reverse + matrix + src);
						DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(qk, dot, qkStore, 1);
					}
				}
				vstas(kkStore, kk, 0, POST_UPDATE);
				if constexpr (ComputeQ) {
					vstas(qkStore, qk, 0, POST_UPDATE);
				}
			}
		}
	}
	AscendC::GlobalTensor<float> staging;
	staging.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(repair_) +
		((coreid * 2U + subid) * 2U + Bank) * 2U * matrix);
	AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(7);
	AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(7);
	AscendC::DataCopy(staging, image, 2 * matrix);
	AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
	AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
	AscendC::Duplicate(image, 0.f, (chunk_size + 1) * key_dim / 2);
	AscendC::Duplicate(Ub(KdaAddrV(kPlusB)).template ReinterpretCast<float>(), 0.f,
		(chunk_half_rows + 1) * key_dim / 2);
	if constexpr (ComputeQ) {
		AscendC::Duplicate(Ub(KdaAddrV(qPlusB)).template ReinterpretCast<float>(), 0.f,
			(chunk_half_rows + 1) * key_dim / 2);
	}

	// Reverse exclusive suffix first, before the forward pass may export gk
	// in place. Padded rows have zero steps and zero Q/K.
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		RegTensor<float> se, so;
		Duplicate(se, 0.f);
		Duplicate(so, 0.f);
		for (uint16_t n = 0; n < chunk_size; ++n) {
			const uint16_t j = chunk_size - 1 - n;
			RegTensor<T> row, lo, hi;
			RegTensor<float> x, y, e, o;
			DataCopy(row, keys + j * key_dim);
			Cast<float, T, bf2fZero>(x, row, all);
			Cast<float, T, bf2fOne>(y, row, all);
			Exp(e, se, all);
			Exp(o, so, all);
			Mul(x, x, e, all);
			Mul(y, y, o, all);
			Cast<T, float, f2bfZero>(lo, x, all);
			Cast<T, float, f2bfOne>(hi, y, all);
			Or((RegTensor<uint16_t>&)row, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
			DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
				(__ubuf__ T*)kRes + j * block_elems_16b, row, 33, all);
			DataCopy(x, evenStep + j * half_channels);
			DataCopy(y, oddStep + j * half_channels);
			Add(se, se, x, all);
			Add(so, so, y, all);
		}
	}
	AscendC::PipeBarrier<PIPE_V>();
	__VEC_SCOPE__ {
		MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
		RegTensor<float> se, so, e, o, lowest;
		Duplicate(se, 0.f);
		Duplicate(so, 0.f);
		Duplicate(lowest, -3.402823466e38f);
		for (uint16_t i = 0; i < chunk_size; ++i) {
			RegTensor<float> x, y;
			DataCopy(x, evenStep + i * half_channels);
			DataCopy(y, oddStep + i * half_channels);
			Add(se, se, x, all);
			Add(so, so, y, all);
			if (save) {
				// Only saturate unrepresentable cache prefixes, never the input steps.
				Max(x, se, lowest, all);
				Max(y, so, lowest, all);
				DataCopy(evenStep + i * half_channels, x, all);
				DataCopy(oddStep + i * half_channels, y, all);
			}
			Exp(e, se, all);
			Exp(o, so, all);
			RegTensor<T> row, lo, hi;
			DataCopy(row, keys + i * key_dim);
			Cast<float, T, bf2fZero>(x, row, all);
			Cast<float, T, bf2fOne>(y, row, all);
			Mul(x, x, e, all);
			Mul(y, y, o, all);
			Cast<T, float, f2bfZero>(lo, x, all);
			Cast<T, float, f2bfOne>(hi, y, all);
			Or((RegTensor<uint16_t>&)row, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
			DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
				(__ubuf__ T*)kPlus + i * block_elems_16b, row, 33, all);
			if constexpr (ComputeQ) {
				DataCopy(row, queries + i * key_dim);
				Cast<float, T, bf2fZero>(x, row, all);
				Cast<float, T, bf2fOne>(y, row, all);
				if constexpr (!FoldQueryScale || Policy::kGuard) {
					Muls(x, x, scale, all);
					Muls(y, y, scale, all);
				}
				Mul(x, x, e, all);
				Mul(y, y, o, all);
				Cast<T, float, f2bfZero>(lo, x, all);
				Cast<T, float, f2bfOne>(hi, y, all);
				Or((RegTensor<uint16_t>&)row, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
					(__ubuf__ T*)qPlus + i * block_elems_16b, row, 33, all);
			}
		}
		DataCopy<float, StoreDist::DIST_INTLV_B32>((__ubuf__ float*)gamma, e, o, all);
	}
}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::RestoreScores(
	uint32_t bank, uint32_t kk, uint32_t qk, bool computeQ)
{
	if constexpr (Policy::kGuard) {
		if (repaired_[bank]) {
			// The caller has acquired both FIX completions on V. Drain before MTE2
			// overwrites the placeholders, then publish the restored NZ tiles to V.
			AscendC::PipeBarrier<PIPE_ALL>();
			constexpr uint32_t matrix = chunk_size * chunk_size;
			AscendC::GlobalTensor<float> staging;
			staging.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(repair_) +
				((coreid * 2U + subid) * 2U + bank) * 2U * matrix);
			AscendC::DataCopy(Ub(kk).template ReinterpretCast<float>(), staging, matrix);
			if (computeQ) {
				AscendC::DataCopy(Ub(qk).template ReinterpretCast<float>(), staging[matrix], matrix);
			}
			AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
			AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
		}
		if (computeQ) {
			__ubuf__ float* dst = (__ubuf__ float*)Ub(qk).GetPhyAddr();
			__ubuf__ float* diag = diagonal_[bank];
			__ubuf__ float* eye = (__ubuf__ float*)identity;
			__VEC_SCOPE__ {
				MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
				RegTensor<float> zero;
				Duplicate(zero, 0.f);
				// Each diagonal NZ tile is 16x16. Expand eight row values into
				// two registers and replace only the identity lanes.
				for (uint16_t h = 0; h < 2; ++h) {
					for (uint16_t j = 0; j < 2; ++j) {
						const uint32_t nz = h * 768U + j * 128U;
						RegTensor<float> d0, d1, v0, v1, id0, id1;
						MaskReg m0, m1;
						DataCopy<float, LoadDist::DIST_E2B_B32>(d0, diag + h * 16 + j * 8);
						Interleave(d0, d1, d0, d0);
						DataCopy(id0, eye + j * 128);
						DataCopy(id1, eye + j * 128 + 64);
						Compare<float, CMPMODE::GT>(m0, id0, zero, all);
						Compare<float, CMPMODE::GT>(m1, id1, zero, all);
						DataCopy(v0, dst + nz);
						DataCopy(v1, dst + nz + 64);
						Select(v0, d0, v0, m0);
						Select(v1, d1, v1, m1);
						DataCopy(dst + nz, v0, all);
						DataCopy(dst + nz + 64, v1, all);
					}
				}
			}
			AscendC::PipeBarrier<PIPE_V>();
		}
	}
}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint32_t id, bool ComputeQ, bool kSave, bool kSaveFast>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_prepare_qplus_kplus_kminus_kres_loop(__ubuf__ void *qplus_ub, __ubuf__ void *qplusb_ub, __ubuf__ void *kplus_ub, __ubuf__ void *kplusb_ub,
		__ubuf__ void *kminus_ub, __ubuf__ void *kres_ub, __ubuf__ void *gate_sc_ub, __ubuf__ void *gamma_ub)
	{
		const float scale = queryScale;
		__VEC_SCOPE__{
			RegTensor<float> vreg_gs1, vreg_gs2, vreg_gss3, vreg_gss4, vreg_ngs1_exp, vreg_ngs2_exp, vreg_ngss3_exp, vreg_ngss4_exp;
			RegTensor<float> vreg_gamma_exp2, vreg_gamma_exp3, vreg_zero, vreg_gs3, vreg_gs4;
			RegTensor<float> vreg_gamma_exp1_f32_low, vreg_gamma_exp1_f32_high;

			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();

			Duplicate(vreg_zero, (float)0.0);
			Duplicate(vreg_gs1, (float)0.0);
			Duplicate(vreg_gs2, (float)0.0);
			Duplicate(vreg_gss3, (float)0.0);
			Duplicate(vreg_gss4, (float)0.0);

			{
				DataCopy(vreg_gs3, (__ubuf__ float *)tmp_ub[id] + 2*tmp_slot_elems);
				DataCopy(vreg_gs4, (__ubuf__ float *)tmp_ub[id] + 3*tmp_slot_elems);
				Exp(vreg_gamma_exp1_f32_low, vreg_gs3, preg_all);
				Exp(vreg_gamma_exp1_f32_high, vreg_gs4, preg_all);

				DataCopy(vreg_gamma_exp2, (__ubuf__ float *)gamma_ub);
				DataCopy(vreg_gamma_exp3, (__ubuf__ float *)gamma_ub + half_channels);

				Exp(vreg_ngss3_exp, vreg_gamma_exp2, preg_all);
				Exp(vreg_ngss4_exp, vreg_gamma_exp3, preg_all);
				Interleave((RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp, (RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp);

				DataCopy((__ubuf__ float *)gamma_ub, vreg_ngss3_exp, preg_all);
				DataCopy((__ubuf__ float *)gamma_ub + half_channels, vreg_ngss4_exp, preg_all);

				FusedExpSub(vreg_gamma_exp2, vreg_gamma_exp2, vreg_gs3, preg_all);
				FusedExpSub(vreg_gamma_exp3, vreg_gamma_exp3, vreg_gs4, preg_all);

			}

			for(uint16_t i = 0; i < (uint16_t)chunk_half_rows; i ++) {
				RegTensor<T> vreg_kk1, vreg_kk2, vreg_qq1, vreg_qq2;
				RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4;
				RegTensor<float> vreg_gs1_exp, vreg_gs2_exp, vreg_gss3_exp, vreg_gss4_exp;
				RegTensor<float> vreg_kk1_f32_low, vreg_kk1_f32_high;
				RegTensor<float> vreg_kk2_f32_low, vreg_kk2_f32_high;
				RegTensor<float> vreg_qq1_f32_low, vreg_qq1_f32_high;
				RegTensor<float> vreg_qq2_f32_low, vreg_qq2_f32_high;
				DataCopy(vreg_kk1, (__ubuf__ T *)k_ub[id] + i*key_dim);
				DataCopy(vreg_kk2, (__ubuf__ T *)k_ub[id] + i*key_dim + chunk_half_rows*key_dim);

				Cast<float, T, bf2fZero>(vreg_kk1_f32_low, vreg_kk1, preg_all);
				Cast<float, T, bf2fOne>(vreg_kk1_f32_high, vreg_kk1, preg_all);
				Cast<float, T, bf2fZero>(vreg_kk2_f32_low, vreg_kk2, preg_all);
				Cast<float, T, bf2fOne>(vreg_kk2_f32_high, vreg_kk2, preg_all);

				DataCopy(vreg_gg1, (__ubuf__ float *)g_ub[id] + i*half_channels);
				DataCopy(vreg_gg2, (__ubuf__ float *)gate_sc_ub + i*half_channels);
				DataCopy(vreg_gg3, (__ubuf__ float *)g_ub[id] + i*half_channels + chunk_half_rows*half_channels);
				DataCopy(vreg_gg4, (__ubuf__ float *)gate_sc_ub + i*half_channels + chunk_half_rows*half_channels);

				Add(vreg_gs1, vreg_gg1, vreg_gs1, preg_all);
				Add(vreg_gs2, vreg_gg2, vreg_gs2, preg_all);
				Add(vreg_gss3, vreg_gg3, vreg_gss3, preg_all);
				Add(vreg_gss4, vreg_gg4, vreg_gss4, preg_all);

				if constexpr (kSave) {
					__ubuf__ float * even = (__ubuf__ float *)g_ub[id] + i * half_channels;
					__ubuf__ float * odd = (__ubuf__ float *)gate_sc_ub + i * half_channels;
					DataCopy(even, vreg_gs1, preg_all);
					DataCopy(odd, vreg_gs2, preg_all);
					// Wave 72A: Reuse register-resident vreg_gs3/vreg_gs4 (saves 32 UB loads/chunk).
					Add(vreg_gg3, vreg_gss3, vreg_gs3, preg_all);
					Add(vreg_gg4, vreg_gss4, vreg_gs4, preg_all);
					DataCopy(even + chunk_half_rows * half_channels, vreg_gg3, preg_all);
					DataCopy(odd + chunk_half_rows * half_channels, vreg_gg4, preg_all);
				}

				FusedExpSub(vreg_ngs1_exp, vreg_zero, vreg_gs1, preg_all);
				FusedExpSub(vreg_ngs2_exp, vreg_zero, vreg_gs2, preg_all);
				FusedExpSub(vreg_ngss3_exp, vreg_zero, vreg_gss3, preg_all);
				FusedExpSub(vreg_ngss4_exp, vreg_zero, vreg_gss4, preg_all);
				Exp(vreg_gs1_exp, vreg_gs1, preg_all);
				Exp(vreg_gs2_exp, vreg_gs2, preg_all);
				//Exp(vreg_gs3, vreg_gs3, preg_all);
				//Exp(vreg_gs4, vreg_gs4, preg_all);
				Exp(vreg_gss3_exp, vreg_gss3, preg_all);
				Exp(vreg_gss4_exp, vreg_gss4, preg_all);

				// kMinus/kRes 与 qPlus/kPlus 的全部中间计算均保持 FP32。
				Mul(vreg_gg1, vreg_kk1_f32_low, vreg_ngs1_exp, preg_all);
				Mul(vreg_gg3, vreg_kk1_f32_high, vreg_ngs2_exp, preg_all);
				Mul(vreg_gg2, vreg_kk2_f32_low, vreg_ngss3_exp, preg_all);
				Mul(vreg_gg4, vreg_kk2_f32_high, vreg_ngss4_exp, preg_all);

				RegTensor<float> vreg_kres1_f32_low, vreg_kres1_f32_high;
				RegTensor<float> vreg_kres2_f32_low, vreg_kres2_f32_high;
				Mul(vreg_kres1_f32_low, vreg_gg1, vreg_gamma_exp1_f32_low, preg_all);
				Mul(vreg_kres1_f32_high, vreg_gg3, vreg_gamma_exp1_f32_high, preg_all);
				Mul(vreg_kres1_f32_low, vreg_kres1_f32_low, vreg_gamma_exp2, preg_all);
				Mul(vreg_kres1_f32_high, vreg_kres1_f32_high, vreg_gamma_exp3, preg_all);
				Mul(vreg_kres2_f32_low, vreg_gg2, vreg_gamma_exp2, preg_all);
				Mul(vreg_kres2_f32_high, vreg_gg4, vreg_gamma_exp3, preg_all);

				RegTensor<T> vreg_pack;
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kminus_ub + i*block_elems_16b, vreg_pack, 33, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kminus_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);

				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kres1_f32_high, vreg_kres1_f32_high, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kres1_f32_low, vreg_kres1_f32_low, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_kres1_f32_low, (RegTensor<uint16_t> &)vreg_kres1_f32_high, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub + i*block_elems_16b, vreg_pack, 33, preg_all);
				if constexpr (kSaveFast) {
					DataCopy((__ubuf__ T *)k_ub[id] + i*key_dim, vreg_pack, preg_all);
				}
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kres2_f32_high, vreg_kres2_f32_high, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kres2_f32_low, vreg_kres2_f32_low, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_kres2_f32_low, (RegTensor<uint16_t> &)vreg_kres2_f32_high, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);
				if constexpr (kSaveFast) {
					DataCopy((__ubuf__ T *)k_ub[id] + i*key_dim + chunk_half_rows*key_dim, vreg_pack, preg_all);
				}

				// 前半 kPlus。
				Mul(vreg_gg1, vreg_kk1_f32_low, vreg_gs1_exp, preg_all);
				Mul(vreg_gg3, vreg_kk1_f32_high, vreg_gs2_exp, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplus_ub + i*block_elems_16b, vreg_pack, 33, preg_all);

				// 后半先保留 kPlusB，再乘 anchor 得到 kPlus。
				Mul(vreg_gg1, vreg_kk2_f32_low, vreg_gss3_exp, preg_all);
				Mul(vreg_gg3, vreg_kk2_f32_high, vreg_gss4_exp, preg_all);
				Mul(vreg_gg2, vreg_gg1, vreg_gamma_exp1_f32_low, preg_all);
				Mul(vreg_gg4, vreg_gg3, vreg_gamma_exp1_f32_high, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplusb_ub + i*block_elems_16b, vreg_pack, 17, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplus_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);

				if constexpr (ComputeQ) {
					// k 全部写回后再处理 q，缩短 FP32 寄存器跨 Stage 的生命周期。
					DataCopy(vreg_qq1, (__ubuf__ T *)q_ub[id] + i*key_dim);
					DataCopy(vreg_qq2, (__ubuf__ T *)q_ub[id] + i*key_dim + chunk_half_rows*key_dim);
					Cast<float, T, bf2fZero>(vreg_qq1_f32_low, vreg_qq1, preg_all);
					Cast<float, T, bf2fOne>(vreg_qq1_f32_high, vreg_qq1, preg_all);
					Cast<float, T, bf2fZero>(vreg_qq2_f32_low, vreg_qq2, preg_all);
					Cast<float, T, bf2fOne>(vreg_qq2_f32_high, vreg_qq2, preg_all);
					if constexpr (!FoldQueryScale || Policy::kGuard) {
						Muls(vreg_qq1_f32_low, vreg_qq1_f32_low, scale, preg_all);
						Muls(vreg_qq1_f32_high, vreg_qq1_f32_high, scale, preg_all);
						Muls(vreg_qq2_f32_low, vreg_qq2_f32_low, scale, preg_all);
						Muls(vreg_qq2_f32_high, vreg_qq2_f32_high, scale, preg_all);
					}

					Mul(vreg_gg1, vreg_qq1_f32_low, vreg_gs1_exp, preg_all);
					Mul(vreg_gg3, vreg_qq1_f32_high, vreg_gs2_exp, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
					Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
					Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
					DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplus_ub + i*block_elems_16b, vreg_pack, 33, preg_all);
					if constexpr (kSaveFast) {
						DataCopy((__ubuf__ T *)q_ub[id] + i*key_dim, vreg_pack, preg_all);
					}

					Mul(vreg_gg1, vreg_qq2_f32_low, vreg_gss3_exp, preg_all);
					Mul(vreg_gg3, vreg_qq2_f32_high, vreg_gss4_exp, preg_all);
					Mul(vreg_gg2, vreg_gg1, vreg_gamma_exp1_f32_low, preg_all);
					Mul(vreg_gg4, vreg_gg3, vreg_gamma_exp1_f32_high, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
					Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
					Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
					DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplusb_ub + i*block_elems_16b, vreg_pack, 17, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
					Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
					Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4, preg_all);
					DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplus_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);
					if constexpr (kSaveFast) {
						DataCopy((__ubuf__ T *)q_ub[id] + i*key_dim + chunk_half_rows*key_dim, vreg_pack, preg_all);
					}
				}
			}
			if constexpr (!kSaveFast) {
				// T=1:kRes 因子恒为 2^(γ−G)=2^0=1(γ≡G),行 0 直接写归一化 k
				// (其余行乘的 v_new 恒 0,无需处理)。
				if (seq_len == 1 && !task_empty && subid == 0) {
					RegTensor<T> vreg_k0;
					DataCopy(vreg_k0, (__ubuf__ T *)k_ub[id]);
					DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub, vreg_k0, 33, preg_all);
				}
			}
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint32_t id, bool ComputeQ>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_prepare_qplus_kplus_kminus_kres(__ubuf__ void *qplus_ub, __ubuf__ void *qplusb_ub, __ubuf__ void *kplus_ub, __ubuf__ void *kplusb_ub,
		__ubuf__ void *kminus_ub, __ubuf__ void *kres_ub, __ubuf__ void *gate_sc_ub, __ubuf__ void *gamma_ub,
		uint64_t row)
	{
		const bool save = ComputeQ && activation_cache_.gk != nullptr && row < seq_len;
		const bool saveFast = save && (seq_len > 1);
		if constexpr (Policy::kGuard) {
			AscendC::WaitFlag<AscendC::HardEvent::V_S>(id);
			auto tmp = Ub(KdaAddrV(tmp_ub[id])).template ReinterpretCast<float>();
			repaired_[id] = !(tmp.GetValue(4 * tmp_slot_elems) <= 0.f);
			if (repaired_[id]) {
				RepairFactors<id, ComputeQ>(qplus_ub, qplusb_ub, kplus_ub, kplusb_ub,
					kminus_ub, kres_ub, gate_sc_ub, gamma_ub, save);
				if (save) {
					StoreActivationCache(row, g_ub[id], gate_sc_ub, qplus_ub, kres_ub);
				}
				AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(id);
				return;
			}
		}

		// Wave 72A: Template-hoist save/saveFast outside the 16-row vector loop to restore VLOOPV2_V310.
		if constexpr (ComputeQ) {
			if (saveFast) {
				vec_prepare_qplus_kplus_kminus_kres_loop<id, true, true, true>(
					qplus_ub, qplusb_ub, kplus_ub, kplusb_ub, kminus_ub, kres_ub, gate_sc_ub, gamma_ub);
			} else if (save) {
				vec_prepare_qplus_kplus_kminus_kres_loop<id, true, true, false>(
					qplus_ub, qplusb_ub, kplus_ub, kplusb_ub, kminus_ub, kres_ub, gate_sc_ub, gamma_ub);
			} else {
				vec_prepare_qplus_kplus_kminus_kres_loop<id, true, false, false>(
					qplus_ub, qplusb_ub, kplus_ub, kplusb_ub, kminus_ub, kres_ub, gate_sc_ub, gamma_ub);
			}
		} else {
			vec_prepare_qplus_kplus_kminus_kres_loop<id, false, false, false>(
				qplus_ub, qplusb_ub, kplus_ub, kplusb_ub, kminus_ub, kres_ub, gate_sc_ub, gamma_ub);
		}

		if (save) {
			StoreActivationCache(row, g_ub[id], gate_sc_ub, qplus_ub, kres_ub, saveFast, q_ub[id], k_ub[id]);
		}
		AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(id);

		// if(gqkdb_cnt < group_count*2) {
		// 	wait_flag(PIPE_V, PIPE_MTE2, id);

		// 	gm_ub_single<32, 128, 2>(g_ub[id], g_gm[64*128*gqkdb_cnt + 32*128*subid]);
		// 	gm_ub_single<32, 128, 2>(q_ub[id], q_gm[64*128*gqkdb_cnt + 32*128*subid]);
		// 	gm_ub_single<32, 128, 2>(k_ub[id], k_gm[64*128*gqkdb_cnt + 32*128*subid]);
		// 	gm_ub_single<1, 32, 2>(b_ub[id], b_gm[1*64*gqkdb_cnt + 1*32*subid]);
		// 	gm_ub_single<1, 32, 4>(dt_ub[id], dt_gm[1*64*gqkdb_cnt + 1*32*subid]);

		// 	gqkdb_cnt ++;

		// 	set_flag(PIPE_MTE2, PIPE_V, id);
		// }

	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	template<bool ComputeQ>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_tril(__ubuf__ void *masked_qk_ub, __ubuf__ void *l_ub, __ubuf__ void *kplus_kminus_ub, __ubuf__ void *qplus_kminus_ub, __ubuf__ void *beta_ub)
	{
		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 1 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<64,16,4>(tmp_gm, kplus_kminus_ub);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// 	arrive_cnt ++;
		// }
		// pipe_barrier(PIPE_ALL);

		// T=1:qk 配对路径的 gate 因子恒相消(Aqk = qPlus·kMinusᵀ 与 gate 无关),
		// 用归一化裸 q/k 重算 score[0,0] 覆写 fp32 GEMM 结果。归一化 q/k 在
		// q_ub/k_ub(prepare_g3 写回,行 0 在 subid 0);scale 乘进 BF16(qn·scale)。
		if constexpr (!Policy::kGuard && !FoldQueryScale) if (ComputeQ && seq_len == 1 && !task_empty && subid == 0) {
			__VEC_SCOPE__{
				MaskReg preg_all0 = CreateMask<uint16_t, MaskPattern::ALL>();
				const float scale0 = queryScale;
				RegTensor<float> vreg_scale0, vreg_q0l, vreg_q0h, vreg_k0l, vreg_k0h;
				RegTensor<T> vreg_q0, vreg_k0;
				Duplicate(vreg_scale0, scale0);
				DataCopy(vreg_q0, (__ubuf__ T *)q_ub[0]);   // 行 0:归一化 bf16
				DataCopy(vreg_k0, (__ubuf__ T *)k_ub[0]);
				Cast<float, T, bf2fZero>(vreg_q0l, vreg_q0, preg_all0);
				Cast<float, T, bf2fOne >(vreg_q0h, vreg_q0, preg_all0);
				Cast<float, T, bf2fZero>(vreg_k0l, vreg_k0, preg_all0);
				Cast<float, T, bf2fOne >(vreg_k0h, vreg_k0, preg_all0);
				Mul(vreg_q0l, vreg_q0l, vreg_scale0, preg_all0);
				Mul(vreg_q0h, vreg_q0h, vreg_scale0, preg_all0);
				// BF16(qn·scale) 往返:与 qPlus 同一舍入位置
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_q0l, vreg_q0l, preg_all0);
				Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_q0h, vreg_q0h, preg_all0);
				Or((RegTensor<uint16_t> &)vreg_q0, (RegTensor<uint16_t> &)vreg_q0l, (RegTensor<uint16_t> &)vreg_q0h, preg_all0);
				Cast<float, T, bf2fZero>(vreg_q0l, vreg_q0, preg_all0);
				Cast<float, T, bf2fOne >(vreg_q0h, vreg_q0, preg_all0);
				// fp32 点积,与 GEMM 的 L0C fp32 累加语义一致
				Mul(vreg_q0l, vreg_q0l, vreg_k0l, preg_all0);
				Mul(vreg_q0h, vreg_q0h, vreg_k0h, preg_all0);
				Add(vreg_q0l, vreg_q0l, vreg_q0h, preg_all0);
				ReduceSum(vreg_q0l, vreg_q0l, preg_all0);
				// 覆写 fp32 score[0,0](fractal 首元素,lane 0),后续 mask/cast 走原路径
				RegTensor<float> vreg_m0, vreg_idx0, vreg_one0;
				MaskReg preg_lane0;
				DataCopy(vreg_m0, (__ubuf__ float *)qplus_kminus_ub);
				Duplicate(vreg_one0, (float)1.0);
				Arange(vreg_idx0, 0.0f);
				Compare<float, CMPMODE::LT>(preg_lane0, vreg_idx0, vreg_one0, preg_all0);
				Select(vreg_m0, vreg_q0l, vreg_m0, preg_lane0);
				DataCopy((__ubuf__ float *)qplus_kminus_ub, vreg_m0, preg_all0);
				LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
			}
		}

		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();

			int16_t i = 0;
			{
				RegTensor<T> vreg_qk34;
				// RegTensor<float> vreg_kk3, vreg_kk4;
				if constexpr (ComputeQ) {
					Duplicate((RegTensor<uint16_t> &)vreg_qk34, (uint16_t)0);
				}
				// Duplicate(vreg_kk3, (float)0.0);
				// Duplicate(vreg_kk4, (float)0.0);
				for(uint16_t j = 0; j < 2; j ++) {
					RegTensor<float> vreg_tril_mask1, vreg_tril_mask2;
					RegTensor<float> vreg_identity1, vreg_identity2;
					RegTensor<float> vreg_beta1, vreg_beta2;
					RegTensor<float> vreg_qk1, vreg_qk2, vreg_kk1, vreg_kk2;

					DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_beta1, (__ubuf__ float *)beta_ub + i*chunk_half_rows + j*(chunk_half_rows/2) + subid*chunk_size);
					Muls(vreg_beta1, vreg_beta1, (float)-1.0, preg_all);
					Interleave((RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta2, (RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta1);

					DataCopy(vreg_kk1, (__ubuf__ float *)kplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len));
					DataCopy(vreg_kk2, (__ubuf__ float *)kplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len);

					if constexpr (ComputeQ) {
						DataCopy(vreg_qk1, (__ubuf__ float *)qplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len));
						DataCopy(vreg_qk2, (__ubuf__ float *)qplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len);
					}

					Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
					Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);

					DataCopy(vreg_tril_mask1, (__ubuf__ float *)strict_tril_mask + j*(8*fractal_len));
					DataCopy(vreg_tril_mask2, (__ubuf__ float *)strict_tril_mask + j*(8*fractal_len) + 4*fractal_len);

					Mul(vreg_kk1, vreg_kk1, vreg_tril_mask1, preg_all);
					Mul(vreg_kk2, vreg_kk2, vreg_tril_mask2, preg_all);

					DataCopy(vreg_identity1, (__ubuf__ float *)identity + j*(8*fractal_len));
					DataCopy(vreg_identity2, (__ubuf__ float *)identity + j*(8*fractal_len) + 4*fractal_len);

					Add(vreg_tril_mask1, vreg_tril_mask1, vreg_identity1, preg_all);
					Add(vreg_tril_mask2, vreg_tril_mask2, vreg_identity2, preg_all);

					// Add(vreg_kk1, vreg_kk1, vreg_identity1, preg_all);
					// Add(vreg_kk2, vreg_kk2, vreg_identity2, preg_all);

					if constexpr (ComputeQ) {
						Mul(vreg_qk1, vreg_qk1, vreg_tril_mask1, preg_all);
						Mul(vreg_qk2, vreg_qk2, vreg_tril_mask2, preg_all);
					}

					if constexpr (ComputeQ) {
						Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk1, vreg_qk1, preg_all);
						Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk2, vreg_qk2, preg_all);
					}

					DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + j*(8*fractal_len), vreg_kk1, preg_all);
					DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len, vreg_kk2, preg_all);
					// DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + 2*fractal_elems + j*(8*fractal_len), vreg_kk3, preg_all);
					// DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + 2*fractal_elems + j*(8*fractal_len) + 4*fractal_len, vreg_kk4, preg_all);
					if constexpr (ComputeQ) {
						DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*(3*fractal_elems) + j*(8*fractal_len)), (RegTensor<uint32_t> &)vreg_qk1, preg_all);
						DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len), (RegTensor<uint32_t> &)vreg_qk2, preg_all);
						DataCopy((__ubuf__ T *)masked_qk_ub + 2*fractal_elems + j*(8*fractal_len), vreg_qk34, preg_all);
					}
				}
			}

			i = 1;
			for(uint16_t j = 0; j < 2; j ++) {
				RegTensor<float> vreg_tril_mask1, vreg_tril_mask2;
				RegTensor<float> vreg_identity1, vreg_identity2;
				RegTensor<float> vreg_beta1, vreg_beta2;
				RegTensor<float> vreg_qk1, vreg_qk2, vreg_qk3, vreg_qk4, vreg_kk1, vreg_kk2, vreg_kkk1, vreg_kkk2;

				DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_beta1, (__ubuf__ float *)beta_ub + i*chunk_half_rows + j*(chunk_half_rows/2) + subid*chunk_size);
				Muls(vreg_beta1, vreg_beta1, (float)-1.0, preg_all);
				Interleave((RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta2, (RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta1);

				DataCopy(vreg_kk1, (__ubuf__ float *)kplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len));
				DataCopy(vreg_kk2, (__ubuf__ float *)kplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len);

				DataCopy(vreg_kkk1, (__ubuf__ float *)kplus_kminus_ub + i*16*16 + j*(8*fractal_len));
				DataCopy(vreg_kkk2, (__ubuf__ float *)kplus_kminus_ub + i*16*16 + j*(8*fractal_len) + 4*fractal_len);

				if constexpr (ComputeQ) {
					DataCopy(vreg_qk1, (__ubuf__ float *)qplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len));
					DataCopy(vreg_qk2, (__ubuf__ float *)qplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len);
				}

				if constexpr (ComputeQ) {
					DataCopy(vreg_qk3, (__ubuf__ float *)qplus_kminus_ub + i*16*16*1 + j*(8*fractal_len));
					DataCopy(vreg_qk4, (__ubuf__ float *)qplus_kminus_ub + i*16*16*1 + j*(8*fractal_len) + 4*fractal_len);
				}

				//Muls(vreg_kkk1, vreg_kkk1, (float)-1.0, preg_all);
				//Muls(vreg_kkk2, vreg_kkk2, (float)-1.0, preg_all);

				Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
				Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);
				Mul(vreg_kkk1, vreg_kkk1, vreg_beta1, preg_all);
				Mul(vreg_kkk2, vreg_kkk2, vreg_beta2, preg_all);

				DataCopy(vreg_tril_mask1, (__ubuf__ float *)strict_tril_mask + j*(8*fractal_len));
				DataCopy(vreg_tril_mask2, (__ubuf__ float *)strict_tril_mask + j*(8*fractal_len) + 4*fractal_len);

				Mul(vreg_kk1, vreg_kk1, vreg_tril_mask1, preg_all);
				Mul(vreg_kk2, vreg_kk2, vreg_tril_mask2, preg_all);

				DataCopy(vreg_identity1, (__ubuf__ float *)identity + j*(8*fractal_len));
				DataCopy(vreg_identity2, (__ubuf__ float *)identity + j*(8*fractal_len) + 4*fractal_len);

				Add(vreg_tril_mask1, vreg_tril_mask1, vreg_identity1, preg_all);
				Add(vreg_tril_mask2, vreg_tril_mask2, vreg_identity2, preg_all);

				// Add(vreg_kk1, vreg_kk1, vreg_identity1, preg_all);
				// Add(vreg_kk2, vreg_kk2, vreg_identity2, preg_all);

				if constexpr (ComputeQ) {
					Mul(vreg_qk1, vreg_qk1, vreg_tril_mask1, preg_all);
					Mul(vreg_qk2, vreg_qk2, vreg_tril_mask2, preg_all);
				}

				if constexpr (ComputeQ) {
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk1, vreg_qk1, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk2, vreg_qk2, preg_all);
				}

				if constexpr (ComputeQ) {
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk3, vreg_qk3, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk4, vreg_qk4, preg_all);
				}

				DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + j*(8*fractal_len), vreg_kk1, preg_all);
				DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len, vreg_kk2, preg_all);
				DataCopy((__ubuf__ float *)l_ub + i*16*16 + j*(8*fractal_len), vreg_kkk1, preg_all);
				DataCopy((__ubuf__ float *)l_ub + i*16*16 + j*(8*fractal_len) + 4*fractal_len, vreg_kkk2, preg_all);
				if constexpr (ComputeQ) {
					DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*(3*fractal_elems) + j*(8*fractal_len)), (RegTensor<uint32_t> &)vreg_qk1, preg_all);
					DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len), (RegTensor<uint32_t> &)vreg_qk2, preg_all);
					DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*16*16*1 + j*(8*fractal_len)), (RegTensor<uint32_t> &)vreg_qk3, preg_all);
					DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*16*16*1 + j*(8*fractal_len) + 4*fractal_len), (RegTensor<uint32_t> &)vreg_qk4, preg_all);
				}
			}
		}

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 0 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<64,16,4>(tmp_gm, qplus_kminus_ub);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// 	arrive_cnt ++;
		// }
		// pipe_barrier(PIPE_ALL);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 0 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<64,16,2>(tmp_gm, masked_qk_ub);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// 	arrive_cnt ++;
		// }
		// pipe_barrier(PIPE_ALL);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_tril_inv1(__ubuf__ void *m1_ub, __ubuf__ void *l_ub)
	{
		__ubuf__ float *l_ub1 = (__ubuf__ float *)l_ub + 1*fractal_len;
		__ubuf__ float *l_ub2 = (__ubuf__ float *)l_ub + 2*fractal_len;
		__ubuf__ float *l_ub3 = (__ubuf__ float *)l_ub + 3*fractal_len;
		__ubuf__ float *l_ub4 = (__ubuf__ float *)l_ub + 4*fractal_len;
		__ubuf__ float *id_ub1 = (__ubuf__ float *)identity + 0*fractal_len;
		__ubuf__ float *id_ub2 = (__ubuf__ float *)identity + 1*fractal_len;
		__ubuf__ float *id_ub3 = (__ubuf__ float *)identity + 2*fractal_len;
		__ubuf__ float *id_ub4 = (__ubuf__ float *)identity + 3*fractal_len;
		__ubuf__ uint32_t *m_ub1 = (__ubuf__ uint32_t *)m1_ub;
		// __ubuf__ float *m_ub2 = (__ubuf__ float *)m_ub + 1*fractal_len;
		// __ubuf__ float *m_ub3 = (__ubuf__ float *)m_ub + 2*fractal_len;
		// __ubuf__ float *m_ub4 = (__ubuf__ float *)m_ub + 3*fractal_len;
		__VEC_SCOPE__{
			//MaskReg preg_all = CreateMask<uint32_t, MaskPattern::ALL>();
			//MaskReg preg_val = CreateMask<uint32_t, MaskPattern::Q>();
			AscendC::Reg::MaskReg preg_val = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::Q>();
			AscendC::Reg::RegTensor<float> vreg1, vreg2, vreg3, vreg4, vreg5, vreg6, vreg7, vreg8, vreg9, vreg10, vreg11, vreg12, vreg13, vreg14, vreg15, vreg16;
			AscendC::Reg::RegTensor<float> vreg_s1, vreg_s2, vreg_s3, vreg_s4;

			// line 1
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg1, id_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg2, id_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg3, id_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg4, id_ub4, fp32_lanes);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg5, id_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg6, id_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg7, id_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg8, id_ub4, fp32_lanes);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg9, id_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg10, id_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg11, id_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg12, id_ub4, fp32_lanes);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg13, id_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg14, id_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg15, id_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg16, id_ub4, fp32_lanes);

			// // line 2
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg2, vreg1, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg3, vreg1, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg4, vreg1, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg5, vreg1, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg6, vreg1, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg7, vreg1, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg1, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg1, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg10, vreg1, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg1, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg1, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg1, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-12+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg14, vreg1, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg1, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg1, vreg_s3, preg_val);

			//vcvt((vector_bf16 &)vreg1, vreg1, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg1, fractal_len, preg_val);

			// // line 3

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg3, vreg2, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg4, vreg2, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg5, vreg2, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg6, vreg2, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg7, vreg2, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg2, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg2, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg2, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg11, vreg2, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg2, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg2, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg2, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg15, vreg2, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg2, vreg_s2, preg_val);

			//vcvt((vector_bf16 &)vreg2, vreg2, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg2, fractal_len, preg_val);

			// // line 4

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg4, vreg3, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg5, vreg3, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg6, vreg3, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg7, vreg3, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg8, vreg3, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg3, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg3, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg3, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg12, vreg3, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg3, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg3, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg3, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg16, vreg3, vreg_s1, preg_val);

			//vcvt((vector_bf16 &)vreg3, vreg3, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg3, fractal_len, preg_val);

			// // line 5

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg5, vreg4, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg6, vreg4, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg7, vreg4, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg4, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg9, vreg4, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg4, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg4, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg4, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg13, vreg4, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg4, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg4, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg4, vreg_s4, preg_val);

			//vcvt((vector_bf16 &)vreg4, vreg4, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg4, fractal_len, preg_val);

			// // line 6

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg6, vreg5, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg7, vreg5, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg5, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg5, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg10, vreg5, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg5, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg5, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg5, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg14, vreg5, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg5, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg5, vreg_s3, preg_val);

			//vcvt((vector_bf16 &)vreg5, vreg5, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg5, fractal_len, preg_val);

			// // line 7

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg7, vreg6, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg6, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg6, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg6, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg11, vreg6, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg6, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg6, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg6, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg15, vreg6, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg6, vreg_s2, preg_val);

			//vcvt((vector_bf16 &)vreg6, vreg6, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg6, fractal_len, preg_val);

			// // line 8

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg8, vreg7, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg7, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg7, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg7, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg12, vreg7, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg7, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg7, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg7, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg16, vreg7, vreg_s1, preg_val);

			//vcvt((vector_bf16 &)vreg7, vreg7, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg7, fractal_len, preg_val);

			// // line 9

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg9, vreg8, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg8, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg8, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg8, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg13, vreg8, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg8, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg8, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg8, vreg_s4, preg_val);

			//vcvt((vector_bf16 &)vreg8, vreg8, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg8, fractal_len, preg_val);

			// // line 10

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg10, vreg9, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg9, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg9, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg9, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg14, vreg9, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg9, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg9, vreg_s3, preg_val);

			//vcvt((vector_bf16 &)vreg9, vreg9, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg9, fractal_len, preg_val);

			// // line 11

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg11, vreg10, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg10, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg10, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg10, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg15, vreg10, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg10, vreg_s2, preg_val);

			//vcvt((vector_bf16 &)vreg10, vreg10, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg10, fractal_len, preg_val);

			// // line 12

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg12, vreg11, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg11, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg11, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg11, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg16, vreg11, vreg_s1, preg_val);

			//vcvt((vector_bf16 &)vreg11, vreg11, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg11, fractal_len, preg_val);

			// // line 13

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg13, vreg12, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg12, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg12, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg12, vreg_s4, preg_val);

			//vcvt((vector_bf16 &)vreg12, vreg12, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg12, fractal_len, preg_val);

			// // line 14

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg14, vreg13, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg13, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg13, vreg_s3, preg_val);

			//vcvt((vector_bf16 &)vreg13, vreg13, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg13, fractal_len, preg_val);

			// // line 15

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg15, vreg14, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg14, vreg_s2, preg_val);

			//vcvt((vector_bf16 &)vreg14, vreg14, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg14, fractal_len, preg_val);

			// // line 16

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg16, vreg15, vreg_s1, preg_val);

			//vcvt((vector_bf16 &)vreg15, vreg15, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg15, fractal_len, preg_val);

			//vcvt((vector_bf16 &)vreg16, vreg16, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_NORM_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg16, fractal_len, preg_val);
		}

	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_tril_inv2(__ubuf__ void *m_ub, __ubuf__ void *m1_ub, __ubuf__ void *l_ub)
	{
		__ubuf__ float *l1_ub1 = (__ubuf__ float *)l_ub + fractal_elems + 0*fractal_len;
		__ubuf__ float *l1_ub2 = (__ubuf__ float *)l_ub + fractal_elems + 1*fractal_len;
		__ubuf__ float *l1_ub3 = (__ubuf__ float *)l_ub + fractal_elems + 2*fractal_len;
		__ubuf__ float *l1_ub4 = (__ubuf__ float *)l_ub + fractal_elems + 3*fractal_len;
		__ubuf__ float *l_ub1  = (__ubuf__ float *)l_ub + 3*fractal_elems + 1*fractal_len;
		__ubuf__ float *l_ub2  = (__ubuf__ float *)l_ub + 3*fractal_elems + 2*fractal_len;
		__ubuf__ float *l_ub3  = (__ubuf__ float *)l_ub + 3*fractal_elems + 3*fractal_len;
		__ubuf__ float *l_ub4  = (__ubuf__ float *)l_ub + 3*fractal_elems + 4*fractal_len;
		__ubuf__ float *id_ub1 = (__ubuf__ float *)identity + 0*fractal_len - fractal_len;
		__ubuf__ float *id_ub2 = (__ubuf__ float *)identity + 1*fractal_len - fractal_len;
		__ubuf__ float *id_ub3 = (__ubuf__ float *)identity + 2*fractal_len - fractal_len;
		__ubuf__ float *id_ub4 = (__ubuf__ float *)identity + 3*fractal_len - fractal_len;
		__ubuf__ uint32_t *m_ub0 = (__ubuf__ uint32_t *)m_ub;
		__ubuf__ uint32_t *m_ub1 = (__ubuf__ uint32_t *)m_ub + fractal_elems/2;
		__ubuf__ uint32_t *m_ub2 = (__ubuf__ uint32_t *)m_ub + 3*(fractal_elems/2) - fractal_len/2;
		// __ubuf__ float *m_ub2 = (__ubuf__ float *)m_ub + 1*fractal_len;
		// __ubuf__ float *m_ub3 = (__ubuf__ float *)m_ub + 2*fractal_len;
		// __ubuf__ float *m_ub4 = (__ubuf__ float *)m_ub + 3*fractal_len;
		__VEC_SCOPE__{
			//MaskReg preg_all = CreateMask<uint32_t, MaskPattern::ALL>();
			//MaskReg preg_val = CreateMask<uint32_t, MaskPattern::Q>();
			AscendC::Reg::MaskReg preg_val = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::H>();
			AscendC::Reg::MaskReg preg_vq = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::Q>();
			AscendC::Reg::MaskReg preg_vb = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::VL32>();
			AscendC::Reg::MaskReg preg_vq2;
			pxor(preg_vq2, preg_vq, preg_val, preg_val);

			AscendC::Reg::RegTensor<float> vreg1, vreg2, vreg3, vreg4, vreg5, vreg6, vreg7, vreg8, vreg9, vreg10, vreg11, vreg12, vreg13, vreg14, vreg15, vreg16;
			AscendC::Reg::RegTensor<float> vreg_s1, vreg_s2, vreg_s3, vreg_s4;
			AscendC::Reg::RegTensor<float> vreg_zero;

			vdup((AscendC::Reg::RegTensor<uint8_t> &)vreg_zero, (uint8_t)0, preg_val, MODE_ZEROING);

			// line 1
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg1, id_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg2, id_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg3, id_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg4, id_ub4, fp32_lanes);
			AscendC::Reg::Select(vreg1, vreg_zero, vreg1, preg_vq);
			AscendC::Reg::Select(vreg2, vreg_zero, vreg2, preg_vq);
			AscendC::Reg::Select(vreg3, vreg_zero, vreg3, preg_vq);
			AscendC::Reg::Select(vreg4, vreg_zero, vreg4, preg_vq);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg5, id_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg6, id_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg7, id_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg8, id_ub4, fp32_lanes);
			AscendC::Reg::Select(vreg5, vreg_zero, vreg5, preg_vq);
			AscendC::Reg::Select(vreg6, vreg_zero, vreg6, preg_vq);
			AscendC::Reg::Select(vreg7, vreg_zero, vreg7, preg_vq);
			AscendC::Reg::Select(vreg8, vreg_zero, vreg8, preg_vq);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg9, id_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg10, id_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg11, id_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg12, id_ub4, fp32_lanes);
			AscendC::Reg::Select(vreg9, vreg_zero, vreg9, preg_vq);
			AscendC::Reg::Select(vreg10, vreg_zero, vreg10, preg_vq);
			AscendC::Reg::Select(vreg11, vreg_zero, vreg11, preg_vq);
			AscendC::Reg::Select(vreg12, vreg_zero, vreg12, preg_vq);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg13, id_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg14, id_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg15, id_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg16, id_ub4, fp32_lanes);

			AscendC::Reg::Select(vreg13, vreg_zero, vreg13, preg_vq);
			AscendC::Reg::Select(vreg14, vreg_zero, vreg14, preg_vq);
			AscendC::Reg::Select(vreg15, vreg_zero, vreg15, preg_vq);
			AscendC::Reg::Select(vreg16, vreg_zero, vreg16, preg_vq);

			for(uint16_t i = 0; i < (uint16_t)fractal_len; i ++) {
				AscendC::Reg::RegTensor<float> vreg0;
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(vreg0, (__ubuf__ float *&)m1_ub, fractal_len);
				AscendC::Reg::Select(vreg0, vreg0, vreg_zero, preg_vq);

				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l1_ub1, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l1_ub2, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l1_ub3, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l1_ub4, fp32_lanes);

				AscendC::Reg::MulAddDst(vreg1, vreg0, vreg_s1, preg_val);
				AscendC::Reg::MulAddDst(vreg2, vreg0, vreg_s2, preg_val);
				AscendC::Reg::MulAddDst(vreg3, vreg0, vreg_s3, preg_val);
				AscendC::Reg::MulAddDst(vreg4, vreg0, vreg_s4, preg_val);

				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l1_ub1, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l1_ub2, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l1_ub3, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l1_ub4, fp32_lanes);

				AscendC::Reg::MulAddDst(vreg5, vreg0, vreg_s1, preg_val);
				AscendC::Reg::MulAddDst(vreg6, vreg0, vreg_s2, preg_val);
				AscendC::Reg::MulAddDst(vreg7, vreg0, vreg_s3, preg_val);
				AscendC::Reg::MulAddDst(vreg8, vreg0, vreg_s4, preg_val);

				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l1_ub1, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l1_ub2, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l1_ub3, fp32_lanes);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l1_ub4, fp32_lanes);

				AscendC::Reg::MulAddDst(vreg9, vreg0, vreg_s1, preg_val);
				AscendC::Reg::MulAddDst(vreg10, vreg0, vreg_s2, preg_val);
				AscendC::Reg::MulAddDst(vreg11, vreg0, vreg_s3, preg_val);
				AscendC::Reg::MulAddDst(vreg12, vreg0, vreg_s4, preg_val);

				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l1_ub1, (-12)*16 + 1);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l1_ub2, (-12)*16 + 1);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l1_ub3, (-12)*16 + 1);
				AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l1_ub4, (-12)*16 + 1);

				AscendC::Reg::MulAddDst(vreg13, vreg0, vreg_s1, preg_val);
				AscendC::Reg::MulAddDst(vreg14, vreg0, vreg_s2, preg_val);
				AscendC::Reg::MulAddDst(vreg15, vreg0, vreg_s3, preg_val);
				AscendC::Reg::MulAddDst(vreg16, vreg0, vreg_s4, preg_val);

				AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg0, vreg0, preg_vq);
				vsts((AscendC::Reg::RegTensor<uint32_t> &)vreg_zero, m_ub0, fractal_elems, NORM_B32, preg_vb);
				AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub0, (AscendC::Reg::RegTensor<uint32_t> &)vreg0, block_words32, preg_vq);
			}

			// // line 2
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg2, vreg1, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg3, vreg1, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg4, vreg1, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg5, vreg1, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg6, vreg1, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg7, vreg1, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg1, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg1, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg10, vreg1, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg1, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg1, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg1, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-12+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg14, vreg1, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg1, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg1, vreg_s3, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg1, vreg1, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg1, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg1, block_words32, preg_vq2);

			// // line 3

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg3, vreg2, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg4, vreg2, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg5, vreg2, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg6, vreg2, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg7, vreg2, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg2, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg2, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg2, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg11, vreg2, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg2, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg2, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg2, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg15, vreg2, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg2, vreg_s2, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg2, vreg2, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg2, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg2, block_words32, preg_vq2);

			// // line 4

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg4, vreg3, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg5, vreg3, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg6, vreg3, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg7, vreg3, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg8, vreg3, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg3, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg3, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg3, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg12, vreg3, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg3, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg3, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg3, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg16, vreg3, vreg_s1, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg3, vreg3, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg3, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg3, block_words32, preg_vq2);

			// // line 5

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg5, vreg4, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg6, vreg4, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg7, vreg4, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg4, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg9, vreg4, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg4, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg4, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg4, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg13, vreg4, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg4, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg4, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg4, vreg_s4, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg4, vreg4, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg4, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg4, block_words32, preg_vq2);

			// // line 6

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg6, vreg5, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg7, vreg5, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg5, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg5, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg10, vreg5, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg5, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg5, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg5, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg14, vreg5, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg5, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg5, vreg_s3, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg5, vreg5, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg5, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg5, block_words32, preg_vq2);

			// // line 7

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg7, vreg6, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg8, vreg6, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg6, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg6, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg11, vreg6, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg6, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg6, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg6, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg15, vreg6, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg6, vreg_s2, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg6, vreg6, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg6, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg6, block_words32, preg_vq2);

			// // line 8

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg8, vreg7, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg9, vreg7, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg7, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg7, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg12, vreg7, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg7, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg7, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg7, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg16, vreg7, vreg_s1, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg7, vreg7, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg7, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg7, block_words32, preg_vq2);

			// // line 9

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

			AscendC::Reg::MulAddDst(vreg9, vreg8, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg10, vreg8, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg8, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg8, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg13, vreg8, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg8, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg8, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg8, vreg_s4, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg8, vreg8, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg8, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg8, block_words32, preg_vq2);

			// // line 10

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg10, vreg9, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg11, vreg9, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg9, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg9, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg14, vreg9, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg9, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg9, vreg_s3, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg9, vreg9, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg9, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg9, block_words32, preg_vq2);

			// // line 11

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg11, vreg10, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg12, vreg10, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg10, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg10, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg15, vreg10, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg10, vreg_s2, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg10, vreg10, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg10, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg10, block_words32, preg_vq2);

			// // line 12

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg12, vreg11, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg13, vreg11, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg11, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg11, vreg_s4, preg_val);

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg16, vreg11, vreg_s1, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg11, vreg11, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg11, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg11, block_words32, preg_vq2);

			// // line 13

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg13, vreg12, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg14, vreg12, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg12, vreg_s3, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg12, vreg_s4, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg12, vreg12, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg12, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg12, block_words32, preg_vq2);

			// // line 14

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg14, vreg13, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg15, vreg13, vreg_s2, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg13, vreg_s3, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg13, vreg13, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg13, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg13, block_words32, preg_vq2);

			// // line 15

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0+1)*fractal_len + 1);
			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg15, vreg14, vreg_s1, preg_val);
			AscendC::Reg::MulAddDst(vreg16, vreg14, vreg_s2, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg14, vreg14, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg14, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg14, block_words32, preg_vq2);

			// // line 16

			AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0+1)*fractal_len + 1);

			AscendC::Reg::MulAddDst(vreg16, vreg15, vreg_s1, preg_val);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg15, vreg15, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg15, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg15, block_words32, preg_vq2);

			AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg16, vreg16, preg_val);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg16, block_words32, preg_vq);
			AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg16, block_words32, preg_vq2);
		}

	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint16_t unroll_id, uint16_t iter_id, bool varlen, bool tail>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_v_corr(__ubuf__ void *v_corr_ub, __ubuf__ void *kplus_score_ub, __ubuf__ void *beta_ub)
	{
		// Each V load waits on its own last consumer. Both unrolls share the same two slots/events.
		constexpr uint16_t vid = iter_id;

		// if(v_cnt == 0) {
		// 	for(int i = 0; i < 4; i ++){
		// 		wait_flag(PIPE_V, PIPE_MTE2, 2 + i);

		// 		gm_ub_single<16, 128, 2>(v_ub[vid], k_gm[32*128*v_cnt + 1*fractal_len28*subid]);
		// 		v_cnt ++;

		// 		set_flag(PIPE_MTE2, PIPE_V, 2 + i);
		// 	}
		// }
		// 尾块:本半 chunk 的头内行基 = chunk_size*v_cnt + chunk_half_rows*subid
		const int64_t row_base = chunk_size*(int64_t)v_cnt + chunk_half_rows*(int64_t)subid;
		uint32_t valid_rows = chunk_half_rows;
		if (tail && has_tail_) {
			const int64_t rows_left = (int64_t)seq_len - row_base;
			valid_rows = rows_left <= 0 ? 0 : (rows_left >= chunk_half_rows ? chunk_half_rows : (uint32_t)rows_left);
		}
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vid + 2);

		if (inputStrides != nullptr) {
			if (valid_rows > 0) {
				AscendC::LocalTensor<T> dst(AscendC::TPosition::VECCALC, KdaAddrV(v_ub[vid]), chunk_half_rows*value_dim);
				LoadViewRows<value_dim>(dst, v_gm, 2, row_base, valid_rows);
			}
		} else if constexpr (varlen) {
			if (valid_rows > 0) {
				AscendC::LocalTensor<T> v_t(AscendC::TPosition::VECCALC, KdaAddrV(v_ub[vid]), chunk_half_rows*value_dim);
				AscendC::DataCopyParams sp;
				sp.blockCount = (uint16_t)valid_rows; sp.blockLen = value_dim*sizeof(T)/block_bytes;
				sp.dstStride = 0;
				sp.srcStride = is_varlen == 2 ? 0 : (uint32_t)(hv_real - 1)*value_dim*sizeof(T)/block_bytes;
				AscendC::DataCopy(v_t, v_gm[row_base*(is_varlen == 2 ? value_dim : hv_real*value_dim)], sp);
			}
		} else if (valid_rows == chunk_half_rows) {
			gm_ub_single<chunk_half_rows, value_dim, 2>(v_ub[vid], v_gm[row_base*value_dim]);
		} else if (valid_rows > 0) {
			AscendC::LocalTensor<T> v_t(AscendC::TPosition::VECCALC, KdaAddrV(v_ub[vid]), chunk_half_rows*value_dim);
			AscendC::DataCopy(v_t, v_gm[row_base*value_dim], valid_rows*value_dim);
		}
		v_cnt ++;

		AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(vid + 2);

		AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(vid + 2);

		if (valid_rows < chunk_half_rows) {
			// raw 尾行清零:v_corr=(v-kplus_score)·beta_eff,陈旧/未初始化数据会经 0×NaN 污染
			AscendC::LocalTensor<T> v_t(AscendC::TPosition::VECCALC, KdaAddrV(v_ub[vid]), chunk_half_rows*value_dim);
			AscendC::Duplicate<T>(v_t[valid_rows*value_dim], (T)0, (chunk_half_rows-valid_rows)*value_dim);
		}

		// // debug
		// pipe_barrier(PIPE_ALL);
		// //for(volatile int i = 0; i < 1000*1000*100; i ++);
		// if(subid == 1 && arrive_cnt == 1) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<16,128,2>(tmp_gm, v_ub[vid]);
		// 	ub_gm_single<16,128,2>(tmp_gm, kplus_score_ub);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);

		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
			if constexpr (iter_id == 0) {
				RegTensor<float> vreg_b32;
				RegTensor<T> vreg_b16;
				DataCopy(vreg_b32, (__ubuf__ float *)beta_ub);
				Cast<T, float, f2bfZero>(vreg_b16, vreg_b32, preg_all);
				//DataCopy((__ubuf__ T *)beta_ub, vreg_b16, preg_all);
				DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)beta_ub, (RegTensor<uint32_t> &)vreg_b16, preg_all);
				LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
			}
			for(uint16_t i = 0; i < (uint16_t)(chunk_half_rows / row_pair); i ++) {
				RegTensor<T> vreg_beta1, vreg_beta2, vreg_v1, vreg_v2, vreg_kplus_score1, vreg_kplus_score2, vreg_v_corr1, vreg_v_corr2;
				// v_corr=(v−kds)·beta:sub/mul 全程 fp32 寄存器,单次 BF16 舍入写回
				RegTensor<float> vreg_v1l, vreg_v1h, vreg_v2l, vreg_v2h;
				RegTensor<float> vreg_s1l, vreg_s1h, vreg_s2l, vreg_s2h;
				RegTensor<float> vreg_beta1f, vreg_beta2f;
				DataCopy(vreg_kplus_score1, (__ubuf__ T *)kplus_score_ub + i*(row_pair*value_dim));
				DataCopy(vreg_kplus_score2, (__ubuf__ T *)kplus_score_ub + i*(row_pair*value_dim) + value_dim);
				DataCopy(vreg_v1, (__ubuf__ T *)v_ub[vid] + i*(row_pair*value_dim));
				DataCopy(vreg_v2, (__ubuf__ T *)v_ub[vid] + i*(row_pair*value_dim) + value_dim);
				DataCopy<T, LoadDist::DIST_BRC_B16>(vreg_beta1, (__ubuf__ T *)beta_ub + i*row_pair + iter_id*chunk_size + subid*chunk_half_rows);
				DataCopy<T, LoadDist::DIST_BRC_B16>(vreg_beta2, (__ubuf__ T *)beta_ub + i*row_pair + 1 + iter_id*chunk_size + subid*chunk_half_rows);
				Cast<float, T, bf2fZero>(vreg_v1l, vreg_v1, preg_all);
				Cast<float, T, bf2fOne >(vreg_v1h, vreg_v1, preg_all);
				Cast<float, T, bf2fZero>(vreg_s1l, vreg_kplus_score1, preg_all);
				Cast<float, T, bf2fOne >(vreg_s1h, vreg_kplus_score1, preg_all);
				Cast<float, T, bf2fZero>(vreg_beta1f, vreg_beta1, preg_all);
				Sub(vreg_v1l, vreg_v1l, vreg_s1l, preg_all);
				Sub(vreg_v1h, vreg_v1h, vreg_s1h, preg_all);
				Mul(vreg_v1l, vreg_v1l, vreg_beta1f, preg_all);
				Mul(vreg_v1h, vreg_v1h, vreg_beta1f, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_v1l, vreg_v1l, preg_all);
				Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_v1h, vreg_v1h, preg_all);
				Or((RegTensor<uint16_t> &)vreg_v_corr1, (RegTensor<uint16_t> &)vreg_v1l, (RegTensor<uint16_t> &)vreg_v1h, preg_all);
				Cast<float, T, bf2fZero>(vreg_v2l, vreg_v2, preg_all);
				Cast<float, T, bf2fOne >(vreg_v2h, vreg_v2, preg_all);
				Cast<float, T, bf2fZero>(vreg_s2l, vreg_kplus_score2, preg_all);
				Cast<float, T, bf2fOne >(vreg_s2h, vreg_kplus_score2, preg_all);
				Cast<float, T, bf2fZero>(vreg_beta2f, vreg_beta2, preg_all);
				Sub(vreg_v2l, vreg_v2l, vreg_s2l, preg_all);
				Sub(vreg_v2h, vreg_v2h, vreg_s2h, preg_all);
				Mul(vreg_v2l, vreg_v2l, vreg_beta2f, preg_all);
				Mul(vreg_v2h, vreg_v2h, vreg_beta2f, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_v2l, vreg_v2l, preg_all);
				Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_v2h, vreg_v2h, preg_all);
				Or((RegTensor<uint16_t> &)vreg_v_corr2, (RegTensor<uint16_t> &)vreg_v2l, (RegTensor<uint16_t> &)vreg_v2h, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)v_corr_ub + i*(row_pair*block_elems_16b), (RegTensor<T> &)vreg_v_corr1, 17, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)v_corr_ub + i*(row_pair*block_elems_16b) + block_elems_16b, (RegTensor<T> &)vreg_v_corr2, 17, preg_all);
			}
		}
		AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vid + 2);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// //for(volatile int i = 0; i < 1000*1000*100; i ++);
		// if(subid == 1 && arrive_cnt == 1) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	ub_gm_single<16,128,2>(tmp_gm, v_ub[vid]);
		// 	//ub_gm_single<16,128,2>(tmp_gm, kplus_score_ub);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// //for(volatile int i = 0; i < 1000*1000*100; i ++);
		// if(subid == 0 && arrive_cnt == 1) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<17,128,2>(tmp_gm, v_corr_ub);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);

		// if(v_cnt < group_count*4) {
		// 	wait_flag(PIPE_V, PIPE_MTE2, vid + 2);

		// 	gm_ub_single<16, 128, 2>(v_ub[vid], k_gm[32*128*v_cnt + 1*fractal_len28*subid]);
		// 	v_cnt ++;

		// 	set_flag(PIPE_MTE2, PIPE_V, vid + 2);
		// }
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint16_t part_id, uint64_t iter_id>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_iter_half(__ubuf__ void *s_ub, __ubuf__ void *score_delta_a_ub, __ubuf__ void *score_delta_b_ub, __ubuf__ void *gamma_ub)
	{
		if (has_fp32_state_) {
			AscendC::LocalTensor<float> stage1k(AscendC::TPosition::VECCALC, state_export_ub_, fractal_elems);
			auto *stagePtr = reinterpret_cast<__ubuf__ float *>(stage1k.GetPhyAddr());
			// Drain any prior PIPE_V / PIPE_MTE3 reuse of state_export_ub_ (e.g. StoreVFirstHalf) before MTE2 load.
			AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
			AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);
			AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(7);
			AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(7);
			for (uint16_t j = 0; j < (uint16_t)((value_dim/2) / fractal_len); j ++) {
				for (uint16_t i = 0; i < (uint16_t)((value_dim/2) / value_tile); i ++) {
					const uint32_t s_off_a = part_id*(state_k_half*(value_dim/2)) + i*(state_k_half*fractal_len) + j*fractal_elems;
					const uint32_t d_off = i*(state_k_half*fractal_len) + j*fractal_elems;
					for (uint32_t half = 0U; half < 2U; ++half) {
						const uint32_t s_off = s_off_a + half * (state_k_half * value_tile);
						__ubuf__ float *delta_ptr = (__ubuf__ float *)(half == 0U ? score_delta_a_ub : score_delta_b_ub) + d_off;
						AscendC::DataCopy(stage1k, s_fp32_gm_[s_off], fractal_elems);
						AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
						AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
						__VEC_SCOPE__ {
							MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
							RegTensor<float> vreg_g1, vreg_g2;
							RegTensor<float> vreg_s11, vreg_s12, vreg_s21, vreg_s22;
							RegTensor<float> vreg_s_delta11, vreg_s_delta12, vreg_s_delta21, vreg_s_delta22;
							RegTensor<T> vreg_s1, vreg_s2;

							DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g1, (__ubuf__ float *)gamma_ub + j*fractal_len + subid*half_channels + iter_id*key_dim);
							DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g2, (__ubuf__ float *)gamma_ub + j*fractal_len + fractal_len/2 + subid*half_channels + iter_id*key_dim);
							DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s11, vreg_s12, stagePtr);
							DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s21, vreg_s22, stagePtr + 8*fractal_len);
							DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12, delta_ptr);
							DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22, delta_ptr + 8*fractal_len);
							AscendC::Reg::MulAddDst(vreg_s_delta11, vreg_s11, vreg_g1, preg_all);
							AscendC::Reg::MulAddDst(vreg_s_delta12, vreg_s12, vreg_g1, preg_all);
							AscendC::Reg::MulAddDst(vreg_s_delta21, vreg_s21, vreg_g2, preg_all);
							AscendC::Reg::MulAddDst(vreg_s_delta22, vreg_s22, vreg_g2, preg_all);
							DataCopy<float, StoreDist::DIST_INTLV_B32>(stagePtr, vreg_s_delta11, vreg_s_delta12, preg_all);
							DataCopy<float, StoreDist::DIST_INTLV_B32>(stagePtr + 8*fractal_len, vreg_s_delta21, vreg_s_delta22, preg_all);
							Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s_delta11, vreg_s_delta11, preg_all);
							Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_s_delta12, vreg_s_delta12, preg_all);
							Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s_delta21, vreg_s_delta21, preg_all);
							Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_s_delta22, vreg_s_delta22, preg_all);
							Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s_delta11, (RegTensor<uint16_t> &)vreg_s_delta12, preg_all);
							Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s_delta21, (RegTensor<uint16_t> &)vreg_s_delta22, preg_all);
							DataCopy((__ubuf__ T *)s_ub + s_off, vreg_s1, preg_all);
							DataCopy((__ubuf__ T *)s_ub + s_off + 8*fractal_len, vreg_s2, preg_all);
						}
						AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(7);
						AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(7);
						AscendC::DataCopy(s_fp32_gm_[s_off], stage1k, fractal_elems);
						AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(7);
						AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(7);
					}
				}
			}
			AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
			AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
			return;
		}

		// // debug
		// pipe_barrier(PIPE_ALL);
		// //for(volatile int i = 0; i < 1000*1000*100; i ++);
		// if(subid == 1 && arrive_cnt == 2) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<64,32,4>(tmp_gm, score_delta_a_ub);
		// 	ub_gm_single<64,32,4>(tmp_gm[64*32], score_delta_b_ub);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);

		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
			for(uint16_t j = 0; j < (uint16_t)((value_dim/2) / fractal_len); j ++) {
				RegTensor<float> vreg_g1, vreg_g2;
				DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g1, (__ubuf__ float *)gamma_ub + j*fractal_len + subid*half_channels + iter_id*key_dim);
				DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g2, (__ubuf__ float *)gamma_ub + j*fractal_len + fractal_len/2 + subid*half_channels + iter_id*key_dim);
				for(uint16_t i = 0; i < (uint16_t)((value_dim/2) / value_tile); i ++) {
					RegTensor<T> vreg_s1, vreg_s2;
					RegTensor<float> vreg_s11, vreg_s12, vreg_s21, vreg_s22;
					RegTensor<float> vreg_s_delta11, vreg_s_delta12, vreg_s_delta21, vreg_s_delta22;

					// First half (score_delta_a)
					const uint32_t s_off_a = part_id*(state_k_half*(value_dim/2)) + i*(state_k_half*fractal_len) + j*fractal_elems;
					const uint32_t d_off = i*(state_k_half*fractal_len) + j*fractal_elems;
					DataCopy(vreg_s1, (__ubuf__ T *)s_ub + s_off_a);
					DataCopy(vreg_s2, (__ubuf__ T *)s_ub + s_off_a + 8*fractal_len);
					Cast<float, T, bf2fZero>(vreg_s11, vreg_s1, preg_all);
					Cast<float, T, bf2fOne >(vreg_s12, vreg_s1, preg_all);
					Cast<float, T, bf2fZero>(vreg_s21, vreg_s2, preg_all);
					Cast<float, T, bf2fOne >(vreg_s22, vreg_s2, preg_all);
					DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12, (__ubuf__ float *)score_delta_a_ub + d_off);
					DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22, (__ubuf__ float *)score_delta_a_ub + d_off + 8*fractal_len);
					AscendC::Reg::MulAddDst(vreg_s_delta11, vreg_s11, vreg_g1, preg_all);
					AscendC::Reg::MulAddDst(vreg_s_delta12, vreg_s12, vreg_g1, preg_all);
					AscendC::Reg::MulAddDst(vreg_s_delta21, vreg_s21, vreg_g2, preg_all);
					AscendC::Reg::MulAddDst(vreg_s_delta22, vreg_s22, vreg_g2, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s_delta11, vreg_s_delta11, preg_all);
					Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_s_delta12, vreg_s_delta12, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s_delta21, vreg_s_delta21, preg_all);
					Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_s_delta22, vreg_s_delta22, preg_all);
					Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s_delta11, (RegTensor<uint16_t> &)vreg_s_delta12, preg_all);
					Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s_delta21, (RegTensor<uint16_t> &)vreg_s_delta22, preg_all);
					DataCopy((__ubuf__ T *)s_ub + s_off_a, vreg_s1, preg_all);
					DataCopy((__ubuf__ T *)s_ub + s_off_a + 8*fractal_len, vreg_s2, preg_all);

					// Second half (score_delta_b)
					const uint32_t s_off_b = s_off_a + state_k_half*value_tile;
					DataCopy(vreg_s1, (__ubuf__ T *)s_ub + s_off_b);
					DataCopy(vreg_s2, (__ubuf__ T *)s_ub + s_off_b + 8*fractal_len);
					Cast<float, T, bf2fZero>(vreg_s11, vreg_s1, preg_all);
					Cast<float, T, bf2fOne >(vreg_s12, vreg_s1, preg_all);
					Cast<float, T, bf2fZero>(vreg_s21, vreg_s2, preg_all);
					Cast<float, T, bf2fOne >(vreg_s22, vreg_s2, preg_all);
					DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12, (__ubuf__ float *)score_delta_b_ub + d_off);
					DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22, (__ubuf__ float *)score_delta_b_ub + d_off + 8*fractal_len);
					AscendC::Reg::MulAddDst(vreg_s_delta11, vreg_s11, vreg_g1, preg_all);
					AscendC::Reg::MulAddDst(vreg_s_delta12, vreg_s12, vreg_g1, preg_all);
					AscendC::Reg::MulAddDst(vreg_s_delta21, vreg_s21, vreg_g2, preg_all);
					AscendC::Reg::MulAddDst(vreg_s_delta22, vreg_s22, vreg_g2, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s_delta11, vreg_s_delta11, preg_all);
					Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_s_delta12, vreg_s_delta12, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s_delta21, vreg_s_delta21, preg_all);
					Cast<T, float, f2bfOne >((RegTensor<T> &)vreg_s_delta22, vreg_s_delta22, preg_all);
					Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s_delta11, (RegTensor<uint16_t> &)vreg_s_delta12, preg_all);
					Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s_delta21, (RegTensor<uint16_t> &)vreg_s_delta22, preg_all);
					DataCopy((__ubuf__ T *)s_ub + s_off_b, vreg_s1, preg_all);
					DataCopy((__ubuf__ T *)s_ub + s_off_b + 8*fractal_len, vreg_s2, preg_all);
				}
			}
		}
		// // debug
		// pipe_barrier(PIPE_ALL);
		// //for(volatile int i = 0; i < 1000*1000*100; i ++);
		// if(subid == 0 && arrive_cnt == 1) {
		// 	ub_gm_single<64,128,2>(tmp_gm, s_ub);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint32_t id, bool ComputeQ, int FixedGateFlags>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::PrefetchGateBeta()
	{
		if constexpr (FixedGateFlags >= 0) {
			PrefetchGqkBeta<id, (FixedGateFlags & 1) != 0, (FixedGateFlags & 2) != 0, IsVarlen, HasTail, ComputeQ>();
		} else {
			switch (gate_flags & 3) {
				case 0:
					PrefetchGqkBeta<id, false, false, IsVarlen, HasTail, ComputeQ>();
					break;
				case 1:
					PrefetchGqkBeta<id, true, false, IsVarlen, HasTail, ComputeQ>();
					break;
				case 2:
					PrefetchGqkBeta<id, false, true, IsVarlen, HasTail, ComputeQ>();
					break;
				case 3:
					PrefetchGqkBeta<id, true, true, IsVarlen, HasTail, ComputeQ>();
					break;
			}
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<uint32_t id, bool ComputeQ, int FixedGateFlags, bool Prefetched>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::PrepareGateBeta(
		__ubuf__ void *gate, __ubuf__ void *gamma, __ubuf__ void *beta,
		__ubuf__ void *qAux, __ubuf__ void *kAux)
	{
		if constexpr (FixedGateFlags >= 0) {
			vec_prepare_g3<id, (FixedGateFlags & 1) != 0, (FixedGateFlags & 2) != 0, IsVarlen, HasTail, ComputeQ, Prefetched>(
				gate, gamma, beta, qAux, kAux);
		} else {
			switch (gate_flags & 3) {
				case 0:
					vec_prepare_g3<id, false, false, IsVarlen, HasTail, ComputeQ, Prefetched>(gate, gamma, beta, qAux, kAux);
					break;
				case 1:
					vec_prepare_g3<id, true, false, IsVarlen, HasTail, ComputeQ, Prefetched>(gate, gamma, beta, qAux, kAux);
					break;
				case 2:
					vec_prepare_g3<id, false, true, IsVarlen, HasTail, ComputeQ, Prefetched>(gate, gamma, beta, qAux, kAux);
					break;
				case 3:
					vec_prepare_g3<id, true, true, IsVarlen, HasTail, ComputeQ, Prefetched>(gate, gamma, beta, qAux, kAux);
					break;
			}
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<int U, int FixedGateFlags>  // 0=主流水槽位,1=auto_unroll 流水第二槽位
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_prepare_g1(int loop_id, uint32_t gate_sc1_ub, uint32_t gate_pre_a_ub, uint32_t beta_a_ub, uint32_t qhat1_ub, uint32_t khat1_ub) {
		AscendC::LocalTensor<uint8_t> gate_sc1_ub_addr = Ub(addrUB[gate_sc1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_a_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_a_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> qq2_ub_addr = Ub(addrUB[qhat1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kk2_ub_addr = Ub(addrUB[khat1_ub]*ub_addr_unit);

		PrepareGateBeta<U, true, FixedGateFlags>((__ubuf__ void *)gate_sc1_ub_addr.GetPhyAddr(),
			(__ubuf__ void *)gamma_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr(),
			(__ubuf__ void *)qq2_ub_addr.GetPhyAddr(), (__ubuf__ void *)kk2_ub_addr.GetPhyAddr());
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<int U>  // 0=主流水槽位,1=auto_unroll 流水第二槽位
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_prepare_qplus_kplus_kminus_kres(int loop_id, uint32_t qplus_ub, uint32_t kplus_ub, uint32_t kplusb_ub, uint32_t qplusb_ub, uint32_t kminus_ub, uint32_t kres_ub, uint32_t gate_pre_ub, uint32_t qhat_ub, uint32_t khat_ub, uint32_t gate_sc_ub, uint32_t gate_pre_b_ub) {
		AscendC::LocalTensor<uint8_t> qplus_ub_addr = Ub(addrUB[qplus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> qplusb_ub_addr = Ub(addrUB[qplusb_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_ub_addr = Ub(addrUB[kplus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplusb_ub_addr = Ub(addrUB[kplusb_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kminus_ub_addr = Ub(addrUB[kminus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kres_ub_addr = Ub(addrUB[kres_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> gate_sc_ub_addr = Ub(addrUB[gate_sc_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_ub]*ub_addr_unit);

		const uint64_t row = static_cast<uint64_t>(loop_id) * tokens_per_group +
		                     U * tokens_per_prepare_pair + subid * chunk_size;
		this->template vec_prepare_qplus_kplus_kminus_kres<U>((__ubuf__ void *)qplus_ub_addr.GetPhyAddr(), (__ubuf__ void *)qplusb_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplus_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplusb_ub_addr.GetPhyAddr(), (__ubuf__ void *)kminus_ub_addr.GetPhyAddr(), (__ubuf__ void *)kres_ub_addr.GetPhyAddr(), (__ubuf__ void *)gate_sc_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr(), row);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_tril(int loop_id, uint32_t masked_qk_ub, uint32_t l_ub, uint32_t kplus_kminus_ub, uint32_t qplus_kminus_ub, uint32_t beta_b_ub) {
		AscendC::LocalTensor<uint8_t> masked_qk_ub_addr = Ub(addrUB[masked_qk_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> l_ub_addr = Ub(addrUB[l_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_kminus_ub_addr = Ub(addrUB[kplus_kminus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> qplus_kminus_ub_addr = Ub(addrUB[qplus_kminus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub]*ub_addr_unit);

		RestoreScores(kplus_kminus_ub == kplus_kminus_ub_auto_unroll_id_1 ? 1U : 0U,
			addrUB[kplus_kminus_ub] * ub_addr_unit, addrUB[qplus_kminus_ub] * ub_addr_unit, true);
		vec_tril((__ubuf__ void *)masked_qk_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplus_kminus_ub_addr.GetPhyAddr(), (__ubuf__ void *)qplus_kminus_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_tril_inv(int loop_id, uint32_t m_ub, uint32_t l_ub, uint32_t m1_ub) {
		AscendC::LocalTensor<uint8_t> m_ub_addr = Ub(addrUB[m_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> l_ub_addr = Ub(addrUB[l_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> m1_ub_addr = Ub(addrUB[m1_ub]*ub_addr_unit);

		// debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 1 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	this->template ub_gm_single<64,16,4>(tmp_gm, l_ub_addr);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// 	arrive_cnt ++;
		// }
		// pipe_barrier(PIPE_ALL);

		vec_tril_inv1((__ubuf__ void *)m1_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr());

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 0 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	this->template ub_gm_single<64,16,4>(tmp_gm, l_ub_addr);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// 	arrive_cnt ++;
		// }
		// pipe_barrier(PIPE_ALL);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 0 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	this->template ub_gm_single<64,16,2>(tmp_gm, m_ub_addr);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// 	arrive_cnt ++;
		// }
		// pipe_barrier(PIPE_ALL);

		//vec_tril_cast((__ubuf__ void *)m_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr());

		vec_tril_inv2((__ubuf__ void *)m_ub_addr.GetPhyAddr(), (__ubuf__ void *)m1_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr());

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 0 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	this->template ub_gm_single<64,16,2>(tmp_gm, m_ub_addr);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<int U>  // 流水槽位组
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_v_corr1(int loop_id, uint32_t v_corr1_ub, uint32_t kplus_score1_ub, uint32_t beta_b_ub) {
		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_score_ub_addr = Ub(addrUB[kplus_score1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> v_corr_ub_addr = Ub(addrUB[v_corr1_ub]*ub_addr_unit);

		this->template vec_v_corr<U,0,IsVarlen,HasTail>((__ubuf__ void *)v_corr_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplus_score_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_iter_partial1(int loop_id, uint32_t s2_partial_ub, uint32_t ss1_ub, uint32_t score_delta_a_ub1, uint32_t score_delta_a_ub2, uint32_t gamma_ub) {
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[ss1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_a_ub1]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_a_ub2]*ub_addr_unit);

		this->template vec_iter_half<0,0>((__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_iter_final1(int loop_id, uint32_t s2_ub, uint32_t s2_partial_ub, uint32_t score_delta_a_ub3, uint32_t score_delta_a_ub4, uint32_t gamma_ub) {
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[s2_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_a_ub3]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_a_ub4]*ub_addr_unit);

		this->template vec_iter_half<1,0>((__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template<int U>  // 流水槽位组
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_v_corr2(int loop_id, uint32_t v_corr2_ub, uint32_t kplus_score2_ub, uint32_t beta_b_ub) {
		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_score_ub_addr = Ub(addrUB[kplus_score2_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> v_corr_ub_addr = Ub(addrUB[v_corr2_ub]*ub_addr_unit);

		this->template vec_v_corr<U,1,IsVarlen,HasTail>((__ubuf__ void *)v_corr_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplus_score_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_iter_partial2(int loop_id, uint32_t s1_partial_ub, uint32_t ss2_ub, uint32_t score_delta_b_ub1, uint32_t score_delta_b_ub2, uint32_t gamma_ub) {
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[ss2_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_b_ub1]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_b_ub2]*ub_addr_unit);

		this->template vec_iter_half<0,1>((__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::vec_iter_final2(int loop_id, uint32_t s1_ub_auto_unroll_id_1, uint32_t s1_partial_ub, uint32_t score_delta_b_ub3, uint32_t score_delta_b_ub4, uint32_t gamma_ub) {
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[s1_partial_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_b_ub3]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_b_ub4]*ub_addr_unit);

		this->template vec_iter_half<1,1>((__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_to_l1_qplus_kplus(int loop_id, uint32_t qplus, uint32_t kplus, uint32_t kplusb, uint32_t qplusb, uint32_t qplus_ub, uint32_t kplus_ub, uint32_t kplusb_ub, uint32_t qplusb_ub) {
		AscendC::LocalTensor<uint8_t> qplus_ub_addr = Ub(addrUB[qplus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> qplusb_ub_addr = Ub(addrUB[qplusb_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_ub_addr = Ub(addrUB[kplus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplusb_ub_addr = Ub(addrUB[kplusb_ub]*ub_addr_unit);

		AscendC::LocalTensor<uint8_t> qd_addr = L1b(addrL1[qplus]*l1_addr_unit + chunk_size*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> qd2_addr = L1b(addrL1[qplusb]*l1_addr_unit + chunk_half_rows*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> kd_addr = L1b(addrL1[kplus]*l1_addr_unit + chunk_size*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> kd2_addr = L1b(addrL1[kplusb]*l1_addr_unit + chunk_half_rows*key_dim*sizeof(T)*subid);

		this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(qplus_ub_addr, qd_addr);
		this->template ub_l1_src_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(qplusb_ub_addr, qd2_addr);
		this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kplus_ub_addr, kd_addr);
		this->template ub_l1_src_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(kplusb_ub_addr, kd2_addr);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_to_l1_kminus_kres(int loop_id, uint32_t kminus, uint32_t kres, uint32_t gamma, uint32_t beta, uint32_t kminus_ub, uint32_t kres_ub, uint32_t gate_pre_ub, uint32_t beta_ub) {
		AscendC::LocalTensor<uint8_t> kminus_ub_addr = Ub(addrUB[kminus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kres_ub_addr = Ub(addrUB[kres_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_ub]*ub_addr_unit);

		AscendC::LocalTensor<uint8_t> ki_addr = L1b(addrL1[kminus]*l1_addr_unit + chunk_size*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> kr_addr = L1b(addrL1[kres]*l1_addr_unit + chunk_size*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> gamma_addr = L1b(addrL1[gamma]*l1_addr_unit + key_dim*sizeof(float)*subid);
		AscendC::LocalTensor<uint8_t> beta_addr = L1b(addrL1[beta]*l1_addr_unit + chunk_size*sizeof(float)*subid);

		this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kminus_ub_addr, ki_addr);
		this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kres_ub_addr, kr_addr);
		this->template ub_l1_single<1, key_dim, sizeof(float)>(gamma_ub_addr, gamma_addr);
		this->template ub_l1_single<1, chunk_size, sizeof(float)>(beta_ub_addr, beta_addr);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::BindMatrixCache(GM_ADDR aqk, GM_ADDR akk, uint32_t head)
	{
		const uint64_t offset = (static_cast<uint64_t>(head) * total_tokens + task_tokens) * chunk_size * sizeof(T);
		aqk_cache_ = aqk ? aqk + offset : nullptr;
		akk_cache_ = akk ? akk + offset : nullptr;
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::BindPrepareCache(const Chunk32PrepareCache& cache, uint32_t head)
	{
		const uint64_t offset = static_cast<uint64_t>(head) * total_tokens + task_tokens;
		const uint64_t scalarOffset = offset * sizeof(float);
		const bool qkLeader = (head % qk_group) == 0U;
		const uint64_t qkOffset = static_cast<uint64_t>(head / qk_group) * total_tokens + task_tokens;
		const uint64_t qkNormalizedOffset = qkOffset * key_dim * sizeof(T);
		const uint64_t qkScalarOffset = qkOffset * sizeof(float);
		if constexpr (!Policy::kGuard) {
			// The default training ABI supplies all five outputs together; only the
			// group leader owns q/k normalized caches while every head owns betaEff.
			prepare_cache_ = {};
			if (cache.qHat == nullptr && cache.betaEff == nullptr) {
				return;
			}
			prepare_cache_ = {
				(qkLeader && cache.qHat) ? cache.qHat + qkNormalizedOffset : nullptr,
				(qkLeader && cache.kHat) ? cache.kHat + qkNormalizedOffset : nullptr,
				(qkLeader && cache.qRstd) ? cache.qRstd + qkScalarOffset : nullptr,
				(qkLeader && cache.kRstd) ? cache.kRstd + qkScalarOffset : nullptr,
				cache.betaEff ? cache.betaEff + scalarOffset : nullptr};
		} else {
			prepare_cache_ = {
				(qkLeader && Normalize() && cache.qHat) ? cache.qHat + qkNormalizedOffset : nullptr,
				(qkLeader && Normalize() && cache.kHat) ? cache.kHat + qkNormalizedOffset : nullptr,
				(qkLeader && Normalize() && cache.qRstd) ? cache.qRstd + qkScalarOffset : nullptr,
				(qkLeader && Normalize() && cache.kRstd) ? cache.kRstd + qkScalarOffset : nullptr,
				(ActivateBeta() && cache.betaEff) ? cache.betaEff + scalarOffset : nullptr};
			has_prepare_cache_ = prepare_cache_.qHat || prepare_cache_.kHat || prepare_cache_.qRstd ||
			                     prepare_cache_.kRstd || prepare_cache_.betaEff;
		}
	}

template<typename Elem>
__aicore__ inline void StoreOptionalRows(GM_ADDR base, __ubuf__ void* src, uint64_t offset, uint32_t count)
{
	if (base != nullptr) {
		AscendC::GlobalTensor<Elem> out;
		out.SetGlobalBuffer(reinterpret_cast<__gm__ Elem*>(base) + offset);
		out.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
		const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(Elem)), 0, 0, 0};
		AscendC::DataCopyPad(out, Ub(static_cast<uint32_t>(reinterpret_cast<uint64_t>(src))).template ReinterpretCast<Elem>(), copy);
	}
}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::StorePrepareCache(
		uint64_t row, uint32_t rows, __ubuf__ void* q, __ubuf__ void* k,
		__ubuf__ void* qRstd, __ubuf__ void* kRstd, __ubuf__ void* beta)
	{
		// Vector preparation owns these UB slots until both consumers have read them.
		constexpr uint32_t event = 7;
		AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event);
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event);
		if constexpr (!Policy::kGuard) {
			const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
			if (prepare_cache_.qHat != nullptr) {
				AscendC::GlobalTensor<T> qHat, kHat;
				qHat.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(prepare_cache_.qHat) + row * key_dim);
				kHat.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(prepare_cache_.kHat) + row * key_dim);
				qHat.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				kHat.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				AscendC::DataCopy(qHat, Ub(KdaAddrV(q)).template ReinterpretCast<T>(), rows * key_dim);
				AscendC::DataCopy(kHat, Ub(KdaAddrV(k)).template ReinterpretCast<T>(), rows * key_dim);
				AscendC::GlobalTensor<float> qInv, kInv, betaEff;
				qInv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prepare_cache_.qRstd) + row);
				kInv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prepare_cache_.kRstd) + row);
				betaEff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prepare_cache_.betaEff) + row);
				qInv.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				kInv.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				betaEff.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				AscendC::DataCopyPad(qInv, Ub(KdaAddrV(qRstd)).template ReinterpretCast<float>(), copy);
				AscendC::DataCopyPad(kInv, Ub(KdaAddrV(kRstd)).template ReinterpretCast<float>(), copy);
				AscendC::DataCopyPad(betaEff, Ub(KdaAddrV(beta)).template ReinterpretCast<float>(), copy);
			} else if (prepare_cache_.betaEff != nullptr) {
				AscendC::GlobalTensor<float> betaEff;
				betaEff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prepare_cache_.betaEff) + row);
				betaEff.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				AscendC::DataCopyPad(betaEff, Ub(KdaAddrV(beta)).template ReinterpretCast<float>(), copy);
			}
		} else {
			const auto& dst = prepare_cache_;
			if (Normalize()) {
				StoreOptionalRows<T>(dst.qHat, q, row * key_dim, rows * key_dim);
				StoreOptionalRows<T>(dst.kHat, k, row * key_dim, rows * key_dim);
				StoreOptionalRows<float>(dst.qRstd, qRstd, row, rows);
				StoreOptionalRows<float>(dst.kRstd, kRstd, row, rows);
			}
			if (ActivateBeta()) {
				StoreOptionalRows<float>(dst.betaEff, beta, row, rows);
			}
		}
		AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(event);
		AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(event);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::BindActivationCache(
		const Chunk32ActivationCache& cache, uint32_t head)
	{
		activation_cache_ = cache;
		if (cache.gk != nullptr) {
			const uint64_t offset = (static_cast<uint64_t>(head) * total_tokens + task_tokens) * key_dim;
			activation_cache_ = {cache.gk + offset * sizeof(float), cache.qg + offset * sizeof(T),
			                     cache.kg + offset * sizeof(T)};
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::StoreActivationCache(
		uint64_t row, __ubuf__ void* gate, __ubuf__ void* gateOdd, __ubuf__ void* qPlus, __ubuf__ void* kRes,
		bool ndFast, __ubuf__ void* qNd, __ubuf__ void* kNd)
	{
		const auto remaining = seq_len - row;
		const auto rows = static_cast<uint16_t>(remaining < chunk_size ? remaining : chunk_size);
		__ubuf__ float * even = (__ubuf__ float *)gate;
		__ubuf__ float * odd = (__ubuf__ float *)gateOdd;
		__VEC_SCOPE__ {
			using namespace AscendC::MicroAPI;
			LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
			auto mask = CreateMask<float, MaskPattern::ALL>();
			for (uint16_t index = rows; index != 0; --index) {
				const uint32_t lane = index - 1;
				RegTensor<float> low, high;
				DataCopy(low, even + lane * half_channels);
				DataCopy(high, odd + lane * half_channels);
				DataCopy<float, StoreDist::DIST_INTLV_B32>(even + lane * key_dim, low, high, mask);
			}
		}
		constexpr uint32_t event = 7;
		AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event);
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event);
		AscendC::GlobalTensor<float> gk;
		gk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(activation_cache_.gk) + row * key_dim);
		gk.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
		AscendC::DataCopy(gk, Ub(KdaAddrV(gate)).template ReinterpretCast<float>(), rows * key_dim);
		AscendC::GlobalTensor<T> qg, kg;
		qg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(activation_cache_.qg) + row * key_dim);
		kg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(activation_cache_.kg) + row * key_dim);
		qg.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
		kg.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
		if (ndFast) {
			// Wave 8A: 2 contiguous 8 KiB bursts instead of 512 tiny 32 B strided MTE3 writes.
			AscendC::DataCopy(qg, Ub(KdaAddrV(qNd)).template ReinterpretCast<T>(), rows * key_dim);
			AscendC::DataCopy(kg, Ub(KdaAddrV(kNd)).template ReinterpretCast<T>(), rows * key_dim);
		} else {
			const auto qNz = Ub(KdaAddrV(qPlus)).template ReinterpretCast<T>();
			const auto kNz = Ub(KdaAddrV(kRes)).template ReinterpretCast<T>();
			constexpr uint32_t columns = block_bytes / sizeof(T);
			const AscendC::DataCopyParams copy{rows, 1, 0, key_dim / columns - 1};
			for (uint32_t block = 0; block < key_dim / columns; ++block) {
				// VEC writes one extra row per physical NZ column block.
				const uint32_t source = block * (chunk_size + 1) * columns;
				const uint32_t destination = block * columns;
				AscendC::DataCopy(qg[destination], qNz[source], copy);
				AscendC::DataCopy(kg[destination], kNz[source], copy);
			}
		}
		AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(event);
		AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(event);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::StoreChunkMatrix(
		GM_ADDR destination, const AscendC::LocalTensor<T>& nz, uint32_t pair)
	{
		const uint64_t row = static_cast<uint64_t>(pair) * tokens_per_prepare_pair + subid * chunk_size;
		if (!destination || row >= seq_len) {
			return;
		}
		const auto remaining = seq_len - row;
		const auto rows = static_cast<uint16_t>(remaining < chunk_size ? remaining : chunk_size);
		constexpr uint32_t columns = block_bytes / sizeof(T);
		static_assert(chunk_size == 2 * columns);
		AscendC::GlobalTensor<T> nd;
		nd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination) + row * chunk_size);
		nd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
		// Pure MTE3 path inside async WindowForwardVector pipeline (zero PIPE_V stalls).
		const AscendC::DataCopyParams copy{rows, 1, 0, 1};
		AscendC::DataCopy(nd, nz, copy);
		AscendC::DataCopy(nd[columns], nz[columns * chunk_size], copy);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::StoreChunkMatrixBurst(
		GM_ADDR destination, const AscendC::LocalTensor<T>& nz, uint32_t pair,
		uint32_t stageUbOffset)
	{
		const uint64_t row = static_cast<uint64_t>(pair) * tokens_per_prepare_pair + subid * chunk_size;
		if (!destination || row >= seq_len) {
			return;
		}
		const auto remaining = seq_len - row;
		const auto rows = static_cast<uint16_t>(remaining < chunk_size ? remaining : chunk_size);
		constexpr uint32_t columns = block_bytes / sizeof(T);
		static_assert(chunk_size == 2 * columns);
		AscendC::GlobalTensor<T> nd;
		nd.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination) + row * chunk_size);
		nd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
		auto* nzPtr = reinterpret_cast<__ubuf__ uint16_t*>(nz.GetPhyAddr());
		if (stageUbOffset != 0xffffffffU) {
			// Wave 72A: Full-width 256B NZ -> ND via 8x DATA_BLOCK_COPY(stride=2) (replaces narrow Copy mask=16).
			auto stageT = Ub(stageUbOffset).template ReinterpretCast<T>();
			auto* dstPtr = reinterpret_cast<__ubuf__ uint16_t*>(stageT.GetPhyAddr());
			__VEC_SCOPE__ {
				using namespace AscendC::MicroAPI;
				MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
				RegTensor<uint16_t> l0, l1, l2, l3, r0, r1, r2, r3;
				DataCopy(l0, nzPtr + 0U);
				DataCopy(l1, nzPtr + 128U);
				DataCopy(l2, nzPtr + 256U);
				DataCopy(l3, nzPtr + 384U);
				DataCopy(r0, nzPtr + 512U);
				DataCopy(r1, nzPtr + 640U);
				DataCopy(r2, nzPtr + 768U);
				DataCopy(r3, nzPtr + 896U);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 0U,   l0, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 16U,  r0, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 256U, l1, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 272U, r1, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 512U, l2, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 528U, r2, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 768U, l3, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 784U, r3, 2U, all16);
			}
			AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(6);
			AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(6);
			AscendC::DataCopy(nd, stageT, rows * chunk_size);
			return;
		}
		auto stageT = Ub(state_export_ub_).template ReinterpretCast<T>();
		auto* dstPtr = reinterpret_cast<__ubuf__ uint16_t*>(stageT.GetPhyAddr());
		constexpr uint32_t stripRows = 16U;
		for (uint32_t r = 0U; r < rows; r += stripRows) {
			const uint32_t cnt = (rows - r < stripRows) ? (rows - r) : stripRows;
			auto* srcL = nzPtr + r * columns;
			auto* srcR = nzPtr + (chunk_size + r) * columns;
			__VEC_SCOPE__ {
				using namespace AscendC::MicroAPI;
				MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
				RegTensor<uint16_t> l0, l1, r0, r1;
				DataCopy(l0, srcL + 0U);
				DataCopy(l1, srcL + 128U);
				DataCopy(r0, srcR + 0U);
				DataCopy(r1, srcR + 128U);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 0U,   l0, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 16U,  r0, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 256U, l1, 2U, all16);
				DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(dstPtr + 272U, r1, 2U, all16);
			}
			AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(6);
			AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(6);
			AscendC::DataCopy(nd[r * chunk_size], stageT, cnt * chunk_size);
			AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(6);
			AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(6);
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_to_l1_mm(uint32_t pair, uint32_t mm, uint32_t m_ub) {
		AscendC::LocalTensor<uint8_t> m_ub_addr = Ub(addrUB[m_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> mm_addr = L1b(addrL1[mm]*l1_addr_unit + chunk_size*chunk_size*sizeof(T)*subid);

		this->template ub_l1_single<chunk_size, chunk_size, sizeof(T)>(m_ub_addr, mm_addr);
		StoreChunkMatrix(akk_cache_, m_ub_addr.template ReinterpretCast<T>(), pair);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_to_l1_masked_qk(uint32_t pair, uint32_t masked_qk, uint32_t masked_qk_ub) {
		AscendC::LocalTensor<uint8_t> masked_qk_ub_addr = Ub(addrUB[masked_qk_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> masked_qk_addr = L1b(addrL1[masked_qk]*l1_addr_unit + chunk_size*chunk_size*sizeof(T)*subid);

		this->template ub_l1_single<chunk_size, chunk_size, sizeof(T)>(masked_qk_ub_addr, masked_qk_addr);
		StoreChunkMatrix(aqk_cache_, masked_qk_ub_addr.template ReinterpretCast<T>(), pair);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::BindStateCache(
		GM_ADDR h, uint32_t count, uint32_t segment, uint32_t head, uint32_t chunkOffset)
	{
		h_cache_ = nullptr;
		h_cache_slots_ = 0;
		if (!h) {
			return;
		}
		const auto* offsets = reinterpret_cast<__gm__ const int32_t*>(cu_base);
		if (segment < h_prefix_segment_) {
			h_prefix_segment_ = 0;
			h_prefix_chunks_ = 0;
		}
		while (h_prefix_segment_ < segment) {
			const auto rows = static_cast<uint32_t>(offsets[h_prefix_segment_ + 1] - offsets[h_prefix_segment_]);
			h_prefix_chunks_ += (rows + chunk_size - 1) / chunk_size;
			++h_prefix_segment_;
		}
		const uint32_t startChunk = h_prefix_chunks_ + chunkOffset;
		if (startChunk < count) {
			const uint64_t matrix = static_cast<uint64_t>(startChunk) * hv_real + head;
			const uint64_t offset = matrix * key_dim * value_dim + subid * (state_v_first_ ? state_k_half : state_half_elems);
			h_cache_ = h + offset * sizeof(T);
			h_cache_slots_ = count - startChunk;
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_to_l1_s1(uint32_t chunk, uint32_t s1, uint32_t s1_ub) {
		AscendC::LocalTensor<uint8_t> s1_ub_addr = Ub(addrUB[s1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s1_addr = L1b(addrL1[s1]*l1_addr_unit + state_k_half*fractal_len*sizeof(T)*subid);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 0 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	this->template ub_gm_single<64,128,2>(tmp_gm, s1_ub_addr);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// 	arrive_cnt ++;
		// }
		// pipe_barrier(PIPE_ALL);
		this->template ub_l1_dst_strided_nz<state_k_half, value_dim, sizeof(T)>(s1_ub_addr, s1_addr);
		if (h_cache_ && chunk < h_cache_slots_ && static_cast<uint64_t>(chunk) * chunk_size < seq_len) {
			AscendC::GlobalTensor<T> h;
			const uint64_t offset = static_cast<uint64_t>(chunk) * hv_real * key_dim * value_dim;
			h.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h_cache_) + offset);
			const auto nz = s1_ub_addr.template ReinterpretCast<T>();
			if (state_v_first_) {
				// Keep CACHE_MODE_DISABLE on cross-lane 128B interleaved writes (avoids +11.4% L2 false sharing).
				h.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				StoreVFirstHalf<T, true>(h, nz);
				return;
			}
			// !state_v_first_ issues 512x32B single-lane strided writes; L2 write-combining cuts latency -23.8%.
			h.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
			constexpr uint32_t columns = block_bytes / sizeof(T);
			const AscendC::DataCopyParams copy{state_k_half, 1, 0, value_dim / columns - 1};
			for (uint32_t block = 0; block < value_dim / columns; ++block) {
				AscendC::DataCopy(h[block * columns], nz[block * state_k_half * columns], copy);
			}
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_to_l1_v_corr1(int loop_id, uint32_t v_corr1, uint32_t v_corr1_ub) {
		AscendC::LocalTensor<uint8_t> v_corr1_ub_addr = Ub(addrUB[v_corr1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> v_corr1_addr = L1b(addrL1[v_corr1]*l1_addr_unit + chunk_half_rows*fractal_len*sizeof(T)*subid);

		this->template ub_l1_src_strided_dst_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(v_corr1_ub_addr, v_corr1_addr);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ub_to_gm_out1(int loop_id, uint32_t out1_ub) {
		AscendC::LocalTensor<uint8_t> out_ub_addr = Ub(addrUB[out1_ub]*ub_addr_unit);

		// 尾块:本半 chunk 的头内行基 = chunk_size*out_cnt + chunk_half_rows*subid;只写有效行,valid_rows<=0 整块跳过
		// (本函数无旗语,跳过不影响同步配平)
		const int64_t row_base = chunk_size*(int64_t)out_cnt + chunk_half_rows*(int64_t)subid;
		int64_t valid_rows = chunk_half_rows;
		if (HasTail && has_tail_) {
			valid_rows = (int64_t)seq_len - row_base;
		}
		if (IsVarlen || out_token_major) {
			// valid_rows 可能超过 16(尾块第二组):UB 槽只有 16 行,先钳到 chunk_half_rows
			const int64_t wr = valid_rows >= chunk_half_rows ? chunk_half_rows : valid_rows;
			if (wr > 0) {
				AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC, addrUB[out1_ub]*ub_addr_unit, chunk_half_rows*value_dim);
				AscendC::DataCopyParams dp;
				dp.blockCount = (uint16_t)wr; dp.blockLen = value_dim*sizeof(T)/block_bytes;
				dp.srcStride = 0;
				dp.dstStride = (uint32_t)(hv_real - 1)*value_dim*sizeof(T)/block_bytes;
				o_gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				AscendC::DataCopy(o_gm[row_base*hv_real*value_dim], src, dp);
			}
		} else if (valid_rows >= chunk_half_rows) {
			this->template ub_gm_single<chunk_half_rows, value_dim, 2>(o_gm[row_base*value_dim], (__ubuf__ void *)out_ub_addr.GetPhyAddr());
		} else if (valid_rows > 0) {
			AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC, addrUB[out1_ub]*ub_addr_unit, chunk_half_rows*value_dim);
			AscendC::DataCopy(o_gm[row_base*value_dim], src, (uint32_t)valid_rows*value_dim);
		}
		out_cnt ++;
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY, bool FirstPairReady, int FixedGateFlags>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_prepare_g1_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (STEADY) { syncCV.DirectWait<MTE1toMTE3_L1Release, 13U>(); } else { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_corr1); }
		AscendC::Mutex::Lock<PIPE_V>(qhat1_ub);
		AscendC::Mutex::Lock<PIPE_V>(gate_sc1_ub);
		AscendC::Mutex::Lock<PIPE_V>(gate_pre_a_ub);
		AscendC::Mutex::Lock<PIPE_V>(beta_a_ub);
		AscendC::Mutex::Lock<PIPE_V>(khat1_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(v_corr1_ub);
		if constexpr (!FirstPairReady) {
			if (STEADY || (iter >= 0 && iter < group_count)) vec_prepare_g1<0, FixedGateFlags>(iter, gate_sc1_ub, gate_pre_a_ub, beta_a_ub, qhat1_ub, khat1_ub);
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_v_corr1_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_v_corr1(iter - 1, v_corr1, v_corr1_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_qplus_kplus_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(gate_pre_a_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(v_corr1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(gate_sc1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(qhat1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(khat1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(beta_a_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_corr1);
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_MTE3>(qplus_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(kplusb_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(qplusb_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(kplus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_qplus_kplus(iter - 1, qd_auto_unroll_id_1, kd_auto_unroll_id_1, kd2_auto_unroll_id_1, qd2_auto_unroll_id_1, qplus_ub_auto_unroll_id_1, kplus_ub_auto_unroll_id_1, kplusb_ub_auto_unroll_id_1, qplusb_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_kminus_kres_u1(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_auto_unroll_id_1);
		    syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub2_auto_unroll_id_1);
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_auto_unroll_id_1);
		}
		AscendC::Mutex::Unlock<PIPE_MTE3>(kplusb_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kplus_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(qplusb_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(qplus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_auto_unroll_id_1);
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(masked_qk_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_MTE3>(gate_pre_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gate_sc1_ub);
		AscendC::Mutex::Lock<PIPE_V>(gate_pre_a_ub);
		AscendC::Mutex::Lock<PIPE_V>(qhat1_ub);
		AscendC::Mutex::Lock<PIPE_V>(khat1_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(beta_a_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(kres_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(kminus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_kminus_kres(iter - 1, ki_auto_unroll_id_1, kr_auto_unroll_id_1, gamma_auto_unroll_id_1, beta_auto_unroll_id_1, kminus_ub_auto_unroll_id_1, kres_ub_auto_unroll_id_1, gate_pre_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_iter_partial1_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kplus_score2_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(khat_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(gate_pre_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_b_ub4);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kres_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_auto_unroll_id_1);
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_auto_unroll_id_1);
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_auto_unroll_id_1);
		}
		AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub);
		AscendC::Mutex::Unlock<PIPE_V>(gate_pre_b_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kminus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4); }
		AscendC::Mutex::Unlock<PIPE_V>(qhat_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1); }
		    if constexpr (STEADY) { syncCV.DirectWait<MTE1toV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub); }
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub2);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub1);
		AscendC::Mutex::Lock<PIPE_V>(ss1_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_iter_partial1(iter - 1, s2_partial_ub, ss1_ub, score_delta_a_ub1, score_delta_a_ub2, gamma_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_iter_final1_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_kminus_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub2);
		AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_score2_ub);
		AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub3); }
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1); }
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub3); }
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub4);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
		AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub3);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_iter_final1(iter - 1, s2_ub, s2_partial_ub, score_delta_a_ub3, score_delta_a_ub4, gamma_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_s1_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(out2_ub);
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub); }
		}
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub3);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub4);
		AscendC::Mutex::Unlock<PIPE_V>(s2_ub);
		AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1); }
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2); }
		AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_s1(4 * (iter - 1) + 1, s2, s2_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_tril_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qplus); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kplus); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kplusb); }
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toV_UBReady>(beta_b_ub_auto_unroll_id_1); }
		}
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1); }
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub_auto_unroll_id_1); }
		    if constexpr (STEADY) { syncCV.DirectWait<MTE1toV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta_b_ub_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(l_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(qplus_kminus_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(masked_qk_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kplus_kminus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_tril(iter - 1, masked_qk_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, kplus_kminus_ub_auto_unroll_id_1, qplus_kminus_ub_auto_unroll_id_1, beta_b_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_v_corr2_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(l_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(masked_qk_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(qplus_kminus_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(kplus_kminus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_score2_ub); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_score2_ub); }
		    if constexpr (STEADY) { syncCV.DirectWait<MTE1toMTE3_L1Release, 3U>(); } else { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(masked_qk_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(beta_b_ub);
		AscendC::Mutex::Lock<PIPE_V>(kplus_score2_ub);
		AscendC::Mutex::Lock<PIPE_V>(v_corr2_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(masked_qk_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_v_corr2<0>(iter - 1, v_corr2_ub, kplus_score2_ub, beta_b_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_masked_qk_u1(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_masked_qk(2 * (iter - 1) + 1, masked_qk_auto_unroll_id_1, masked_qk_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_v_corr1_u0_x1(int iter, int group_count) {
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta_b_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(masked_qk_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub3_auto_unroll_id_1);
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub3);
		}
		AscendC::Mutex::Unlock<PIPE_V>(v_corr2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(masked_qk_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(kplus_score2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_corr2); }
		AscendC::Mutex::Lock<PIPE_V>(l_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(m1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(v_corr2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_v_corr1(iter - 1, v_corr2, v_corr2_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_out1_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(m1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_corr2);
		AscendC::Mutex::Unlock<PIPE_MTE3>(v_corr2_ub);
		AscendC::Mutex::Unlock<PIPE_V>(l_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (STEADY) { syncCV.DirectWait<FIXtoMTE3_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub); }
		AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_gm_out1(iter - 1, out1_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_tril_inv_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(masked_qk); }
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1); }
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kres); }
		AscendC::Mutex::Lock<PIPE_V>(m1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(m_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(l_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_tril_inv(iter - 1, m_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, m1_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_iter_partial2_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(m1_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(m_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(l_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2); }
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub2);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub1);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
		AscendC::Mutex::Lock<PIPE_V>(ss2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_iter_partial2(iter - 1, s1_partial_ub, ss2_ub, score_delta_b_ub1, score_delta_b_ub2, gamma_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_iter_final2_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub2);
		AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub1);
		AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub3); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub3); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4); }
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub3);
		AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub4);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_iter_final2(iter - 1, s1_ub_auto_unroll_id_1, s1_partial_ub, score_delta_b_ub3, score_delta_b_ub4, gamma_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_mm_u1(int iter, int group_count) {
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_score1_ub_auto_unroll_id_1);
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub); }
		}
		AscendC::Mutex::Unlock<PIPE_V>(s1_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub3);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub4);
		AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1); }
		AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_mm(2 * (iter - 1) + 1, mm_auto_unroll_id_1, m_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY, bool FirstPairReady>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_prepare_qplus_kplus_kminus_kres_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_auto_unroll_id_1);
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(qplus_ub);
		AscendC::Mutex::Lock<PIPE_V>(qplusb_ub);
		AscendC::Mutex::Lock<PIPE_V>(gate_pre_b_ub);
		AscendC::Mutex::Lock<PIPE_V>(gate_sc_ub);
		AscendC::Mutex::Lock<PIPE_V>(kplus_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kplusb_ub);
		AscendC::Mutex::Lock<PIPE_V>(qhat_ub);
		AscendC::Mutex::Lock<PIPE_V>(kminus_ub);
		AscendC::Mutex::Lock<PIPE_V>(khat_ub);
		AscendC::Mutex::Lock<PIPE_V>(kres_ub);
		if constexpr (!FirstPairReady) {
			if (STEADY || (iter >= 0 && iter < group_count)) vec_prepare_qplus_kplus_kminus_kres<0>(iter, qplus_ub, kplus_ub, kplusb_ub, qplusb_ub, kminus_ub, kres_ub, gate_pre_ub, qhat_ub, khat_ub, gate_sc_ub, gate_pre_b_ub);
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_s1_u1(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_s1(4 * (iter - 1) + 2, s1_auto_unroll_id_1, s1_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_out1_u0_x1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(gate_pre_ub);
		AscendC::Mutex::Unlock<PIPE_V>(qplus_ub);
		AscendC::Mutex::Unlock<PIPE_V>(kres_ub);
		AscendC::Mutex::Unlock<PIPE_V>(kminus_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub2_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(qplusb_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(kplus_ub);
		AscendC::Mutex::Unlock<PIPE_V>(kplusb_ub);
		AscendC::Mutex::Unlock<PIPE_V>(qhat_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_a_ub4_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(khat_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub1_auto_unroll_id_1);
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoMTE3_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub); }
		}
		AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_gm_out1(iter - 1, out2_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY, int FixedGateFlags>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_v_corr1_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1); }
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_score1_ub_auto_unroll_id_1); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_score1_ub_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kplus_score1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(v_corr1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_v_corr1<1>(iter - 1, v_corr1_ub_auto_unroll_id_1, kplus_score1_ub_auto_unroll_id_1, beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(kplus_score1_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(v_corr1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_corr1_auto_unroll_id_1); }
		AscendC::Mutex::Lock<PIPE_V>(gate_sc1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(khat1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(qhat1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(v_corr1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gate_pre_a_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(beta_a_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  vec_prepare_g1<1, FixedGateFlags>(iter - 0, gate_sc1_ub_auto_unroll_id_1, gate_pre_a_ub_auto_unroll_id_1, beta_a_ub_auto_unroll_id_1, qhat1_ub_auto_unroll_id_1, khat1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_v_corr1(iter - 1, v_corr1_auto_unroll_id_1, v_corr1_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_qplus_kplus_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub1_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_a_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(qhat1_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(khat1_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_sc1_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_pre_a_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(v_corr1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_corr1_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (STEADY) { syncCV.DirectWait<MTE1toMTE3_L1Release, 6U>(); } else { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kplusb); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kplus); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qplusb); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qplus); }
		}
		AscendC::Mutex::Lock<PIPE_MTE3>(kplus_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(qplusb_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(qplus_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(kplusb_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  ub_to_l1_qplus_kplus(iter - 0, qplus, kplus, kplusb, qplusb, qplus_ub, kplus_ub, kplusb_ub, qplusb_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_kminus_kres_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(kplusb_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kplus_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kplusb);
		    syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qplus_kminus_ub);
		}
		AscendC::Mutex::Unlock<PIPE_MTE3>(qplus_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kplus);
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qplusb);
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qplus);
		    syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub1);
		}
		AscendC::Mutex::Unlock<PIPE_MTE3>(qplusb_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2_auto_unroll_id_1); }
		}
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kminus); }
		    if constexpr (STEADY) { syncCV.DirectWait<MTE1toMTE3_L1Release, 6U>(); } else { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kres); }
		}
		AscendC::Mutex::Lock<PIPE_V>(beta_a_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub);
		AscendC::Mutex::Lock<PIPE_V>(khat1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gate_sc1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gate_pre_a_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(qhat1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(gate_pre_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(kminus_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(kres_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  ub_to_l1_kminus_kres(iter - 0, kminus, kres, gamma, beta, kminus_ub, kres_ub, gate_pre_ub, beta_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_iter_partial1_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(gate_pre_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kminus_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kres_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4_auto_unroll_id_1); }
		AscendC::Mutex::Unlock<PIPE_V>(khat_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_pre_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qplus_kminus_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(qhat_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta);
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kminus);
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma);
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kres);
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1_auto_unroll_id_1); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub1_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub2_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(ss1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_iter_partial1(iter - 1, s2_partial_ub_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, score_delta_a_ub1_auto_unroll_id_1, score_delta_a_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_iter_final1_u1(int iter, int group_count) {
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_kminus_ub);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub2_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub1_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub3_auto_unroll_id_1); }
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2); }
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub3_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub4_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub3_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_iter_final1(iter - 1, s2_ub_auto_unroll_id_1, s2_partial_ub_auto_unroll_id_1, score_delta_a_ub3_auto_unroll_id_1, score_delta_a_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_s1_u1_x1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub4_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub3_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1); }
		AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(s2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub4_auto_unroll_id_1);
		// Track these releases for a single window too. Later waits consume them
		// in Cube emission order, and the hardware phase persists across tasks.
		if (STEADY || (iter >= 0 && iter < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kminus); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qplusb); }
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1); }
		AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_s1(4 * (iter - 1) + 3, s2_auto_unroll_id_1, s2_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_tril_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub); }
		}
		if (STEADY || (iter >= 0 && iter < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma); }
		}
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toV_UBReady>(beta_b_ub); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub); }
		    if constexpr (STEADY) { syncCV.DirectWait<MTE1toV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta_b_ub); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub); }
		}
		AscendC::Mutex::Lock<PIPE_V>(kplus_kminus_ub);
		AscendC::Mutex::Lock<PIPE_V>(masked_qk_ub);
		AscendC::Mutex::Lock<PIPE_V>(qplus_kminus_ub);
		AscendC::Mutex::Lock<PIPE_V>(beta_b_ub);
		AscendC::Mutex::Lock<PIPE_V>(l_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  vec_tril(iter - 0, masked_qk_ub, l_ub, kplus_kminus_ub, qplus_kminus_ub, beta_b_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_masked_qk_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub);
		AscendC::Mutex::Unlock<PIPE_V>(qplus_kminus_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_score2_ub_auto_unroll_id_1); }
		AscendC::Mutex::Unlock<PIPE_V>(l_ub);
		AscendC::Mutex::Unlock<PIPE_V>(masked_qk_ub);
		AscendC::Mutex::Unlock<PIPE_V>(kplus_kminus_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub3_auto_unroll_id_1);
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_score2_ub_auto_unroll_id_1); }
		}
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(masked_qk); }
		AscendC::Mutex::Lock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(v_corr2_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kplus_score2_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(masked_qk_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  ub_to_l1_masked_qk(2 * iter, masked_qk, masked_qk_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_v_corr1_u1_x1(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_v_corr2<1>(iter - 1, v_corr2_ub_auto_unroll_id_1, kplus_score2_ub_auto_unroll_id_1, beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(masked_qk_ub);
		AscendC::Mutex::Unlock<PIPE_V>(v_corr2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(kplus_score2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(masked_qk);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_corr2_auto_unroll_id_1); }
		AscendC::Mutex::Lock<PIPE_V>(l_ub);
		AscendC::Mutex::Lock<PIPE_V>(m1_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(v_corr2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_l1_v_corr1(iter - 1, v_corr2_auto_unroll_id_1, v_corr2_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_out1_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(l_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_corr2_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(m1_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(v_corr2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (STEADY) { syncCV.DirectWait<FIXtoMTE3_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1); }
		AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_gm_out1(iter - 1, out1_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_tril_inv_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub3);
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_corr2_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_corr1_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_corr1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(m1_ub);
		AscendC::Mutex::Lock<PIPE_V>(l_ub);
		AscendC::Mutex::Lock<PIPE_V>(m_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  vec_tril_inv(iter - 0, m_ub, l_ub, m1_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_iter_partial2_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(m1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(l_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub2);
		AscendC::Mutex::Unlock<PIPE_V>(m_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4_auto_unroll_id_1); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub2_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(ss2_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub1_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_iter_partial2(iter - 1, s1_partial_ub_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, score_delta_b_ub1_auto_unroll_id_1, score_delta_b_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_iter_final2_u1_x1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub2_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub1_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(out2_ub_auto_unroll_id_1);
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub3_auto_unroll_id_1); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 2U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub3_auto_unroll_id_1); }
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4_auto_unroll_id_1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub3_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub4_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_iter_final2(iter - 1, s1_ub, s1_partial_ub_auto_unroll_id_1, score_delta_b_ub3_auto_unroll_id_1, score_delta_b_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_mm_u0(int iter, int group_count) {
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub3_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub4_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_score1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(s1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1); }
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm); }
		AscendC::Mutex::Lock<PIPE_MTE3>(m_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  ub_to_l1_mm(2 * iter, mm, m_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_s1_u0_x1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm);
		    if constexpr (!STEADY) { syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1); }
		}
		AscendC::Mutex::Lock<PIPE_V>(qhat_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub);
		AscendC::Mutex::Lock<PIPE_V>(qplus_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kminus_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kres_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gate_sc_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gate_pre_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(qplusb_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kplus_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kplusb_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(khat_ub_auto_unroll_id_1);
		if (STEADY || (iter >= 0 && iter < group_count))  ub_to_l1_s1(4 * iter, s1, s1_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_out1_u1_x1(int iter, int group_count) {
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  vec_prepare_qplus_kplus_kminus_kres<1>(iter - 0, qplus_ub_auto_unroll_id_1, kplus_ub_auto_unroll_id_1, kplusb_ub_auto_unroll_id_1, qplusb_ub_auto_unroll_id_1, kminus_ub_auto_unroll_id_1, kres_ub_auto_unroll_id_1, gate_pre_ub_auto_unroll_id_1, qhat_ub_auto_unroll_id_1, khat_ub_auto_unroll_id_1, gate_sc_ub_auto_unroll_id_1, gate_pre_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(qplusb_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(qplus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_pre_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(kplus_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(kres_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(kplusb_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(khat_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(out1_ub);
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_a_ub2);
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_a_ub4);
		}
		AscendC::Mutex::Unlock<PIPE_V>(kminus_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(qhat_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  if constexpr (STEADY) { syncCV.DirectWait<FIXtoMTE3_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1); }
		AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  ub_to_gm_out1(iter - 1, out2_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_v_corr1_u0_x2(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_auto_unroll_id_1);
		if (STEADY || (iter >= 0 && iter < group_count))  if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1); }
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_score1_ub); }
		    if constexpr (STEADY) { syncCV.DirectWait<FIXtoV_UBReady, 1U>(); } else { syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_score1_ub); }
		}
		AscendC::Mutex::Lock<PIPE_V>(beta_b_ub);
		AscendC::Mutex::Lock<PIPE_V>(kplus_score1_ub);
		AscendC::Mutex::Lock<PIPE_V>(v_corr1_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  vec_v_corr1<0>(iter - 0, v_corr1_ub, kplus_score1_ub, beta_b_ub);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::stage_finish_pipeline(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(kplus_score1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(v_corr1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub1);
		    if constexpr (!STEADY) { syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_corr2); }
		}
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
template <bool STEADY, bool FirstPairReady, int FixedGateFlags>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::RunPipelineStages(int iter, int groupCount) {
		stage_prepare_g1_u0<STEADY, FirstPairReady, FixedGateFlags>(iter, groupCount);
		stage_v_corr1_u0<STEADY>(iter, groupCount);
		stage_qplus_kplus_u1<STEADY>(iter, groupCount);
		stage_kminus_kres_u1<STEADY>(iter, groupCount);
		stage_iter_partial1_u0<STEADY>(iter, groupCount);
		stage_iter_final1_u0<STEADY>(iter, groupCount);
		stage_s1_u0<STEADY>(iter, groupCount);
		stage_tril_u1<STEADY>(iter, groupCount);
		stage_v_corr2_u0<STEADY>(iter, groupCount);
		stage_masked_qk_u1<STEADY>(iter, groupCount);
		stage_v_corr1_u0_x1<STEADY>(iter, groupCount);
		stage_out1_u0<STEADY>(iter, groupCount);
		stage_tril_inv_u1<STEADY>(iter, groupCount);
		stage_iter_partial2_u0<STEADY>(iter, groupCount);
		stage_iter_final2_u1<STEADY>(iter, groupCount);
		stage_mm_u1<STEADY>(iter, groupCount);
		stage_prepare_qplus_kplus_kminus_kres_u0<STEADY, FirstPairReady>(iter, groupCount);
		stage_s1_u1<STEADY>(iter, groupCount);
		stage_out1_u0_x1<STEADY>(iter, groupCount);
		stage_v_corr1_u1<STEADY, FixedGateFlags>(iter, groupCount);
		stage_qplus_kplus_u0<STEADY>(iter, groupCount);
		stage_kminus_kres_u0<STEADY>(iter, groupCount);
		stage_iter_partial1_u1<STEADY>(iter, groupCount);
		stage_iter_final1_u1<STEADY>(iter, groupCount);
		stage_s1_u1_x1<STEADY>(iter, groupCount);
		stage_tril_u0<STEADY>(iter, groupCount);
		stage_masked_qk_u0<STEADY>(iter, groupCount);
		stage_v_corr1_u1_x1<STEADY>(iter, groupCount);
		stage_out1_u1<STEADY>(iter, groupCount);
		stage_tril_inv_u0<STEADY>(iter, groupCount);
		stage_iter_partial2_u1<STEADY>(iter, groupCount);
		stage_iter_final2_u1_x1<STEADY>(iter, groupCount);
		stage_mm_u0<STEADY>(iter, groupCount);
		stage_s1_u0_x1<STEADY>(iter, groupCount);
		stage_out1_u1_x1<STEADY>(iter, groupCount);
		stage_v_corr1_u0_x2<STEADY>(iter, groupCount);
		stage_finish_pipeline<STEADY>(iter, groupCount);
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::PrepareBoundTaskFirstPair() {
		// The C/V pipeline is idle. Produce only the first pair's independent
		// Q/K/gate factors in its normal UB slots.
		AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
		vec_prepare_g1<0>(0, gate_sc1_ub, gate_pre_a_ub, beta_a_ub, qhat1_ub, khat1_ub);
		vec_prepare_qplus_kplus_kminus_kres<0>(0, qplus_ub, kplus_ub, kplusb_ub,
			qplusb_ub, kminus_ub, kres_ub, gate_pre_ub, qhat_ub, khat_ub, gate_sc_ub, gate_pre_b_ub);
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
		AscendC::PipeBarrier<PIPE_ALL>();
	}

template <typename T, bool IsVarlen, bool HasTail, bool FoldQueryScale, typename Policy>
	__aicore__ inline void WindowForward<T, IsVarlen, HasTail, FoldQueryScale, Policy>::ProcessBoundTask(
		int groupCount, bool firstPairReady, GM_ADDR outgoing, bool compactOutgoing, GM_ADDR savedH0) {
		const int pipelineStages = 2;
		syncCV.Init();

		AscendC::Mutex::Lock<PIPE_V>(s1_ub);
		if (has_istate) {
			LoadInitState((__ubuf__ void *)Ub(addrUB[s1_ub]*ub_addr_unit).GetPhyAddr(), savedH0, !firstPairReady);
		} else {
			InitState((__ubuf__ void *)Ub(addrUB[s1_ub]*ub_addr_unit).GetPhyAddr());
			if (savedH0 != nullptr) {
				AscendC::LocalTensor<float> stage(AscendC::TPosition::VECCALC,
					KdaAddrV(g_ub[0]), state_half_elems);
				AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
				AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
				AscendC::Duplicate(stage, 0.0f, state_half_elems);
				StoreInitState(stage, savedH0, !firstPairReady);
				AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
				AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
			}
		}
		AscendC::Mutex::Unlock<PIPE_V>(s1_ub);

		if ((gate_flags & 3) == 3) {
			if (firstPairReady) {
				RunPipelineStages<false, true, 3>(0, groupCount);
			} else {
				RunPipelineStages<false, false, 3>(0, groupCount);
			}
			for (int iter = pipelineStages - 1; iter < groupCount; iter++) {
				RunPipelineStages<true, false, 3>(iter, groupCount);
			}
			RunPipelineStages<false, false, 3>(groupCount, groupCount);
		} else {
			if (firstPairReady) {
				RunPipelineStages<false, true, -1>(0, groupCount);
			} else {
				RunPipelineStages<false, false, -1>(0, groupCount);
			}
			for (int iter = pipelineStages - 1; iter < groupCount; iter++) {
				RunPipelineStages<true, false, -1>(iter, groupCount);
			}
			RunPipelineStages<false, false, -1>(groupCount, groupCount);
		}

		syncCV.Finalize();

		// final_state:末组状态已全部落回 slot 23(epilogue 的 vec_iter_final 收尾),
		// V 管同序读 s_ub,无需额外同步;MTE3 写出由 V_MTE3(0) 自保。
		if (out_fstate || outgoing != nullptr) {
			StoreFinalState((__ubuf__ void *)Ub(addrUB[s1_ub]*ub_addr_unit).GetPhyAddr(), outgoing, compactOutgoing);
		}
	}

} // namespace KcpShmem::Arch35
#endif
