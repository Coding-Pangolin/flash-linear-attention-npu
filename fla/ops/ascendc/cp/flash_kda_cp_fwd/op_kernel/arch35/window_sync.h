// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include <stdint.h>

#include "kernel_operator.h"

namespace KcpShmem::Arch35 {

constexpr uint32_t key_dim = 128;
constexpr uint32_t value_dim = 128;
constexpr uint32_t chunk_size = 32;
constexpr uint32_t chunk_half_rows = chunk_size / 2;
constexpr uint32_t tokens_per_group = 4 * chunk_size;
constexpr int32_t fractal_len = 16;
constexpr int32_t fractal_elems = fractal_len * fractal_len;
constexpr uint32_t state_k_half = key_dim / 2;
constexpr uint32_t value_tile = value_dim / 4;
constexpr uint32_t l1_window_bytes = 512 * 1024;
constexpr uint32_t ub_addr_unit = 512;
constexpr uint32_t l1_addr_unit = 1024;

#define FIXtoMTE3_L1Release  0
#define FIXtoMTE3_UBReady  2
#define FIXtoV_UBReady 3
#define MTE1toV_UBReady 5
#define VtoFIX_UBRelease 6
#define VtoMTE1_UBRelease 8
#define MTE3toMTE1_L1Ready 9
#define MTE3toMTE1_UBRelease 11
#define MTE1toMTE3_L1Release 12
#define MTE3toFIX_UBRelease 14

#ifdef __CCE_KT_TEST__
#undef __aicore__
#define __aicore__
#else
#undef __aicore__
#define __aicore__ [aicore]
#endif

struct RegQueue64 {
    uint32_t mask = 0;
    uint32_t shift = 0;
    uint64_t fifo = 0;
    __aicore__ inline void Reset() { mask = 0; shift = 0; fifo = 0; }
    __aicore__ inline void Push(uint32_t buffid) {
        mask |= (1U << buffid);
        fifo |= (static_cast<uint64_t>(buffid) << shift);
        shift += 5U;
    }
    __aicore__ inline uint32_t Pop() {
        const uint32_t id = static_cast<uint32_t>(fifo & 31ULL);
        fifo >>= 5U;
        shift -= 5U;
        mask &= ~(1U << id);
        return id;
    }
};

struct RegQueue128 {
    uint32_t mask = 0;
    uint32_t shift = 0;
    uint64_t lo = 0;
    uint64_t hi = 0;
    __aicore__ inline void Reset() { mask = 0; shift = 0; lo = 0; hi = 0; }
    __aicore__ inline void Push(uint32_t buffid) {
        mask |= (1U << buffid);
        if (shift < 60U) {
            lo |= (static_cast<uint64_t>(buffid) << shift);
        } else {
            hi |= (static_cast<uint64_t>(buffid) << (shift - 60U));
        }
        shift += 5U;
    }
    __aicore__ inline uint32_t Pop() {
        const uint32_t id = static_cast<uint32_t>(lo & 31ULL);
        lo = (lo >> 5U) | ((hi & 31ULL) << 55U);
        hi >>= 5U;
        shift -= 5U;
        mask &= ~(1U << id);
        return id;
    }
};

#if defined(__DAV_C310_CUBE__)
class SyncCV
{
public:
    RegQueue64 qMte3L1;
    RegQueue64 qVFix;
    RegQueue64 qMte3Fix;
    RegQueue64 qVMte1;
    RegQueue64 qMte3Mte1Ub;

    uint32_t cFixL1 = 0, cFixV = 0, cMte1L1 = 0;
    uint32_t cVFix = 0, cMte3Fix = 0, cMte3L1 = 0;

    __aicore__ inline void Init() {
        qMte3L1.Reset();
        qVFix.Reset();
        qMte3Fix.Reset();
        qVMte1.Reset();
        qMte3Mte1Ub.Reset();
        for (int i = 0; i < 8; i++) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
    }

    template <uint32_t type>
    __aicore__ inline void SetIntraBlock(uint32_t buffid) {
        if constexpr (type == FIXtoMTE3_L1Release) {
            const uint32_t flag = type + ((cFixL1++ >> 3U) & 1U);
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(flag);
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(flag + 16);
        } else if constexpr (type == FIXtoV_UBReady) {
            const uint32_t flag = type + ((cFixV++ >> 3U) & 1U);
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(flag);
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(flag + 16);
        } else if constexpr (type == FIXtoMTE3_UBReady) {
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type);
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type + 16);
        } else if constexpr (type == MTE1toMTE3_L1Release) {
            const uint32_t flag = type + ((cMte1L1++ >> 3U) & 1U);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(flag);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(flag + 16);
        } else if constexpr (type == MTE1toV_UBReady) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type + 16);
        } else if constexpr (type == MTE3toMTE1_L1Ready) {
            qMte3L1.Push(buffid);
        } else if constexpr (type == VtoFIX_UBRelease) {
            qVFix.Push(buffid);
        } else if constexpr (type == MTE3toFIX_UBRelease) {
            qMte3Fix.Push(buffid);
        } else if constexpr (type == VtoMTE1_UBRelease) {
            qVMte1.Push(buffid);
        } else if constexpr (type == MTE3toMTE1_UBRelease) {
            qMte3Mte1Ub.Push(buffid);
        }
    }

    template <uint32_t type>
    __aicore__ inline void WaitIntraBlock(uint32_t buffid) {
        const uint32_t bit = 1U << buffid;
        if constexpr (type == MTE3toMTE1_L1Ready) {
            while ((qMte3L1.mask & bit) != 0U) {
                qMte3L1.Pop();
                const uint32_t flag = type + ((cMte3L1++ >> 3U) & 1U);
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(flag);
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(flag + 16);
            }
        } else if constexpr (type == VtoFIX_UBRelease) {
            while ((qVFix.mask & bit) != 0U) {
                qVFix.Pop();
                const uint32_t flag = type + ((cVFix++ >> 3U) & 1U);
                AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(flag);
                AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(flag + 16);
            }
        } else if constexpr (type == MTE3toFIX_UBRelease) {
            while ((qMte3Fix.mask & bit) != 0U) {
                qMte3Fix.Pop();
                const uint32_t flag = type + ((cMte3Fix++ >> 3U) & 1U);
                AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(flag);
                AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(flag + 16);
            }
        } else if constexpr (type == VtoMTE1_UBRelease) {
            while ((qVMte1.mask & bit) != 0U) {
                qVMte1.Pop();
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type);
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + 16);
            }
        } else if constexpr (type == MTE3toMTE1_UBRelease) {
            while ((qMte3Mte1Ub.mask & bit) != 0U) {
                qMte3Mte1Ub.Pop();
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type);
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + 16);
            }
        }
    }

    template <uint32_t type, uint32_t K>
    __aicore__ inline void DirectWait() {
        if constexpr (K > 0U) {
            #pragma unroll
            for (uint32_t i = 0; i < K; ++i) {
                if constexpr (type == MTE3toMTE1_L1Ready) {
                    const uint32_t flag = type + ((cMte3L1++ >> 3U) & 1U);
                    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(flag);
                    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(flag + 16);
                } else if constexpr (type == VtoFIX_UBRelease) {
                    const uint32_t flag = type + ((cVFix++ >> 3U) & 1U);
                    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(flag);
                    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(flag + 16);
                } else if constexpr (type == MTE3toFIX_UBRelease) {
                    const uint32_t flag = type + ((cMte3Fix++ >> 3U) & 1U);
                    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(flag);
                    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(flag + 16);
                } else if constexpr (type == VtoMTE1_UBRelease || type == MTE3toMTE1_UBRelease) {
                    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type);
                    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + 16);
                }
            }
        }
    }

    __aicore__ inline void Finalize() {
        for (int i = 0; i < 8; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
    }
};
#elif defined(__DAV_C310_VEC__)
class SyncCV
{
public:
    RegQueue128 qMte1L1;
    RegQueue64 qFixV;
    RegQueue64 qMte1V;
    RegQueue64 qFixMte3Ub;
    RegQueue64 qFixL1;

    uint32_t cVFix = 0, cMte3Fix = 0, cMte3L1 = 0;
    uint32_t cFixV = 0, cFixL1 = 0, cMte1L1 = 0;

    __aicore__ inline void Init() {
        qMte1L1.Reset();
        qFixV.Reset();
        qMte1V.Reset();
        qFixMte3Ub.Reset();
        qFixL1.Reset();
        // Pre-set only slots 0..3 used by GQK/Beta (0..1) and V (2..3) loads,
        // keeping V_MTE2(7) zero-initialized for vec_iter_half FP32 state staging.
        for (int i = 0; i < 4; i++) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }

    template <uint32_t type>
    __aicore__ inline void SetIntraBlock(uint32_t buffid) {
        if constexpr (type == VtoFIX_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(type + ((cVFix++ >> 3U) & 1U));
        } else if constexpr (type == VtoMTE1_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(type);
        } else if constexpr (type == MTE3toFIX_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(type + ((cMte3Fix++ >> 3U) & 1U));
        } else if constexpr (type == MTE3toMTE1_L1Ready) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(type + ((cMte3L1++ >> 3U) & 1U));
        } else if constexpr (type == MTE3toMTE1_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(type);
        } else if constexpr (type == MTE1toMTE3_L1Release) {
            qMte1L1.Push(buffid);
        } else if constexpr (type == FIXtoV_UBReady) {
            qFixV.Push(buffid);
        } else if constexpr (type == MTE1toV_UBReady) {
            qMte1V.Push(buffid);
        } else if constexpr (type == FIXtoMTE3_UBReady) {
            qFixMte3Ub.Push(buffid);
        } else if constexpr (type == FIXtoMTE3_L1Release) {
            qFixL1.Push(buffid);
        }
    }

    template <uint32_t type>
    __aicore__ inline void WaitIntraBlock(uint32_t buffid) {
        const uint32_t bit = 1U << buffid;
        if constexpr (type == MTE1toMTE3_L1Release) {
            while ((qMte1L1.mask & bit) != 0U) {
                qMte1L1.Pop();
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type + ((cMte1L1++ >> 3U) & 1U));
            }
        } else if constexpr (type == FIXtoV_UBReady) {
            while ((qFixV.mask & bit) != 0U) {
                qFixV.Pop();
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(type + ((cFixV++ >> 3U) & 1U));
            }
        } else if constexpr (type == MTE1toV_UBReady) {
            while ((qMte1V.mask & bit) != 0U) {
                qMte1V.Pop();
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(type);
            }
        } else if constexpr (type == FIXtoMTE3_UBReady) {
            while ((qFixMte3Ub.mask & bit) != 0U) {
                qFixMte3Ub.Pop();
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type);
            }
        } else if constexpr (type == FIXtoMTE3_L1Release) {
            while ((qFixL1.mask & bit) != 0U) {
                qFixL1.Pop();
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type + ((cFixL1++ >> 3U) & 1U));
            }
        }
    }

    template <uint32_t type, uint32_t K>
    __aicore__ inline void DirectWait() {
        if constexpr (K > 0U) {
            #pragma unroll
            for (uint32_t i = 0; i < K; ++i) {
                if constexpr (type == MTE1toMTE3_L1Release) {
                    AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type + ((cMte1L1++ >> 3U) & 1U));
                } else if constexpr (type == FIXtoV_UBReady) {
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(type + ((cFixV++ >> 3U) & 1U));
                } else if constexpr (type == MTE1toV_UBReady) {
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(type);
                } else if constexpr (type == FIXtoMTE3_UBReady) {
                    AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type);
                } else if constexpr (type == FIXtoMTE3_L1Release) {
                    AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type + ((cFixL1++ >> 3U) & 1U));
                }
            }
        }
    }

    __aicore__ inline void Finalize() {
        for (int i = 0; i < 4; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }
};
#endif

} // namespace KcpShmem::Arch35
