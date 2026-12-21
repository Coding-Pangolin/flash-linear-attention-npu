// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include <cstdint>

namespace KcpShmem {

#if defined(KCP_STAGE_TRACE) && defined(__DAV_C310_VEC__)

constexpr uint64_t kStageTraceMagic = 0x4B43505452414345ULL;  // "KCPTRACE"
// Upper 32 KiB [16..48 KiB) of fixed 48 KiB window.latch in SHMEM arena.
constexpr uint64_t kStageTraceOffset = 16ULL * 1024ULL;
constexpr uint32_t kStageTraceMaxSlots = 256U;
constexpr uint32_t kStageTraceWords = 16U;  // 128 B per slot (256 slots = 32 KiB)

enum TraceStage : uint32_t {
    kStagePrep = 0U,
    kStageSum = 1U,
    kStageFwd = 2U,
    kStageMerge = 3U,
};

struct StageTraceState {
    uint64_t tEntry = 0ULL;
    uint64_t tExit = 0ULL;
    uint64_t stageCyc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t commSendCyc = 0ULL;
    uint64_t commWaitCyc = 0ULL;
    uint64_t preRecvComputeCyc = 0ULL;
    uint64_t tLastRecvEnd = 0ULL;
    uint64_t tFirstCommBegin = 0ULL;
    uint64_t tLastCommEnd = 0ULL;
    uint64_t sendBeforeLastRecv = 0ULL;
    uint32_t sendCount = 0U;
    uint32_t recvCount = 0U;
    uint32_t computeDepth = 0U;
    uint32_t commDepth = 0U;
    uint32_t scheduleTag = 0U;

    __aicore__ inline void Begin()
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        tEntry = AscendC::GetSystemCycle();
    }

    __aicore__ inline uint64_t EnterCompute()
    {
        if (computeDepth++ == 0U) {
            return AscendC::GetSystemCycle();
        }
        return 0ULL;
    }

    __aicore__ inline void ExitCompute(uint32_t stage, uint64_t t0)
    {
        if (--computeDepth == 0U) {
            stageCyc[stage] += (AscendC::GetSystemCycle() - t0);
        }
    }

    __aicore__ inline uint64_t EnterComm()
    {
        if (commDepth++ == 0U) {
            const uint64_t now = AscendC::GetSystemCycle();
            if (tFirstCommBegin == 0ULL) {
                tFirstCommBegin = now;
            }
            return now;
        }
        return 0ULL;
    }

    __aicore__ inline void ExitSend(uint64_t t0)
    {
        if (--commDepth == 0U) {
            const uint64_t now = AscendC::GetSystemCycle();
            commSendCyc += (now - t0);
            tLastCommEnd = now;
            ++sendCount;
        }
    }

    __aicore__ inline void ExitWait(uint64_t t0)
    {
        if (--commDepth == 0U) {
            const uint64_t now = AscendC::GetSystemCycle();
            commWaitCyc += (now - t0);
            tLastCommEnd = now;
            tLastRecvEnd = now;
            preRecvComputeCyc = stageCyc[0] + stageCyc[1] + stageCyc[2] + stageCyc[3];
            sendBeforeLastRecv = commSendCyc;
            ++recvCount;
        }
    }

    __aicore__ inline void EndAndFlush(GM_ADDR arena, uint64_t latchOffset, uint32_t rank,
                                       uint32_t workers, uint32_t heads, uint32_t epoch,
                                       uint32_t worker, uint32_t lane, uint32_t controlWorker)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        tExit = AscendC::GetSystemCycle();
        uint32_t slot = 0xFFFFFFFFU;
        if (lane == 0U && worker < workers) {
            slot = worker;
        } else if (lane == 1U && worker == controlWorker) {
            slot = workers;
        }
        if (slot >= kStageTraceMaxSlots || arena == nullptr) {
            return;
        }
        const uint64_t compTotal = stageCyc[0] + stageCyc[1] + stageCyc[2] + stageCyc[3];
        const uint64_t lastRecvOff = (tLastRecvEnd > tEntry) ? (tLastRecvEnd - tEntry) : 0ULL;
        const uint64_t commSpan = (tLastCommEnd > tFirstCommBegin) ? (tLastCommEnd - tFirstCommBegin) : 0ULL;
        const uint64_t sendAfterRecv = commSendCyc - sendBeforeLastRecv;
        AscendC::LocalTensor<uint64_t> buf(AscendC::TPosition::VECCALC, 0, kStageTraceWords);
        buf.SetValue(0, kStageTraceMagic);
        buf.SetValue(1, static_cast<uint64_t>(epoch));
        buf.SetValue(2, static_cast<uint64_t>(rank & 0xFFU) |
                        (static_cast<uint64_t>(workers & 0xFFU) << 8) |
                        (static_cast<uint64_t>(heads & 0xFFU) << 16) |
                        (static_cast<uint64_t>(scheduleTag & 0xFFU) << 24));
        buf.SetValue(3, tExit - tEntry);
        buf.SetValue(4, compTotal);
        buf.SetValue(5, stageCyc[0]);
        buf.SetValue(6, stageCyc[1]);
        buf.SetValue(7, stageCyc[2]);
        buf.SetValue(8, stageCyc[3]);
        buf.SetValue(9, commSendCyc);
        buf.SetValue(10, commWaitCyc);
        buf.SetValue(11, preRecvComputeCyc);
        buf.SetValue(12, lastRecvOff);
        buf.SetValue(13, commSpan);
        buf.SetValue(14, sendAfterRecv);
        buf.SetValue(15, static_cast<uint64_t>(sendCount) | (static_cast<uint64_t>(recvCount) << 32));
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<uint64_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(arena + latchOffset + kStageTraceOffset) +
                            static_cast<uint64_t>(slot) * kStageTraceWords);
        AscendC::DataCopy(dst, buf, kStageTraceWords);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

struct StageComputeScope {
    StageTraceState* st;
    uint32_t stage;
    uint64_t t0;
    __aicore__ inline StageComputeScope(StageTraceState* s, uint32_t tg) : st(s), stage(tg), t0(0ULL)
    {
        if (st != nullptr) {
            t0 = st->EnterCompute();
        }
    }
    __aicore__ inline ~StageComputeScope()
    {
        if (st != nullptr) {
            st->ExitCompute(stage, t0);
        }
    }
};

struct StageSendScope {
    StageTraceState* st;
    uint64_t t0;
    __aicore__ inline StageSendScope(StageTraceState* s) : st(s), t0(0ULL)
    {
        if (st != nullptr) {
            t0 = st->EnterComm();
        }
    }
    __aicore__ inline ~StageSendScope()
    {
        if (st != nullptr) {
            st->ExitSend(t0);
        }
    }
};

struct StageWaitScope {
    StageTraceState* st;
    uint64_t t0;
    __aicore__ inline StageWaitScope(StageTraceState* s) : st(s), t0(0ULL)
    {
        if (st != nullptr) {
            t0 = st->EnterComm();
        }
    }
    __aicore__ inline ~StageWaitScope()
    {
        if (st != nullptr) {
            st->ExitWait(t0);
        }
    }
};

#define KCP_TRACE_COMPUTE(pObj, stageId) KcpShmem::StageComputeScope _kcpCompScope((pObj).stageTrace, (stageId))
#define KCP_TRACE_SEND_SCOPE(pObj) KcpShmem::StageSendScope _kcpSendScope((pObj).stageTrace)
#define KCP_TRACE_WAIT_SCOPE(pObj) KcpShmem::StageWaitScope _kcpWaitScope((pObj).stageTrace)
#define KCP_TRACE_TAG(pObj, tagVal) do { if ((pObj).stageTrace != nullptr && (pObj).stageTrace->scheduleTag == 0U) { (pObj).stageTrace->scheduleTag = (tagVal); } } while (0)
#define KCP_TRACE_SEND_BEGIN(pObj, varName) const uint64_t varName = ((pObj).stageTrace != nullptr) ? (pObj).stageTrace->EnterComm() : 0ULL
#define KCP_TRACE_SEND_END(pObj, varName) do { if ((pObj).stageTrace != nullptr) { (pObj).stageTrace->ExitSend(varName); } } while (0)
#define KCP_TRACE_WAIT_BEGIN(pObj, varName) const uint64_t varName = ((pObj).stageTrace != nullptr) ? (pObj).stageTrace->EnterComm() : 0ULL
#define KCP_TRACE_WAIT_END(pObj, varName) do { if ((pObj).stageTrace != nullptr) { (pObj).stageTrace->ExitWait(varName); } } while (0)

#else

#define KCP_TRACE_COMPUTE(pObj, stageId) ((void)0)
#define KCP_TRACE_SEND_SCOPE(pObj) ((void)0)
#define KCP_TRACE_WAIT_SCOPE(pObj) ((void)0)
#define KCP_TRACE_TAG(pObj, tagVal) ((void)0)
#define KCP_TRACE_SEND_BEGIN(pObj, varName) ((void)0)
#define KCP_TRACE_SEND_END(pObj, varName) ((void)0)
#define KCP_TRACE_WAIT_BEGIN(pObj, varName) ((void)0)
#define KCP_TRACE_WAIT_END(pObj, varName) ((void)0)

#endif

} // namespace KcpShmem
