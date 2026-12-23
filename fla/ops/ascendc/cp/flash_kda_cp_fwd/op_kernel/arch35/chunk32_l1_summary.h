#pragma once

#include "summary_offset.h"
#include "chunk_l1_gemm.h"
#include "prepare_cache.h"
#include "../forward_exchange.h"
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "window_forward.h"
#endif

namespace KcpSummary32 {
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
using namespace KcpShmem::Arch35;
#endif
#if defined(__DAV_C310_VEC__)
using namespace AscendC::MicroAPI;
#endif

constexpr uint32_t kRows = 32;
constexpr uint32_t kDim = 128;
constexpr uint32_t kWidth = 2 * kDim;
constexpr uint32_t kRowsPerPair = 2 * kRows;
constexpr uint32_t kWindow = 2 * kRowsPerPair;
constexpr uint32_t kPayload = kDim * kWidth;
constexpr uint32_t kCorrectionBytes = kRows * kWidth * sizeof(bfloat16_t);
constexpr uint32_t kOperandBanks = 2;
constexpr uint32_t kStateL1Bytes = kPayload * sizeof(bfloat16_t);
constexpr uint32_t kDecayBytes = kDim / 2 * sizeof(float);
constexpr uint32_t kDecaySlotStride = kOperandBanks * 2 * kDecayBytes;
// Two banks of decay tiles, one tile per producing AIV in each bank.
constexpr uint32_t kScratchBytes = kDecaySlotStride;
static_assert(kScratchBytes % kDecaySlotStride == 0);
// Summary-only L1 residency, above the K/K score slots and the generic GEMM buffers.
constexpr uint32_t kQPlusL1 = 180 * 1024;
constexpr uint32_t kQPlusBL1 = 196 * 1024;
constexpr uint32_t kStateL1 = 256 * 1024;
static_assert(kQPlusL1 + 2 * kRows * kDim * sizeof(bfloat16_t) <= kQPlusBL1);
static_assert(kQPlusBL1 + kRows * kDim * sizeof(bfloat16_t) <= kStateL1);
// Wave 9 (FusePreMerge64 in CacheOnly): reuse unused kStateL1 [256..336 KiB) for
// [W0|U0], W1, M10, and QPlus/QPlusB bank 1 (zero GM round-trip for PreMergeBlock64!).
constexpr uint32_t kPmWU0L1 = kStateL1;                                // [32, 256] BF16 NZ (16 KiB: 256..272 KiB)
constexpr uint32_t kPmW1L1 = kPmWU0L1 + kRows * kWidth * 2;            // [32, 128] BF16 NZ (8 KiB:  272..280 KiB)
constexpr uint32_t kPmML1 = kPmW1L1 + kRows * kDim * 2;                // [32, 32]  BF16 NZ (2 KiB:  280..282 KiB)
constexpr uint32_t kQPlusL1Bank1 = 288 * 1024;                         // 2 lanes x 8 KiB   (16 KiB: 288..304 KiB)
constexpr uint32_t kQPlusBL1Bank1 = 304 * 1024;                        // 2 lanes x 4 KiB   (8 KiB:  304..312 KiB)
static_assert(kPmML1 + kRows * kRows * 2 <= kQPlusL1Bank1);
static_assert(kQPlusBL1Bank1 + kRows * kDim * 2 <= 336 * 1024);
template<bool FusePreMerge64>
__aicore__ inline uint32_t QPlusL1(uint32_t pair)
{
    if constexpr (FusePreMerge64) {
        return (pair & 1U) == 0U ? kQPlusL1 : kQPlusL1Bank1;
    }
    return kQPlusL1;
}
template<bool FusePreMerge64>
__aicore__ inline uint32_t QPlusBL1(uint32_t pair)
{
    if constexpr (FusePreMerge64) {
        return (pair & 1U) == 0U ? kQPlusBL1 : kQPlusBL1Bank1;
    }
    return kQPlusBL1;
}
__aicore__ inline GM_ADDR PmDecaySlot(GM_ADDR scratch, uint32_t pair, uint32_t lane)
{
    return scratch + ((pair & 3U) * 2U + lane) * (kDim * sizeof(float));
}
constexpr uint32_t kWL1 = 336 * 1024;
static_assert(kStateL1 + kStateL1Bytes <= kWL1);
static_assert(kWL1 + kRows * kDim * sizeof(bfloat16_t) <= 512 * 1024);
// Two pair banks, one 32x128 NZ operand per producer AIV.
constexpr uint32_t kNextWL1 = kWL1 + kRows * kDim * sizeof(bfloat16_t);
constexpr uint32_t kKeyResL1 = 352 * 1024;
constexpr uint32_t kKeyResBytes = kRows * kDim * sizeof(bfloat16_t);
static_assert(kNextWL1 + kRows * kDim * sizeof(bfloat16_t) <= kKeyResL1);
static_assert(kKeyResL1 + kOperandBanks * 2 * kKeyResBytes <= 512 * 1024);
__aicore__ inline uint32_t KeyResL1(uint32_t pair, uint32_t chunk)
{
    return kKeyResL1 + ((pair % kOperandBanks) * 2 + chunk) * kKeyResBytes;
}
constexpr uint32_t kRhsL1 = 384 * 1024;
constexpr uint32_t kRhsL1Bytes = kRows * kWidth * sizeof(bfloat16_t);
constexpr uint32_t kRhsL1End = kRhsL1 + kOperandBanks * 2 * kRhsL1Bytes;
static_assert(kKeyResL1 + kOperandBanks * 2 * kKeyResBytes <= kRhsL1);
static_assert(kRhsL1End <= 512 * 1024);
__aicore__ inline uint32_t RhsL1(uint32_t pair, uint32_t chunk)
{
    return kRhsL1 + ((pair % kOperandBanks) * 2 + chunk) * kRhsL1Bytes;
}
// The current pair drains before the next inverse is produced.
constexpr uint32_t kInverseL1 = kRhsL1End;
constexpr uint32_t kInverseL1Bytes = kRows * kRows * sizeof(bfloat16_t);
static_assert(kInverseL1 + 2 * kInverseL1Bytes <= 512 * 1024);
__aicore__ inline uint32_t InverseL1(uint32_t chunk)
{
    return kInverseL1 + chunk * kInverseL1Bytes;
}
// The summary has drained its RHS before this range holds FP32 M.
constexpr uint32_t kAffineMatrixL1 = kRhsL1;
static_assert(kAffineMatrixL1 + kDim * kDim * sizeof(float) <= kRhsL1End);
constexpr uint32_t kStateUb = 120 * 1024;
// Wave 9 (FusePreMerge64 in CacheOnly): reuse unused kStateUb [120..184 KiB) on AIV.
constexpr uint32_t kPmWu1Ub = kStateUb;                                // [16, 256] FP32 (16 KiB: 120..136 KiB)
constexpr uint32_t kPmPUb = kPmWu1Ub + 16 * 1024;                      // [16, 256] FP32 (16 KiB: 136..152 KiB)
constexpr uint32_t kPmSavedUb0 = kPmPUb + 16 * 1024;                   // [32, 128] BF16 NZ (8 KiB: 152..160 KiB)
constexpr uint32_t kPmSavedUb1 = kPmSavedUb0 + 8 * 1024;               // [32, 128] BF16 NZ (8 KiB: 160..168 KiB)
constexpr uint32_t kPmOutUb = kPmSavedUb1 + 8 * 1024;                  // [16, 256] BF16 ND (8 KiB: 168..176 KiB)
constexpr uint32_t kPmD0Ub = kPmOutUb + 8 * 1024;                      // [128] FP32 (512 B)
constexpr uint32_t kPmD1Ub = kPmD0Ub + 512;                            // [128] FP32 (512 B)
constexpr uint32_t kPmD64Ub = kPmD1Ub + 512;                           // [128] FP32 (512 B)
constexpr uint32_t kPmDTileUb = kPmOutUb + 10 * 1024;                  // [8, 128] FP32 (4 KiB: 178..182 KiB)
static_assert(kPmDTileUb + 4 * 1024 <= 184 * 1024);
__aicore__ inline uint32_t PmSavedUb(uint32_t pair)
{
    return (pair & 1U) == 0U ? kPmSavedUb0 : kPmSavedUb1;
}
constexpr uint32_t kCorrectionL1 = kInverseL1 + 2 * kInverseL1Bytes;
static_assert(kCorrectionL1 + kCorrectionBytes <= 512 * 1024);
constexpr uint32_t kScoreUb = 48 * 1024;
constexpr uint32_t kQScoreUb = 66 * 1024;
constexpr uint32_t kExchangeUb = 84 * 1024;
// U follows the FP32 projections in each AIV's UB.
constexpr uint32_t kUUb = kExchangeUb + (kRows / 2) * kWidth * sizeof(float);
constexpr uint32_t kNextUUb = 116 * 1024;
// Reuse the raw input area after K factors have been packed and their loads drained.
constexpr uint32_t kDeltaUb = 184 * 1024;
static_assert(kDeltaUb + kPayload * sizeof(float) / 2 <= 248 * 1024);
constexpr uint32_t kTracePairs = 8;
#if defined(KCP_SHMEM_SCAN_INVERSE_DETAIL)
constexpr uint32_t kTraceLaneBase = 17;
constexpr uint32_t kTraceLaneFields = 7;
constexpr uint32_t kTraceCubeFirstWuDone = kTraceLaneBase + 2 * kTraceLaneFields;
constexpr uint32_t kTraceFields = kTraceCubeFirstWuDone + 1;
enum LaneTraceField : uint32_t {
    kTraceScoresAcquired,
    kTraceTriangularReady,
    kTraceVectorInverseDone,
    kTraceState0Begin,
    kTraceState0Done,
    kTraceState1Begin,
    kTraceState1Done,
};
#else
constexpr uint32_t kTraceFields = 17;
#endif
// AIC/AIV scalar stores must not share a GM cache line.
constexpr uint32_t kTraceStride = 16;
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
static_assert(kRows == chunk_size && kWindow == tokens_per_group && kDim == key_dim);
#endif

struct Inputs {
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR gate;
    GM_ADDR beta;
    GM_ADDR alpha;  // exp(A_log), as supplied to the original chunk32 kernel.
    GM_ADDR bias;
    GM_ADDR payload;
    GM_ADDR scratch;
    GM_ADDR trace;
    GM_ADDR query = nullptr;
    GM_ADDR cache = nullptr;
    const KcpShmem::ForwardCaches* trainCaches = nullptr;
};

struct Schedule {
    uint32_t tokens;
    uint32_t heads;
    uint32_t tasks;
    uint32_t groups;
    GM_ADDR offsets;
    uint32_t firstTask = 0;
    uint32_t payloadBase = 0;
    uint32_t controlGroups = 0;
    uint32_t scratchStride = kScratchBytes;
    // The scheduler can bind one task or distribute the contiguous task range.
    uint32_t boundTask = static_cast<uint32_t>(-1);
    uint32_t gateFlags = 3;
    float lowerBound = -5.0f;
    const uint64_t (*inputStrides)[3] = nullptr;
    GM_ADDR repair = nullptr;
    KcpShmem::RuntimeMath math{};
    float queryScale = 0.0f;
    uint32_t cacheChunks = 0;
    uint32_t cacheHeads = 0;
    uint32_t qkGroup = 1;
};

__aicore__ inline GM_ADDR DecaySlot(GM_ADDR scratch, uint32_t pair, uint32_t lane)
{
    return scratch + ((pair % kOperandBanks) * 2 + lane) * kDecayBytes;
}

enum Flag : uint16_t {
    kOperandsReady,
    kScoresReady,
    kInverseReady,
    kProductsReady,
    kCorrectionReady,
    kResultReady,
    kStateStored,
    kDeltaSlotFree = 5,  // AIV -> AIC; kResultReady uses the reverse direction.
    kPmUbFree = 4,       // AIV -> AIC in CacheOnly+FusePreMerge64: UB [120..152 KiB) consumed.
};

template<Flag Id>
__aicore__ inline void WaitLanes()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(Id);
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(Id + 16);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template<Flag Id>
__aicore__ inline void SendLanes()
{
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(Id);
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(Id + 16);
}

template<Flag Id>
__aicore__ inline void WaitCube()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(Id);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template<Flag Id>
__aicore__ inline void WaitLanesMte1()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(Id);
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(Id + 16);
}

template<Flag Id>
__aicore__ inline void WaitLanesFix()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(Id);
    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(Id + 16);
}

template<Flag Id>
__aicore__ inline void WaitCubeMte2()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(Id);
}

template<Flag Id>
__aicore__ inline void WaitCubeV()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_V>(Id);
}

template<Flag Id>
__aicore__ inline void WaitCubeMte3()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(Id);
}

template<Flag Id>
__aicore__ inline void SendCube()
{
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(Id);
}

template<Flag Id>
__aicore__ inline void SendCubeV()
{
    AscendC::CrossCoreSetFlag<4, PIPE_V>(Id);
}

__aicore__ inline void Mark(const Inputs& input, uint32_t task, uint32_t pair, uint32_t field)
{
    if (input.trace != nullptr && task == 0 && pair < kTracePairs) {
        auto* times = reinterpret_cast<__gm__ int64_t*>(input.trace);
        times[(pair * kTraceFields + field) * kTraceStride] = AscendC::GetSystemCycle();
    }
}

#if defined(KCP_SHMEM_SCAN_INVERSE_DETAIL) && defined(__DAV_C310_VEC__)
__aicore__ inline void MarkLane(const Inputs& input, uint32_t task, uint32_t pair, LaneTraceField field)
{
    Mark(input, task, pair, kTraceLaneBase + AscendC::GetSubBlockIdx() * kTraceLaneFields + field);
}
#endif

__aicore__ inline uint32_t PairChunks(uint32_t totalChunks, uint32_t pair)
{
    return totalChunks - pair * 2 == 1 ? 1 : 2;
}

#if defined(__DAV_C310_CUBE__)
#if defined(KCP_SHMEM_SCAN_EARLY_WU)
template<uint32_t Lane>
__aicore__ inline void WaitInverseLane()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(kInverseReady + 16 * Lane);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template<uint32_t Lane>
__aicore__ inline void WaitInverseLaneMte1()
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(kInverseReady + 16 * Lane);
}
#endif

template <bool OverlapScores, bool SaveCache = false, bool FastSync = false, bool FusePreMerge64 = false>
__aicore__ inline void FormScores(WindowForward<bfloat16_t>& original, const Inputs& input, uint32_t task, uint32_t pair)
{
    if constexpr (FastSync) {
        // Both MTE3 producers publish score factors and RHS before this MTE1 wait.
        WaitLanesMte1<kOperandsReady>();
    } else {
        WaitLanes<kOperandsReady>();
    }
    Mark(input, task, pair, 4);
    original.copy_l1_to_l0ab_kplus_kminus(
        0, original.kplus_kminus_a_slot, original.kplus_kminus_b_slot,
        original.kd_auto_unroll_id_1_slot, original.kd2_auto_unroll_id_1_slot,
        original.ki_auto_unroll_id_1_slot);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    original.matmul_kplus_kminus(
        0, original.kplus_kminus_c_slot, original.kplus_kminus_a_slot, original.kplus_kminus_b_slot);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    const auto score = L0c<float>(original.addrL0C[original.kplus_kminus_c_slot] * l0_addr_unit);
    constexpr auto scoreUb = OverlapScores ? kScoreUb : kExchangeUb;
    original.template copy_l0c_to_ub_f32<false, 2 * kRows, kRows>(Ub<float>(scoreUb), score);
    if constexpr (SaveCache) {
        if constexpr (FastSync) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
        } else {
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        const uint32_t aBase = original.addrL0A[original.kplus_kminus_a_slot] * l0_addr_unit;
        const uint32_t qBase = QPlusL1<FusePreMerge64>(pair);
        const uint32_t qbBase = QPlusBL1<FusePreMerge64>(pair);
        original.template copy_l1_to_l0a<kRows, kDim, 0>(
            L1b<bfloat16_t>(qBase), L0a<bfloat16_t>(aBase));
        original.template copy_l1_to_l0a<kRows, kDim, 0>(
            L1b<bfloat16_t>(qBase + kRows * kDim * sizeof(bfloat16_t)),
            L0a<bfloat16_t>(aBase + kRows * kDim * sizeof(bfloat16_t)));
        original.template copy_l1_to_l0a<kRows / 2, kDim, 0>(
            L1b<bfloat16_t>(qbBase),
            L0a<bfloat16_t>(aBase + 2 * kRows * kDim * sizeof(bfloat16_t)));
        original.template copy_l1_to_l0a<kRows / 2, kDim, 0>(
            L1b<bfloat16_t>(qbBase + (kRows / 2) * kDim * sizeof(bfloat16_t)),
            L0a<bfloat16_t>(aBase + 2 * kRows * kDim * sizeof(bfloat16_t) + (kRows / 2) * kDim * sizeof(bfloat16_t)));
        // K and Q can both be in flight on FIX without reusing a pending event.
        constexpr uint32_t qEvent = FastSync ? 1U : 0U;
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qEvent);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qEvent);
        original.matmul_kplus_kminus(
            0, original.qplus_kminus_c_slot, original.kplus_kminus_a_slot, original.kplus_kminus_b_slot);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qEvent);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qEvent);
        const auto qscore = L0c<float>(original.addrL0C[original.qplus_kminus_c_slot] * l0_addr_unit);
        original.template copy_l0c_to_ub_f32<false, 2 * kRows, kRows>(Ub<float>(kQScoreUb), qscore);
        if constexpr (FastSync) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
            // M_MTE1 protects shared A/B. FIX_M protects Q's L0C before WU1.
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        } else {
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    SendLanes<kScoresReady>();
    Mark(input, task, pair, 5);
}

static constexpr AscendC::FixpipeConfig kPmFixRowMajorUb{AscendC::CO2Layout::ROW_MAJOR, true};

static_assert(CacheWuSlot<0>::offset == 0 && CacheWuSlot<1>::offset == 32 * 1024);
static_assert(kInverseL1Bytes <= CacheWuSlot<1>::offset && kRhsL1Bytes <= CacheWuSlot<1>::offset);
static_assert(CacheWuSlot<1>::offset + kInverseL1Bytes <= l0a_window_bytes);
static_assert(CacheWuSlot<1>::offset + kRhsL1Bytes <= l0b_window_bytes);
static_assert(CacheWuSlot<1>::offset + kRows * kWidth * sizeof(float) == 64 * 1024);
static_assert(128 * 1024 <= l0c_window_bytes);

template<uint32_t Lane>
__aicore__ inline __attribute__((always_inline)) void IssueCacheWu()
{
    using Slot = CacheWuSlot<Lane>;
    const auto a = L0a<bfloat16_t>(Slot::offset);
    AscendC::LoadData(a, L1b<bfloat16_t>(InverseL1(Lane)), AscendC::LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(Slot::event);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(Slot::event);
    AscendC::MmadParams mmWu{kRows, kWidth, kRows, 0, false, true};
    mmWu.disableGemv = true;
    AscendC::Mmad(L0c<float>(Slot::offset), a, L0b<bfloat16_t>(Slot::offset), mmWu);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(Slot::event);
}

template<uint32_t Lane>
__aicore__ inline __attribute__((always_inline)) void StoreCacheWu(GM_ADDR chunkCacheBase, GM_ADDR trainW, uint32_t validRows)
{
    using Slot = CacheWuSlot<Lane>;
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(Slot::event);
    const auto wu = L0c<float>(Slot::offset);
    const auto u = wu[kRows * kDim];
    AscendC::GlobalTensor<bfloat16_t> wGm, uGm;
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffW));
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffU));
    auto fix = AscendC::FixpipeParamsV220(kDim, kRows, kRows, kDim, false);
    fix.quantPre = QuantMode_t::F322BF16;
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(wGm, wu, fix);
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(uGm, u, fix);
    if (trainW != nullptr && validRows > 0U) {
        AscendC::GlobalTensor<bfloat16_t> wTrainGm;
        wTrainGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(trainW));
        wTrainGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        auto fixTrainW = AscendC::FixpipeParamsV220(kDim, static_cast<uint16_t>(validRows), kRows, kDim, false);
        fixTrainW.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(wTrainGm, wu, fixTrainW);
    }
}

__aicore__ inline __attribute__((always_inline)) void PreMergeCacheWu(uint32_t pair, GM_ADDR b10Addr, bool waitUbFree)
{
    // FIX already acquired WU0 for its GM stores. Both L1 writes precede FIX_MTE1(0).
    AscendC::DataCopyCO12DstParams fixWu0L1;
    fixWu0L1.nSize = kWidth; fixWu0L1.mSize = kRows;
    fixWu0L1.dstStride = kRows; fixWu0L1.srcStride = kRows;
    fixWu0L1.quantPre = QuantMode_t::F322BF16; fixWu0L1.nz2ndEn = false;
    AscendC::DataCopy(L1b<bfloat16_t>(kPmWU0L1), L0c<float>(CacheWuSlot<0>::offset), fixWu0L1);

    // Disjoint L0C slots in KiB: WU0 [0,32), WU1 [32,64), M [64,80), B10 [80,96), P [96,128).
    const auto a0 = L0a<bfloat16_t>(0);
    const auto a1 = L0a<bfloat16_t>(8 * 1024);
    const auto b0 = L0b<bfloat16_t>(0);
    const auto mL1 = L1b<bfloat16_t>(kPmML1);
    const auto wu1L0c = L0c<float>(CacheWuSlot<1>::offset);
    const auto mL0c = L0c<float>(64 * 1024);
    const auto b10L0c = L0c<float>(80 * 1024);
    const auto pL0c = L0c<float>(96 * 1024);

    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(CacheWuSlot<1>::event);
    AscendC::DataCopyCO12DstParams fixW1L1;
    fixW1L1.nSize = kDim; fixW1L1.mSize = kRows;
    fixW1L1.dstStride = kRows; fixW1L1.srcStride = kRows;
    fixW1L1.quantPre = QuantMode_t::F322BF16; fixW1L1.nz2ndEn = false;
    AscendC::DataCopy(L1b<bfloat16_t>(kPmW1L1), wu1L0c, fixW1L1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(0);

    if (waitUbFree) {
        WaitLanesFix<kPmUbFree>();
    }
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fixUb;
    fixUb.nSize = kWidth; fixUb.mSize = kRows;
    fixUb.srcStride = kRows; fixUb.dstStride = kWidth;
    fixUb.params.ndNum = 1; fixUb.dualDstCtl = 1; fixUb.subBlockId = false;
    AscendC::Fixpipe<float, float, kPmFixRowMajorUb>(Ub<float>(kPmWu1Ub), wu1L0c, fixUb);

    // Overlap M10 + B10 (L0C 64K/80K) with WU1 UB Fixpipe (L0C 32..64K)!
    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(0);
    AscendC::LoadData(a0, L1b<bfloat16_t>(kPmW1L1), AscendC::LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
    AscendC::LoadData(a1, L1b<bfloat16_t>(QPlusL1<true>(pair) + kRows * kDim * 2),
                      AscendC::LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
    AscendC::LoadData(b0, L1b<bfloat16_t>(KeyResL1(pair, 0)),
                      AscendC::LoadData2DParamsV2{0, 0, 2, 8, 2, 2, false, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);

    AscendC::MmadParams mm32x32{kRows, kRows, kDim, 0, false, true}; mm32x32.disableGemv = true;
    AscendC::MmadParams mmP32{kRows, kWidth, kRows, 0, false, true}; mmP32.disableGemv = true;
    AscendC::Mmad(mL0c, a0, b0, mm32x32);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
    AscendC::Mmad(b10L0c, a1, b0, mm32x32);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(2);

    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
    AscendC::DataCopyCO12DstParams fixM32;
    fixM32.nSize = kRows; fixM32.mSize = kRows;
    fixM32.dstStride = kRows; fixM32.srcStride = kRows;
    fixM32.quantPre = QuantMode_t::F322BF16; fixM32.nz2ndEn = false;
    AscendC::DataCopy(mL1, mL0c, fixM32);

    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(2);
    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(1);
    AscendC::GlobalTensor<bfloat16_t> b10Gm;
    b10Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b10Addr));
    b10Gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fixB10;
    fixB10.nSize = kRows; fixB10.mSize = kRows;
    fixB10.srcStride = kRows; fixB10.dstStride = kRows;
    fixB10.params.ndNum = 1;
    fixB10.quantPre = QuantMode_t::F322BF16;
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(b10Gm, b10L0c, fixB10);

    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(1);
    AscendC::LoadData(a0, mL1, AscendC::LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
    AscendC::LoadData(b0, L1b<bfloat16_t>(kPmWU0L1), AscendC::LoadData2DParamsV2{0, 0, 2, 16, 2, 16, true, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);

    AscendC::Mmad(pL0c, a0, b0, mmP32);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(3);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(3);
    AscendC::Fixpipe<float, float, kPmFixRowMajorUb>(Ub<float>(kPmPUb), pL0c, fixUb);
}

template<bool FusePreMerge64>
__aicore__ inline __attribute__((always_inline)) void FormCacheWuPair(
    const Inputs& input, const Schedule& schedule, uint32_t head, uint32_t tok0, uint32_t rows,
    uint32_t pair, uint32_t gc0, uint32_t count)
{
    // RhsL1 is ready at kOperandsReady. Stage both banks while the AIVs form inverses.
    const AscendC::LoadData2DParamsV2 rhs{0, 0, 2, 16, 2, 16, true, 0};
    AscendC::LoadData(L0b<bfloat16_t>(CacheWuSlot<0>::offset), L1b<bfloat16_t>(RhsL1(pair, 0)), rhs);
    if (count == 2) {
        AscendC::LoadData(L0b<bfloat16_t>(CacheWuSlot<1>::offset), L1b<bfloat16_t>(RhsL1(pair, 1)), rhs);
    }
#if defined(KCP_SHMEM_SCAN_EARLY_WU)
    WaitInverseLaneMte1<0>();
#else
    WaitLanesMte1<kInverseReady>();
#endif
    IssueCacheWu<0>();
#if defined(KCP_SHMEM_SCAN_EARLY_WU)
    WaitInverseLaneMte1<1>(); // Lane 1 signals even on a one-chunk tail.
#endif
    if (count == 2) {
        IssueCacheWu<1>();
    }

    // Queue both MMADs before the first FIX wait. Only GM addresses use global chunk indices.
    const uint32_t ch = KcpCache32::CacheHeadSlot(head, schedule.cacheHeads);
    const uint32_t r0 = gc0 * kRows;
    const uint32_t remaining = rows - r0;
    GM_ADDR trainW = input.trainCaches != nullptr ? input.trainCaches->w : nullptr;
    GM_ADDR tw0 = trainW == nullptr ? nullptr :
        trainW + (static_cast<uint64_t>(head) * schedule.tokens + tok0 + r0) * kDim * sizeof(bfloat16_t);
    StoreCacheWu<0>(KcpCache32::ChunkBase(input.cache, ch, schedule.cacheChunks, gc0), tw0,
                    remaining < kRows ? remaining : kRows);
    const bool prevMerged = FusePreMerge64 && pair > 0U;
    if (FusePreMerge64 && count == 2 && remaining >= kRowsPerPair) {
        const uint32_t cHeads = schedule.cacheHeads ? schedule.cacheHeads : schedule.heads;
        PreMergeCacheWu(pair, KcpCache32::PairB10Addr(input.cache, cHeads, schedule.cacheChunks, ch, gc0 / 2U),
                        prevMerged);
    } else {
        if (prevMerged) {
            WaitLanesFix<kPmUbFree>();
        }
        if (count == 2) {
            GM_ADDR tw1 = tw0 == nullptr ? nullptr : tw0 + kRows * kDim * sizeof(bfloat16_t);
            StoreCacheWu<1>(KcpCache32::ChunkBase(input.cache, ch, schedule.cacheChunks, gc0 + 1U), tw1,
                            remaining < kRowsPerPair ? remaining - kRows : kRows);
        }
    }
    // Drain all consumers before the next pair reuses score and premerge slots.
    AscendC::PipeBarrier<PIPE_ALL>();
    SendLanes<kStateStored>();
}

template <bool SaveCache = false, bool CacheOnly = false>
__aicore__ inline void FormWu(
    WindowForward<bfloat16_t>& original, KcpState::ChunkGemmTiles<kDim, kWidth, bfloat16_t>& gemm,
    uint32_t inverseOffset, uint32_t rhsOffset, uint32_t wOffset, uint32_t uOffset,
    GM_ADDR chunkCacheBase = nullptr, GM_ADDR trainW = nullptr, uint32_t validRows = kRows)
{
    gemm.ComputeWithRhsInL1<kRows, kWidth, kRows, true>(nullptr, inverseOffset, rhsOffset);
    const auto wu = gemm.ResultL0C();
    const auto u = wu[kRows * kDim];
    if constexpr (!CacheOnly) {
        original.template copy_l0c_to_l1_bf16<kRows, kDim>(L1b<bfloat16_t>(wOffset), wu);
        original.template copy_l0c_to_ub_bf16<true, 0, kRows, kDim>(Ub<bfloat16_t>(uOffset), u);
        original.template copy_l0c_to_ub_bf16<true, 1, kRows, kDim>(
            Ub<bfloat16_t>(uOffset), u[(kRows / 2) * 16]);
    }
    if constexpr (SaveCache) {
        AscendC::GlobalTensor<bfloat16_t> wGm, uGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffW));
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffU));
        auto fix = AscendC::FixpipeParamsV220(kDim, kRows, kRows, kDim, false);
        fix.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(wGm, wu, fix);
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(uGm, u, fix);
        if (trainW != nullptr && validRows > 0U) {
            AscendC::GlobalTensor<bfloat16_t> wTrainGm;
            wTrainGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(trainW));
        wTrainGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            auto fixTrainW = AscendC::FixpipeParamsV220(kDim, static_cast<uint16_t>(validRows), kRows, kDim, false);
            fixTrainW.quantPre = QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(wTrainGm, wu, fixTrainW);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template<typename Policy, typename Offset = int64_t, bool LogAlpha = false, bool OverlapScores = false, bool ReleaseDeltaEarly = false,
         bool SaveCache = false, bool CacheOnly = false, bool EOnly = false, bool TailOnly = false,
         bool FusePreMerge64 = false, bool FoldQueryScale = false, int FixedGateFlags = -1, bool allowTailSplit = true>
__aicore__ inline void Run(const Inputs& input, const Schedule& schedule)
{
    constexpr uint32_t stateW = EOnly ? kDim : kWidth;
    const uint32_t group = AscendC::GetBlockIdx() - schedule.controlGroups;
    auto* offsets = reinterpret_cast<__gm__ const Offset*>(schedule.offsets);
    const bool bound = schedule.boundTask < schedule.tasks;
    WindowForward<bfloat16_t> original;
    original.Init();
    AscendC::TPipe pipe;
    KcpState::ChunkGemmTiles<128, 256, bfloat16_t> gemm;
    gemm.Init(pipe);

    const uint32_t firstTask = bound ? schedule.boundTask : schedule.firstTask + group;
    const uint32_t taskEnd = bound ? schedule.boundTask + 1 : schedule.tasks;
    if constexpr (CacheOnly && allowTailSplit) {
        if (!bound && (schedule.tasks - schedule.firstTask) == schedule.heads) {
            const uint32_t seg = schedule.firstTask / schedule.heads;
            const uint32_t rows = offsets[seg + 1] - offsets[seg];
            const uint32_t chunks = (rows + kRows - 1) / kRows;
            const uint32_t pSplit = KcpCache32::TailSplitGroup(schedule.heads, schedule.groups, chunks);
            if (pSplit > 1U) {
                const uint32_t hBase = (schedule.heads / schedule.groups) * schedule.groups;
                const uint32_t tailHeads = schedule.heads - hBase;
                const uint32_t pairs = (rows + kRowsPerPair - 1) / kRowsPerPair;
                if constexpr (!TailOnly) {
                    const uint32_t tok0 = static_cast<uint32_t>(offsets[seg]);
                    for (uint32_t h = group; h < hBase; h += schedule.groups) {
                        const uint32_t task = schedule.firstTask + h;
                        for (uint32_t pair = 0; pair < pairs; ++pair) {
                            FormScores<true, true, false, FusePreMerge64>(original, input, task, pair);
                            const uint32_t count = PairChunks(chunks, pair);
                            FormCacheWuPair<FusePreMerge64>(
                                input, schedule, h, tok0, rows, pair, pair * 2U, count);
                        }
                        if constexpr (FusePreMerge64) {
                            if (pairs > 0U) {
                                WaitLanes<kPmUbFree>();
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
                const uint32_t tailIdx = group / pSplit;
                const uint32_t subId = group % pSplit;
                if (tailIdx < tailHeads) {
                    const uint32_t tok0 = static_cast<uint32_t>(offsets[seg]);
                    const uint32_t h = hBase + tailIdx;
                    const uint32_t task = schedule.firstTask + h;
                    uint32_t cBegin = 0, cEnd = 0;
                    KcpCache32::TailSplitChunkRange(chunks, pSplit, subId, cBegin, cEnd);
                    const uint32_t sChunks = cEnd - cBegin;
                    const uint32_t sPairs = (sChunks + 1U) / 2U;
                    for (uint32_t lp = 0; lp < sPairs; ++lp) {
                        FormScores<true, true, false, FusePreMerge64>(original, input, task, lp);
                        const uint32_t count = PairChunks(sChunks, lp);
                        const uint32_t gc0 = cBegin + lp * 2;
                        FormCacheWuPair<FusePreMerge64>(
                            input, schedule, h, tok0, rows, lp, gc0, count);
                    }
                    if constexpr (FusePreMerge64) {
                        if (sPairs > 0U) {
                            WaitLanes<kPmUbFree>();
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                return;
            }
        }
    }
    for (uint32_t task = firstTask; task < taskEnd; task += schedule.groups) {
        const uint32_t seq = task / schedule.heads;
        const uint32_t head = task - seq * schedule.heads;
        const uint32_t rows = offsets[seq + 1] - offsets[seq];
        const uint32_t chunks = (rows + kRows - 1) / kRows;
        const uint32_t pairs = (rows + kRowsPerPair - 1) / kRowsPerPair;
        if constexpr (CacheOnly) {
            const uint32_t tok0 = static_cast<uint32_t>(offsets[seq]);
            for (uint32_t pair = 0; pair < pairs; ++pair) {
                FormScores<true, true, false, FusePreMerge64>(original, input, task, pair);
                const uint32_t count = PairChunks(chunks, pair);
                FormCacheWuPair<FusePreMerge64>(
                    input, schedule, head, tok0, rows, pair, pair * 2U, count);
            }
            if constexpr (FusePreMerge64) {
                if (pairs > 0U) {
                    WaitLanes<kPmUbFree>();
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }
        GM_ADDR state = input.payload + static_cast<uint64_t>(task - schedule.payloadBase) * kDim * stateW * sizeof(float);
        if constexpr (OverlapScores) {
            if (pairs != 0) {
                FormScores<true, SaveCache>(original, input, task, 0);
            }
        }
        // A window consists of pairs (c0,c1) and (c2,c3). AIC issues the original
        // four rectangular K/K MMADs per pair and advances only valid states.
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            if constexpr (!OverlapScores) {
                FormScores<false, SaveCache>(original, input, task, pair);
            }
#if defined(KCP_SHMEM_SCAN_EARLY_WU)
            WaitInverseLane<0>();
#else
            WaitLanes<kInverseReady>();
#endif

            Mark(input, task, pair, 6);  // First factor/application GEMMs begin.
            const uint32_t count = PairChunks(chunks, pair);
            const uint32_t ch = KcpCache32::CacheHeadSlot(head, schedule.cacheHeads);
            GM_ADDR c0 = SaveCache ? KcpCache32::ChunkBase(input.cache, ch, schedule.cacheChunks, pair * 2) : nullptr;
            FormWu<SaveCache, false>(original, gemm, InverseL1(0), RhsL1(pair, 0), kWL1, kUUb, c0);
#if defined(KCP_SHMEM_SCAN_INVERSE_DETAIL)
            Mark(input, task, pair, kTraceCubeFirstWuDone);
#endif
#if defined(KCP_SHMEM_SCAN_EARLY_WU)
            // Projection shares UB with AIV1's inverse scratch. Its ready flag is
            // emitted even for a one-chunk tail and must be consumed each pair.
            WaitInverseLane<1>();
#endif
            for (uint32_t chunk = 0; chunk < count; ++chunk) {
                gemm.ProjectFromL1<kRows, stateW, kDim>(
                    chunk == 0 ? kWL1 : kNextWL1, kStateL1, kExchangeUb);
                if (chunk == 0) {
                    Mark(input, task, pair, 7);
                }
                SendLanes<kProductsReady>();
                if (chunk == 0 && count == 2) {
                    GM_ADDR c1 = SaveCache ? KcpCache32::ChunkBase(input.cache, ch, schedule.cacheChunks, pair * 2 + 1) : nullptr;
                    FormWu<SaveCache, false>(original, gemm, InverseL1(1), RhsL1(pair, 1), kNextWL1, kNextUUb, c1);
                }
                WaitLanes<kCorrectionReady>();
                if (chunk == 0) Mark(input, task, pair, 15);
                // Keep the full Delta MMAD and reuse one UB exchange area for E and M.
                gemm.ComputeFromTransposedL1Both<kDim, stateW, kRows>(KeyResL1(pair, chunk), kCorrectionL1);
                if (chunk == 0 && pair + 1 < pairs) {
                    // Both AIVs must finish packing the next pair before Fixpipe reuses UB.
                    WaitLanes<kDeltaSlotFree>();
                }
                if (chunk == 0) Mark(input, task, pair, 16);  // L0C ready to publish.
                gemm.PublishCols<kDim, stateW>(0, kDeltaUb);
                SendLanes<kResultReady>();
                if constexpr (OverlapScores) {
                    if (chunk + 1 == count && pair + 1 < pairs) {
                        // The current Delta Fixpipe drained before reusing L0C.
                        FormScores<true, SaveCache>(original, input, task, pair + 1);
                    }
                }
                WaitLanes<kStateStored>();
            }
            Mark(input, task, pair, 8);
        }
    }
}
#elif defined(__DAV_C310_VEC__)

// The reused raw loader uses UB [0,16 KiB) and addresses at and above 184 KiB.
// In CacheOnly the intervening space holds factors, scores, inverse and premerge tiles.
constexpr uint32_t KiB = 1024;
constexpr uint32_t kGate = 16 * KiB;
using CacheUb = WindowUbLayout<true, chunk_size, key_dim, value_dim, sizeof(bfloat16_t)>;
static_assert(CacheUb::g1 + kRows * kDim * sizeof(float) <= kGate);
static_assert(kPmDTileUb + 4 * KiB <= CacheUb::q);
static_assert(CacheUb::v + kRows * kDim * sizeof(bfloat16_t) == CacheUb::beta);
constexpr uint32_t kNormAux = 32 * KiB;
constexpr uint32_t kPlus = 48 * KiB;
constexpr uint32_t kMinus = 57 * KiB;
// The score view is below the current state's correction, Delta and resident buffers.
static_assert(kScoreUb == kPlus && kScoreUb + 2 * kRows * kRows * sizeof(float) <= kMinus);
constexpr uint32_t kRes = 66 * KiB;
constexpr uint32_t kPlusB = 75 * KiB;
static_assert(kQScoreUb == kRes && kQScoreUb + 2 * kRows * kRows * sizeof(float) <= kPlusB);
constexpr uint32_t kAqkUb = kMinus;
static_assert(kAqkUb + kRows * kRows * sizeof(bfloat16_t) <= kRes);
constexpr uint32_t kQPlus = kExchangeUb;
constexpr uint32_t kQPlusB = kQPlus + 9 * KiB;
constexpr uint32_t kBeta = 80 * KiB;
constexpr uint32_t kDecay = 81 * KiB;
constexpr uint32_t kCacheKOff = 98 * KiB;
constexpr uint32_t kCacheVOff = kCacheKOff + kRows * kDim * sizeof(bfloat16_t);
// Simultaneously live during export, including the extra row in each strided NZ tile.
constexpr uint32_t kNzBytes = (kRows + 1) * kDim * sizeof(bfloat16_t);
constexpr uint32_t kHalfNzBytes = (kRows / 2 + 1) * kDim * sizeof(bfloat16_t);
static_assert(kGate + 2 * 8 * KiB <= kNormAux && kNormAux + 2 * 8 * KiB <= kPlus);
static_assert(kPlus + kNzBytes <= kMinus && kMinus + kNzBytes <= kRes);
static_assert(kRes + kNzBytes <= kPlusB && kPlusB + kHalfNzBytes <= kBeta);
static_assert(kBeta + 2 * 256 <= kDecay && kDecay + 2 * 512 <= kQPlus);
static_assert(kQPlus + kNzBytes <= kQPlusB && kQPlusB + kHalfNzBytes <= kCacheKOff);
static_assert(kCacheVOff + kNzBytes <= kNextUUb);
constexpr uint32_t kRhsTile = kExchangeUb;
constexpr uint32_t kTriangular = 89 * KiB;
constexpr uint32_t kInvTmp = 95 * KiB;
constexpr uint32_t kInverse = 104 * KiB;
// After kScoresReady and MTE3_V(5), the inverse phase can reuse the Q and packed RHS tiles.
static_assert(kTriangular + kRows * kRows * sizeof(float) <= kInvTmp);
static_assert(kInvTmp + kRows * kRows * sizeof(float) <= kInverse);
constexpr uint32_t kAqkNdUb = 106 * KiB;
constexpr uint32_t kAkkNdUb = 108 * KiB;
static_assert(kAqkNdUb >= kInverse + kRows * kRows * sizeof(bfloat16_t));
static_assert(kAkkNdUb >= kAqkNdUb + kRows * kRows * sizeof(bfloat16_t));
static_assert(kAkkNdUb + kRows * kRows * sizeof(bfloat16_t) <= kNextUUb);
static_assert(kAkkNdUb + kRows * kRows * sizeof(bfloat16_t) <= kStateUb);
#if defined(KCP_SHMEM_SCAN_EARLY_WU)
// The first FormWu may publish U while AIV1 still uses the inverse buffers.
static_assert(kTriangular + kRows * kRows * sizeof(float) <= kUUb);
static_assert(kInvTmp + kRows * kRows * sizeof(float) <= kUUb);
static_assert(kUUb + (kRows / 2) * kDim * sizeof(bfloat16_t) <= kInverse);
#endif
constexpr uint32_t kResidentUb = kStateUb;
static_assert(kNextUUb + (kRows / 2) * kDim * sizeof(bfloat16_t) <= kResidentUb);
constexpr uint32_t kLaneRows = kDim / 2;
constexpr uint32_t kStateRowsPerTile = 16;
static_assert(kResidentUb + kLaneRows * kWidth * sizeof(float) <= 184 * KiB);

__aicore__ inline __ubuf__ void* RawUb(uint32_t bytes)
{
    return reinterpret_cast<__ubuf__ void*>(Ub(bytes).GetPhyAddr());
}

template<typename T>
__aicore__ inline AscendC::LocalTensor<T> TileUb(uint32_t bytes, uint32_t elements)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::VECCALC, bytes, elements);
}

template<uint32_t Bank, bool SaveCache = false, int FixedGateFlags = -1, typename Orig>
__aicore__ inline void PrefetchPrepare(Orig& original)
{
    original.template PrefetchGateBeta<Bank, SaveCache, FixedGateFlags>();
}

template<uint32_t Bank, bool SaveCache = false, bool Prefetched = false, int FixedGateFlags = -1, typename Orig>
__aicore__ inline void Prepare(Orig& original)
{
    if constexpr (SaveCache) {
        original.template PrepareGateBeta<Bank, true, FixedGateFlags, Prefetched>(
            RawUb(kGate + Bank * 8 * KiB), RawUb(kDecay + Bank * 512),
            RawUb(kBeta + Bank * 256), RawUb(kNormAux + 8 * KiB), RawUb(kNormAux));
    } else {
        original.template PrepareGateBeta<Bank, false, FixedGateFlags, Prefetched>(
            RawUb(kGate + Bank * 8 * KiB), RawUb(kDecay + Bank * 512),
            RawUb(kBeta + Bank * 256), nullptr, RawUb(kNormAux + Bank * 8 * KiB));
    }
}

template<typename Orig>
__aicore__ inline void PrefetchVChunk(Orig& original, uint32_t pair, uint32_t rows)
{
    const uint32_t lane = original.subid;
    const uint32_t start = pair * kRowsPerPair + lane * kRows;
    const uint32_t valid = start >= rows ? 0U : (rows - start < kRows ? rows - start : kRows);
    auto vPref = AscendC::LocalTensor<bfloat16_t>(
        AscendC::TPosition::VECCALC, original.KdaAddrV(original.v_ub[0]), kRows * kDim);
    if (valid < kRows) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(vPref.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), kRows * kDim);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
    if (valid != 0U) {
        if (original.inputStrides == nullptr) {
            AscendC::DataCopy(vPref, original.v_gm[KcpShmem::SummaryRowOffset(start, kDim)], valid * kDim);
        } else {
            original.template LoadViewRows<kDim>(vPref, original.v_gm, 2, start, valid);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
}

template<uint32_t Bank, bool SaveCache = false, bool CacheOnly = false, typename Orig>
__aicore__ inline void BuildKFactors(Orig& original, uint64_t row = 0)
{
    using namespace AscendC;
    if constexpr (SaveCache) {
        original.template vec_prepare_qplus_kplus_kminus_kres<Bank, true>(
            RawUb(kQPlus), RawUb(kQPlusB), RawUb(kPlus), RawUb(kPlusB), RawUb(kMinus), RawUb(kRes),
            RawUb(kGate + Bank * 8 * KiB), RawUb(kDecay + Bank * 512), row);
    } else {
        original.template vec_prepare_qplus_kplus_kminus_kres<Bank, false>(
            nullptr, nullptr, RawUb(kPlus), RawUb(kPlusB), RawUb(kMinus), RawUb(kRes),
            RawUb(kGate + Bank * 8 * KiB), RawUb(kDecay + Bank * 512), row);
    }
    if constexpr (CacheOnly) {
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
    } else {
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void PackStridedNz33ToUb(uint32_t dstUb, uint32_t srcUb)
{
    auto* src = reinterpret_cast<__ubuf__ bfloat16_t*>(TileUb<bfloat16_t>(srcUb, 33 * kDim).GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(TileUb<bfloat16_t>(dstUb, kRows * kDim).GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t s = 0; s < 8; ++s) {
            const uint32_t sOff = s * 33 * 16;
            const uint32_t dOff = s * 32 * 16;
            RegTensor<bfloat16_t> v0, v1, v2, v3;
            DataCopy(v0, src + sOff);
            DataCopy(v1, src + sOff + 128);
            DataCopy(v2, src + sOff + 256);
            DataCopy(v3, src + sOff + 384);
            DataCopy(dst + dOff, v0, bf16);
            DataCopy(dst + dOff + 128, v1, bf16);
            DataCopy(dst + dOff + 256, v2, bf16);
            DataCopy(dst + dOff + 384, v3, bf16);
        }
    }
}

__aicore__ inline void PrefetchPreMergeDecay(GM_ADDR scratch, uint32_t pair)
{
    using namespace AscendC;
    GlobalTensor<float> dBothGm;
    dBothGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(PmDecaySlot(scratch, pair, 0)));
    DataCopy(TileUb<float>(kPmD0Ub, 2 * kDim), dBothGm, 2 * kDim);
    SetFlag<HardEvent::MTE2_V>(3);
}

__aicore__ inline void FinishPreMergeScaleSavedAiv(
    GM_ADDR cacheBase, [[maybe_unused]] GM_ADDR scratch, uint32_t cacheHead, uint32_t cacheChunks,
    uint32_t gc0, uint32_t pair, uint32_t lane, bool setMte3Flag)
{
    using namespace AscendC;
    constexpr uint16_t stripe = 16;

    // D0 + D1 prefetched asynchronously before ExportInverse via PrefetchPreMergeDecay.
    WaitFlag<HardEvent::MTE2_V>(3);

    auto d0 = TileUb<float>(kPmD0Ub, kDim);
    auto d1 = TileUb<float>(kPmD1Ub, kDim);
    auto d64 = TileUb<float>(kPmD64Ub, kDim);
    auto saved = TileUb<bfloat16_t>(PmSavedUb(pair), kRows * kDim);
    auto dTiles = TileUb<float>(kPmDTileUb, 8 * 128);

    auto* d0Ub = reinterpret_cast<__ubuf__ float*>(d0.GetPhyAddr());
    auto* d1Ub = reinterpret_cast<__ubuf__ float*>(d1.GetPhyAddr());
    auto* d64Ub = reinterpret_cast<__ubuf__ float*>(d64.GetPhyAddr());
    auto* savedUb = reinterpret_cast<__ubuf__ bfloat16_t*>(saved.GetPhyAddr());
    auto* dtUb = reinterpret_cast<__ubuf__ float*>(dTiles.GetPhyAddr());

    // W24A: Deinterleave d0/d1 once into dtUb[0..63] (even) and dtUb[64..127] (odd),
    // then broadcast each 8-float stripe block via LoadDist::DIST_BLK (0 Copy/RV_VLDI/RV_SMEM_BAR).
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> d0Even, d0Odd, d1Even, d1Odd, d64Even, d64Odd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(d0Even, d0Odd, d0Ub);
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(d1Even, d1Odd, d1Ub);
        Mul(d64Even, d0Even, d1Even, fp32);
        Mul(d64Odd, d0Odd, d1Odd, fp32);
        DataCopy<float, StoreDist::DIST_INTLV_B32>(d64Ub, d64Even, d64Odd, fp32);
        if (lane == 0) {
            DataCopy(dtUb, d1Even, fp32);
            DataCopy(dtUb + 64, d1Odd, fp32);
        } else {
            DataCopy(dtUb, d0Even, fp32);
            DataCopy(dtUb + 64, d0Odd, fp32);
        }
    }
    PipeBarrier<PIPE_V>();

    // Runs BEFORE WaitCubeV<kStateStored>(): overlaps Cube PreMergeCacheWu.
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t s = 0; s < 8; ++s) {
            RegTensor<float> scEven, scOdd;
            DataCopy<float, LoadDist::DIST_BLK>(scEven, dtUb + s * 8);
            DataCopy<float, LoadDist::DIST_BLK>(scOdd, dtUb + 64 + s * 8);
            const uint32_t stripeBase = s * kRows * stripe;
            for (uint16_t blk = 0; blk < 4; ++blk) {
                RegTensor<bfloat16_t> x, lo, hi;
                RegTensor<float> even, odd;
                const uint32_t off = stripeBase + blk * 128;
                DataCopy(x, savedUb + off);
                Cast<float, bfloat16_t, bf2fZero>(even, x, bf16);
                Cast<float, bfloat16_t, bf2fOne>(odd, x, bf16);
                Mul(even, even, scEven, fp32);
                Mul(odd, odd, scOdd, fp32);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy(savedUb + off, lo, bf16);
            }
        }
    }

    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    GM_ADDR p0 = KcpCache32::ChunkBase(cacheBase, cacheHead, cacheChunks, gc0);
    GM_ADDR p1Addr = KcpCache32::ChunkBase(cacheBase, cacheHead, cacheChunks, gc0 + 1U);
    if (lane == 0) {
        GlobalTensor<float> d0Gm;
        d0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p0 + KcpCache32::kOffDecay));
        DataCopy(d0Gm, d64, kDim);
    }
    GlobalTensor<bfloat16_t> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
        (lane == 0) ? (p0 + KcpCache32::kOffKbar) : (p1Addr + KcpCache32::kOffQbar)));
    if (lane == 1) {
        dstGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopy(dstGm, saved, kRows * kDim);
    if (setMte3Flag) {
        SetFlag<HardEvent::MTE3_V>(2);
    }
}

__aicore__ inline void FinishPreMergeWuAiv(
    GM_ADDR cacheBase, uint32_t cacheHead, uint32_t cacheChunks,
    uint32_t gc0, uint32_t lane, bool sendUbFree, bool waitPrevOutMte3)
{
    using namespace AscendC;
    constexpr uint16_t kHalfRows = kRows / 2U;

    if (waitPrevOutMte3) {
        WaitFlag<HardEvent::MTE3_V>(4);
    }

    auto wu1 = TileUb<float>(kPmWu1Ub, kHalfRows * kWidth);
    auto p1 = TileUb<float>(kPmPUb, kHalfRows * kWidth);
    auto outW1 = TileUb<bfloat16_t>(kPmOutUb, kHalfRows * kDim);
    auto outU1 = TileUb<bfloat16_t>(kPmOutUb + 4 * KiB, kHalfRows * kDim);
    auto d0 = TileUb<float>(kPmD0Ub, kDim);

    auto* wu1Ub = reinterpret_cast<__ubuf__ float*>(wu1.GetPhyAddr());
    auto* p1Ub = reinterpret_cast<__ubuf__ float*>(p1.GetPhyAddr());
    auto* outW1Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(outW1.GetPhyAddr());
    auto* outU1Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(outU1.GetPhyAddr());
    auto* d0Ub = reinterpret_cast<__ubuf__ float*>(d0.GetPhyAddr());

    // Consume FP32 [W1|U1] and [P_W|P_U] from UB -> W1', U1'; immediately release UB & d0!
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> d0Even, d0Odd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(d0Even, d0Odd, d0Ub);

        for (uint16_t row = 0; row < kHalfRows; ++row) {
            RegTensor<float> wEven, wOdd, uEven, uOdd, pEven, pOdd;
            RegTensor<bfloat16_t> lo, hi;

            DataCopy<float, LoadDist::DIST_DINTLV_B32>(wEven, wOdd, wu1Ub + row * kWidth);
            Mul(wEven, wEven, d0Even, fp32);
            Mul(wOdd, wOdd, d0Odd, fp32);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, p1Ub + row * kWidth);
            Sub(wEven, wEven, pEven, fp32);
            Sub(wOdd, wOdd, pOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, wEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, wOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy(outW1Ub + row * kDim, lo, bf16);

            DataCopy<float, LoadDist::DIST_DINTLV_B32>(uEven, uOdd, wu1Ub + row * kWidth + kDim);
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(pEven, pOdd, p1Ub + row * kWidth + kDim);
            Sub(uEven, uEven, pEven, fp32);
            Sub(uOdd, uOdd, pOdd, fp32);
            Cast<bfloat16_t, float, f2bfZero>(lo, uEven, fp32);
            Cast<bfloat16_t, float, f2bfOne>(hi, uOdd, fp32);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
            DataCopy(outU1Ub + row * kDim, lo, bf16);
        }
    }

    if (sendUbFree) {
        // Release kPmWu1Ub/kPmPUb directly on PIPE_V (zero wait on W1/U1 GM MTE3!).
        SendCubeV<kPmUbFree>();
        SetFlag<HardEvent::V_MTE2>(3);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    GM_ADDR p1Addr = KcpCache32::ChunkBase(cacheBase, cacheHead, cacheChunks, gc0 + 1U);
    GlobalTensor<bfloat16_t> w1Gm, u1Gm;
    w1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1Addr + KcpCache32::kOffW));
    u1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p1Addr + KcpCache32::kOffU));
    DataCopy(w1Gm[lane * kHalfRows * kDim], outW1, kHalfRows * kDim);
    DataCopy(u1Gm[lane * kHalfRows * kDim], outU1, kHalfRows * kDim);
    if (sendUbFree) {
        SetFlag<HardEvent::MTE3_V>(4);
    }
}

template<bool CacheOnly = false, bool FusePreMerge64 = false, typename Orig>
__aicore__ inline void ExportQFactors(Orig& original, GM_ADDR chunkCacheBase, bool validChunk,
                                      uint32_t pair = 0, bool mergePair = false)
{
    using namespace AscendC;
    const uint32_t lane = original.subid;
    original.template ub_l1_src_strided_nz<kRows, kDim, 2>(
        Ub(kQPlus), L1b(QPlusL1<FusePreMerge64>(pair) + lane * kRows * kDim * 2));
    original.template ub_l1_src_strided_nz<kRows / 2, kDim, 2>(
        Ub(kQPlusB), L1b(QPlusBL1<FusePreMerge64>(pair) + lane * (kRows / 2) * kDim * 2));
    if (validChunk) {
        if constexpr (FusePreMerge64) {
            if (mergePair && lane == 1) {
                // Save compact Q1 in UB [152..168 KiB) for in-place Q1 * D0 scaling; skip GM write!
                PackStridedNz33ToUb(PmSavedUb(pair), kQPlus);
            } else {
                GlobalTensor<bfloat16_t> qbarGm;
                qbarGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffQbar));
                qbarGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                const DataCopyParams packNz{static_cast<uint16_t>(kDim / 16), static_cast<uint16_t>(kRows), 1, 0};
                DataCopy(qbarGm, TileUb<bfloat16_t>(kQPlus, 33 * kDim), packNz);
            }
        } else {
            GlobalTensor<bfloat16_t> qbarGm;
            qbarGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffQbar));
            qbarGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            const DataCopyParams packNz{static_cast<uint16_t>(kDim / 16), static_cast<uint16_t>(kRows), 1, 0};
            DataCopy(qbarGm, TileUb<bfloat16_t>(kQPlus, 33 * kDim), packNz);
        }
    }
    if constexpr (CacheOnly) {
        // ExportInverse waits before reusing the Q tiles for triangular scratch.
        SetFlag<HardEvent::MTE3_V>(5);
    } else {
        PipeBarrier<PIPE_ALL>();
    }
}

template<typename Orig>
__aicore__ inline void CopyScoreFactorsToL1(Orig& original)
{
    const uint32_t lane = original.subid;
    original.template ub_l1_src_strided_nz<kRows, kDim, 2>(
        Ub(kPlus), L1b(original.addrL1[original.kd_auto_unroll_id_1] * l1_addr_unit + lane * kRows * kDim * 2));
    original.template ub_l1_src_strided_nz<kRows / 2, kDim, 2>(
        Ub(kPlusB), L1b(original.addrL1[original.kd2_auto_unroll_id_1] * l1_addr_unit + lane * kRows * kDim));
    original.template ub_l1_src_strided_nz<kRows, kDim, 2>(
        Ub(kMinus), L1b(original.addrL1[original.ki_auto_unroll_id_1] * l1_addr_unit + lane * kRows * kDim * 2));
}

template<typename T, uint32_t Columns, uint32_t NzStride>
__aicore__ inline void UnpackNz(const AscendC::LocalTensor<T>& nd,
                               const AscendC::LocalTensor<T>& nz)
{
    using namespace AscendC;
    constexpr uint32_t l = 16;
    for (uint32_t col = 0; col < Columns / l; ++col) {
        DataCopy(nd[col * l], nz[col * NzStride * l],
                 DataCopyParams{static_cast<uint16_t>(kRows), 1, 0, static_cast<uint16_t>(Columns / l - 1)});
    }
}

template<bool SaveCache = false, bool CacheOnly = false, bool FusePreMerge64 = false, typename Orig>
__aicore__ inline void ExportOperands(Orig& original, GM_ADDR decay, uint32_t pair,
                                      uint32_t rows, uint32_t bank,
                                      GM_ADDR chunkCacheBase = nullptr, bool validChunk = false,
                                      GM_ADDR scratch = nullptr, bool mergePair = false,
                                      bool hasNextV = false)
{
    using namespace AscendC;
    const uint32_t lane = original.subid;
    const uint32_t start = pair * kRowsPerPair + lane * kRows;
    const uint32_t valid = start >= rows ? 0 : (rows - start < kRows ? rows - start : kRows);
    constexpr uint32_t ndElements = kRows * kDim;
    constexpr uint32_t bfBytes = ndElements * sizeof(bfloat16_t);
    constexpr uint32_t packOffset = kRhsTile + 2 * bfBytes;
    static_assert(packOffset + 2 * bfBytes <= kNextUUb);
    auto kNd = TileUb<bfloat16_t>(kRhsTile, ndElements);
    auto vNd = TileUb<bfloat16_t>(kRhsTile + bfBytes, ndElements);
    auto both = TileUb<bfloat16_t>(packOffset, kRows * kWidth);
    auto beta = TileUb<float>(kBeta + bank * 256, kRows);

    if constexpr (CacheOnly) {
        // Packed K and padded V are disjoint from the asynchronous Q exports.
        auto* kPlusUb = reinterpret_cast<__ubuf__ bfloat16_t*>(TileUb<bfloat16_t>(kPlus, 33 * kDim).GetPhyAddr());
        auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(TileUb<bfloat16_t>(kCacheKOff, ndElements).GetPhyAddr());
        auto* vPack = reinterpret_cast<__ubuf__ bfloat16_t*>(TileUb<bfloat16_t>(kCacheVOff, (kRows + 1) * kDim).GetPhyAddr());
        auto* v = reinterpret_cast<__ubuf__ bfloat16_t*>(original.v_ub[0]);
        auto* b = reinterpret_cast<__ubuf__ float*>(beta.GetPhyAddr());
        // Wave 31-B: V(pair) was prefetched ~2.8 us earlier in previous ExportOperands / head start;
        // wait MTE2_V(2) upfront and fuse K*beta + V*beta into one __VEC_SCOPE__!
        WaitFlag<HardEvent::MTE2_V>(2);
        __VEC_SCOPE__ {
            MaskReg fp32All = CreateMask<float, MaskPattern::ALL>();
            MaskReg bf16All = CreateMask<bfloat16_t, MaskPattern::ALL>();
            RegTensor<float> b0, b1, b2, b3;
            DataCopy<float, LoadDist::DIST_E2B_B32>(b0, b);
            DataCopy<float, LoadDist::DIST_E2B_B32>(b1, b + 8);
            DataCopy<float, LoadDist::DIST_E2B_B32>(b2, b + 16);
            DataCopy<float, LoadDist::DIST_E2B_B32>(b3, b + 24);
            for (uint16_t s = 0; s < 8; ++s) {
                const uint32_t srcS = s * 33 * 16;
                const uint32_t dstS = s * 32 * 16;
                RegTensor<bfloat16_t> x, lo, hi;
                RegTensor<float> even, odd;

                DataCopy(x, kPlusUb + srcS);
                Cast<float, bfloat16_t, bf2fZero>(even, x, bf16All);
                Cast<float, bfloat16_t, bf2fOne>(odd, x, bf16All);
                Mul(even, even, b0, fp32All);
                Mul(odd, odd, b0, fp32All);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32All);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32All);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16All);
                DataCopy(out + dstS, lo, bf16All);

                DataCopy(x, kPlusUb + srcS + 128);
                Cast<float, bfloat16_t, bf2fZero>(even, x, bf16All);
                Cast<float, bfloat16_t, bf2fOne>(odd, x, bf16All);
                Mul(even, even, b1, fp32All);
                Mul(odd, odd, b1, fp32All);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32All);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32All);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16All);
                DataCopy(out + dstS + 128, lo, bf16All);

                DataCopy(x, kPlusUb + srcS + 256);
                Cast<float, bfloat16_t, bf2fZero>(even, x, bf16All);
                Cast<float, bfloat16_t, bf2fOne>(odd, x, bf16All);
                Mul(even, even, b2, fp32All);
                Mul(odd, odd, b2, fp32All);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32All);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32All);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16All);
                DataCopy(out + dstS + 256, lo, bf16All);

                DataCopy(x, kPlusUb + srcS + 384);
                Cast<float, bfloat16_t, bf2fZero>(even, x, bf16All);
                Cast<float, bfloat16_t, bf2fOne>(odd, x, bf16All);
                Mul(even, even, b3, fp32All);
                Mul(odd, odd, b3, fp32All);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32All);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32All);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16All);
                DataCopy(out + dstS + 384, lo, bf16All);
            }
            for (uint16_t row = 0; row < static_cast<uint16_t>(kRows); ++row) {
                RegTensor<float> scale;
                DataCopy<float, LoadDist::DIST_BRC_B32>(scale, b + row);
                RegTensor<bfloat16_t> x, lo, hi;
                RegTensor<float> even, odd;
                DataCopy(x, v + row * kDim);
                Cast<float, bfloat16_t, bf2fZero>(even, x, bf16All);
                Cast<float, bfloat16_t, bf2fOne>(odd, x, bf16All);
                Mul(even, even, scale, fp32All);
                Mul(odd, odd, scale, fp32All);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32All);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32All);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16All);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    vPack + row * 16, lo, kRows + 1, bf16All);
            }
        }
        if constexpr (FusePreMerge64) {
            // Finish the V read of kRes before MTE3 publishes operands and FIX reuses it for Q scores.
            if (mergePair && lane == 0) {
                PackStridedNz33ToUb(PmSavedUb(pair), kRes);
            }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
    } else {
        UnpackNz<bfloat16_t, kDim, 33>(kNd, TileUb<bfloat16_t>(kPlus, 33 * kDim));
        if (valid < kRows) {
            Duplicate(vNd.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), ndElements);
            PipeBarrier<PIPE_ALL>();
        }
        if (valid != 0) {
            if (original.inputStrides == nullptr) {
                DataCopy(vNd, original.v_gm[KcpShmem::SummaryRowOffset(start, kDim)], valid * kDim);
            } else {
                original.template LoadViewRows<kDim>(vNd, original.v_gm, 2, start, valid);
            }
        }
        PipeBarrier<PIPE_ALL>();
        auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(both.GetPhyAddr());
        auto* k = reinterpret_cast<__ubuf__ bfloat16_t*>(kNd.GetPhyAddr());
        auto* v = reinterpret_cast<__ubuf__ bfloat16_t*>(vNd.GetPhyAddr());
        auto* b = reinterpret_cast<__ubuf__ float*>(beta.GetPhyAddr());
        __VEC_SCOPE__ {
            MaskReg all = CreateMask<bfloat16_t, MaskPattern::ALL>();
            for (uint16_t row = 0; row < static_cast<uint16_t>(kRows); ++row) {
                RegTensor<float> scale;
                DataCopy<float, LoadDist::DIST_BRC_B32>(scale, b + row);
                for (uint16_t side = 0; side < 2; ++side) {
                    RegTensor<bfloat16_t> x, lo, hi;
                    RegTensor<float> even, odd;
                    DataCopy(x, (side == 0 ? k : v) + row * kDim);
                    Cast<float, bfloat16_t, bf2fZero>(even, x, all);
                    Cast<float, bfloat16_t, bf2fOne>(odd, x, all);
                    Mul(even, even, scale, all);
                    Mul(odd, odd, scale, all);
                    Cast<bfloat16_t, float, f2bfZero>(lo, even, all);
                    Cast<bfloat16_t, float, f2bfOne>(hi, odd, all);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(hi), all);
                    const uint16_t nzOffset = side * kRows * kDim + row * 16;
                    DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                        out + nzOffset, lo, kRows, all);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
    if constexpr (CacheOnly) {
        original.template ub_l1_single<kRows, kDim, sizeof(bfloat16_t)>(
            Ub(kCacheKOff), L1b(RhsL1(pair, lane)));
        original.template ub_l1_src_strided_nz<kRows, kDim, sizeof(bfloat16_t)>(
            Ub(kCacheVOff), L1b(RhsL1(pair, lane) + bfBytes));
    } else {
        original.template ub_l1_single<kRows, kWidth, sizeof(bfloat16_t)>(
            Ub(packOffset), L1b(RhsL1(pair, lane)));
    }

    if constexpr (!CacheOnly) {
        original.template ub_l1_src_strided_nz<kRows, kDim, sizeof(bfloat16_t)>(
            Ub(kRes), L1b(KeyResL1(pair, lane)));
        // The producer's half is still available in its own UB.
        GlobalTensor<float> d;
        d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(decay));
        const uint32_t remoteHalf = (1 - lane) * kLaneRows * sizeof(float);
        DataCopy(d, TileUb<float>(kDecay + bank * kDim * sizeof(float) + remoteHalf, kLaneRows), kLaneRows);
    }
    if constexpr (SaveCache) {
        if constexpr (FusePreMerge64) {
            if (mergePair) {
                if (lane == 0) {
                    // K0 is already saved in UB for K0 * D1. Only the L1 copy remains.
                    original.template ub_l1_src_strided_nz<kRows, kDim, sizeof(bfloat16_t)>(
                        Ub(kRes), L1b(KeyResL1(pair, 0)));
                } else if (validChunk) {
                    GlobalTensor<bfloat16_t> kbarGm;
                    kbarGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffKbar));
                    const DataCopyParams packNz{static_cast<uint16_t>(kDim / 16), static_cast<uint16_t>(kRows), 1, 0};
                    DataCopy(kbarGm, TileUb<bfloat16_t>(kRes, 33 * kDim), packNz);
                }
                // Write D0 (lane 0) and D1 (lane 1) into L2-hot scratch for cross-lane exchange.
                GlobalTensor<float> pmDGm;
                pmDGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(PmDecaySlot(scratch, pair, lane)));
                DataCopy(pmDGm, TileUb<float>(kDecay + bank * kDim * sizeof(float), kDim), kDim);
            } else if (validChunk) {
                GlobalTensor<bfloat16_t> kbarGm;
                kbarGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffKbar));
                const DataCopyParams packNz{static_cast<uint16_t>(kDim / 16), static_cast<uint16_t>(kRows), 1, 0};
                DataCopy(kbarGm, TileUb<bfloat16_t>(kRes, 33 * kDim), packNz);
                GlobalTensor<float> dCacheGm;
                dCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(chunkCacheBase + KcpCache32::kOffDecay));
                DataCopy(dCacheGm, TileUb<float>(kDecay + bank * kDim * sizeof(float), kDim), kDim);
            }
        } else if (validChunk) {
            GlobalTensor<bfloat16_t> kbarGm;
            kbarGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffKbar));
            const DataCopyParams packNz{static_cast<uint16_t>(kDim / 16), static_cast<uint16_t>(kRows), 1, 0};
            DataCopy(kbarGm, TileUb<bfloat16_t>(kRes, 33 * kDim), packNz);
            GlobalTensor<float> dCacheGm;
            dCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(chunkCacheBase + KcpCache32::kOffDecay));
            DataCopy(dCacheGm, TileUb<float>(kDecay + bank * kDim * sizeof(float), kDim), kDim);
        }
    }
    if constexpr (CacheOnly) {
        if (hasNextV) {
            PrefetchVChunk(original, pair + 1U, rows);
        }
    }
}

template <bool ReleaseDelta = false, bool SaveCache = false, bool CacheOnly = false, bool FusePreMerge64 = false, typename Orig>
__aicore__ inline void PrepareOperands(const Inputs& input, Orig& original, GM_ADDR scratch,
                                       uint32_t task, uint32_t pair, uint32_t rows,
                                       GM_ADDR chunkCacheBase = nullptr, bool validChunk = false,
                                       bool mergePair = false, bool waitPmMte3 = false,
                                       bool hasNextV = false)
{
    const uint32_t lane = original.subid;
    const uint32_t bank = pair % kOperandBanks;
    const uint64_t row = static_cast<uint64_t>(pair) * kRowsPerPair + lane * kRows;
    Mark(input, task, pair, 11 + 2 * lane);
    if (bank == 0) {
        BuildKFactors<0, SaveCache, CacheOnly>(original, row);
    } else {
        BuildKFactors<1, SaveCache, CacheOnly>(original, row);
    }
    if constexpr (ReleaseDelta && !CacheOnly) {
        // BuildKFactors has drained the final V reads of raw K in the upper UB.
        // RHS/decay export only uses the low UB and the next pair's L1 bank.
        SendCube<kDeltaSlotFree>();
    }
    if constexpr (CacheOnly && FusePreMerge64) {
        if (waitPmMte3) {
            // Drain previous FinishPreMergeAiv MTE3 (PmSavedUb + kPmOutUb) after LoadV + BuildKFactors.
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
        }
    }
    if constexpr (SaveCache) {
        ExportQFactors<CacheOnly, FusePreMerge64>(original, chunkCacheBase, validChunk, pair, mergePair);
    }
    ExportOperands<SaveCache, CacheOnly, FusePreMerge64>(
        original, DecaySlot(scratch, pair, lane), pair, rows, bank,
        chunkCacheBase, validChunk, scratch, mergePair, hasNextV);
    if constexpr (!CacheOnly) {
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    Mark(input, task, pair, 12 + 2 * lane);
}

template <bool OverlapScores, bool SaveCache = false, bool CacheOnly = false, bool FusePreMerge64 = false, typename Orig>
__aicore__ inline void ExportInverse(Orig& original, uint32_t bank,
                                    const Inputs& input, uint32_t task, uint32_t pair,
                                    GM_ADDR chunkCacheBase = nullptr, bool validChunk = false)
{
    using namespace AscendC;
    constexpr auto scoreUb = OverlapScores ? kScoreUb : kExchangeUb;
    if constexpr (CacheOnly) {
        WaitFlag<HardEvent::MTE3_V>(5);
    }
    original.RestoreScores(bank, scoreUb, kQScoreUb, SaveCache);
    if constexpr (SaveCache) {
        original.template vec_tril<true>(
            RawUb(kAqkUb), RawUb(kTriangular), RawUb(scoreUb),
            RawUb(kQScoreUb), RawUb(kBeta + bank * 256 - original.subid * kRows * sizeof(float)));
        if constexpr (CacheOnly) {
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            PipeBarrier<PIPE_V>();
            if (validChunk) {
                GlobalTensor<bfloat16_t> aqkGm;
                aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffAqk));
                aqkGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopy(aqkGm, TileUb<bfloat16_t>(kAqkUb, kRows * kRows), kRows * kRows);
                if (original.aqk_cache_ != nullptr) {
                    if (pair > 0U) {
                        SetFlag<HardEvent::MTE3_V>(6);
                        WaitFlag<HardEvent::MTE3_V>(6);
                    }
                    original.StoreChunkMatrixBurst(original.aqk_cache_, TileUb<bfloat16_t>(kAqkUb, kRows * kRows), pair, kAqkNdUb);
                }
            }
        } else {
            PipeBarrier<PIPE_ALL>();
            if (validChunk) {
                GlobalTensor<bfloat16_t> aqkGm;
                aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(chunkCacheBase + KcpCache32::kOffAqk));
                aqkGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopy(aqkGm, TileUb<bfloat16_t>(kAqkUb, kRows * kRows), kRows * kRows);
                PipeBarrier<PIPE_ALL>();
            }
        }
    } else {
        original.template vec_tril<false>(
            nullptr, RawUb(kTriangular), RawUb(scoreUb),
            nullptr, RawUb(kBeta + bank * 256 - original.subid * kRows * sizeof(float)));
        PipeBarrier<PIPE_ALL>();
    }
#if defined(KCP_SHMEM_SCAN_INVERSE_DETAIL)
    MarkLane(input, task, pair, kTraceTriangularReady);
#endif
    original.vec_tril_inv1(RawUb(kInvTmp), RawUb(kTriangular));
    if constexpr (CacheOnly) {
        PipeBarrier<PIPE_V>();
    } else {
        PipeBarrier<PIPE_ALL>();
    }
    original.vec_tril_inv2(RawUb(kInverse), RawUb(kInvTmp), RawUb(kTriangular));
    if constexpr (CacheOnly) {
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
    } else {
        PipeBarrier<PIPE_ALL>();
    }
#if defined(KCP_SHMEM_SCAN_INVERSE_DETAIL)
    MarkLane(input, task, pair, kTraceVectorInverseDone);
#endif
    if constexpr (CacheOnly && !FusePreMerge64) {
        if (pair > 0) {
            WaitCubeMte3<kStateStored>();
        }
    }
    original.template ub_l1_single<kRows, kRows, sizeof(bfloat16_t)>(
        Ub(kInverse), L1b(InverseL1(original.subid)));
    if constexpr (CacheOnly) {
        if (validChunk && original.akk_cache_ != nullptr) {
            if (pair > 0U && original.aqk_cache_ == nullptr) {
                SetFlag<HardEvent::MTE3_V>(6);
                WaitFlag<HardEvent::MTE3_V>(6);
            }
            original.StoreChunkMatrixBurst(original.akk_cache_, TileUb<bfloat16_t>(kInverse, kRows * kRows), pair, kAkkNdUb);
        }
        // The next packed K/V overwrites the inverse and optional ND staging [104,110) KiB.
        // Release only after all three MTE3 reads, including the last training burst.
        SetFlag<HardEvent::MTE3_V>(1);
    }
}

template<bool EOnly = false>
__aicore__ inline void PublishStateL1(const AscendC::LocalTensor<float>& state, uint32_t lane)
{
    using namespace AscendC;
    constexpr uint32_t stateW = EOnly ? kDim : kWidth;
    constexpr uint16_t lanes = 16;
    constexpr uint16_t rowsPerHalf = kLaneRows / 2;
    constexpr uint32_t laneElements = kLaneRows * stateW;
    static_assert(kRhsTile + laneElements * sizeof(bfloat16_t) <= kNextUUb);
    auto bf16 = TileUb<bfloat16_t>(kRhsTile, laneElements);
    auto nz = L1b(kStateL1).ReinterpretCast<bfloat16_t>();
    for (uint32_t row = 0; row < kLaneRows; row += rowsPerHalf) {
        Cast(bf16[row * stateW], state[row * stateW], RoundMode::CAST_RINT, rowsPerHalf * stateW);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        // Each burst gathers one 16-column stripe from ND UB into one block of NZ L1.
        const DataCopyParams params{rowsPerHalf, 1, stateW / lanes - 1, 0};
        for (uint32_t col = 0; col < stateW; col += lanes) {
            const uint32_t dst = col * kDim + (lane * kLaneRows + row) * lanes;
            DataCopy(nz[dst], bf16[row * stateW + col], params);
        }
    }
}

template<bool EOnly = false>
__aicore__ inline void InitState(uint32_t lane)
{
    using namespace AscendC;
    constexpr uint32_t stateW = EOnly ? kDim : kWidth;
    auto data = TileUb<float>(kResidentUb, kLaneRows * stateW);
    Duplicate(data, 0.0f, kLaneRows * stateW);
    PipeBarrier<PIPE_ALL>();
    if constexpr (!EOnly) {
        for (uint32_t row = 0; row < kLaneRows; ++row) {
            data.SetValue(row * kWidth + kDim + lane * kLaneRows + row, 1.0f);
        }
        PipeBarrier<PIPE_ALL>();
    }
    PublishStateL1<EOnly>(data, lane);
}

template<bool EOnly = false>
__aicore__ inline void MakeCorrection(uint32_t lane, uint32_t uOffset)
{
    using namespace AscendC;
    constexpr uint32_t stateW = EOnly ? kDim : kWidth;
    constexpr uint32_t rows = kRows / 2;
    constexpr uint32_t values = rows * kDim;
    constexpr uint32_t count = rows * stateW;
    auto z = TileUb<float>(kRhsTile, count);
    auto u16 = TileUb<bfloat16_t>(uOffset, values);
    Muls(z, z, -1.0f, count);
    PipeBarrier<PIPE_V>();
    constexpr uint16_t stripeColumns = 16;
    constexpr uint16_t bf16ColumnsPerReg = 128;
    constexpr uint32_t packOffset = kRhsTile + count * sizeof(float) +
                                    values * sizeof(bfloat16_t);
    static_assert(packOffset + count * sizeof(bfloat16_t) <= kNextUUb);
    auto packed = TileUb<bfloat16_t>(packOffset, count);
    auto* zUb = reinterpret_cast<__ubuf__ float*>(z.GetPhyAddr());
    auto* uUb = reinterpret_cast<__ubuf__ bfloat16_t*>(u16.GetPhyAddr());
    auto* packedUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(rows); ++row) {
            for (uint16_t block = 0; block < static_cast<uint16_t>(stateW / bf16ColumnsPerReg); ++block) {
                RegTensor<float> even, odd;
                RegTensor<bfloat16_t> lo, hi;
                const uint16_t ndOffset = row * stateW + block * bf16ColumnsPerReg;
                const uint16_t nzOffset = block * rows * bf16ColumnsPerReg + row * stripeColumns;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, zUb + ndOffset);
                if (block == 0) {
                    RegTensor<float> evenU, oddU;
                    RegTensor<bfloat16_t> packedU;
                    DataCopy(packedU, uUb + row * kDim);
                    Cast<float, bfloat16_t, bf2fZero>(evenU, packedU, bf16);
                    Cast<float, bfloat16_t, bf2fOne>(oddU, packedU, bf16);
                    Add(even, even, evenU, fp32);
                    Add(odd, odd, oddU, fp32);
                }
                Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(packedUb + nzOffset, lo, rows, bf16);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    auto l1 = L1b(kCorrectionL1).ReinterpretCast<bfloat16_t>();
    const DataCopyParams write{stateW / stripeColumns, rows, 0, rows};
    DataCopy(l1[lane * rows * stripeColumns], packed, write);
}

template <bool PublishNext, bool EOnly = false>
__aicore__ inline void UpdateStateAndPack(GM_ADDR decay, uint32_t lane, uint32_t localOffset)
{
    using namespace AscendC;
    constexpr uint32_t stateW = EOnly ? kDim : kWidth;
    constexpr uint16_t columnsPerStripe = 16;
    constexpr uint16_t bf16ColumnsPerReg = 128;
    constexpr uint32_t diagOffset = kBeta - kLaneRows * sizeof(float);
    constexpr uint32_t laneElements = kLaneRows * stateW;
    static_assert(diagOffset >= kPlusB + 17 * kDim * sizeof(bfloat16_t));
    static_assert(kRhsTile + laneElements * sizeof(bfloat16_t) <= kNextUUb);
    auto h = TileUb<float>(kResidentUb, laneElements);
    auto delta = TileUb<float>(kDeltaUb, laneElements);
    auto diag = TileUb<float>(localOffset == 0 ? diagOffset : localOffset, kLaneRows);
    auto packed = TileUb<bfloat16_t>(kRhsTile, laneElements);
    if (localOffset == 0) {
        GlobalTensor<float> d;
        d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(decay));
        DataCopy(diag, d, kLaneRows);
        PipeBarrier<PIPE_ALL>();
    }
    auto* hUb = reinterpret_cast<__ubuf__ float*>(h.GetPhyAddr());
    auto* deltaUb = reinterpret_cast<__ubuf__ float*>(delta.GetPhyAddr());
    auto* diagUb = reinterpret_cast<__ubuf__ float*>(diag.GetPhyAddr());
    auto* nzUb = reinterpret_cast<__ubuf__ bfloat16_t*>(packed.GetPhyAddr());
    __VEC_SCOPE__ {
        MaskReg fp32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < static_cast<uint16_t>(kLaneRows); ++row) {
            RegTensor<float> scale;
            DataCopy<float, LoadDist::DIST_BRC_B32>(scale, diagUb + row);
            for (uint16_t block = 0; block < static_cast<uint16_t>(stateW / bf16ColumnsPerReg); ++block) {
                const uint16_t offset = row * stateW + block * bf16ColumnsPerReg;
                RegTensor<float> even, odd, evenDelta, oddDelta;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, hUb + offset);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(evenDelta, oddDelta, deltaUb + offset);
                Mul(even, even, scale, fp32);
                Mul(odd, odd, scale, fp32);
                Add(even, even, evenDelta, fp32);
                Add(odd, odd, oddDelta, fp32);
                DataCopy<float, StoreDist::DIST_INTLV_B32>(hUb + offset, even, odd, fp32);
                if constexpr (PublishNext) {
                    RegTensor<bfloat16_t> lo, hi;
                    Cast<bfloat16_t, float, f2bfZero>(lo, even, fp32);
                    Cast<bfloat16_t, float, f2bfOne>(hi, odd, fp32);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo),
                       reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16);
                    const uint16_t nzOffset = block * kLaneRows * bf16ColumnsPerReg + row * columnsPerStripe;
                    DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                        nzUb + nzOffset, lo, kLaneRows, bf16);
                }
            }
        }
    }
    if constexpr (PublishNext) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto nz = L1b(kStateL1).ReinterpretCast<bfloat16_t>();
        const DataCopyParams move{stateW / columnsPerStripe, kLaneRows, 0, kLaneRows};
        DataCopy(nz[lane * kLaneRows * columnsPerStripe], packed, move);
    }
}

template<bool EOnly = false>
__aicore__ inline void StoreState(GM_ADDR decay, uint32_t lane, bool last, uint32_t localOffset)
{
    if (last) {
        UpdateStateAndPack<false, EOnly>(decay, lane, localOffset);
    } else {
        UpdateStateAndPack<true, EOnly>(decay, lane, localOffset);
    }
}

__aicore__ inline void ExportAffineMatrix(uint32_t lane)
{
    using namespace AscendC;
    constexpr uint32_t stripe = 32 / sizeof(float);
    constexpr uint32_t stripes = kDim / stripe;
    auto state = TileUb<float>(kResidentUb, kLaneRows * kWidth);
    auto packed = TileUb<float>(0, kLaneRows * kDim);
    const DataCopyParams stripeCopy{kLaneRows, 1, kWidth / stripe - 1, 0};
    for (uint32_t col = 0; col < stripes; ++col) {
        DataCopy(packed[col * kLaneRows * stripe], state[kDim + col * stripe], stripeCopy);
    }
    PipeBarrier<PIPE_ALL>();
    auto dst = L1b(kAffineMatrixL1).ReinterpretCast<float>();
    const DataCopyParams write{stripes, kLaneRows, 0, kLaneRows};
    DataCopy(dst[lane * kLaneRows * stripe], packed, write);
}

template<bool EOnly = false>
__aicore__ inline void ExportState(GM_ADDR state, uint32_t lane)
{
    using namespace AscendC;
    constexpr uint32_t stateW = EOnly ? kDim : kWidth;
    GlobalTensor<float> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state));
    PipeBarrier<PIPE_ALL>();
    DataCopy(output[lane * kLaneRows * stateW], TileUb<float>(kResidentUb, kLaneRows * stateW), kLaneRows * stateW);
    PipeBarrier<PIPE_ALL>();
}

template<bool SaveCache>
__aicore__ inline GM_ADDR ChunkCacheAddr(GM_ADDR cache, uint32_t cacheHead, uint32_t cacheChunks,
                                         uint32_t pairIdx, uint32_t lane, uint32_t chunks)
{
    if constexpr (SaveCache) {
        const uint32_t c = pairIdx * 2 + lane;
        return c < chunks ? KcpCache32::ChunkBase(cache, cacheHead, cacheChunks, c) : nullptr;
    }
    return nullptr;
}

template<typename Policy, typename Offset = int64_t, bool LogAlpha = false, bool OverlapScores = false, bool ReleaseDeltaEarly = false,
         bool SaveCache = false, bool CacheOnly = false, bool EOnly = false, bool TailOnly = false,
         bool FusePreMerge64 = false, bool FoldQueryScale = false, int FixedGateFlags = -1, bool allowTailSplit = true>
__aicore__ inline void Run(const Inputs& input, const Schedule& schedule)
{
    using namespace AscendC;
    constexpr uint32_t stateW = EOnly ? kDim : kWidth;
    const uint32_t group = GetBlockIdx() / GetSubBlockNum() - schedule.controlGroups;
    const uint32_t lane = GetSubBlockIdx();
    const bool bound = schedule.boundTask < schedule.tasks;
    // Bound callers provide a single worker's scratch.
    GM_ADDR scratch = input.scratch + (bound ? 0 : group * schedule.scratchStride);
    WindowForward<bfloat16_t, true, true, FoldQueryScale, Policy> original;
    original.inputStrides = schedule.inputStrides;
    if constexpr (Policy::kGuard) {
        original.math_ = schedule.math;
        original.repair_ = schedule.repair;
    }
    union { float f; uint32_t u; } gateScale{schedule.lowerBound}, epsilon{1.0e-6f};
    // BindTask forms views for the forward-only inputs and outputs as well.
    // Alias those unused views to valid tensors with the expected dimensions.
    original.template Init<CacheOnly, true>(0, 0, gateScale.u, input.alpha, input.gate, (SaveCache || (Policy::kGuard && !schedule.math.norm)) ? input.query : input.key, input.key,
                  input.value, input.beta, input.bias, input.value, input.value, nullptr, nullptr, 0, 0,
                  schedule.tokens, schedule.qkGroup, schedule.tasks, schedule.heads, schedule.groups,
                  2, reinterpret_cast<uint64_t>(schedule.offsets), epsilon.u, schedule.gateFlags);
    if constexpr (SaveCache || Policy::kGuard) {
        original.queryScale = schedule.queryScale;
    }
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    const uint32_t firstTask = bound ? schedule.boundTask : schedule.firstTask + group;
    const uint32_t taskEnd = bound ? schedule.boundTask + 1 : schedule.tasks;
    if constexpr (CacheOnly && allowTailSplit) {
        if (!bound && (schedule.tasks - schedule.firstTask) == schedule.heads) {
            const uint32_t seg = schedule.firstTask / schedule.heads;
            const auto* cu = reinterpret_cast<__gm__ const Offset*>(schedule.offsets);
            const uint32_t rows = static_cast<uint32_t>(cu[seg + 1] - cu[seg]);
            const uint32_t chunks = (rows + kRows - 1) / kRows;
            const uint32_t fullChunks = rows / kRows;
            const uint32_t pSplit = KcpCache32::TailSplitGroup(schedule.heads, schedule.groups, chunks);
            if (pSplit > 1U) {
                const uint32_t hBase = (schedule.heads / schedule.groups) * schedule.groups;
                const uint32_t tailHeads = schedule.heads - hBase;
                const uint32_t fullIters = (!TailOnly && group < hBase) ? ((hBase - 1U - group) / schedule.groups + 1U) : 0U;
                const uint32_t tailIdx = group / pSplit;
                const uint32_t subId = group % pSplit;
                const uint32_t hasTailIter = (tailIdx < tailHeads) ? 1U : 0U;
                const uint32_t totalIters = fullIters + hasTailIter;
                for (uint32_t it = 0; it < totalIters; ++it) {
                    uint32_t head = 0, cBegin = 0, cEnd = chunks;
                    if (it < fullIters) {
                        head = group + it * schedule.groups;
                    } else {
                        head = hBase + tailIdx;
                        KcpCache32::TailSplitChunkRange(chunks, pSplit, subId, cBegin, cEnd);
                    }
                    const uint32_t task = schedule.firstTask + head;
                    const uint32_t tokStart = cBegin * kRows;
                    const uint32_t tokEnd = (cEnd * kRows < rows) ? (cEnd * kRows) : rows;
                    const uint32_t sRows = tokEnd - tokStart;
                    const uint32_t sChunks = cEnd - cBegin;
                    const uint32_t sPairs = (sChunks + 1U) / 2U;
                    if (sPairs == 0) {
                        continue;
                    }
                    original.template BindTaskVarlenSlice<Offset, LogAlpha>(task, tokStart, sRows);
                    if (input.trainCaches != nullptr) {
                        const auto& tc = *input.trainCaches;
                        original.BindMatrixCache(tc.aqk, tc.akk, head);
                        original.BindPrepareCache({tc.qHat, tc.kHat, tc.qRstd, tc.kRstd, tc.betaEff}, head);
                        if (tc.gk != nullptr) {
                            original.BindActivationCache({tc.gk, tc.qg, tc.kg}, head);
                        }
                    }
                    const bool merge0 = FusePreMerge64 && (cBegin + 1U < cEnd) && (cBegin + 1U < fullChunks);
                    PrefetchPrepare<0, true, FixedGateFlags>(original);
                    PrefetchVChunk(original, 0U, sRows);
                    if (sPairs > 1U) {
                        PrefetchPrepare<1, true, FixedGateFlags>(original);
                    }
                    Prepare<0, true, true, FixedGateFlags>(original);
                    PipeBarrier<PIPE_V>();
                    PrepareOperands<false, true, true, FusePreMerge64>(
                        input, original, scratch, task, 0, sRows,
                        ChunkCacheAddr<true>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, cBegin / 2U, lane, chunks),
                        cBegin + lane < cEnd, merge0, false, 1U < sPairs);
                    if (sPairs > 2U) {
                        PrefetchPrepare<0, true, FixedGateFlags>(original);
                    }
                    CopyScoreFactorsToL1(original);
                    SendCube<kOperandsReady>();
                    for (uint32_t lp = 0; lp < sPairs; ++lp) {
                        const uint32_t bank = lp % kOperandBanks;
                        if constexpr (FusePreMerge64) {
                            if (lp > 0U) {
                                if (lp >= 2U) {
                                    WaitFlag<HardEvent::V_MTE2>(3);
                                } else {
                                    SetFlag<HardEvent::V_MTE2>(3);
                                    WaitFlag<HardEvent::V_MTE2>(3);
                                }
                                PrefetchPreMergeDecay(scratch, lp - 1U);
                            }
                        }
                        if (lp + 1 < sPairs) {
                            PipeBarrier<PIPE_V>();
                            if (bank == 0) {
                                Prepare<1, true, true, FixedGateFlags>(original);
                            } else {
                                Prepare<0, true, true, FixedGateFlags>(original);
                            }
                        }
                        WaitCubeV<kScoresReady>();
                        ExportInverse<true, true, true, FusePreMerge64>(
                            original, bank, input, task, lp,
                            ChunkCacheAddr<true>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, cBegin / 2U + lp, lane, chunks),
                            cBegin + lp * 2 + lane < cEnd);
                        SendCube<kInverseReady>();
                        if constexpr (FusePreMerge64) {
                            if (lp > 0U) {
                                FinishPreMergeScaleSavedAiv(input.cache, scratch, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks,
                                                            cBegin + (lp - 1U) * 2U, lp - 1U, lane, true);
                                WaitCubeV<kStateStored>();
                                FinishPreMergeWuAiv(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks,
                                                    cBegin + (lp - 1U) * 2U, lane, true, lp >= 2U);
                            }
                        }
                        if (lp + 1 < sPairs) {
                            const bool mergeNext = FusePreMerge64 &&
                                (cBegin + (lp + 1U) * 2U + 1U < cEnd) &&
                                (cBegin + (lp + 1U) * 2U + 1U < fullChunks);
                            WaitFlag<HardEvent::MTE3_V>(1);
                            PipeBarrier<PIPE_V>();
                            PrepareOperands<false, true, true, FusePreMerge64>(
                                input, original, scratch, task, lp + 1, sRows,
                                ChunkCacheAddr<true>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, cBegin / 2U + lp + 1, lane, chunks),
                                cBegin + (lp + 1) * 2 + lane < cEnd, mergeNext, lp > 0U, lp + 2U < sPairs);
                            if (lp + 3 < sPairs) {
                                if (bank == 0) {
                                    PrefetchPrepare<1, true, FixedGateFlags>(original);
                                } else {
                                    PrefetchPrepare<0, true, FixedGateFlags>(original);
                                }
                            }
                            CopyScoreFactorsToL1(original);
                            SendCube<kOperandsReady>();
                        }
                    }
                    WaitFlag<HardEvent::MTE3_V>(1);
                    if constexpr (FusePreMerge64) {
                        if (sPairs >= 2U) {
                            WaitFlag<HardEvent::V_MTE2>(3);
                            WaitFlag<HardEvent::MTE3_V>(2);
                        }
                        const uint32_t lastGc0 = cBegin + (sPairs - 1U) * 2U;
                        const bool doLastPm = (lastGc0 + 1U < cEnd) && (lastGc0 + 1U < fullChunks);
                        if (doLastPm) {
                            if (sPairs == 1U) {
                                SetFlag<HardEvent::V_MTE2>(3);
                                WaitFlag<HardEvent::V_MTE2>(3);
                            }
                            PrefetchPreMergeDecay(scratch, sPairs - 1U);
                            FinishPreMergeScaleSavedAiv(input.cache, scratch, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks,
                                                        lastGc0, sPairs - 1U, lane, false);
                            WaitCubeV<kStateStored>();
                            FinishPreMergeWuAiv(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks,
                                                lastGc0, lane, false, sPairs >= 2U);
                        } else {
                            if (sPairs >= 2U) {
                                WaitFlag<HardEvent::MTE3_V>(4);
                            }
                            WaitCubeV<kStateStored>();
                        }
                    } else {
                        WaitCubeMte3<kStateStored>();
                    }
                    PipeBarrier<PIPE_ALL>();
                    if constexpr (FusePreMerge64) {
                        SendCubeV<kPmUbFree>();
                    }
                }
                WaitFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(1);
                return;
            }
        }
    }
    for (uint32_t task = firstTask; task < taskEnd; task += schedule.groups) {
        original.template BindTaskVarlen<Offset, LogAlpha>(task);
        const uint32_t seq = task / schedule.heads;
        const uint32_t head = task - seq * schedule.heads;
        if constexpr (CacheOnly) {
            if (input.trainCaches != nullptr) {
                const auto& tc = *input.trainCaches;
                original.BindMatrixCache(tc.aqk, tc.akk, head);
                original.BindPrepareCache({tc.qHat, tc.kHat, tc.qRstd, tc.kRstd, tc.betaEff}, head);
                if (tc.gk != nullptr) {
                    original.BindActivationCache({tc.gk, tc.qg, tc.kg}, head);
                }
            }
        }
        const uint32_t rows = original.seq_len;
        const uint32_t chunks = (rows + kRows - 1) / kRows;
        const uint32_t fullChunks = rows / kRows;
        const uint32_t pairs = (rows + kRowsPerPair - 1) / kRowsPerPair;
        GM_ADDR state = input.payload == nullptr ? nullptr :
            input.payload + static_cast<uint64_t>(task - schedule.payloadBase) * kDim * stateW * sizeof(float);
        if constexpr (CacheOnly) {
            if (pairs == 0) {
                continue;
            }
            const bool merge0 = FusePreMerge64 && (1U < fullChunks);
            PrefetchPrepare<0, true, FixedGateFlags>(original);
            PrefetchVChunk(original, 0U, rows);
            if (pairs > 1U) {
                PrefetchPrepare<1, true, FixedGateFlags>(original);
            }
            Prepare<0, true, true, FixedGateFlags>(original);
            PipeBarrier<PIPE_V>();
            PrepareOperands<false, true, true, FusePreMerge64>(
                input, original, scratch, task, 0, rows,
                ChunkCacheAddr<true>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, 0, lane, chunks),
                lane < chunks, merge0, false, 1U < pairs);
            if (pairs > 2U) {
                PrefetchPrepare<0, true, FixedGateFlags>(original);
            }
            CopyScoreFactorsToL1(original);
            SendCube<kOperandsReady>();
            for (uint32_t pair = 0; pair < pairs; ++pair) {
                const uint32_t bank = pair % kOperandBanks;
                if constexpr (FusePreMerge64) {
                    if (pair > 0U) {
                        if (pair >= 2U) {
                            WaitFlag<HardEvent::V_MTE2>(3);
                        } else {
                            SetFlag<HardEvent::V_MTE2>(3);
                            WaitFlag<HardEvent::V_MTE2>(3);
                        }
                        PrefetchPreMergeDecay(scratch, pair - 1U);
                    }
                }
                // Overlap Prepare(pair + 1) (uses opposite bank, zero UB conflict with FormScores!)
                // while Cube computes FormScores(pair) in parallel!
                if (pair + 1 < pairs) {
                    PipeBarrier<PIPE_V>();
                    if (bank == 0) {
                        Prepare<1, true, true, FixedGateFlags>(original);
                    } else {
                        Prepare<0, true, true, FixedGateFlags>(original);
                    }
                }
                WaitCubeV<kScoresReady>();
                ExportInverse<true, true, true, FusePreMerge64>(
                    original, bank, input, task, pair,
                    ChunkCacheAddr<true>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, pair, lane, chunks),
                    pair * 2 + lane < chunks);
                SendCube<kInverseReady>();
                if constexpr (FusePreMerge64) {
                    if (pair > 0U) {
                        FinishPreMergeScaleSavedAiv(input.cache, scratch, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks,
                                                    (pair - 1U) * 2U, pair - 1U, lane, true);
                        WaitCubeV<kStateStored>();
                        FinishPreMergeWuAiv(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks,
                                            (pair - 1U) * 2U, lane, true, pair >= 2U);
                    }
                }
                if (pair + 1 < pairs) {
                    const bool mergeNext = FusePreMerge64 && ((pair + 1U) * 2U + 1U < fullChunks);
                    WaitFlag<HardEvent::MTE3_V>(1);
                    PipeBarrier<PIPE_V>();
                    PrepareOperands<false, true, true, FusePreMerge64>(
                        input, original, scratch, task, pair + 1, rows,
                        ChunkCacheAddr<true>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, pair + 1, lane, chunks),
                        (pair + 1) * 2 + lane < chunks, mergeNext, pair > 0U, pair + 2U < pairs);
                    if (pair + 3 < pairs) {
                        if (bank == 0) {
                            PrefetchPrepare<1, true, FixedGateFlags>(original);
                        } else {
                            PrefetchPrepare<0, true, FixedGateFlags>(original);
                        }
                    }
                    CopyScoreFactorsToL1(original);
                    SendCube<kOperandsReady>();
                }
            }
            WaitFlag<HardEvent::MTE3_V>(1);
            if constexpr (FusePreMerge64) {
                if (pairs >= 2U) {
                    WaitFlag<HardEvent::V_MTE2>(3);
                    WaitFlag<HardEvent::MTE3_V>(2);
                }
                const bool doLastPm = ((pairs - 1U) * 2U + 1U < fullChunks);
                if (doLastPm) {
                    if (pairs == 1U) {
                        SetFlag<HardEvent::V_MTE2>(3);
                        WaitFlag<HardEvent::V_MTE2>(3);
                    }
                    PrefetchPreMergeDecay(scratch, pairs - 1U);
                    FinishPreMergeScaleSavedAiv(input.cache, scratch, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks,
                                                (pairs - 1U) * 2U, pairs - 1U, lane, false);
                    WaitCubeV<kStateStored>();
                    FinishPreMergeWuAiv(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks,
                                        (pairs - 1U) * 2U, lane, false, pairs >= 2U);
                } else {
                    if (pairs >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(4);
                    }
                    WaitCubeV<kStateStored>();
                }
            } else {
                WaitCubeMte3<kStateStored>();
            }
            PipeBarrier<PIPE_ALL>();
            if constexpr (FusePreMerge64) {
                SendCubeV<kPmUbFree>();
            }
            continue;
        }
        InitState<EOnly>(lane);
        PipeBarrier<PIPE_ALL>();
        Mark(input, task, 0, lane * 2);
        Prepare<0, SaveCache>(original);
        PipeBarrier<PIPE_ALL>();
        Mark(input, task, 0, lane * 2 + 1);

        PrepareOperands<false, SaveCache, false>(
            input, original, scratch, task, 0, rows,
            ChunkCacheAddr<SaveCache>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, 0, lane, chunks), lane < chunks);
        if constexpr (OverlapScores) {
            if (pairs != 0) {
                CopyScoreFactorsToL1(original);
                SendCube<kOperandsReady>();
            }
        }
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            const uint32_t bank = pair % kOperandBanks;
            if constexpr (!OverlapScores) {
                CopyScoreFactorsToL1(original);
                SendCube<kOperandsReady>();
            }
            WaitCube<kScoresReady>();
#if defined(KCP_SHMEM_SCAN_INVERSE_DETAIL)
            MarkLane(input, task, pair, kTraceScoresAcquired);
#endif
            ExportInverse<OverlapScores, SaveCache>(
                original, bank, input, task, pair,
                ChunkCacheAddr<SaveCache>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, pair, lane, chunks),
                pair * 2 + lane < chunks);
            SendCube<kInverseReady>();
            if (pair + 1 < pairs) {
                PipeBarrier<PIPE_ALL>();
                Mark(input, task, pair + 1, lane * 2);
                if (bank == 0) {
                    Prepare<1, SaveCache>(original);
                } else {
                    Prepare<0, SaveCache>(original);
                }
                PipeBarrier<PIPE_ALL>();
                Mark(input, task, pair + 1, lane * 2 + 1);
            }
            for (uint32_t chunk = 0; chunk < PairChunks(chunks, pair); ++chunk) {
                WaitCube<kProductsReady>();
                MakeCorrection<EOnly>(lane, chunk == 0 ? kUUb : kNextUUb);
                SendCube<kCorrectionReady>();
                if (chunk == 0 && pair + 1 < pairs) {
                    // Current correction shares UB scratch with K operand packing.
                    // Drain the L1 store before the next pair reuses that scratch.
                    PipeBarrier<PIPE_ALL>();
                    PrepareOperands<ReleaseDeltaEarly, SaveCache, false>(
                        input, original, scratch, task, pair + 1, rows,
                        ChunkCacheAddr<SaveCache>(input.cache, KcpCache32::CacheHeadSlot(head, schedule.cacheHeads), schedule.cacheChunks, pair + 1, lane, chunks),
                        (pair + 1) * 2 + lane < chunks);
                    PipeBarrier<PIPE_ALL>();
                    if constexpr (!ReleaseDeltaEarly) {
                        SendCube<kDeltaSlotFree>();
                    }
                    if constexpr (OverlapScores) {
                        // Both lanes publish the next score input after its MTE3 copy.
                        CopyScoreFactorsToL1(original);
                        SendCube<kOperandsReady>();
                    }
                }
                const bool isLast = 2 * pair + chunk + 1 == chunks;
                WaitCube<kResultReady>();
                const uint32_t localDecay = chunk == lane
                    ? kDecay + bank * kDim * sizeof(float) + lane * kLaneRows * sizeof(float) : 0;
#if defined(KCP_SHMEM_SCAN_INVERSE_DETAIL)
                MarkLane(input, task, pair, chunk == 0 ? kTraceState0Begin : kTraceState1Begin);
#endif
                StoreState<EOnly>(DecaySlot(scratch, pair, chunk), lane, isLast, localDecay);
                if (isLast) {
                    if (state == nullptr) {
                        ExportAffineMatrix(lane);
                    } else {
                        ExportState<EOnly>(state, lane);
                    }
                }
                PipeBarrier<PIPE_ALL>();
#if defined(KCP_SHMEM_SCAN_INVERSE_DETAIL)
                MarkLane(input, task, pair, chunk == 0 ? kTraceState0Done : kTraceState1Done);
#endif
                SendCube<kStateStored>();
            }
            PipeBarrier<PIPE_ALL>();
            Mark(input, task, pair, 9 + lane);
        }
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
}
#endif
} // namespace KcpSummary32
