// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <string>
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/flash_kda_cp_fwd_tiling.h"
#include "../../op_kernel/flash_kda_cp_fwd_tiling_key.h"
#include "../forward_plan.h"
#include "../cache_budget.h"
#include <cstdio>

namespace optiling {
namespace {
bool Matches(const gert::StorageShape* shape, std::initializer_list<int64_t> expected, bool origin = false)
{
    if (!shape) {
        return false;
    }
    const auto& dims = origin ? shape->GetOriginShape() : shape->GetStorageShape();
    if (dims.GetDimNum() != expected.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : expected) {
        if (dims.GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

bool GatherStrides(const gert::TilingContext* context, size_t index, size_t headAxis, size_t tokenAxis,
                   uint64_t* canonical)
{
    const auto& shape = context->GetInputShape(index)->GetOriginShape();
    const auto* strides = context->GetInputStride(index);
    const auto dims = shape.GetDimNum();
    const bool explicitStrides = strides != nullptr && strides->GetDimNum() != 0;
    if (explicitStrides && strides->GetDimNum() != dims) {
        return false;
    }
    struct Axis { uint64_t stride; uint64_t dim; };
    Axis axes[4];
    uint64_t dense = 1;
    for (size_t axis = dims; axis > 0; --axis) {
        const auto i = axis - 1;
        const auto dim = shape.GetDim(i);
        const auto raw = explicitStrides ? strides->GetStride(i) : static_cast<int64_t>(dense);
        const auto stride = dim == 1 && raw == 0 ? static_cast<int64_t>(dense) : raw;
        if (stride <= 0 || dim <= 0 || dense > uint64_t{std::numeric_limits<int64_t>::max()} / dim) {
            return false;
        }
        axes[i] = {static_cast<uint64_t>(stride), static_cast<uint64_t>(dim)};
        dense *= static_cast<uint64_t>(dim);
    }
    canonical[0] = axes[headAxis].stride;
    canonical[1] = axes[tokenAxis].stride;
    canonical[2] = index == 5 ? 1 : axes[dims - 1].stride;
    std::sort(axes, axes + dims, [](const Axis& a, const Axis& b) { return a.stride < b.stride; });
    uint64_t span = 1;
    constexpr uint64_t maximum = std::numeric_limits<int64_t>::max() / sizeof(float);
    for (size_t i = 0; i < dims; ++i) {
        const auto& axis = axes[i];
        if ((axis.dim > 1 && axis.stride < span) || (axis.dim - 1) > (maximum - span) / axis.stride) {
            return false;
        }
        span += (axis.dim - 1) * axis.stride;
    }
    return true;
}

using namespace KcpShmem;
struct Normalized {
    WirePlan wire{};
    bool safeGate = false;
    uint64_t reserve = 0;
    uint64_t l2 = 0;
};

ge::graphStatus ValidateAndNormalize(gert::TilingContext* context, Normalized& normalized)
{
    using namespace KcpShmem;
    auto invalid = [context](const char* field, const std::string& reason) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), field, reason);
        return ge::GRAPH_FAILED;
    };
    const auto* q = context->GetInputShape(1);
    const auto* v = context->GetInputShape(3);
    const auto* gate = context->GetInputDesc(4);
    const auto* beta = context->GetInputDesc(5);
    const auto* bounds = context->GetInputShape(8);
    const auto* comm = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    auto* td = context->GetTilingData<FlashKdaCpFwdTiling>();
    if (!q || !v || !gate || !beta || !bounds || !comm || !attrs || !td ||
        bounds->GetStorageShape().GetDimNum() != 1 || comm->GetOriginShape().GetDimNum() != 1) {
        return invalid("input descriptors", "missing required descriptor or invalid boundary rank; expected rank-1 commContext and localCuSeqlens");
    }

    const auto* saveFinal = attrs->GetAttrPointer<bool>(0);
    const auto* epoch = attrs->GetAttrPointer<int64_t>(1);
    const auto* scale = attrs->GetAttrPointer<float>(2);
    const auto* lowerBound = attrs->GetAttrPointer<float>(3);
    const auto* layout = attrs->GetAttrPointer<int64_t>(4);
    const auto* pre = attrs->GetAttrPointer<int64_t>(5);
    const auto* post = attrs->GetAttrPointer<int64_t>(6);
    const auto* exchange = attrs->GetAttrPointer<int64_t>(7);
    const auto* saveTraining = attrs->GetAttrPointer<bool>(8);
    const auto* disableRecompute = attrs->GetAttrPointer<bool>(9);
    const auto* savedChunks = attrs->GetAttrPointer<int64_t>(10);
    const auto* stateVFirst = attrs->GetAttrPointer<bool>(11);
    const auto* safeGate = attrs->GetAttrPointer<bool>(12);
    const auto* useGate = attrs->GetAttrPointer<bool>(13);
    const auto* useQkL2Norm = attrs->GetAttrPointer<bool>(14);
    const auto* useBetaSigmoid = attrs->GetAttrPointer<bool>(15);
    const auto* globalSeqStart = attrs->GetAttrPointer<int64_t>(16);
    const int64_t world = comm->GetOriginShape().GetDim(0) - kForwardWindowHeader;
    const int64_t exchangeVal = exchange ? *exchange : -1;
    normalized.wire = {exchangeVal};
    const uint32_t baseExchange = normalized.wire.mode();
    const int64_t maxEpoch64 = (baseExchange == kExchangeHierarchicalScan)
        ? static_cast<int64_t>(kMaxMrHostEpoch)
        : static_cast<int64_t>(kMaxHostEpoch);
    if (world < 2 || world > std::numeric_limits<int32_t>::max() ||
        !saveFinal || !epoch || *epoch < 1 || *epoch > maxEpoch64 ||
        !scale || !std::isfinite(*scale) || !lowerBound || !safeGate || !useGate || !useQkL2Norm || !useBetaSigmoid ||
        (*useGate && *safeGate && !(*lowerBound >= -5.0f && *lowerBound < 0.0f)) ||
        !layout || *layout < 0 || *layout > 3 || !pre || !post || !exchange ||
        !saveTraining || !disableRecompute || !savedChunks || !stateVFirst ||
        *pre < 0 || *pre >= world || *post < 0 || *post >= world ||
        exchangeVal < 0 || !normalized.wire.valid() ||
        (normalized.wire.switchReset() && *epoch == 1) ||
        (baseExchange == kExchangeNone && (*pre != 0 || *post != 0))) {
        return invalid("CP tiling attributes", "ranks=" + std::to_string(world) +
            "; expected valid rank counts, a positive epoch, valid layout/scale/lower bound and exchange attributes");
    }
    const bool packed = *layout >= 2;
    const bool tokenMajor = *layout == 1 || *layout == 2;
    const size_t headAxis = (packed ? 0 : 1) + (tokenMajor ? 1 : 0);
    const size_t tokenAxis = (packed ? 0 : 1) + (tokenMajor ? 0 : 1);
    const auto& qShape = q->GetOriginShape();
    const auto& vShape = v->GetOriginShape();
    const size_t expectedRank = packed ? 3 : 4;
    if (qShape.GetDimNum() != expectedRank || vShape.GetDimNum() != expectedRank) {
        return invalid("q/v rank", "received q=" + std::to_string(qShape.GetDimNum()) +
            ", v=" + std::to_string(vShape.GetDimNum()) +
            "; expected " + std::to_string(expectedRank) + " for this layout");
    }
    const int64_t qkHeads = qShape.GetDim(headAxis);
    const int64_t heads = vShape.GetDim(headAxis);
    const int64_t tokens = vShape.GetDim(tokenAxis);
    const int64_t segments = bounds->GetStorageShape().GetDim(0) - 1;
    if (heads < 1 || heads > 128 || qkHeads < 1 || qkHeads > heads || (heads % qkHeads) != 0 ||
        segments < 1 || segments > tokens ||
        tokens > std::numeric_limits<int32_t>::max() ||
        segments > std::numeric_limits<uint32_t>::max() / heads) {
        return invalid("local geometry", "qkHeads=" + std::to_string(qkHeads) +
            ", heads=" + std::to_string(heads) + ", tokens=" +
            std::to_string(tokens) + ", segments=" + std::to_string(segments) +
            "; expected 1 <= qkHeads <= heads <= 128 with heads % qkHeads == 0, 1..tokens segments and INT32 token count");
    }
    const int64_t qkFirst = tokenMajor ? tokens : qkHeads;
    const int64_t qkSecond = tokenMajor ? qkHeads : tokens;
    const int64_t first = tokenMajor ? tokens : heads;
    const int64_t second = tokenMajor ? heads : tokens;
    for (size_t input = 1; input <= 2; ++input) {
        const auto* shape = context->GetInputShape(input);
        if (!(packed ? Matches(shape, {qkFirst, qkSecond, 128}, true) :
                        Matches(shape, {1, qkFirst, qkSecond, 128}, true))) {
            return invalid("q/k shape", "input index=" + std::to_string(input) +
                "; expected matching layout with " + std::to_string(qkHeads) +
                " query/key heads, " + std::to_string(tokens) + " tokens and width 128");
        }
    }
    for (size_t input = 3; input <= 4; ++input) {
        const auto* shape = context->GetInputShape(input);
        if (!(packed ? Matches(shape, {first, second, 128}, true) :
                        Matches(shape, {1, first, second, 128}, true))) {
            return invalid("v/gate shape", "input index=" + std::to_string(input) +
                "; expected matching layout with " + std::to_string(heads) +
                " value heads, " + std::to_string(tokens) + " tokens and width 128");
        }
    }

    const auto* alpha = context->GetOptionalInputShape(6);
    const auto* bias = context->GetOptionalInputShape(7);
    const auto* initial = context->GetOptionalInputShape(9);
    if (!globalSeqStart || *globalSeqStart < 0 || (!initial && *globalSeqStart != 0)) {
        return invalid("globalSeqStart", "invalid global initial state offset");
    }
    if (initial) {
        const auto* desc = context->GetOptionalInputDesc(9);
        const auto& dims = initial->GetOriginShape();
        if (!desc || desc->GetDataType() != ge::DT_FLOAT || dims.GetDimNum() != 4 ||
            dims.GetDim(0) < *globalSeqStart || dims.GetDim(0) - *globalSeqStart < segments ||
            dims.GetDim(0) > std::numeric_limits<int64_t>::max() / heads / kState ||
            !Matches(initial, {dims.GetDim(0), heads, 128, 128}, true)) {
            return invalid("initialState", "expected FP32 [global sequences, heads, 128, 128] covering this rank");
        }
    }
    const auto* betaShape = context->GetInputShape(5);
    const auto* outShape = context->GetOutputShape(0);
    if (!(packed ? Matches(betaShape, {first, second}, true) : Matches(betaShape, {1, first, second}, true)) ||
        (alpha && !Matches(alpha, {heads})) || (*useGate && !(*lowerBound < 0.f) && !alpha) ||
        (bias && !Matches(bias, {heads, 128})) ||
        !(packed ? Matches(outShape, {tokens, heads, 128}) : Matches(outShape, {1, tokens, heads, 128})) ||
        (*saveFinal && !Matches(context->GetOutputShape(1), {segments, heads, 128, 128}))) {
        return invalid("beta/A_log/bias/output shapes", "heads=" + std::to_string(heads) +
            ", tokens=" + std::to_string(tokens) + ", segments=" + std::to_string(segments) +
            "; expected matching local inputs, token-major output and per-segment FP32 final state");
    }

    auto* platformInfo = context->GetPlatformInfo();
    if (!platformInfo) {
        return invalid("platform", "missing PlatformInfo descriptor");
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const auto arch = platform.GetCurNpuArch();
    if (*saveTraining) {
        if (!Matches(context->GetOutputShape(2), {initial ? segments : 1, heads, 128, 128}) ||
            !Matches(context->GetOutputShape(3), {1, heads, tokens, 32}) ||
            !Matches(context->GetOutputShape(4), {1, heads, tokens, 32}) ||
            (*useQkL2Norm && (!Matches(context->GetOutputShape(11), {1, qkHeads, tokens, 128}) ||
                             !Matches(context->GetOutputShape(12), {1, qkHeads, tokens, 128}) ||
                             !Matches(context->GetOutputShape(13), {1, qkHeads, tokens}) ||
                             !Matches(context->GetOutputShape(14), {1, qkHeads, tokens}))) ||
            (*useBetaSigmoid && !Matches(context->GetOutputShape(15), {1, heads, tokens}))) {
            return invalid("base caches", "arch=" + std::to_string(static_cast<int>(arch)) +
                "; expected DAV_3510 and base cache shapes matching the local head and token counts");
        }
    }
    if (*savedChunks != 0) {
        if (*savedChunks < (tokens + 31) / 32 ||
            *savedChunks > (tokens + 31 * segments) / 32 || *savedChunks > tokens ||
            !Matches(context->GetOutputShape(10), {*savedChunks, heads, 128, 128})) {
            return invalid("h/savedChunks", "savedChunks=" + std::to_string(*savedChunks) +
                "; expected the valid local chunk count and h shape [chunks, heads, 128, 128]");
        }
    }
    if (*disableRecompute) {
        if (!*saveTraining || *savedChunks == 0) {
            return invalid("h/savedChunks", "full cache policy requires the local chunk-state output");
        }
        for (size_t output = 5; output <= 9; ++output) {
            if (!Matches(context->GetOutputShape(output), {1, heads, tokens, 128})) {
                return invalid("full cache shape", "output index=" + std::to_string(output) +
                    "; expected [1, heads, tokens, 128] for the full cache policy");
            }
        }

    }
    const uint32_t control = (baseExchange != kExchangeNone) || normalized.wire.switchReset();
    // Static capabilities are scoped to this platform descriptor and arch.
    // Keep only the last complete, validated snapshot per tiling thread. Never
    // cache unknown (zero) limits or the per-invocation schedule/workspace.
    struct PlatformCaps {
        const void* info = nullptr;
        NpuArch arch{};
        uint32_t aic = 0, aiv = 0;
        uint64_t ub = 0, l1 = 0, l0a = 0, l0b = 0, l0c = 0;
    };
    static thread_local PlatformCaps cached;
    const uint32_t cores = platform.GetCoreNumAic();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (arch != NpuArch::DAV_3510 || cores <= control || !workspace ||
        context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return invalid("platform or workspace", "arch=" + std::to_string(static_cast<int>(arch)) +
            ", AIC count=" + std::to_string(cores) +
            "; expected DAV_3510, sufficient cores and a writable workspace request");
    }
    {
        const uint32_t aivCores = platform.GetCoreNumAiv();
        if (aivCores > 0U && aivCores < 2U * cores) {
            return invalid("platform", "DAV_3510 MIX_AIC_1_2 requires AIV count >= 2 * AIC count");
        }
        const bool hit = cached.info == platformInfo && cached.arch == arch &&
            cached.aic == cores && cached.aiv == aivCores;
        PlatformCaps caps = cached;
        if (!hit) {
            caps = {platformInfo, arch, cores, aivCores};
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, caps.ub);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, caps.l1);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, caps.l0a);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, caps.l0b);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, caps.l0c);
        }
        const auto ubBytes = caps.ub, l1Bytes = caps.l1;
        const auto l0aBytes = caps.l0a, l0bBytes = caps.l0b, l0cBytes = caps.l0c;
        if ((ubBytes > 0ULL && ubBytes < 248ULL * 1024ULL) ||
            (l1Bytes > 0ULL && l1Bytes < 512ULL * 1024ULL) ||
            (l0aBytes > 0ULL && l0aBytes < 64ULL * 1024ULL) ||
            (l0bBytes > 0ULL && l0bBytes < 64ULL * 1024ULL) ||
            (l0cBytes > 0ULL && l0cBytes < 256ULL * 1024ULL)) {
            return invalid("on-chip memory", "DAV_3510 kernel requires UB>=248KB, L1>=512KB, L0A/B>=64KB, L0C>=256KB");
        }
        if (!hit && aivCores && ubBytes && l1Bytes && l0aBytes && l0bBytes && l0cBytes) {
            cached = caps;
        }
    }
    normalized.safeGate = *safeGate;
    normalized.reserve = std::max<uint64_t>(platform.GetLibApiWorkSpaceSize(), 16ULL << 20);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, normalized.l2);
    const uint32_t availCores = cores;
    const uint32_t workerLimit = std::min(cores, kMaxForwardWorkers);
    const uint32_t maxChunksGlobal = (static_cast<uint32_t>(tokens) + 31U) / 32U;
    uint32_t workers = std::min({workerLimit, static_cast<uint32_t>(heads), availCores});
    // Generalize H < W (TP4/TP8 + CP64/CP128): scale active workers to pSub * H (up to availCores)
    // whenever SubWave chunk splitting has >= 4 chunks per sub-slice (globally identical across ranks!).
    if (IsLogSlotExchangeMode(baseExchange) && !*disableRecompute &&
        static_cast<uint32_t>(heads) < availCores) {
        const uint32_t pSub = std::min(availCores / static_cast<uint32_t>(heads), maxChunksGlobal / 4U);
        if (pSub >= 2U) {
            workers = std::min(workerLimit, pSub * static_cast<uint32_t>(heads));
        }
    }
    if (normalized.wire.agreed() && normalized.wire.workers() != workers) {
        return invalid("workers", "negotiated wire width differs from available compute groups");
    }
    const auto controlWorker = workers - control;
    const uint32_t gateFlags = (gate->GetDataType() == ge::DT_FLOAT ? 1U : 0U) |
                               (beta->GetDataType() == ge::DT_FLOAT ? 2U : 0U);
    *td = {static_cast<uint32_t>(tokens), static_cast<uint32_t>(world), static_cast<uint32_t>(segments),
           static_cast<uint32_t>(heads), workers, controlWorker, static_cast<uint32_t>(*epoch), gateFlags, bias != nullptr,
           *saveFinal, 0, static_cast<uint32_t>(*pre), static_cast<uint32_t>(*post),
           baseExchange, *scale, *useGate ? *lowerBound : 0.f,
           *saveTraining, *disableRecompute,
           static_cast<uint32_t>(*savedChunks), *stateVFirst, false, *useGate,
           *useQkL2Norm, *useBetaSigmoid, alpha != nullptr, initial != nullptr, {}, 0, 0, 0, 0, 0,
           static_cast<uint64_t>(*globalSeqStart), static_cast<uint32_t>(heads / qkHeads)};
    for (size_t input = 1; input <= 5; ++input) {
        auto* strides = td->inputStrides[input - 1];
        if (!GatherStrides(context, input, headAxis, tokenAxis, strides)) {
            return invalid("input strides", "input index=" + std::to_string(input) +
                "; expected positive, non-overlapping and representable strides");
        }
        const uint64_t width = input == 5 ? 1 : 128;
        td->useInputStrides |= strides[0] != uint64_t{td->tokens} * width || strides[1] != width || strides[2] != 1;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ResolveExecutionPlan(gert::TilingContext* context, const Normalized& normalized,
                                     SavePolicy save, uint32_t math, ScheduleFamily& family)
{
    auto invalid = [context](const char* field, const std::string& reason) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), field, reason);
        return ge::GRAPH_FAILED;
    };
    auto* td = context->GetTilingData<FlashKdaCpFwdTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    const WirePlan wire = normalized.wire;
    const auto baseExchange = wire.mode();
    const uint32_t workers = td->workers, world = td->ranks, segments = td->segments, heads = td->heads;
    const uint32_t maxChunksGlobal = (td->tokens + 31U) / 32U;
    const bool local = baseExchange == kExchangeNone;
    const bool plainInference = save == SavePolicy::INFER;
    const bool hierarchical = baseExchange == kExchangeHierarchicalScan;
    const bool logSlot = IsLogSlotExchangeMode(baseExchange);
    const bool savedMrPolicy = wire.explicitConfig() && wire.mr() && !plainInference;
    const bool guarded = math != 0 || save == SavePolicy::TRAIN_SAVED || save == SavePolicy::INFER_H ||
        (hierarchical && (!wire.mr() || wire.twoWave()));
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
    const bool fast = logSlot;
#else
    constexpr bool fast = false;
#endif
    const bool savedStateMrCap = savedMrPolicy &&
        (save == SavePolicy::TRAIN_SAVED || save == SavePolicy::INFER_H);
    const auto budget = ResolveCacheBudget(wire.cacheMb(), savedStateMrCap);
    const uint64_t maxTotalWorkspaceBytes = budget.limit;
    const uint64_t a5MixWorkspaceReserve = normalized.reserve;
    const uint64_t repairBytes = (guarded || (!fast && !local)) ? uint64_t{workers} * kRepairWorkerBytes : 0ULL;
    const uint64_t recurrence = td->relativeScores ? uint64_t{workers} * kChunkRecurrenceWorkerBytes : 0ULL;
    const uint64_t fixedCacheWorkspaceBytes = recurrence + repairBytes + a5MixWorkspaceReserve +
        uint64_t{workers} * kTailScratchPerWorkerBytes;
    if (fixedCacheWorkspaceBytes > maxTotalWorkspaceBytes) {
        return invalid("workspace", "budget below system and worker scratch reserve");
    }
    const uint64_t l2Bytes = normalized.l2;
    const uint64_t kL2HalfWaveBudget = (l2Bytes > 0ULL) ? ((l2Bytes * 64ULL) / 100ULL) : (72ULL * 1024ULL * 1024ULL);
    const uint32_t maxChunksPerHead = maxChunksGlobal;
    const uint64_t bytesPerHead = PrepareBytesPerHead(maxChunksPerHead);
    const uint32_t uHeads = static_cast<uint32_t>(heads);
    const uint32_t fullWaves = uHeads / workers;
    const uint32_t tailHeads = uHeads % workers;
    const uint32_t tailP = (tailHeads != 0U) ? (workers / tailHeads) : 1U;
    const bool hasTailSplit = (tailP >= 2U) && (maxChunksPerHead >= tailP * 4U);

    // Global agreement that one sequence spans the entire CP group (r0..r_{W-1}):
    // r0 (pre==0) and r_{W-1} (post==0) may have additional purely-local segments,
    // while all interior ranks necessarily have segments==1.
    const bool spanAllRanks = (td->preNumRanks + 1 + td->postNumRanks == world) && (td->preNumRanks == 0 || td->postNumRanks == 0 || segments == 1);

    // Compute log-slot ready capacity (4 * ceil(log2(world))) so rolling cache NEVER merges > W heads in one wave!
    uint32_t logSignals = 0U;
    for (uint32_t d = 1U; d < static_cast<uint32_t>(world); d <<= 1U) {
        ++logSignals;
    }
    const uint32_t maxReadyWaves = 4U * logSignals;
    const uint32_t rawWaves = fullWaves + (tailHeads > 0U ? 1U : 0U);

    const bool enableHalfWave = !td->savedChunks && (fullWaves == 1U) && ((workers % 2U) == 0U) &&
        (maxChunksPerHead >= 16U) && (uint64_t{workers / 2U} * bytesPerHead <= kL2HalfWaveBudget);
    const float totWavesF = static_cast<float>(uHeads) / static_cast<float>(workers);
    const float wave0F = enableHalfWave ? 0.5f : (uHeads < workers ? (1.0f / static_cast<float>(tailP)) : 1.0f);
    const float streamMakespan = 2.2f * (enableHalfWave ? 1.0f : wave0F) +
        (enableHalfWave && world >= 4 ? 1.25f : 0.0f) +
        static_cast<float>(world - 1) * (wave0F + 0.14f * wave0F + 0.03f) +
        (totWavesF > wave0F ? (totWavesF - wave0F) : 0.0f);
    const float doubleMakespan = 2.2f * totWavesF +
        static_cast<float>(logSignals) * (0.35f * totWavesF + 0.05f) +
        totWavesF + (world > 2 ? 1.55f * totWavesF : 0.0f);
    const bool hasExplicitMr = hierarchical && wire.explicitConfig();
    const bool wantMultiRoot = hasExplicitMr && wire.mr();
    const bool wantRadix4 = hasExplicitMr && wire.radix4();
    const bool wantTwoWave = hasExplicitMr && wire.twoWave();
    const uint32_t hierLocalWorld = wire.width();
    const uint32_t effHierLocalWorld =
        (baseExchange == kExchangeHierarchicalScan && hierLocalWorld == 0U)
            ? (world >= 16 ? 8U : ((wantMultiRoot && world >= 8) ? 8U : 0U))
            : hierLocalWorld;
    // Eligibility predicates (independent of cacheHeads) so P0-06 can strictly gate rolling cache!
    // Fix #6 + A2c: match CanRunHierarchicalScan power-of-two localWorld precondition (incl. default 0->8 for world>=16)!
    const bool hierKPow2 = (effHierLocalWorld >= 2U) && ((effHierLocalWorld & (effHierLocalWorld - 1U)) == 0U);
    const bool eligibleHierWave = fast &&
        (baseExchange == kExchangeHierarchicalScan) &&
        hierKPow2 && (effHierLocalWorld * 2U == static_cast<uint32_t>(world)) &&
        !td->saveTraining && (td->savedChunks == 0) && spanAllRanks && (uHeads > workers) && (rawWaves <= 4U);
    // D14: Restrict O(P) linear MultiWaveStream strictly to P <= 4 (CP2/CP4); all P >= 8 use true O(log P).
    const bool savedInferStream = save == SavePolicy::INFER_H && wire.agreed() &&
        wire.algorithm() == Protocol::Stream && segments == 1 && tailHeads == 0U;
    const bool eligibleP4Stream = !eligibleHierWave && fast &&
        IsLogSlotExchangeMode(baseExchange) && baseExchange != kExchangeHierarchicalScan &&
        (td->saveTraining || td->savedChunks == 0 || savedInferStream) && spanAllRanks &&
        (world >= 2 && world <= 4) && (wire.agreed() ? wire.algorithm() == Protocol::Stream : streamMakespan <= doubleMakespan);

    const uint32_t fitHeads = budget.fitHeads(fixedCacheWorkspaceBytes, bytesPerHead, uHeads, workers, wire.mr());
    uint32_t cacheHeads = ScanCacheHeads(uHeads, workers, fitHeads,
        eligibleHierWave && (!wire.agreed() || wire.algorithm() == Protocol::HierWave),
        eligibleP4Stream && rawWaves <= maxReadyWaves);
    uint64_t prepareCacheBytes = uint64_t{cacheHeads} * bytesPerHead;
    const bool allowLookahead = (cacheHeads == uHeads) || (cacheHeads >= 2U * workers);
    const bool allowNode0Stream = eligibleHierWave && (!wire.agreed() || wire.algorithm() == Protocol::HierWave) && ((cacheHeads == uHeads) || (cacheHeads >= 2U * workers));
    const bool enableSingleNodeStream = eligibleP4Stream && (cacheHeads != 0U);

#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
    // Legacy eligibility only. Saved MR assigns workspace after validating the collective width.
    const bool inferPrepareCache = plainInference &&
        (td->preNumRanks > 0 || (td->preNumRanks == 0 && td->postNumRanks > 0 && segments == 1 && hasTailSplit));
    const bool trainPrepareCache = td->saveTraining &&
        ((td->preNumRanks > 0 && (segments == 1 || td->postNumRanks == 0)) ||
         (td->preNumRanks == 0 && td->postNumRanks > 0 && segments == 1 && (td->disableRecompute || hasTailSplit)));
    // Unseeded saved Stream senders can prepare each wave before publishing E.
    const bool savedStreamCache = eligibleP4Stream && segments == 1 && td->savedChunks &&
        (td->preNumRanks > 0 || !td->hasInitialState);
    bool usePrepareCache = fast &&
        IsLogSlotExchangeMode(baseExchange) &&
        (inferPrepareCache || trainPrepareCache || savedStreamCache) &&
        (cacheHeads != 0U);
    const bool peerDirectRelay = fast && (!wire.agreed() || wire.relay()) &&
        IsLogSlotExchangeMode(baseExchange) && baseExchange != kExchangeHierarchicalScan &&
        (td->saveTraining || td->savedChunks == 0 || savedInferStream) &&
        spanAllRanks && (cacheHeads != 0U);
#else
    bool usePrepareCache = false;
    const bool peerDirectRelay = false;
#endif
    td->prepareCacheChunks = usePrepareCache ? maxChunksPerHead : 0U;
    td->prepareCacheHeads = usePrepareCache ? cacheHeads : 0U;
    uint32_t multiRootFlags = 0U;
    uint32_t mrMaxNodeSpan = 0U;
    uint32_t mrBridgeWaveFlag = 0U;
    if (wantMultiRoot && fast &&
        baseExchange == kExchangeHierarchicalScan && (plainInference || savedMrPolicy) &&
        hierKPow2 && effHierLocalWorld <= 8U &&
        (static_cast<uint32_t>(world) % effHierLocalWorld == 0U) &&
        uHeads >= effHierLocalWorld) {
        const uint32_t numNodes = static_cast<uint32_t>(world) / effHierLocalWorld;
        auto calcCompactBSlots = [](uint32_t nodes, bool r4) -> uint32_t {
            if (nodes < 2U) {
                return 0U;
            }
            const uint32_t rad = (r4 && nodes >= 4U) ? 4U : 2U;
            uint32_t slots = 0U;
            for (uint64_t stride = 1U; stride < nodes; stride *= rad) {
                const uint32_t maxJ = (nodes - 1U) / stride;
                slots += (maxJ < rad - 1U) ? maxJ : (rad - 1U);
            }
            return slots;
        };
        const uint32_t maxStripe = (uHeads + effHierLocalWorld - 1U) / effHierLocalWorld;
        const uint64_t availStripes = uint64_t{logSignals} * uHeads;
        const bool fitsPayload =
            (uint64_t{effHierLocalWorld + 1U} * maxStripe * kState <= uint64_t{uHeads} * kSummary) &&
            (numNodes <= 2U || uint64_t{2U} * maxStripe * kSummary <= uint64_t{uHeads} * kSummary);
        auto fitsMR = [&](uint32_t slots) -> bool {
            const uint64_t needStripes = uint64_t{2U * effHierLocalWorld - 1U + slots} * maxStripe;
            return slots <= 8U && fitsPayload && needStripes <= availStripes &&
                (numNodes < 2U || slots <= logSignals);
        };
        // P1-01/P1-02: Compact Radix-4 slots (N=8 -> 3+1=4), with automatic fallback to MR Radix-2!
        uint32_t bSlots = 0U;
        bool useRadix4 = false;
        bool mrFits = false;
        if (wantRadix4 && numNodes >= 4U) {
            const uint32_t r4Slots = calcCompactBSlots(numNodes, true);
            if (fitsMR(r4Slots)) {
                bSlots = r4Slots;
                useRadix4 = true;
                mrFits = true;
            }
        }
        if (!mrFits) {
            const uint32_t r2Slots = calcCompactBSlots(numNodes, false);
            if (fitsMR(r2Slots)) {
                bSlots = r2Slots;
                mrFits = true;
            }
        }
        if (mrFits) {
            // Pure Track B (P0-07): Enforce the agreed total workspace limit including fixed scratch.
            // Use the globally agreed batchHeads in rawExchange bits 20..27; never infer collective
            // rolling schedule from rank-local prepareCacheHeads!
            const uint32_t agreedBatchHeads = hasExplicitMr ? wire.batch() : 0U;
            uint32_t mrRollingWidth = 0U;
            if (agreedBatchHeads != 0U) {
                if (agreedBatchHeads > uHeads || agreedBatchHeads < effHierLocalWorld ||
                    (!savedMrPolicy && agreedBatchHeads > fitHeads)) {
                    return invalid("mrBatchHeads", "agreed MR batchHeads=" + std::to_string(agreedBatchHeads) +
                        " invalid for heads=" + std::to_string(uHeads) + ", K=" + std::to_string(effHierLocalWorld) +
                        ", fitHeads=" + std::to_string(fitHeads) + " under the session workspace budget");
                }
                const uint32_t numBatches = (uHeads + agreedBatchHeads - 1U) / agreedBatchHeads;
                const uint32_t minBatchWidth = uHeads / numBatches;
                if (numBatches > kMrMaxPhases || minBatchWidth < effHierLocalWorld) {
                    return invalid("mrBatchHeads", "rolling batch count=" + std::to_string(numBatches) +
                        " or minBatchWidth=" + std::to_string(minBatchWidth) + " violates MR phase/stripe bounds");
                }
                if (agreedBatchHeads < uHeads) {
                    mrRollingWidth = agreedBatchHeads;
                }
            }
            if (savedMrPolicy) {
                // A rank without room replays WindowForward over the same global ranges.
                const bool localFit = agreedBatchHeads != 0U && agreedBatchHeads <= fitHeads;
                // Both recompute policies preserve training auxiliaries during pair preparation.
                const bool dualRoot = save == SavePolicy::RECOMPUTE && !td->hasInitialState &&
                    td->tokens >= 64U && td->tokens % 64U == 0U && agreedBatchHeads >= 2U * workers &&
                    agreedBatchHeads % (2U * workers) == 0U;
                const bool tailSplitRoot = save == SavePolicy::RECOMPUTE && !td->hasInitialState &&
                    agreedBatchHeads == uHeads && hasTailSplit;
                const bool cacheRoot = (td->savedChunks > 0 || dualRoot || tailSplitRoot) &&
                    td->preNumRanks == 0 && td->postNumRanks > 0 && segments == 1;
                usePrepareCache = localFit && (td->preNumRanks > 0 || cacheRoot);
                cacheHeads = usePrepareCache ? agreedBatchHeads : 0U;
                prepareCacheBytes = uint64_t{cacheHeads} * bytesPerHead;
                td->prepareCacheChunks = usePrepareCache ? maxChunksPerHead : 0U;
                td->prepareCacheHeads = cacheHeads;
            } else if (mrRollingWidth != 0U) {
                cacheHeads = mrRollingWidth;
                prepareCacheBytes = uint64_t{cacheHeads} * bytesPerHead;
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
                usePrepareCache = (inferPrepareCache || trainPrepareCache);
#else
                usePrepareCache = false;
#endif
                td->prepareCacheChunks = usePrepareCache ? maxChunksPerHead : 0U;
                td->prepareCacheHeads = usePrepareCache ? cacheHeads : 0U;
            } else if (fitHeads >= uHeads) {
                cacheHeads = uHeads;
                prepareCacheBytes = uint64_t{uHeads} * bytesPerHead;
#if defined(KCP_SHMEM_REUSE_ZERO_TAIL)
                usePrepareCache = (inferPrepareCache || trainPrepareCache);
#else
                usePrepareCache = false;
#endif
                td->prepareCacheChunks = usePrepareCache ? maxChunksPerHead : 0U;
                td->prepareCacheHeads = usePrepareCache ? cacheHeads : 0U;
            } else {
                cacheHeads = 0U;
                prepareCacheBytes = 0ULL;
                usePrepareCache = false;
                td->prepareCacheChunks = 0U;
                td->prepareCacheHeads = 0U;
            }
            multiRootFlags |= (1U << 16);
            if (useRadix4) {
                multiRootFlags |= (1U << 17);
            }
            if (mrRollingWidth != 0U) {
                multiRootFlags |= ((mrRollingWidth & 0xFFU) << 20U);
            }
            if (hasExplicitMr && wire.span() != 0) {
                if (wire.span() > static_cast<int64_t>(numNodes)) {
                    return invalid("mrMaxNodeSpan", "agreed MR maxNodeSpan=" + std::to_string(wire.span()) +
                        " exceeds numNodes=" + std::to_string(numNodes));
                }
                mrMaxNodeSpan = static_cast<uint32_t>(wire.span());
            }
            if (hasExplicitMr && wire.bridge() && numNodes >= 4U &&
                ((numNodes & 1U) == 0U) && calcCompactBSlots(numNodes / 2U, useRadix4) < bSlots) {
                mrBridgeWaveFlag = (1U << 16);
            }
            // P0-02/P0-05: 2-Wave is disabled inside rolling batches (mrRollingWidth != 0).
            const bool canMr2Wave = plainInference && (mrBridgeWaveFlag == 0U) && (mrRollingWidth == 0U) && wantTwoWave &&
                spanAllRanks && (segments == 1) &&
                uHeads >= 2U * workers && ((uHeads & 1U) == 0U) && numNodes >= 4U &&
                (uHeads / 2U >= effHierLocalWorld) &&
                (cacheHeads >= uHeads) &&
                FitsTwoWave(uHeads, workers, effHierLocalWorld, bSlots, logSignals);
            if (canMr2Wave) {
                multiRootFlags |= (1U << 18);
            }
        }
    }
    const bool mr = multiRootFlags & (1U << 16);
    const bool legacyTwo = multiRootFlags & (1U << 18);
    const uint32_t nodes = hierKPow2 ? world / effHierLocalWorld : 0U;
    const bool hier = fast && !mr && hierarchical && spanAllRanks && nodes >= 2 &&
        nodes * effHierLocalWorld == world && (nodes & (nodes - 1)) == 0;
    const bool stream = !mr && !hier && enableSingleNodeStream && peerDirectRelay;
    const bool half = stream && enableHalfWave && (!wire.agreed() || wire.half());
    const Protocol protocol = legacyTwo ? Protocol::TwoWave :
        mr ? (savedMrPolicy || (multiRootFlags >> 20) ? Protocol::Range : Protocol::Normal) :
        hier ? (allowNode0Stream ? Protocol::HierWave : Protocol::Hier) :
        stream ? Protocol::Stream : fast ? Protocol::Fast : Protocol::Basic;
    if (wire.agreed() && (wire.algorithm() != protocol || wire.relay() != peerDirectRelay ||
        wire.half() != half || wire.radix4() != bool(multiRootFlags & (1U << 17)) ||
        wire.bridge() != bool(mrBridgeWaveFlag))) {
        return invalid("wire plan", "protocol disagrees with topology, save policy or workspace");
    }
    if ((stream || (hier && allowNode0Stream)) && td->preNumRanks && !td->prepareCacheChunks) {
        return invalid("wire plan", "downstream wave requires a resident cache");
    }
    family = legacyTwo || hier ? ScheduleFamily::COMM_FALLBACK :
        mr ? ScheduleFamily::MR : ScheduleFamily::FLAT;
    td->scanFlags = (peerDirectRelay ? 1U : 0U) | ((effHierLocalWorld & 0xFFU) << 8U) | multiRootFlags;
    td->wavePlan = (stream ? 1U : 0U) | (half ? 2U : 0U) | (stream && allowLookahead ? 4U : 0U) |
        (hier && allowNode0Stream ? 8U : 0U) | ((mrMaxNodeSpan & 0xFFU) << 8U) | mrBridgeWaveFlag |
        (wire.switchReset() ? kFlagSwitchReset : 0U);
    const bool runtime = family == ScheduleFamily::COMM_FALLBACK;
    const auto repair = (runtime || math || save == SavePolicy::TRAIN_SAVED || save == SavePolicy::INFER_H)
        ? uint64_t{workers} * kRepairWorkerBytes : 0ULL;
    const uint64_t fallbackScratch = (!usePrepareCache && !td->relativeScores)
        ? uint64_t{workers} * kPrefixWorker : 0ULL;
    // Wave 70: Full-fleet 19-Key Clean-Sheet V2.2-B5:
    //   - MR/FLAT INFER (Keys 0..11, 16, 17), MR/FLAT RECOMPUTE (Keys 13, 14, 19, 20),
    //   - CP32 TwoWave MR INFER (Key 22, math == 0).
    // Packed segments > 1, relativeScores, Key 22 (math != 0), and Hier stay safely on W66 V1.
    const bool v2SaveOk = (save == SavePolicy::INFER) || (save == SavePolicy::RECOMPUTE);
    const bool v2FamilyOk =
        (family == ScheduleFamily::MR || family == ScheduleFamily::FLAT) ||
        (family == ScheduleFamily::COMM_FALLBACK && legacyTwo && save == SavePolicy::INFER && math == 0U);
    const bool v2Common = v2SaveOk && v2FamilyOk && (segments == 1) && !td->relativeScores && (td->tokens >= 1U) &&
        (!td->useInputStrides || V2StridesSupported(td->inputStrides, td->gateFlags));
    const uint32_t mrRollingWidthActive = (multiRootFlags >> 20U) & 0xFFU;
    // Empirical silicon A/B proved single-node 4K 2-Wave regresses H=64 +8.76% (breaks DualHead DualStream on r0).
    // Keep kFlagMrIntraNode2Wave disabled so 4K retains full 1-Wave DualHead DualStream (S=8 Ring).
    const uint32_t r0WaveHeads = legacyTwo ? (uHeads / 2U)
        : ((mr && mrRollingWidthActive != 0U) ? mrRollingWidthActive : uHeads);
    const bool v2TryR0Ring = V2CanUseRank0Ring(v2Common, td->preNumRanks, td->postNumRanks,
        stream, usePrepareCache, mr, r0WaveHeads, workers);
    // Rank 0 V2 Cache3Zone is restricted strictly to MR (non-FLAT) so FLAT Fast wavePipelinedR0
    // never mixes V1 ForwardZeroTailTail with V2 PrepareTailSummaries.
    const bool v2TryCache3Zone = V2CanUseCache3Zone(v2Common, usePrepareCache, v2TryR0Ring,
        td->preNumRanks, td->postNumRanks, stream, uHeads, workers, td->tokens, mr);

    uint64_t activeCacheAndScratch = usePrepareCache
        ? (prepareCacheBytes + uint64_t{workers} * kTailScratchPerWorkerBytes)
        : fallbackScratch;
    if (v2TryCache3Zone) {
        const uint64_t v2Bytes = V2Cache3ZoneWorkspaceBytes(td->prepareCacheHeads, td->prepareCacheChunks, workers);
        const uint64_t v2Ws = a5MixWorkspaceReserve + recurrence + repair + v2Bytes;
        if (v2Ws <= maxTotalWorkspaceBytes) {
            td->wavePlan |= kFlagV2Cache3Zone;
            activeCacheAndScratch = std::max(activeCacheAndScratch, v2Bytes);
        }
    } else if (v2TryR0Ring) {
        const uint64_t r0Bytes = V2Rank0RingWorkspaceBytes(uHeads, workers);
        const uint64_t r0Ws = a5MixWorkspaceReserve + recurrence + repair + r0Bytes;
        if (r0Ws <= maxTotalWorkspaceBytes) {
            td->wavePlan |= kFlagV2Rank0Ring;
            if (segments == 1U && !hasTailSplit && !stream && ((uHeads % r0WaveHeads) == 0U)) {
                activeCacheAndScratch = r0Bytes;
                td->prepareCacheHeads = 0U;
                td->prepareCacheChunks = 0U;
            } else {
                activeCacheAndScratch = std::max(activeCacheAndScratch, r0Bytes);
            }
        }
    }
    const bool needMixReserve = repair || usePrepareCache || recurrence || fallbackScratch ||
        ((td->wavePlan & (kFlagV2Cache3Zone | kFlagV2Rank0Ring)) != 0U);
    td->systemWorkspace = needMixReserve ? a5MixWorkspaceReserve : 0ULL;
    workspace[0] = td->systemWorkspace + recurrence + repair + activeCacheAndScratch;
    if (workspace[0] > maxTotalWorkspaceBytes) return invalid("workspace", "plan exceeds cache budget");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileFlashKdaCpFwd(gert::TilingContext* context)
{
    Normalized normalized;
    if (ValidateAndNormalize(context, normalized) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    auto* td = context->GetTilingData<FlashKdaCpFwdTiling>();
    const auto save = ResolveSavePolicy(td->saveTraining, td->disableRecompute, td->savedChunks != 0);
    const auto math = ResolveMathPolicy(td->useGateInKernel, normalized.safeGate, td->lowerBound, td->hasAlpha,
                                        td->useQkL2Norm, td->useBetaSigmoid);
    ScheduleFamily family;
    if (save == SavePolicy::INVALID || math == kInvalidMath ||
        ResolveExecutionPlan(context, normalized, save, math, family) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    const auto id = SelectKernelId(family, save, math);
    if (id == kInvalidKernelId) return ge::GRAPH_FAILED;
    const auto encoded = EncodeForwardTilingKey(id);
    const char* trace = std::getenv("FLA_NPU_KCP_TRACE_KEY");
    if (trace && std::strcmp(trace, "1") == 0) {
        std::fprintf(stderr, "KCP_KERNEL_ID=%u encoded=%llu protocol=%u math=%u save=%u cache=%u workers=%u\n",
            id, static_cast<unsigned long long>(encoded), static_cast<unsigned>(normalized.wire.algorithm()),
            math, static_cast<unsigned>(save), td->prepareCacheHeads, td->workers);
    }
    context->SetBlockDim(td->workers);
    context->SetTilingKey(encoded);
    context->GetRawTilingData()->SetDataSize(sizeof(*td));
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(FlashKdaCpFwd).Tiling(TileFlashKdaCpFwd);
} // namespace optiling

extern "C" __attribute__((visibility("default"))) int flaKcpForwardWave35BPlatformLimits(uint32_t* cores, uint64_t* reserve)
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform || !cores || !reserve) {
        return -1;
    }
    *cores = platform->GetCoreNumAic();
    *reserve = platform->GetLibApiWorkSpaceSize();
    return platform->GetCurNpuArch() == NpuArch::DAV_3510 ? 1 : 0;
}


extern "C" __attribute__((visibility("default"))) int flaKcpForward24KeyLimits(
    uint32_t* cores, uint64_t* reserve, uint64_t* l2)
{
    if (!l2 || flaKcpForwardWave35BPlatformLimits(cores, reserve) != 1) return -1;
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::L2, *l2);
    return 1;
}
