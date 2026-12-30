// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>

namespace KcpShmem {
enum class ScheduleFamily : uint32_t { MR, FLAT, COMM_FALLBACK };
enum class SavePolicy : uint32_t { INFER, INFER_H, RECOMPUTE, TRAIN_SAVED, RUNTIME, INVALID };
enum class GateKind : uint32_t { BoundedSigmoid, DirectLog, Softplus };
enum class MathDispatch : uint32_t { STATIC, FLEX };
constexpr uint32_t kInvalidKernelId = 0xffffffffU;
constexpr uint32_t kInvalidMath = 0xffffffffU;

constexpr SavePolicy ResolveSavePolicy(bool train, bool full, bool chunks)
{
    if (full && (!train || !chunks)) return SavePolicy::INVALID;
    if (train) return chunks ? SavePolicy::TRAIN_SAVED : SavePolicy::RECOMPUTE;
    return chunks ? SavePolicy::INFER_H : SavePolicy::INFER;
}

constexpr uint32_t ResolveMathPolicy(bool gate, bool safe, float bound, bool alpha, bool norm, bool beta)
{
    if (!(bound >= -5.f && bound <= 0.f) || (!gate && bound < 0.f) ||
        (gate && !(bound < 0.f) && (safe || !alpha))) return kInvalidMath;
    const auto kind = !gate ? GateKind::DirectLog :
        (bound < 0.f ? GateKind::BoundedSigmoid : GateKind::Softplus);
    return 4U * static_cast<uint32_t>(kind) + 2U * !norm + !beta;
}

constexpr uint32_t SelectKernelId(ScheduleFamily family, SavePolicy save, uint32_t math)
{
    if (save >= SavePolicy::RUNTIME || math >= 12U) return kInvalidKernelId;
    switch (family) {
        case ScheduleFamily::MR:
            if (save == SavePolicy::INFER) return math;
            if (save == SavePolicy::INFER_H) return 12;
            if (save == SavePolicy::RECOMPUTE) return math == 0 ? 13 : 14;
            return 15;
        case ScheduleFamily::FLAT:
            if (save == SavePolicy::INFER) return math == 0 ? 16 : 17;
            if (save == SavePolicy::INFER_H) return 18;
            if (save == SavePolicy::RECOMPUTE) return math == 0 ? 19 : 20;
            return 21;
        case ScheduleFamily::COMM_FALLBACK: return 22;
    }
    return kInvalidKernelId;
}

template<uint32_t M> struct StaticMath {
    static_assert(M < 12);
    static constexpr uint32_t kMathId = M;
    static constexpr bool isStatic = true;
    static constexpr bool kGuard = M != 0;
    static constexpr GateKind gate = static_cast<GateKind>(M / 4);
    static constexpr bool normalizeQK = (M & 2U) == 0;
    static constexpr bool sigmoidBeta = (M & 1U) == 0;
};
struct FlexMath {
    static constexpr uint32_t kMathId = 0xFFFFFFFFU;
    static constexpr bool isStatic = false;
    static constexpr bool kGuard = true;
};

template<SavePolicy S> struct SaveTraits {
    static_assert(S < SavePolicy::INVALID);
    static constexpr bool runtime = S == SavePolicy::RUNTIME;
    static constexpr bool isTraining = S == SavePolicy::RECOMPUTE || S == SavePolicy::TRAIN_SAVED;
    static constexpr bool writeTrainingH0 = runtime || isTraining;
    static constexpr bool writeTrainingAux = writeTrainingH0;
    static constexpr bool writeChunkState = runtime || S == SavePolicy::INFER_H || S == SavePolicy::TRAIN_SAVED;
    static constexpr bool mayWriteFullActivations = runtime || S == SavePolicy::TRAIN_SAVED;
    static constexpr bool foldQueryScale = !runtime && !isTraining;
};

template<ScheduleFamily F> struct ScheduleTraits {
    static constexpr bool multiRoot = F == ScheduleFamily::MR;
    static constexpr bool flat = F == ScheduleFamily::FLAT;
    static constexpr bool hierarchical = F == ScheduleFamily::COMM_FALLBACK;
};

constexpr bool StaticMathId(uint32_t id)
{
    return id < 12 || id == 13 || id == 16 || id == 19;
}
template<uint32_t Id, bool = StaticMathId(Id)> struct MathForId { using type = FlexMath; };
template<uint32_t Id> struct MathForId<Id, true> { using type = StaticMath<(Id < 12 ? Id : 0)>; };

template<uint32_t Id> struct KeyTraits {
    static_assert(Id < 23);
    static constexpr auto family = Id < 16 ? ScheduleFamily::MR : Id < 22 ? ScheduleFamily::FLAT :
        ScheduleFamily::COMM_FALLBACK;
    static constexpr auto save = Id == 22 ? SavePolicy::RUNTIME :
        Id == 12 || Id == 18 ? SavePolicy::INFER_H :
        Id == 13 || Id == 14 || Id == 19 || Id == 20 ? SavePolicy::RECOMPUTE :
        Id == 15 || Id == 21 ? SavePolicy::TRAIN_SAVED : SavePolicy::INFER;
    using Math = typename MathForId<Id>::type;
    using Save = SaveTraits<save>;
    using Schedule = ScheduleTraits<family>;
    static constexpr bool isMR = Schedule::multiRoot;
    static constexpr bool isFlat = Schedule::flat;
    static constexpr bool isCommFallback = Schedule::hierarchical;
    static constexpr bool staticMath = Math::isStatic;
    static constexpr auto math = staticMath ? MathDispatch::STATIC : MathDispatch::FLEX;
    static_assert(SelectKernelId(family, Save::runtime ? SavePolicy::INFER : save,
                               Id < 12 ? Id : staticMath ? 0 : 1) == Id);
};

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
__aicore__
#endif
constexpr bool FitsTwoWave(uint32_t heads, uint32_t workers, uint32_t k, uint32_t slots, uint32_t signals)
{
    if (!k || !workers || heads < 2U * workers || heads % 2 || heads / 2 < k || slots > 8) return false;
    const uint64_t stripe = (heads / 2 + k - 1) / k;
    return 4ULL * signals >= 2ULL * (k - 1 + slots) &&
        2ULL * (2 * k - 1 + slots) * stripe <= uint64_t{signals} * heads &&
        (k + 1) * stripe <= 2ULL * heads;
}
} // namespace KcpShmem
