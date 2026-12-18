// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <algorithm>
#include <vector>

#include "acl/acl_rt.h"
#include "shmem.h"
#include "kcp_shmem/forward_window.h"
#include "forward_host.h"

using namespace KcpShmem;

namespace {
constexpr int kIncomplete = -3;

int InitializeWindow(uint8_t* arena, uint32_t rank, uint32_t world, uint32_t pe, uint32_t heads,
                     uint32_t exchangeMode, const GatherWindow& window, int64_t* words)
{
    if (!arena || !words || rank >= world || words[kForwardWindowHeader + rank] != pe) {
        return ACLSHMEM_INVALID_VALUE;
    }
    for (uint32_t i = 0; i < world; ++i) {
        const auto target = words[kForwardWindowHeader + i];
        if (target < 0 || target >= world ||
            std::find(words + kForwardWindowHeader, words + kForwardWindowHeader + i, target) !=
            words + kForwardWindowHeader + i) {
            return ACLSHMEM_INVALID_VALUE;
        }
    }
    words[0] = exchangeMode;
    words[1] = rank;
    words[2] = reinterpret_cast<int64_t>(arena);
    words[3] = window.bytes;
    words[4] = heads;
    const auto reset = aclrtMemset(arena, window.bytes, 0, window.bytes);
    if (reset != ACL_SUCCESS) {
        return reset;
    }
    std::vector<uint32_t> freeLines(static_cast<size_t>(window.signals) * kLine / sizeof(uint32_t));
    for (uint32_t i = 0; i < window.signals; ++i) {
        freeLines[static_cast<size_t>(i) * kLine / sizeof(uint32_t)] = 1U;
    }
    const auto size = freeLines.size() * sizeof(uint32_t);
    return aclrtMemcpy(arena + window.free, size, freeLines.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
}

int CheckWindow(uint8_t* arena, const GatherWindow& window, uint32_t epoch)
{
    if (epoch == 0) {
        return ACL_SUCCESS;
    }
    uint32_t completion = 0;
    const auto status = aclrtMemcpy(&completion, sizeof(completion),
        arena + window.completed, sizeof(completion),
        ACL_MEMCPY_DEVICE_TO_HOST);
    if (status != ACL_SUCCESS) {
        return status;
    }
    return completion == epoch ? ACL_SUCCESS : kIncomplete;
}

int ResetWindowProtocolState(uint8_t* arena, const GatherWindow& window)
{
    if (!arena) {
        return ACLSHMEM_INVALID_VALUE;
    }
    const uint64_t readyBytes = window.free - window.ready;
    auto status = aclrtMemset(arena + window.ready, readyBytes, 0, readyBytes);
    if (status != ACL_SUCCESS) {
        return status;
    }
    std::vector<uint32_t> freeLines(static_cast<size_t>(window.signals) * kLine / sizeof(uint32_t), 0U);
    for (uint32_t i = 0; i < window.signals; ++i) {
        freeLines[static_cast<size_t>(i) * kLine / sizeof(uint32_t)] = 1U;
    }
    const size_t freeBytes = freeLines.size() * sizeof(uint32_t);
    status = aclrtMemcpy(arena + window.free, freeBytes, freeLines.data(), freeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (status != ACL_SUCCESS) {
        return status;
    }
    // Clear staging, received, and sent while preserving completed (matches host epoch).
    const uint64_t ctrlBytes = window.completed - window.staging;
    return aclrtMemset(arena + window.staging, ctrlBytes, 0, ctrlBytes);
}
}

namespace KcpShmem {
const char* PlanForward(NpuArch arch, const KcpHostConfig& c, KcpForwardPlan& plan)
{
    plan = {};
    if (arch == NpuArch::DAV_2201) {
        plan.arch = 2201;
        return "A3 (DAV_2201) forward SHMEM window backend is not yet registered";
    }
    if (arch != NpuArch::DAV_3510) return "unsupported KCP forward architecture";
    if (c.world < 2 || c.world > INT32_MAX || c.rank >= c.world || !c.heads || c.heads > 128 ||
        c.transport > 6 || c.exchange_mode > kExchangeHierarchicalScan) {
        return "invalid KCP forward configuration";
    }
    constexpr uint32_t alignment = 2U << 20;
    const auto mode = c.exchange_mode ? c.exchange_mode : kExchangeHierarchicalScan;
    const auto bytes = BuildGatherWindow(c.world, c.heads, mode).bytes;
    plan = {3510, 1, kExchangeHierarchicalScan, 0x7e, 0x7f, 1, kForwardWindowHeader + c.world,
            alignment, bytes, ((bytes + alignment - 1) / alignment + 1) * alignment};
    return nullptr;
}

int InitializeForward(const KcpForwardPlan& plan, const KcpHostConfig& c, uint8_t* arena,
                      const int64_t* peers, int64_t* words)
{
    if (plan.arch != 3510) return ACLSHMEM_INVALID_VALUE;
    std::copy_n(peers, c.world, words + kForwardWindowHeader);
    return InitializeWindow(arena, c.rank, c.world, peers[c.rank], c.heads, c.exchange_mode,
                            BuildGatherWindow(c.world, c.heads, c.exchange_mode), words);
}

int CheckForward(const KcpForwardPlan& plan, const KcpHostConfig& c, uint8_t* arena, uint32_t epoch)
{
    if (plan.arch != 3510) return ACLSHMEM_INVALID_VALUE;
    return CheckWindow(arena, BuildGatherWindow(c.world, c.heads, c.exchange_mode), epoch);
}

int ResetForward(const KcpForwardPlan& plan, const KcpHostConfig& c, uint8_t* arena)
{
    if (plan.arch != 3510) return ACLSHMEM_INVALID_VALUE;
    return ResetWindowProtocolState(arena, BuildGatherWindow(c.world, c.heads, c.exchange_mode));
}
} // namespace KcpShmem
