// SPDX-License-Identifier: BSD-3-Clause
#include "kcp_shmem/session_api.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include "acl/acl_rt.h"
#include "forward_host.h"
#include "shmem_session_common.h"
#include "shmem.h"
#include "kcp_shmem/kcp_shmem_context.h"

extern "C" {
int kcp_shmem_uid(uint8_t*, size_t);
int kcp_shmem_finalize(uint8_t*);
int kcp_shmem_drain(aclrtStream);
}

namespace {
using namespace KcpShmem;
constexpr int kArgumentError = -100;
constexpr int kStateError = -101;
constexpr int kInternalError = -102;

struct Window {
    uint8_t* arena = nullptr;
    void* descriptor = nullptr;
    uint64_t words = 0;
    uint32_t epoch = 0;
    FlaWorkspace workspace{};
};

struct Session {
    int64_t id;
    KcpHostConfig config;
    std::vector<int64_t> rankToPe;
    KcpForwardPlan plan;
    Window forward;
    bool submission = false;
    bool sealed = false;
    bool drained = false;
    bool resetPermitted = false;
    bool sessionPoisoned = false;
};

std::mutex mutex;
std::condition_variable submissionFinished;
std::optional<Session> active;
int64_t nextId = 1;
bool poisoned = false;
thread_local char lastError[256] = {};

int Status(const char* phase, int status)
{
    if (status != 0) {
        std::snprintf(lastError, sizeof(lastError), "%s (status %d)", phase, status);
    }
    return status;
}

template<class Func>
int Call(Func body) noexcept
{
    lastError[0] = '\0';
    try {
        return body();
    } catch (const std::exception& error) {
        return Status(error.what(), kInternalError);
    } catch (...) {
        return Status("unexpected KCP Host error", kInternalError);
    }
}

Session* Find(int64_t id)
{
    return active && active->id == id ? &*active : nullptr;
}

bool CurrentDevice(int32_t expected)
{
    int32_t device = -1;
    return aclrtGetDevice(&device) == ACL_SUCCESS && device == expected;
}

int ValidateCreate(const KcpHostConfig* config, const int64_t* peers, KcpForwardPlan& plan)
{
    if (active || poisoned || aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
        return Status("KCP SHMEM runtime is busy or needs a worker restart", kStateError);
    }
    if (!config || !peers || !config->stream || !config->exchange_mode || !CurrentDevice(config->device)) {
        return Status("invalid KCP session configuration or current device", kArgumentError);
    }
    if (const auto rc = kcp_host_plan_forward(config, &plan)) return rc;
    std::vector<bool> seen(config->world, false);
    for (uint32_t rank = 0; rank < config->world; ++rank) {
        const auto pe = peers[rank];
        if (pe < 0 || pe >= config->world || seen[pe]) {
            return Status("KCP PE mapping must be a permutation", kArgumentError);
        }
        seen[pe] = true;
    }
    return 0;
}

int AllocateDescriptor(Window& window, size_t words)
{
    window.words = words;
    return Status("allocate communication descriptor",
        aclrtMalloc(&window.descriptor, words * sizeof(int64_t), ACL_MEM_MALLOC_NORMAL_ONLY));
}

int CopyDescriptor(const Window& window, const std::vector<int64_t>& words)
{
    const auto bytes = words.size() * sizeof(words[0]);
    return Status("copy communication descriptor",
        aclrtMemcpy(window.descriptor, bytes, words.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}
}

extern "C" uint32_t kcp_host_abi_version(void) { return KCP_HOST_ABI_VERSION; }
extern "C" const char* kcp_host_last_error(void) { return lastError; }
extern "C" size_t kcp_host_uid_size(void) { return sizeof(aclshmemx_uniqueid_t); }

extern "C" int kcp_host_plan_forward(const KcpHostConfig* config, KcpForwardPlan* plan)
{
    return Call([&] {
        if (!config || !plan) return Status("missing KCP forward config or plan", kArgumentError);
        const auto error = PlanForward(op::GetCurrentPlatformInfo().GetCurNpuArch(), *config, *plan);
        return error ? Status(error, kArgumentError) : 0;
    });
}

extern "C" int kcp_host_get_uid(uint8_t* uid, size_t size)
{
    if (!uid || size != kcp_host_uid_size()) {
        return Status("invalid SHMEM UID buffer", kArgumentError);
    }
    return Status("get SHMEM UID", kcp_shmem_uid(uid, size));
}

extern "C" int kcp_host_preflight(const KcpHostConfig* config, const int64_t* rankToPe)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        KcpForwardPlan plan{};
        return ValidateCreate(config, rankToPe, plan);
    });
}

extern "C" int kcp_host_create(const KcpHostConfig* config, const int64_t* rankToPe,
    const uint8_t* uid, size_t uidSize, int64_t* id)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!uid || uidSize != kcp_host_uid_size() || !id || nextId == std::numeric_limits<int64_t>::max()) {
            return Status("invalid SHMEM UID or output handle", kArgumentError);
        }
        *id = 0;
        KcpForwardPlan plan{};
        const auto valid = ValidateCreate(config, rankToPe, plan);
        if (valid) {
            return valid;
        }
        active.emplace(Session{nextId++, *config, {rankToPe, rankToPe + config->world}, plan});
        auto& session = *active;
        const auto& c = session.config;

        // Once any rank may have entered SHMEM, keep resources until the group
        // exits if initialization fails. Entering another collective is unsafe.
        poisoned = true;
        const auto pe = session.rankToPe[c.rank];
        auto rc = Status("initialize SHMEM", InitializeShmem(
            uid, uidSize, pe, c.world, c.transport, plan.heap_bytes));
        if (rc) {
            return rc;
        }
        auto& window = session.forward;
        window.arena = static_cast<uint8_t*>(aclshmem_malloc(plan.window_bytes));
        if (!window.arena) {
            return Status("allocate forward symmetric window", kInternalError);
        }
        // aclshmem_malloc includes a team barrier. Fail locally only after all PEs
        // have entered it, before publishing a descriptor to either core type.
        if (aclshmem_my_pe() != pe || aclshmem_n_pes() != static_cast<int32_t>(c.world)) {
            return Status("SHMEM PE or world size mismatch", kStateError);
        }
        std::vector<int64_t> words(plan.descriptor_words);
        rc = Status("initialize forward window", InitializeForward(
            plan, c, window.arena, session.rankToPe.data(), words.data()));
        if (!rc) rc = AllocateDescriptor(window, words.size());
        if (!rc) rc = CopyDescriptor(window, words);
        if (!rc) {
            poisoned = false;
            *id = session.id;
        }
        return rc;
    });
}

static uint32_t EpochLimit(const Session& session)
{
    return IsLogSlotExchangeMode(session.config.exchange_mode) ? kMaxMrHostEpoch : kMaxHostEpoch;
}

extern "C" int kcp_host_stats(int64_t id, uint64_t stats[4])
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || !stats || s->submission) {
            return Status("cannot sample closed or submitting KCP session", kStateError);
        }
        stats[0] = s->forward.epoch;
        stats[1] = EpochLimit(*s);
        stats[2] = s->forward.workspace.capacity;
        stats[3] = s->forward.workspace.allocations;
        return 0;
    });
}

extern "C" int kcp_host_begin(int64_t id, int32_t device,
    uintptr_t stream, KcpHostSubmission* submission)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || s->sealed || s->sessionPoisoned || s->submission || device != s->config.device ||
            stream != s->config.stream || !submission) {
            return Status("KCP submission requires an open healthy matching session, device and stream", kStateError);
        }
        auto& window = s->forward;
        if (!window.descriptor || window.epoch >= EpochLimit(*s)) {
            return Status("KCP forward window is unprepared or has exhausted its epochs", kStateError);
        }
        s->submission = true;
        *submission = {reinterpret_cast<uintptr_t>(window.descriptor), window.words, s->config.rank,
            s->config.world, s->config.heads, s->config.exchange_mode, window.epoch + 1, &window.workspace};
        return 0;
    });
}

extern "C" void kcp_host_finish(int64_t id, int submitted)
{
    const std::lock_guard<std::mutex> lock(mutex);
    auto* s = Find(id);
    if (s && s->submission) {
        if (submitted) {
            s->resetPermitted = false;
            ++s->forward.epoch;
        }
        s->submission = false;
        submissionFinished.notify_all();
    }
}

extern "C" int kcp_host_seal(int64_t id)
{
    return Call([&] {
        std::unique_lock<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || poisoned || !CurrentDevice(s->config.device)) {
            return Status("invalid KCP session, failed collective setup or current device", kStateError);
        }
        s->sealed = true;
        const auto sealed = submissionFinished.wait_for(lock, std::chrono::seconds(15), [id] {
            auto* current = Find(id);
            return !current || !current->submission;
        });
        return sealed ? 0 : Status("timed out sealing KCP host submissions", kStateError);
    });
}

extern "C" int kcp_host_drain(int64_t id, int* completionStatus)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || s->submission || !completionStatus || !CurrentDevice(s->config.device)) {
            return Status("cannot drain KCP session on this device", kStateError);
        }
        *completionStatus = 0;
        const auto& c = s->config;
        const auto rc = Status("drain KCP stream", kcp_shmem_drain(reinterpret_cast<aclrtStream>(c.stream)));
        s->drained = s->sealed && rc == 0;
        s->resetPermitted = false;
        if (rc) {
            s->sessionPoisoned = true;
            return rc;
        }
        *completionStatus = CheckForward(s->plan, c, s->forward.arena, s->forward.epoch);
        if (*completionStatus != 0) {
            s->sessionPoisoned = true;
        } else if (s->sessionPoisoned) {
            *completionStatus = kStateError;
        } else {
            s->resetPermitted = true;
        }
        return 0;
    });
}

extern "C" int kcp_host_reset_window(int64_t id)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || !s->resetPermitted || s->sealed || s->sessionPoisoned || s->submission ||
            !CurrentDevice(s->config.device)) {
            return Status("cannot reset KCP window on this device or session state", kStateError);
        }
        s->resetPermitted = false;
        // Reset can fail or throw after the first write. Reopen only on success.
        s->sessionPoisoned = true;
        const auto rc = ResetForward(s->plan, s->config, s->forward.arena);
        if (!rc) s->sessionPoisoned = false;
        return Status("reset KCP forward window", rc);
    });
}

extern "C" void kcp_host_poison(int64_t id)
{
    const std::lock_guard<std::mutex> lock(mutex);
    auto* s = Find(id);
    if (s) {
        s->sessionPoisoned = true;
    }
}

extern "C" int kcp_host_destroy(int64_t id)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || !s->sealed || !s->drained || !CurrentDevice(s->config.device)) {
            return Status("KCP session must be sealed and drained before destroy", kStateError);
        }
        auto& slot = s->forward.workspace;
        if (slot.owner) slot.release(slot.owner);
        slot = {};
        const auto rc = s->forward.descriptor ? aclrtFree(s->forward.descriptor) : ACL_SUCCESS;
        const auto finalized = kcp_shmem_finalize(s->forward.arena);
        active.reset();
        poisoned = finalized != 0 || rc != 0;
        return Status("destroy KCP session", finalized ? finalized : rc);
    });
}

extern "C" int kcp_host_read_context(int64_t id, int64_t* words, size_t count)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || !words || !CurrentDevice(s->config.device)) {
            return Status("invalid KCP diagnostic request", kArgumentError);
        }
        const auto& window = s->forward;
        if (!window.descriptor || count != window.words) {
            return Status("invalid KCP diagnostic buffer", kArgumentError);
        }
        const auto bytes = count * sizeof(int64_t);
        return Status("read communication descriptor",
            aclrtMemcpy(words, bytes, window.descriptor, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    });
}
