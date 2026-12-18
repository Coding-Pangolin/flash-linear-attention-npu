// SPDX-License-Identifier: BSD-3-Clause
// Compiled with empty vendor headers by test_kcp_wave48.NativeDrain.
#include <cassert>
#include <cstring>
using aclrtStream = void*;
using aclshmemx_uniqueid_t = int;
enum { ACL_SUCCESS, ACL_MEM_MALLOC_NORMAL_ONLY, ACL_MEMCPY_HOST_TO_DEVICE,
       ACL_MEMCPY_DEVICE_TO_HOST, ACLSHMEM_STATUS_NOT_INITIALIZED, ACLSHMEM_INVALID_VALUE };
enum class NpuArch { DAV_2201, DAV_3510, Other };
static auto arch = NpuArch::DAV_3510;
namespace op {
struct Platform { NpuArch GetCurNpuArch() { return arch; } };
Platform GetCurrentPlatformInfo() { return {}; }
}
static unsigned long heap, windowBytes;
static int drained, completion, streamError, copyError, failWrite, writes;
static int actualPe = 2, actualWorld = 4;
int aclshmem_my_pe() { return actualPe; }
int aclshmem_n_pes() { return actualWorld; }
int WriteStatus() { return ++writes == failWrite ? 41 : 0; }
int aclshmemx_init_status() { return ACLSHMEM_STATUS_NOT_INITIALIZED; }
void* aclshmem_malloc(unsigned long bytes) { windowBytes = bytes; return reinterpret_cast<void*>(4096); }
int aclrtMalloc(void** p, unsigned long, int) { *p = reinterpret_cast<void*>(8192); return 0; }
int aclrtMemset(void*, unsigned long, int, unsigned long) { return WriteStatus(); }
int aclrtMemcpy(void* dst, unsigned long, const void*, unsigned long, int kind) {
    if (kind != ACL_MEMCPY_DEVICE_TO_HOST) return WriteStatus();
    if (copyError) return copyError;
    *static_cast<unsigned*>(dst) = completion;
    return 0;
}
int aclrtGetDevice(int* d) { *d = 0; return 0; }
int aclrtFree(void*) { return 0; }
#include "kcp_shmem/forward_host.cpp"
#include "kcp_shmem/session_api.cpp"
int KcpShmem::InitializeShmem(const uint8_t*, size_t, uint32_t, uint32_t, uint32_t, uint64_t bytes) {
    heap = bytes;
    return 0;
}
extern "C" int kcp_shmem_uid(uint8_t*, size_t) { return 0; }
extern "C" int kcp_shmem_drain(aclrtStream) { ++drained; return streamError; }
extern "C" int kcp_shmem_finalize(uint8_t*) { return 0; }

int main() {
    KcpHostConfig c{0, 0, 8, 64, 1, 0, 0};
    KcpForwardPlan p{};
    assert(kcp_host_abi_version() == 4);
    assert(kcp_host_plan_forward(nullptr, &p) == kArgumentError);
    assert(kcp_host_plan_forward(&c, nullptr) == kArgumentError);
    for (auto world : {8U, 16U}) {
        c.world = world;
        for (unsigned mode = 0; mode <= 6; ++mode) {
            c.exchange_mode = mode;
            assert(kcp_host_plan_forward(&c, &p) == 0);
            assert(p.arch == 3510 && p.default_exchange_mode == 6 && p.layout_version == 1);
            assert(p.supported_exchange_mask == 0x7e && p.supported_transport_mask == 0x7f);
            assert(p.supports_training_caches && p.descriptor_words == 5 + world && p.alignment_bytes == 2 << 20);
            const auto resolved = mode ? mode : 6;
            assert(p.window_bytes == BuildGatherWindow(world, 64, resolved).bytes);
            const auto mb = IsLogSlotExchangeMode(resolved) ? (world == 8 ? 48 : 56) : (world == 8 ? 80 : 144);
            assert(p.heap_bytes == uint64_t(mb) << 20);
        }
    }
    for (auto bad : {KcpHostConfig{0,0,1,64}, KcpHostConfig{0,0,4,0}, KcpHostConfig{0,0,4,129},
                     KcpHostConfig{0,0,4,64,0,7}, KcpHostConfig{0,0,4,64,7}, KcpHostConfig{0,4,4,64}}) {
        assert(kcp_host_plan_forward(&bad, &p) == kArgumentError);
    }
    arch = NpuArch::DAV_2201;
    assert(kcp_host_plan_forward(&c, &p) == kArgumentError && p.arch == 2201 && !p.heap_bytes);
    assert(std::strstr(kcp_host_last_error(), "A3 (DAV_2201) forward SHMEM window backend is not yet registered"));
    arch = NpuArch::Other;
    assert(kcp_host_plan_forward(&c, &p) == kArgumentError && !p.window_bytes);
    assert(!heap && !windowBytes);
    arch = NpuArch::DAV_3510;
    c.world = 4;
    c.stream = 1;
    const int64_t peers[] = {2, 3, 0, 1};
    int64_t id;
    uint8_t uid[sizeof(aclshmemx_uniqueid_t)]{};
    assert(kcp_host_plan_forward(&c, &p) == 0);
    assert(kcp_host_create(&c, peers, uid, sizeof(uid), &id) == 0);
    assert(heap == p.heap_bytes && heap == (40 << 20) && windowBytes == p.window_bytes);
    KcpHostSubmission submission{};
    auto begin = [&] { return kcp_host_begin(id, c.device, c.stream, &submission); };
    auto submit = [&] {
        assert(begin() == 0);
        kcp_host_finish(id, 1);
        completion = submission.epoch;
    };
    auto refused = [&] {
        const auto epoch = active->forward.epoch;
        assert(begin() != 0 && kcp_host_reset_window(id) != 0);
        assert(active->forward.epoch == epoch);
    };
    int status = -1;
    assert(kcp_host_reset_window(id) != 0);
    submit();
    assert(kcp_host_reset_window(id) != 0 && drained == 0);
    assert(kcp_host_drain(id, &status) == 0 && status == 0);
    assert(kcp_host_reset_window(id) == 0);
    submit();
    assert(submission.epoch == 2 && drained == 1);
    assert(kcp_host_drain(id, &status) == 0 && status == 0);
    submit();  // New work invalidates an unused reset permission.
    assert(kcp_host_reset_window(id) != 0);
    kcp_host_poison(id);
    assert(kcp_host_drain(id, &status) == 0 && status != 0);
    completion = 42;
    assert(kcp_host_seal(id) == 0);
    streamError = 17;
    assert(kcp_host_drain(id, &status) == 17);
    assert(kcp_host_destroy(id) != 0);
    streamError = 0;
    assert(kcp_host_drain(id, &status) == 0 && status == kIncomplete);
    assert(drained == 5 && kcp_host_destroy(id) == 0);

    // Inject each completion fault independently on a fresh, unsealed session.
    for (int failure : {17, 23, kIncomplete}) {
        assert(kcp_host_create(&c, peers, uid, sizeof(uid), &id) == 0);
        submit();
        if (failure == 17) streamError = failure;
        if (failure == 23) copyError = failure;
        if (failure == kIncomplete) ++completion;
        const int rc = kcp_host_drain(id, &status);
        assert(rc == streamError && status == (streamError ? 0 : failure));
        refused();
        assert(kcp_host_seal(id) == 0);
        if (streamError) {
            assert(kcp_host_drain(id, &status) == streamError && kcp_host_destroy(id) != 0);
        }
        streamError = copyError = 0;
        completion = submission.epoch;
        assert(kcp_host_drain(id, &status) == 0 && status == kStateError);
        assert(kcp_host_destroy(id) == 0);
    }
    for (int write : {1, 2, 3}) {
        assert(kcp_host_create(&c, peers, uid, sizeof(uid), &id) == 0);
        submit();
        assert(kcp_host_drain(id, &status) == 0 && status == 0);
        writes = 0;
        failWrite = write;
        assert(kcp_host_reset_window(id) == 41 && writes == write);
        failWrite = 0;
        refused();
        assert(kcp_host_seal(id) == 0);
        assert(kcp_host_drain(id, &status) == 0 && status == kStateError);
        assert(kcp_host_destroy(id) == 0);
    }

    // A mismatch must fail before any descriptor or window write. A real
    // group restarts the worker after a failed collective setup.
    for (bool badPe : {true, false}) {
        actualPe = badPe ? 1 : 2;
        actualWorld = badPe ? 4 : 3;
        writes = 0;
        assert(kcp_host_create(&c, peers, uid, sizeof(uid), &id) == kStateError);
        assert(id == 0 && poisoned && writes == 0 && !active->forward.descriptor);
        assert(std::strstr(kcp_host_last_error(), "SHMEM PE or world size mismatch"));
        active.reset();
        poisoned = false;
    }
}
