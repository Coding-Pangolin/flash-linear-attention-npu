// SPDX-License-Identifier: BSD-3-Clause
// CPU test of the actual enqueue path with a deferred torch_npu queue.
#include "stable/exec.h"
#include <cassert>
#include <thread>

using fla_npu_stable::Runtime;
namespace stable = fla_npu_stable::stable;
static std::vector<std::function<int()>> pending;
static std::set<int64_t> poisoned;
static int calls = 0;

Runtime& Runtime::instance() { static Runtime runtime; return runtime; }
bool Runtime::enqueue_enabled() { return true; }
std::string Runtime::recent_error_message() { return {}; }
void Runtime::enqueue(const std::string&, const std::function<int()>& fn) { pending.push_back(fn); }
extern "C" void kcp_host_poison(int64_t id) { poisoned.insert(id); }

static int launch(void*, uint64_t rc, stable::aclOpExecutor*, void*)
{
    ++calls;
    return static_cast<int>(rc);
}

static bool submit(int64_t id, int rc)
{
    if (poisoned.count(id)) return false;
    auto held = std::make_unique<int>(123);
    return stable::detail::enqueue_launch(Runtime::instance(), "aclnnFlashKdaCpFwd",
        launch, 1, nullptr, rc, nullptr, held, stable::detail::PoisonSession{id, kcp_host_poison});
}

int main()
{
    assert(submit(7, 42) && submit(8, 0));
    assert(calls == 0 && poisoned.empty());
    std::thread consumer([] {
        assert(pending[0]() == 42);
        assert(pending[1]() == 0);
    });
    consumer.join();
    stable::detail::check_async_failure();
    assert(calls == 2 && poisoned == std::set<int64_t>{7});
    assert(!submit(7, 0) && submit(8, 0) && !submit(7, 0));
    assert(pending[2]() == 0);
    int held = 0;
    assert(stable::detail::enqueue_launch(Runtime::instance(), "other", launch, 1,
        nullptr, 23, nullptr, held));
    assert(pending.back()() == 23);
    try {
        stable::detail::check_async_failure();
        assert(false);
    } catch (const std::runtime_error& e) {
        assert(std::strstr(e.what(), "23"));
    }
}
