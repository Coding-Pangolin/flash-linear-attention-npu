// SPDX-License-Identifier: BSD-3-Clause
#include "stable/workspace.h"
#include <cassert>
#include <stdexcept>

struct Tensor {
    int* live;
    explicit Tensor(int& count) : live(&count) { ++*live; }
    Tensor(Tensor&& t) noexcept : live(std::exchange(t.live, nullptr)) {}
    ~Tensor() { if (live) --*live; }
};

int main()
{
    using fla_npu_stable::stable::acquire_workspace;
    int live = 0;
    auto allocate = [&](uint64_t) { return Tensor(live); };
    auto pointer = [](Tensor& t) -> void* { return &t; };
    FlaWorkspace a{}, b{};
    auto get = [&](FlaWorkspace& slot, uint64_t n) { return acquire_workspace(slot, n, allocate, pointer); };
    assert(!get(a, 0) && live == 0);
    auto first = get(a, 128);
    assert(first && first == get(a, 128) && first == get(a, 32) && !get(a, 0));
    assert(a.capacity == 128 && a.allocations == 1 && live == 1);
    assert(get(b, 64) != first && live == 2);
    try {
        acquire_workspace(a, 129, allocate, [](Tensor&) -> void* { throw std::runtime_error("lookup"); });
        assert(false);
    } catch (const std::runtime_error&) {}
    assert(get(a, 128) == first && live == 2);
    assert(get(a, 256) != first && a.allocations == 2 && a.capacity == 256 && live == 2);
    a.release(a.owner);
    b.release(b.owner);
    assert(!live);
}
