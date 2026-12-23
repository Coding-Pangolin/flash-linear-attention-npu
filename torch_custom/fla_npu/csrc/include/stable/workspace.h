// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <stdint.h>

// A session lends this slot exclusively between begin and finish. Keep the
// owning Tensor and its destructor in the launcher, outside the host C ABI.
typedef struct {
    void* owner;
    void* data;
    void (*release)(void*);
    uint64_t capacity;
    uint64_t allocations;
} FlaWorkspace;

#ifdef __cplusplus
#include <memory>
#include <utility>

namespace fla_npu_stable::stable {
template<class Allocate, class Data>
void* acquire_workspace(FlaWorkspace& slot, uint64_t bytes, Allocate allocate, Data data)
{
    if (!bytes) return nullptr;
    if (bytes > slot.capacity) {
        // Commit only after both allocation and pointer lookup succeed.
        using Tensor = decltype(allocate(bytes));
        auto next = std::make_unique<Tensor>(allocate(bytes));
        void* ptr = data(*next);
        if (slot.owner) slot.release(slot.owner);
        slot = {next.release(), ptr, [](void* owner) { delete static_cast<Tensor*>(owner); },
                bytes, slot.allocations + 1};
    }
    return slot.data;
}
} // namespace fla_npu_stable::stable
#endif
