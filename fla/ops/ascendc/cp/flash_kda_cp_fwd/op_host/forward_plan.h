// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "../op_kernel/forward_policy.h"
#include "../../../common/kcp_shmem/forward_window.h"

namespace KcpShmem {
// Low 37 bits retain the public exchange ABI (bit 7 carries kWireFlagSwitchReset).
// Log windows can additionally carry the agreed algorithm, wire width, relay, half-wave and version.
constexpr int64_t kWireFlagSwitchReset = 1LL << 7;
constexpr uint32_t kMaxForwardWorkers = 64U;
enum class Protocol : uint32_t { Legacy, Basic, Fast, Stream, Hier, HierWave, Normal, Range, TwoWave };
struct WirePlan {
    int64_t value;
    // Bits 50..62 encode MiB minus one. Zero selects automatic sizing.
    constexpr uint32_t cacheMb() const
    {
        const auto code = static_cast<uint32_t>(value >> 50);
        return code ? code + 1 : 0;
    }
    constexpr Protocol algorithm() const { return static_cast<Protocol>((value >> 37) & 15); }
    constexpr uint32_t workers() const { return agreed() ? (((value >> 41) & 63) + 1U) : 0U; }
    constexpr bool relay() const { return value & (1LL << 47); }
    constexpr bool half() const { return value & (1LL << 48); }
    constexpr bool agreed() const { return value & (1LL << 49); }
    constexpr uint32_t mode() const { return static_cast<uint32_t>(value & 0x7FLL); }
    constexpr bool switchReset() const { return (value & kWireFlagSwitchReset) != 0; }
    constexpr uint32_t width() const { return (value >> 8) & 255; }
    constexpr bool mr() const { return value & (1LL << 16); }
    constexpr bool radix4() const { return value & (1LL << 17); }
    constexpr bool twoWave() const { return value & (1LL << 18); }
    constexpr bool explicitConfig() const { return value & (1LL << 19); }
    constexpr uint32_t batch() const { return (value >> 20) & 255; }
    constexpr uint32_t span() const { return (value >> 28) & 255; }
    constexpr bool bridge() const { return value & (1LL << 36); }
    constexpr bool valid() const
    {
        if (value < 0 || (mode() != kExchangeNone && !IsLogSlotExchangeMode(mode()))) return false;
        if (switchReset() && mode() == kExchangeNone) return false;
        if (cacheMb() && cacheMb() < 64) return false;
        if ((value >> 37) & 0x1FFF) {
            if (!agreed() || !IsLogSlotExchangeMode(mode()) || !explicitConfig() ||
                !workers() || workers() > kMaxForwardWorkers ||
                algorithm() == Protocol::Legacy || algorithm() > Protocol::TwoWave ||
                mr() != (algorithm() >= Protocol::Normal) || twoWave() != (algorithm() == Protocol::TwoWave) ||
                (half() && algorithm() != Protocol::Stream) ||
                (relay() && algorithm() != Protocol::Fast && algorithm() != Protocol::Stream)) return false;
        }
        if (mode() != kExchangeHierarchicalScan) {
            return !width() && !mr() && !radix4() && !twoWave() && !batch() && !span() && !bridge() &&
                (!explicitConfig() || mode() == kExchangeScan || (agreed() && mode() == kExchangeIntraDirectRelay));
        }
        return (mr() || (!radix4() && !twoWave())) &&
            ((!batch() && !span() && !bridge()) || (mr() && explicitConfig() && batch() <= 128));
    }
};
} // namespace KcpShmem
