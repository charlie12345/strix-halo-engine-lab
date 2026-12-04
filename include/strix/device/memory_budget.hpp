#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>

#include "strix/env_flags.hpp"

namespace strix::device {

// One switch for lazy resident KV and every budget change that serves it (host-clamped free memory, pretile
// headroom, INT8 capacity policy, slot-0 admission, round-draft headroom). Default OFF: the eager incumbent
// reads exactly the budgets it read before.
inline constexpr char kServeKvLazy[] = "STRIX_SERVE_KV_LAZY";

[[nodiscard]] inline bool served_kv_lazy() { return envcfg::flag(kServeKvLazy, false); }

struct MemoryBudgetSnapshot {
    std::size_t free = 0U;  // available for planning, before the serving headroom
    std::size_t total = 0U;
    std::size_t device_free = 0U;
    std::optional<std::size_t> host_available;
};

// The native usage (total - free) remains unchanged after constraining the
// budget to host RAM. This keeps explicit device-byte caps from charging
// unrelated host memory as resident device allocations.
[[nodiscard]] inline MemoryBudgetSnapshot memory_budget_snapshot(
    std::size_t device_free, std::size_t device_total, std::optional<std::size_t> host_available = {}) {
    device_free = std::min(device_free, device_total);
    const auto free = std::min(device_free, host_available.value_or(device_free));
    return {free, device_total - (device_free - free), device_free, host_available};
}

}  // namespace strix::device
