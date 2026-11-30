#pragma once

#include "strix/env_flags.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strix::dist {

inline bool hip_run_ahead_enabled() {
    return envcfg::flag("STRIX_HIP_RUN_AHEAD", false);
}

// Capacity is chosen at setup from the largest admitted step. The progress
// worker owns retired; the launch owner can check space before it publishes a
// producer. Exhaustion is a contract error rather than a mid-step wait.
constexpr bool run_ahead_slot_available(std::uint64_t posted, std::uint64_t retired, std::size_t capacity) noexcept {
    return posted - retired < capacity;
}

// An idle progress worker parks on an epoch. Publication and shutdown both
// advance it, so a wake between the predicate and wait cannot be lost.
class RunAheadWake {
public:
    [[nodiscard]] std::uint64_t snapshot() const noexcept { return epoch_.load(std::memory_order_acquire); }

    // Instantiate wait and notify in the host transport library so HIP
    // translation units use the configured C++ toolchain's atomic-wait ABI.
    void wait(std::uint64_t epoch) const noexcept;
    void signal() noexcept;

private:
    std::atomic<std::uint64_t> epoch_{0};
};

}  // namespace strix::dist
