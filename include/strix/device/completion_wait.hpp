#pragma once

#include <chrono>

namespace strix::device {

// Query and block on the same recorded completion. Only a pending status can
// retry. Zero budget takes the incumbent wait without reading the clock.
template <class Clock = std::chrono::steady_clock, class Status, class Query, class Block>
[[nodiscard]] Status wait_for_completion(std::chrono::microseconds budget, Status pending, Query query, Block block) {
    if (budget > std::chrono::microseconds::zero()) {
        const auto deadline = Clock::now() + budget;
        do {
            const auto status = query();
            if (status != pending) return status;
        } while (Clock::now() < deadline);
    }
    return block();
}

}  // namespace strix::device
