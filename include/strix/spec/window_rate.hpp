#pragma once

#include <cstdint>
#include <span>

namespace strix::spec {

// A k-proposal window emits one guaranteed token plus the expected length
// of the accepted prefix. Each caller keeps its own probability calibration,
// arithmetic precision, and exploration policy.
template <class Score, class Probability>
[[nodiscard]] std::uint32_t best_window_rate(
    std::span<const Score> cost, std::uint32_t first_depth, std::uint32_t last_depth,
    std::uint32_t best_depth, Score best_rate, Probability&& probability) {
    Score expected = Score{1};
    Score survival = Score{1};
    for (std::uint32_t depth = 0; depth <= last_depth; ++depth) {
        if (depth != 0U) {
            survival = survival * probability(depth - 1U);
            expected = expected + survival;
        }
        if (depth < first_depth) continue;
        const Score rate = expected / cost[depth];
        if (rate > best_rate) {
            best_rate = rate;
            best_depth = depth;
        }
    }
    return best_depth;
}

}  // namespace strix::spec
