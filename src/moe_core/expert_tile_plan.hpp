#pragma once

#include "strix/moe_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::moe_core::expert_tiles {

inline std::uint64_t checked_add(
    std::uint64_t left,
    std::uint64_t right) {
    if (right >
        std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::overflow_error(
            "MoE route addition overflow");
    }
    return left + right;
}

inline std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right) {
    if (left != 0 &&
        right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::overflow_error("MoE route byte calculation overflow");
    }
    return left * right;
}

inline std::uint32_t largest_supported_chunk(std::uint64_t remaining) {
    if (remaining >= 8) return 8;
    if (remaining >= 4) return 4;
    if (remaining >= 2) return 2;
    if (remaining >= 1) return 1;
    return 0;
}

inline void validate_tile_capacities(std::span<const std::uint32_t> capacities) {
    if (capacities.empty() || capacities.front() == 0 ||
        std::adjacent_find(capacities.begin(), capacities.end(),
                           std::greater_equal<>{}) != capacities.end()) {
        throw std::invalid_argument(
            "MoE padded tile heights must be positive and strictly increasing");
    }
}

template <typename ExpertBytes>
MoeExpertExecutionPlan plan_tiles_from_offsets(
    std::span<const std::uint64_t> offsets,
    std::span<const std::uint32_t> capacities, ExpertBytes expert_bytes) {
    MoeExpertExecutionPlan plan;
    plan.assignments = offsets.back();
    plan.direct_weight_traversals = plan.assignments;

    for (std::size_t expert = 0; expert + 1 < offsets.size(); ++expert) {
        auto offset = offsets[expert];
        auto remaining = offsets[expert + 1] - offset;
        const auto bytes = expert_bytes(expert);
        plan.direct_weight_bytes = checked_add(
            plan.direct_weight_bytes, checked_mul(remaining, bytes));

        while (remaining != 0) {
            const auto tile_rows = capacities.empty()
                ? largest_supported_chunk(remaining)
                : *std::lower_bound(capacities.begin(), capacities.end(),
                    std::min<std::uint64_t>(remaining, capacities.back()));
            const auto rows = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(remaining, tile_rows));
            plan.batches.push_back({static_cast<std::uint32_t>(expert), offset, rows, tile_rows});
            plan.grouped_weight_bytes = checked_add(plan.grouped_weight_bytes, bytes);
            offset += rows;
            remaining -= rows;
        }
    }

    plan.expert_batches = static_cast<std::uint64_t>(plan.batches.size());
    plan.grouped_weight_traversals = plan.expert_batches;
    plan.grouped_weight_bytes_saved = plan.direct_weight_bytes - plan.grouped_weight_bytes;
    return plan;
}

}  // namespace strix::moe_core::expert_tiles
