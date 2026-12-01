#pragma once

#include "strix/env_flags.hpp"
#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

inline constexpr std::uint32_t kPairLaneSpecSlots = kCohortServingSlots;

enum class PairLaneSpec { legacy, plain, speculate };

[[nodiscard]] inline PairLaneSpec pair_lane_spec(const char* setting, const char* value) {
    if (!value || std::string_view(value).empty() || std::string_view(value) == "0")
        return PairLaneSpec::legacy;
    if (std::string_view(value) == "plain") return PairLaneSpec::plain;
    if (std::string_view(value) == "1") return PairLaneSpec::speculate;
    throw std::invalid_argument(std::string(setting) + " expects 0, plain or 1");
}

[[nodiscard]] inline PairLaneSpec pair_lane_spec(const char* setting) {
    return pair_lane_spec(setting, envcfg::text(setting));
}

// The lane-speculation regime default (kLaneSpecRegimeMaxLive, cohort_decode.hpp): unset speculates when the engine
// can draft (legacy otherwise); 0, plain and 1 stay explicit. The cohort decoder keeps rounds wider than the regime plain.
[[nodiscard]] inline PairLaneSpec pair_lane_spec_default(const char* setting, bool drafts_available) {
    const char* value = envcfg::text(setting);
    if (!value || std::string_view(value).empty())
        return drafts_available ? PairLaneSpec::speculate : PairLaneSpec::legacy;
    return pair_lane_spec(setting, value);
}

[[nodiscard]] inline const char* pair_lane_spec_name(PairLaneSpec mode) {
    switch (mode) {
    case PairLaneSpec::legacy: return "legacy";
    case PairLaneSpec::plain: return "plain";
    case PairLaneSpec::speculate: return "on";
    }
    return "legacy";
}

[[nodiscard]] constexpr std::uint32_t pair_round_rows(PairLaneSpec mode, std::uint32_t slots,
                                                       std::uint32_t physical_rows) {
    return mode == PairLaneSpec::legacy ? physical_rows : std::max(physical_rows, slots * 2U);
}

// Diagnostic for the explicit step trace. The prompt key matches a request
// across solo and concurrent runs even when completion order changes.
inline void trace_pair_lane_ids(std::span<const std::uint32_t> prompt, const CohortResult& result) {
    if (!result.error.empty()) return;
    std::uint64_t key = 14695981039346656037ULL;
    for (const auto token : prompt) key = (key ^ token) * 1099511628211ULL;
    std::string line = "pair-lane-ids " + std::to_string(key);
    for (const auto token : result.ids) line += " " + std::to_string(token);
    std::fprintf(stderr, "%s\n", line.c_str());
}

// Cold proposal cap for the explicit spec-on arm. Evaluate positive depths
// with the padded number of physical verify passes, the per-round proposal
// wall, and geometric prefix survival. The shared RowPlanner may buy fewer
// rows once it sees the offers and each lane's observed acceptance.
inline void configure_pair_lane_spec(CohortConfig& config, std::uint32_t slots, std::uint32_t physical_rows,
                                     std::uint32_t draft_batch_lanes, double draft_batch_ms, double draft_depth_ms) {
    const auto budget = pair_round_rows(PairLaneSpec::speculate, slots, physical_rows);
    config.max_draft_by_live.assign(slots, 0U);
    config.round_arms.enabled = false;
    config.verify_first_device_draft = true;
    for (std::uint32_t live = 1; live <= slots; ++live) {
        double best_rate = 0.0, survival = 1.0, emitted = 1.0;
        const auto draft_passes = (live + draft_batch_lanes - 1U) / draft_batch_lanes;
        const auto cap = std::min({config.max_draft, physical_rows - 1U, budget / live - 1U});
        for (std::uint32_t depth = 1; depth <= cap; ++depth) {
            const auto lanes_per_pass = physical_rows / (depth + 1U);
            const auto passes = (live + lanes_per_pass - 1U) / lanes_per_pass;
            const double verify = config.prior.fixed_ms * passes +
                (config.prior.row_ms * (depth + 1U) + config.prior.lane_ms) * live;
            const double draft = draft_passes * (draft_batch_ms + draft_depth_ms * depth);
            emitted += (survival *= config.accept_prior);
            const double rate = emitted * live / (verify + draft);
            if (rate > best_rate) {
                best_rate = rate;
                config.max_draft_by_live[live - 1U] = depth;
            }
        }
    }
}

}  // namespace strix::serve
