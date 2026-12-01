#pragma once

// Resolved policy of the multi-request decode programs (strix/device/width_graphs.hpp, strix/exec/step_lanes.hpp).
// EXACT schedule change: a program replays the eager lane stages with the same bits per lane, so it is on by
// default wherever an engine binds it; the switches only choose the schedule.
//   STRIX_COHORT_GRAPHS=0            every multi-request step runs eagerly (the incumbent launch sequence)
//   STRIX_COHORT_WIDTHS=exact        one program per request count
//   STRIX_COHORT_WIDTHS=classes      replay padded classes where they fit
//   STRIX_COHORT_GRAPH_OUTPUT=1      capture the output of unpadded programs where the binding supports it

#include "strix/env_flags.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/serve/forward_graphs.hpp"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace strix::exec {

struct CohortDecodeCapacity {
    std::uint32_t rows;
    std::uint32_t slots;
};

// A physical service limit may split an explicitly reserved cohort without
// changing its session capacity. Implicit reservations only offer one pass.
[[nodiscard]] constexpr CohortDecodeCapacity cohort_decode_capacity(
    std::uint32_t offered, std::uint32_t physical_limit, bool split_reservation) noexcept {
    const auto slots = std::min(offered, kCohortTableMaxRows);
    const auto rows = std::min(slots, physical_limit);
    return {rows, split_reservation ? slots : rows};
}

[[nodiscard]] inline std::uint32_t cuda_cohort_row_override() {
    return envcfg::number<std::uint32_t>("STRIX_CUDA_COHORT_ROWS", 0U, 1U, kCohortTableMaxRows);
}

// Physical rows of one CUDA cohort decode forward without the override. Packed rows keep their one-row bits at any
// width, so the whole admitted cohort runs as ONE forward (a 64-lane cohort split into two 32-row passes re-reads every
// weight and replays two graphs: RTX PRO Inkling C64 decode step 153-161 -> 107-109 ms, ids equal). A non-packed
// decode keeps the step width.
[[nodiscard]] constexpr std::uint32_t cuda_cohort_default_rows(bool packed_decode) noexcept {
    return packed_decode ? kCohortTableMaxRows : kStepMaskRows;
}

struct CohortProgramPolicy {
    bool enabled = true;
    CohortWidths widths = CohortWidths::exact;
    bool capture_output = false;

    // HIP also offers automatic cohort replay when explicit step replay is off.
    [[nodiscard]] bool capture_enabled(bool step_replay, bool auto_hip_replay) const {
        return enabled && (step_replay || (auto_hip_replay && serve::forward_graphs_enabled()));
    }

    [[nodiscard]] std::uint32_t width(std::uint32_t lanes, std::uint32_t capacity) const noexcept {
        return decode_width(lanes, std::min(capacity, kStepMaskRows));
    }

    [[nodiscard]] std::uint32_t decode_width(std::uint32_t lanes, std::uint32_t capacity) const noexcept {
        if (!enabled) return 0U;
        if (widths == CohortWidths::classes) {
            if (const auto padded = serve::forward_graph_width(lanes, capacity, true); padded != 0U) return padded;
        }
        // A non-class capacity can still replay an unpadded cohort at its live width.
        return serve::forward_graph_width(lanes, capacity, false);
    }
};

[[nodiscard]] inline std::string_view cohort_widths_name(CohortWidths widths) noexcept {
    return widths == CohortWidths::exact ? "exact" : "classes";
}

// Read once by the owner at construction (server-level setting; a change needs a restart).
[[nodiscard]] inline CohortProgramPolicy resolve_cohort_programs(bool padding_admitted = false) {
    CohortProgramPolicy policy;
    policy.enabled = envcfg::flag("STRIX_COHORT_GRAPHS", true);
    policy.capture_output = envcfg::flag("STRIX_COHORT_GRAPH_OUTPUT", false);
    const int default_widths = padding_admitted && !policy.capture_output && serve::forward_graphs_enabled() ? 1 : 0;
    policy.widths = envcfg::choice("STRIX_COHORT_WIDTHS", {"exact", "classes"}, default_widths) == 1
        ? CohortWidths::classes : CohortWidths::exact;
    return policy;
}

}  // namespace strix::exec
