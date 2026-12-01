#pragma once

// Resolved policy of the multi-request decode programs (strix/device/width_graphs.hpp, strix/exec/step_lanes.hpp).
// EXACT schedule change: a program replays the eager lane stages with the same bits per lane, so it is on by
// default wherever an engine binds it; the switches only choose the schedule.
//   STRIX_COHORT_GRAPHS=0            every multi-request step runs eagerly (the incumbent launch sequence)
//   STRIX_COHORT_WIDTHS=exact        one program per request count (default; no padded rows)
//   STRIX_COHORT_WIDTHS=classes      padded width classes, up to 512 for table-backed decode
//   STRIX_COHORT_GRAPH_OUTPUT=1      capture the output of unpadded programs where the binding supports it

#include "strix/env_flags.hpp"
#include "strix/exec/step_lanes.hpp"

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

[[nodiscard]] inline std::uint32_t resolve_cuda_cohort_row_limit() {
    return envcfg::number<std::uint32_t>("STRIX_CUDA_COHORT_ROWS", kCohortTableMaxRows, 1U, kCohortTableMaxRows);
}

struct CohortProgramPolicy {
    bool enabled = true;
    CohortWidths widths = CohortWidths::exact;
    bool capture_output = false;

    [[nodiscard]] std::uint32_t width(std::uint32_t lanes, std::uint32_t capacity) const noexcept {
        return enabled ? cohort_program_width(lanes, capacity, widths) : 0U;
    }

    [[nodiscard]] std::uint32_t decode_width(std::uint32_t lanes, std::uint32_t capacity) const noexcept {
        if (!enabled) return 0U;
        if (lanes <= kStepMaxRows || capacity <= kStepMaxRows) return width(lanes, capacity);
        return cohort_table_width(lanes, capacity, widths);
    }
};

[[nodiscard]] inline std::string_view cohort_widths_name(CohortWidths widths) noexcept {
    return widths == CohortWidths::exact ? "exact" : "classes";
}

// Read once by the owner at construction (server-level setting; a change needs a restart).
[[nodiscard]] inline CohortProgramPolicy resolve_cohort_programs() {
    CohortProgramPolicy policy;
    policy.enabled = envcfg::flag("STRIX_COHORT_GRAPHS", true);
    policy.widths = envcfg::choice("STRIX_COHORT_WIDTHS", {"exact", "classes"}, 0) == 1 ? CohortWidths::classes
                                                                                       : CohortWidths::exact;
    policy.capture_output = envcfg::flag("STRIX_COHORT_GRAPH_OUTPUT", false);
    return policy;
}

}  // namespace strix::exec
