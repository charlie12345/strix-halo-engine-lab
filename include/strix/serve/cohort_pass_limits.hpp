#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/exec/descriptor.hpp"

#include <algorithm>

namespace strix::serve {

// Only native routes whose arithmetic is width invariant bind this setting.
[[nodiscard]] bool wide_cohort_rows_enabled();

// An explicitly selected native-pass route owns its geometry. Other routes
// use the common switch, including the legacy split comparison arm.
[[nodiscard]] inline bool wide_cohort_rows_enabled(bool native_pass_selected) {
    return native_pass_selected || wide_cohort_rows_enabled();
}

// Candidate for wide packed serving. The slot reservation is independent of
// the rows executed by one pass.
struct LiveCohortTiles {
    static constexpr unsigned max_rows = 64U;
    static constexpr auto control = "STRIX_SERVE_HIP_LIVE_ROWS";

    bool enabled = false;

    [[nodiscard]] static constexpr LiveCohortTiles resolve(profile::Name tier, bool hip, bool wide,
                                                           unsigned capacity, bool requested) noexcept {
        return {requested && hip && wide && capacity > 1U && capacity <= max_rows &&
                (tier == profile::Name::fast || tier == profile::Name::turbo)};
    }

    [[nodiscard]] static LiveCohortTiles from_env(profile::Name tier, bool hip, bool wide, unsigned capacity) {
        return resolve(tier, hip, wide, capacity, envcfg::flag(control, false, EnvFlagMatch::exact));
    }

    [[nodiscard]] static constexpr unsigned ceiling(unsigned rows) noexcept {
        return rows <= 16U ? 16U : rows <= 32U ? 32U : max_rows;
    }

    [[nodiscard]] constexpr unsigned program_rows(unsigned live, unsigned capacity, unsigned incumbent,
                                                  bool classes) const noexcept {
        if (!enabled || incumbent == 0U || live <= 1U || live > max_rows) return incumbent;
        const auto tile = ceiling(live);
        if (classes) return tile <= capacity ? tile : live;
        return std::min(tile, incumbent);
    }

    // At most a tile covering an anchor and one extra row per live lane on
    // average. The round planner can distribute the extra rows unevenly.
    [[nodiscard]] constexpr unsigned verify_rows(unsigned live, unsigned offered) const noexcept {
        if (!enabled || live <= 1U || live > max_rows) return offered;
        return std::min(offered, ceiling(live * 2U));
    }

    [[nodiscard]] constexpr bool eager_lane_rows(unsigned rows) const noexcept {
        return rows <= exec::kStepMaskRows || (enabled && rows <= max_rows);
    }
};

[[nodiscard]] constexpr unsigned cohort_window_rows(unsigned slots, unsigned rows_per_slot, unsigned capacity) noexcept {
    const auto limit = std::min(capacity, exec::kCohortTableMaxRows);
    return rows_per_slot != 0U && slots > limit / rows_per_slot ? limit : slots * rows_per_slot;
}

}  // namespace strix::serve
