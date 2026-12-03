#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/exec/descriptor.hpp"

#include <algorithm>

namespace strix::serve {

// Only native routes whose arithmetic is width invariant bind this setting.
[[nodiscard]] bool wide_cohort_rows_enabled();
// An opt-in width can replace a default while retaining an explicit width or a route's fixed geometry. The engine names
// its own opt-in `setting` (default off): STRIX_SERVE_WIDE_ROWS is default-on for the engines that bound it, and one
// switch never carries two defaults.
[[nodiscard]] unsigned bind_wide_cohort_rows(const char* setting, unsigned rows, unsigned wide_rows, bool explicit_rows,
                                              const char* unavailable = nullptr);

// Candidate for wide packed serving. The slot reservation is independent of
// the rows executed by one pass.
struct LiveCohortTiles {
    static constexpr unsigned max_rows = 64U;
    static constexpr auto control = "STRIX_SERVE_HIP_LIVE_ROWS";

    bool enabled = false;
    bool chained_spec_round = false;

    [[nodiscard]] static constexpr LiveCohortTiles resolve(profile::Name tier, bool hip, bool wide,
                                                           unsigned capacity, bool requested,
                                                           bool chained_spec = false) noexcept {
        const bool admitted = requested && hip && wide && capacity > 1U && capacity <= max_rows &&
                              (tier == profile::Name::fast || tier == profile::Name::turbo);
        return {admitted, admitted && chained_spec};
    }

    [[nodiscard]] static LiveCohortTiles from_env(profile::Name tier, bool hip, bool wide, unsigned capacity) {
        return resolve(tier, hip, wide, capacity, envcfg::flag(control, false, EnvFlagMatch::exact),
                       envcfg::flag("STRIX_SERVE_CHAINED_SPEC_ROUND", false, EnvFlagMatch::exact));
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

    // A chained round buys within a single physical pass. Leave space for
    // four drafts per lane on average before rounding to a tile.
    [[nodiscard]] constexpr unsigned verify_rows(unsigned live, unsigned offered,
                                                bool can_chain = false) const noexcept {
        if (!enabled || live <= 1U || live > max_rows) return offered;
        return std::min(offered, ceiling(live * (chained_spec_round && can_chain ? 5U : 2U)));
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
