#pragma once

// Served speculation floor (FAST/TURBO). One rule for every drafter source
// (named file or discovered), every backend and every cohort width:
//
//   a round that may draft (drafter bound, verify room, no prompt hold) never
//   falls back to plain because of a price. A price may still choose a deeper
//   depth; when it says "plain" the round drafts at the floor depth instead.
//
// Why: in FAST/TURBO the target verify uses the same bound arithmetic for a
// plain row and a drafted row, so the emitted ids do not depend on the depth,
// on the width or on the price (scheduling only). The prices the scheduler
// holds are startup samples on synthetic prompts (acceptance near zero) and
// live wall clocks, which repeatedly bought plain at every width above one.
// A fixed small depth per lane is what a fixed-K server does at every width;
// the per-width cap stays the model's static by-live table.
//
// EXACT keeps its own schedule (exact policy, batch invariance), structural
// refusals keep plain: no drafter, no verify room, prompt admission holds,
// co-forward without windows, startup trials, explicit fixed plans.
//
// STRIX_SERVE_SPEC_FLOOR: 1 (default) = floor on in FAST/TURBO; 0 = the price
// may choose plain again (previous behaviour).

#include "strix/env_flags.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace strix::serve {

inline constexpr std::uint32_t kSpeculationFloorDepth = 1U;

struct SpeculationFloorInputs {
    bool enabled = true;          // STRIX_SERVE_SPEC_FLOOR
    bool exact_schedule = false;  // EXACT tier: never floored
    bool startup_trial = false;   // a pricing trial forces its own depth
    std::uint32_t width = 0U;     // decoding lanes of the round
    std::uint32_t cap = 0U;       // structural draft cap after every non-price limit (0 = refused)
};

// Depth the round drafts at when its price chose plain (0 = no floor).
// Source independent by construction: the drafter source is not an input.
[[nodiscard]] constexpr std::uint32_t speculation_floor(const SpeculationFloorInputs& in) noexcept {
    if (!in.enabled || in.exact_schedule || in.startup_trial || in.width < 2U || in.cap == 0U) return 0U;
    return std::min(kSpeculationFloorDepth, in.cap);
}

// Lanes of a verified round whose commit keeps a strict prefix of the window
// (0 < keep < rows): the commits that restore and replay an untaped window.
template <class Keep, class Groups>
[[nodiscard]] std::uint32_t partial_commit_lanes(const Keep& keep, const Groups& groups) noexcept {
    std::uint32_t lanes = 0U;
    const auto n = std::min(std::size(keep), std::size(groups));
    for (std::size_t k = 0U; k < n; ++k) {
        const auto kept = static_cast<std::uint32_t>(keep[k]);
        lanes += kept != 0U && kept < static_cast<std::uint32_t>(groups[k].rows) ? 1U : 0U;
    }
    return lanes;
}

[[nodiscard]] inline bool speculation_floor_enabled() {
    return envcfg::flag("STRIX_SERVE_SPEC_FLOOR", true, EnvFlagMatch::exact);
}

// FAST/TURBO fixed cohort plan (an empty qualified-schedule table: one target
// row per lane at every width above one). Opt-in rollback only; default off.
[[nodiscard]] inline bool fixed_cohort_plan_requested() {
    return envcfg::flag("STRIX_SERVE_FIXED_COHORT_PLAN", false, EnvFlagMatch::exact);
}

// Startup round prices: every arm (plain and each draft depth) keeps its best
// warm round, so both sides of the plain/draft comparison use one statistic.
[[nodiscard]] constexpr bool keeps_round_price(double sample_ms, double kept_ms) noexcept {
    return sample_ms < kept_ms;
}

}  // namespace strix::serve
