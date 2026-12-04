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
// Binding (rf_spec2): an engine opts in with CohortConfig::speculation_floor
// (Inkling binds it in FAST/TURBO, the other engines keep their price).
// STRIX_SERVE_SPEC_FLOOR=1 forces it on for any engine, 0 forces it off.
//
// The floor is not blind (rf_spec2):
//   - a probe never floors: the plain arm of a depth policy is measured first,
//     so a cheaper deeper depth can still win against it;
//   - a round without a quote (queue, prefill turn, unsampled width, long
//     context) drafts at the floor depth instead of staying plain;
//   - SpeculationFloorGuard keeps a live, per-width ms/token of plain and of
//     floored rounds; a width whose floored rounds keep losing suspends the
//     floor (bounded backoff) and re-probes; a plain probe is due every
//     kPlainProbeRounds floored rounds, so the exit follows the traffic;
//   - wide rounds are never floored: their measured wide decision stands.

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

// The engine binding is the default; STRIX_SERVE_SPEC_FLOOR=1/0 overrides it either way. EXACT never floors.
[[nodiscard]] inline bool speculation_floor_enabled(bool engine_binds, bool exact_schedule) {
    const bool on = envcfg::flag("STRIX_SERVE_SPEC_FLOOR", engine_binds, EnvFlagMatch::exact);
    return on && !exact_schedule;
}

// A depth policy's choice is floored only when it is a decision, never a probe: the probe of the plain arm (or its
// periodic re-probe) runs as asked, otherwise arm 0 stays unmeasured and the floor pins depth 1 for ever.
[[nodiscard]] constexpr bool floors_depth_choice(std::uint32_t depth, bool probe, std::uint32_t floor) noexcept {
    return floor != 0U && depth == 0U && !probe;
}

// Live exit of the floor for one cohort width (the key is the live width; the ids never depend on it: in the tiers
// that bind the floor the verify arithmetic is the same for a plain and a drafted row, so this is scheduling only).
// Samples are clean decode rounds (no prompt rows, riders, captures); the unit is wall ms per committed token, i.e.
// the served tok/s of the width with and without the floor.
class SpeculationFloorGuard {
public:
    enum class Decision : std::uint8_t { floor, plain_probe, suspended };

    static constexpr std::uint32_t kMinPlainSamples = 2U;     // plain rounds before the first floored decision
    static constexpr std::uint32_t kMinFloorSamples = 8U;     // floored rounds before a loss can be declared
    static constexpr std::uint32_t kPlainProbeRounds = 64U;   // one plain probe per this many floored rounds
    static constexpr std::uint32_t kSuspendRounds = 64U;      // first suspension; doubles per consecutive loss
    static constexpr std::uint32_t kMaxSuspendRounds = 1024U; // bounded backoff: a suspended width always re-probes
    static constexpr double kLossMargin = 1.05;               // floored ms/token above plain by more than 5 % loses

    // Called once for a round whose price chose plain while the floor could draft.
    [[nodiscard]] Decision decide() noexcept {
        if (suspended_left_ != 0U) {
            --suspended_left_;
            ++suspended_rounds_;
            return Decision::suspended;
        }
        if (plain_.samples < kMinPlainSamples || floored_since_plain_ >= kPlainProbeRounds) {
            ++probe_rounds_;
            return Decision::plain_probe;
        }
        ++floored_rounds_;
        ++floored_since_plain_;
        return Decision::floor;
    }

    void observe_plain(double ms, double tokens) noexcept {
        if (plain_.add(ms, tokens)) floored_since_plain_ = 0U;
    }

    // Returns true when this sample suspended the floor.
    bool observe_floor(double ms, double tokens) noexcept {
        if (!floor_.add(ms, tokens) || floor_.samples < kMinFloorSamples || plain_.samples < kMinPlainSamples)
            return false;
        if (floor_.ms_per_token <= plain_.ms_per_token * kLossMargin) {
            strikes_ = 0U;
            return false;
        }
        suspended_left_ = std::min(kMaxSuspendRounds, kSuspendRounds << std::min(strikes_, 4U));
        strikes_ = std::min(strikes_ + 1U, 31U);
        ++suspensions_;
        floor_ = {};  // the re-probe after the suspension measures the floor afresh
        return true;
    }

    [[nodiscard]] double plain_ms_per_token() const noexcept { return plain_.ms_per_token; }
    [[nodiscard]] double floor_ms_per_token() const noexcept { return floor_.ms_per_token; }
    [[nodiscard]] std::uint32_t plain_samples() const noexcept { return plain_.samples; }
    [[nodiscard]] std::uint32_t floor_samples() const noexcept { return floor_.samples; }
    [[nodiscard]] bool suspended() const noexcept { return suspended_left_ != 0U; }
    [[nodiscard]] std::uint64_t floored_rounds() const noexcept { return floored_rounds_; }
    [[nodiscard]] std::uint64_t probe_rounds() const noexcept { return probe_rounds_; }
    [[nodiscard]] std::uint64_t suspended_rounds() const noexcept { return suspended_rounds_; }
    [[nodiscard]] std::uint64_t suspensions() const noexcept { return suspensions_; }

private:
    struct Rate {
        double ms_per_token = 0.0;
        std::uint32_t samples = 0U;
        bool add(double ms, double tokens) noexcept {
            if (!(ms > 0.0) || !(tokens > 0.0) || !(ms < 1.0e9)) return false;
            const double rate = ms / tokens;
            ms_per_token = samples == 0U ? rate : ms_per_token + 0.25 * (rate - ms_per_token);
            ++samples;
            return true;
        }
    };
    Rate plain_, floor_;
    std::uint32_t floored_since_plain_ = 0U, suspended_left_ = 0U, strikes_ = 0U;
    std::uint64_t floored_rounds_ = 0U, probe_rounds_ = 0U, suspended_rounds_ = 0U, suspensions_ = 0U;
};

[[nodiscard]] constexpr const char* floor_decision_reason(SpeculationFloorGuard::Decision decision) noexcept {
    switch (decision) {
        case SpeculationFloorGuard::Decision::floor: return "spec-floor";
        case SpeculationFloorGuard::Decision::plain_probe: return "floor-plain-probe";
        case SpeculationFloorGuard::Decision::suspended: return "floor-suspended";
    }
    return "spec-floor";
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
