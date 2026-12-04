#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"

#include <ostream>
#include <string>
#include <string_view>

namespace strix::serve {

// The full-depth speculative round as one served path: every lane drafts K = 7 every round, the cohort verifies
// lanes x 8 rows padded to the wide bucket ladder through one replayed program per bucket, the greedy prefix is
// taken on the device and the successor draft runs in the same chained program. The pieces already exist as
// separate switches; this one switch (exact "1", default OFF) composes them:
//   - the DEFAULT of STRIX_SERVE_WIDE_VERIFY, STRIX_CUDA_FAST_GROUPED_MOE and STRIX_SERVE_SPECULATIVE_REPLAY becomes
//     1 while the round is active (an explicit 0 or 1 of any of them still wins);
//   - the wide round grants the full depth instead of pricing it (no probe, no plain refresh); the startup
//     calibration still runs and prints its per-bucket stage receipts.
// On CUDA the wide verify is admitted only with the resident decode step (grouped MoE, row-split attention, graphs,
// draft) and a fixed tensor head (resident_decoder.hpp bind_wide_verify), so the round also makes these the defaults:
// STRIX_RESIDENT_DECODE_STEP=1 with its W8A8 head off and the model's fixed A16 tensor head (ResidentDecodeStepPlan::
// resolve, `implied`). The serving owner binds the round BEFORE it resolves the step plan.
// The round binds the grouped MoE image at every configured width (ResidentArithmeticPolicy::fixed_round_grouped_regime):
// its wide verify is one grouped pass, so the priced-round crossover (packed at 2-16 lanes) does not apply to it; only an
// explicit STRIX_CUDA_FAST_GROUPED_MOE=0 keeps it off, reason "moe-regime-packed".
// Active only for FAST/TURBO on CUDA. EXACT is never touched (the wide plan is FAST/TURBO by construction).
// HIP declines with a receipt: the priced wide round lost there at C8/C32. The serving owner binds it once at load
// with the backend fact, before any implied switch is read; an unbound process (the command line) is inactive.
// No arithmetic is added: verify rows run the same fixed per-row image as plain decode, so ids do not depend on
// the live width or on the depth.
struct FixedSpecRound {
    static constexpr auto control = "STRIX_SERVE_FIXED_ROUND";
    static constexpr unsigned depth = 7U;
    static constexpr unsigned lane_rows = 1U + depth;

    struct State {
        bool requested = false;
        bool bound = false;
        bool active = false;
        bool hip = false;
        profile::Name tier = profile::Name::standard;
        const char* reason = "unbound";
    };

    // `grouped_regime`: the CUDA FAST MoE regime binds the grouped image at the configured lanes (or it is forced).
    [[nodiscard]] static constexpr State resolve(bool requested, profile::Name tier, bool hip,
                                                 bool grouped_regime = true) noexcept {
        const bool tier_ok = tier == profile::Name::fast || tier == profile::Name::turbo;
        return {requested, true, requested && tier_ok && !hip && grouped_regime, hip, tier,
                !requested ? "unset" : !tier_ok ? "requires-fast-or-turbo" : hip ? "hip-priced-wide-round-slower"
                : !grouped_regime ? "moe-regime-packed" : "none"};
    }

    [[nodiscard]] static bool requested() {
        static const bool on = envcfg::flag(control, false, EnvFlagMatch::exact);
        return on;
    }

    [[nodiscard]] static State& bound_state() noexcept {
        static State state{};
        return state;
    }

    // One receipt line, printed at bind whenever the switch was set (also when declined).
    [[nodiscard]] static std::string receipt(const State& state) {
        std::string out = "strix-fixed-round/v2 state=";
        out += state.active ? "on" : "off";
        out += " reason=";
        out += state.reason;
        out += " backend=";
        out += state.hip ? "hip" : "cuda";
        out += " tier=";
        out += profile::name(state.tier);
        out += " depth=" + std::to_string(depth) + " lane_rows=" + std::to_string(lane_rows);
        out += " implies=";
        out += state.active ? "wide-verify,cuda-fast-grouped-moe,draft-replay,full-depth-grant,"
                                 "resident-decode-step,fixed-a16-head" : "none";
        return out;
    }

    static State bind(bool requested_now, profile::Name tier, bool hip, std::ostream* out, bool grouped_regime = true) {
        auto& state = bound_state();
        state = resolve(requested_now, tier, hip, grouped_regime);
        if (out && state.requested) *out << receipt(state) << '\n';
        return state;
    }

    static State bind(profile::Name tier, bool hip, std::ostream* out, bool grouped_regime = true) {
        return bind(requested(), tier, hip, out, grouped_regime);
    }

    [[nodiscard]] static bool active() noexcept { return bound_state().active; }

    // The implied default of a composed switch for a process of this tier.
    [[nodiscard]] static bool implied(profile::Name tier) noexcept {
        const auto& state = bound_state();
        return state.active && state.tier == tier;
    }
};

// A composed boolean switch (exact "0"/"1"): an explicit value wins, unset follows the implied default.
// Both raw readings are cached once, so the answer can follow a later bind without re-reading the environment.
class ImpliedSwitch {
public:
    explicit ImpliedSwitch(const char* name)
        : when_default_off_(envcfg::flag(name, false, EnvFlagMatch::exact)),
          when_default_on_(envcfg::parse_flag(envcfg::lookup_unrecorded(name), true, EnvFlagMatch::exact)) {}

    [[nodiscard]] bool value(bool implied) const noexcept { return implied ? when_default_on_ : when_default_off_; }

private:
    bool when_default_off_;
    bool when_default_on_;
};

} // namespace strix::serve
