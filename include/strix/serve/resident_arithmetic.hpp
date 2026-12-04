#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/grouped_decode.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/resident_append_kind.hpp"

#include <optional>
#include <ostream>
#include <string>
#include <string_view>

namespace strix::serve {

// Bound at server construction. The width and membership of a pass are
// scheduling inputs and cannot select a different FAST numerical identity.
struct ResidentArithmeticPolicy {
    static constexpr auto width_trials_control = "STRIX_FAST_WIDTH_TRIALS";

    bool fixed_fast = false;
    bool hip = false;
    bool width_trials = false;

    [[nodiscard]] static constexpr ResidentArithmeticPolicy served(profile::Name tier, bool hip,
                                                                    bool width_trials = false) noexcept {
        return {tier == profile::Name::fast, hip, width_trials};
    }

    [[nodiscard]] static ResidentArithmeticPolicy from_env(profile::Name tier, bool hip) {
        return served(tier, hip, tier == profile::Name::fast &&
            envcfg::flag(width_trials_control, false, EnvFlagMatch::exact));
    }

    [[nodiscard]] constexpr bool cuda_fast() const noexcept { return fixed_fast && !hip; }

    [[nodiscard]] constexpr ResidentAppendKind mixed_kind(ResidentAppendKind width_kind) const noexcept {
        return cuda_fast() && width_kind == ResidentAppendKind::decode ? ResidentAppendKind::verify : width_kind;
    }

    // The mixed pass picks its append kind by row count unless FAST fixes it (CUDA: decode kind above the verify
    // width); the HIP mixed pass always appends with the verify kind. A width-dependent kind makes a prompt that
    // shares a pass with live lanes width-dependent.
    [[nodiscard]] constexpr bool width_dependent_mixed_kind() const noexcept { return !hip && !fixed_fast; }

    [[nodiscard]] bool allow_width_dependent_trial(bool requested, std::string_view setting, std::ostream& out) const {
        if (!requested || !fixed_fast) return requested;
        profile::record_decline({std::string(setting), "on", width_trials ? "on" : "off", profile::DeclineOrigin::backend,
            hip ? "serve HIP FAST" : "serve CUDA FAST", width_trials
                ? "STRIX_FAST_WIDTH_TRIALS=1 overrides fixed FAST admission for qualification"
                : "the width-dependent arithmetic requires TURBO"}, out);
        return width_trials;
    }

    [[nodiscard]] lowprec::GroupedDecodeCapability bind_grouped_decode(lowprec::GroupedDecodeCapability capability,
        std::string_view setting, std::ostream& out) const {
        if (capability.includes_verify) return capability;
        return allow_width_dependent_trial(capability.min_rows != 0U, setting, out)
            ? capability : lowprec::GroupedDecodeCapability{};
    }

    // Keep repeated prompt-profile lookups on the same admitted setting.
    [[nodiscard]] std::optional<profile::Lookup> bind_trial_environment(const profile::Lookup& source,
        const profile::Entry* selected, std::ostream& out) const {
        if (!selected || !selected->lever || selected->value == selected->lever->off || selected->value.empty() ||
            allow_width_dependent_trial(true, selected->lever->name, out))
            return std::nullopt;
        return [source, setting = std::string(selected->lever->env),
                off = std::string(selected->lever->off)](const char* key) {
            return setting == key ? off.c_str() : profile::environment(source, key);
        };
    }
};

}  // namespace strix::serve
