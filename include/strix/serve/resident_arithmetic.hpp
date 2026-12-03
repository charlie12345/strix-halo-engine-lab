#pragma once

#include "strix/engine_profile.hpp"
#include "strix/serve/resident_append_kind.hpp"

#include <optional>
#include <ostream>
#include <string>
#include <string_view>

namespace strix::serve {

// Bound at server construction. The width and membership of a pass are
// scheduling inputs and cannot select a different FAST numerical identity.
struct ResidentArithmeticPolicy {
    bool cuda_fast = false;

    [[nodiscard]] static constexpr ResidentArithmeticPolicy served(profile::Name tier, bool hip) noexcept {
        return {!hip && tier == profile::Name::fast};
    }

    [[nodiscard]] constexpr ResidentAppendKind mixed_kind(ResidentAppendKind width_kind) const noexcept {
        return cuda_fast && width_kind == ResidentAppendKind::decode ? ResidentAppendKind::verify : width_kind;
    }

    [[nodiscard]] bool allow_width_dependent_trial(bool requested, std::string_view setting, std::ostream& out) const {
        if (!requested || !cuda_fast) return requested;
        profile::record_decline({std::string(setting), "on", "off", profile::DeclineOrigin::backend,
            "serve CUDA FAST", "the width-dependent arithmetic requires TURBO"}, out);
        return false;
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
