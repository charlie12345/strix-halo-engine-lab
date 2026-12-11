#pragma once
// A model family's launch-time answer for the shared engine multipliers it has no binding for.
//
// The four opt-in multipliers are process switches that every engine sees:
//   STRIX_PAGED_KV_MODE (+ sink / recent pages)   strix/paged_levers.hpp
//   STRIX_ROT_LUT_PACK                            strix/weight/rot_lut_family.hpp
//   STRIX_BLOCK_DRAFT_BURST                       strix/spec/draft/draft_multipliers.hpp
//   STRIX_PAGED_TRIGRAM_LOOKUP                    strix/paged_levers.hpp
// A family that binds one of them resolves it through that owner. A family that does not must still answer a set
// switch, or the run reports nothing and computes the incumbent path under a setting that asked for another one. This
// header is that answer, one rule for every family and for its command line and its server alike:
//   - a switch that would change what the run computes (the KV store, the weights) is refused by name
//     (std::invalid_argument): a bound STRIX_PAGED_KV_MODE on a route with no paged reader, a STRIX_ROT_LUT_PACK
//     that names a pack on a family with no rot-lut family binding;
//   - a STRIX_ROT_LUT_PACK that names no pack is never a refusal: the explicit opt-out (`0` / `off` / `false` /
//     `no` / `none`, any case) is the incumbent path and resolves to nothing, and `auto` (look for a pack beside the
//     checkpoint) is one strix-decline/v1 record under FAST / TURBO and nothing on a tier, or in a baseline run,
//     where discovery does not look;
//   - a switch that only changes how drafts are proposed (the target verifies every row) is recorded as a
//     strix-decline/v1 record and the incumbent drafter runs: STRIX_BLOCK_DRAFT_BURST, STRIX_PAGED_TRIGRAM_LOOKUP.
// Malformed values are rejected with the variable's name by the owners' own parsers. With every switch unset the
// resolution is empty and nothing is read, written or recorded.
//
// What a family supplies: its receipt name, the route name, and which of the multipliers it binds elsewhere (those
// are left to their owner here). Home: shared (host, backend-neutral; no engine, checkpoint or device type).
#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/paged_levers.hpp"
#include "strix/profile/decline.hpp"
#include "strix/spec/draft/draft_multipliers.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <cstddef>
#include <functional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::family_unbound {

using Lookup = std::function<const char*(const char*)>;

struct Route {
    std::string_view family;  // receipt name of the engine
    const char* route = "";   // receipt name of the launch route, e.g. "pair rank decode"
    // The multipliers this family resolves through their owners (left alone here).
    bool paged_kv = false;      // paged_levers::require_family_kv at the family's own site
    bool rot_lut_pack = false;  // weight::rot_lut::family::bind_pack, or the family's own pack binding of that switch
    bool burst_gear = false;    // spec::multipliers::DraftMultipliers (or the family's thin adapter)
    bool paged_lookup = false;  // the same owner, or the family's own binding of the paged lookup stream
    // The switch this family's rot-lut matrices come from instead of STRIX_ROT_LUT_PACK (nullptr: none).
    const char* rot_lut_owner = nullptr;
};

struct Resolution {
    std::vector<profile::Decline> declines;  // set draft switches this route does not run
    [[nodiscard]] bool empty() const noexcept { return declines.empty(); }
};

namespace detail {
[[nodiscard]] inline bool is_set(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
// The STRIX_ROT_LUT_PACK values that name no pack: the off spellings (0, off, false, no, none; any case) and `auto`.
// Local on purpose: the rule holds with and without the owner's own spellings of the switch in the tree.
enum class RotLutWord { pack, off, automatic };
[[nodiscard]] constexpr RotLutWord rot_lut_word(std::string_view value) noexcept {
    const auto same = [value](std::string_view word) {
        if (value.size() != word.size()) return false;
        for (std::size_t i = 0; i < word.size(); ++i) {
            const char c = value[i];
            if ((c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c) != word[i]) return false;
        }
        return true;
    };
    if (same("0") || same("off") || same("false") || same("no") || same("none")) return RotLutWord::off;
    return value == "auto" ? RotLutWord::automatic : RotLutWord::pack;
}
[[nodiscard]] constexpr bool is_rot_lut_off_or_auto(std::string_view value) noexcept {
    return rot_lut_word(value) != RotLutWord::pack;
}
}  // namespace detail

// Pure: the refusal (thrown) or the decline records of the set switches `route` does not bind.
[[nodiscard]] inline Resolution resolve(const Route& route, const Lookup& env, profile::Name tier, bool baseline) {
    Resolution out;
    if (!route.paged_kv)
        static_cast<void>(paged_levers::require_family_kv(
            paged_levers::kv_policy_from(env(paged_levers::kModeEnv), env(paged_levers::kSinkEnv),
                env(paged_levers::kRecentEnv)),
            tier, baseline, paged_levers::FamilyRoute{route.route, false}));
    const std::string regime = "family=" + std::string(route.family) + " route=" + route.route;
    if (!route.rot_lut_pack) {
        const char* pack = env(weight::rot_lut::family::kPackEnv);
        if (detail::is_set(pack) && detail::is_rot_lut_off_or_auto(pack)) {
            // The opt-out is the incumbent path. `auto` asked for a look this family cannot take: recorded where
            // discovery would have looked (FAST / TURBO, not a baseline run), never a refusal of the start.
            if (detail::rot_lut_word(pack) == detail::RotLutWord::automatic && !baseline &&
                (tier == profile::Name::fast || tier == profile::Name::turbo))
                out.declines.push_back({weight::rot_lut::family::kPackEnv, "auto", "incumbent", profile::DeclineOrigin::backend,
                    regime, "the family binds no rot-lut family pack on this route"});
        } else if (detail::is_set(pack)) {
            std::string why = std::string(weight::rot_lut::family::kPackEnv) + "=" + pack + " refused: " +
                              std::string(route.family) + " binds no rot-lut family pack on route " + route.route;
            if (route.rot_lut_owner != nullptr)
                why += std::string(" (its rot-lut matrices come from ") + route.rot_lut_owner + ")";
            throw std::invalid_argument(why);
        }
    }
    if (!route.burst_gear &&
        spec::multipliers::burst_mode_from(env(spec::multipliers::kBurstEnv)) == spec::multipliers::BurstMode::on)
        out.declines.push_back({spec::multipliers::kBurstEnv, "1", "0", profile::DeclineOrigin::backend, regime,
            "the route binds no block drafter arm to the shared burst gear"});
    if (!route.paged_lookup && paged_levers::lookup_mode_from(env(paged_levers::kLookupEnv)) == lookup::PagedLookupMode::on)
        out.declines.push_back({paged_levers::kLookupEnv, "1", "0", profile::DeclineOrigin::backend, regime,
            "the route binds no paged lookup stream ahead of its drafter"});
    return out;
}

// One line per decline for --print-effective-config (empty when nothing was declined).
[[nodiscard]] inline std::string describe(const Resolution& resolution) {
    std::string out;
    for (const auto& decline : resolution.declines) out += profile::decline_line(decline) + "\n";
    return out;
}

// Records the declines of a launch (the process log and `log`). Call once per process and route.
inline void record(const Resolution& resolution, std::ostream& log) {
    for (const auto& decline : resolution.declines) static_cast<void>(profile::record_decline(decline, log));
}

// The process environment as a Lookup (the owners record their own typed reads; this one records nothing).
[[nodiscard]] inline Lookup process_env() {
    return [](const char* name) -> const char* { return envcfg::lookup_unrecorded(name); };
}

// The launch hook of a family that reads the process switches itself: resolve, then record.
inline void require(const Route& route, const Lookup& env, profile::Name tier, bool baseline, std::ostream& log) {
    record(resolve(route, env, tier, baseline), log);
}
inline void require(const Route& route, profile::Name tier, bool baseline, std::ostream& log) {
    require(route, process_env(), tier, baseline, log);
}

}  // namespace strix::family_unbound
