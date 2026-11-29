#pragma once

// --loop off|N|auto (env STRIX_LOOP): the run-time depth of a looped model, one resolver for the strix launcher,
// strix-serve and every engine that reads the environment twin.
//
//   off    the model's native depth (1 for a stock model; Inkling 2 Mini keeps its trained 3 passes)
//   N      N passes over the [loop] range, 1 <= N <= loop.passes_max (a model without [loop] accepts only 1)
//   auto   loop.passes_default under the quality profile, the native depth under every other profile
//
// Precedence: --loop > STRIX_LOOP > presets.quality.loop (quality profile only) > builtin "off". Nothing loops by
// default: no model selects the quality profile by default (presets.default is exact or fast), so every default run
// keeps its native schedule. The plan itself is strix/core/loop_plan.hpp.
#include "strix/core/loop_plan.hpp"
#include "strix/engine_profile.hpp"
#include "strix/lever.hpp"
#include "strix/model_description.hpp"
#include "strix/serve/json.hpp"

#include <array>
#include <optional>
#include <string>
#include <string_view>

namespace strix::profile::loop {

inline constexpr char kEnv[] = "STRIX_LOOP";
inline constexpr char kOption[] = "--loop";
inline constexpr std::array<std::string_view, 2> kWords{"off", "auto"};
inline constexpr lever::ValueDecl kLever{"loop", kEnv, kOption, kWords, 1, 64, "off",
                                          "docs/engine/loop-and-quality.md"};
static_assert(lever::valid_value_decl(kLever));

struct Decision {
    lever::Value value;           // the switch as resolved (word or depth) and its origin
    unsigned passes = 1;          // effective depth over the loop range
    unsigned native = 1;          // the model's native depth
    core::LoopPlan plan{};        // the layer schedule at `passes`
    std::string reason;           // why this depth (one route-line phrase)

    [[nodiscard]] bool changes_schedule() const { return passes != native; }
    // Set by a source (option, environment, quality preset) or changing the schedule: launchers add the "loop" member
    // to the effective configuration only then, so every default configuration prints as before.
    [[nodiscard]] bool reported() const { return value.origin != lever::ValueOrigin::builtin || changes_schedule(); }
    [[nodiscard]] serve::Json json() const;
};

// `option` is the --loop text (nullptr or empty: unset), `env` the STRIX_LOOP text, `profile_cell` the preset's
// loop cell (presets.quality.loop). Throws std::invalid_argument with the reason on a refused value.
[[nodiscard]] Decision resolve(const core::LoopSpec&, Name tier, const char* option, const char* env,
                               std::string_view profile_cell = {});
[[nodiscard]] Decision resolve(const model_description::ModelDescription&, Name tier, const char* option,
                               const char* env, std::string_view profile_cell = {});
// Engine side: reads STRIX_LOOP through the recorded environment (--print-effective-config lists it).
[[nodiscard]] Decision from_environment(const core::LoopSpec&, Name tier, std::string_view profile_cell = {});

// Validates a --loop text at parse time (the same parser as every other source).
[[nodiscard]] inline lever::Value parse_value_text(std::string_view text) {
    return lever::parse_value(kLever, text, kOption, lever::ValueOrigin::option);
}

// The launcher decision, one function for `strix run|serve` and `strix-serve`: the tier (or the model's default tier),
// the --loop text (empty: unset), STRIX_LOOP and presets.quality.loop. Without a description only off/auto/1 pass.
[[nodiscard]] Decision launch(const model_description::ModelDescription* description, std::optional<Name> tier,
                              std::string_view option);
// A launch (not an inspection) is admitted only at the native schedule until an engine executes run-time depth:
// std::invalid_argument naming the depth otherwise.
void admit(const Decision&);

}  // namespace strix::profile::loop
