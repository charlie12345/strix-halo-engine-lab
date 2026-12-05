#pragma once
// Shared drafter levers: one table that every engine's block drafter (src/spec/dflash) resolves through, so the CLI
// and the server read the same value from the same place (serve_cli_parity_tests "drafter" case).
#include "strix/engine_profile.hpp"

#include <stdexcept>
#include <string_view>

namespace strix::profile::drafter {

// Split-KV window block attention for the block drafter (src/attn_core/split_kv_window_decode.hpp): bit-changing,
// TURBO only, default off. An explicit 1 outside TURBO is refused at startup.
inline constexpr std::string_view kSplitKvWindow = "draft.split-kv-window";
inline constexpr std::string_view kSplitKvWindowEnv = "STRIX_DRAFT_SPLITKV_WINDOW";
inline constexpr std::array<Lever, 1> kLevers{{
    {.name = kSplitKvWindow, .env = kSplitKvWindowEnv, .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::bit_changing,
     .ready = {}, .runnable = {false, false, false, true}, .target = "1", .off = "0",
     .source = "explicit TURBO measurement; correctness ticket wave dattn (device fixture vs the incumbent block "
               "attention), speed in the integrated preset",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "split-kv-window-wmma@1"}}},
     .env_flag_match = EnvFlagMatch::exact},
}};
inline constexpr Engine kProfile{"block-drafter", "", kLevers, false, "block-drafter-turbo-v1"};

// True when the drafter runs the split-KV window attention for this tier. Throws on an explicit 1 outside TURBO.
[[nodiscard]] inline bool split_kv_window(Name tier, const Lookup& env = {}) {
    Inputs inputs;
    inputs.profile = tier;
    inputs.allow_pending = true;  // an explicit TURBO selection runs ahead of qualification (bit-changing, opt-in)
    inputs.env = [&env](const char* key) -> const char* {
        return std::string_view(key) == kSplitKvWindowEnv ? environment(env, key) : nullptr;
    };
    const char* raw = environment(inputs.env, kSplitKvWindowEnv);
    const bool asked = raw && envcfg::parse_flag(raw, false, EnvFlagMatch::exact);
    if (asked && tier != Name::turbo)
        throw std::invalid_argument("STRIX_DRAFT_SPLITKV_WINDOW=1 requires the TURBO profile");
    if (tier != Name::turbo) return false;
    const auto resolved = resolve(kProfile, inputs);
    const auto* entry = resolved.find(kSplitKvWindow);
    return entry && entry->value == "1";
}

}  // namespace strix::profile::drafter
