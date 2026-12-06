#pragma once
// Shared drafter levers: one table that every engine's block drafter (src/spec/dflash) resolves through, so the CLI
// and the server read the same value from the same place (serve_cli_parity_tests "drafter" case).
#include "strix/engine_profile.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::profile::drafter {

// Split-KV window block attention for the block drafter (src/attn_core/split_kv_window_decode.hpp): bit-changing,
// TURBO only, default off, HIP (gfx1151) drafter only. An explicit 1 outside TURBO or on another backend is refused
// at startup.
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

inline constexpr std::string_view kSplitKvWindowBackendRefusal =
    "STRIX_DRAFT_SPLITKV_WINDOW=1 requires the HIP (gfx1151) drafter";

// True when the drafter runs the split-KV window attention for this tier. Throws on an explicit 1 outside TURBO, and
// on an explicit 1 in TURBO when the drafter is not the HIP build (`hip_drafter` false): never silently off.
[[nodiscard]] inline bool split_kv_window(Name tier, bool hip_drafter, const Lookup& env = {}) {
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
    if (asked && !hip_drafter) throw std::invalid_argument(std::string(kSplitKvWindowBackendRefusal));
    const auto resolved = resolve(kProfile, inputs);
    const auto* entry = resolved.find(kSplitKvWindow);
    return entry && entry->value == "1";
}

// Context projection rows per pass of the block drafter (src/spec/dflash/resident_plan.hpp): unset, empty or 0 keeps
// the incumbent 256-row pass; a whole number >= 256 widens the pass up to the target's dense rows, so a wide cohort's
// committed taps project in one pass. Drafter K/V only (verify keeps the target's ids). Opt-in under FAST / TURBO
// until a device receipt shows the wide pass bit-equal or qualifies it; an explicit value elsewhere, or a malformed or
// narrower value, is refused at startup.
inline constexpr std::string_view kContextRowsEnv = "STRIX_DRAFT_CONTEXT_ROWS";
inline constexpr unsigned kContextRowsMin = 256U;

[[nodiscard]] inline unsigned context_rows(Name tier, const Lookup& env = {}) {
    const char* raw = environment(env, kContextRowsEnv);
    if (raw == nullptr || *raw == '\0' || (raw[0] == '0' && raw[1] == '\0')) return 0U;
    unsigned long long rows = 0U;
    for (const char* c = raw; *c != '\0'; ++c) {
        if (*c < '0' || *c > '9' || rows > 1000000ULL)
            throw std::invalid_argument("STRIX_DRAFT_CONTEXT_ROWS expects a whole row count >= 256");
        rows = rows * 10U + static_cast<unsigned long long>(*c - '0');
    }
    if (rows < kContextRowsMin || rows > 1000000ULL)
        throw std::invalid_argument("STRIX_DRAFT_CONTEXT_ROWS expects a whole row count >= 256");
    if (tier != Name::fast && tier != Name::turbo)
        throw std::invalid_argument("STRIX_DRAFT_CONTEXT_ROWS requires the FAST or TURBO profile");
    return static_cast<unsigned>(rows);
}

}  // namespace strix::profile::drafter
