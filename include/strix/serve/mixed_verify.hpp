#pragma once

#include "strix/env_flags.hpp"
#include "strix/engine_profile.hpp"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace strix::serve {

// Width changes can select a different arithmetic route. Keep them out of
// EXACT and qualify the candidate on the admitted backend and weight image.
[[nodiscard]] inline bool cheap_mixed_verify(profile::Name tier) {
    return (tier == profile::Name::fast || tier == profile::Name::turbo) &&
           envcfg::flag("STRIX_SERVE_CHEAP_MIXED_VERIFY", false);
}

// A partially accepted window rebuilds its convolution histories with one device kernel per commit (the existing
// RepairCommittedHistories over every lane) instead of two copies per (visit, stream) per lane (advance_histories:
// ~384 copies per rejecting lane of an Inkling pass). Pure data movement: the kernel stores resident_history_value(),
// the element the per-slot copies store, so every tier keeps its bits, EXACT included (EXACT ids equal, tk54).
// Default ON when the process is configured for two lanes or more (FAST C8 +1.9 %, tk52), OFF at one lane (EXACT C1
// -0.7 %, tk54). `lanes` is the configured slot count: startup configuration, never the live width, so the choice
// cannot move a request's ids. STRIX_SERVE_FUSED_HISTORY_REPAIR: exactly "1" on, any other explicit value off; the
// cheap mixed verify candidate keeps implying it.
struct FusedHistoryRepair {
    bool on = false;
    const char* origin = "default";  // "default" | "explicit" | "cheap-mixed-verify"
};

[[nodiscard]] constexpr bool fused_history_repair_default(unsigned lanes) noexcept { return lanes >= 2U; }

[[nodiscard]] inline FusedHistoryRepair resolve_fused_history_repair(profile::Name tier, unsigned lanes = 1U) {
    if (cheap_mixed_verify(tier)) return {true, "cheap-mixed-verify"};
    const char* raw = envcfg::text("STRIX_SERVE_FUSED_HISTORY_REPAIR");
    if (raw == nullptr) return {fused_history_repair_default(lanes), "default"};
    return {std::string_view(raw) == "1", "explicit"};
}

[[nodiscard]] inline bool fused_history_repair(profile::Name tier, unsigned lanes = 1U) {
    return resolve_fused_history_repair(tier, lanes).on;
}

// The tap extent is a position limit. Count only live rows with a destination.
[[nodiscard]] constexpr unsigned mixed_verify_tap_rows(unsigned position, unsigned rows,
                                                       unsigned tap_capacity) noexcept {
    return position < tap_capacity ? std::min(rows, tap_capacity - position) : 0U;
}

}  // namespace strix::serve
