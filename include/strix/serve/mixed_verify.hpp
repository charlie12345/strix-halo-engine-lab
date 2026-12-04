#pragma once

#include "strix/env_flags.hpp"
#include "strix/engine_profile.hpp"

#include <algorithm>
#include <cstdint>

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
// the element the per-slot copies store, so every tier keeps its bits, EXACT included. Opt-in until its ticket;
// the cheap mixed verify candidate keeps implying it.
[[nodiscard]] inline bool fused_history_repair(profile::Name tier) {
    return cheap_mixed_verify(tier) ||
           envcfg::flag("STRIX_SERVE_FUSED_HISTORY_REPAIR", false, EnvFlagMatch::exact);
}

// The tap extent is a position limit. Count only live rows with a destination.
[[nodiscard]] constexpr unsigned mixed_verify_tap_rows(unsigned position, unsigned rows,
                                                       unsigned tap_capacity) noexcept {
    return position < tap_capacity ? std::min(rows, tap_capacity - position) : 0U;
}

}  // namespace strix::serve
