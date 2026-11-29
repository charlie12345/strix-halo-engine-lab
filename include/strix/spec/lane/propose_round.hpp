#pragma once

#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strix::spec {

struct ProposalRoom {
    std::uint64_t tokens_left;
    std::uint64_t positions_after_anchor;
    std::uint32_t verify_window;
    std::uint32_t draft_cap;
    bool reads_logits;
};

// The caller supplies lanes in execution order. Return the same room to the
// per-lane fallback even when that lane cannot use the backend round hook.
[[nodiscard]] inline std::uint32_t append_round_proposal(
    std::vector<serve::CohortProposal>& round, serve::CohortProposal lane, ProposalRoom limits, bool device) {
    if (limits.reads_logits || limits.tokens_left <= 1 || limits.verify_window <= 1) return 0;
    lane.room = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        {limits.draft_cap, limits.tokens_left - 1, limits.positions_after_anchor, limits.verify_window - 1}));
    if (device && lane.room != 0) round.push_back(lane);
    return lane.room;
}

}  // namespace strix::spec
