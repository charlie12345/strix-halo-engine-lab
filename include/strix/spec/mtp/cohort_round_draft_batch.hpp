#pragma once
// Served cohort draft round: step k of every open lane's MTP chain as ONE multi-row launch.
//
// The shared multi-request decoder (serve::CohortSession over the HIP MTP cohort backend) asks the backend for one
// draft round over all of its live lanes (propose_round). Without this lever each lane ran its own one-token chain
// on its own stream: every draft step of every lane read the draft layer and the draft head again. The multi-session
// draft batch (HipMtpRuntime::draft_batch_*) already runs step k of several open chains as one forward with
// per-row positions, caches, workspaces and head replies, and every row's results equal its own chain bit for bit.
// This lever lets the served round ask for that batch whenever two or more lanes draft.
//
// The batch's row contract preserves the per-lane proposals and proposal state. A member the batch cannot run (sampled
// drafts, another kernel branch, an owner with other weights) declines and drafts alone, as before.
//
// Default ON (measured: Qwen4 Q4_K TURBO served cohort on one node, same tokens in every run, C4 +9.9 %, C8 +5.1 %);
// STRIX_COHORT_DRAFT_BATCH=0 keeps per-lane chains. STRIX_MTP_DRAFT_BATCH set to 0 or 1 still decides every route's
// batch, this one included. Host-only header (no HIP), for engines and host tests.

#include "strix/lever.hpp"

#include <cstddef>

namespace strix::spec {

inline constexpr lever::Decl cohort_round_draft_batch_lever{
    "cohort-round-draft-batch", "STRIX_COHORT_DRAFT_BATCH", lever::Exactness::bitwise, true, {}, {},
    "served cohort A/B, Qwen4 Q4_K TURBO, one node: C4 89.2 -> 98.1, C8 124.0 -> 130.3 tok/s, same tokens"};

// The choice for a raw switch value (nullptr or empty: automatic, which is ON).
[[nodiscard]] inline lever::Choice cohort_round_draft_batch_choice(const char* value) {
    return lever::select(cohort_round_draft_batch_lever, lever::Inputs{}, value);
}

// Process choice: read once through the envcfg registry (--print-effective-config lists it); restart to change.
[[nodiscard]] inline bool cohort_round_draft_batch() {
    static const lever::Choice choice = lever::select(cohort_round_draft_batch_lever, lever::Inputs{});
    return choice.on;
}

// Whether a served draft round of `drafting` open lanes asks for the multi-session batch: two or more lanes, and either
// the lever or the binding's own full-round request (the lane-speculation opt-in) is on.
[[nodiscard]] constexpr bool cohort_round_prefers_draft_batch(bool lever_on, bool full_round, std::size_t drafting) noexcept {
    return drafting >= 2U && (lever_on || full_round);
}

}  // namespace strix::spec
