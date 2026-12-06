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
// Exactness: bitwise. The drafts, their probabilities and every proposal state are those of the per-lane chains, so
// the verify windows, the accepted rows and the emitted tokens are unchanged. A member the batch cannot run (sampled
// drafts, another kernel branch, an owner with other weights) declines and drafts alone, as before.
//
// Switches: STRIX_COHORT_DRAFT_BATCH=0 drafts each lane alone (the previous schedule). STRIX_MTP_DRAFT_BATCH set to 0
// or 1 still decides every route's batch, this one included. Host-only header (no HIP), for engines and host tests.

#include "strix/lever.hpp"

#include <cstddef>

namespace strix::spec {

inline constexpr lever::Decl cohort_round_draft_batch_lever{
    "cohort-round-draft-batch", "STRIX_COHORT_DRAFT_BATCH", lever::Exactness::bitwise, true, {}, {},
    "q4c4 t2 (12-06): Qwen4 C4 served cohort route, four per-lane draft chains on four queues, >= 23 % of the step wall"};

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
