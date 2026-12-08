#pragma once

#include "strix/env_flags.hpp"
#include "strix/execution_runtime.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>

namespace strix {

// A cohort window carries the rows of several independent sessions. Each session's rows are one
// segment: consecutive positions over that session's own state and scratch arena. While a
// KnownWindowCohortScope is alive on this thread, the stateless wide launchers (routed expert
// union, HC mixers, router, LM head) admit such rows: every row still passes its own complete R1
// admission against its own resources, and only the single-session cross-row checks (one state
// binding, one scratch arena with a fixed row stride, consecutive positions across all rows) are
// replaced by per-segment ones. Outside a scope every launcher keeps its single-session contract.
inline bool& known_window_cohort_flag() noexcept {
    thread_local bool active = false;
    return active;
}
[[nodiscard]] inline bool known_window_cohort_active() noexcept { return known_window_cohort_flag(); }

// The segmented cohort batch is the default in every tier: served C8 EXACT per-request ids equal the C1 serial ids (allin56
// g30b, 9 requests) at +17 % aggregate. STRIX_COHORT_EXACT_BATCH=0 restores the per-lane schedule.
inline constexpr bool kKnownWindowExactBatchDefault = true;
[[nodiscard]] inline bool known_window_exact_batch_enabled() {
    static const bool enabled = envcfg::flag("STRIX_COHORT_EXACT_BATCH", kKnownWindowExactBatchDefault);
    return enabled;
}
// Exact wide dense rows (> 8 rows, Q8_0 without dense A8) for the GDN and shared-expert cohort steps: the FP32 Q8
// wide forms (T = 16 / 32 / 64) keep the R1 arithmetic of every row (tests/hip_q8_rows_projection_tests.hip: rows
// 1..8 and 16/32/64 equal R1 bitwise for the GDN input/output and shared gate+up/down sites), so one pass over the
// cohort's rows gives each row the bits of its own 1..8-row chunk. They run under the exact batch lever and only
// while no lossy weight copy is registered (IU4 / Q6P decode-window copies are read by the 1..8-row forms only, so a
// wide pass would change those rows' weight image). lossy_registration: q6p::q8_copy_count() (BF16 router copies are
// not read by a Q8 form) / iu4 count / tap.
[[nodiscard]] inline bool known_window_exact_wide_rows(bool lossy_registration) {
    return known_window_exact_batch_enabled() && !lossy_registration;
}
// The QSA cohort step of `total` rows in the exact Q8 wide form (no dense A8): one tile of 9..32 rows padded to the
// 16 / 32-row projections. Every row keeps its R1 bits in that form and the pad rows read row 0's input and write
// only a pad sink, so an irregular round (4 + 4 + 2 + 2 = 12 rows) gives each row the bits of its own window.
// exact_wide: the exact batch (and, for the planner, no lossy weight copy: known_window_exact_wide_rows).
// Steps of at most 8 rows run through the 1..8-row forms of their owner; dense F16 / trellis have no exact wide form.
[[nodiscard]] inline bool known_window_qsa_irregular_enabled() {
    static const bool enabled = envcfg::flag("STRIX_COHORT_QSA_IRREGULAR", false);
    return enabled;
}
// Part 2 of an exact QSA cohort tile (> 8 rows, no dense A8) in the merged verify form (hip_qsa_cohort_part2.inc,
// enqueue_qsa_cohort_part2 with verify): one launch per stage for every session of the tile, running the kernels
// and arithmetic each session's own verify window runs (window-v2 score, the verify value/gate shape), instead of
// the merged prelude followed by every stage once per session. It needs the merged prelude (batch_prelude: merged
// part 2 selected for the regime, no pooled/selection witness, no compact QSA inputs, qsa2/qsaseg not switched
// off), the merged argument tables (at most 32 rows, 16 sessions) and no FAST split-K verify form (it has no
// merged form). STRIX_COHORT_QSA2_VERIFY=0 (or STRIX_COHORT_AB_OFF=qsa2v) restores the per-session stages.
struct QsaMergedVerifyInputs {
    bool batch_prelude = false;
    bool enabled = true;
    bool split_k = false;
    std::size_t rows = 0;
    std::size_t sessions = 0;
};
inline constexpr std::size_t kQsaMergedVerifyRows = 32U, kQsaMergedVerifySessions = 16U;
[[nodiscard]] constexpr bool known_window_qsa_merged_verify(const QsaMergedVerifyInputs& in) noexcept {
    return in.batch_prelude && in.enabled && !in.split_k && in.sessions >= 2U && in.sessions <= kQsaMergedVerifySessions &&
        in.rows > 8U && in.rows <= kQsaMergedVerifyRows;
}
[[nodiscard]] inline bool known_window_qsa_merged_verify_enabled() {
    static const bool enabled = envcfg::flag("STRIX_COHORT_QSA2_VERIFY", true);
    return enabled;
}
[[nodiscard]] constexpr bool known_window_qsa_exact_wide(bool exact_wide, bool dense_f16, bool dense_trellis,
                                                         std::size_t total, bool irregular) noexcept {
    return exact_wide && !dense_f16 && !dense_trellis &&
        (total == 16U || total == 32U || (irregular && total > 8U && total < 32U));
}

// Served cohort step plan per tier. Every tier takes the owner-width plan (cohort_plan_step_rows): the chunk-shared
// dense families (GDN, shared expert, HC, QSA) run once per owner-width chunk through their 1..8-row forms, every row
// with its R1 bits, instead of once per member at the configured 16-row step. The EXACT pin (a5c1a9e6fb) was set on
// cycle digests, which are schedule-sensitive; the decisive EXACT check is per-request ids == C1 serial ids.
// STRIX_COHORT_EXACT_CONFIGURED_STEP=1 restores the pin on EXACT / quality routes (rollback).
[[nodiscard]] constexpr bool cohort_keep_configured_step(bool fast_or_turbo, bool exact_pin) noexcept {
    return !fast_or_turbo && exact_pin;
}
[[nodiscard]] inline bool cohort_exact_configured_step_requested() {
    static const bool pinned = envcfg::flag("STRIX_COHORT_EXACT_CONFIGURED_STEP", false);
    return pinned;
}

class KnownWindowCohortScope {
public:
    KnownWindowCohortScope() noexcept : previous_(known_window_cohort_flag()) { known_window_cohort_flag() = true; }
    ~KnownWindowCohortScope() { known_window_cohort_flag() = previous_; }
    KnownWindowCohortScope(const KnownWindowCohortScope&) = delete;
    KnownWindowCohortScope& operator=(const KnownWindowCohortScope&) = delete;
private:
    bool previous_;
};

// Row r starts a new session segment: inside a cohort scope, a row whose session state binding
// differs from the previous row's. Row 0 always starts one.
[[nodiscard]] inline bool known_window_segment_start(std::span<const ExecutionDispatchContext> rows, std::size_t r) noexcept {
    if (r == 0) return true;
    return known_window_cohort_active() && rows[r].session_state_memory != rows[r - 1U].session_state_memory;
}
// The single-session position rule (row r at row 0's position + r), per segment in a cohort.
[[nodiscard]] inline bool known_window_row_position_follows(std::span<const ExecutionDispatchContext> rows, std::size_t r) noexcept {
    if (known_window_segment_start(rows, r)) return true;
    return rows[r - 1U].position != UINT64_MAX && rows[r].position == rows[r - 1U].position + 1U;
}

// In-process A/B of cohort features (measurement only): with STRIX_COHORT_AB=1 every odd cohort cycle
// (known_window_cohort_cycle(), advanced once per cycle by the cohort scheduler) runs without the features
// listed in STRIX_COHORT_AB_OFF (comma list, e.g. "gdnseg,combine,draft"); timings are kept per parity.
inline std::uint64_t& known_window_cohort_cycle() noexcept {
    thread_local std::uint64_t cycle = 0;
    return cycle;
}
[[nodiscard]] inline bool known_window_cohort_ab() noexcept {
    static const bool on = strix::envcfg::flag("STRIX_COHORT_AB", false);
    return on;
}
[[nodiscard]] inline bool known_window_cohort_feature_off(std::string_view feature) {
    if (!known_window_cohort_ab() || !(known_window_cohort_cycle() & 1U)) return false;
    static const std::string list = [] { const char* v = ::strix::levers::raw("STRIX_COHORT_AB_OFF"); return std::string(v ? v : ""); }();
    std::size_t at = 0;
    while (at <= list.size()) {
        const auto end = std::min(list.find(',', at), list.size());
        if (std::string_view(list).substr(at, end - at) == feature) return true;
        at = end + 1U;
    }
    return false;
}

}  // namespace strix
