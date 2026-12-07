#pragma once
// Rows LM head form selection (backend-neutral plan; the kernel bodies live in each backend's head launcher).
//
// A rows head launch computes `rows` logit rows from one pass over the head weights. Three forms keep every logit's
// R1 leaf, lane-tree and local-tree DAG, so they are interchangeable bit for bit:
//   staged       the rows' BF16 inputs are copied once per block into shared memory (rows * hidden * 2 bytes);
//   lean_direct  the lean rows body reading 16-byte input words straight from the input rows, with the packed
//                cross-lane trees (no shared-memory copy, no per-element input loads);
//   unstaged     the plain rows body reading every BF16 input element from global memory, one value tree each.
// A piece whose staged copy does not fit the backend's shared-memory budget used to fall to `unstaged`, which issues
// eight scalar input loads per row per chunk and one five-stage tree per value: at 16 cohort rows of a 2048-wide
// Q8_0 head that is 8.5 ms against a 2.2 ms weight-read floor (k-c8wire t2). Cohort pieces (more than one window of
// rows) that cannot stage take lean_direct instead; windows keep their measured forms.
#include <cstdint>

namespace strix {

enum class LmHeadRowsForm : std::uint8_t { staged, lean_direct, unstaged };

struct LmHeadRowsFormQuery {
    std::uint32_t rows = 0;        // rows of this launch (one piece)
    std::uint32_t hidden = 0;      // input width
    std::uint64_t lds_limit = 0;   // backend shared-memory budget for the staged copy, bytes
    std::uint32_t window_rows = 8; // rows of one verify window; larger pieces are cohort pieces
    std::uint32_t lean_max_rows = 16;
    bool q8 = true;                // lean bodies decode Q8_0 only (no Q6P / IU4 copy selected)
    bool wide_override = false;    // an explicit wide-rows site choice keeps its form
    bool lean_direct_enabled = true;
};

[[nodiscard]] constexpr std::uint64_t lm_head_rows_staged_bytes(std::uint32_t rows, std::uint32_t hidden) {
    return static_cast<std::uint64_t>(rows) * hidden * 2U;
}

[[nodiscard]] constexpr LmHeadRowsForm lm_head_rows_form(const LmHeadRowsFormQuery& q) {
    if (q.rows > 4U && lm_head_rows_staged_bytes(q.rows, q.hidden) <= q.lds_limit) return LmHeadRowsForm::staged;
    if (q.lean_direct_enabled && !q.wide_override && q.q8 && q.rows > q.window_rows && q.rows <= q.lean_max_rows &&
        q.hidden != 0U && q.hidden % 256U == 0U)
        return LmHeadRowsForm::lean_direct;
    return LmHeadRowsForm::unstaged;
}

// Rows per cohort head piece. A registered low-bit head copy (IU4 Q4 g64) is read only by the pieces of at most one
// window of rows, so cohort pieces shrink to one window while it exists: every row of every request then reads the
// same head whatever the cohort size, and per-request ids stay independent of co-scheduled requests.
[[nodiscard]] constexpr std::uint32_t lm_head_cohort_piece_rows(bool low_bit_head_copy, std::uint32_t window_rows = 8U,
                                                                std::uint32_t lean_max_rows = 16U) {
    return low_bit_head_copy ? window_rows : lean_max_rows;
}

}  // namespace strix
