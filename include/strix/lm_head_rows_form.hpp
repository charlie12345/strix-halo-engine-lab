#pragma once
// Rows LM head form selection (backend-neutral plan; the kernel bodies live in each backend's head launcher).
//
// A rows head launch computes `rows` logit rows from one pass over the head weights. Three forms keep every logit's
// R1 leaf, lane-tree and local-tree DAG, so they are interchangeable bit for bit:
//   staged       the rows' BF16 inputs are copied once per block into shared memory (rows * hidden * 2 bytes);
//   window_pieces  the piece runs as pieces of at most one window of rows on the staged lean rows body (two logits
//                  per wave); each window piece fits the shared-memory budget, the weights are read once per piece;
//   unstaged       the plain rows body reading every BF16 input element from global memory, one value tree each.
// A cohort piece whose staged copy does not fit used to fall to `unstaged` (eight scalar input loads per row per chunk,
// 256 VGPRs with spills). Measured on gfx1151, 16 rows of a 248320 x 2048 Q8_0 head (k-cohgraph t1, no-model bench,
// every logit equal to R1): unstaged 8.13 ms, two 8-row staged lean pieces 5.10 ms, one 16-row direct lean piece
// 17.2 ms (256 VGPRs, 25 spills, input rows re-read from cache). Cohort pieces that cannot stage take window_pieces;
// windows keep their measured forms.
//   window_halves  a cohort piece of exactly two windows runs as ONE lean launch that stages both windows (needs the
//                  device's per-block shared memory, queried at run time) and streams each vocabulary row twice in a
//                  row, once per window, from cache: the head is read from memory once instead of once per window.
//                  Per row the body is the window piece's body, so the logits are the window pieces' bits.
//                  Measured on gfx1151 (16 x 248320 x 2048 Q8_0, no-model, every logit equal to R1): two window
//                  pieces 5.05 ms, window halves 4.25 ms. The backend enables it by default (halves_enabled).
#include <cstdint>

namespace strix {

enum class LmHeadRowsForm : std::uint8_t { staged, window_pieces, unstaged, window_halves };

struct LmHeadRowsFormQuery {
    std::uint32_t rows = 0;        // rows of this launch (one piece)
    std::uint32_t hidden = 0;      // input width
    std::uint64_t lds_limit = 0;   // backend shared-memory budget for the staged copy, bytes
    std::uint32_t window_rows = 8; // rows of one verify window; larger pieces are cohort pieces
    std::uint32_t cohort_piece_rows = 16;
    bool q8 = true;                // the lean body decodes Q8_0 only (no Q6P / IU4 copy selected)
    bool wide_override = false;    // an explicit wide-rows site choice keeps its form
    bool window_pieces_enabled = true;
    std::uint64_t device_lds = 0;  // per-block shared memory of the device (0 = unknown: no window_halves)
    bool halves_enabled = false;   // window_halves admitted (the backend lever, default on)
};

[[nodiscard]] constexpr std::uint64_t lm_head_rows_staged_bytes(std::uint32_t rows, std::uint32_t hidden) {
    return static_cast<std::uint64_t>(rows) * hidden * 2U;
}

[[nodiscard]] constexpr LmHeadRowsForm lm_head_rows_form(const LmHeadRowsFormQuery& q) {
    if (q.rows > 4U && lm_head_rows_staged_bytes(q.rows, q.hidden) <= q.lds_limit) return LmHeadRowsForm::staged;
    if (q.window_pieces_enabled && !q.wide_override && q.q8 && q.rows > q.window_rows && q.rows <= q.cohort_piece_rows &&
        q.hidden != 0U && q.hidden % 256U == 0U && lm_head_rows_staged_bytes(q.window_rows, q.hidden) <= q.lds_limit) {
        if (q.halves_enabled && q.rows == 2U * q.window_rows && lm_head_rows_staged_bytes(q.rows, q.hidden) <= q.device_lds)
            return LmHeadRowsForm::window_halves;
        return LmHeadRowsForm::window_pieces;
    }
    return LmHeadRowsForm::unstaged;
}

// Rows per cohort head piece. A registered low-bit head copy (IU4 Q4 g64) is read only by the pieces of at most one
// window of rows, so cohort pieces shrink to one window while it exists: every row of every request then reads the
// same head whatever the cohort size, and per-request ids stay independent of co-scheduled requests.
[[nodiscard]] constexpr std::uint32_t lm_head_cohort_piece_rows(bool low_bit_head_copy, std::uint32_t window_rows = 8U,
                                                                std::uint32_t cohort_piece_rows = 16U) {
    return low_bit_head_copy ? window_rows : cohort_piece_rows;
}

}  // namespace strix
