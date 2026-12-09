// Rows LM head form plan (strix/lm_head_rows_form.hpp): cohort pieces whose staged input copy does not fit the
// shared-memory budget run as staged lean window pieces (measured 5.10 vs 8.13 ms unstaged, k-cohgraph t1); staged
// pieces, windows, non-Q8 heads, explicit wide sites, unfit window pieces and the rollback keep the incumbent forms.
#include "strix/lm_head_rows_form.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
constexpr std::uint64_t kLds = 48U * 1024U;
strix::LmHeadRowsForm form(std::uint32_t rows, std::uint32_t hidden) {
    strix::LmHeadRowsFormQuery q;
    q.rows = rows; q.hidden = hidden; q.lds_limit = kLds;
    return strix::lm_head_rows_form(q);
}
}  // namespace

int main() {
    using F = strix::LmHeadRowsForm;
    // Qwen4 head (hidden 2048): a C8 cohort piece of 16 rows needs 64 KiB staged -> window pieces (was unstaged).
    expect(strix::lm_head_rows_staged_bytes(16U, 2048U) == 64U * 1024U, "staged bytes of 16 x 2048 BF16 rows");
    expect(form(16U, 2048U) == F::window_pieces, "16-row cohort piece at hidden 2048 runs as window pieces");
    for (std::uint32_t rows = 13U; rows <= 16U; ++rows)
        expect(form(rows, 2048U) == F::window_pieces, "13..16-row pieces at hidden 2048 do not fit: window pieces");
    for (std::uint32_t rows = 5U; rows <= 12U; ++rows)
        expect(form(rows, 2048U) == F::staged, "pieces whose copy fits stay staged");
    for (std::uint32_t rows = 1U; rows <= 4U; ++rows)
        expect(form(rows, 2048U) == F::unstaged, "up to four rows keep the unstaged rows body");
    expect(form(16U, 3072U) == F::window_pieces, "hidden 3072: an 8-row window piece fits 48 KiB exactly");
    expect(form(16U, 4096U) == F::unstaged, "hidden 4096: an 8-row window piece needs 64 KiB and keeps unstaged");
    // Windows (<= 8 rows) that cannot stage, and cohort pieces whose window pieces cannot stage either, keep unstaged.
    expect(form(8U, 5120U) == F::unstaged, "an 8-row window at hidden 5120 keeps the unstaged form");
    expect(form(10U, 5120U) == F::unstaged, "a cohort piece whose window pieces do not fit keeps the unstaged form");
    expect(form(16U, 2050U) == F::unstaged, "hidden not a multiple of 256 keeps the unstaged form");
    expect(form(17U, 2048U) == F::unstaged, "more rows than one cohort piece keep the unstaged form");
    strix::LmHeadRowsFormQuery q;
    q.rows = 16U; q.hidden = 2048U; q.lds_limit = kLds;
    q.q8 = false;
    expect(strix::lm_head_rows_form(q) == F::unstaged, "Q6P / IU4 heads keep the unstaged form");
    q.q8 = true; q.wide_override = true;
    expect(strix::lm_head_rows_form(q) == F::unstaged, "an explicit wide-rows site keeps its form");
    q.wide_override = false; q.window_pieces_enabled = false;
    expect(strix::lm_head_rows_form(q) == F::unstaged, "rollback restores the incumbent unstaged form");
    q.window_pieces_enabled = true; q.lds_limit = 64U * 1024U;
    expect(strix::lm_head_rows_form(q) == F::staged, "a larger shared-memory budget stages the piece");
    expect(strix::lm_head_cohort_piece_rows(false) == 16U, "cohort head pieces of 16 rows without a low-bit head copy");
    expect(strix::lm_head_cohort_piece_rows(true) == 8U, "a low-bit head copy keeps cohort pieces at one window");
    // window_halves: a piece of exactly two windows whose staged copy fits the device's per-block shared memory
    // runs as one launch (head read once); opt-in, and every other piece keeps its form.
    const auto halves = [](std::uint32_t rows, std::uint32_t hidden, std::uint64_t device, bool on) {
        strix::LmHeadRowsFormQuery h;
        h.rows = rows; h.hidden = hidden; h.lds_limit = kLds; h.device_lds = device; h.halves_enabled = on;
        return strix::lm_head_rows_form(h);
    };
    constexpr std::uint64_t kDevice = 64U * 1024U;
    expect(halves(16U, 2048U, kDevice, true) == F::window_halves, "16 rows at hidden 2048 fit 64 KiB: window halves");
    expect(halves(16U, 2048U, kDevice, false) == F::window_pieces, "halves off (default) keeps window pieces");
    expect(halves(16U, 2048U, 0U, true) == F::window_pieces, "unknown device shared memory keeps window pieces");
    expect(halves(16U, 2048U, kDevice - 1U, true) == F::window_pieces, "a copy that does not fit keeps window pieces");
    expect(halves(16U, 3072U, kDevice, true) == F::window_pieces, "hidden 3072 (96 KiB) keeps window pieces");
    for (std::uint32_t rows = 13U; rows <= 15U; ++rows)
        expect(halves(rows, 2048U, kDevice, true) == F::window_pieces, "pieces other than two full windows keep pieces");
    for (std::uint32_t rows = 5U; rows <= 12U; ++rows)
        expect(halves(rows, 2048U, kDevice, true) == F::staged, "staged pieces keep the staged form with halves on");
    expect(halves(8U, 5120U, kDevice, true) == F::unstaged, "windows keep their forms with halves on");
    strix::LmHeadRowsFormQuery w;
    w.rows = 16U; w.hidden = 2048U; w.lds_limit = kLds; w.device_lds = kDevice; w.halves_enabled = true; w.q8 = false;
    expect(strix::lm_head_rows_form(w) == F::unstaged, "non-Q8 heads keep the unstaged form with halves on");
    w.q8 = true; w.wide_override = true;
    expect(strix::lm_head_rows_form(w) == F::unstaged, "an explicit wide-rows site keeps its form with halves on");
    w.wide_override = false; w.window_pieces_enabled = false;
    expect(strix::lm_head_rows_form(w) == F::unstaged, "the window-pieces rollback also turns window halves off");
    if (failures) return EXIT_FAILURE;
    std::puts("PASS: lm head rows form (staged fits, cohort window pieces/halves, windows/non-Q8/wide/rollback unchanged)");
    return EXIT_SUCCESS;
}
