#pragma once
// ERNIE tensor-parallel pair: the prompt pieces of the wide prefill (model adapter, host arithmetic only).
// A wide prompt step runs every layer once over `piece` rows; the attention site still runs in whole 128-row pieces
// (pair::kAttentionPiece) and the FFN joins its rows as BF16. The piece plan keeps every attention sub-piece of a
// multi-piece step at exactly 128 rows, so each attention launch and join is one the 128-row prefill already runs:
// only the row count of the FFN and residual-site launches grows.
#include "strix/ernie/pair_session.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::ernie::pair {

inline constexpr unsigned kTpStepRows = 16U;                 // decode / verify rows of one TP step
inline constexpr unsigned kTpWideMinRows = 64U;              // shorter prompts keep the small-step schedule
inline constexpr unsigned kTpPrefillRowsIncumbent = kAttentionPiece;  // one attention piece per prompt step
inline constexpr unsigned kTpPrefillRows = 1024U;            // default and widest prompt step of the wide prefill

// STRIX_ERNIE_TP_PREFILL_ROWS: whole attention pieces in [128, 1024]. 128 restores one piece per step.
[[nodiscard]] inline unsigned tp_prefill_rows(long long requested) {
    if (requested < kTpPrefillRowsIncumbent || requested > kTpPrefillRows || requested % kAttentionPiece != 0)
        throw std::invalid_argument("STRIX_ERNIE_TP_PREFILL_ROWS needs a multiple of " + std::to_string(kAttentionPiece) +
                                    " in " + std::to_string(kTpPrefillRowsIncumbent) + ".." + std::to_string(kTpPrefillRows));
    return static_cast<unsigned>(requested);
}

// Whether a prompt of `rows` rows takes the wide schedule.
[[nodiscard]] constexpr bool tp_prefill_wide(std::size_t rows, bool wide_prefill) noexcept {
    return wide_prefill && rows >= kTpWideMinRows;
}

// The rows of the next prompt step with `remaining` rows left. Small schedule: 16 rows. Wide: whole attention pieces up
// to `cap` while at least one is left, then the tail (fewer than 128 rows: one attention piece of its own).
[[nodiscard]] constexpr unsigned tp_prefill_piece(std::size_t remaining, unsigned cap, bool wide) noexcept {
    if (!wide) return static_cast<unsigned>(std::min<std::size_t>(kTpStepRows, remaining));
    if (remaining >= kAttentionPiece)
        return static_cast<unsigned>(std::min<std::size_t>(cap, remaining / kAttentionPiece * kAttentionPiece));
    return static_cast<unsigned>(remaining);
}

// Join slot of one wide prompt step, in values: `row_values` joined values per row (the widest join of a layer).
[[nodiscard]] constexpr std::size_t tp_prefill_wire_values(unsigned rows, std::size_t row_values) noexcept {
    return std::size_t{rows} * row_values;
}

// Device bytes of the join buffers of one rank: two [2][slot] FP32 buffers and two [2][slot] BF16 buffers.
[[nodiscard]] constexpr std::uint64_t tp_prefill_wire_bytes(unsigned rows, std::size_t row_values) noexcept {
    const std::uint64_t slot = tp_prefill_wire_values(rows, row_values);
    return 4U * slot * sizeof(float) + 4U * slot * sizeof(std::uint16_t);
}

}  // namespace strix::ernie::pair
