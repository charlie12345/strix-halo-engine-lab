#pragma once

#include "strix/pair/handshake.hpp"
#include "strix/serve/cohort_passes.hpp"

namespace strix::serve {

[[nodiscard]] constexpr unsigned pair_step_rows(bool wide, unsigned base_rows, unsigned slots,
                                                unsigned rows_per_slot, unsigned capacity) noexcept {
    return wide ? std::max(base_rows, cohort_window_rows(slots, rows_per_slot, capacity)) : base_rows;
}

// Native cohort bindings reserve the last strict contract word for the
// effective target width. Both peers validate it in the existing hello.
inline constexpr std::string_view kPairStepRowsField = "target step rows";

inline void bind_pair_step_rows(pair::PairHello& hello, std::uint32_t rows) noexcept {
    hello.contract.back() = rows;
}

}  // namespace strix::serve
