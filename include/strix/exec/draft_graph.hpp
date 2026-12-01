#pragma once

#include "strix/env_flags.hpp"

#include <cstdint>
#include <type_traits>

namespace strix::exec {

[[nodiscard]] inline bool resident_draft_verify_requested() {
    return envcfg::flag("STRIX_RESIDENT_DRAFT_VERIFY", false, EnvFlagMatch::exact);
}

[[nodiscard]] inline bool resident_draft_graph_requested() {
    return envcfg::flag("STRIX_RESIDENT_DRAFT_GRAPH", true, EnvFlagMatch::exact);
}

// Captured launch geometry and the target's identity for its bound head.
struct DraftGraphShape {
    unsigned proposals;
    unsigned context_rows;
    std::uint64_t target_identity;

    bool operator==(const DraftGraphShape&) const = default;
};

// One upload per pass. Tap pointers may move as long as the committed
// allocation remains live through submission. Only the valid rows are stored.
struct DraftGraphInput {
    const std::uint16_t* taps;
    unsigned tap_begin;
    unsigned tap_rows;
    std::uint32_t frontier;
    std::uint32_t anchor;
};

static_assert(std::is_trivially_copyable_v<DraftGraphInput>);

// Preserve eager chunk widths. Only a short final chunk can move into the
// graph's fixed-width projection. An oversized final chunk stays eager.
[[nodiscard]] constexpr unsigned draft_eager_context_end(
    unsigned begin, unsigned end, unsigned chunk, unsigned graph_rows) {
    if (begin > end || chunk == 0U) return end;
    const auto tail = (end - begin) % chunk;
    return tail <= graph_rows ? end - tail : end;
}

}  // namespace strix::exec
