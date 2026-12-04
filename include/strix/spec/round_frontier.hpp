#pragma once

#include "strix/exec/draft_graph.hpp"

namespace strix::spec {

struct RoundFrontier {
    std::uint64_t lease = 0U;
    std::uint32_t position = 0U;
    std::uint32_t anchor = 0U;
    std::uint32_t depth = 0U;
    bool ready = false;

    bool operator==(const RoundFrontier&) const = default;
};

struct RoundDraftTake {
    RoundFrontier expected;
    std::uint32_t index = 0U;
    bool use_prepared = false;
};

// A wider generated block can supply a smaller, contiguous verify prefix.
[[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool matches_round_draft(const RoundFrontier& available, const RoundFrontier& expected,
                                   std::uint32_t depth) noexcept {
    return available.ready && expected.lease == available.lease && expected.position == available.position &&
           expected.anchor == available.anchor && depth != 0U && depth <= expected.depth && depth <= available.depth;
}

// A wide take addresses either the previous lane's prepared block or the
// current round's compact foreground buffer. The indices are independent.
[[nodiscard]] constexpr RoundDraftTake take_wide_round_draft(const RoundFrontier& grant,
    const RoundFrontier& prepared, unsigned prepared_index, unsigned foreground_index) noexcept {
    const bool reuse = matches_round_draft(prepared, grant, grant.depth);
    return {grant, reuse ? prepared_index : foreground_index, reuse};
}

struct RoundDraftSeed {
    exec::DraftGraphInput context;
    RoundFrontier frontier;
    unsigned tap_limit;
    unsigned row;
    unsigned width;
    unsigned window;
    unsigned slot = 0U;
};

struct RoundDraftNext {
    exec::DraftGraphInput context;
    RoundFrontier frontier;
    unsigned slot = 0U;
};

[[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr RoundDraftNext advance_round_draft(
    const RoundDraftSeed& seed, unsigned keep, unsigned anchor, bool stopped, unsigned vocabulary) noexcept {
    RoundDraftNext next{seed.context, seed.frontier, seed.slot};
    next.frontier.ready = false;
    next.context.tap_rows = 0U;
    if (stopped || keep == 0U || keep > seed.width || anchor >= vocabulary ||
        seed.context.frontier > seed.tap_limit || keep > seed.tap_limit - seed.context.frontier)
        return next;

    next.context.tap_begin = seed.context.frontier;
    next.context.tap_rows = keep;
    next.context.frontier += keep;
    next.context.anchor = anchor;
    next.frontier.position = next.context.frontier;
    next.frontier.anchor = anchor;
    next.frontier.ready = true;
    return next;
}

}  // namespace strix::spec
