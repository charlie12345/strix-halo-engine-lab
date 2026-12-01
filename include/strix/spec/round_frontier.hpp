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

struct RoundDraftSeed {
    exec::DraftGraphInput context;
    RoundFrontier frontier;
    unsigned tap_limit;
    unsigned row;
    unsigned width;
    unsigned window;
};

struct RoundDraftNext {
    exec::DraftGraphInput context;
    RoundFrontier frontier;
};

[[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr RoundDraftNext advance_round_draft(
    const RoundDraftSeed& seed, unsigned keep, unsigned anchor, bool stopped, unsigned vocabulary) noexcept {
    RoundDraftNext next{seed.context, seed.frontier};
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
