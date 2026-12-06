#pragma once

#include "strix/recur/slot_commit.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_WINDOW_ACCEPT_HD __host__ __device__
#else
#define STRIX_WINDOW_ACCEPT_HD
#endif

namespace strix::spec {

struct DeviceWindowAcceptPlan {
    std::uint64_t next_position = 0;
    std::uint32_t next_input = 0;
    std::uint32_t accepted = 0;
    GdnWindowControl commit;
    bool terminal = true;
};

struct DeviceWindowStops {
    const std::uint32_t* tokens;
    std::size_t count;

    STRIX_WINDOW_ACCEPT_HD constexpr bool operator()(std::uint32_t token) const noexcept {
        for (std::size_t i = 0; i < count; ++i)
            if (tokens[i] == token) return true;
        return false;
    }
};

// Select's first member is the draft ID, its second is the target ID. It
// must supply target[keep-1] even when that row has no matching draft input.
template<class Select>
STRIX_WINDOW_ACCEPT_HD constexpr DeviceWindowAcceptPlan plan_device_window_accept(
    std::uint64_t position, std::size_t drafts, std::uint32_t rows, std::uint32_t budget,
    bool prior_terminal, GdnWindowControl previous, Select select, DeviceWindowStops stop) {
    const auto limit = rows < budget ? rows : budget;
    const auto keep = prior_terminal ? 0U : static_cast<std::uint32_t>(
        greedy_verified_row_count(drafts, limit, select, stop));
    DeviceWindowAcceptPlan plan;
    plan.next_position = position + keep;
    plan.commit = recur::commit_gdn_slot_prefix(previous, keep);
    if (keep != 0U) {
        plan.accepted = keep - 1U;
        plan.next_input = select(keep - 1U).second;
        plan.terminal = keep == budget || stop(plan.next_input);
    }
    return plan;
}

// The outer scheduler can truncate or discard a prepared prefix. Its
// shorter commit takes precedence and invalidates the device continuation.
constexpr bool can_use_device_window_seed(const DeviceWindowAcceptPlan& plan, std::uint32_t keep) noexcept {
    return keep != 0U && keep == plan.commit.pending_rows && !plan.terminal;
}

} // namespace strix::spec

#undef STRIX_WINDOW_ACCEPT_HD
