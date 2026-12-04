#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::serve {

// Logical lane numbers survive both first-use allocation and idle eviction.
// Each committed owner has a stable address until its lane is evicted.
template <class Slot>
class ResidentLanePool {
public:
    void resize(std::size_t capacity) { slots_.resize(capacity); }
    [[nodiscard]] std::size_t size() const noexcept { return slots_.size(); }
    [[nodiscard]] Slot* get_if(std::size_t lane) const noexcept {
        return lane < slots_.size() ? slots_[lane].get() : nullptr;
    }
    [[nodiscard]] Slot* at(std::size_t lane) const {
        const auto* const entry = &slots_.at(lane);
        if (!*entry) throw std::logic_error("resident lane used before first prefill or restore");
        return entry->get();
    }
    [[nodiscard]] Slot* operator[](std::size_t lane) const { return at(lane); }
    [[nodiscard]] Slot* front() const { return at(0U); }

    template <class Allocate>
    bool ensure(std::size_t lane, Allocate allocate) {
        auto& slot = slots_.at(lane);
        if (slot) return false;
        slot = allocate();
        return true;
    }
    void evict(std::size_t lane) { slots_.at(lane).reset(); }

private:
    std::vector<std::unique_ptr<Slot>> slots_;
};

// The (slot, rows) served-window bindings the eager startup warm-up captures outside slot 0: rows outer from 2,
// slots inner from 1, at most `entries` keys. A lazy server warms the same keys when each slot first grows, so the
// set of replayable window graphs equals the eager server's and nothing is captured inside a decode step.
[[nodiscard]] inline std::vector<std::pair<std::uint32_t, std::uint32_t>> extra_window_prewarm_plan(
    std::uint32_t slots, std::uint32_t max_rows, std::uint32_t entries) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> plan;
    for (std::uint32_t rows = 2U; rows <= max_rows && plan.size() < entries; ++rows)
        for (std::uint32_t slot = 1U; slot < slots && plan.size() < entries; ++slot) plan.emplace_back(slot, rows);
    return plan;
}

// Lanes to back in one admission wave: the lanes this wave will use (demand), and at least as many again as are
// already backed (geometric growth: a burst of N costs one wave, staggered arrivals log2(N) waves), never beyond the
// free lanes. The result never depends on live width for ids: growth only adds memory, never changes a route.
[[nodiscard]] inline std::uint32_t lazy_growth_wave(std::uint32_t demand, std::uint32_t backed,
                                                    std::uint32_t unbacked_free) {
    if (demand == 0U || unbacked_free == 0U) return 0U;
    return std::min(unbacked_free, std::max(demand, backed));
}

// Idle-lane hysteresis for lazy resident lanes (STRIX_SERVE_KV_RELEASE_IDLE). A released lane stays backed for `hold`;
// only then may it be returned, oldest idle first, and never below `keep_warm` backed lanes (slot 0 included). Lane 0
// and live lanes are never candidates (a lane is marked only once the cohort released it, and unmarked when it is
// prepared again or evicted). Residency only: which lane serves a request, and so every id, is unchanged.
struct IdleLanePolicy {
    std::chrono::milliseconds hold{30000};
    std::uint32_t keep_warm = 8U;
};

class IdleLaneHold {
public:
    using Clock = std::chrono::steady_clock;

    void configure(std::uint32_t lanes, IdleLanePolicy policy) {
        policy_ = policy;
        idle_since_.assign(lanes, std::nullopt);
    }
    [[nodiscard]] const IdleLanePolicy& policy() const noexcept { return policy_; }
    void released(std::uint32_t lane, Clock::time_point now) {
        if (lane != 0U && lane < idle_since_.size() && !idle_since_[lane]) idle_since_[lane] = now;
    }
    void claimed(std::uint32_t lane) noexcept {
        if (lane < idle_since_.size()) idle_since_[lane].reset();
    }
    [[nodiscard]] bool idle(std::uint32_t lane) const noexcept {
        return lane < idle_since_.size() && idle_since_[lane].has_value();
    }
    // Lanes to return at `now`, oldest idle first; `backed` counts every backed lane (live, idle and slot 0).
    [[nodiscard]] std::vector<std::uint32_t> due(Clock::time_point now, std::uint32_t backed) const {
        std::vector<std::uint32_t> lanes;
        if (backed <= policy_.keep_warm) return lanes;
        for (std::uint32_t lane = 1U; lane < idle_since_.size(); ++lane)
            if (idle_since_[lane] && now - *idle_since_[lane] >= policy_.hold) lanes.push_back(lane);
        std::ranges::stable_sort(lanes, [&](std::uint32_t a, std::uint32_t b) { return *idle_since_[a] < *idle_since_[b]; });
        lanes.resize(std::min<std::size_t>(lanes.size(), backed - policy_.keep_warm));
        return lanes;
    }
    // Earliest instant a held lane becomes due (none while at or below keep_warm, or nothing is idle).
    [[nodiscard]] std::optional<Clock::time_point> next_due(std::uint32_t backed) const {
        std::optional<Clock::time_point> first;
        if (backed <= policy_.keep_warm) return first;
        for (std::uint32_t lane = 1U; lane < idle_since_.size(); ++lane)
            if (idle_since_[lane] && (!first || *idle_since_[lane] < *first)) first = idle_since_[lane];
        if (first) *first += policy_.hold;
        return first;
    }

private:
    IdleLanePolicy policy_{};
    std::vector<std::optional<Clock::time_point>> idle_since_;
};

}  // namespace strix::serve
