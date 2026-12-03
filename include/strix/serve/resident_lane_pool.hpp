#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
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

}  // namespace strix::serve
