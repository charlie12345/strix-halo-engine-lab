#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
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

// Background backfill of lazy lanes (STRIX_SERVE_KV_LAZY_BACKFILL, default on with lazy lanes). Without it a burst
// wider than the backed lanes allocates its new lanes synchronously inside that burst (grow_served_slots: every new
// lane's KV is allocated and populated before its request is admitted, the decode of every live lane waits). While
// the cohort runs at >= 3/4 of its backed lanes, the next geometric wave (as many again as are backed, never beyond
// the free unbacked lanes) is allocated off the owner thread, so the wider burst finds its lanes backed. Residency
// only: the lanes a request may use and every id are unchanged; unused backfilled lanes return through the idle hold,
// so the idle saving is unchanged. `backed` counts slot 0.
[[nodiscard]] inline std::uint32_t lazy_backfill_wave(std::uint32_t live, std::uint32_t backed,
                                                      std::uint32_t unbacked_free) {
    if (live == 0U || backed == 0U || unbacked_free == 0U) return 0U;
    if (std::uint64_t{live} * 4U < std::uint64_t{backed} * 3U) return 0U;
    return std::min(unbacked_free, backed);
}

// Backfill hysteresis. An idle release means the lanes backfilled ahead went unused for a whole hold: at a steady
// load the 3/4 rule would allocate the same wave again at once and the hold would return it again (an allocate/free
// cycle of the whole wave per hold period). After an idle release the next backfill therefore waits until the live
// count exceeds the peak seen since the last backfill started (the load the released lanes were not needed for),
// capped by the lanes still backed after the release (a load that fell from a higher peak re-arms once it again
// needs more than the kept lanes). Residency timing only: the burst path (grow_served_slots) still backs any lane a
// request needs.
class BackfillHysteresis {
public:
    void observe(std::uint32_t live) noexcept { peak_ = std::max(peak_, live); }
    void started(std::uint32_t live) noexcept { peak_ = live; }
    // `backed` counts the lanes still backed after the release (slot 0 included).
    void idle_released(std::uint32_t backed) noexcept {
        latched_ = true;
        ceiling_ = std::min(peak_, backed);
        peak_ = 0U;
    }
    // Observes `live`, then answers whether a backfill may start now (the latch clears once the load is new).
    [[nodiscard]] bool allows(std::uint32_t live) noexcept {
        observe(live);
        if (latched_ && live <= ceiling_) return false;
        latched_ = false;
        return true;
    }
    [[nodiscard]] bool latched() const noexcept { return latched_; }
    [[nodiscard]] std::uint32_t ceiling() const noexcept { return ceiling_; }

private:
    std::uint32_t peak_ = 0U;
    std::uint32_t ceiling_ = 0U;
    bool latched_ = false;
};

// One in-flight batch of lane preparations on a worker thread. The factory runs off the owner thread and may only
// allocate (no stream work, no shared mutable state: it reads values captured by the owner); it returns nullopt to
// stop the batch (the next lane does not fit). take() hands the finished items to the owner thread, which installs
// them between forwards. A runtime failure stops the batch and is kept in error(); any other exception is rethrown
// by take() on the owner thread. Destruction joins the worker; items not taken are freed on the destroying thread.
template <class Prepared>
class LaneBackfill {
public:
    using Factory = std::function<std::optional<Prepared>(std::uint32_t lane)>;

    LaneBackfill() = default;
    LaneBackfill(const LaneBackfill&) = delete;
    LaneBackfill& operator=(const LaneBackfill&) = delete;
    ~LaneBackfill() {
        if (worker_.joinable()) worker_.join();
    }

    [[nodiscard]] bool in_flight() const noexcept { return worker_.joinable(); }
    [[nodiscard]] bool finished() const noexcept { return in_flight() && done_.load(std::memory_order_acquire); }
    [[nodiscard]] bool covers(std::uint32_t lane) const {
        return in_flight() && std::ranges::find(lanes_, lane) != lanes_.end();
    }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }

    void start(std::vector<std::uint32_t> lanes, Factory factory) {
        if (worker_.joinable()) throw std::logic_error("lane backfill: a batch is already in flight");
        if (lanes.empty() || !factory) return;
        lanes_ = std::move(lanes);
        ready_.clear();
        error_.clear();
        failure_ = nullptr;
        done_.store(false, std::memory_order_release);
        worker_ = std::thread([this, factory = std::move(factory)] {
            for (const auto lane : lanes_) {
                try {
                    auto item = factory(lane);
                    if (!item) break;
                    ready_.push_back(std::move(*item));
                } catch (const std::runtime_error& ex) {
                    error_ = ex.what();
                    if (error_.empty()) error_ = "lane backfill failed";
                    break;
                } catch (...) {
                    failure_ = std::current_exception();
                    break;
                }
            }
            done_.store(true, std::memory_order_release);
        });
    }

    // The finished batch in lane order (the worker is joined). Without `wait`, an unfinished batch returns nothing.
    [[nodiscard]] std::vector<Prepared> take(bool wait) {
        if (!worker_.joinable() || (!wait && !done_.load(std::memory_order_acquire))) return {};
        worker_.join();
        lanes_.clear();
        if (failure_) {
            ready_.clear();
            std::rethrow_exception(std::exchange(failure_, nullptr));
        }
        return std::exchange(ready_, {});
    }

private:
    std::vector<std::uint32_t> lanes_;  // written by the owner before the worker starts, read-only meanwhile
    std::vector<Prepared> ready_;       // written by the worker only, read by the owner after the join
    std::string error_;
    std::exception_ptr failure_;
    std::atomic<bool> done_{true};
    std::thread worker_;
};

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
