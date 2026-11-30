#pragma once
// Routed experts resident by id over the ranks of a split-weight pass (host only, model- and vendor-agnostic).
// When the whole model does not fit one rank, every rank keeps a contiguous range of each MoE layer's expert ids (rank r:
// [first(r), end(r))) and computes exactly the selected slots whose expert it keeps. The slot rows travel unreduced and
// every rank combines all slots of a row in the one-rank order (strix/pair/split_plan.hpp Join::slots), so the joined
// rows are the one-rank rows bit for bit whatever the ranges are. The ranges follow each rank's read rate
// (tp::split_units over the bank). Origin: the expert-id residency of the deepseek41 expert server
// (strix/ds41_expert_rpc.hpp Residency: experts [first, end) per endpoint), here for the N ranks of one pass.
// How many of a row's slots a rank computes is decided by the route, not by the plan: for T distinct experts drawn
// uniformly from a bank of E, rank r's count is hypergeometric(E, count(r), T). expected_max2 prices the barrier that
// follows (the slower of two ranks) exactly over that count.
// Home: shared (host shared, pair facility). Bound by: strix/pair/split_plan.hpp (resident slot stages) and the ERNIE pair
// decode description (src/ernie/pair_plan.cpp). Host test: tests/pair_expert_residency_tests.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "strix/pair/column_split.hpp"

namespace strix::pair::experts {

class Residency {
public:
    Residency() = default;

    // `experts` ids of one bank over ranks in proportion to `rates` (tp::split_units: contiguous, rank order, each
    // finite rate > 0). A rank may keep no expert.
    [[nodiscard]] static Residency by_rates(std::uint32_t experts, std::span<const double> rates) {
        if (experts == 0U) throw std::invalid_argument("expert residency: empty bank");
        const auto shares = tp::split_units(experts, rates);
        std::vector<std::uint32_t> bounds;
        bounds.reserve(shares.size() + 1U);
        bounds.push_back(0U);
        for (const auto& s : shares) bounds.push_back(s.end);
        return from_bounds(std::move(bounds));
    }
    // Rank r keeps [bounds[r], bounds[r + 1]); bounds start at 0, never decrease and end at the bank size (> 0).
    [[nodiscard]] static Residency from_bounds(std::vector<std::uint32_t> bounds) {
        if (bounds.size() < 2U || bounds.front() != 0U || bounds.back() == 0U)
            throw std::invalid_argument("expert residency: bounds must run from 0 to the bank size over >= 1 rank");
        for (std::size_t i = 1; i < bounds.size(); ++i)
            if (bounds[i] < bounds[i - 1U]) throw std::invalid_argument("expert residency: bounds must not decrease");
        Residency r;
        r.bound_ = std::move(bounds);
        return r;
    }

    [[nodiscard]] std::uint32_t ranks() const noexcept {
        return bound_.empty() ? 0U : static_cast<std::uint32_t>(bound_.size() - 1U);
    }
    [[nodiscard]] std::uint32_t experts() const noexcept { return bound_.empty() ? 0U : bound_.back(); }
    [[nodiscard]] std::uint32_t first(std::uint32_t rank) const { return bound_.at(rank); }
    [[nodiscard]] std::uint32_t end(std::uint32_t rank) const { return bound_.at(std::size_t{rank} + 1U); }
    [[nodiscard]] std::uint32_t count(std::uint32_t rank) const { return end(rank) - first(rank); }
    [[nodiscard]] bool owns(std::uint32_t rank, std::uint32_t expert) const {
        return expert >= first(rank) && expert < end(rank);
    }
    // The rank that keeps `expert` (an id outside the bank throws).
    [[nodiscard]] std::uint32_t owner(std::uint32_t expert) const {
        if (expert >= experts()) throw std::out_of_range("expert residency: expert id outside the bank");
        const auto it = std::upper_bound(bound_.begin() + 1, bound_.end(), expert);
        return static_cast<std::uint32_t>(it - bound_.begin() - 1);
    }
    friend bool operator==(const Residency&, const Residency&) = default;

private:
    std::vector<std::uint32_t> bound_;
};

// The slots (r * top_k + k) of `ids` ([rows][top_k], row-major, any order within a row) whose expert `rank` keeps, in
// slot order: the rank's work list. Over all ranks the lists partition the slots.
[[nodiscard]] inline std::vector<std::uint32_t> owned_slots(const Residency& residency, std::uint32_t rank,
                                                            std::span<const std::uint32_t> ids, std::uint32_t top_k) {
    if (top_k == 0U || ids.size() % top_k != 0U) throw std::invalid_argument("expert residency: ids must be [rows][top_k]");
    if (rank >= residency.ranks()) throw std::out_of_range("expert residency: rank outside the residency");
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (residency.owner(ids[i]) == rank) out.push_back(static_cast<std::uint32_t>(i));
    return out;
}

// P(X = x) for X ~ hypergeometric: x of the `owned` experts among `draws` distinct experts of a bank of `experts`.
[[nodiscard]] inline double hypergeometric_pmf(std::uint32_t experts, std::uint32_t owned, std::uint32_t draws,
                                               std::uint32_t x) {
    if (owned > experts || draws > experts) throw std::invalid_argument("expert residency: draw exceeds the bank");
    if (x > owned || x > draws || draws - x > experts - owned) return 0.0;
    const auto lc = [](std::uint32_t n, std::uint32_t k) {
        return std::lgamma(static_cast<double>(n) + 1.0) - std::lgamma(static_cast<double>(k) + 1.0) -
               std::lgamma(static_cast<double>(n - k) + 1.0);
    };
    return std::exp(lc(owned, x) + lc(experts - owned, draws - x) - lc(experts, draws));
}

// E[max(time0(X), time1(draws - X))] for X ~ hypergeometric(experts, owned0, draws): the expected barrier after two ranks
// computed their resident slots (time_r(x) = that rank's segment time when it computes x slots; any callable).
template <class Time0, class Time1>
[[nodiscard]] double expected_max2(std::uint32_t experts, std::uint32_t owned0, std::uint32_t draws, Time0 time0,
                                   Time1 time1) {
    double e = 0.0, mass = 0.0;
    for (std::uint32_t x = 0; x <= draws; ++x) {
        const double p = hypergeometric_pmf(experts, owned0, draws, x);
        if (p == 0.0) continue;
        mass += p;
        e += p * std::max(static_cast<double>(time0(x)), static_cast<double>(time1(draws - x)));
    }
    return e / mass;  // mass == 1 up to rounding
}

}  // namespace strix::pair::experts
