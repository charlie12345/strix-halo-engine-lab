#pragma once

#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/spec/lane/round_depth.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::serve {

[[nodiscard]] constexpr std::uint32_t padded_verify_width(std::uint32_t active, std::uint32_t capacity) noexcept;

[[nodiscard]] inline bool dynamic_draft_depth_enabled(bool default_on = true) {
    return envcfg::flag("STRIX_SERVE_DYNAMIC_DRAFT_DEPTH", default_on);
}

[[nodiscard]] inline bool resident_round_inputs_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_RESIDENT_ROUND_INPUTS", true, EnvFlagMatch::exact);
    return enabled;
}

// Resident offers share one physical forward. Reserve every anchor before
// testing whether the already-priced draft grants fit that forward.
[[nodiscard]] constexpr bool resident_round_fits(std::span<const std::uint32_t> rooms,
                                                  std::uint32_t physical_rows) noexcept {
    if (rooms.size() > physical_rows) return false;
    auto spare = physical_rows - static_cast<std::uint32_t>(rooms.size());
    for (const auto depth : rooms) {
        if (depth > spare) return false;
        spare -= depth;
    }
    return true;
}

// A pending proposal is an upper bound. The scheduler can spend a prefix
// of it this step while the drafter plans the full requested K for the next.
[[nodiscard]] constexpr std::uint32_t resident_proposal_depth(std::uint32_t requested,
                                                              std::uint32_t prepared) noexcept {
    return std::min(requested, prepared);
}

struct ProposalDepthLane {
    std::span<const double> tried;
    std::span<const double> kept;
    std::uint32_t last_depth = 0;
};

[[nodiscard]] inline double proposal_depth_acceptance(const ProposalDepthLane& lane, std::size_t depth,
                                                      double prior, double weight) noexcept {
    return depth < lane.tried.size() ? (lane.kept[depth] + weight * prior) / (lane.tried[depth] + weight) : prior;
}

struct ProposalPrefixEstimate {
    std::uint32_t depth = 0;
    double accepted = 0.0;
};

// Stop at the first consistently poor prefix. Unobserved tails can still
// enter a priced round, but a lane that keeps rejecting its first draft
// consumes only its anchor until the next request.
[[nodiscard]] inline ProposalPrefixEstimate measured_proposal_prefix(const ProposalDepthLane& lane, std::uint32_t room,
                                                                      double prior, double weight) noexcept {
    ProposalPrefixEstimate prefix;
    double measured = 1.0, estimated = 1.0;
    while (prefix.depth < room) {
        const auto d = prefix.depth;
        if (d < lane.tried.size() && lane.tried[d] >= 2.0) {
            measured *= lane.kept[d] / lane.tried[d];
            if (measured < 0.25) break;
        }
        estimated *= proposal_depth_acceptance(lane, d, prior, weight);
        prefix.accepted += estimated;
        ++prefix.depth;
    }
    return prefix;
}

// Each lane's acceptance is conditional on reaching that depth. Keep the
// history responsive to changes in the request without aging unobserved tails.
inline void observe_proposal_depth(double& tried, double& kept, bool accepted, bool after_plain) noexcept {
    if (after_plain && accepted && tried > 1.0) {
        kept /= tried;
        tried = 1.0;
    } else if (tried >= 16.0) {
        tried *= 0.5;
        kept *= 0.5;
    }
    tried += 1.0;
    kept += accepted ? 1.0 : 0.0;
}

// A resident verify pass never splits a lane's window. Uniform windows
// have an exact packing count. For ragged windows, a closed next-fit pass
// has fewer free rows than the largest window. Price that bound even when
// another order would pack better.
[[nodiscard]] constexpr std::uint32_t round_verify_pass_bound(
    std::uint32_t width, const spec::MeasuredRoundDepth::Shape& shape, std::uint32_t physical) noexcept {
    if (width == 0U || physical <= shape.depth) return 0U;
    const auto rows = width + shape.draft_rows;
    if (rows <= physical) return 1U;
    const auto window = shape.depth + 1U;
    const bool uniform = shape.draft_lanes == width && shape.draft_rows == std::uint64_t{width} * shape.depth;
    const auto per_pass = uniform ? physical / window : physical - shape.depth;
    return 1U + ((uniform ? width : rows) - 1U) / per_pass;
}

// Price the physical row classes of a uniform split. For ragged splits
// the pass bound also bounds padding at one full bucket per pass.
[[nodiscard]] constexpr std::uint32_t round_verify_physical_rows(
    std::uint32_t width, const spec::MeasuredRoundDepth::Shape& shape,
    std::uint32_t capacity, std::uint32_t passes) noexcept {
    if (passes == 0U) return 0U;
    if (passes == 1U) return padded_verify_width(width + shape.draft_rows, capacity);
    if (shape.draft_lanes != width || shape.draft_rows != std::uint64_t{width} * shape.depth)
        return passes * capacity;
    const auto window = shape.depth + 1U;
    const auto lanes_per_pass = capacity / window;
    const auto tail = width - (passes - 1U) * lanes_per_pass;
    return (passes - 1U) * padded_verify_width(lanes_per_pass * window, capacity) +
        padded_verify_width(tail * window, capacity);
}

struct RoundWorkQuote {
    std::uint32_t depth, verify_rows, verify_passes;
    double ms;
};

struct MeasuredRoundWorkBand {
    double plain_ms = 0.0;
    std::span<const RoundWorkQuote> drafts{};
};

[[nodiscard]] inline double plain_round_work_ms(const CycleCost& prior, std::uint32_t width,
                                                 std::uint32_t passes) noexcept {
    return prior.fixed_ms * passes + (prior.row_ms + prior.lane_ms) * width;
}

// Price deterministic work with the configured coefficients. The marginal
// cost of a speculative verify row can differ from that of a plain anchor.
// Planned and previously executed physical rows bound the target work.
// A measured band prices the entire cycle, including proposal and commit.
[[nodiscard]] inline spec::MeasuredRoundDepth::Choice choose_round_work(
    const spec::RoundWorkHistory& history, const CycleCost& prior,
    std::uint32_t width, std::uint32_t plain_passes,
    std::span<const spec::MeasuredRoundDepth::Candidate> candidates, bool retry, double verify_row_ms = 0.0,
    const MeasuredRoundWorkBand* measured = nullptr) {
    const auto anchors = static_cast<double>(width);
    const double plain = measured ? measured->plain_ms : plain_round_work_ms(prior, width, plain_passes);
    spec::MeasuredRoundDepth::Choice best{{}, false, plain, anchors};
    if (!(plain > 0.0)) return best;
    auto probe = best;
    for (const auto& candidate : candidates) {
        if (candidate.verify_passes == 0U) continue;
        const auto& shape = candidate.shape;
        const auto quote = history.quote(shape);
        const auto passes = std::max(candidate.verify_passes, quote.verify_passes);
        const auto physical_rows = std::max({width + shape.draft_rows, candidate.verify_rows,
            candidate.verify_rows != 0U || verify_row_ms > 0.0 || measured ? quote.verify_rows : 0U});
        double cost;
        if (measured) {
            const auto price = std::ranges::find(measured->drafts, shape.depth, &RoundWorkQuote::depth);
            if (price == measured->drafts.end() || physical_rows > price->verify_rows ||
                passes > price->verify_passes) continue;
            cost = price->ms;
        } else {
            const auto extra_row_ms = verify_row_ms > 0.0 ? verify_row_ms : prior.row_ms;
            const double row_cost = verify_row_ms > 0.0
                ? prior.row_ms * anchors + extra_row_ms * (physical_rows - width)
                : prior.row_ms * physical_rows;
            cost = prior.fixed_ms * passes + prior.lane_ms * anchors +
                row_cost + prior.draft_fixed_ms + prior.draft_row_ms * shape.draft_rows;
        }
        if (!(cost > 0.0) || !(plain * candidate.expected > anchors * cost)) continue;
        const double local = candidate.expected - anchors;
        // Two prior rounds keep very short previous periods from dominating
        // the acceptance already seen by this request.
        const double expected = anchors + std::min(local, (static_cast<double>(quote.accepted) + 2.0 * local) /
                                                          (static_cast<double>(quote.rounds) + 2.0));
        const double gain = plain * expected / (anchors * cost);
        if (gain > best.gain) best = {shape, false, cost, expected, gain};
        const double local_gain = plain * candidate.expected / (anchors * cost);
        if (retry && quote.rounds != 0U && local_gain > probe.gain)
            probe = {shape, true, cost, candidate.expected, local_gain};
    }
    return best.shape.depth == 0U && probe.probe ? probe : best;
}

// Price the complete target round over all active anchors before invoking
// the drafter. Reuse the same prefix solver that prices actual verify rows.
class ProposalDepthPlanner {
public:
    void plan(std::span<std::uint32_t> rooms, std::span<const ProposalDepthLane> lanes,
              std::uint32_t spare, std::uint64_t round, const CycleCost& cost,
              double prior, double prior_weight) {
        if (rooms.empty()) return;
        std::size_t entries = 0;
        for (const auto room : rooms) entries += std::size_t{room} + 1U;
        probabilities_.resize(entries);
        demands_.resize(rooms.size());
        const auto cadence = std::max<std::size_t>(1U, 16U / rooms.size());
        const auto probe = (round / cadence) % rooms.size();
        const auto weight = std::max(1.0, prior_weight);
        std::size_t offset = 0;
        auto unreserved = spare;
        for (std::size_t at = 0; at < rooms.size(); ++at) {
            const auto i = (probe + at) % rooms.size();
            const auto room = rooms[i];
            const auto& lane = lanes[i];
            auto probs = std::span(probabilities_).subspan(offset, std::size_t{room} + 1U);
            probs[0] = 1.0F;
            for (std::uint32_t d = 0; d < room; ++d)
                probs[d + 1U] = static_cast<float>(proposal_depth_acceptance(lane, d, prior, weight));
            offset += probs.size();
            // A rotating probe buys the next unmeasured prefix when the
            // current estimates would otherwise keep a lane shallow.
            const auto retry = i == probe && round % cadence == 0U ? lane.last_depth + 1U : 0U;
            // Give cold lanes a short warm-up while their first draft succeeds.
            const bool warm = !lane.tried.empty() && lane.tried[0] < 4.0 && lane.tried[0] == lane.kept[0];
            const auto required = std::min({room, unreserved, std::max(retry, warm ? 1U : 0U)});
            unreserved -= required;
            demands_[i] = {.lane = static_cast<std::uint32_t>(i), .remaining_tokens = room + 1U,
                .min_rows = required + 1U, .max_rows = room + 1U, .accept = probs};
        }
        RowLimits limits;
        limits.rows_per_forward = static_cast<std::uint32_t>(rooms.size()) + spare;
        const auto& rows = planner_.plan(demands_, cost, limits, prior).rows;
        for (std::size_t i = 0; i < rooms.size(); ++i) rooms[i] = rows[i] - 1U;
    }

private:
    RowPlanner planner_;
    std::vector<LaneDemand> demands_;
    std::vector<float> probabilities_;
};

[[nodiscard]] inline bool dense_verify_buckets_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_DENSE_VERIFY_BUCKETS", true);
    return enabled;
}

// Only bindings that mask padding and preserve per-row arithmetic use this ladder.
[[nodiscard]] constexpr std::uint32_t padded_verify_width(std::uint32_t active, std::uint32_t capacity) noexcept {
    constexpr std::array widths{1U, 2U, 4U, 8U, 16U, 32U, 48U, 64U, 96U, 128U,
                                192U, 256U, 384U, 512U, 768U, exec::kCohortTableMaxRows};
    capacity = std::min(capacity, exec::kCohortTableMaxRows);
    if (active == 0U || active > capacity) return 0U;
    const auto bucket = *std::lower_bound(widths.begin(), widths.end(), active);
    // At a non-class capacity, keep the same unpadded replay as other cohort forwards.
    return bucket <= capacity ? bucket : active;
}

}  // namespace strix::serve
