#pragma once

#include <algorithm>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <map>
#include <span>
#include <vector>

namespace strix::spec {

inline constexpr std::size_t kAdaptiveDraftMinLanes = 8U;

// A logical depth buys a row in every live window. The physical limit
// applies to each whole window when the target stages several passes.
[[nodiscard]] constexpr std::uint32_t round_depth_limit(std::uint32_t width, std::uint32_t logical_rows,
                                                        std::uint32_t physical_rows) noexcept {
    if (width == 0U || logical_rows < width || physical_rows < 2U) return 0U;
    return std::min(logical_rows / width - 1U, physical_rows - 1U);
}

// One live width and context band. Each shape measures the whole cycle,
// including any extra target passes, draft catch-up and prefix commit.
class RoundDepth {
public:
    // Some resident targets can replay only particular physical widths.
    explicit RoundDepth(std::span<const std::uint32_t> drafts) {
        add(0U);
        for (const auto depth : drafts) add(depth);
        std::ranges::sort(arms_, {}, &Arm::depth);
    }

    RoundDepth(std::uint32_t cap, std::uint32_t one_pass) {
        add(0U);
        for (std::uint32_t k = 1U; k < cap; k *= 2U) {
            add(k);
            if (k > cap / 2U) break;
        }
        add(std::min(one_pass, cap));
        add(cap);
        std::ranges::sort(arms_, {}, &Arm::depth);
    }

    struct Choice {
        std::uint32_t depth;
        bool probe = false;
        double ms = 0.0;
        double gain = 0.0;
    };

    [[nodiscard]] Choice choose(bool probe, double min_gain = 1.0,
                                std::uint32_t cap = std::numeric_limits<std::uint32_t>::max(),
                                bool reprobe = true) const {
        const auto end = std::ranges::upper_bound(arms_, cap, {}, &Arm::depth);
        const Arm* best = &arms_.front();
        for (auto it = arms_.begin(); it != end; ++it) {
            const auto& arm = *it;
            if (arm.ms == 0.0) {
                if (probe) return {arm.depth, true};
                continue;
            }
            if (best->ms == 0.0 || (1.0 + arm.accepted) * best->ms > (1.0 + best->accepted) * arm.ms)
                best = &arm;
        }
        if (probe && reprobe && observations_ != 0U && observations_ % kReprobeRounds == 0U) {
            const auto count = static_cast<std::size_t>(end - arms_.begin());
            return {arms_[(observations_ / kReprobeRounds - 1U) % count].depth, true};
        }
        const auto plain = arms_.front().ms;
        const double gain = best->ms > 0.0 ? (1.0 + best->accepted) * plain / best->ms : 0.0;
        return gain >= min_gain ? Choice{best->depth, false, best->ms, gain} : Choice{0U, false, plain, 1.0};
    }

    // A calibration run measures each shape once and reuses the result for
    // this regime. Live periodic probes are unnecessary for offline receipts.
    [[nodiscard]] Choice choose_cached(bool probe) {
        if (settled_) return *settled_;
        const auto choice = choose(probe, 1.0, std::numeric_limits<std::uint32_t>::max(), false);
        if (probe && !choice.probe) settled_ = choice;
        return choice;
    }

    [[nodiscard]] bool settled() const noexcept { return settled_.has_value(); }

    void observe(std::uint32_t depth, double accepted_per_lane, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        auto& arm = *std::ranges::find(arms_, depth, &Arm::depth);
        const double weight = arm.ms > 0.0 ? 0.25 : 1.0;
        arm.ms += weight * (ms - arm.ms);
        arm.accepted += weight * (accepted_per_lane - arm.accepted);
        ++observations_;
    }

private:
    struct Arm {
        std::uint32_t depth;
        double ms = 0.0;
        double accepted = 0.0;
    };
    void add(std::uint32_t depth) {
        if (std::ranges::find(arms_, depth, &Arm::depth) == arms_.end()) arms_.push_back({depth});
    }

    static constexpr std::uint32_t kReprobeRounds = 32U;
    std::vector<Arm> arms_;
    std::uint64_t observations_ = 0U;
    std::optional<Choice> settled_;
};

// One live width and context band. The plain reference is shared across
// token grants. Drafted quotes also require the same requested work shape.
class MeasuredRoundDepth {
public:
    struct Shape {
        std::uint32_t depth = 0, draft_lanes = 0, draft_rows = 0;
        auto operator<=>(const Shape&) const = default;
    };
    struct Candidate {
        Shape shape;
        double expected = 0.0;
    };
    struct Choice {
        Shape shape;
        bool probe = false;
        double ms = 0.0, expected = 0.0, gain = 1.0;
        bool probe_price_limited = false;
    };

    [[nodiscard]] double plain_ms() const { return plain_ms_; }
    [[nodiscard]] bool has_draft_prices() const { return !drafts_.empty(); }

    // cold_probe: a frozen table without a plain price may still try the first
    // full-width shape on a scheduled probe round. The choice reads no clock.
    [[nodiscard]] Choice choose(std::uint32_t width, std::span<const Candidate> candidates, bool probe,
                                bool cold_probe = false) const {
        const double anchors = static_cast<double>(width);
        Choice best{{}, false, plain_ms_, anchors};
        if (plain_ms_ == 0.0) {
            if (!probe || !cold_probe) return best;
            for (const auto& candidate : candidates)
                if (candidate.shape.draft_lanes == width) return {candidate.shape, true, 0.0, candidate.expected, 0.0};
            return best;
        }
        // Use the cheapest full-width geometry as a price for trying more
        // work at the same width. Partial-width grants need their own quote.
        const auto first_layer = drafts_.find({1U, width, width});
        for (const auto& candidate : candidates) {
            const auto price = drafts_.find(candidate.shape);
            if (price == drafts_.end()) {
                if (!probe) continue;
                const double trial_ms = first_layer != drafts_.end() && candidate.shape.draft_lanes == width
                    ? first_layer->second.ms : 0.0;
                if (trial_ms != 0.0 && !wins(width, trial_ms, candidate.expected)) {
                    best.probe_price_limited = true;
                    continue;
                }
                return {candidate.shape, true, trial_ms, candidate.expected, 0.0};
            }
            const auto& measured = price->second;
            if (measured.draft_ms >= plain_ms_) continue;
            // Current lane histories can discount the yield measured for
            // this shape. They cannot promise more than it has committed.
            const double expected = std::min(candidate.expected, measured.committed);
            const double gain = plain_ms_ * expected / (anchors * measured.ms);
            if (gain > best.gain)
                best = {candidate.shape, false, measured.ms, expected, gain, best.probe_price_limited};
        }
        return best;
    }

    [[nodiscard]] bool wins(std::uint32_t width, double ms, double committed) const {
        return plain_ms_ > 0.0 && ms > 0.0 && plain_ms_ * committed > static_cast<double>(width) * ms;
    }

    void observe(const Shape& shape, double ms, double committed, double draft_ms = 0.0) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        if (shape.depth == 0U) {
            update(plain_ms_, ms);
            return;
        }
        auto& price = drafts_[shape];
        update(price.committed, committed);
        update(price.ms, ms);
        if (draft_ms > 0.0 && draft_ms <= ms) update(price.draft_ms, draft_ms);
    }

private:
    struct Price {
        double ms = 0.0, committed = 0.0, draft_ms = 0.0;
    };
    static void update(double& estimate, double sample) {
        estimate += (estimate > 0.0 ? 0.25 : 1.0) * (sample - estimate);
    }
    double plain_ms_ = 0.0;
    std::map<Shape, Price> drafts_;
};

// Pace cold shapes on the eligible decode rounds of this width.
class RoundProbeBackoff {
public:
    [[nodiscard]] bool ready() const { return step_ >= next_; }
    void advance() { ++step_; }
    void start() { next_ = step_ + spacing_; }
    void lost() {
        spacing_ = std::min(2U * spacing_, 128U);
        start();
    }
    void won() {
        spacing_ = kInitialSpacing;
        start();
    }

private:
    static constexpr unsigned kInitialSpacing = 8U;
    unsigned spacing_ = kInitialSpacing;
    std::uint64_t step_ = 0U, next_ = 0U;
};

struct MeasuredRoundWidth {
    std::map<std::size_t, MeasuredRoundDepth> contexts;
    RoundProbeBackoff probes;
    // A valid observation can close probing for the width across all request
    // shapes and context bands. Previously profitable shapes keep their own quote.
    bool draft_phase_limited = false;

    [[nodiscard]] bool probe_ready() const { return !draft_phase_limited && probes.ready(); }

    void observe(MeasuredRoundDepth& depth, std::uint32_t width, const MeasuredRoundDepth::Choice& choice,
                 double ms, double committed, double draft_ms, bool captured_verify) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        const bool phase_limit = choice.shape.depth != 0U && depth.plain_ms() > 0.0 &&
            draft_ms >= depth.plain_ms() && draft_ms <= ms;
        draft_phase_limited |= phase_limit;
        // The separately timed draft phase finished before verify's capture.
        if (captured_verify) return;
        // A cold probe ran before any plain price: it records its quote and
        // leaves the verdict to a probe that can be compared.
        if (choice.probe && depth.plain_ms() > 0.0) {
            if (!phase_limit && depth.wins(width, ms, committed)) probes.won();
            else probes.lost();
        }
        depth.observe(choice.shape, ms, committed, draft_ms);
    }
};

// The measured widths of one backend. Unfrozen, a round decides from and
// learns into the same entry. Frozen (FAST deterministic rounds), decisions
// read the table published at the last idle cohort and advance only its
// round counters; timed observations go to a learning copy that is
// published when no request is live. Geometry inside a busy period is then
// a function of the published table and the round state, never the clock.
template <class Key>
class MeasuredRoundTable {
public:
    explicit MeasuredRoundTable(bool frozen) noexcept : frozen_(frozen) {}

    [[nodiscard]] bool frozen() const noexcept { return frozen_; }
    [[nodiscard]] MeasuredRoundWidth& decide(const Key& key) { return published_[key]; }
    [[nodiscard]] MeasuredRoundWidth& learn(const Key& key) {
        if (!frozen_) return published_[key];
        dirty_ = true;
        auto [entry, added] = learning_.try_emplace(key);
        if (added) {
            const auto published = published_.find(key);
            if (published != published_.end()) entry->second = published->second;
        }
        return entry->second;
    }
    // Call only with no live request. Returns true when a new table took effect.
    bool publish() {
        if (!frozen_ || !dirty_) return false;
        published_ = learning_;
        dirty_ = false;
        return true;
    }

private:
    bool frozen_;
    bool dirty_ = false;
    std::map<Key, MeasuredRoundWidth> published_, learning_;
};

}  // namespace strix::spec
