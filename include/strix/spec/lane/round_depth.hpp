#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::spec {

inline constexpr std::size_t kAdaptiveDraftMinLanes = 8U;

// One live width and context band. Each shape measures the whole cycle,
// including any extra target passes, draft catch-up and prefix commit.
class RoundDepth {
public:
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

    [[nodiscard]] Choice choose(bool probe, double min_gain = 1.0) const {
        const Arm* best = &arms_.front();
        for (const auto& arm : arms_) {
            if (arm.ms == 0.0) {
                if (probe) return {arm.depth, true};
                continue;
            }
            if (best->ms == 0.0 || (1.0 + arm.accepted) * best->ms > (1.0 + best->accepted) * arm.ms)
                best = &arm;
        }
        if (probe && observations_ != 0U && observations_ % kReprobeRounds == 0U)
            return {arms_[(observations_ / kReprobeRounds - 1U) % arms_.size()].depth, true};
        const auto plain = arms_.front().ms;
        const double gain = best->ms > 0.0 ? (1.0 + best->accepted) * plain / best->ms : 0.0;
        return gain >= min_gain ? Choice{best->depth, false, best->ms, gain} : Choice{0U, false, plain, 1.0};
    }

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
};

}  // namespace strix::spec
