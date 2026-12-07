#pragma once

#include "strix/cohort_step_plan.hpp"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace strix::serve {

enum class CohortRegime { incumbent, speculative, batched, wide };

[[nodiscard]] constexpr std::string_view cohort_regime_name(CohortRegime regime) {
    switch (regime) {
    case CohortRegime::speculative: return "speculative";
    case CohortRegime::batched: return "batched";
    case CohortRegime::wide: return "wide";
    case CohortRegime::incumbent: break;
    }
    return "incumbent";
}

// A selected regime pads a round whose lanes carry no drafts (one row each) into one shared pass of R2 windows (row
// zero is the lane's serial row, the padding is never committed) instead of one serial forward per lane.
[[nodiscard]] constexpr bool cohort_regime_pads_plain(CohortRegime regime, std::size_t lanes) noexcept {
    return regime != CohortRegime::incumbent && lanes >= 2U;
}

// Off preserves the binding's existing policy. On is the forced measurement arm.
// Auto needs a paired cost for this exact live width, in ns per committed token.
class CohortRegimes {
public:
    static constexpr unsigned max_speculative = 8U;
    static constexpr unsigned max_batched = kCohortWidthLimits.front().max_sessions;
    static constexpr unsigned max_wide = kCohortWidthLimits.back().max_sessions;

    [[nodiscard]] static CohortRegimes resolve(std::string_view mode, std::string_view measured) {
        CohortRegimes result;
        if (mode.empty() || mode == "off") return result;
        if (mode == "on") {
            result.forced_ = true;
            return result;
        }
        if (mode != "auto") throw std::invalid_argument("STRIX_SERVE_COHORT_REGIMES expects off, on or auto");
        while (!measured.empty()) {
            const auto comma = measured.find(',');
            auto entry = measured.substr(0, comma);
            const auto width = parse_cost(field(entry));
            const auto incumbent = parse_cost(field(entry));
            const auto candidate = parse_cost(entry);
            if (width < 2U || width > max_wide || result.costs_[width].incumbent != 0U)
                throw std::invalid_argument("STRIX_SERVE_COHORT_REGIME_COSTS has a duplicate or unsupported width");
            result.costs_[width] = {incumbent, candidate};
            if (comma == std::string_view::npos) break;
            measured.remove_prefix(comma + 1U);
            if (measured.empty()) bad_costs();
        }
        return result;
    }

    [[nodiscard]] constexpr CohortRegime select(unsigned width) const noexcept {
        if (width < 2U || width > max_wide) return CohortRegime::incumbent;
        const auto cost = costs_[width];
        if (!forced_ && (cost.incumbent == 0U || cost.candidate >= cost.incumbent)) return CohortRegime::incumbent;
        if (width <= max_speculative) return CohortRegime::speculative;
        return width <= max_batched ? CohortRegime::batched : CohortRegime::wide;
    }

private:
    struct Cost {
        std::uint64_t incumbent = 0, candidate = 0;
    };

    [[noreturn]] static void bad_costs() {
        throw std::invalid_argument("STRIX_SERVE_COHORT_REGIME_COSTS expects width:incumbent_ns:candidate_ns entries");
    }

    static std::string_view field(std::string_view& entry) {
        const auto end = entry.find(':');
        if (end == std::string_view::npos) bad_costs();
        const auto value = entry.substr(0, end);
        entry.remove_prefix(end + 1U);
        return value;
    }

    static std::uint64_t parse_cost(std::string_view value) {
        if (value.empty()) bad_costs();
        std::uint64_t result = 0;
        const auto* last = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), last, result);
        if (parsed.ec != std::errc{} || parsed.ptr != last || result == 0U) bad_costs();
        return result;
    }

    bool forced_ = false;
    std::array<Cost, max_wide + 1U> costs_{};
};

}  // namespace strix::serve
