#pragma once

#include "strix/spec/draft/draft_depth.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::spec {

inline constexpr char kAdaptiveDraftControl[] = "STRIX_SPEC_ADAPTIVE_DRAFT";

enum class DraftArmKind { other, block, sidecar };

// The counters are request-local. Weight each verified proposal equally and
// decay older rounds so a change in text can recover from a poor opening.
struct DraftAcceptance {
    void observe(std::uint32_t proposed, std::uint32_t accepted) noexcept {
        if (proposed == 0U) return;
        constexpr double decay = 0.875;
        tried = tried * decay + proposed;
        kept = kept * decay + std::min(proposed, accepted);
    }

    [[nodiscard]] double rate() const noexcept {
        constexpr double prior_weight = 4.0, prior_rate = 0.8;
        return (kept + prior_weight * prior_rate) / (tried + prior_weight);
    }

private:
    double tried = 0.0, kept = 0.0;
};

struct AdaptiveDraftPolicy {
    std::uint32_t block_rows = 0U;  // 0 keeps the incumbent policy
    std::uint64_t sidecar_from = 0U;
    std::vector<std::uint32_t> max_by_live;

    [[nodiscard]] bool enabled() const noexcept { return block_rows > 1U; }

    [[nodiscard]] std::string receipt() const {
        return enabled() ? "strix-adaptive-draft/v1 effective=auto block_rows=" + std::to_string(block_rows) +
            " sidecar_from=" + std::to_string(sidecar_from) : "strix-adaptive-draft/v1 effective=off";
    }

    [[nodiscard]] DraftArmKind arm(std::uint64_t position, bool block, bool sidecar) const noexcept {
        if (sidecar && (!block || (enabled() && position >= sidecar_from))) return DraftArmKind::sidecar;
        return block ? DraftArmKind::block : DraftArmKind::other;
    }

    [[nodiscard]] std::uint32_t depth(std::uint32_t room, std::uint32_t live,
                                      const DraftAcceptance& acceptance) const noexcept {
        if (!enabled() || room == 0U) return room;
        const auto cap = draft_depth_for_lanes(max_by_live, live, block_rows - 1U);
        if (cap == 0U) return 0U;
        constexpr double full_width_acceptance = 0.8;
        const auto fraction = std::min(1.0, acceptance.rate() / full_width_acceptance);
        const auto proposed = 1U + static_cast<std::uint32_t>(fraction * (cap - 1U) + 0.5);
        return std::min(room, proposed);
    }

    [[nodiscard]] std::uint32_t verify_rows(std::uint32_t rows, std::uint32_t live,
                                            const DraftAcceptance& acceptance) const noexcept {
        return rows == 0U ? 0U : 1U + depth(rows - 1U, live, acceptance);
    }
};

// Model bindings supply geometry and the already-resolved occupancy table.
[[nodiscard]] inline AdaptiveDraftPolicy resolve_adaptive_draft(std::string_view setting, bool fast_family,
    std::int64_t block_rows, std::int64_t sidecar_from, std::vector<std::uint32_t> max_by_live) {
    if (!setting.empty() && setting != "auto" && setting != "off")
        throw std::invalid_argument("STRIX_SPEC_ADAPTIVE_DRAFT requires auto or off");
    if (!fast_family || setting == "off" || block_rows == 0) return {};
    if (block_rows < 2 || block_rows > std::numeric_limits<std::uint32_t>::max() || sidecar_from <= 0)
        throw std::invalid_argument("invalid adaptive drafter descriptor");
    return {static_cast<std::uint32_t>(block_rows), static_cast<std::uint64_t>(sidecar_from), std::move(max_by_live)};
}

}  // namespace strix::spec
