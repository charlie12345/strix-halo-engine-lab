#pragma once

#include "strix/env_flags.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::spec {

struct MtpDepthPolicy {
    std::uint32_t fixed_depth = 0;

    [[nodiscard]] constexpr bool fixed() const noexcept { return fixed_depth != 0; }

    [[nodiscard]] constexpr std::uint32_t cap(std::uint32_t limit) const noexcept {
        return fixed() ? std::min(fixed_depth, limit) : limit;
    }

    [[nodiscard]] constexpr bool needs_step_reply(std::uint32_t submitted, std::uint32_t depth,
                                                  bool has_cut) const noexcept {
        return !fixed() && submitted < depth && has_cut;
    }
};

inline constexpr char mtp_depth_policy_env[] = "STRIX_MTP_DEPTH_POLICY";

// The draft depth the production bundle passes for a target with a default depth cap (0: keep the bundle's
// depth and window set). An explicit STRIX_MTP_PROFILE_DRAFT_DEPTH=1..7 wins and =adaptive drops the cap; otherwise
// a fixed depth policy replaces the target default, so fixed:N alone drafts N tokens instead of being clipped to the
// target's capped default by MtpDepthPolicy::cap. The window holds depth+1 rows, so depth stops at 7 (8 rows).
[[nodiscard]] constexpr std::uint32_t bundle_draft_depth(std::uint32_t target_default, bool profile_adaptive,
                                                         std::uint32_t profile_depth, MtpDepthPolicy policy) noexcept {
    if (!target_default || profile_adaptive) return 0;
    if (profile_depth) return profile_depth;
    if (policy.fixed()) return std::min<std::uint32_t>(policy.fixed_depth, 7U);
    return target_default;
}

// Default of STRIX_MTP_DEVICE_HANDOFF. A fixed-depth chain takes no per-step reply, and with the reconciliation's
// teacher rows left queued behind the next draft chain (same launches, same stream order) a cycle's host waits
// are the chain finish and the verify window only. An explicit STRIX_MTP_DEVICE_HANDOFF=0|1 still wins.
[[nodiscard]] constexpr bool device_handoff_default(MtpDepthPolicy policy) noexcept { return policy.fixed(); }

[[nodiscard]] inline MtpDepthPolicy parse_mtp_depth_policy(std::string_view value) {
    if (value.empty() || value == "adaptive") return {};
    constexpr std::string_view prefix = "fixed:";
    if (value.starts_with(prefix) && value.size() == prefix.size() + 1U &&
        value.back() >= '1' && value.back() <= '8')
        return {static_cast<std::uint32_t>(value.back() - '0')};
    throw std::invalid_argument(std::string(mtp_depth_policy_env) + "=" + std::string(value) +
                                ": expected adaptive or fixed:1 through fixed:8");
}

[[nodiscard]] inline MtpDepthPolicy configured_mtp_depth_policy() {
    static const auto policy = [] {
        const char* raw = envcfg::lookup_unrecorded(mtp_depth_policy_env);
        const auto result = parse_mtp_depth_policy(raw ? raw : "");
        envcfg::record(mtp_depth_policy_env, raw, result.fixed() ? raw : "adaptive");
        return result;
    }();
    return policy;
}

}  // namespace strix::spec
