#pragma once

#include "strix/env_flags.hpp"
#include "strix/spec/mtp/mtp_confidence_depth.hpp"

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
