#pragma once

#include "strix/env_flags.hpp"
#include "strix/qpf2k_defaults.hpp"
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include "strix/levers.hpp"

namespace strix {

// An exact storage policy, independent of the prefill numerical identity.
constexpr bool compact_stage_images_requested(const char* value) noexcept {
    return !value || value[0] != '0';
}
inline bool compact_stage_images_enabled() {
    static const bool enabled = compact_stage_images_requested(::strix::levers::raw("STRIX_QPF2K_COMPACT_IMAGES")) &&
        compact_stage_images_requested(::strix::levers::raw("STRIX_QPF2K_DEFAULTS")) &&
        !(::strix::levers::raw("STRIX_BASELINE") && std::string_view(::strix::levers::raw("STRIX_BASELINE")) == "1");
    return enabled && !qpf2k::baseline;
}

// The input storage policy stays opt-in until the native QSA gates pass.
constexpr bool compact_qsa_inputs_requested(const char* value) noexcept {
    return value && std::string_view(value) == "1";
}
inline bool compact_qsa_inputs_enabled() {
    static const bool enabled = [] {
        const char* const baseline = envcfg::lookup_unrecorded("STRIX_BASELINE");
        return compact_qsa_inputs_requested(envcfg::lookup_unrecorded("STRIX_QPF2K_COMPACT_INPUTS")) &&
            compact_stage_images_requested(envcfg::lookup_unrecorded("STRIX_QPF2K_DEFAULTS")) &&
            !(baseline && std::string_view(baseline) == "1");
    }();
    return enabled && !qpf2k::baseline;
}

// Store the upper bits of an ALREADY rounded FP32 result. Do not use a hardware
// BF16 cast or round again: neither may replace the producer's NaN payload rules.
constexpr std::uint16_t compact_rounded_bits(std::uint32_t bits) noexcept {
    return static_cast<std::uint16_t>(bits >> 16U);
}
constexpr std::uint32_t widen_compact_bits(std::uint16_t bits) noexcept {
    return static_cast<std::uint32_t>(bits) << 16U;
}

} // namespace strix
