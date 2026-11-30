#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/capability.hpp"
#include "strix/q6p_registry.hpp"

#include <cstddef>
#include <limits>
#include <string_view>

namespace strix::lowprec::w6 {

inline constexpr std::string_view kProjectionIdentity = "draft-q6p32-bf16-wmma@1";
inline constexpr std::string_view kSelectorIdentity = "draft-selector-q6p32-bf16-wmma@1";
inline constexpr unsigned kMaxRows = 64U;

struct Options {
    bool layers = false;
    bool selector = false;
};

[[nodiscard]] constexpr Options resolve(profile::Name tier, bool layers, bool selector) noexcept {
    const bool enabled = tier == profile::Name::fast || tier == profile::Name::turbo;
    return {enabled && layers, enabled && selector};
}

[[nodiscard]] constexpr bool supports_wmma(DeviceCaps caps, bool compatible_layout) noexcept {
    return compatible_layout && caps.family == InstructionFamily::rdna_wmma && caps.supports(MatrixClass::bf16);
}

[[nodiscard]] constexpr bool rows_admitted(unsigned rows) noexcept { return rows >= 1U && rows <= kMaxRows; }

[[nodiscard]] constexpr bool selector_admitted(unsigned rank, float softcap, bool after_correction) noexcept {
    return rank != 0U && (softcap == 0.0F || after_correction);
}

[[nodiscard]] constexpr std::size_t storage_bytes(unsigned outputs, unsigned inputs) noexcept {
    if (outputs == 0U || inputs == 0U || inputs % 32U != 0U) return 0U;
    const auto row = static_cast<std::size_t>(q6p::q6p32_bytes(1U, inputs));
    return outputs <= std::numeric_limits<std::size_t>::max() / row ? outputs * row : 0U;
}

[[nodiscard]] constexpr bool matches(q6p::Tensor weights, unsigned outputs, unsigned inputs) noexcept {
    return weights.base && weights.kind == q6p::Kind::q6p32 && weights.rows == outputs && weights.cols == inputs &&
        storage_bytes(outputs, inputs) != 0U;
}

// The vocabulary can be a prefix of a target's padded head. The physical row
// stride depends only on K, so trimming the view shares every packed byte.
[[nodiscard]] constexpr q6p::Tensor output_prefix(q6p::Tensor weights, unsigned outputs, unsigned inputs) noexcept {
    if (outputs == 0U || outputs > weights.rows || !matches(weights, weights.rows, inputs)) return {};
    weights.rows = outputs;
    return weights;
}

}  // namespace strix::lowprec::w6
