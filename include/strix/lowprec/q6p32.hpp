#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/capability.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/scalar_float.hpp"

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

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_W6_VALUE_HD __host__ __device__ inline
#else
#define STRIX_W6_VALUE_HD inline
#endif

// A scalar reader only fetches the two code bytes that hold its element.
// The tile decoder still defines the bit fields inside those bytes.
STRIX_W6_VALUE_HD float scalar_value(const std::uint8_t* row, unsigned width, unsigned column) noexcept {
    const auto offset = q6p::block_offsets(width, column / 32U);
    const unsigned half = (column / 16U) % 2U;
    const unsigned element = column % 16U;
    const unsigned byte = element % 4U;
    const auto low = row[offset.qs + 8U * half + 4U * (element / 8U) + byte];
    const auto high = row[offset.qh + 4U * half + byte];
    const auto scale_bits = static_cast<std::uint16_t>(unsigned{row[offset.d]} | (unsigned{row[offset.d + 1U]} << 8U));
#if defined(__HIP_DEVICE_COMPILE__)
    const float scale = static_cast<float>(__builtin_bit_cast(_Float16, scale_bits));
#else
    const float scale = weight::ieee_half::decode(scale_bits);
#endif
    return weight::scalar_float::bf16_round(scale * static_cast<float>(q6p::tile_code(low, high, element - byte)));
}

#undef STRIX_W6_VALUE_HD

}  // namespace strix::lowprec::w6
