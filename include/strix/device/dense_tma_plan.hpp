#pragma once

#include <cstdint>

namespace strix::device::dense_tma {

inline constexpr std::uint32_t alignment = 16;
inline constexpr std::uint32_t stage_columns = 128;
inline constexpr std::uint32_t packed_q8_stage_bytes = 4 * 34;
inline constexpr std::uint32_t shared_row_bytes = 144;

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::uint32_t weight_coordinate(std::uint32_t stage) {
    return stage * packed_q8_stage_bytes & ~(alignment - 1U);
}

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::uint32_t weight_shift(std::uint32_t stage) {
    return stage * packed_q8_stage_bytes & (alignment - 1U);
}

constexpr bool compatible(std::uint32_t width, std::uintptr_t weights, std::uintptr_t activations) {
    // The row strides (width bytes of A8 and width / 32 * 34 bytes of Q8_0) must both be 16-byte aligned.
    return width != 0U && width % 256U == 0U && weights != 0U && weights % alignment == 0U &&
           activations != 0U && activations % alignment == 0U;
}

}  // namespace strix::device::dense_tma
