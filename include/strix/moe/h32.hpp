#pragma once

#include <cstdint>

namespace strix::moe_core::h32 {

// Pack revision 1: a fixed diagonal sign matrix followed by the normalized
// Sylvester Hadamard matrix. Signs repeat in each contiguous K32 block.
inline constexpr std::uint32_t gguf_type = 201U;
inline constexpr std::uint32_t sign_mask = 0x6a09e667U;
inline constexpr unsigned width = 32U;
inline constexpr float norm = 0x1.6a09e6p-3F;

constexpr bool paired(std::uint32_t gate, std::uint32_t up, std::uint32_t down) noexcept {
    return gate == gguf_type && up == gguf_type && down == gguf_type;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr float sign(float value, unsigned lane) noexcept {
    return ((sign_mask >> lane) & 1U) ? -value : value;
}

} // namespace strix::moe_core::h32
