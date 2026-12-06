#pragma once

#include <cstdint>
#include <string_view>

namespace strix::moe_core::h32 {

// Pack revision 1: a fixed diagonal sign matrix followed by the normalized
// Sylvester Hadamard matrix. Signs repeat in each contiguous K32 block.
inline constexpr std::uint32_t gguf_type = 201U;
inline constexpr std::uint32_t sign_mask = 0x6a09e667U;
inline constexpr unsigned width = 32U;
inline constexpr float norm = 0x1.6a09e6p-3F;
inline constexpr char metadata_key[] = "strix.expert_basis";
inline constexpr std::string_view version = "h32-iq4-nl-v1";

constexpr bool paired(std::uint32_t gate, std::uint32_t up, std::uint32_t down) noexcept {
    return gate == gguf_type && up == gguf_type && down == gguf_type;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr float sign(float value, unsigned lane) noexcept {
    return ((sign_mask >> lane) & 1U) ? -value : value;
}

// Low stages operate within each contiguous fragment. The backend supplies
// the exchange for stages that cross lanes.
template <unsigned Fragment, class Exchange>
#if defined(__HIPCC__)
__device__ inline __attribute__((always_inline))  // = __forceinline__, no runtime header
#elif defined(__CUDACC__)
__device__ __forceinline__
#else
inline
#endif
void butterfly_fragment(float (&values)[Fragment], unsigned first, Exchange exchange) {
    static_assert(Fragment && Fragment <= width && (Fragment & (Fragment - 1U)) == 0U);
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned j = 0; j < Fragment; ++j) values[j] = sign(values[j], first + j);
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned stride = 1U; stride < Fragment; stride *= 2U) {
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned j = 0; j < Fragment; ++j) {
            if (j & stride) continue;
            const float lo = values[j], hi = values[j + stride];
            values[j] = lo + hi;
            values[j + stride] = lo - hi;
        }
    }
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned stride = Fragment; stride < width; stride *= 2U) {
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned j = 0; j < Fragment; ++j) {
            const float peer = exchange(values[j], stride / Fragment);
            values[j] = (first & stride) ? peer - values[j] : values[j] + peer;
        }
    }
    for (auto& value : values) value *= norm;
}

} // namespace strix::moe_core::h32
