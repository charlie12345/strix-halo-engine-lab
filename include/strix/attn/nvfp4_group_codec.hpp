#pragma once

#include "strix/weight/formats/scalar_float.hpp"

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_NVFP4_KV_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_NVFP4_KV_INLINE inline
#endif

namespace strix::attn::nvfp4_group {

namespace sf = weight::scalar_float;
inline constexpr unsigned width = 16U;

struct Pair {
    float low, high;
};

#if defined(__CUDA_ARCH__) && __CUDACC_VER_MAJOR__ >= 13 && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define STRIX_NVFP4_KV_NATIVE 1

__device__ __forceinline__ Pair from_half_pair(std::uint32_t pair) {
    Pair out{};
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
        : "=f"(out.low), "=f"(out.high) : "r"(pair));
    return out;
}
#endif

STRIX_NVFP4_KV_INLINE std::uint16_t pack_scales(Pair s) {
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint16_t bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bits) : "f"(s.low), "f"(s.high));
    return bits;
#else
    return static_cast<std::uint16_t>(sf::e4m3_encode(s.low) | (unsigned{sf::e4m3_encode(s.high)} << 8U));
#endif
}

STRIX_NVFP4_KV_INLINE Pair unpack_scales(std::uint16_t bits) {
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(bits));
    return from_half_pair(halves);
#else
    return {sf::e4m3(static_cast<std::uint8_t>(bits)), sf::e4m3(static_cast<std::uint8_t>(bits >> 8U))};
#endif
}

STRIX_NVFP4_KV_INLINE std::uint8_t pack_pair(Pair normalized) {
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint16_t bits;
    asm("{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, %2, %1; mov.b16 %0, {packed, 0}; }"
        : "=h"(bits) : "f"(normalized.low), "f"(normalized.high));
    return static_cast<std::uint8_t>(bits);
#else
    return static_cast<std::uint8_t>(sf::e2m1_encode(normalized.low) |
                                    (unsigned{sf::e2m1_encode(normalized.high)} << 4U));
#endif
}

STRIX_NVFP4_KV_INLINE Pair unpack_pair(std::uint8_t bits) {
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint32_t halves;
    asm("{ .reg .b8 packed, padding; mov.b16 {packed, padding}, %1; cvt.rn.f16x2.e2m1x2 %0, packed; }"
        : "=r"(halves) : "h"(static_cast<std::uint16_t>(bits)));
    return from_half_pair(halves);
#else
    return {sf::e2m1(static_cast<std::uint8_t>(bits & 15U)), sf::e2m1(static_cast<std::uint8_t>(bits >> 4U))};
#endif
}

STRIX_NVFP4_KV_INLINE std::uint32_t decode_bf16_pair(std::uint8_t bits, float scale) {
    const auto codes = unpack_pair(bits);
    const float low = codes.low * scale;
    const float high = codes.high * scale;
#if defined(STRIX_NVFP4_KV_NATIVE)
    std::uint32_t pairs;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pairs) : "f"(low), "f"(high));
    return pairs;
#else
    return std::uint32_t{sf::bf16_encode(low)} | (std::uint32_t{sf::bf16_encode(high)} << 16U);
#endif
}

STRIX_NVFP4_KV_INLINE Pair scale_candidates(float maximum) {
    return {maximum / 6.0F, maximum * 0.25F};
}

STRIX_NVFP4_KV_INLINE std::uint8_t quantize(Pair x, float scale) {
    if (scale == 0.0F) {
        // Preserve the sign of underflowed values without dividing by zero.
        return static_cast<std::uint8_t>(((sf::f2u(x.low) >> 28U) & 8U) |
                                        ((sf::f2u(x.high) >> 24U) & 128U));
    }
    return pack_pair({x.low / scale, x.high / scale});
}

STRIX_NVFP4_KV_INLINE float abs(float x) { return sf::u2f(sf::f2u(x) & 0x7fffffffU); }

STRIX_NVFP4_KV_INLINE float error(Pair x, std::uint8_t packed, float scale) {
    const auto codes = unpack_pair(packed);
    // Scale each contribution before summing so a finite BF16 row cannot
    // overflow the reducer even for inputs far above the E4M3 range.
    return abs(codes.low * scale - x.low) / float{width} +
           abs(codes.high * scale - x.high) / float{width};
}

}  // namespace strix::attn::nvfp4_group

#undef STRIX_NVFP4_KV_NATIVE
#undef STRIX_NVFP4_KV_INLINE
