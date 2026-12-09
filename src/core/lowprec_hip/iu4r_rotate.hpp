#pragma once
// HIP body of the iu4r-h256-v1 input rotation (core/iu4r.hpp): x <- R x on one 256-block held by a 32-lane wave, lane l
// holding x[l * 8 + j], j = 0..7. The schedule is core::iu4r::rotate256_wave_schedule (signs, in-register strides
// 1, 2, 4, cross-lane strides 8 .. 128 by xor shuffles, then the exact 1/16), so every value is the same FP32 add or
// subtract of the same operands as the host reference: bitwise equal. Every lane of the wave must call it together.
// Home: shared (HIP backend core); any W4A16 rows consumer of a tiled_h256 copy binds it.
#include "core/iu4r.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace strix::core::iu4r {

__device__ __forceinline__ void rotate256_lane8(float (&x)[8], unsigned lane) {
    // Signs of this lane's 8 inputs: byte (lane % 4) of word lane / 4 (constant-indexed selects, no memory).
    const unsigned q = lane >> 2U;
    std::uint32_t word = kSignWords[0];
#pragma unroll
    for (unsigned i = 1U; i < 8U; ++i)
        if (q == i) word = kSignWords[i];
    const unsigned bits = (word >> ((lane & 3U) * 8U)) & 0xFFU;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j)
        if ((bits >> j) & 1U) x[j] = -x[j];
#pragma unroll
    for (unsigned s = 1U; s < 8U; s <<= 1U)
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j)
            if ((j & s) == 0U) {
                const float a = x[j], b = x[j + s];
                x[j] = a + b;
                x[j + s] = a - b;
            }
#pragma unroll
    for (unsigned m = 1U; m < 32U; m <<= 1U) {
        const bool upper = (lane & m) != 0U;
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const float other = __shfl_xor(x[j], static_cast<int>(m), 32);
            x[j] = upper ? other - x[j] : x[j] + other;
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) x[j] *= kScale;
}

}  // namespace strix::core::iu4r
