#pragma once

#include <hip/hip_runtime.h>
#include "strix/moe/h32.hpp"

namespace strix::moe_core::h32 {

// Each lane owns Fragment consecutive values. Higher butterfly strides
// exchange lanes and lower strides stay in the lane's registers.
template <unsigned Fragment>
__device__ __forceinline__ void butterfly(float (&v)[Fragment], unsigned first) {
    static_assert(Fragment == 1U || Fragment == 8U || Fragment == 16U);
#pragma unroll
    for (unsigned j = 0; j < Fragment; ++j) v[j] = sign(v[j], first + j);
#pragma unroll
    for (unsigned stride = 1U; stride < Fragment; stride *= 2U) {
#pragma unroll
        for (unsigned j = 0; j < Fragment; ++j) {
            if ((j & stride) == 0U) {
                const float lo = v[j], hi = v[j + stride];
                v[j] = lo + hi;
                v[j + stride] = lo - hi;
            }
        }
    }
#pragma unroll
    for (unsigned stride = Fragment; stride < width; stride *= 2U) {
#pragma unroll
        for (unsigned j = 0; j < Fragment; ++j) {
            const float peer = __shfl_xor(v[j], static_cast<int>(stride / Fragment), width);
            v[j] = (first & stride) ? peer - v[j] : v[j] + peer;
        }
    }
#pragma unroll
    for (unsigned j = 0; j < Fragment; ++j) v[j] *= norm;
}

__device__ __forceinline__ float lane_value(float value, unsigned feature) {
    float fragment[1]{value};
    butterfly(fragment, feature % width);
    return fragment[0];
}

} // namespace strix::moe_core::h32
