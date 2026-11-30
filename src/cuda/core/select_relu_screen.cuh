#pragma once

#include "attn_core/relu_score_interval.hpp"
#include "cuda/core/select_score.cuh"
#include "cuda/core/select_rows.hpp"

namespace strix::cuda::core::select {
namespace detail {

namespace interval = attn_core::relu_interval;
inline constexpr unsigned screen_threads = 128;

__global__ void pack_relu_vectors(const float* input, unsigned count, interval::Vector* output) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned index = blockIdx.x * (screen_threads / 32U) + threadIdx.x / 32U;
    if (index >= count) return;
    constexpr unsigned mask = 0xffffffffU;
    const float infinity = __uint_as_float(0x7f800000U);
    auto& packed = output[index];
    const float* src = input + std::size_t{index} * interval::dimensions + 4U * lane;
    float values[4], maximum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        values[i] = src[i];
        const float magnitude = fabsf(values[i]);
        maximum = fmaxf(maximum, isfinite(magnitude) ? magnitude : infinity);
    }
    for (unsigned d = 16U; d; d /= 2U) maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, d));
    // This range keeps scaled integer products and all finite bounds away from overflow.
    if (maximum > 0x1p40F) {
        if (lane == 0) packed.scale = 0.0F;
        return;
    }
    int exponent;
    frexpf(fmaxf(maximum, 0x1p-40F), &exponent);
    const float scale = ldexpf(1.0F, exponent - 7);
    const float inv = ldexpf(1.0F, 7 - exponent);
    unsigned codes = 0;
    float absolute_sum = 0.0F, residual_sum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const int code = max(-127, min(127, __float2int_rn(values[i] * inv)));
        codes |= (static_cast<unsigned>(code) & 255U) << (8U * i);
        absolute_sum += fabsf(values[i]);
        residual_sum += fabsf(__fsub_rn(values[i], static_cast<float>(code) * scale));
    }
    packed.codes[lane] = codes;
    for (unsigned d = 16U; d; d /= 2U) {
        absolute_sum += __shfl_xor_sync(mask, absolute_sum, d);
        residual_sum += __shfl_xor_sync(mask, residual_sum, d);
    }
    if (lane == 0) {
        packed.scale = scale;
        packed.maximum = maximum;
        packed.absolute_sum = absolute_sum;
        packed.residual_sum = residual_sum;
    }
}

template <bool Rescore>
__global__ void screen_relu_scores(AffineRows rows, ScoreSpec spec, const interval::Vector* queries,
                                  const interval::Vector* keys, const unsigned* cutoffs) {
    VisibleRow row;
    if (!rows.load(blockIdx.y, row)) return;
    const auto input = row.score(spec.block_width);
    const unsigned i = blockIdx.x * screen_threads + threadIdx.x;
    if (input.visible <= spec.top_k || i >= input.visible) return;
    if constexpr (Rescore) {
        if (!interval::rescore(__float_as_uint(input.scores[i]), cutoffs[blockIdx.y])) {
            input.scores[i] = __uint_as_float(0xff800000U);
            return;
        }
        const float* key = input.keys + std::size_t{i} * interval::dimensions;
        float value = 0.0F;
#pragma unroll
        for (unsigned h = 0; h < interval::heads; ++h) {
            const float dot = tree_dot<true>(input.query + h * interval::dimensions,
                                            [&](unsigned d) { return key[d]; });
            value = __fadd_rn(value, fmaxf(0.0F, dot));
        }
        input.scores[i] = __fdiv_rn(value, __fsqrt_rn(static_cast<float>(interval::dimensions)));
    } else {
        const auto* q = queries + blockIdx.y * interval::heads;
        const auto& k = keys[i];
        constexpr unsigned unknown = 0x7f800000U;
        if (k.scale == 0.0F) {
            input.scores[i] = __uint_as_float(unknown);
            return;
        }
        float lower = 0.0F, upper = 0.0F;
#pragma unroll
        for (unsigned h = 0; h < interval::heads; ++h) {
            if (q[h].scale == 0.0F) {
                input.scores[i] = __uint_as_float(unknown);
                return;
            }
            int dot = 0;
#pragma unroll 4
            for (unsigned w = 0; w < interval::words; ++w)
                dot = __dp4a(static_cast<int>(q[h].codes[w]), static_cast<int>(k.codes[w]), dot);
            const auto bounds = interval::dot(dot, q[h], k);
            lower += bounds.lower;
            upper += bounds.upper;
        }
        constexpr float margin = 0x1p-15F;
        const float dimension = __fsqrt_rn(static_cast<float>(interval::dimensions));
        lower = fmaxf(0.0F, (lower * (1.0F - margin) - 0x1p-110F) / dimension);
        upper = (upper * (1.0F + margin) + 0x1p-110F) / dimension;
        input.scores[i] = __uint_as_float(interval::pack(__float_as_uint(lower), __float_as_uint(upper)));
    }
}

__global__ void screen_relu_cutoffs(AffineRows rows, ScoreSpec spec, unsigned* cutoff) {
    VisibleRow row;
    if (!rows.load(blockIdx.x, row)) return;
    const auto input = row.score(spec.block_width);
    if (input.visible <= spec.top_k) return;
    __shared__ unsigned histogram[256], prefix;
    unsigned remaining = spec.top_k;
    unsigned selected = 0;
    for (unsigned pass = 0; pass < 2U; ++pass) {
        const unsigned shift = pass == 0 ? 8U : 0U;
        histogram[threadIdx.x] = 0;
        __syncthreads();
        for (unsigned i = threadIdx.x; i < input.visible; i += pick_threads) {
            const unsigned lower = interval::lower(__float_as_uint(input.scores[i]));
            if (shift != 0 || (lower >> 8U) == selected)
                atomicAdd(&histogram[(lower >> shift) & 255U], 1U);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (unsigned bin = 256; bin != 0; --bin) {
                if (histogram[bin - 1U] >= remaining) {
                    prefix = (selected << 8U) | (bin - 1U);
                    break;
                }
                remaining -= histogram[bin - 1U];
            }
        }
        __syncthreads();
        selected = prefix;
        __syncthreads();
    }
    if (threadIdx.x == 0) cutoff[blockIdx.x] = selected;
}

} // namespace detail

[[nodiscard]] constexpr std::size_t screened_score_bytes(unsigned count, unsigned groups) {
    const auto vectors = std::size_t{count} * detail::interval::heads + groups;
    return vectors * sizeof(detail::interval::Vector) + std::size_t{count} * sizeof(unsigned);
}

// Workspace may alias a later attention scratch image. The scores of pruned
// groups are invalidated, so this entry is for use immediately before pick.
inline cudaError_t enqueue_screened_scores(AffineRows rows, unsigned count, unsigned groups, ScoreSpec spec,
                                           void* scratch, std::size_t bytes, cudaStream_t stream) {
    using namespace detail;
    constexpr unsigned warps = screen_threads / 32U;
    const auto query_heads = std::size_t{count} * interval::heads;
    if (!count || count > 65535U || groups <= spec.top_k || !spec.top_k || !spec.block_width ||
        spec.dim != interval::dimensions || spec.heads != interval::heads ||
        rows.stride.query != interval::heads * interval::dimensions || rows.stride.scores < groups ||
        !rows.base.query || !rows.base.keys || !rows.base.scores || !scratch || bytes < screened_score_bytes(count, groups))
        return cudaErrorInvalidValue;
    auto* queries = static_cast<interval::Vector*>(scratch);
    auto* keys = queries + query_heads;
    auto* cutoff = reinterpret_cast<unsigned*>(keys + groups);
    const auto qheads = static_cast<unsigned>(query_heads);
    pack_relu_vectors<<<(qheads + warps - 1U) / warps, screen_threads, 0, stream>>>(rows.base.query, qheads, queries);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    pack_relu_vectors<<<(groups + warps - 1U) / warps, screen_threads, 0, stream>>>(rows.base.keys, groups, keys);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    const dim3 grid(1U + (groups - 1U) / screen_threads, count);
    screen_relu_scores<false><<<grid, screen_threads, 0, stream>>>(rows, spec, queries, keys, nullptr);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    screen_relu_cutoffs<<<count, pick_threads, 0, stream>>>(rows, spec, cutoff);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    screen_relu_scores<true><<<grid, screen_threads, 0, stream>>>(rows, spec, nullptr, nullptr, cutoff);
    return cudaGetLastError();
}

} // namespace strix::cuda::core::select
