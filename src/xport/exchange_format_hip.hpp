#pragma once
// Device side of the TP2 exchange format (xport/exchange_format.hpp), HIP backend core: the pack body a producer /
// copy kernel runs and the widening loads the consumer uses.
#include <hip/hip_runtime.h>
#include "exchange_format.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::xport::hip {

// 8 binary32 -> 8 binary16 (RNE: v_cvt_f16_f32 in the default rounding mode). `overflow` is set when a finite input
// rounds to an infinity (|x| >= 65520): the exchange must then fail closed (the caller counts it).
__device__ inline uint4 pack_f16x8(const float4 a, const float4 b, bool& overflow) {
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    _Float16 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = static_cast<_Float16>(v[i]);
        overflow |= __builtin_isinf(static_cast<float>(h[i])) && !__builtin_isinf(v[i]) && v[i] == v[i];
    }
    uint4 out;
    __builtin_memcpy(&out, h, sizeof(out));
    return out;
}

// Eight BF16 values use the same vector transaction as binary16.
__device__ inline uint4 pack_bf16x8(const float4 a, const float4 b, bool& overflow) {
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    std::uint16_t h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto word = __float_as_uint(v[i]);
        h[i] = round_exchange_bf16(word);
        overflow |= exchange_bf16_overflow(word);
    }
    uint4 out;
    __builtin_memcpy(&out, h, sizeof(out));
    return out;
}

__device__ inline float widen_bf16(std::uint16_t word) {
    return numeric::bf16_bits::bf16_to_float(word);
}

__device__ inline void widen_bf16x8(const uint4 q, float* out) {
    std::uint16_t h[8];
    __builtin_memcpy(h, &q, sizeof(q));
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = widen_bf16(h[i]);
}

// 8 binary16 (one 16-byte load) -> 8 binary32, exact.
__device__ inline void widen_f16x8(const uint4 q, float* out) {
    _Float16 h[8];
    __builtin_memcpy(h, &q, sizeof(q));
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = static_cast<float>(h[i]);
}

__device__ inline float widen_f16(const void* base, std::size_t i) {
    return static_cast<float>(static_cast<const _Float16*>(base)[i]);
}

// Grid-stride pack of `elems` binary32 values (a multiple of 8, 16-byte aligned src / dst) into binary16; returns
// whether this thread saw an overflow (the caller reduces / counts).
template<ExchangeFormat Format>
__device__ inline bool pack_half_grid(void* dst, const float* src, std::size_t elems) {
    const std::size_t n8 = elems / 8, stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* s = reinterpret_cast<const float4*>(src);
    auto* d = static_cast<uint4*>(dst);
    bool overflow = false;
    static_assert(Format == ExchangeFormat::f16 || Format == ExchangeFormat::bf16);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += stride) {
        if constexpr (Format == ExchangeFormat::bf16) d[i] = pack_bf16x8(s[2 * i], s[2 * i + 1], overflow);
        else d[i] = pack_f16x8(s[2 * i], s[2 * i + 1], overflow);
    }
    return overflow;
}

// Sixteen adjacent lanes cover one scale group. Each lane owns an integral
// packet of bytes, so packs at every width need no overlapping stores.
template<unsigned Bits>
__device__ inline bool pack_block_grid(void* dst, const float* src, std::size_t elems) {
    using namespace dist::block_partials;
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x / kPackets;
    const unsigned packet = threadIdx.x % kPackets;
    const auto count = blocks(elems);
    bool invalid = false;
    for (std::size_t b = thread / kPackets; b < count; b += stride) {
        std::uint32_t words[kPacketValues], scale = 0;
        const auto first = b * kValues + packet * kPacketValues;
#pragma unroll
        for (unsigned i = 0; i < kPacketValues; ++i) {
            words[i] = first + i < elems ? float_word(src[first + i]) : 0U;
            const auto mag = magnitude(words[i]);
            invalid |= mag >= kInfinity;
            if (mag < kInfinity && mag > scale) scale = mag;
        }
#pragma unroll
        for (int step = static_cast<int>(kPackets) / 2; step != 0; step >>= 1) {
            const auto peer = __shfl_xor(scale, step, static_cast<int>(kPackets));
            if (peer > scale) scale = peer;
        }
        auto* block = static_cast<std::byte*>(dst) + b * kBlockBytes<Bits>;
        if (packet == 0) write_word<kScaleBytes>(block, scale);
        pack_packet<Bits>(block + kScaleBytes + packet * kPacketBytes<Bits>, words, scale);
    }
    return invalid;
}

template<unsigned Bits>
__device__ inline void widen_block_packet(const void* src, std::size_t packet, float* dst) {
    using namespace dist::block_partials;
    const auto* block = static_cast<const std::byte*>(src) + (packet / kPackets) * kBlockBytes<Bits>;
    unpack_packet<Bits>(block, static_cast<unsigned>(packet % kPackets), dst);
}

}  // namespace strix::xport::hip
