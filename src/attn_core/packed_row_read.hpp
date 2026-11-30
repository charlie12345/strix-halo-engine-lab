#pragma once
// Vector read of a packed BF16 cache row whose width is narrower than the arithmetic width (Dim): eight BF16 columns per
// 16-byte load, columns at or past Width read +0. The same values the scalar per-column read returns, with one load
// instead of eight (the scalar form carried a per-element bound test and could not use the wide load).
// Needs: Width % 8 == 0 and 16-byte aligned row starts (row pitch in bytes % 16 == 0, 16-byte aligned base).
#include "strix/attn/decode_kv.hpp"

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PACKED_ROW_FN __host__ __device__ __forceinline__
#else
#define STRIX_PACKED_ROW_FN inline
#endif

namespace strix::attn_core::packed_row {

// out[i] = bf16 value of row[column + i] as float, 0.0F when column + i >= Width. column % 8 == 0.
template <unsigned Width>
STRIX_PACKED_ROW_FN void load8(const std::uint16_t* row, unsigned column, float* out) {
    static_assert(Width % 8U == 0U);
    if (column >= Width) {
        for (unsigned i = 0; i < 8U; ++i) out[i] = 0.0F;
        return;
    }
    std::uint32_t w[4];
    __builtin_memcpy(w, __builtin_assume_aligned(row + column, 16), sizeof w);  // host and device (std::memcpy is host-only under HIP)
    for (unsigned i = 0; i < 4U; ++i)
        attn::decode_kv::unpack16<attn::decode_kv::Word16::bf16>(w[i], out + 2U * i);
}

// The same eight columns kept as raw BF16 bits (0 = +0.0 past the width): widening them later (bits << 16) gives
// load8's floats exactly.
template <unsigned Width>
STRIX_PACKED_ROW_FN void load8_raw(const std::uint16_t* row, unsigned column, std::uint16_t* out) {
    static_assert(Width % 8U == 0U);
    if (column >= Width) {
        for (unsigned i = 0; i < 8U; ++i) out[i] = 0U;
        return;
    }
    __builtin_memcpy(out, __builtin_assume_aligned(row + column, 16), 8U * sizeof(std::uint16_t));  // as load8
}
}  // namespace strix::attn_core::packed_row
