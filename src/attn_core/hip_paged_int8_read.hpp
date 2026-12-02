#pragma once

#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/env_flags.hpp"

#include <cstdio>

namespace strix::attn_core::dense {

inline bool hip_paged_int8_read_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_PAGED_INT8_READ", true, EnvFlagMatch::exact);
    return enabled;
}

template <bool Packed, bool Paired>
inline void note_hip_paged_int8_read() {
    static const int receipt = std::fprintf(stderr,
        "strix-hip-paged-int8/v1 op=read attention=%s loader=%s event=enqueue\n",
        Packed ? "packed" : "dense", Paired ? "paired-bf16" : "generic");
    static_cast<void>(receipt);
}

// Resolve the FP32 scale and code base once per token/head/plane in packed
// decode. The BF16 rounding and exceptional values match the generic reader.
struct HipPagedInt8Head {
    using Layout = attn::kv_grouped_rows::Row<kv::Form::int8_token>;
    using Pair = std::uint32_t;
    const std::uint8_t* codes{};
    float scale{};

    __device__ __forceinline__ static HipPagedInt8Head bind(Layout layout, const std::uint8_t* row, unsigned head) {
        return row ? HipPagedInt8Head{layout.codes(row, head), *reinterpret_cast<const float*>(layout.scales(row, head))}
                   : HipPagedInt8Head{};
    }

    template <unsigned Byte>
    __device__ __forceinline__ float scaled(Pair codes4) const {
        const auto code = static_cast<std::int8_t>(codes4 >> (8U * Byte));
        return static_cast<float>(code) * scale;
    }

    __device__ __forceinline__ static Pair round_high(float x) {
        const auto u = __builtin_bit_cast(Pair, x);
        const auto rounded = u + 0x7fffU + ((u >> 16U) & 1U);
        return (u & 0x7fffffffU) > 0x7f800000U ? u | 0x00400000U : rounded;
    }

    template <unsigned Byte>
    __device__ __forceinline__ Pair pair(Pair codes4) const {
        const auto low = scaled<Byte>(codes4);
        const auto high = scaled<Byte + 1U>(codes4);
        return __builtin_amdgcn_perm(round_high(high), round_high(low), 0x07060302U);
    }

    template <class Vector>
    __device__ __forceinline__ Vector load(unsigned column) const {
        if (!codes) return Vector{};
        const auto packet = *reinterpret_cast<const std::uint64_t*>(codes + column);
        const auto lo = static_cast<Pair>(packet), hi = static_cast<Pair>(packet >> 32U);
        return Vector{pair<0U>(lo), pair<2U>(lo), pair<0U>(hi), pair<2U>(hi)};
    }
};

} // namespace strix::attn_core::dense
