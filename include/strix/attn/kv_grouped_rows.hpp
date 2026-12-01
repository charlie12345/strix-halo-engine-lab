#pragma once

#include "strix/session/kv_row_codec.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KV_GROUPED_HD __host__ __device__
#else
#define STRIX_KV_GROUPED_HD
#endif

namespace strix::attn::kv_grouped_rows {

// One token and one plane. All head codes precede their group scales.
// Rows are padded to 16 bytes so a visit and its next row remain aligned.
struct Fp8 {
    static constexpr unsigned group = kv::row_codec::fp8_group;
    static constexpr kv::Form form = kv::Form::e4m3_e8m0_g32;
    static constexpr const char* identity = "kv-e4m3-e8m0-g32-token-rows-v1";

    unsigned width{};
    STRIX_KV_GROUPED_HD constexpr std::size_t stride() const {
        return (std::size_t{width} + width / group + 15U) & ~std::size_t{15U};
    }
    STRIX_KV_GROUPED_HD constexpr std::size_t offset(unsigned slot) const {
        return stride() * slot;
    }
    STRIX_KV_GROUPED_HD constexpr std::size_t scale_offset(unsigned column) const {
        return std::size_t{width} + column / group;
    }
    STRIX_KV_GROUPED_HD static inline std::uint16_t decode(std::uint8_t code, std::uint8_t scale) {
        namespace sf = weight::scalar_float;
        return sf::bf16_encode(sf::e4m3(code) * sf::e8m0(scale));
    }
};

}  // namespace strix::attn::kv_grouped_rows

#undef STRIX_KV_GROUPED_HD
