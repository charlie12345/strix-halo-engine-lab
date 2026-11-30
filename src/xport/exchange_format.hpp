#pragma once
// TP2 exchange format (shared by every pair engine): the element format of the partial rows that cross the link in
// the TP2 all-reduce exchanges of prefill (the partial hidden after attention and after the FFN / MoE).
//
//   f32  (default, every engine): the partials are moved as IEEE-754 binary32, bytes never changed. Bitwise identical
//        to the build without this trait.
//   f16  (FAST only): each rank rounds its own FP32 partial to binary16 (round to nearest even) on the GPU before the
//        send, and BOTH ranks sum the two binary16 partials widened back to binary32 in the same fixed rank order
//        (h + (f32(p0h) + f32(p1h))). The two ranks therefore keep bitwise identical hidden states; the logits change
//        (bit-changing, named FAST policy, quality gate). Wire, TX / RX slot and consumer read bytes are halved.
//
//   bf16 (FAST only): the same rank-order sum using bfloat16 RNE operands.
//
// Only an explicit FAST opt-in may select a 16-bit format (resolve() refuses it where the engine forbids FAST: fail closed); no
// profile selects it by default. Both ranks must
// resolve the same value: the value is a bit-changing row of the engine's product profile (exchange_format_lever()),
// so the existing rank agreement of the profile fingerprint compares it at load, and the exchange headers carry the
// message size, so a disagreement that slipped through fails at the first exchange.
// Engines bind it with exchange_format_lever() (profile row), resolve() (one resolver) and the device helpers of
// xport/exchange_format_hip.hpp (pack kernel body, widening loads).
#include "strix/engine_profile.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::xport {

enum class ExchangeFormat : std::uint32_t { f32 = 0, f16 = 1, bf16 = 2 };

inline constexpr const char* kExchangeFormatEnv = "STRIX_TP2_EXCHANGE_FMT";

inline constexpr const char* exchange_format_name(ExchangeFormat f) { return f == ExchangeFormat::f32 ? "f32" : f == ExchangeFormat::f16 ? "f16" : "bf16"; }
inline constexpr std::size_t exchange_elem_bytes(ExchangeFormat f) { return f == ExchangeFormat::f32 ? 4 : 2; }
inline constexpr std::size_t exchange_payload_bytes(ExchangeFormat f, std::size_t rows, std::size_t width) {
    return rows * width * exchange_elem_bytes(f);
}

// "f32" | "f16" | "bf16" (null / empty: f32).
inline ExchangeFormat parse_exchange_format(const char* raw) {
    if (raw == nullptr || *raw == 0) return ExchangeFormat::f32;
    const std::string_view v(raw);
    if (v == "f32") return ExchangeFormat::f32;
    if (v == "f16") return ExchangeFormat::f16;
    if (v == "bf16") return ExchangeFormat::bf16;
    throw std::invalid_argument(std::string(kExchangeFormatEnv) + " must be f32, f16 or bf16 (got '" + std::string(v) + "')");
}

struct ExchangeFormatChoice {
    ExchangeFormat format = ExchangeFormat::f32;
    std::string reason;  // effective-config / receipt text
};

// The one resolution of an engine: `raw` = the engine's lookup of kExchangeFormatEnv, `fast_policy` = the engine's
// named FAST prefill policy is effective, `policy` = its name (reason text). A 16-bit format without the FAST policy throws.
inline ExchangeFormatChoice resolve_exchange_format(const char* raw, bool fast_policy, std::string_view policy) {
    ExchangeFormatChoice c;
    c.format = parse_exchange_format(raw);
    if (c.format != ExchangeFormat::f32 && !fast_policy)
        throw std::invalid_argument(std::string(kExchangeFormatEnv) + "=" + exchange_format_name(c.format) +
                                    " changes logits: it needs the FAST prefill policy (" +
                                    std::string(policy) + ")");
    c.reason = c.format == ExchangeFormat::f32 ? (raw == nullptr || *raw == 0 ? "default (exact FP32 partials)" : "explicit f32")
                                               : std::string("explicit ") + exchange_format_name(c.format) + " under " + std::string(policy) + " (bit-changing, gate required)";
    return c;
}

// The product-profile row an engine adds to its table: bit-changing, builtin f32, left out of the fingerprint at f32
// (the identity of every engine is unchanged while the row is at its builtin value).
inline constexpr profile::Lever exchange_format_lever() {
    return {"tp2_exchange_fmt", kExchangeFormatEnv, "", {"", "", "", ""}, "f32", profile::Kind::bit_changing,
            {true, false, true, false}, {true, true, true, false}, "", "f32",
            "TP2 prefill exchange element format: f32 exact; f16 and bf16 FAST only (rounded partials, fixed rank-order sum)", false, {}, true,
            {}, {{{"f32", "v1"}, {"f16", "v1"}, {"bf16", "rne-v1"}}}};
}

// Operate on words so host fixtures and the HIP packer use identical rounding.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr std::uint16_t round_exchange_bf16(std::uint32_t word) noexcept {
    const auto top = static_cast<std::uint16_t>(word >> 16U);
    if ((word & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>(top | 0x0040U);
    return numeric::bf16_bits::rne(word);
}
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr bool exchange_bf16_overflow(std::uint32_t word) noexcept {
    const auto magnitude = word & 0x7fffffffU;
    return magnitude >= 0x7f7f8000U && magnitude < 0x7f800000U;
}

// One receipt line per prefill: format, messages, bytes per message, and the mean wire ms per message of the
// exchange module (host progress thread: header to trailer), measured by the caller.
inline void print_exchange_receipt(unsigned rank, ExchangeFormat f, std::uint64_t messages, std::uint64_t bytes, double wire_s) {
    std::printf("rank %u: tp2 exchange fmt %s: %llu messages, %.1f MB each, wire %.2f ms each (%.3f s total, %.2f GB/s)\n", rank,
                exchange_format_name(f), static_cast<unsigned long long>(messages),
                messages ? static_cast<double>(bytes) / static_cast<double>(messages) / 1e6 : 0.0,
                messages ? wire_s * 1e3 / static_cast<double>(messages) : 0.0, wire_s,
                wire_s > 0 ? static_cast<double>(bytes) / wire_s / 1e9 : 0.0);
}

}  // namespace strix::xport
