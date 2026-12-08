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
//   i8b64 / i6b64 / i4b64: block-scaled signed partials, with the same rank-order sum.
//
// Packed formats are explicit opt-ins. Both ranks must
// resolve the same value: the value is a bit-changing row of the engine's product profile (exchange_format_lever()),
// so the existing rank agreement of the profile fingerprint compares it at load, and the exchange headers carry the
// message size, so a disagreement that slipped through fails at the first exchange.
// Engines bind it with exchange_format_lever() (profile row), resolve() (one resolver) and the device helpers of
// xport/exchange_format_hip.hpp (pack kernel body, widening loads).
#include "strix/dist/block_partials.hpp"
#include "strix/engine_profile.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::xport {

enum class ExchangeFormat : std::uint32_t { f32 = 0, f16 = 1, bf16 = 2, i8b64 = 3, i6b64 = 4, i4b64 = 5 };

inline constexpr const char* kExchangeFormatEnv = "STRIX_TP2_EXCHANGE_FMT";

inline constexpr const char* exchange_format_name(ExchangeFormat f) {
    switch (f) {
    case ExchangeFormat::f32: return "f32";
    case ExchangeFormat::f16: return "f16";
    case ExchangeFormat::bf16: return "bf16";
    case ExchangeFormat::i8b64: return "i8b64";
    case ExchangeFormat::i6b64: return "i6b64";
    case ExchangeFormat::i4b64: return "i4b64";
    }
    return "unknown";
}

inline constexpr unsigned exchange_block_bits(ExchangeFormat f) {
    switch (f) {
    case ExchangeFormat::i8b64: return 8;
    case ExchangeFormat::i6b64: return 6;
    case ExchangeFormat::i4b64: return 4;
    default: return 0;
    }
}

inline constexpr std::size_t exchange_payload_bytes(ExchangeFormat f, std::size_t rows, std::size_t width) {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (width != 0 && rows > max / width) throw std::overflow_error("TP2 exchange element count overflow");
    const unsigned bits = exchange_block_bits(f);
    const std::size_t elems = rows * width;
    const std::size_t count = bits == 0 ? elems : dist::block_partials::blocks(elems);
    const std::size_t stride = bits == 0 ? (f == ExchangeFormat::f32 ? 4U : 2U)
                                         : dist::block_partials::kScaleBytes + bits * dist::block_partials::kValues / 8;
    if (count > max / stride) throw std::overflow_error("TP2 exchange payload size overflow");
    return count * stride;
}

inline ExchangeFormat parse_exchange_format(const char* raw) {
    if (raw == nullptr || *raw == 0) return ExchangeFormat::f32;
    const std::string_view v(raw);
    if (v == "f32") return ExchangeFormat::f32;
    if (v == "f16") return ExchangeFormat::f16;
    if (v == "bf16") return ExchangeFormat::bf16;
    if (v == "i8b64") return ExchangeFormat::i8b64;
    if (v == "i6b64") return ExchangeFormat::i6b64;
    if (v == "i4b64") return ExchangeFormat::i4b64;
    throw std::invalid_argument(std::string(kExchangeFormatEnv) +
                                " must be f32, f16, bf16, i8b64, i6b64 or i4b64 (got '" + std::string(v) + "')");
}

// Engine descriptors list the block formats their producer and consumer can
// run, and the tier under which each can be selected explicitly.
struct BlockExchangeCapability {
    ExchangeFormat format;
    profile::Name minimum;
};

struct ExchangeFormatChoice {
    ExchangeFormat format = ExchangeFormat::f32;
    std::string reason;  // effective-config / receipt text
};

// The one resolution of an engine: `raw` = the engine's lookup of kExchangeFormatEnv, `fast_policy` = the engine's
// named FAST prefill policy is effective, `policy` = its name (reason text). A 16-bit format without the FAST policy throws.
inline ExchangeFormatChoice resolve_exchange_format(const char* raw, bool fast_policy, std::string_view policy,
                                                     std::span<const BlockExchangeCapability> block_formats = {},
                                                     profile::Name tier = profile::Name::standard, bool baseline = false) {
    ExchangeFormatChoice c;
    c.format = parse_exchange_format(raw);
    if (exchange_block_bits(c.format) != 0) {
        const auto cap = std::ranges::find(block_formats, c.format, &BlockExchangeCapability::format);
        const std::string format_name = exchange_format_name(c.format);
        if (cap == block_formats.end())
            throw std::invalid_argument(std::string(kExchangeFormatEnv) + "=" + format_name + " is unavailable on this engine");
        const bool tier_allows = tier == profile::Name::turbo ||
                                (tier == profile::Name::fast && cap->minimum == profile::Name::fast);
        if (baseline || !tier_allows)
            throw std::invalid_argument(std::string(kExchangeFormatEnv) + "=" + format_name +
                                        " requires --profile " + profile::name(cap->minimum) + " with baseline disabled");
        c.reason = "explicit " + format_name + " under " + profile::name(tier) + " (bit-changing, gate required)";
        return c;
    }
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
            "TP2 prefill partials. f32 exact, f16/bf16 FAST, block-scaled integers pending gate v2", false, {}, true,
            {}, {{{"f32", "v1"}, {"f16", "v1"}, {"bf16", "rne-v1"}, {"i8b64", "maxabs-v1"},
                  {"i6b64", "maxabs-v1"}, {"i4b64", "maxabs-v1"}}}};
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
