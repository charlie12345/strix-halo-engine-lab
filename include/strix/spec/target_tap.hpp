#pragma once

// Target tap contract of a block drafter: where the target's hidden rows are taken and how they reach the committed
// tap plane the drafter projects its context from. Home: shared (strix::spec), host + device, backend-neutral: no
// engine, model or container types. A family adapter declares the contract; the drafter checks it against its own
// config (the tap layers and the row width) before it reads a tap.
//
// TargetTapPoint::post_mix_stream0: the tap of layer L is stream 0 of the layer's post-mix hidden rows (after the
// layer's residual / hyper-connection mix, before the next layer), one BF16 row of `hidden` elements per position:
// 2 * hidden bytes per token and tap (4 KiB at hidden 2,048), whatever the number of residual streams the target
// carries. The copy is bit-preserving for BF16 sources and round-to-nearest-even for FP32 sources (the cache-row
// encoding, strix/attn/cache_rows.hpp).
//
// EXACT: a tap is read-only on the target. Taking it changes no target row.

#include "strix/attn/cache_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_TARGET_TAP_HD __host__ __device__
#else
#define STRIX_TARGET_TAP_HD
#endif

namespace strix::spec {

enum class TargetTapPoint : std::uint8_t {
    adapter_plane,     // the adapter's own committed plane; the adapter defines the tap point (incumbent bindings)
    post_mix_stream0,  // stream 0 of the layer's post-mix hidden rows
};

struct TargetTapContract {
    TargetTapPoint point = TargetTapPoint::adapter_plane;
    std::uint32_t hidden = 0U;           // BF16 elements of one tap row
    std::uint32_t streams = 1U;          // residual streams of the target at the tap point
    std::vector<std::uint32_t> layers;   // target layers, in the plane's concatenation order

    [[nodiscard]] static TargetTapContract post_mix_stream0(std::uint32_t hidden, std::uint32_t streams,
                                                            std::span<const std::uint32_t> layers) {
        return {TargetTapPoint::post_mix_stream0, hidden, streams, {layers.begin(), layers.end()}};
    }

    [[nodiscard]] std::uint32_t tap_count() const noexcept { return static_cast<std::uint32_t>(layers.size()); }
    // BF16 elements of one position's row of the plane.
    [[nodiscard]] std::uint32_t tap_width() const noexcept { return hidden * tap_count(); }
    [[nodiscard]] std::uint64_t bytes_per_token() const noexcept {
        return std::uint64_t{tap_width()} * sizeof(std::uint16_t);
    }
    // Column block of `layer` in the plane (nullopt: the layer is not tapped).
    [[nodiscard]] std::optional<std::uint32_t> tap_index(std::uint32_t layer) const noexcept {
        for (std::uint32_t i = 0U; i < tap_count(); ++i)
            if (layers[i] == layer) return i;
        return std::nullopt;
    }

    // Throws unless every tap names a distinct layer of a target with `target_layers` layers.
    void validate(std::uint32_t target_layers) const {
        if (hidden == 0U || streams == 0U || layers.empty())
            throw std::invalid_argument("target tap contract: empty row, stream or layer list");
        if (layers.size() > 0xffffffffU / hidden)
            throw std::invalid_argument("target tap contract: the tap plane row is too wide");
        for (std::size_t i = 0U; i < layers.size(); ++i) {
            if (layers[i] >= target_layers)
                throw std::invalid_argument("target tap contract: a tap names a layer the target does not have");
            for (std::size_t j = 0U; j < i; ++j)
                if (layers[j] == layers[i])
                    throw std::invalid_argument("target tap contract: a layer is tapped twice");
        }
    }

    // The drafter's side: the same point, row width and layers in the same order. The stream count is the target's
    // own fact and is not compared.
    [[nodiscard]] bool serves(const TargetTapContract& drafter) const noexcept {
        return point == drafter.point && hidden == drafter.hidden && layers == drafter.layers;
    }
};

namespace target_tap {

[[nodiscard]] STRIX_TARGET_TAP_HD inline std::uint16_t bits(std::uint16_t bf16) { return bf16; }
[[nodiscard]] STRIX_TARGET_TAP_HD inline std::uint16_t bits(float value) { return attn::cache_rows::encode(value); }

// Element i copies one BF16 of stream 0 of one post-mix row into its tap's column block of the plane. Source is
// std::uint16_t (BF16 rows, bit copy) or float (FP32 rows, RNE). Launch over rows * hidden elements per tapped layer.
template <class Source>
struct CopyPostMixStream0 {
    const Source* mixed;            // [row][streams][hidden]: the tapped layer's post-mix rows
    std::uint16_t* plane;           // BF16 [slot][tap_count * hidden]
    unsigned hidden, streams;
    unsigned tap_index, tap_count;
    std::uint64_t first_position;   // position of row 0
    unsigned ring;                  // 0: slot = position; otherwise slot = position % ring
    STRIX_TARGET_TAP_HD void operator()(std::size_t i) const {
        const auto row = i / hidden, column = i % hidden;
        const attn::cache_rows::Rows layout{tap_count * hidden, ring};
        plane[attn::cache_rows::row_offset(layout, first_position + row) + std::size_t{tap_index} * hidden + column] =
            bits(mixed[row * streams * hidden + column]);
    }
};

}  // namespace target_tap

}  // namespace strix::spec

#undef STRIX_TARGET_TAP_HD
