#pragma once

#include <array>

#include "core/byte_range.hpp"
#include "core/dense_linear.hpp"
#include "core/dense_row_plan.hpp"
#include "core/f16_tile_gemm.hpp"
#include "core/gemv_rows.hpp"
#include "strix/core/rows.hpp"
#include "strix/device/decode_geometry.hpp"
#include "strix/env_flags.hpp"
#include "strix/fma_rows_policy.hpp"
#include "strix/profile/all_on_tier.hpp"

namespace strix::core::fma_rows {

// The launch enqueue_bf16_rows makes for one group of projections on 16-byte aligned FP32 rows: refused, the tight-row
// body (decode rows), the shared BF16 WMMA tile, or the FP32 FMA rows (weights the tile's vector loads cannot read, or a
// grid past its launch limit). One source for enqueue_bf16_rows and for the routed entry, whose image routes stand in
// only for the WMMA tile.
enum class Bf16RowsPath : unsigned char { refused, tight_rows, wmma, fma };
enum class Bf16RowsSchedule : unsigned char { legacy, compact_narrow };
// Verify uses the decode reduction even when it contains several physical row buckets.
enum class Bf16RowsPurpose : unsigned char { automatic, verify, fixed_wmma };

// Select only inside the incumbent WMMA path. Pitched weights stay on its pitched kernel.
constexpr bool admits_bf16_compact_projection(unsigned width, unsigned rows, const Bf16RowProjection& projection) {
    using Shape = f16_tile_gemm::Bf16TileShape<true>;
    constexpr Bf16RowLimits limits{gemv_rows::max_rows, 0U, Shape::panel, 16U, 1U};
    return rows <= 65535U * Shape::rows && projection.contiguous(width) &&
           plan_bf16_row_projection(width, projection.outputs, rows, true, limits) == Bf16RowPath::big_compact;
}

// True when some projection of the call takes the compact narrow tile.
inline bool bf16_compact_narrow_present(unsigned width, unsigned rows, std::span<const Bf16RowProjection> projections) noexcept {
    for (const auto& projection : projections)
        if (admits_bf16_compact_projection(width, rows, projection)) return true;
    return false;
}

// The compact narrow schedule splits a call only when a projection is narrow and the call has no ordered alias
// (image_routes_order_free). One source for enqueue_bf16_rows and for the all-on record of the lever.
inline bool bf16_compact_call_split(const float* input, unsigned width, unsigned rows,
                                    std::span<const Bf16RowProjection> projections) noexcept {
    return bf16_compact_narrow_present(width, rows, projections) &&
           image_routes_order_free(input, width, rows, projections, true);
}

inline Bf16RowsPath bf16_rows_path(unsigned input_width, unsigned rows, std::span<const Bf16RowProjection> projections,
                                   unsigned max_outputs,
                                   Bf16RowsPurpose purpose = Bf16RowsPurpose::automatic) noexcept {
    constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (purpose == Bf16RowsPurpose::verify && rows > exec::kCohortTableMaxRows) return Bf16RowsPath::refused;
    const bool fixed = purpose == Bf16RowsPurpose::fixed_wmma;
    const bool tight = !fixed && (rows <= gemv_rows::max_rows || purpose == Bf16RowsPurpose::verify);
    const auto group_limit = tight ? dense_linear::kTightGroupMax : kGroupMax;
    if (rows > std::numeric_limits<unsigned>::max() - 128U || rows == 0U || input_width == 0U || input_width % 16U != 0U ||
        input_width > max_elements / rows || projections.empty() || projections.size() > group_limit)
        return Bf16RowsPath::refused;

    const bool round_bf16 = projections.front().round_bf16;
    const auto natural_row_bytes = std::size_t{input_width} * sizeof(std::uint16_t);
    const auto effective_pitch = [natural_row_bytes](const Bf16RowProjection& projection) {
        return projection.row_bytes != 0U ? projection.row_bytes : natural_row_bytes;
    };
    for (const auto& projection : projections) {
        const auto pitch = effective_pitch(projection);
        if (projection.round_bf16 != round_bf16 || projection.round_separate != projections.front().round_separate ||
            (projection.round_separate && !round_bf16) || !projection.weights || !projection.output || projection.outputs == 0 || projection.outputs > max_outputs ||
            projection.outputs > max_elements / rows ||
            projection.outputs > std::numeric_limits<unsigned>::max() - 128U ||
            pitch < natural_row_bytes || pitch % 16U != 0U ||
            projection.outputs > std::numeric_limits<std::size_t>::max() / pitch)
            return Bf16RowsPath::refused;
    }
    if (tight)  // the tight-row epilogue has the incumbent store only
        return projections.front().round_separate ? Bf16RowsPath::refused : Bf16RowsPath::tight_rows;
    const auto aligned_weights = [](const Bf16RowProjection& projection) {
        return reinterpret_cast<std::uintptr_t>(projection.weights) % 16U == 0U;
    };
    if (rows <= 65535U * f16_tile_gemm::kBM &&
        input_width <= std::numeric_limits<unsigned>::max() - f16_tile_gemm::kBK &&
        std::ranges::all_of(projections, aligned_weights)) {
        const auto pitch = effective_pitch(projections.front());
        return std::ranges::all_of(projections, [&](const Bf16RowProjection& projection) {
                   return effective_pitch(projection) == pitch;
               }) ? Bf16RowsPath::wmma : Bf16RowsPath::refused;
    }
    // Preserve existing admission for callers whose weights cannot use vector
    // loads or whose row grid exceeds the WMMA launch limit.
    return !fixed && std::ranges::all_of(projections, [&](const Bf16RowProjection& projection) {
               return projection.contiguous(input_width);
           }) ? Bf16RowsPath::fma : Bf16RowsPath::refused;
}

// The schedule can rearrange CTAs only for a group with independent reads and writes.
// Limit the FMA split to a whole group of narrow FP32 projections rather than copying
// weights by row for a wide projection sharing the same launch.
inline bool bf16_fma_rows_split(const float* input, unsigned width, unsigned rows,
                                std::span<const Bf16RowProjection> projections) noexcept {
    return !projections.empty() && rows <= gemv_rows::max_rows &&
           std::ranges::all_of(projections, [rows](const Bf16RowProjection& projection) {
               return !projection.round_bf16 && projection.outputs != 0U &&
                      device::decode_geometry::dense_fma_rows_split(projection.outputs, rows);
           }) && image_routes_order_free(input, width, rows, projections, true);
}

inline bool bf16_wmma_few_rows(const float* input, unsigned width, unsigned rows,
                               std::span<const Bf16RowProjection> projections) noexcept {
    return !projections.empty() && device::decode_geometry::dense_wmma_few_rows(rows, gemv_rows::max_rows) &&
           image_routes_order_free(input, width, rows, projections, true);
}

inline bool bf16_rows_input_aligned(const float* input) noexcept {
    return input && reinterpret_cast<std::uintptr_t>(input) % 16U == 0U;
}

// Forcing the tight verify reduction on rows that normally use the automatic
// route is a qualification arm. A width-invariant decode route needs no override.
inline bool wide_bf16_verify_candidate(profile::all_on::Tier tier) {
    using enum profile::all_on::Tier;
    return (tier == fast || tier == turbo) && envcfg::flag("STRIX_DENSE_WIDE_VERIFY", false);
}

enum class WideBf16Verify { automatic, tight, refused };

[[nodiscard]] inline bool bf16_fixed_wmma_group_admitted(
    const float* input, unsigned width, unsigned rows, std::span<const Bf16RowProjection> projections,
    unsigned max_outputs) {
    return bf16_rows_input_aligned(input) &&
        bf16_rows_path(width, rows, projections, max_outputs, Bf16RowsPurpose::fixed_wmma) == Bf16RowsPath::wmma &&
        image_routes_order_free(input, width, rows, projections, true);
}

[[nodiscard]] inline bool bf16_fixed_wmma_admitted(
    const float* input, unsigned width, unsigned rows, std::span<const Bf16RowProjection> projections,
    unsigned max_outputs) {
    return !projections.empty() && bf16_rows_input_aligned(input) &&
        for_each_bf16_projection_group<kGroupMax>(projections, true, [&](auto group) {
            return bf16_rows_path(width, rows, group, max_outputs, Bf16RowsPurpose::fixed_wmma) == Bf16RowsPath::wmma;
        }) && image_routes_order_free(input, width, rows, projections, true);
}

[[nodiscard]] inline WideBf16Verify plan_wide_bf16_verify(
    const float* input, unsigned width, unsigned rows, std::span<const Bf16RowProjection> projections,
    unsigned max_outputs, bool packed, bool wide_decode, bool force_verify) noexcept {
    using enum WideBf16Verify;
    if (!packed || rows <= gemv_rows::max_rows ||
        (!wide_decode && (!force_verify || rows > rows::kWideVerifyRows))) return automatic;
    if (bf16_rows_input_aligned(input) &&
        bf16_rows_path(width, rows, projections, max_outputs, Bf16RowsPurpose::verify) == Bf16RowsPath::tight_rows &&
        image_routes_order_free(input, width, rows, projections, true)) {
        return tight;
    }
    return wide_decode ? refused : automatic;
}

inline bool bf16_rows_call_admitted(const float* input, unsigned width, unsigned rows,
                                    std::span<const Bf16RowProjection> projections, unsigned max_outputs,
                                    Bf16RowsPurpose purpose = Bf16RowsPurpose::automatic) {
    return bf16_rows_input_aligned(input) &&
           for_each_bf16_projection_group<kGroupMax>(projections, true, [&](auto group) {
               return bf16_rows_path(width, rows, group, max_outputs, purpose) != Bf16RowsPath::refused &&
                   (purpose != Bf16RowsPurpose::verify || rows <= gemv_rows::max_rows ||
                    image_routes_order_free(input, width, rows, group, true));
           });
}

// Group only independent one-row projections. Read-only inputs and weights may alias each other.
inline bool bf16_wide_row_admitted(unsigned width, std::span<const InputRowProjection<Bf16RowProjection>> members,
                                  unsigned max_outputs) noexcept {
    if (members.size() < 2U || members.size() > dense_linear::kWideTightGroupMax) return false;

    const auto input_bytes = std::size_t{width} * sizeof(float);
    const auto natural_pitch = std::size_t{width} * sizeof(std::uint16_t);
    std::array<ByteRange, dense_linear::kWideTightGroupMax> inputs{}, outputs{}, weights{};
    for (std::size_t i = 0; i < members.size(); ++i) {
        const auto& [input, projection] = members[i];
        if (!bf16_rows_input_aligned(input) || projection.round_bf16 ||
            bf16_rows_path(width, 1U, std::span(&projection, 1U), max_outputs) != Bf16RowsPath::tight_rows)
            return false;
        const auto pitch = projection.row_bytes != 0U ? projection.row_bytes : natural_pitch;
        inputs[i] = {input, input_bytes};
        outputs[i] = {projection.output, std::size_t{projection.outputs} * sizeof(float)};
        weights[i] = {projection.weights, std::size_t{projection.outputs} * pitch};
        if (!byte_range_valid(inputs[i]) || !byte_range_valid(outputs[i]) || !byte_range_valid(weights[i]))
            return false;
    }
    for (std::size_t i = 0; i < members.size(); ++i) {
        for (std::size_t j = 0; j < members.size(); ++j) {
            if (byte_ranges_overlap(outputs[i], inputs[j]) || byte_ranges_overlap(outputs[i], weights[j]) ||
                (i != j && byte_ranges_overlap(outputs[i], outputs[j])))
                return false;
        }
    }
    return true;
}

}  // namespace strix::core::fma_rows
