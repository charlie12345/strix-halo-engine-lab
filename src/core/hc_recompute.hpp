#pragma once

#include "hc_geometry.hpp"

namespace strix::core::hc {

// The full-width projection reads the same K32-major, 64-column weight pack
// as the split-column projection. The CTA reloads each stream value once per
// row tile and distributes its staged FP16 operand to every output column.
template <class Geometry, unsigned RowTiles>
struct RecomputeProjectionTile {
    static_assert(RowTiles == 1U || RowTiles == 2U || RowTiles == 4U);
    static constexpr unsigned threads = RowTiles == 1U ? 128U : 256U;
    static constexpr unsigned waves = threads / 32U;
    static constexpr unsigned rows = 16U * RowTiles;
    static constexpr unsigned waves_per_row_tile = waves / RowTiles;
    static constexpr unsigned column_tiles = (Geometry::rank / 16U) / waves_per_row_tile;
    static constexpr unsigned rows_per_lane = rows / (waves * 4U);
    static constexpr unsigned weight_vectors_per_thread = Geometry::rank * 4U / threads;
    static constexpr unsigned weight_vectors_per_block = 64U * 4U;
    static_assert(waves_per_row_tile * column_tiles * 16U == Geometry::rank &&
                  rows_per_lane * waves * 4U == rows &&
                  weight_vectors_per_thread * threads == Geometry::rank * 4U);
    static_assert(Geometry::streams == 4U && Geometry::hidden % 256U == 0U &&
                  rows * Geometry::streams <= threads);

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr std::uint64_t weight_vector(unsigned vector, unsigned stage) noexcept {
        return (std::uint64_t{vector / weight_vectors_per_block} * Geometry::stages + stage) *
                   weight_vectors_per_block + vector % weight_vectors_per_block;
    }
};

constexpr bool recompute_page_pitch(std::uint64_t stride) noexcept {
    return stride % 4096U == 0U;
}

constexpr bool recompute_mirror_pitch(std::uint64_t stride, std::uint64_t stream_bytes) noexcept {
    return stride >= stream_bytes && stride % 16U == 0U && !recompute_page_pitch(stride);
}

// Recompute on the FP16 down and out16 route. Auto needs a qualified default
// for the prompt geometry and tier. Fixed-layout geometries use their own policy.
constexpr bool prompt_recompute_enabled(unsigned mode, bool out16, bool fp16_operands,
                                        bool qualified_default) noexcept {
    return (mode == 1U || (mode == 2U && qualified_default)) && out16 && fp16_operands;
}

}  // namespace strix::core::hc
