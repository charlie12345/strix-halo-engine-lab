#pragma once

#include "core/f16_tile_gemm.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "strix/env_flags.hpp"

namespace strix::moe_core::grouped_microscaled::register_wmma {

namespace gemm = core::f16_tile_gemm;
namespace ops = attn_core::tile;

inline constexpr unsigned kColumns = 64U, kGateColumns = kColumns / 2U, kThreads = 128U;
inline constexpr unsigned kScorePlane = kWavePanelRows * kGateColumns;

inline bool enabled() {
    static const bool on = envcfg::flag("STRIX_HIP_MOE_REGISTER_WMMA", true, EnvFlagMatch::exact);
    return on;
}

// A wave owns one output fragment. Holding one B fragment across its two
// accumulators keeps the M32 weight traffic identical to M16.
template <unsigned RowTiles, class Tile>
__device__ __forceinline__ void project(const Tile& tile, unsigned batch, unsigned first_row,
                                        unsigned column, unsigned lane, bool up, float* scores) {
    constexpr bool paired = requires { tile.pair; };
    unsigned weight_column = column;
    if constexpr (paired) weight_column += up ? tile.pair.half : 0U;
    const auto& shape = tile.shape;
    const unsigned within = lane & 15U;
    const std::uint16_t* input[RowTiles];
#pragma unroll
    for (unsigned m = 0; m < RowTiles; ++m) {
        unsigned row = first_row + 16U * m + within;
        if (row >= shape.rows) row = 0U;  // the existing grouped padding operand
        if constexpr (requires { tile.rows; }) row = tile.rows(row);
        input[m] = shape.a16 + std::size_t{row} * shape.a_row;
    }

    ops::Acc acc[RowTiles]{};
    auto ready = tile.weights.template load_tile16<true>(weight_column, 0U);
    for (unsigned k = 0U; k < shape.K; k += 16U) {
        const auto current = ready;
        if (k + 16U < shape.K) ready = tile.weights.template load_tile16<true>(weight_column, k + 16U);
        std::uint32_t words[8];
        core::decode_tile_bf16(tile.weights, current, words);
        const auto weight = __builtin_bit_cast(ops::Frag, words);
#pragma unroll
        for (unsigned m = 0; m < RowTiles; ++m) {
            const auto bits = gemm::detail::fragment(reinterpret_cast<const std::uint32_t*>(input[m] + k));
            acc[m] = ops::mma<ops::Operand::bf16>(__builtin_bit_cast(ops::Frag, bits), weight, acc[m]);
        }
    }

    // Publish the original accumulator bits before running the paired
    // activation. Only this epilogue uses LDS, and all waves store output.
    if constexpr (paired) {
        auto* plane = scores + (up ? kScorePlane : 0U);
#pragma unroll
        for (unsigned m = 0; m < RowTiles; ++m)
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) {
                const unsigned local = 16U * m + 2U * i + (lane >> 4U);
                if (first_row + local < shape.rows)
                    plane[local * kGateColumns + column % kGateColumns] = acc[m][i];
            }
        __syncthreads();
        const unsigned block_column = column / kGateColumns * kGateColumns;
#pragma unroll
        for (unsigned e = threadIdx.x; e < 16U * RowTiles * kGateColumns; e += kThreads) {
            const unsigned row = first_row + e / kGateColumns;
            if (row < shape.rows)
                tile.pair.put(row, block_column + e % kGateColumns, scores[e], scores[kScorePlane + e]);
        }
        __syncthreads();  // the next panel can reuse the score planes
    } else {
#pragma unroll
        for (unsigned m = 0; m < RowTiles; ++m)
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) {
                const unsigned row = first_row + 16U * m + 2U * i + (lane >> 4U);
                if (row < shape.rows) tile.store.put(batch, row, column, acc[m][i]);
            }
    }
}

template <class Binding, bool Paired>
__global__ __launch_bounds__(kThreads) void kernel(typename Binding::Args descriptors,
                                                  unsigned row_workers, unsigned tile_workers) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = threadIdx.x >> 5U;
    float* scores = nullptr;
    if constexpr (Paired) {
        __shared__ float shared_scores[2U * kScorePlane];
        scores = shared_scores;
    }
    const unsigned column = Paired ? blockIdx.x * kGateColumns + (wave & 1U) * 16U + (lane & 15U)
                                   : blockIdx.x * kColumns + wave * 16U + (lane & 15U);
    for (unsigned batch = blockIdx.z; batch < descriptors.count && Binding::active(descriptors, batch);
         batch += tile_workers) {
        const auto tile = Binding::bind(descriptors, batch);
        // Consume the expert-major plan directly. A short tile has no work
        // past its first panel. A hot expert's worker advances to its next
        // panel without another descriptor read or CTA launch.
        for (unsigned panel = blockIdx.y, width = wave_row_tiles(tile.shape.rows, panel); width != 0U;
             panel += row_workers, width = wave_row_tiles(tile.shape.rows, panel)) {
            const unsigned first = panel * kWavePanelRows;
            const bool up = Paired && wave >= 2U;
            if (width == 2U) project<2U>(tile, batch, first, column, lane, up, scores);
            else project<1U>(tile, batch, first, column, lane, up, scores);
        }
    }
}

template <class Binding>
inline hipError_t launch(const typename Binding::Args& args, unsigned row_workers, unsigned grid_tiles, hipStream_t stream) {
    constexpr bool paired = requires (typename Binding::Tile tile) { tile.pair; };
    static_assert(2U * kColumns == gemm::kBN);
    const unsigned tile_workers = grid_tiles == 0U ? args.count : grid_tiles;
    const dim3 grid(args.outputs / kColumns, row_workers, tile_workers);
    STRIX_HIP_LAUNCH(Rdna3Layout, kernel<Binding, paired><<<grid, kThreads, 0, stream>>>(args, row_workers, tile_workers));
    return hipGetLastError();
}

}  // namespace strix::moe_core::grouped_microscaled::register_wmma
