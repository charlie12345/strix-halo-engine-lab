#pragma once

// Narrow an unpadded FP32 coefficient matrix for the shared dense HIP WMMA.
// The FP32 mix output is consumed by the model's existing HC epilogue.
#include "core/f16_dense_tall.hpp"

namespace strix::core::hc::prompt_wmma {
namespace tall = f16_dense_tall;
using Half8 = _Float16 __attribute__((ext_vector_type(8)));

template <unsigned Inputs, unsigned Outputs, bool Normalize>
struct Columns {
    const float* x;
    const float* fn;
    const float* rr;
    float* z;

    static constexpr unsigned kInputs = Inputs;
    static constexpr unsigned kWaves = 4;
    static constexpr unsigned kTiles = Outputs <= 16U ? 1U : 2U;
    static_assert(Inputs != 0U && Inputs % 128U == 0U);
    static_assert(Outputs != 0U && Outputs <= 32U);

    __device__ __forceinline__ tall::ColumnTile tile(unsigned t) const {
        return {nullptr, z + 16U * t, Outputs, true};
    }

    __device__ __forceinline__ void stage(unsigned t, unsigned col, unsigned unit, tall::U4* packed) const {
        const unsigned output = 16U * t + col;
#pragma unroll
        for (unsigned i = 0; i < 8U; ++i) {
            Half8 w{};
            if (output < Outputs) {
                const float* src = fn + std::size_t{output} * Inputs + unit * 16U + i * 8U;
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) w[j] = static_cast<_Float16>(src[j]);
            }
            packed[i] = __builtin_bit_cast(tall::U4, w);
        }
    }

    struct RawRow {
        tall::detail::RowRaw x;
        float inv_rms;
    };
    __device__ __forceinline__ RawRow fragment_load(unsigned row, unsigned unit) const {
        const auto* src = reinterpret_cast<const unsigned char*>(x + std::size_t{row} * Inputs);
        if constexpr (Normalize) return {tall::detail::row_raw(src, unit * 64U), rr[row]};
        else return {tall::detail::row_raw(src, unit * 64U), 1.0F};
    }
    __device__ __forceinline__ tall::Half16 fragment_half(const RawRow& raw) const {
        auto row = raw.x;
        if constexpr (Normalize) {
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) row.f[i] *= raw.inv_rms;
        }
        return tall::detail::row_half(row);
    }
    __device__ __forceinline__ tall::Half16 fragment(unsigned row, unsigned unit) const {
        return fragment_half(fragment_load(row, unit));
    }
};

template <unsigned Outputs> struct Store : tall::RawStore {
    struct Output {
        Tile tile;
        bool live;
    };
    __device__ __forceinline__ Output open(unsigned tile, const tall::ColumnTile& col, unsigned lane_col) const {
        return {tall::RawStore::open(tile, col, lane_col), tile * 16U + lane_col < Outputs};
    }
    __device__ __forceinline__ void put(const Output& o, unsigned row, float v) const {
        if (o.live) tall::RawStore::put(o.tile, row, v);
    }
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};

template <class C, unsigned Outputs>
__global__ __launch_bounds__(32U * C::kWaves) void projection(C cols, unsigned rows) {
    __shared__ tall::Storage<C::kTiles> lds;
    tall::core<C::kTiles>(cols.x, C::kInputs, rows, cols, lds, Store<Outputs>{});
}

template <unsigned Inputs, unsigned Outputs, bool Normalize>
void launch(const float* x, const float* fn, const float* rr, float* z, unsigned rows, hipStream_t stream) {
    if (rows == 0U) return;
    using C = Columns<Inputs, Outputs, Normalize>;
    constexpr unsigned tile_rows = 16U * C::kWaves;
    const C cols{x, fn, rr, z};
    const dim3 grid(1U + (rows - 1U) / tile_rows);
    STRIX_HIP_LAUNCH(Rdna3Layout, projection<C, Outputs><<<grid, 32U * C::kWaves, 0, stream>>>(cols, rows));
}
}  // namespace strix::core::hc::prompt_wmma
