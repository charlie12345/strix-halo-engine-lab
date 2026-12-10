#pragma once
// Operands a bound rot-lut matrix needs around the evaluations of core/lowprec_hip/rot_lut4_g32_kernels.hpp when an
// existing family (vocabulary head, routed experts, dense rows) launches it on rows it already owns:
//   stage_rows<Input>   pack_a8 for rows addressed one pointer each (BF16 or FP32), same codes and scales;
//   routed_valu<Bits>   the M = 1 lane schedule of rows_valu with the output row, the row scale and the level table
//                       selected by a device-side route (one wave per output and slot), same FP32 steps and order;
//   decode_tile / tile_dot  the tile step of that schedule as device functions, for a family whose own kernel walks
//                       a matrix row once for several input rows (moe_core/hip_moe_rot_lut_rows.inc);
//   routed_accumulate   the weighted, slot-ordered sum of the routed down results;
//   scatter_rows        a batched result written back to rows that are not consecutive in memory.
// No model, no registry: strix/hip_rot_lut_binding.hpp (src/hip_rot_lut_binding.hip) launches them. Every kernel is a
// template, so this header can sit in a translation unit beside the one that instantiates the evaluations.
// Home: shared (HIP backend core).
#include "core/lowprec_hip/iu4r_row_dot.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::core::rot_lut_bound {

namespace fmt = weight::rot_lut;

inline constexpr unsigned kMaxBoundRows = 16U;  // rows of one bound launch
inline constexpr unsigned kBoundTableWords = 8U;  // level table words of one expert (four used at 4 bits)

static_assert(sizeof(iu4r_a8::ActivationWords) == 2U * sizeof(std::uint32_t) &&
              alignof(iu4r_a8::ActivationWords) == alignof(std::uint32_t));
static_assert(sizeof(fmt::Lut4Table) == 4U * sizeof(std::uint32_t) &&
              sizeof(fmt::Lut6Table) == kBoundTableWords * sizeof(std::uint32_t));

struct StageRowsArgs {
    const void* row[kMaxBoundRows];
    iu4r_a8::ActivationWords* codes;  // rows x width / 8
    float* scales;                    // rows x width / 256
    unsigned width;
};
// Grid (width / 256, rows), one wave each: block b of row r, rotated and coded as pack_a8 does.
template <class Input>
__global__ __launch_bounds__(32) void stage_rows(StageRowsArgs p) {
    const unsigned r = blockIdx.y;
    const auto* x = static_cast<const Input*>(p.row[r]);
    iu4r::stage_row_block(
        [x](unsigned k) {
            if constexpr (sizeof(Input) == 2U) return __builtin_bit_cast(float, static_cast<std::uint32_t>(x[k]) << 16U);
            else return x[k];
        },
        threadIdx.x, blockIdx.x, p.codes + static_cast<std::size_t>(r) * (p.width / 8U),
        p.scales + static_cast<std::size_t>(r) * (p.width / fmt::kTile));
}

struct LoadWord {
    __device__ __forceinline__ std::uint32_t operator()(const std::uint8_t* p) const {
        std::uint32_t w;
        __builtin_memcpy(&w, p, sizeof(w));
        return w;
    }
};

// One tile of one matrix row as a wave holds it: the level words of the lane's eight weights and the eight tier
// nibbles. Decoded once, it serves every input row the wave evaluates against the tile.
struct DecodedTile {
    fmt::LevelWords levels;
    std::uint32_t tiers;
};
template <unsigned Bits>
__device__ __forceinline__ DecodedTile decode_tile(const std::uint8_t* tile, unsigned lane, const fmt::DeviceTable<Bits>& table) {
    return {fmt::decode_tile_word(tile, lane, table, LoadWord{}), LoadWord{}(tile + fmt::Storage<Bits>::tier_offset)};
}
// The tile sum of a decoded tile against the lane's activation words of one input row (every lane returns the sum):
// two 4-byte integer dots, the K32 group sums by two exchanges, then the eight tier folds in ascending group order.
// The single statement of the lane schedule's tile step for routed_valu and the grouped MoE trait.
__device__ __forceinline__ float tile_dot(const DecodedTile& tile, iu4r_a8::ActivationWords a) {
    int dot = STRIX_HIP_SUDOT4(true, __builtin_bit_cast(int, tile.levels.even), true, __builtin_bit_cast(int, a.even), 0, false);
    dot = STRIX_HIP_SUDOT4(true, __builtin_bit_cast(int, tile.levels.odd), true, __builtin_bit_cast(int, a.odd), dot, false);
    dot += __shfl_xor(dot, 1, 32);
    dot += __shfl_xor(dot, 2, 32);  // every lane now holds the sum of its K32 group
    float tile_sum = 0.0F;
#pragma unroll
    for (unsigned g = 0; g < fmt::kGroups; ++g)
        tile_sum = fmt::fold_group((tile.tiers >> (4U * g)) & 15U, __shfl(dot, static_cast<int>(4U * g), 32), tile_sum);
    return tile_sum;
}

struct RoutedArgs {
    const std::uint8_t* tiles;               // experts x expert_rows rows
    const float* row_scale;                  // experts x expert_rows
    const std::uint32_t* tables;             // experts x kBoundTableWords
    const std::uint32_t* routes;             // slots
    const iu4r_a8::ActivationWords* codes;   // slot s reads codes + s * code_stride (0: one input row for every slot)
    const float* scales;                     // slot s reads scales + s * scale_stride
    float* out;                              // slot s writes out + s * out_stride
    std::size_t out_stride;
    unsigned expert_rows, experts, width, code_stride, scale_stride;
};
// Grid (expert_rows, slots), one wave each. A route outside the bank reads expert 0 (the family's own route check
// reports it; nothing is read out of bounds).
template <unsigned Bits>
__global__ __launch_bounds__(32) void routed_valu(RoutedArgs p) {
    using S = fmt::Storage<Bits>;
    const unsigned lane = threadIdx.x, output = blockIdx.x, slot = blockIdx.y;
    const std::uint32_t route = p.routes[slot];
    const std::uint32_t expert = route < p.experts ? route : 0U;
    fmt::DeviceTable<Bits> table;
    __builtin_memcpy(&table, p.tables + static_cast<std::size_t>(expert) * kBoundTableWords, sizeof(table));
    const std::size_t matrix_row = static_cast<std::size_t>(expert) * p.expert_rows + output;
    const std::uint8_t* row = p.tiles + matrix_row * S::row_bytes(p.width);
    const float row_scale = p.row_scale[matrix_row];
    const iu4r_a8::ActivationWords* codes = p.codes + static_cast<std::size_t>(slot) * p.code_stride;
    const float* scales = p.scales + static_cast<std::size_t>(slot) * p.scale_stride;
    const unsigned blocks = p.width / fmt::kTile;
    float acc = 0.0F;
    for (unsigned block = 0; block < blocks; ++block) {
        const std::uint8_t* tile = row + static_cast<std::size_t>(block) * S::tile_bytes;
        const float tile_sum = tile_dot(decode_tile<Bits>(tile, lane, table), codes[block * 32U + lane]);
        acc = fmt::fold_tile(tile_sum, row_scale, scales[block], acc);
    }
    if (lane == 0U) p.out[static_cast<std::size_t>(slot) * p.out_stride + output] = acc;
}

// output[h] += down[s * width + h] * route_weights[s], slots in ascending order (the family's accumulation).
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void routed_accumulate(const float* down, const float* route_weights, unsigned slots,
                                                             unsigned width, float* output) {
    const unsigned h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= width) return;
    float current = output[h];
    for (unsigned s = 0; s < slots; ++s) current = current + down[static_cast<std::size_t>(s) * width + h] * route_weights[s];
    output[h] = current;
}

struct ScatterRowsArgs {
    float* row[kMaxBoundRows];
};
// Grid (outputs / 256, rows).
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void scatter_rows(const float* in, ScatterRowsArgs out, unsigned outputs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < outputs) out.row[blockIdx.y][i] = in[static_cast<std::size_t>(blockIdx.y) * outputs + i];
}

}  // namespace strix::core::rot_lut_bound
