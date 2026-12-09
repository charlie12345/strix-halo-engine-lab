#pragma once
// HIP bodies of rot-lut4-g32-v1 (strix/weight/formats/rot_lut_g32.hpp): one weight image, three evaluations, and the
// input pack that feeds them. 32-lane waves throughout.
//
//   pack_a8          the hoisted input pack: every 256-block of every input row is rotated once (iu4r-h256-v1) and
//                    coded as signed A8 with one FP32 scale (core::iu4r::stage_row_block, the existing shared body).
//                    Both integer evaluations read this image; nothing rotates inside an output loop.
//   rows_valu<M>     M = 1 .. 4 input rows. One wave per output: lane l decodes word l of the tile (8 levels, two byte
//                    selects) and takes two signed 4-byte dots per input row; xor shuffles make the eight K32 sums.
//   tile_iu8         M = 5 .. 64. One wave per 16 x 16 output tile: the same words decoded into the B operand of the
//                    signed 8-bit 16 x 16 x 16 tensor step, two steps per K32 group. Elements keep the even / odd byte
//                    order of the A8 image inside a K8 word on both operands (an integer sum has no order).
//   Both end every group and every tile with weight::rot_lut::fold_group / fold_tile, so each output element sees the
//   same FP32 operations in the same order: rows_valu and tile_iu8 are bitwise equal for the same input row
//   (tests/hip_rot_lut_g32_parity_tests.hip; the host statement is reference_dot_lanes == reference_tile16).
//
//   pack_f16         rotated input rows as FP16 (RNE), for the FP16 evaluation.
//   tile_f16         large M: weights are read from the 256-entry (tier, code) FP16 table, copied once into LDS
//                    (512 B), so the K loop holds no scale arithmetic; the row scale multiplies the FP32 sum once.
//                    Its own numerical identity (FP16 operands), not bit-equal to the integer evaluations.
//
// These are operand bodies and no-model kernels (fixture and bench). A model path binds them as an operand trait of
// its existing shared family (dense rows, grouped MoE, head), it does not launch these kernels as a second family.
// Home: shared (HIP backend core).
#include "core/lowprec_hip/iu4r_row_dot.hpp"
#include "core/lowprec_hip/iu8_wmma.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::core::rot_lut4 {

namespace fmt = weight::rot_lut;
using Storage = fmt::Lut4Storage;
using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Bits16x16 = std::uint16_t __attribute__((ext_vector_type(16)));

inline constexpr unsigned kMaxRowsValu = 4U, kMaxRowsInteger = 64U;

// Input pack (A8): codes[row * width / 8 + block * 32 + lane], scales[row * width / 256 + block].
struct PackA8Args {
    const float* input;                // rows x width
    iu4r_a8::ActivationWords* codes;   // rows x width / 8
    float* scales;                     // rows x width / 256
    unsigned rows, width;
};
// Input pack (FP16): rows x width rotated values.
struct PackF16Args {
    const float* input;
    std::uint16_t* output;
    unsigned rows, width;
};
// Integer evaluations. out[input * outputs + output].
struct IntegerArgs {
    const std::uint8_t* tiles;                 // outputs rows of width / 256 tiles (4-byte aligned)
    const float* row_scale;                    // outputs
    fmt::Lut4Table table;
    const iu4r_a8::ActivationWords* codes;     // PackA8Args::codes
    const float* scales;                       // PackA8Args::scales
    float* out;
    unsigned outputs, inputs, width;
};
// FP16 evaluation. out[input * outputs + output].
struct F16Args {
    const std::uint8_t* tiles;
    const float* row_scale;
    const std::uint16_t* lut;                  // weight::rot_lut::fp16_lut, 256 entries
    const std::uint16_t* input;                // PackF16Args::output
    float* out;
    unsigned outputs, inputs, width;
};

__device__ __forceinline__ std::uint32_t load_word(const std::uint8_t* p) {
    std::uint32_t w;
    __builtin_memcpy(&w, p, sizeof(w));
    return w;
}

__global__ __launch_bounds__(32) void pack_a8(PackA8Args p) {
    const unsigned row = blockIdx.y;
    const float* x = p.input + static_cast<std::size_t>(row) * p.width;
    iu4r::stage_row_block([x](unsigned k) { return x[k]; }, threadIdx.x, blockIdx.x,
                          p.codes + static_cast<std::size_t>(row) * (p.width / 8U),
                          p.scales + static_cast<std::size_t>(row) * (p.width / fmt::kTile));
}

__global__ __launch_bounds__(32) void pack_f16(PackF16Args p) {
    const unsigned lane = threadIdx.x;
    const std::size_t at = static_cast<std::size_t>(blockIdx.y) * p.width + blockIdx.x * fmt::kTile + lane * 8U;
    float x[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) x[j] = p.input[at + j];
    iu4r::rotate256_lane8(x, lane);
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) p.output[at + j] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(x[j]));
}

// M = 1 .. 4: grid = outputs, one wave each.
template <unsigned M>
__global__ __launch_bounds__(32) void rows_valu(IntegerArgs p) {
    static_assert(M >= 1U && M <= kMaxRowsValu);
    const unsigned lane = threadIdx.x, output = blockIdx.x;
    const unsigned blocks = p.width / fmt::kTile;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(output) * Storage::row_bytes(p.width);
    const float row_scale = p.row_scale[output];
    float acc[M];
#pragma unroll
    for (unsigned m = 0; m < M; ++m) acc[m] = 0.0F;
    for (unsigned block = 0; block < blocks; ++block) {
        const std::uint8_t* tile = row + static_cast<std::size_t>(block) * Storage::tile_bytes;
        const fmt::LevelWords levels = fmt::decode8(load_word(tile + lane * 4U), p.table);
        const std::uint32_t tiers = load_word(tile + Storage::tier_offset);
#pragma unroll
        for (unsigned m = 0; m < M; ++m) {
            const auto a = p.codes[static_cast<std::size_t>(m) * (p.width / 8U) + block * 32U + lane];
            int dot = STRIX_HIP_SUDOT4(true, __builtin_bit_cast(int, levels.even), true, __builtin_bit_cast(int, a.even), 0, false);
            dot = STRIX_HIP_SUDOT4(true, __builtin_bit_cast(int, levels.odd), true, __builtin_bit_cast(int, a.odd), dot, false);
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);  // every lane now holds the sum of its K32 group
            float tile_sum = 0.0F;
#pragma unroll
            for (unsigned g = 0; g < fmt::kGroups; ++g)
                tile_sum = fmt::fold_group((tiers >> (4U * g)) & 15U, __shfl(dot, static_cast<int>(4U * g), 32), tile_sum);
            acc[m] = fmt::fold_tile(tile_sum, row_scale, p.scales[static_cast<std::size_t>(m) * blocks + block], acc[m]);
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned m = 0; m < M; ++m) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[m];
    }
}

// M = 5 .. 64: grid = (outputs / 16, inputs / 16), rounded up, one wave each. Lane l carries output n0 + l % 16 (B) and
// input m0 + l % 16 (A); element e of its accumulator is input m0 + l / 16 + 2 e.
__global__ __launch_bounds__(32) void tile_iu8(IntegerArgs p) {
    const unsigned lane = threadIdx.x, lane_column = lane % 16U, lane_row = lane / 16U;
    const unsigned output = blockIdx.x * 16U + lane_column, input = blockIdx.y * 16U + lane_column;
    const unsigned first_input = blockIdx.y * 16U + lane_row;
    const unsigned blocks = p.width / fmt::kTile;
    const bool has_output = output < p.outputs, has_input = input < p.inputs;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(has_output ? output : 0U) * Storage::row_bytes(p.width);
    const auto* codes = p.codes + static_cast<std::size_t>(has_input ? input : 0U) * (p.width / 8U);
    const float row_scale = p.row_scale[has_output ? output : 0U];
    const std::uint32_t keep_output = has_output ? ~0U : 0U, keep_input = has_input ? ~0U : 0U;
    Float8 acc{};
    for (unsigned block = 0; block < blocks; ++block) {
        const std::uint8_t* tile = row + static_cast<std::size_t>(block) * Storage::tile_bytes;
        const std::uint32_t tiers = load_word(tile + Storage::tier_offset);
        Float8 tile_sum{};
        for (unsigned g = 0; g < fmt::kGroups; ++g) {
            iu8_wmma::Accumulator sum{};
#pragma unroll
            for (unsigned step = 0; step < 2U; ++step) {
                const unsigned word = 4U * g + 2U * step;  // two K8 words per K16 step
                // Rows outside the matrix read row 0 (always present) and are masked to zero: no branch in the K loop.
                const fmt::LevelWords w0 = fmt::decode8(load_word(tile + word * 4U), p.table);
                const fmt::LevelWords w1 = fmt::decode8(load_word(tile + word * 4U + 4U), p.table);
                const auto a0 = codes[block * 32U + word], a1 = codes[block * 32U + word + 1U];
                const iu8_wmma::Fragment b{__builtin_bit_cast(int, w0.even & keep_output), __builtin_bit_cast(int, w0.odd & keep_output),
                                           __builtin_bit_cast(int, w1.even & keep_output), __builtin_bit_cast(int, w1.odd & keep_output)};
                const iu8_wmma::Fragment a{__builtin_bit_cast(int, a0.even & keep_input), __builtin_bit_cast(int, a0.odd & keep_input),
                                           __builtin_bit_cast(int, a1.even & keep_input), __builtin_bit_cast(int, a1.odd & keep_input)};
                sum = iu8_wmma::signed_k16(a, b, sum);
            }
            const unsigned tier = (tiers >> (4U * g)) & 15U;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) tile_sum[e] = fmt::fold_group(tier, sum[e], tile_sum[e]);
        }
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned m = first_input + 2U * e;
            const float activation_scale = p.scales[static_cast<std::size_t>(m < p.inputs ? m : 0U) * blocks + block];
            acc[e] = fmt::fold_tile(tile_sum[e], row_scale, activation_scale, acc[e]);
        }
    }
    if (!has_output) return;
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) {
        const unsigned m = first_input + 2U * e;
        if (m < p.inputs) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[e];
    }
}

// Large M: grid as tile_iu8. Operand elements are in ascending K.
__global__ __launch_bounds__(32) void tile_f16(F16Args p) {
    __shared__ std::uint16_t lut[256];
    const unsigned lane = threadIdx.x, lane_column = lane % 16U, lane_row = lane / 16U;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) lut[lane * 8U + j] = p.lut[lane * 8U + j];
    __syncthreads();
    const unsigned output = blockIdx.x * 16U + lane_column, input = blockIdx.y * 16U + lane_column;
    const unsigned first_input = blockIdx.y * 16U + lane_row;
    const bool has_output = output < p.outputs, has_input = input < p.inputs;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(has_output ? output : 0U) * Storage::row_bytes(p.width);
    const std::uint16_t* x = p.input + static_cast<std::size_t>(has_input ? input : 0U) * p.width;
    Float8 acc{};
    for (unsigned k16 = 0; k16 < p.width / 16U; ++k16) {
        const std::uint8_t* tile = row + static_cast<std::size_t>(k16 / 16U) * Storage::tile_bytes;
        const unsigned step = k16 % 16U;
        // Rows outside the matrix read row 0 (always present); their sums are never stored.
        const std::uint32_t tier = (load_word(tile + Storage::tier_offset) >> (4U * (step / 2U))) & 15U;
        const std::uint32_t w0 = load_word(tile + step * 8U), w1 = load_word(tile + step * 8U + 4U);
        Bits16x16 b, a;
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            b[j] = lut[(tier << 4U) | ((w0 >> (4U * j)) & 15U)];
            b[8U + j] = lut[(tier << 4U) | ((w1 >> (4U * j)) & 15U)];
        }
        __builtin_memcpy(&a, x + static_cast<std::size_t>(k16) * 16U, sizeof(a));
        acc = STRIX_HIP_WMMA_F16(__builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, b), acc);
    }
    if (!has_output) return;
    const float row_scale = p.row_scale[output];
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) {
        const unsigned m = first_input + 2U * e;
        if (m < p.inputs) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[e] * row_scale;
    }
}

inline bool shape_admitted(unsigned outputs, unsigned inputs, unsigned width) {
    return outputs != 0U && inputs != 0U && fmt::admits(width) && (outputs + 15U) / 16U <= 65535U && inputs <= 65535U;
}

inline hipError_t launch_pack_a8(const PackA8Args& p, hipStream_t stream) {
    if (!shape_admitted(1U, p.rows, p.width)) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Wave32, pack_a8, dim3(p.width / fmt::kTile, p.rows), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}
inline hipError_t launch_pack_f16(const PackF16Args& p, hipStream_t stream) {
    if (!shape_admitted(1U, p.rows, p.width)) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Wave32, pack_f16, dim3(p.width / fmt::kTile, p.rows), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}
// The lane schedule for exactly p.inputs = 1 .. 4 rows.
inline hipError_t launch_rows_valu(const IntegerArgs& p, hipStream_t stream) {
    if (!shape_admitted(p.outputs, p.inputs, p.width) || p.inputs > kMaxRowsValu) return hipErrorInvalidValue;
    switch (p.inputs) {
    case 1U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<1U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 2U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<2U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 3U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<3U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    default: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<4U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    }
    return hipGetLastError();
}
// The tensor schedule for any number of rows (the fixture also runs it at M = 1 .. 4 against the lane schedule).
inline hipError_t launch_tile_iu8(const IntegerArgs& p, hipStream_t stream) {
    if (!shape_admitted(p.outputs, p.inputs, p.width)) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, tile_iu8, dim3((p.outputs + 15U) / 16U, (p.inputs + 15U) / 16U), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}
// M = 1 .. 4 -> rows_valu, 5 .. 64 -> tile_iu8: one identity, the schedule follows the row count.
inline hipError_t launch_integer(const IntegerArgs& p, hipStream_t stream) {
    if (p.inputs > kMaxRowsInteger) return hipErrorInvalidValue;
    return p.inputs <= kMaxRowsValu ? launch_rows_valu(p, stream) : launch_tile_iu8(p, stream);
}
inline hipError_t launch_tile_f16(const F16Args& p, hipStream_t stream) {
    if (!shape_admitted(p.outputs, p.inputs, p.width)) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, tile_f16, dim3((p.outputs + 15U) / 16U, (p.inputs + 15U) / 16U), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}

}  // namespace strix::core::rot_lut4
