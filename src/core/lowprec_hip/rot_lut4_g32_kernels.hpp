#pragma once
// HIP bodies of rot-lut4-g32-v1 and rot-lut6-g32-v1 (strix/weight/formats/rot_lut_g32.hpp): one weight image, three
// evaluations, and the input pack that feeds them. 32-lane waves throughout; Bits = 4 or 6 is a template argument of
// the same bodies (the two widths differ only in the word decode and in the size of the FP16 table).
//
//   pack_a8          the hoisted input pack: every 256-block of every input row is rotated once (iu4r-h256-v1) and
//                    coded as signed A8 with one FP32 scale (core::iu4r::stage_row_block, the existing shared body).
//                    Both integer evaluations read this image; nothing rotates inside an output loop.
//   rows_valu<M>     M = 1 .. 4 input rows. One wave per output: lane l decodes word l of the tile into eight signed
//                    level bytes (lut4: the nibble is the selector of a 16-entry signed codebook, four byte selects and
//                    no sign step; lut6: two magnitude codebooks, a byte-mask pick and an in-byte sign) and takes two
//                    signed 4-byte dots per input row; xor shuffles make the eight K32 sums.
//   tile_iu8         M = 5 .. 64. One wave per 16 x 16 output tile: the same words decoded into the B operand of the
//                    signed 8-bit 16 x 16 x 16 tensor step, two steps per K32 group. Every lane works on the same
//                    group, so the group's storage is read once (one 16-byte load of its four code words; lut6 one
//                    more 8-byte load of its high plane). Elements keep the even / odd byte order of the A8 image
//                    inside a K8 word on both operands (an integer sum has no order).
//   Both end every group and every tile with weight::rot_lut::fold_group / fold_tile, so each output element sees the
//   same FP32 operations in the same order: rows_valu and tile_iu8 are bitwise equal for the same input row
//   (tests/hip_rot_lut_g32_parity_tests.hip; the host statement is reference_dot_lanes == reference_tile16).
//
//   pack_f16         rotated input rows as FP16 (RNE), for the FP16 evaluation.
//   tile_f16<Waves>  large M. A workgroup of 1, 2, 4 or 8 waves covers 16 outputs x 16 * Waves input rows. Per
//                    256-block the group decodes the 16 x 16 weight fragments (16 outputs x 16 K16 steps, 16 FP16
//                    values each) once from the (tier, code) FP16 table held in LDS (512 B lut4, 2 KB lut6) into an
//                    LDS stage that every wave then reads as its B operand: one decode serves all the input tiles of
//                    the group and the K loop holds no table lookup and no scale arithmetic. Two stages alternate, so
//                    one barrier per block separates the writers of a stage from its readers. Every output element
//                    is acc = wmma(a, b, acc) over ascending K16 steps whatever Waves is (bitwise the one-wave
//                    result); the row scale multiplies the FP32 sum once. Its own numerical identity (FP16
//                    operands), not bit-equal to the integer evaluations.
//
// Targets. The packs and rows_valu run on every wave32 target (the 4-byte dot is emulated where the instruction is
// missing). tile_iu8 and tile_f16 need the RDNA3 / RDNA3.5 tensor instructions and fragment layout: their launchers
// return hipErrorNotSupported on any other device (tensor_schedules_refusal() gives the reason) and launch nothing,
// so launch_integer has no route for 5 .. 64 rows there.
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
#include <string_view>

namespace strix::core::rot_lut_g32 {

namespace fmt = weight::rot_lut;
using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Bits16x16 = std::uint16_t __attribute__((ext_vector_type(16)));

inline constexpr unsigned kMaxRowsValu = 4U, kMaxRowsInteger = 64U, kMaxWavesF16 = 8U;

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
template <unsigned Bits>
struct IntegerArgs {
    // outputs rows of width / 256 tiles. The tensor schedule needs the address 4-byte aligned (GroupWords);
    // launch_tile_iu8 refuses any other. The lane schedule reads through unaligned word loads.
    const std::uint8_t* tiles;
    const float* row_scale;                    // outputs
    fmt::DeviceTable<Bits> table;              // weight::rot_lut::device_table(header)
    const iu4r_a8::ActivationWords* codes;     // PackA8Args::codes
    const float* scales;                       // PackA8Args::scales
    float* out;
    unsigned outputs, inputs, width;
};
// FP16 evaluation. out[input * outputs + output].
struct F16Args {
    const std::uint8_t* tiles;
    const float* row_scale;
    const std::uint16_t* lut;                  // weight::rot_lut::fp16_lut(header), 16 << Bits entries
    const std::uint16_t* input;                // PackF16Args::output
    float* out;
    unsigned outputs, inputs, width;
};

__device__ __forceinline__ std::uint32_t load_word(const std::uint8_t* p) {
    std::uint32_t w;
    __builtin_memcpy(&w, p, sizeof(w));
    return w;
}
struct LoadWord {
    __device__ __forceinline__ std::uint32_t operator()(const std::uint8_t* p) const { return load_word(p); }
};
// The storage of K32 group g of a tile in registers: its four code words from one 16-byte load and, lut6, the two
// words of its high plane from one 8-byte load. Tile and field offsets are multiples of 4, so every group is 4-byte
// aligned exactly when IntegerArgs::tiles is, which launch_tile_iu8 checks; that is what makes each a single load.
template <unsigned Bits>
struct GroupWords {
    std::uint32_t low[4];
    std::uint32_t high[2];
    __device__ __forceinline__ GroupWords(const std::uint8_t* tile, unsigned g) {
        const auto* aligned = static_cast<const std::uint8_t*>(__builtin_assume_aligned(tile, 4));
        __builtin_memcpy(low, aligned + 16U * g, sizeof(low));
        if constexpr (Bits == 6U) {
            __builtin_memcpy(high, aligned + fmt::Storage<Bits>::low_bytes + 8U * g, sizeof(high));
        } else {
            high[0] = high[1] = 0U;
        }
    }
};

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
template <unsigned Bits, unsigned M>
__global__ __launch_bounds__(32) void rows_valu(IntegerArgs<Bits> p) {
    static_assert(M >= 1U && M <= kMaxRowsValu);
    using S = fmt::Storage<Bits>;
    const unsigned lane = threadIdx.x, output = blockIdx.x;
    const unsigned blocks = p.width / fmt::kTile;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(output) * S::row_bytes(p.width);
    const float row_scale = p.row_scale[output];
    float acc[M];
#pragma unroll
    for (unsigned m = 0; m < M; ++m) acc[m] = 0.0F;
    for (unsigned block = 0; block < blocks; ++block) {
        const std::uint8_t* tile = row + static_cast<std::size_t>(block) * S::tile_bytes;
        const fmt::LevelWords levels = fmt::decode_tile_word(tile, lane, p.table, LoadWord{});
        const std::uint32_t tiers = load_word(tile + S::tier_offset);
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
template <unsigned Bits>
__global__ __launch_bounds__(32) void tile_iu8(IntegerArgs<Bits> p) {
    using S = fmt::Storage<Bits>;
    const unsigned lane = threadIdx.x, lane_column = lane % 16U, lane_row = lane / 16U;
    const unsigned output = blockIdx.x * 16U + lane_column, input = blockIdx.y * 16U + lane_column;
    const unsigned first_input = blockIdx.y * 16U + lane_row;
    const unsigned blocks = p.width / fmt::kTile;
    const bool has_output = output < p.outputs, has_input = input < p.inputs;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(has_output ? output : 0U) * S::row_bytes(p.width);
    const auto* codes = p.codes + static_cast<std::size_t>(has_input ? input : 0U) * (p.width / 8U);
    const float row_scale = p.row_scale[has_output ? output : 0U];
    Float8 acc{};
    for (unsigned block = 0; block < blocks; ++block) {
        const std::uint8_t* tile = row + static_cast<std::size_t>(block) * S::tile_bytes;
        const std::uint32_t tiers = load_word(tile + S::tier_offset);
        Float8 tile_sum{};
        // One loop body for the eight K32 groups. Left to itself hipcc unrolls this loop completely (sixteen tensor
        // operations in line), which about doubles the live vector registers and takes the kernel from 16 waves per
        // SIMD to 9; the rolled body is also the shorter code.
#pragma unroll 1
        for (unsigned g = 0; g < fmt::kGroups; ++g) {
            // Rows outside the matrix read row 0 (always present): no branch and no mask in the K loop. An element of
            // the integer product depends on its own output and input row only and an integer sum cannot fault, so
            // what those lanes compute reaches no stored element (the stores below skip them).
            const GroupWords<Bits> words(tile, g);
            iu8_wmma::Accumulator sum{};
#pragma unroll
            for (unsigned step = 0; step < 2U; ++step) {
                const unsigned word = 2U * step;  // two K8 words per K16 step
                const fmt::LevelWords w0 = fmt::decode_group_word(words.low, words.high, word, p.table);
                const fmt::LevelWords w1 = fmt::decode_group_word(words.low, words.high, word + 1U, p.table);
                const auto a0 = codes[block * 32U + 4U * g + word], a1 = codes[block * 32U + 4U * g + word + 1U];
                const iu8_wmma::Fragment b{__builtin_bit_cast(int, w0.even), __builtin_bit_cast(int, w0.odd),
                                           __builtin_bit_cast(int, w1.even), __builtin_bit_cast(int, w1.odd)};
                const iu8_wmma::Fragment a{__builtin_bit_cast(int, a0.even), __builtin_bit_cast(int, a0.odd),
                                           __builtin_bit_cast(int, a1.even), __builtin_bit_cast(int, a1.odd)};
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

// The B fragment of one output and one K16 step of a tile: 16 FP16 values in ascending K, each one table read at
// tier << Bits | code. lut is the table in LDS.
template <unsigned Bits>
__device__ __forceinline__ Bits16x16 f16_fragment(const std::uint8_t* tile, unsigned step, const std::uint16_t* lut) {
    using S = fmt::Storage<Bits>;
    const std::uint32_t base = ((load_word(tile + S::tier_offset) >> (4U * (step / 2U))) & 15U) << Bits;
    const std::uint32_t w0 = load_word(tile + step * 8U), w1 = load_word(tile + step * 8U + 4U);
    std::uint32_t high = 0U;  // lut6: half-words 2 step and 2 step + 1 of the high plane
    if constexpr (Bits == 6U) high = load_word(tile + S::low_bytes + step * 4U);
    Bits16x16 b;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        b[j] = lut[base | ((w0 >> (4U * j)) & 15U) | (((high >> (2U * j)) & 3U) << 4U)];
        b[8U + j] = lut[base | ((w1 >> (4U * j)) & 15U) | (((high >> (16U + 2U * j)) & 3U) << 4U)];
    }
    return b;
}

// Large M: grid = (outputs / 16, inputs / (16 Waves)), rounded up, Waves waves each. Wave v of a group carries the
// input tile blockIdx.y * Waves + v; lanes and accumulator elements as in tile_iu8, operand elements in ascending K.
template <unsigned Bits, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void tile_f16(F16Args p) {
    static_assert(Waves == 1U || Waves == 2U || Waves == 4U || Waves == 8U);
    using S = fmt::Storage<Bits>;
    constexpr unsigned kThreads = 32U * Waves, kEntries = fmt::kTiers << Bits, kFragments = 256U;  // 16 outputs x 16 steps
    __shared__ std::uint16_t lut[kEntries];
    __shared__ Bits16x16 stage[2][kFragments];  // [block parity][step * 16 + output column]
    const unsigned thread = threadIdx.x, lane = thread % 32U, wave = thread / 32U;
    const unsigned lane_column = lane % 16U, lane_row = lane / 16U;
#pragma unroll
    for (unsigned i = 0; i < kEntries / kThreads; ++i) lut[i * kThreads + thread] = p.lut[i * kThreads + thread];
    __syncthreads();
    const unsigned input_tile = blockIdx.y * Waves + wave;
    const unsigned output = blockIdx.x * 16U + lane_column, input = input_tile * 16U + lane_column;
    const unsigned first_input = input_tile * 16U + lane_row;
    const bool has_output = output < p.outputs, has_input = input < p.inputs;
    // Rows outside the matrix read row 0 (always present); their sums are never stored.
    const std::uint16_t* x = p.input + static_cast<std::size_t>(has_input ? input : 0U) * p.width;
    const unsigned blocks = p.width / fmt::kTile;
    Float8 acc{};
    for (unsigned block = 0; block < blocks; ++block) {
        Bits16x16* fragments = stage[block % 2U];
        // Decode: fragment f = step * 16 + column, kFragments / kThreads per thread. The readers of this stage (two
        // blocks ago) all passed the barrier of the previous block, so it is free to overwrite.
        const auto decode = [&](unsigned i) {
            const unsigned f = i * kThreads + thread, row = blockIdx.x * 16U + f % 16U;
            const std::uint8_t* tile = p.tiles + static_cast<std::size_t>(row < p.outputs ? row : 0U) * S::row_bytes(p.width) +
                                       static_cast<std::size_t>(block) * S::tile_bytes;
            fragments[f] = f16_fragment<Bits>(tile, f / 16U, lut);
        };
        if constexpr (kFragments / kThreads <= 2U) {
#pragma unroll
            for (unsigned i = 0; i < kFragments / kThreads; ++i) decode(i);
        } else {  // 4 or 8 fragments per thread: a rolled loop keeps the registers of one fragment
#pragma nounroll
            for (unsigned i = 0; i < kFragments / kThreads; ++i) decode(i);
        }
        __syncthreads();
        const std::uint16_t* block_input = x + static_cast<std::size_t>(block) * fmt::kTile;
#pragma unroll 4
        for (unsigned step = 0; step < 16U; ++step) {
            Bits16x16 a;
            __builtin_memcpy(&a, block_input + step * 16U, sizeof(a));
            acc = STRIX_HIP_WMMA_F16(__builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, fragments[step * 16U + lane_column]), acc);
        }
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

// Why the current device cannot run the tensor schedules (tile_iu8, tile_f16), or empty when it can. The answer comes
// from the device the process runs on, not from the build (one binary carries code for several architectures): the
// same per-device record the launch macros consult, so a query costs no device call after the first.
inline std::string_view tensor_schedules_refusal() { return hip::arch::detail::current_device_caps().rdna3_refusal; }
inline bool tensor_schedules_available() { return tensor_schedules_refusal().empty(); }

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
template <unsigned Bits>
inline hipError_t launch_rows_valu(const IntegerArgs<Bits>& p, hipStream_t stream) {
    if (!shape_admitted(p.outputs, p.inputs, p.width) || p.inputs > kMaxRowsValu) return hipErrorInvalidValue;
    switch (p.inputs) {
    case 1U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 1U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 2U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 2U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 3U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 3U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    default: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 4U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    }
    return hipGetLastError();
}
// The tensor schedule for any number of rows (the fixture also runs it at M = 1 .. 4 against the lane schedule).
// hipErrorInvalidValue for tiles that are not 4-byte aligned (the kernel loads a group's words as aligned words).
// hipErrorNotSupported, and no launch, on a device without the RDNA3-layout tensor instructions.
template <unsigned Bits>
inline hipError_t launch_tile_iu8(const IntegerArgs<Bits>& p, hipStream_t stream) {
    if (!shape_admitted(p.outputs, p.inputs, p.width)) return hipErrorInvalidValue;
    if ((reinterpret_cast<std::uintptr_t>(p.tiles) & 3U) != 0U) return hipErrorInvalidValue;
    if (!tensor_schedules_available()) return hipErrorNotSupported;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, tile_iu8<Bits>, dim3((p.outputs + 15U) / 16U, (p.inputs + 15U) / 16U), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}
// M = 1 .. 4 -> rows_valu, 5 .. 64 -> tile_iu8: one identity, the schedule follows the row count. Where tile_iu8 is
// not supported, 5 .. 64 rows return hipErrorNotSupported (the caller splits them into launches of at most 4 rows).
template <unsigned Bits>
inline hipError_t launch_integer(const IntegerArgs<Bits>& p, hipStream_t stream) {
    if (p.inputs > kMaxRowsInteger) return hipErrorInvalidValue;
    return p.inputs <= kMaxRowsValu ? launch_rows_valu(p, stream) : launch_tile_iu8(p, stream);
}

// Waves of a tile_f16 group for a row count: the smallest of 1, 2, 4, 8 that holds every input tile, 8 beyond that.
constexpr unsigned f16_waves(unsigned inputs) noexcept {
    const unsigned tiles = (inputs + 15U) / 16U;
    return tiles <= 1U ? 1U : tiles <= 2U ? 2U : tiles <= 4U ? 4U : kMaxWavesF16;
}
// waves = 0 chooses f16_waves(p.inputs); the result does not depend on it. hipErrorNotSupported, and no launch, on a
// device without the RDNA3-layout tensor instructions.
template <unsigned Bits>
inline hipError_t launch_tile_f16(const F16Args& p, hipStream_t stream, unsigned waves = 0U) {
    if (!shape_admitted(p.outputs, p.inputs, p.width)) return hipErrorInvalidValue;
    if (!tensor_schedules_available()) return hipErrorNotSupported;
    if (waves == 0U) waves = f16_waves(p.inputs);
    const dim3 grid((p.outputs + 15U) / 16U, (p.inputs + 16U * waves - 1U) / (16U * waves));
    switch (waves) {
    case 1U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_f16<Bits, 1U>), grid, dim3(32U), 0U, stream, p); break;
    case 2U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_f16<Bits, 2U>), grid, dim3(64U), 0U, stream, p); break;
    case 4U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_f16<Bits, 4U>), grid, dim3(128U), 0U, stream, p); break;
    case 8U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_f16<Bits, 8U>), grid, dim3(256U), 0U, stream, p); break;
    default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

}  // namespace strix::core::rot_lut_g32
