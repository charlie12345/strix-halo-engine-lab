#pragma once

// Register-B W6 decode projection (TURBO, STRIX_W6_REGISTER_B=1, default off).
//
// Mechanism: one CTA owns 64 output columns (four waves of 16) and up to 16/32/48 activation rows. Activations go
// through LDS once per K64 stage; the weights never do. Each lane half reads one K32 block of its column per stage
// (one 16 B code load, one 8 B high-bit load, two FP16 scales), unpacks the 6-bit codes straight to exact BF16 and
// trades its unit with the other half through a lane-xor-16 shuffle, so every lane holds both K16 fragments of the
// block. The next stage's weight words are issued before the current stage's WMMAs (one-stage register prefetch).
// Each K32 block is a two-WMMA chain from zero whose sum is scaled by the block's FP16 scale into the FP32
// accumulator (scale after accumulate). Rows <= 16 split K into 4 (or 2) slices with a fixed-order reduce.
//
// The operand is a load-time copy of the resident tiled Q6P32 image (same codes and scales, no requantisation).
// Lossy versus the incumbent BF16(d x code) operand: TURBO class.

#include "core/round_store.hpp"
#include "core/row_transforms.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/lowprec/q6p32.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/q6p_registry.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace strix::lowprec::hip_backend::w6_register_b {

namespace gpu = strix::device::native;

inline constexpr std::string_view kIdentity = "q6p32-hip-register-b-k64@1";
inline constexpr unsigned kStageK = 64U, kCtaColumns = 64U, kPanelColumns = 128U;

[[nodiscard]] inline bool enabled() noexcept {
    static const bool on = env_flag_default_off("STRIX_W6_REGISTER_B");
    return on;
}

// Logical K slices are a function of the shape only: every slice is a chain from zero and the slices are summed in
// ascending order, so a row's bits never depend on the live height. Small heights run the slices on separate CTAs
// (short serial chains, combine launch); taller ones run all slices in one CTA (no partial traffic).
[[nodiscard]] constexpr unsigned logical_slices(unsigned inputs) noexcept {
    const unsigned stages = inputs / kStageK;
    return stages % 4U == 0U && stages != 0U ? 4U : stages % 2U == 0U && stages != 0U ? 2U : 1U;
}
[[nodiscard]] constexpr unsigned slices_for(unsigned rows, unsigned inputs) noexcept {
    return rows > 16U ? 1U : logical_slices(inputs);
}

// Operand planes, all indexed by (panel = column / 128, stage, column % 128):
//   codes  32 B: lane half h holds bytes [16 h, 16 h + 16): its unit of block 0, then its unit of block 1;
//               byte p of a unit packs the low nibbles of elements 2p (bits 0..3) and 2p + 1 (bits 4..7).
//   high   4 words: word 2 h + b = high 2-bit pairs of half h's unit of block b, nibble p for elements 2p, 2p + 1.
//   scales 2 x FP16 per (panel, stage), block-major: [panel][stage][block][128].
// Half h owns K16 unit h of each block (unit 0 = K 0..15 of the block, unit 1 = K 16..31).
struct Planes {
    const std::uint8_t* codes;
    const std::uint32_t* high;
    const std::uint16_t* scales;
};

struct Sink {
    float* data;
    unsigned pitch, columns;
    TensorEpilogue epilogue;
    float softcap;

    __device__ __forceinline__ void store(unsigned row, unsigned column, float value) const {
        if (column >= columns) return;
        if (epilogue == TensorEpilogue::bf16_softcap) value = core::row_transforms::bf16_softcap(value, softcap);
        else if (epilogue == TensorEpilogue::bf16) value = core::round_stored<core::RoundStore::separate>(value);
        data[std::size_t{row} * pitch + column] = value;
    }
};

namespace kernel {

using Bf16x16 = short __attribute__((ext_vector_type(16)));
using F32x8 = float __attribute__((ext_vector_type(8)));

// Two 6-bit codes (low nibbles in one byte, high pairs in a 4-bit field) -> two exact BF16 values (code - 32).
__device__ __forceinline__ std::uint32_t code_pair(std::uint32_t nibbles, std::uint32_t pairs) {
    const auto first = static_cast<float>(static_cast<int>((nibbles & 15U) | ((pairs & 3U) << 4U)) - 32);
    const auto second = static_cast<float>(static_cast<int>(((nibbles >> 4U) & 15U) | ((pairs & 12U) << 2U)) - 32);
    return (__builtin_bit_cast(std::uint32_t, first) >> 16U) | (__builtin_bit_cast(std::uint32_t, second) & 0xffff0000U);
}

// This half's 16 values of one block, plus the other half's through the lane-xor-16 shuffle: unit 0 then unit 1.
__device__ __forceinline__ void block_fragments(std::uint32_t lo, std::uint32_t hi, std::uint32_t pairs, unsigned half,
                                                Bf16x16& unit0, Bf16x16& unit1) {
    std::uint32_t mine[8], theirs[8];
#pragma unroll
    for (unsigned p = 0U; p < 8U; ++p) {
        const std::uint32_t word = p < 4U ? lo : hi;
        mine[p] = code_pair((word >> (8U * (p % 4U))) & 0xffU, (pairs >> (4U * p)) & 15U);
    }
#pragma unroll
    for (unsigned p = 0U; p < 8U; ++p)
        theirs[p] = static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(mine[p]), 16, 32));
    __builtin_memcpy(&unit0, half == 0U ? mine : theirs, sizeof(unit0));
    __builtin_memcpy(&unit1, half == 0U ? theirs : mine, sizeof(unit1));
}

__device__ __forceinline__ Bf16x16 lds_fragment(const std::uint16_t* row) {
    Bf16x16 out;
    __builtin_memcpy(&out, row, sizeof(out));
    return out;
}

template <unsigned RowTile, unsigned Slices>
__global__ __launch_bounds__(128, 6) void project(const std::uint16_t* __restrict__ x, Planes planes,
                                                 float* __restrict__ partials, Sink sink, unsigned rows,
                                                 unsigned padded_columns, unsigned inputs) {
    constexpr unsigned kFragments = RowTile / 16U, kPitch = kStageK + 8U;
    __shared__ std::uint16_t xs[RowTile][kPitch];
    const unsigned tid = threadIdx.x, wave = tid / 32U, lane = tid % 32U, c = lane % 16U, half = lane / 16U;
    const unsigned panel = blockIdx.x / 2U;
    const unsigned in_panel = (blockIdx.x % 2U) * kCtaColumns + 16U * wave + c;
    const unsigned column = blockIdx.x * kCtaColumns + 16U * wave + c;
    const unsigned row0 = blockIdx.y * RowTile;
    const unsigned stages = inputs / kStageK, logical = logical_slices(inputs), per_logical = stages / logical;
    const unsigned per_slice = stages / Slices;
    const unsigned first = blockIdx.z * per_slice, last = first + per_slice;

    const std::size_t lane_cell = std::size_t{panel} * stages * kPanelColumns + in_panel;
    const auto* codes = planes.codes + lane_cell * 32U + 16U * half;
    const auto* high = planes.high + lane_cell * 4U + 2U * half;
    const auto* scales = planes.scales + std::size_t{panel} * stages * 2U * kPanelColumns + in_panel;
    const auto fetch = [&](unsigned stage, uint4& q, uint2& h, std::uint16_t& d0, std::uint16_t& d1) {
        q = *reinterpret_cast<const uint4*>(codes + std::size_t{stage} * kPanelColumns * 32U);
        h = *reinterpret_cast<const uint2*>(high + std::size_t{stage} * kPanelColumns * 4U);
        d0 = scales[std::size_t{stage} * 2U * kPanelColumns];
        d1 = scales[std::size_t{stage} * 2U * kPanelColumns + kPanelColumns];
    };

    F32x8 acc[kFragments], total[kFragments];
#pragma unroll
    for (unsigned f = 0U; f < kFragments; ++f) acc[f] = total[f] = F32x8{};
    uint4 q_next;
    uint2 h_next;
    std::uint16_t d0_next, d1_next;
    fetch(first, q_next, h_next, d0_next, d1_next);
    const unsigned stage_row = tid / 8U, stage_col = (tid % 8U) * 8U;

    for (unsigned stage = first; stage < last; ++stage) {
#pragma unroll
        for (unsigned f = 0U; f < kFragments; ++f) {
            const unsigned row = row0 + 16U * f + stage_row;
            const uint4 v = row < rows
                ? *reinterpret_cast<const uint4*>(x + std::size_t{row} * inputs + stage * kStageK + stage_col)
                : make_uint4(0U, 0U, 0U, 0U);
            *reinterpret_cast<uint4*>(&xs[16U * f + stage_row][stage_col]) = v;
        }
        __syncthreads();
        const uint4 q = q_next;
        const uint2 h = h_next;
        const float d0 = static_cast<float>(__builtin_bit_cast(_Float16, d0_next));
        const float d1 = static_cast<float>(__builtin_bit_cast(_Float16, d1_next));
        if (stage + 1U < last) fetch(stage + 1U, q_next, h_next, d0_next, d1_next);
#pragma unroll
        for (unsigned block = 0U; block < 2U; ++block) {
            Bf16x16 w0, w1;
            block_fragments(block == 0U ? q.x : q.z, block == 0U ? q.y : q.w, block == 0U ? h.x : h.y, half, w0, w1);
            const float d = block == 0U ? d0 : d1;
#pragma unroll
            for (unsigned f = 0U; f < kFragments; ++f) {
                const std::uint16_t* xr = &xs[16U * f + c][32U * block];
                F32x8 sum{};
                sum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lds_fragment(xr), w0, sum);
                sum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lds_fragment(xr + 16U), w1, sum);
#pragma unroll
                for (unsigned j = 0U; j < 8U; ++j) acc[f][j] = __builtin_fmaf(sum[j], d, acc[f][j]);
            }
        }
        // End of a logical slice inside this CTA: fold it in ascending slice order (the combine's order).
        if constexpr (Slices == 1U) {
            if ((stage + 1U) % per_logical == 0U) {
                const bool lead = stage + 1U == per_logical;
#pragma unroll
                for (unsigned f = 0U; f < kFragments; ++f) {
#pragma unroll
                    for (unsigned j = 0U; j < 8U; ++j) total[f][j] = lead ? acc[f][j] : total[f][j] + acc[f][j];
                    acc[f] = F32x8{};
                }
            }
        }
        __syncthreads();
    }
    // acc[f][j] -> row row0 + 16 f + 2 j + half, this lane's column.
#pragma unroll
    for (unsigned f = 0U; f < kFragments; ++f)
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            const unsigned row = row0 + 16U * f + 2U * j + half;
            if (row >= rows) continue;
            if constexpr (Slices > 1U)
                partials[(std::size_t{blockIdx.z} * rows + row) * padded_columns + column] = acc[f][j];
            else
                sink.store(row, column, total[f][j]);
        }
}

// Slices summed in ascending order, then the projection's epilogue.
template <unsigned Slices>
__global__ __launch_bounds__(256) void combine(const float* __restrict__ partials, Sink sink, unsigned rows,
                                              unsigned padded_columns) {
    const std::size_t cell = std::size_t{blockIdx.x} * 256U + threadIdx.x;
    if (cell >= std::size_t{rows} * sink.columns) return;
    const auto row = static_cast<unsigned>(cell / sink.columns), column = static_cast<unsigned>(cell % sink.columns);
    float sum = partials[std::size_t{row} * padded_columns + column];
#pragma unroll
    for (unsigned s = 1U; s < Slices; ++s) sum += partials[(std::size_t{s} * rows + row) * padded_columns + column];
    sink.store(row, column, sum);
}

}  // namespace kernel

class Image {
public:
    // Copies the codes and scales of a resident tiled Q6P32 image (device) into the register-B planes.
    [[nodiscard]] static std::unique_ptr<Image> from_tiled(const std::uint8_t* tiled, unsigned outputs, unsigned inputs,
                                                           gpu::Stream stream) {
        if (inputs == 0U || inputs % kStageK != 0U || outputs == 0U) return {};
        namespace w6 = strix::lowprec::w6;
        const auto tiled_bytes = w6::storage_bytes(w6::tiled_outputs(outputs), inputs);
        std::vector<std::uint8_t> source(tiled_bytes);
        gpu::copy(source.data(), tiled, tiled_bytes, gpu::device_to_host, stream);
        gpu::synchronize(stream);
        const unsigned padded = (outputs + kPanelColumns - 1U) / kPanelColumns * kPanelColumns;
        const unsigned stages = inputs / kStageK;
        const auto cells = std::size_t{padded} * stages;
        std::vector<std::uint8_t> codes(cells * 32U);
        std::vector<std::uint32_t> high(cells * 4U);
        std::vector<std::uint16_t> scales(cells * 2U);
        for (unsigned column = 0U; column < outputs; ++column) {
            const unsigned panel = column / kPanelColumns, in_panel = column % kPanelColumns;
            for (unsigned stage = 0U; stage < stages; ++stage) {
                const std::size_t cell = (std::size_t{panel} * stages + stage) * kPanelColumns + in_panel;
                for (unsigned block = 0U; block < 2U; ++block) {
                    const auto at = w6::tiled_block_offsets(inputs, column, 2U * stage + block);
                    std::memcpy(&scales[(std::size_t{panel} * stages + stage) * 2U * kPanelColumns +
                                        block * kPanelColumns + in_panel], source.data() + at.d, 2U);
                    for (unsigned unit = 0U; unit < 2U; ++unit) {
                        std::uint32_t low[2], bits;
                        std::memcpy(low, source.data() + at.qs + 8U * unit, sizeof(low));
                        std::memcpy(&bits, source.data() + at.qh + 4U * unit, sizeof(bits));
                        auto* out = codes.data() + cell * 32U + 16U * unit + 8U * block;
                        std::uint32_t pairs = 0U;
                        for (unsigned p = 0U; p < 8U; ++p) {
                            const int a = q6p::tile_code(low[p / 4U], bits, 2U * p) + 32;
                            const int b = q6p::tile_code(low[p / 4U], bits, 2U * p + 1U) + 32;
                            out[p] = static_cast<std::uint8_t>((a & 15) | ((b & 15) << 4));
                            pairs |= static_cast<std::uint32_t>(((a >> 4) & 3) | (((b >> 4) & 3) << 2)) << (4U * p);
                        }
                        high[cell * 4U + 2U * unit + block] = pairs;
                    }
                }
            }
        }
        auto image = std::unique_ptr<Image>(new Image(outputs, inputs, padded, codes.size(), high.size(), scales.size()));
        gpu::copy(image->codes_.data(), codes.data(), codes.size(), gpu::host_to_device, stream);
        gpu::copy(image->high_.data(), high.data(), high.size() * sizeof(std::uint32_t), gpu::host_to_device, stream);
        gpu::copy(image->scales_.data(), scales.data(), scales.size() * sizeof(std::uint16_t), gpu::host_to_device,
                  stream);
        gpu::synchronize(stream);
        return image;
    }

    [[nodiscard]] std::size_t partial_floats(unsigned rows) const noexcept {
        const unsigned s = slices_for(rows, inputs_);
        return s > 1U ? std::size_t{s} * rows * padded_ : 0U;
    }

    // x: rows x inputs BF16 (row pitch = inputs); partials: >= partial_floats(rows) floats.
    [[nodiscard]] hipError_t project(const std::uint16_t* x, unsigned rows, float* output, unsigned pitch,
        TensorEpilogue epilogue, float softcap, float* partials, gpu::Stream stream) const {
        if (rows == 0U || rows > 64U) return hipErrorInvalidValue;
        const Sink sink{output, pitch, outputs_, epilogue, softcap};
        const Planes planes{codes_.data(), high_.data(), scales_.data()};
        const auto launch = [&]<unsigned RowTile, unsigned Slices>() {
            const dim3 grid(padded_ / kCtaColumns, (rows + RowTile - 1U) / RowTile, Slices);
            hipLaunchKernelGGL((kernel::project<RowTile, Slices>), grid, dim3(128), 0, stream, x, planes, partials, sink,
                               rows, padded_, inputs_);
            if constexpr (Slices > 1U) {
                const auto cells = std::size_t{rows} * outputs_;
                hipLaunchKernelGGL((kernel::combine<Slices>), dim3(static_cast<unsigned>((cells + 255U) / 256U)),
                                   dim3(256), 0, stream, partials, sink, rows, padded_);
            }
            return hipGetLastError();
        };
        const unsigned s = slices_for(rows, inputs_);
        if (s == 4U) return launch.template operator()<16U, 4U>();
        if (s == 2U) return launch.template operator()<16U, 2U>();
        if (rows <= 16U) return launch.template operator()<16U, 1U>();
        if (rows <= 32U || rows > 48U) return launch.template operator()<32U, 1U>();
        return launch.template operator()<48U, 1U>();
    }

private:
    Image(unsigned outputs, unsigned inputs, unsigned padded, std::size_t codes, std::size_t high, std::size_t scales)
        : outputs_(outputs), inputs_(inputs), padded_(padded), codes_(codes), high_(high), scales_(scales) {}

    unsigned outputs_, inputs_, padded_;
    gpu::Buffer<std::uint8_t> codes_;
    gpu::Buffer<std::uint32_t> high_;
    gpu::Buffer<std::uint16_t> scales_;
};

}  // namespace strix::lowprec::hip_backend::w6_register_b
