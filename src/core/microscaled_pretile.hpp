#pragma once

#include "strix/weight/formats/microscaled.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRIX_PRETILE_HD __host__ __device__
#else
#define STRIX_PRETILE_HD
#endif

namespace strix::core::microscaled_pretile {

namespace packed = weight::microscaled;
using Nvfp4 = packed::PackedOperand<packed::MatrixFormat::nvfp4>;

inline constexpr unsigned kColumns = 32U;
inline constexpr unsigned kInputs = Nvfp4::kStageColumns;
inline constexpr unsigned kVectorBytes = 16U;
inline constexpr unsigned kScaleBytes = kInputs / Nvfp4::kBlockColumns;
inline constexpr unsigned kPanelBytes = kColumns * (2U * kVectorBytes + kScaleBytes);

inline constexpr unsigned kWideColumns = 128U;

constexpr std::size_t matrix_bytes(std::size_t inputs, std::size_t outputs, unsigned columns = kColumns) {
    if ((columns != kColumns && columns != kWideColumns) || inputs == 0U || outputs == 0U ||
        inputs % kInputs != 0U || outputs % columns != 0U ||
        outputs / kColumns > std::numeric_limits<std::size_t>::max() / kPanelBytes / (inputs / kInputs))
        return 0U;
    return outputs / kColumns * (inputs / kInputs) * kPanelBytes;
}

// Paired gate/up panels store gate c..c+15 followed by the matching up columns.
// Plain down panels use logical output order. Each panel keeps K64 stages
// consecutive, with two planes of 16-byte code vectors and one scale dword plane.
template<bool Paired>
STRIX_PRETILE_HD constexpr unsigned panel_column(unsigned column, unsigned outputs) {
    if constexpr (!Paired) return column;
    const unsigned half = outputs / 2U;
    const unsigned local = column % half;
    return 32U * (local / 16U) + local % 16U + (column >= half ? 16U : 0U);
}

template<bool Paired>
STRIX_PRETILE_HD constexpr unsigned logical_column(unsigned column, unsigned outputs) {
    if constexpr (!Paired) return column;
    return column / 32U * 16U + column % 16U + (column % 32U >= 16U ? outputs / 2U : 0U);
}

STRIX_PRETILE_HD constexpr std::size_t panel_offset(unsigned inputs, unsigned column, unsigned k) {
    return (std::size_t{column / kColumns} * (inputs / kInputs) + k / kInputs) * kPanelBytes;
}

template<class Byte>
struct Lane {
    Byte *lo, *hi, *scales;
};

template<class Byte>
STRIX_PRETILE_HD Lane<Byte> address(Byte* image, unsigned inputs, unsigned column, unsigned k) {
    auto* panel = image + panel_offset(inputs, column, k);
    const auto lane = column % kColumns;
    return {panel + lane * kVectorBytes, panel + (kColumns + lane) * kVectorBytes,
            panel + 2U * kColumns * kVectorBytes + lane * kScaleBytes};
}

template<class To, class From>
STRIX_PRETILE_HD void copy_vector(To* to, const From* from) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(__builtin_assume_aligned(to, kVectorBytes), __builtin_assume_aligned(from, kVectorBytes),
                     kVectorBytes);
#else
    __builtin_memcpy(to, from, kVectorBytes);
#endif
}

// One K32 half of a lane's K64 tile (half 0: inputs k..k+31, the lo vector; 1: k+32..k+63, the hi vector) with all
// four scales, for a reader that decodes only fragments 2 half and 2 half + 1 (register_wmma pretile_m128: each M64
// half decodes its own two K16 fragments). The vector is placed in both halves of the window, so take_fragment(i)
// returns load_tile64's codes and scale for every i / 2 == half, the same bytes; the other two fragments are not
// load_tile64's and must not be read. One 16-byte load instead of two.
template<class Byte>
STRIX_PRETILE_HD Nvfp4::Tile64 load_half(const Lane<Byte>& src, unsigned half) {
    Nvfp4::Tile64 tile;
    static_assert(offsetof(Nvfp4::Tile64::Codes64, third) == kVectorBytes);
    auto* codes = reinterpret_cast<std::uint8_t*>(&tile.codes);
    const Byte* vector = half != 0U ? src.hi : src.lo;
    __builtin_memcpy(codes, __builtin_assume_aligned(vector, kVectorBytes), kVectorBytes);
    __builtin_memcpy(codes + kVectorBytes, codes, kVectorBytes);
    __builtin_memcpy(&tile.scales, __builtin_assume_aligned(src.scales, kScaleBytes), kScaleBytes);
    return tile;
}

template<bool Paired>
struct Operand : Nvfp4 {
    const std::uint8_t* image;

    STRIX_PRETILE_HD Tile64 load_tile64(unsigned column, unsigned k) const {
        const auto src = address(image, static_cast<unsigned>(matrix.columns),
                                 panel_column<Paired>(column, static_cast<unsigned>(matrix.rows)), k);
        Tile64 tile;
        static_assert(offsetof(Tile64::Codes64, third) == kVectorBytes);
        auto* codes = reinterpret_cast<std::uint8_t*>(&tile.codes);
        __builtin_memcpy(codes, __builtin_assume_aligned(src.lo, kVectorBytes), kVectorBytes);
        __builtin_memcpy(codes + kVectorBytes, __builtin_assume_aligned(src.hi, kVectorBytes), kVectorBytes);
        __builtin_memcpy(&tile.scales, __builtin_assume_aligned(src.scales, kScaleBytes), kScaleBytes);
        return tile;
    }
    STRIX_PRETILE_HD Tile64 load_tile64_half(unsigned column, unsigned k, unsigned half) const {
        return load_half(address(image, static_cast<unsigned>(matrix.columns),
                                 panel_column<Paired>(column, static_cast<unsigned>(matrix.rows)), k), half);
    }
};

template<bool Paired>
STRIX_PRETILE_HD void repack_lane(const packed::PackedMatrix& matrix, std::uint8_t* image,
                                 unsigned column, unsigned k) {
    const auto n = static_cast<unsigned>(matrix.rows);
    const auto inputs = static_cast<unsigned>(matrix.columns);
    const auto src = Nvfp4{matrix}.tile16_address(logical_column<Paired>(column, n), k);
    const auto dst = address(image, inputs, column, k);
    copy_vector(dst.lo, src.codes);
    copy_vector(dst.hi, src.codes + kVectorBytes);
    __builtin_memcpy(__builtin_assume_aligned(dst.scales, kScaleBytes), src.scale_code, kScaleBytes);
}

// N128/K64 stores each row's two K32 vectors next to one another;
// the scale plane follows the complete matrix of code tiles.
STRIX_PRETILE_HD constexpr unsigned wide_logical_column(unsigned column, unsigned outputs, bool gate_up) {
    return gate_up ? column / 2U + (column % 2U) * (outputs / 2U) : column;
}

template<class Byte>
STRIX_PRETILE_HD Lane<Byte> wide_address(Byte* image, unsigned inputs, unsigned outputs,
                                       unsigned column, unsigned k) {
    const auto offset = ((std::size_t{column / kWideColumns} * (inputs / kInputs) + k / kInputs)
                         * kWideColumns + column % kWideColumns);
    auto* codes = image + offset * (2U * kVectorBytes);
    return {codes, codes + kVectorBytes,
            image + std::size_t{inputs} * outputs / 2U + offset * kScaleBytes};
}

struct WideOperand : Nvfp4 {
    const std::uint8_t* image;

    STRIX_PRETILE_HD Tile64 load_tile64(unsigned physical_column, unsigned k) const {
        const auto src = wide_address(image, static_cast<unsigned>(matrix.columns),
                                      static_cast<unsigned>(matrix.rows), physical_column, k);
        Tile64 tile;
        auto* codes = reinterpret_cast<std::uint8_t*>(&tile.codes);
        __builtin_memcpy(codes, __builtin_assume_aligned(src.lo, kVectorBytes), kVectorBytes);
        __builtin_memcpy(codes + kVectorBytes, __builtin_assume_aligned(src.hi, kVectorBytes), kVectorBytes);
        __builtin_memcpy(&tile.scales, __builtin_assume_aligned(src.scales, kScaleBytes), kScaleBytes);
        return tile;
    }
    STRIX_PRETILE_HD Tile64 load_tile64_half(unsigned physical_column, unsigned k, unsigned half) const {
        return load_half(wide_address(image, static_cast<unsigned>(matrix.columns),
                                      static_cast<unsigned>(matrix.rows), physical_column, k), half);
    }
};

template<bool Paired>
STRIX_PRETILE_HD void repack_wide_lane(const packed::PackedMatrix& matrix, std::uint8_t* image,
                                      unsigned column, unsigned k) {
    const auto n = static_cast<unsigned>(matrix.rows);
    const auto inputs = static_cast<unsigned>(matrix.columns);
    const auto src = Nvfp4{matrix}.tile16_address(wide_logical_column(column, n, Paired), k);
    const auto dst = wide_address(image, inputs, n, column, k);
    copy_vector(dst.lo, src.codes);
    copy_vector(dst.hi, src.codes + kVectorBytes);
    __builtin_memcpy(__builtin_assume_aligned(dst.scales, kScaleBytes), src.scale_code, kScaleBytes);
}

#if defined(__HIPCC__)
template<auto Matrix, bool Paired, bool Wide, class Expert>
__global__ __launch_bounds__(256) void repack(const Expert* experts, std::uint8_t* image,
                                             unsigned inputs, unsigned outputs, std::size_t bytes) {
    const unsigned expert = blockIdx.y;
    const auto matrix = experts[expert].*Matrix;
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stages = inputs / kInputs;
    if (index >= outputs * stages) return;
    // Lanes write adjacent output columns of one K64 stage.
    constexpr unsigned columns = Wide ? kWideColumns : kColumns;
    const unsigned stage = index / columns;
    const unsigned column = stage / stages * columns + index % columns;
    auto* destination = image + std::size_t{expert} * bytes;
    const auto k = stage % stages * kInputs;
    if constexpr (Wide) repack_wide_lane<Paired>(matrix, destination, column, k);
    else repack_lane<Paired>(matrix, destination, column, k);
}

template<auto Matrix, bool Paired, bool Wide = false, class Expert>
hipError_t enqueue(const Expert* experts, unsigned count, std::uint8_t* image,
                   unsigned inputs, unsigned outputs, hipStream_t stream) {
    const auto bytes = matrix_bytes(inputs, outputs, Wide ? kWideColumns : kColumns);
    if (!experts || !image || count == 0U || count > 65535U || bytes == 0U ||
        outputs > std::numeric_limits<unsigned>::max() / (inputs / kInputs))
        return hipErrorInvalidValue;
    const unsigned work = outputs * (inputs / kInputs);
    hipLaunchKernelGGL((repack<Matrix, Paired, Wide, Expert>), dim3((work - 1U) / 256U + 1U, count), dim3(256U), 0U,
                       stream, experts, image, inputs, outputs, bytes);
    return hipGetLastError();
}
#endif

}  // namespace strix::core::microscaled_pretile

#undef STRIX_PRETILE_HD
