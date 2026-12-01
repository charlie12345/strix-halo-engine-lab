#pragma once

#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "core/f16_tile_gemm.hpp"
#include "core/row_transforms.hpp"
#include "strix/device/runtime.hpp"
#include "strix/lowprec/q6p32.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <bit>
#include <iterator>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace strix::lowprec::hip_backend::w6 {

namespace gpu = strix::device::native;
namespace tile = strix::core::f16_tile_gemm;
namespace policy = strix::lowprec::w6;

[[nodiscard]] inline bool available() {
    const auto& device = hip::arch::detail::current_device_caps();
    return q6p::kernels_enabled() &&
        policy::supports_wmma(capabilities(device_for_gfx(device.arch)), device.rdna3_refusal.empty());
}

// The owner publishes a view only after the complete image is uploaded. The
// backing is immutable and can serve multiple consumers on the same device.
class ResidentImage {
public:
    [[nodiscard]] q6p::Tensor view() const noexcept {
        return {bytes_.data(), outputs_, inputs_, q6p::Kind::q6p32};
    }

    [[nodiscard]] static std::unique_ptr<ResidentImage> from_bf16_slice(const weight::Slice& tensor,
        unsigned outputs, unsigned inputs, gpu::Stream stream) {
        const auto row_bytes = std::uint64_t{inputs} * sizeof(std::uint16_t);
        if (!tensor.source || !policy::storage_bytes(outputs, inputs) ||
            tensor.range.bytes / row_bytes != outputs || tensor.range.bytes % row_bytes != 0U) return {};
        return upload<std::uint16_t>(outputs, inputs, inputs, stream,
            [&](unsigned first, std::span<std::uint16_t> host) {
                auto bytes = std::as_writable_bytes(host);
                weight::Slice rows;
                const auto offset = std::uint64_t{first} * inputs * sizeof(std::uint16_t);
                if (const auto status = weight::subslice(tensor, {offset, bytes.size()}, rows); !status)
                    throw std::runtime_error("slice W6 weights: " + status.detail);
                if (const auto status = weight::read_slice(rows, bytes); !status)
                    throw std::runtime_error("read W6 weights: " + status.detail);
                if constexpr (std::endian::native == std::endian::big) {
                    for (auto& bits : host) bits = static_cast<std::uint16_t>((bits << 8U) | (bits >> 8U));
                }
            });
    }

    [[nodiscard]] static std::unique_ptr<ResidentImage> from_device_bf16(std::span<const std::uint16_t> tensor,
        unsigned outputs, unsigned inputs, gpu::Stream stream) {
        if (inputs == 0U || tensor.size() / inputs < outputs) return {};
        return upload<std::uint16_t>(outputs, inputs, inputs, stream,
            [&](unsigned first, std::span<std::uint16_t> host) {
                gpu::copy(host.data(), tensor.data() + std::size_t{first} * inputs, host.size_bytes(),
                          gpu::device_to_host, stream);
                gpu::synchronize(stream);
            });
    }

    [[nodiscard]] static std::unique_ptr<ResidentImage> from_device_q8(std::span<const std::uint8_t> tensor,
        unsigned outputs, unsigned inputs, gpu::Stream stream) {
        const auto row_bytes = std::size_t{inputs / 32U} * 34U;
        if (row_bytes == 0U || tensor.size() / row_bytes < outputs) return {};
        return upload<std::uint8_t>(outputs, inputs, row_bytes, stream,
            [&](unsigned first, std::span<std::uint8_t> host) {
                gpu::copy(host.data(), tensor.data() + std::size_t{first} * row_bytes, host.size_bytes(),
                          gpu::device_to_host, stream);
                gpu::synchronize(stream);
            });
    }

private:
    ResidentImage(unsigned outputs, unsigned inputs, std::size_t bytes)
        : bytes_(bytes), outputs_(outputs), inputs_(inputs) {}

    template <class Scalar, class Read>
    [[nodiscard]] static std::unique_ptr<ResidentImage> upload(unsigned outputs, unsigned inputs,
        std::size_t source_row, gpu::Stream stream, Read read) {
        const auto bytes = policy::storage_bytes(outputs, inputs);
        if (bytes == 0U) return {};
        std::unique_ptr<ResidentImage> image;
        try {
            image.reset(new ResidentImage(outputs, inputs, bytes));
        } catch (const DeviceAllocationError&) {
            return {};
        }
        constexpr unsigned kChunkRows = 512U;
        const auto rows = std::min(kChunkRows, outputs);
        const auto dest_row = bytes / outputs;
        std::vector<Scalar> host(rows * source_row);
        std::vector<std::uint8_t> packed(rows * dest_row);
        for (unsigned first = 0U; first < outputs;) {
            const auto count = std::min(rows, outputs - first);
            const auto input = std::span(host).first(count * source_row);
            const auto output = std::span(packed).first(count * dest_row);
            read(first, input);
            if constexpr (std::is_same_v<Scalar, std::uint16_t>) {
                if (!q6p::quantize_bf16_q6p32(input, count, inputs, output)) return {};
            } else {
                // Nonfinite Q8_0 scales cannot be admitted as proposal weights.
                for (std::size_t b = 0U; b < input.size(); b += 34U)
                    if ((input[b + 1U] & 0x7cU) == 0x7cU) return {};
                q6p::requantize_q8_0_q6p32(input.data(), count, inputs, output.data());
            }
            gpu::copy(image->bytes_.data() + first * dest_row, output.data(), output.size(), gpu::host_to_device, stream);
            gpu::synchronize(stream);
            first += count;
        }
        return image;
    }

    gpu::Buffer<std::uint8_t> bytes_;
    unsigned outputs_, inputs_;
};

struct Projection {
    q6p::Tensor weights;
    float* output;
    bool round_bf16;
};

namespace detail {

struct Operand {
    static constexpr bool kNvfp4 = false;
    q6p::Tensor weights;

    struct Tile16 {
        std::uint32_t low[2], high;
        std::uint16_t scale;
    };

    template <bool>
    __device__ __forceinline__ Tile16 load_tile16(unsigned column, unsigned k) const {
        const auto row_bytes = std::size_t{weights.cols / 32U} * 26U;
        const auto* row = weights.base + column * row_bytes;
        const auto offset = q6p::block_offsets(weights.cols, k / 32U);
        const unsigned half = (k / 16U) % 2U;
        Tile16 fragment{};
        __builtin_memcpy(fragment.low, row + offset.qs + 8U * half, sizeof(fragment.low));
        __builtin_memcpy(&fragment.high, row + offset.qh + 4U * half, sizeof(fragment.high));
        __builtin_memcpy(&fragment.scale, row + offset.d, sizeof(fragment.scale));
        return fragment;
    }

    __device__ __forceinline__ void decode_bf16(const Tile16& fragment, std::uint32_t (&out)[8]) const {
        namespace bf16 = strix::attn_core::tile;
        const float d = static_cast<float>(__builtin_bit_cast(_Float16, fragment.scale));
#pragma unroll
        for (unsigned i = 0U; i < 8U; ++i) {
            const auto lo = static_cast<float>(q6p::tile_code(fragment.low[i / 4U], fragment.high, 2U * i));
            const auto hi = static_cast<float>(q6p::tile_code(fragment.low[i / 4U], fragment.high, 2U * i + 1U));
            out[i] = bf16::pack2<bf16::Operand::bf16>(d * lo, d * hi);
        }
    }
};

struct Store {
    Projection projection;

    __device__ __forceinline__ void put(unsigned, unsigned row, unsigned column, float value) const {
        if (column < projection.weights.rows)
            projection.output[std::size_t{row} * projection.weights.rows + column] =
                projection.round_bf16 ? core::round_stored<core::RoundStore::separate>(value) : value;
    }
};

struct Group {
    Projection projections[3];
};

template <class Schedule>
__global__ __launch_bounds__(Schedule::kThreads) void gemm(Group group, const std::uint16_t* a16, unsigned rows) {
    const auto projection = group.projections[blockIdx.z];
    const unsigned column = blockIdx.x * tile::kBN;
    if (column >= projection.weights.rows) return;
    tile::Args shape{};
    shape.a16 = a16;
    shape.a_row = projection.weights.cols;
    shape.rows = rows;
    shape.K = projection.weights.cols;
    shape.N = projection.weights.rows;
    __shared__ typename Schedule::Storage stage;
    const tile::PackedTileOrigin origin{blockIdx.y * Schedule::kRows, column};
    tile::core<tile::Layout::NK, Store, true, Operand, tile::UnpairedColumns, tile::DirectRows, Schedule, true>(
        shape, stage, Store{projection}, Operand{projection.weights}, {}, {}, origin);
}

template <class Schedule>
hipError_t launch(Group group, const std::uint16_t* activations, unsigned rows, unsigned columns, unsigned count,
                  hipStream_t stream) {
    const dim3 grid(1U + (columns - 1U) / tile::kBN, 1U + (rows - 1U) / Schedule::kRows, count);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm<Schedule>), grid, dim3(Schedule::kThreads), 0U, stream,
                         group, activations, rows);
    return hipGetLastError();
}

}  // namespace detail

// The group may share one BF16 activation image (Q/K/V or gate/up). B stays
// packed in VRAM, unpacked only during the shared tile's staging step.
[[nodiscard]] inline hipError_t project(const float* input, unsigned rows, unsigned width,
    std::span<const Projection> projections, std::span<std::uint16_t> activations, hipStream_t stream) {
    detail::Group group{};
    if (!input || !policy::rows_admitted(rows) || width == 0U || rows > activations.size() / width ||
        !activations.data() || reinterpret_cast<std::uintptr_t>(activations.data()) % 16U != 0U ||
        projections.empty() || projections.size() > std::size(group.projections)) return hipErrorInvalidValue;

    unsigned columns = 0U;
    for (std::size_t i = 0U; i < projections.size(); ++i) {
        const auto& projection = projections[i];
        if (!projection.output || !policy::matches(projection.weights, projection.weights.rows, width))
            return hipErrorInvalidValue;
        columns = std::max(columns, projection.weights.rows);
        group.projections[i] = projection;
    }
    if (!available()) return hipErrorNotSupported;
    const auto count = static_cast<unsigned>(projections.size());
    const auto status = core::pointwise::elements(std::size_t{rows} * width,
        core::row_transforms::StoreBf16Slice{input, activations.data(), width, width}, stream);
    if (status != hipSuccess) return status;
    if (rows <= 16U && width % 64U == 0U)
        return detail::launch<tile::TileSchedule<1U, 1U, 64U>>(group, activations.data(), rows, columns, count, stream);
    if (rows <= 32U)
        return detail::launch<tile::TileSchedule<2U, 1U>>(group, activations.data(), rows, columns, count, stream);
    return detail::launch<tile::TileSchedule<2U, 2U>>(group, activations.data(), rows, columns, count, stream);
}

}  // namespace strix::lowprec::hip_backend::w6
