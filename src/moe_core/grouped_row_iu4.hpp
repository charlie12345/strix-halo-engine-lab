#pragma once
// Bind the expert-major row-image plan to the shared rotated IU4 GEMM.
#include "moe_core/grouped_iu4a4_contract.hpp"
#include "moe_core/grouped_row_image.hpp"

namespace strix::moe_core::grouped_row_iu4 {

namespace i4 = grouped_iu4a4;
using grouped_row_image::Side;
using grouped_row_image::Plan;
inline constexpr char kIdentity[] = "grouped-iu4a4-rot-mxfp4-rows-v1";

enum class Route : std::uint8_t { sweep, bf16, iu4 };

[[nodiscard]] constexpr Route select(bool iu4_image, bool bf16_tile, bool force_sweep, std::uint64_t assignments, unsigned experts) {
    if (force_sweep || !grouped_row_image::use_grouped_tile(iu4_image || bf16_tile, assignments, experts)) return Route::sweep;
    return iu4_image ? Route::iu4 : Route::bf16;
}

[[nodiscard]] inline bool supported(unsigned input, unsigned output) {
    return i4::supported(input, output, false) && input <= i4::kMaxRowInputs;
}

[[nodiscard]] constexpr std::size_t workspace_bytes(unsigned rows, unsigned input) {
    return i4::act_image_bytes(rows, input);
}

}  // namespace strix::moe_core::grouped_row_iu4

#if defined(__HIPCC__)
#include "core/iu4a4_dense.hpp"
#include "core/mxfp4_rows_operand.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/lowprec/capability.hpp"

#include <span>

namespace strix::moe_core::grouped_row_iu4 {

namespace dense = core::iu4a4_dense;

inline bool device_supported() {
    const auto& device = hip::arch::detail::current_device_caps();
    return device.rdna3_refusal.empty() &&
           lowprec::capabilities(lowprec::device_for_gfx(device.arch)).supports(lowprec::MatrixClass::iu4);
}

struct Mxfp4Source {
    core::Mxfp4RowsOperand matrix;
    __device__ __forceinline__ float requantise(unsigned column, unsigned block, unsigned outputs, std::uint8_t* dst) const {
        const auto value = [&](unsigned i) {
            const unsigned k = block * i4::rot::kBlock + i;
            const auto* packed = matrix.rows + std::size_t{column} * matrix.row_bytes + k / 32U * 17U;
            const auto code = (static_cast<unsigned>(packed[1U + k % 32U / 2U]) >> (4U * (k & 1U))) & 15U;
            const auto bits = core::Mxfp4RowsOperand::weight_bf16(code, weight::scalar_float::e8m0(packed[0]));
            return weight::scalar_float::u2f(bits << 16U);
        };
        return i4::rot::requantise_values(value, block, column, outputs, dst);
    }
};

inline hipError_t prepare_mxfp4(i4::ExpertImage image, std::span<const std::uint8_t* const> experts,
                                unsigned inputs, unsigned outputs, hipStream_t stream) {
    if (!supported(inputs, outputs) || !image.codes || !image.steps || experts.size() != image.experts ||
        image.code_bytes != i4::image_code_bytes(inputs, outputs) || image.step_floats != i4::image_step_floats(inputs, outputs))
        return hipErrorInvalidValue;
    for (std::size_t e = 0; e < experts.size(); ++e) {
        const Mxfp4Source source{{experts[e], core::Mxfp4RowsOperand::row_image_bytes(inputs)}};
        dense::enqueue_requantise_source(source, inputs, outputs, image.codes + e * image.code_bytes,
                                        image.steps + e * image.step_floats, stream);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    return hipSuccess;
}

struct Projection {
    i4::ExpertImage weights;
    float* output;
};

template <Side S>
struct TileSource {
    grouped_row_image::Plan plan;
    Projection projection;
    unsigned input, output, top_k, cap;

    __device__ __forceinline__ bool active(unsigned tile) const { return tile < *plan.tile_count; }
    __device__ __forceinline__ dense::GroupCta bind(unsigned tile) const {
        const unsigned e = plan.experts[tile], first = plan.begins[tile], left = plan.offsets[e + 1U] - first;
        const auto& image = projection.weights;
        const dense::Weights w{image.codes + std::size_t{e} * image.code_bytes, image.steps + std::size_t{e} * image.step_floats,
                               input, output};
        if constexpr (S == Side::gather)
            return {w, plan.rows, first, min(left, cap), projection.output + std::size_t{first} * output, output, nullptr};
        else
            return {w, nullptr, first, min(left, cap), projection.output, output, nullptr};
    }

    __device__ __forceinline__ std::size_t output_row(const dense::GroupCta& tile, unsigned r) const requires (S == Side::scatter) {
        return std::size_t{plan.rows[tile.first + r]} * top_k + plan.slots[tile.first + r];
    }
};

struct Bf16Out : dense::PlainOut {
    __device__ __forceinline__ float round(float value) const { return weight::scalar_float::bf16_round(value); }
};

template <Side S>
inline hipError_t launch(const float* x, unsigned rows, unsigned input, unsigned output, const Plan& plan, unsigned top_k,
                         unsigned cap, unsigned tiles, unsigned max_tile_rows, std::span<const Projection> projections,
                         std::uint8_t* workspace, hipStream_t stream) {
    if (!x || !workspace || rows == 0U || !supported(input, output) || !plan.tile_count ||
        !dense::grouped_supported(input, output, false, tiles, max_tile_rows))
        return hipErrorInvalidValue;
    const auto code_bytes = i4::align256(dense::act_code_bytes(rows, input));
    const auto scale_bytes = i4::align256(dense::act_u_bytes(rows, input));
    const dense::Act act{workspace, reinterpret_cast<std::uint32_t*>(workspace + code_bytes),
                         reinterpret_cast<float*>(workspace + code_bytes + scale_bytes), rows, input};
    dense::enqueue_quantise_rows(x, input, act, stream);
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    for (const auto& projection : projections) {
        const TileSource<S> source{plan, projection, input, output, top_k, cap};
        dense::enqueue_grouped_gemm(source, tiles, max_tile_rows, output, act, stream, Bf16Out{});
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    return hipSuccess;
}

}  // namespace strix::moe_core::grouped_row_iu4
#endif
