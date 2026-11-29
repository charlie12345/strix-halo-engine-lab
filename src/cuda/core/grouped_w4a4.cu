#include "grouped_w4a4.hpp"

#include "arch/sm120/grouped_w4a4.cuh"
#include "../arch/native_nvfp4.hpp"

namespace strix::cuda::core::grouped_w4a4 {
namespace {
namespace contract = ::strix::moe_core::grouped_w4a4;

template <class T>
cudaError_t quantize_rows(const contract::QuantizeArgs<T>& args, cudaStream_t stream, contract::ScaleRule rule) {
    if (!args.source || args.rows == 0U || args.source_row < args.width ||
        reinterpret_cast<std::uintptr_t>(args.source) % 16U != 0U || (args.source_row * sizeof(T)) % 16U != 0U ||
        !contract::fits_quantize(args.output, args.width, args.terms))
        return cudaErrorInvalidValue;
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    if (args.terms == 2U) {
        if (rule == contract::ScaleRule::mse)
            sm120::quantize_rows<T, true, 2U><<<(args.rows + 7U) / 8U, 256, 0, stream>>>(args);
        else
            sm120::quantize_rows<T, false, 2U><<<(args.rows + 7U) / 8U, 256, 0, stream>>>(args);
    } else if (rule == contract::ScaleRule::mse)
        sm120::quantize_rows<T, true><<<(args.rows + 7U) / 8U, 256, 0, stream>>>(args);
    else
        sm120::quantize_rows<T><<<(args.rows + 7U) / 8U, 256, 0, stream>>>(args);
    return cudaGetLastError();
}

template <unsigned Terms, unsigned Outputs, unsigned Rows, unsigned Stages>
cudaError_t launch_projection(const contract::Args& args, cudaStream_t stream) {
    using Layout = sm120::TileLayout<Outputs, Rows>;
    constexpr unsigned smem = sm120::tile_smem_bytes(Outputs, Rows, Stages, Terms);
    if constexpr (smem > sm120::kMaxSharedBytes) {
        return cudaErrorNotSupported;
    } else {
        const unsigned slices = ::strix::moe_core::grouped_microscaled::tile_row_slices(
            args.tiles.max_tile_rows, contract::kMaxTileRows, Rows);
        const dim3 grid(args.tiles.outputs / Outputs, slices, args.tiles.count);
        const auto attr = cudaFuncSetAttribute(sm120::projection<Terms, Outputs, Rows, Stages>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        if (attr != cudaSuccess) return attr;
        sm120::projection<Terms, Outputs, Rows, Stages><<<grid, Layout::threads, smem, stream>>>(args);
        return cudaGetLastError();
    }
}

template <unsigned Terms, unsigned Outputs, unsigned Rows>
cudaError_t launch_stages(const contract::Args& args, cudaStream_t stream) {
    switch (args.tile.stages) {
        case 2U: return launch_projection<Terms, Outputs, Rows, 2U>(args, stream);
        case 3U: return launch_projection<Terms, Outputs, Rows, 3U>(args, stream);
        case 4U: return launch_projection<Terms, Outputs, Rows, 4U>(args, stream);
        default: return launch_projection<Terms, Outputs, Rows, sm120::stage_count(Terms)>(args, stream);
    }
}

template <unsigned Terms>
cudaError_t launch_tile(const contract::Args& args, cudaStream_t stream) {
    if (args.tile.outputs == 64U)
        return args.tile.rows == 64U ? launch_stages<Terms, 64U, 64U>(args, stream)
                                     : launch_stages<Terms, 64U, 128U>(args, stream);
    return args.tile.rows == 64U ? launch_stages<Terms, 128U, 64U>(args, stream)
                                 : launch_stages<Terms, 128U, 128U>(args, stream);
}
}  // namespace

cudaError_t quantize(const contract::QuantizeArgs<float>& args, cudaStream_t stream, contract::ScaleRule rule) {
    return quantize_rows(args, stream, rule);
}
cudaError_t quantize(const contract::QuantizeArgs<std::uint16_t>& args, cudaStream_t stream, contract::ScaleRule rule) {
    return quantize_rows(args, stream, rule);
}

cudaError_t launch(const contract::Args& args, cudaStream_t stream) {
    if (!contract::fits(args)) return cudaErrorInvalidValue;
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    const auto submit = [&](const contract::Args& work) {
        return work.terms == 2U ? launch_tile<2U>(work, stream) : launch_tile<1U>(work, stream);
    };
    const auto status = submit(args);
    if (status != cudaErrorNotSupported || args.tile == contract::Tile{}) return status;
    auto incumbent = args;
    incumbent.tile = {};
    return contract::fits(incumbent) ? submit(incumbent) : status;
}

}  // namespace strix::cuda::core::grouped_w4a4
