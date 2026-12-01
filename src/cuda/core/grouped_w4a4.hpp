#pragma once
// CUDA launchers of the grouped W4A4 expert projection (contract: moe_core/grouped_w4a4.hpp; body: arch/sm120/grouped_w4a4.cuh,
// compiled into native images in strix_cuda_core_fp4). A missing matching image gives cudaErrorNotSupported.
#include <cuda_runtime.h>

#include <cstdint>

#include "moe_core/grouped_w4a4.hpp"
#include "moe_core/grouped_mxfp8.hpp"

namespace strix::cuda::core::grouped_w4a4 {

// cudaErrorInvalidValue when the arguments are not admitted (moe_core::grouped_w4a4::fits / fits_image). `rule` is the group
// scale rule of moe_core/nvfp4_act_rule.hpp (default nearest@1).
cudaError_t quantize(const moe_core::grouped_w4a4::QuantizeArgs<float>& args, cudaStream_t stream,
                     moe_core::grouped_w4a4::ScaleRule rule = moe_core::grouped_w4a4::ScaleRule::nearest);
cudaError_t quantize(const moe_core::grouped_w4a4::QuantizeArgs<std::uint16_t>& args, cudaStream_t stream,
                     moe_core::grouped_w4a4::ScaleRule rule = moe_core::grouped_w4a4::ScaleRule::nearest);
// NVFP4 weights only; the caller admits each tile with moe_core::grouped_w4a4::fits_tile.
cudaError_t launch(const moe_core::grouped_w4a4::Args& args, cudaStream_t stream);

// The block-scaled MMA ISA shares the native image admission of the W4A4 family.
bool native_mxfp8_supported();
cudaError_t launch_mxfp8(const ::strix::moe_core::grouped_microscaled::Args&, cudaStream_t);

// MXFP8 weights and activations. A supplied activated plane selects the
// fused gate-up epilogue. Weights remain in their checkpoint byte layout.
cudaError_t quantize_mxfp8(const moe_core::grouped_w4a4::QuantizeArgs<float>& args, cudaStream_t stream);
cudaError_t launch_mxfp8_image(const moe_core::grouped_w4a4::Args& args, cudaStream_t stream);

}  // namespace strix::cuda::core::grouped_w4a4
