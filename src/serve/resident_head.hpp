#pragma once

#include "strix/env_flags.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "core/resident_q8_rows.hpp"
#include "cuda/core/dense/bf16_row_abi.hpp"
#include "cuda/core/dense/rows_bf16_epilogue.cuh"

#include <cmath>
#endif

namespace strix::serve {

inline bool resident_batched_head_enabled() {
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_BATCHED_HEAD", true, EnvFlagMatch::exact);
    return enabled;
}

#if defined(__CUDACC__) && !defined(__HIPCC__)

inline cudaError_t enqueue_cuda_resident_bf16_head(const float* input, unsigned rows,
    const core::Bf16HeadShape& shape, unsigned pitch, const std::uint16_t* weights, std::span<float> logits,
    cudaStream_t stream) {
    if (!input || !weights || rows == 0U || shape.input_width == 0U || shape.live_outputs == 0U ||
        shape.live_outputs > shape.stored_outputs || pitch < shape.live_outputs ||
        logits.size() < shape.live_outputs || rows - 1U > (logits.size() - shape.live_outputs) / pitch ||
        !(shape.softcap > 0.0F) || !std::isfinite(shape.softcap))
        return cudaErrorInvalidValue;

    if (!cuda_core::detail::bf16_mma3_tile(shape.input_width, shape.live_outputs)) {
        // The single-row head takes the FP32 chain for this shape. Its tiled form keeps that same chain.
        return cuda_core::dense_bf16_fp32_softcap_rows(weights, input, logits.data(), shape.input_width,
            shape.live_outputs, rows, pitch, shape.softcap, stream);
    }

    // The aligned vocabulary already uses MMA3 at one row. The wide body preserves its K chains.
    if (pitch != shape.live_outputs) return cudaErrorInvalidValue;
    const cuda_core::DenseWeight weight{weights, cuda_core::WeightFormat::bf16, shape.live_outputs, shape.input_width};
    return core::enqueue_bf16_softcap_head(rows, {weights, shape.live_outputs, logits.data()}, shape.softcap, stream,
        [&](std::span<const core::Bf16RowProjection>) {
            float* output = logits.data();
            return rows > cuda_core::kMaxShortRows
                ? cuda_core::dense_bf16_mma3_rows_wide(&weight, &output, 1, input, rows, false, stream)
                : cuda_core::dense_rows(weight, input, output, rows, nullptr, stream, cuda_core::DenseArith::mma3);
        });
}

inline cudaError_t enqueue_cuda_resident_compact_head(const weight::ResidentMatrixView& matrix, unsigned live,
    unsigned pitch, const float* input, unsigned rows, std::span<float> scores, float cap, cudaStream_t stream,
    core::LowBitArithmetic arithmetic) {
    if (!head::pitched_rows_fit(rows, live, pitch, matrix.rows, scores.size()) || !(cap > 0.0F) || !std::isfinite(cap))
        return cudaErrorInvalidValue;
    if (matrix.storage == weight::kSP4TWeightStorage)
        return core::enqueue_resident_q8_softcap_head(matrix, pitch, input, rows, scores, cap, stream, arithmetic);

    if (!core::valid_resident_q8_rows(matrix, pitch, input, rows, scores.data())) return cudaErrorInvalidValue;
    const auto width = static_cast<unsigned>(matrix.columns);
    const cuda_core::DenseWeight weights{matrix.bytes.data(), cuda_core::WeightFormat::q8_0, pitch, width};
    // Choose the reduction using the live shape. Rounding the pitch to a tile boundary must not select MMA.
    const auto math = cuda_core::detail::bf16_mma3_tile(width, live)
        ? cuda_core::DenseArith::mma3 : cuda_core::DenseArith::fp32;
    const auto status = cuda_core::dense_rows(weights, input, scores.data(), rows, nullptr, stream, math);
    if (status != cudaSuccess) return status;
    return core::enqueue_bf16_head_softcap(rows, pitch, scores.data(), cap, stream);
}

#endif

}  // namespace strix::serve
