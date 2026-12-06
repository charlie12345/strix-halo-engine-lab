#pragma once

#include <cstdint>

namespace strix::core::prompt_projection {

// A complete row-major Q8_0 matrix and dense FP32 activation/output views.
// Strides count floats. The optional bias is applied before the BF16 store.
struct Q8Rows {
    const std::uint8_t* weights;
    const float* input;
    float* output;
    std::uint32_t width, outputs, rows, input_stride, output_stride;
    const float* bias = nullptr;
    bool round_bf16 = false;
};

// Rows of one tile: views of fewer rows are declined (the caller keeps its own route). Route plans that must agree
// with this admission (strix/prefill_dense_plan.hpp DenseRule::prompt_min_rows) read it from here.
inline constexpr std::uint32_t kMinRows = 256U;

[[nodiscard]] bool supports_q8_f16(const Q8Rows& rows);
// False means the view was declined and nothing was enqueued.
[[nodiscard]] bool try_q8_f16(const Q8Rows& rows, void* stream);

}  // namespace strix::core::prompt_projection
