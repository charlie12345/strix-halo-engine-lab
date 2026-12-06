#include "hip_prompt_projection.hpp"

#include "../hip_q8_rows_sites.hpp"
#include "../hip_dense_f16_tiled.hpp"
#include "strix/hip_check.hpp"

namespace strix::core::prompt_projection {
namespace {

struct PromptLinearF32 {
    using Input = float;
    q8_rows::Segments segments;
    const unsigned char* input0;
    std::uint64_t input_stride;
    std::uint32_t width, outputs, out_stride;
    float* out;
    const float* bias;
    bool round;

    __device__ void store(unsigned column, unsigned row, float value) const {
        out[std::size_t{row} * out_stride + column] =
            round ? ops::glu::epilogue<ops::glu::Round::bf16>(value, bias, column) : value;
    }
};

PromptLinearF32 site(const Q8Rows& v) {
    return {q8_rows::segments({{v.weights, v.outputs}}), reinterpret_cast<const unsigned char*>(v.input),
            std::uint64_t{v.input_stride} * sizeof(float), v.width, v.outputs, v.output_stride,
            v.output, v.bias, v.round_bf16};
}

}  // namespace

static_assert(kMinRows == q8_rows::tiled::kBM, "the published admission rows are the tile rows");

bool supports_q8_f16(const Q8Rows& v) {
    namespace tile = q8_rows::tiled;
    return v.rows >= kMinRows && v.weights && v.input && v.output &&
           v.input_stride >= v.width && v.input_stride <= UINT32_MAX / sizeof(float) &&
           v.output_stride >= v.outputs && v.input_stride % 4U == 0U &&
           reinterpret_cast<std::uintptr_t>(v.input) % 16U == 0U &&
           tile::supported(site(v), v.rows, tile::kF32) &&
           hip::arch::detail::current_device_caps().rdna3_refusal.empty();
}

bool try_q8_f16(const Q8Rows& v, void* stream) {
    if (!supports_q8_f16(v)) return false;
    namespace tile = q8_rows::tiled;
    // Inline FP32 input staging does not use a stream scratch image. Use the
    // compact output tile for wide-K matrices and preserve the original store.
    tile::launch(site(v), v.rows, static_cast<hipStream_t>(stream), false, tile::kF32, 0U, 0U);
    hip_check(hipGetLastError(), "Q8 FP16 prompt projection");
    return true;
}

}  // namespace strix::core::prompt_projection
