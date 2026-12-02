#pragma once

#include "strix/serve/resident_dense_policy.hpp"

#if defined(__HIPCC__)
#include "core/controller_block_plan.hpp"
#include "core/fma_bf16_rows.hpp"

namespace strix::serve {

// The short controller uses a wave FP32 dot. Its prefill-only image and
// fused gate epilogues bind WMMA, even when the ordinary dense call is tight.
struct ResidentHipControllerRows {
    ResidentDensePolicy policy;
    bool packed_decode;

    [[nodiscard]] bool allow_tiled(unsigned rows) const noexcept {
        return !packed_decode || policy.prefers_candidate(rows);
    }

    [[nodiscard]] unsigned fused_row_limit(unsigned rows) const noexcept {
        return allow_tiled(rows) ? core::controller_block::kMaxRows : exec::kCohortTableMaxRows;
    }
};

struct ResidentHipDenseRows {
    ResidentDensePolicy policy;
    unsigned max_outputs;
    bool verify;
    bool tight_groups;
    bool packed_window = false;

    [[nodiscard]] bool preserves_decode_rows(unsigned rows) const noexcept {
        return verify && !policy.prefers_candidate(rows);
    }

    [[nodiscard]] bool admits(const float* input, unsigned width, unsigned rows,
                              std::span<const core::Bf16RowProjection> projections) const {
        using namespace core::fma_rows;
        if (admits_gemm(input, width, rows, projections)) return true;
        if (!tight_groups && !verify) return bf16_rows_call_admitted(input, width, rows, projections, max_outputs);
        const auto purpose = verify ? Bf16RowsPurpose::verify : Bf16RowsPurpose::automatic;
        return bf16_rows_input_aligned(input) &&
            core::for_each_bf16_projection_group<core::dense_linear::kTightGroupMax>(projections, true,
                [&](auto group) {
                    return bf16_rows_path(width, rows, group, max_outputs, purpose) != Bf16RowsPath::refused &&
                        (!verify || core::image_routes_order_free(input, width, rows, group, true));
                });
    }

    hipError_t enqueue(const float* input, unsigned width, unsigned rows,
                       std::span<const core::Bf16RowProjection> projections, hipStream_t stream) const {
        using namespace core::fma_rows;
        const bool gemm = admits_gemm(input, width, rows, projections);
        const auto purpose = verify && !gemm ? Bf16RowsPurpose::verify : Bf16RowsPurpose::automatic;
        const auto launch = [&](std::span<const core::Bf16RowProjection> group) {
            return enqueue_bf16_rows(input, width, rows, group, max_outputs, stream, nullptr, purpose, packed_window);
        };
        if (tight_groups && !gemm)
            return core::for_each_bf16_projection_group<core::dense_linear::kTightGroupMax>(projections, hipSuccess, launch);
        return core::for_each_bf16_projection_group<kGroupMax>(projections, hipSuccess, launch);
    }

private:
    [[nodiscard]] bool admits_gemm(const float* input, unsigned width, unsigned rows,
                                   std::span<const core::Bf16RowProjection> projections) const {
        return verify && policy.prefers_candidate(rows) &&
            core::fma_rows::bf16_wide_gemm_admitted(input, width, rows, projections, max_outputs);
    }
};

}  // namespace strix::serve

#else
#include "cuda/core/dense/bf16_rows.hpp"

namespace strix::serve {

// Eager dispatch can create its K tables on demand. Prepare them ahead of
// capture only once a forward reaches the candidate's live-row regime.
class ResidentCudaDenseTables {
public:
    cudaError_t prepare(const ResidentDensePolicy& policy, ResidentAppendKind kind, bool packed,
                        unsigned rows, cuda_core::BigCtx* context, std::span<const unsigned> widths) {
        if (ready_ || !context || kind == ResidentAppendKind::prefill ||
            (policy.packed_route(kind, packed, rows) != ResidentDenseRows::tensor && !policy.prefers_candidate(rows)))
            return cudaSuccess;
        const auto status = cuda_core::dense_big_prepare_bf16(widths, *context);
        ready_ = status == cudaSuccess;
        return status;
    }

private:
    bool ready_ = false;
};

// The FP32 router may switch to the BF16-weight MMA3 tile only as a numerical candidate.
// Unsupported shapes follow the bound FP32 router, including its validation.
template <class Incumbent>
cudaError_t enqueue_resident_cuda_router(const ResidentDensePolicy& policy, ResidentAppendKind kind,
                                        const cuda_core::DenseWeight& weights, unsigned rows,
                                        std::span<const float> input, std::span<float> logits,
                                        cudaStream_t stream, cuda_core::BigCtx* context, Incumbent incumbent) {
    if (kind != ResidentAppendKind::prefill && policy.prefers_candidate(rows) && context &&
        weights.format == cuda_core::WeightFormat::bf16 &&
        input.size() >= std::size_t{rows} * weights.in && logits.size() >= std::size_t{rows} * weights.out) {
        const core::Bf16RowProjection projection{static_cast<const std::uint16_t*>(weights.data),
                                                 weights.out, logits.data()};
        const auto projections = std::span<const core::Bf16RowProjection>(&projection, 1U);
        if (cuda_core::detail::resident_wide_bf16_gemm_admitted({input.data(), weights.in, projections}, rows))
            return cuda_core::enqueue_bf16_dense_rows(input.data(), weights.in, rows, projections, stream,
                cuda_core::DenseArith::mma3, context, nullptr, core::Bf16Operand::fp32, nullptr,
                ResidentDenseRows::tensor);
    }
    return incumbent(weights, rows, input, logits, stream);
}

}  // namespace strix::serve

#endif
