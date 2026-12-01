#pragma once

// Inkling 2 Mini's target boundary of the shared device block-diffusion drafter (src/spec/dflash_resident.hpp): its
// stream, BF16 dense rows, embedding table + embedding norm, raw head rows and the committed tap plane (the DSpark tap
// plan, visits 5 / 23 / 41 / 48, which the drafter's config.json must name in the same order). The model adapter only.

#include "inkling2_mini_resident_decoder.hpp"
#include "spec/dflash/dflash_resident.hpp"

#include <span>

namespace strix::inkling2 {

class MiniDFlashTarget {
public:
    explicit MiniDFlashTarget(MiniResidentDecoder& target) : target_(&target) {}

    [[nodiscard]] lowprec::TensorWeight draft_tensor_format() const { return target_->tensor_formats_.drafter; }
    [[nodiscard]] mini_gpu::Stream stream() const { return target_->stream_.get(); }
    [[nodiscard]] unsigned max_rows() const { return target_->max_rows_; }
    void dense(const float* input, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection> projections,
               mini_gpu::Stream stream) {
        target_->backend_.dense(input, width, rows, projections, stream);
    }
    [[nodiscard]] serve::DeviceSideStream& side_stream() const noexcept { return target_->backend_.side_stream(); }
    [[nodiscard]] const std::uint16_t* embed_table() const { return target_->weights_.bf16("embed.weight").data(); }
    [[nodiscard]] const std::uint16_t* embed_norm() const { return target_->weights_.bf16("embed_norm.weight").data(); }
    [[nodiscard]] static float embed_eps() { return 1e-6F; }  // the token rows' embedding norm (as the DSpark block)
    void head(const float* rows, unsigned count, float* logits) {
        target_->project_head(rows, std::span(logits, std::size_t{count} * kOutputVocabulary), false, count);
    }
#if defined(__HIPCC__)
    [[nodiscard]] q6p::Tensor prepare_selector_w6() {
        if (target_->has_tensor_head()) {
            const auto view = target_->tensor_weights_->head->w6_weights();
            if (view.base) return view;
        }
        auto& packed = target_->selector_w6_head_;
        if (!packed) {
            using Image = lowprec::hip_backend::w6::ResidentImage;
            const auto& weights = target_->weights_;
            if (!weights.compact_head_bound() || weights.bf16_bound()) {
                packed = Image::from_device_bf16(weights.bf16("unembed.weight"), kOutputVocabulary, kHiddenWidth, stream());
            } else {
                const auto& head = weights.compact_head();
                if (head.storage == weight::kQ8WeightStorage && head.rows >= kOutputVocabulary &&
                    head.columns == kHiddenWidth && head.row_bytes == weight::Q8Storage::row_bytes(kHiddenWidth))
                    packed = Image::from_device_q8(head.bytes, kOutputVocabulary, kHiddenWidth, stream());
            }
        }
        return packed ? packed->view() : q6p::Tensor{};
    }
#endif
    [[nodiscard]] static unsigned vocab_out() { return kOutputVocabulary; }
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const { return target_->committed_taps(); }

    [[nodiscard]] std::span<const std::uint16_t> lane_taps(unsigned slot, unsigned position) const {
        return target_->cohort_committed_taps(slot, position);
    }
    [[nodiscard]] std::uint64_t lane_sequence(unsigned slot) const {
        return target_->cohort_tap_sequence(slot);
    }

    // Both small-row dense bindings keep a rounded projection's arithmetic
    // per live row. Cap the graph's padding at the backend's short-row limit.
    [[nodiscard]] static constexpr unsigned graph_context_rows() {
#if defined(__HIPCC__)
        return core::gemv_rows::max_rows;
#else
        return cuda_core::kMaxShortRows;
#endif
    }
    [[nodiscard]] std::uint64_t graph_identity() const { return target_->resident_draft_identity(); }

private:
    MiniResidentDecoder* target_;
};

using MiniResidentDFlash = spec::dflash::Resident<MiniDFlashTarget>;

}  // namespace strix::inkling2
