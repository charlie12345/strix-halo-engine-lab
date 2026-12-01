#pragma once

#include "inkling2_mini_dspark_context.hpp"
#include "inkling2_mini_resident_decoder.hpp"
#include "spec/dspark/device/resident.hpp"

namespace strix::inkling2 {

class MiniDSparkTarget {
public:
    // The target outlives the drafter, as it also owns the stream and target weights.
    MiniDSparkTarget(MiniResidentDecoder& target) : target_(target) {}
    [[nodiscard]] mini_gpu::Stream stream() const { return target_.stream_.get(); }
    [[nodiscard]] unsigned max_rows() const { return target_.max_rows_; }
    [[nodiscard]] bool row_window() const {
        return envcfg::flag("STRIX_INK_DSPARK_ROW_WINDOW", false, EnvFlagMatch::exact);
    }
    void dense(const float* input, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection> projections) {
        target_.backend_.dense(input, width, rows, projections);
    }
    [[nodiscard]] auto embed_table() const { return target_.weights_.bf16("embed.weight"); }
    [[nodiscard]] auto embed_norm() const { return target_.weights_.bf16("embed_norm.weight"); }
    void head(const float* rows, std::span<float> logits, unsigned count) {
        target_.project_head(rows, logits, false, count);
    }
    [[nodiscard]] auto committed_taps() const { return target_.committed_taps(); }
    [[nodiscard]] auto slot0_sequence() const { return target_.slot0_sequence(); }
    [[nodiscard]] auto cohort_draft_tap_rows() const { return target_.cohort_draft_tap_rows(); }
    [[nodiscard]] auto cohort_tap_sequence(unsigned slot) const { return target_.cohort_tap_sequence(slot); }
    [[nodiscard]] auto cohort_committed_taps(unsigned slot, unsigned position) const {
        return target_.cohort_committed_taps(slot, position);
    }

    template <class Fold>
    void with_fold_head(Fold run) const {
        using namespace core::markov_device;
        if (target_.has_tensor_head()) {
#if defined(__HIPCC__)
            const auto view = target_.tensor_weights_->head->w6_weights();
            if (!view.base) throw std::invalid_argument("DSpark tensor head fold requires Q6P32");
            run(lowprec::hip_backend::w6::ScalarMatrix{view});
#else
            run(target_.tensor_weights_->head->scalar_weights());
#endif
            return;
        }
        if (target_.weights_.compact_head_bound() && !target_.weights_.bf16_bound()) {
            const auto& head = target_.weights_.compact_head();
            const auto stride = static_cast<std::size_t>(head.row_bytes);
            if (head.storage == weight::kSP4TWeightStorage)
                throw std::invalid_argument("Inkling 2 Mini drafter: the head fold has no strix.sp4t reader");
            if (head.storage == weight::kQ4G64WeightStorage)
                run(LowBitMatrix<weight::Q4G64Storage>{head.bytes.data(), stride});
            else if (head.storage == weight::kQ6G64WeightStorage)
                run(LowBitMatrix<weight::Q6G64Storage>{head.bytes.data(), stride});
            else
                run(Q8Matrix{head.bytes.data(), stride});
        } else {
            run(Bf16Matrix{target_.weights_.bf16("unembed.weight").data(), kHiddenWidth});
        }
    }

private:
    MiniResidentDecoder& target_;
};

using MiniResidentDSpark = spec::dspark::Resident<MiniDSparkTraits, MiniDSparkTarget>;

}  // namespace strix::inkling2
