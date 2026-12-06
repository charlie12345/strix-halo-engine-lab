#pragma once
// Binds a vision::ImagePromptPlan to the CUDA Qwen engine through the shared hooks (Prefill::set_image_rows,
// Prefill::set_rotary_rows; strix/cuda/image_rows.hpp). The scope clears both on exit, so the engine's next request
// runs the native path. An empty plan sets nothing.
#include "strix/cuda/qwen_prefill.hpp"
#include "strix/vision/image_prompt.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace strix::cuda::qwen_prefill {

class ScopedImagePrompt {
public:
    // pool_group: rows of a pooled key group (the overrides cover every group that starts before the native rows).
    ScopedImagePrompt(Prefill& engine, const vision::ImagePromptPlan& plan, const std::array<std::uint8_t, 32>& axis,
                      std::uint64_t pool_group)
        : engine_(engine), axis_(axis) {
        if (plan.empty()) return;
        std::vector<cuda_core::ImageRowSplice::Span> spans;
        for (const auto& s : plan.spans) spans.push_back({s.first, s.count, s.row});
        active_ = true;
        try {
            engine_.set_image_rows(plan.rows.data(), plan.image_rows(), plan.width, spans, plan.token);
            if (!plan.positions.empty()) engine_.set_rotary_rows(plan.positions, axis_, plan.override_until(pool_group));
        } catch (...) {
            clear();
            throw;
        }
    }
    ~ScopedImagePrompt() {
        try { clear(); } catch (...) {}
    }
    ScopedImagePrompt(const ScopedImagePrompt&) = delete;
    ScopedImagePrompt& operator=(const ScopedImagePrompt&) = delete;

private:
    void clear() {
        if (!active_) return;
        active_ = false;
        engine_.set_rotary_rows({}, axis_, 0);
        engine_.set_image_rows(nullptr, 0, 0, {}, 0);
    }
    Prefill& engine_;
    std::array<std::uint8_t, 32> axis_;
    bool active_ = false;
};

}  // namespace strix::cuda::qwen_prefill
