#pragma once
// HIP image prompt (shared by every family, CLI and server): installs, for one run on this thread, the image rows
// splice of the embedding stage (ScopedHipEmbedRows) and, for a multi-axis family, the per-row rotary table
// (ScopedHipRotaryRows) of a vision::ImagePromptPlan. A family binds only its spec values (image token, width,
// sections, theta, rotary width). The overrides run eager and only for KV rows below plan.override_until(pool_group);
// from there the plan is bitwise native, so a per-token graph executor releases the scopes (release_at) and replays its
// native graphs (graph mode: eager image prefix, native graphs after). An empty plan opens nothing (text runs unchanged).
#include "strix/hip_embedding_launcher.hpp"
#include "strix/hip_rotary_rows.hpp"
#include "strix/vision/image_prompt.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace strix {

struct HipImageRotary {
    std::array<std::uint8_t, 32> axis{};  // vision::mrope_axis_table<32>(sections)
    float theta = 0.0F;
    std::uint32_t rotary_dim = 0;
    std::uint64_t pool_group = 1;  // rows of a pooled key group (rotated at its first row); 1: no pooled keys
};

class HipImagePrompt;
namespace hip_image_prompt_detail {
inline HipImagePrompt*& current() noexcept {
    thread_local HipImagePrompt* p = nullptr;
    return p;
}
}  // namespace hip_image_prompt_detail
// The image prompt open on this thread (nullptr: none, the text path).
inline HipImagePrompt* active_hip_image_prompt() noexcept { return hip_image_prompt_detail::current(); }

class HipImagePrompt {
public:
    // rotary: required for a multi-axis plan (plan.positions not empty), ignored otherwise.
    HipImagePrompt(const vision::ImagePromptPlan& plan, const HipImageRotary* rotary) {
        if (plan.empty()) return;
        if (hip_image_prompt_detail::current() != nullptr) throw std::logic_error("image prompt: nested scope");
        until_ = plan.override_until(rotary ? rotary->pool_group : 1U);
        if (!plan.positions.empty()) {
            if (rotary == nullptr) throw std::invalid_argument("image prompt: multi-axis positions without a rotary binding");
            rotary_ = std::make_unique<HipRotaryRows>(plan.positions, rotary->axis, rotary->theta, rotary->rotary_dim, nullptr);
        }
        const auto bytes = plan.rows.size() * sizeof(std::uint16_t);
        if (hipMalloc(&device_rows_, bytes) != hipSuccess ||
            hipMemcpy(device_rows_, plan.rows.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            if (device_rows_) (void)hipFree(device_rows_);
            device_rows_ = nullptr;
            throw std::runtime_error("image prompt: device upload of the image rows");
        }
        for (const auto& s : plan.spans) spans_.push_back({s.first, s.count, s.row});
        override_.rows = static_cast<const std::uint16_t*>(device_rows_);
        override_.spans = spans_.data();
        override_.span_count = static_cast<std::uint32_t>(spans_.size());
        override_.width = plan.width;
        override_.token = plan.token;
        rows_scope_ = std::make_unique<ScopedHipEmbedRows>(override_);
        if (rotary_) rotary_scope_ = std::make_unique<ScopedHipRotaryRows>(*rotary_);
        hip_image_prompt_detail::current() = this;
    }
    ~HipImagePrompt() { release(); }
    // KV rows that must run under the overrides (eager); 0 for an empty plan.
    [[nodiscard]] std::uint64_t override_until() const noexcept { return until_; }
    [[nodiscard]] bool active() const noexcept { return rows_scope_ != nullptr; }
    // Called before executing KV row `position`: at or past override_until() the scopes close and the device rows go
    // (every later row is native bit for bit). Returns active().
    bool release_at(std::uint64_t position) {
        if (active() && position >= until_) release();
        return active();
    }
    void release() noexcept {
        rotary_scope_.reset();
        rows_scope_.reset();
        if (device_rows_) {
            (void)hipDeviceSynchronize();
            (void)hipFree(device_rows_);
            device_rows_ = nullptr;
        }
        rotary_.reset();
        if (hip_image_prompt_detail::current() == this) hip_image_prompt_detail::current() = nullptr;
    }
    HipImagePrompt(const HipImagePrompt&) = delete;
    HipImagePrompt& operator=(const HipImagePrompt&) = delete;

private:
    std::uint64_t until_ = 0;
    std::unique_ptr<HipRotaryRows> rotary_;
    void* device_rows_ = nullptr;
    std::vector<HipEmbedRowsSpan> spans_;
    HipEmbedRowsOverride override_{};
    std::unique_ptr<ScopedHipEmbedRows> rows_scope_;
    std::unique_ptr<ScopedHipRotaryRows> rotary_scope_;
};

}  // namespace strix
