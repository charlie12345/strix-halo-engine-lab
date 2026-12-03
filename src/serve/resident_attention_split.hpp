#pragma once

#include "attn_core/decode_lane_tile.hpp"
#include "strix/device/runtime.hpp"
#include "strix/engine_profile.hpp"
#include "strix/exec/cohort_limits.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <string_view>

#if !defined(__HIPCC__)
#include "strix/cuda_core/attention_step_lanes.hpp"
#endif

namespace strix::serve {

inline constexpr std::string_view kPackedPagedAttentionSplit = "attention.packed-paged-split";
inline constexpr std::array<profile::Lever, 1> kPackedPagedAttentionSplitLevers{{
    {.name = kPackedPagedAttentionSplit, .env = attn_core::kPackedPagedSplitEnv, .option = "",
     .value = {"", "1", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "requires Gate v2 and timing for long-context paged decode and verify",
     .identity = {{{"0", "ordered@1"}, {"1", "packed-paged-sharded-bf16@1"}}}},
}};
inline constexpr profile::Engine kPackedPagedAttentionSplitProfile{
    "serve-packed-paged-attention", "", kPackedPagedAttentionSplitLevers, false, "serve-paged-attention-turbo-v1",
};

inline bool packed_paged_attention_split_candidate(profile::Name tier, const profile::Lookup& env) {
    if (tier != profile::Name::fast && tier != profile::Name::turbo) return false;
    profile::Inputs inputs;
    inputs.profile = tier;
    inputs.env = [&env](const char* key) -> const char* {
        return std::string_view(key) == attn_core::kPackedPagedSplitEnv ? profile::environment(env, key) : nullptr;
    };
    const auto resolved = profile::resolve(kPackedPagedAttentionSplitProfile, inputs);
    const auto* entry = resolved.find(kPackedPagedAttentionSplit);
    return entry && entry->value == "1";
}

// One resident scratch image, reused by serial layer visits and launch blocks.
// A graph can retain its address for the lifetime of the backend.
class ResidentPackedPagedAttention {
public:
    void configure(bool split, unsigned heads, unsigned dim) {
        if (split) {
            constexpr auto lanes = attn::kv_grouped_rows::lane_block_width;
            constexpr auto shards = attn_core::DecodeLaneKeySplit::max_splits;
            partials_.emplace(std::size_t{shards} * lanes * heads * (dim + 2U));
        } else {
            partials_.reset();
        }
    }

    [[nodiscard]] std::span<float> partials() const {
        return partials_ ? partials_->span() : std::span<float>{};
    }

private:
    std::optional<device::native::Buffer<float>> partials_;
};

#if !defined(__HIPCC__)
inline constexpr std::string_view kStepAttentionSplit = "attention.contiguous-step-split";
inline constexpr std::array<profile::Lever, 1> kStepAttentionSplitLevers{{
    {.name = kStepAttentionSplit, .env = attn_core::kDecodeStepSplitEnv, .option = "",
     .value = {"", "1", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "requires Gate v2 and timing for contiguous BF16 CUDA decode and verify",
     .identity = {{{"0", "ordered@1"}, {"1", "contiguous-step-sharded-bf16@1"}}}},
}};
inline constexpr profile::Engine kStepAttentionSplitProfile{
    "serve-contiguous-step-attention", "", kStepAttentionSplitLevers, false, "serve-contiguous-step-fast-v1",
};

inline bool step_attention_split_candidate(profile::Name tier, const profile::Lookup& env) {
    if (tier != profile::Name::fast && tier != profile::Name::turbo) return false;
    profile::Inputs inputs;
    inputs.profile = tier;
    inputs.env = [&env](const char* key) { return profile::environment(env, key); };
    const auto resolved = profile::resolve(kStepAttentionSplitProfile, inputs);
    const auto* entry = resolved.find(kStepAttentionSplit);
    return entry && entry->value == "1";
}

// Set up before capture. The resident stream serializes visits and reuses the
// same allocation across all step and verify programs owned by this backend.
class ResidentStepAttentionSplit {
public:
    [[nodiscard]] bool configure(bool contiguous_bf16, bool selected, cuda_core::PreparedDecodeLanes layout,
                                 unsigned heads, unsigned kv_heads, unsigned dim, unsigned mixed_rows, unsigned context) {
        if (!contiguous_bf16) return false;
        const bool planning = layout == cuda_core::PreparedDecodeLanes::packed_queries;
        if (!selected && !planning) return false;
        if (multiprocessors_ != 0U) return tiles_.has_value();
        int ordinal = 0, sms = 0;
        device::native::check(cudaGetDevice(&ordinal), "read attention device");
        device::native::check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ordinal),
                              "read attention multiprocessor count");
        using Split = attn_core::DecodeStepKeySplit;
        const auto units = sms > 0 ? static_cast<unsigned>(sms) : 0U;
        // Only the standalone split route owns a fixed grid. The packed
        // planner chooses its grid from live windows and available scratch.
        const unsigned grid = selected && !planning ? Split::grid(kv_heads, units) : 1U;
        if (planning) {
            tiles_.emplace(exec::kCohortTableMaxRows);
            int bytes = 0;
            device::native::check(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, ordinal),
                                  "read attention shared-memory capacity");
            max_shared_bytes_ = bytes > 0 ? static_cast<unsigned>(bytes) : 0U;
        }
        if (selected && planning) {
            // Reserve enough partials for the long-context split floor at the admitted verify width.
            const auto row_split_budget =
                attn::DecodePlan::workspace_row_pairs(std::min(mixed_rows, exec::kCohortTableMaxRows), context);
            workspace_.emplace(2U * exec::kCohortTableMaxRows + row_split_budget * heads * (dim + 2U));
        } else if (grid > 1U) {
            workspace_.emplace(Split::workspace_floats(attn_core::DecodeLaneTile::rows, heads, dim, grid));
        }
        grid_ = grid;
        multiprocessors_ = units;
        plan_splits_ = selected && planning;
        return planning;
    }

    [[nodiscard]] cuda_core::PreparedBf16StepSplit launch() const {
        return {workspace_ ? workspace_->span() : std::span<float>{}, grid_};
    }

    [[nodiscard]] unsigned multiprocessors() const noexcept { return multiprocessors_; }

    [[nodiscard]] cuda_core::PreparedBf16DecodePlanning planning(attn::DecodeRequestShape requests,
                                                                 bool one_full_window, std::uint16_t* output) const {
        return {requests, tiles_ ? tiles_->span() : std::span<attn::DecodeRequestTile>{},
                multiprocessors_, max_shared_bytes_, plan_splits_, one_full_window, output};
    }

private:
    std::optional<device::native::Buffer<float>> workspace_;
    std::optional<device::native::Buffer<attn::DecodeRequestTile>> tiles_;
    unsigned grid_ = 1U;
    unsigned multiprocessors_ = 0U;
    bool plan_splits_ = false;
    unsigned max_shared_bytes_ = 0U;
};
#endif

} // namespace strix::serve
