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
#include "serve/resident_attention_layout.hpp"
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
// Set up before capture. The resident stream serializes visits and reuses the
// same allocation across all step and verify programs owned by this backend.
class ResidentStepAttentionSplit {
public:
    [[nodiscard]] bool configure(bool supported_kv, bool selected, cuda_core::PreparedDecodeLanes layout,
                                 unsigned heads, unsigned dim, unsigned mixed_rows, unsigned context) {
        if (!supported_kv) return false;
        if (selected) {
            using Row = attn::DecodeRowSplit;
            // Scratch size controls how many rows the launch covers at once
            // (row_split_workspace_rows). The context only bounds the
            // allocation. Replays use row positions.
            const unsigned rows = row_split_workspace_rows(mixed_rows);
            workspace_.emplace(Row::workspace_floats(rows, Row::capacity(context), heads, dim));
            return false;
        }
        if (layout != cuda_core::PreparedDecodeLanes::packed_queries) return false;
        if (tiles_) return true;
        int ordinal = 0, sms = 0;
        device::native::check(cudaGetDevice(&ordinal), "read attention device");
        device::native::check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ordinal),
                              "read attention multiprocessor count");
        multiprocessors_ = sms > 0 ? static_cast<unsigned>(sms) : 0U;
        tiles_.emplace(exec::kCohortTableMaxRows);
        int bytes = 0;
        device::native::check(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, ordinal),
                              "read attention shared-memory capacity");
        max_shared_bytes_ = bytes > 0 ? static_cast<unsigned>(bytes) : 0U;
        return true;
    }

    [[nodiscard]] bool row_split() const noexcept { return workspace_.has_value(); }

    [[nodiscard]] cuda_core::PreparedBf16StepSplit launch() const {
        return {workspace_ ? workspace_->span() : std::span<float>{}, 1U};
    }

    [[nodiscard]] cuda_core::PreparedPagedRowSplit paged_launch(bool enabled,
                                                            cuda_core::PreparedDecodeLanes layout) const {
        return {enabled && workspace_ ? workspace_->span() : std::span<float>{},
                layout == cuda_core::PreparedDecodeLanes::packed_queries};
    }

    [[nodiscard]] unsigned multiprocessors() const noexcept { return multiprocessors_; }

    [[nodiscard]] cuda_core::PreparedBf16DecodePlanning planning(attn::DecodeRequestShape requests,
                                                                 bool one_full_window, std::uint16_t* output,
                                                                 bool row_split) const {
        return {requests, tiles_ ? tiles_->span() : std::span<attn::DecodeRequestTile>{},
                multiprocessors_, max_shared_bytes_, false, one_full_window, output, row_split};
    }

private:
    std::optional<device::native::Buffer<float>> workspace_;
    std::optional<device::native::Buffer<attn::DecodeRequestTile>> tiles_;
    unsigned multiprocessors_ = 0U;
    unsigned max_shared_bytes_ = 0U;
};
#endif

} // namespace strix::serve
