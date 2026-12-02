#pragma once

#include "attn_core/decode_lane_tile.hpp"
#include "strix/device/runtime.hpp"
#include "strix/engine_profile.hpp"

#include <array>
#include <optional>
#include <span>
#include <string_view>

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

} // namespace strix::serve
