#pragma once

#include "attn_core/decode_lane_tile.hpp"
#include "strix/cuda_core/attention_policy.hpp"
#include "strix/engine_profile.hpp"

#include <array>
#include <string_view>

namespace strix::serve {

inline constexpr std::string_view kDecodeQueryPacking = "attention.contiguous-decode-query-pack";
inline constexpr std::array<profile::Lever, 1> kDecodeQueryPackingLevers{{
    {.name = kDecodeQueryPacking, .env = attn_core::kDecodeLaneRows8Env, .option = "",
     .value = {"", "1", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "requires Gate v2 and timing for contiguous BF16 GQA3 CUDA decode and verify",
     .identity = {{{"0", "decode-lanes4@1"}, {"1", "decode-gqa3-m16-m32-strided@4"}}}},
}};
inline constexpr profile::Engine kDecodeQueryPackingProfile{
    "serve-contiguous-decode-query-pack", "", kDecodeQueryPackingLevers, false, "serve-decode-query-pack-v1",
};

inline cuda_core::PreparedDecodeLanes cuda_decode_lane_layout(profile::Name tier, const profile::Lookup& env) {
    using Layout = cuda_core::PreparedDecodeLanes;
    if (tier != profile::Name::fast && tier != profile::Name::turbo) return Layout::legacy;
    profile::Inputs inputs;
    inputs.profile = tier;
    inputs.env = [&env](const char* key) { return profile::environment(env, key); };
    const auto resolved = profile::resolve(kDecodeQueryPackingProfile, inputs);
    const auto* entry = resolved.find(kDecodeQueryPacking);
    return entry && entry->value == "1" ? Layout::packed_queries : Layout::four_rows;
}

}  // namespace strix::serve
