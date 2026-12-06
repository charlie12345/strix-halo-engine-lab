#pragma once

#include "attn_core/decode_lane_tile.hpp"
#include "strix/cuda_core/attention_policy.hpp"
#include "strix/engine_profile.hpp"

#include <array>
#include <iostream>
#include <ostream>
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

inline constexpr std::string_view kResidentRowSplitIdentity = "contiguous-row-block64-split-bf16@2";
inline constexpr std::string_view kStepAttentionSplit = "attention.contiguous-step-split";
inline constexpr std::array<profile::Lever, 1> kStepAttentionSplitLevers{{
    {.name = kStepAttentionSplit, .env = attn_core::kDecodeStepSplitEnv, .option = "",
     .value = {"", "1", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {false, true, false, true}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "Gate v2 decode PASS FAST and TURBO, strict and null-floor, replay and free-running "
               "(RTX PRO 6000, 12 cells, 4572 rows: replay KL 0.00009 top-1 0.9967, free KL 0.00138 top-1 0.9878); "
               "CUDA FAST/TURBO default by the startup ladder row kStepAttentionSplitLadder",
     .identity = {{{"0", "ordered@1"}, {"1", kResidentRowSplitIdentity}}}},
}};
// Main decision 2026-12-05 17:49: the split is the CUDA FAST default (TURBO inherits the FAST cell). The startup row
// states the measured C1 decode ratio with the 3 % margin of the other startup rows; the receipt keeps the real spread.
inline constexpr std::string_view kStepAttentionSplitReceipt =
    "RTX PRO 6000 sm_120, served FAST, spec ON, --slots 1, context 4096, 256 tokens, split 0 vs 1, order A1 B1 | A2 B2 "
    "(gate-attnsplit2 8d8b50acba, 2026-12-05 17:47): decode 94.9 -> 99.8 tok/s mean (+5.2 %; pairs +1.7 / +8.7 %, "
    "B-B spread 5.6 %), attention core 5.26 -> 1.89 ms per C1 round; gate v2 FAST and TURBO PASS";
inline constexpr std::array<profile::LadderRow, 1> kStepAttentionSplitLadder{{
    {.lever = kStepAttentionSplit, .value = "1", .tier = profile::Name::fast, .device = "",
     .speedup = 99.8 / 94.9, .noise = 0.03, .receipt = kStepAttentionSplitReceipt,
     .identity = kResidentRowSplitIdentity, .startup_backends = "cuda"},
}};
inline constexpr profile::Engine kStepAttentionSplitProfile{
    "serve-contiguous-step-attention", "", kStepAttentionSplitLevers, false, "serve-contiguous-step-fast-v2",
    {}, {}, kStepAttentionSplitLadder,
};

inline bool step_attention_split_candidate(profile::Name tier, const profile::Lookup& env) {
    if (tier != profile::Name::fast && tier != profile::Name::turbo) return false;
    profile::Inputs inputs;
    inputs.profile = tier;
    inputs.backend = "cuda";  // the resident CUDA step is this lever's only consumer (startup row scope)
    inputs.env = [&env](const char* key) { return profile::environment(env, key); };
    const auto resolved = profile::resolve(kStepAttentionSplitProfile, inputs);
    const auto* entry = resolved.find(kStepAttentionSplit);
    return entry && entry->value == "1";
}

struct ResidentCudaDecodeAttention {
    cuda_core::PreparedDecodeLanes layout;
    bool row_split;
    unsigned workspace_rows = 128U;

    [[nodiscard]] constexpr std::string_view identity() const noexcept {
        if (row_split) return kResidentRowSplitIdentity;
        using enum cuda_core::PreparedDecodeLanes;
        if (layout == four_rows) return "ordered-four-rows@1";
        if (layout == packed_queries) return "decode-gqa3-m16-m32-strided@4";
        return "ordered-legacy@1";
    }
};

// The paged row split is the contiguous one: the same flash_row_split_decode_tiles body, GQA-packed tiles and merge;
// only the K/V tile loader reads pages (the same BF16 shared tile, so the same bits for the same K/V values;
// step_lanes_fixture --paged-c1). Paged BF16 decode and verify therefore take it wherever the split lever resolves,
// not only under the resident decode step: without it the paged step ran unsplit (one CTA per KV head scanning the
// window). Paged NVFP4 and paged FP8 (kv-e4m3-e8m0-g32-token-rows-v1: the row split reads its decoded BF16 tile) keep
// the decode-step candidate (the resident step's attention member, STRIX_RESIDENT_DECODE_STEP=1) until their own paged gate v2 and timing rows exist; both KV
// forms are themselves explicit FAST / TURBO values, so no default moves. Contiguous FP8 has no lane reader yet.
[[nodiscard]] constexpr bool resident_cuda_row_split_kv(kv::Form form, bool paged, bool host_tail,
                                                         bool paged_candidate = false) noexcept {
    if (host_tail) return false;
    return form == kv::Form::bf16 ||
           (paged && paged_candidate && attn::kv_grouped_rows::row_split_paged_form(form));
}

inline ResidentCudaDecodeAttention resolve_resident_cuda_decode_attention(profile::Name tier, bool supports_row_split,
    const profile::Lookup& env, bool require_split = false, std::ostream* receipt = nullptr) {
    using Layout = cuda_core::PreparedDecodeLanes;
    const bool split = supports_row_split && step_attention_split_candidate(tier, env);
    const auto layout = cuda_decode_lane_layout(tier, env);
    if (require_split && !split) {
        profile::Decline decline{std::string(kStepAttentionSplit), "row_split", "four_rows",
            profile::DeclineOrigin::backend, "CUDA resident step",
            supports_row_split ? "row split was not admitted" : "row split requires supported device-resident KV"};
        profile::process_declines().record(std::move(decline), receipt);
        return {Layout::four_rows, false};
    }
    // In FAST, ROWS8 is placement within the fixed row recipe. The old
    // width-adaptive direct planner remains an explicit TURBO layout.
    if (tier == profile::Name::fast && !split && layout == Layout::packed_queries) {
        profile::record_decline({std::string(kDecodeQueryPacking), "1", "0", profile::DeclineOrigin::conflict,
            "CUDA FAST", "packed queries require the per-row key plan and contiguous BF16 KV"}, std::cerr);
        return {Layout::four_rows, false};
    }
    return {layout, split};
}

}  // namespace strix::serve
