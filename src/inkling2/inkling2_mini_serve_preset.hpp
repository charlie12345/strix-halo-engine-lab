#pragma once

// Inkling 2 Mini serve presets (data for the shared binder strix/profile/serve_preset.hpp). The command line
// (apps/inkling2_mini_cli.hpp) and the server (src/inkling2/inkling2_mini_serve.cpp) both bind through
// bind_mini_serve_preset, so STRIX_SERVE_PRESET resolves identically in both.
//
// turbo-wide: the TURBO profile with the block drafter (discovered beside the checkpoint, TURBO default on HIP) at a
// fixed depth K = 7 for every live width, its W6 projections and W6 shared head, the replayed speculative round and
// decode step, and the HIP decode / prefill levers of this configuration. HIP gfx1151 only.
#include "strix/profile/serve_preset.hpp"

#include <array>
#include <optional>
#include <ostream>
#include <span>
#include <string_view>

namespace strix::inkling2 {

namespace mini_serve_preset {

namespace sp = profile::serve_preset;

inline constexpr std::array<sp::Member, 17> kTurboWideMembers{{
    // Drafter: W6 projections, W6 shared head (selector), W6 split-K schedule, one-pass top-k.
    {"draft-w6", "STRIX_DRAFT_W6", "1"},
    {"draft-w6-head", "STRIX_INK_W6_DRAFT_HEAD", "1"},
    {"draft-w6-split-k", "STRIX_INK_W6_DRAFT_SPLIT_K4", "1"},
    {"w6-tiled-split-k", "STRIX_HIP_Q6P32_TILED", "1"},
    {"w6-register-b", "STRIX_INK_W6_REGISTER_B", "1"},
    {"draft-topk-onepass", "STRIX_DFLASH_TOPK_ONEPASS", "1"},
    // Depth: K = 7 every round (chain route) and for every live lane (cohort, overrides the depth-by-live table).
    {"fixed-depth-chain", "STRIX_SPEC_FIXED_DEPTH", "7"},
    {"fixed-depth-cohort", "STRIX_SERVE_FIXED_DEPTH", "1"},
    // Full-decode graphs: the replayed speculative round and the replayed decode step (the CUDA fixed round
    // declines on HIP; replay is its HIP form).
    {"spec-replay", "STRIX_SERVE_SPECULATIVE_REPLAY", "1"},
    {"step-replay", "STRIX_DECODE_STEP_REPLAY", "1"},
    // Decode levers of this configuration.
    {"gqa-prologue", "STRIX_SERVE_PREPARED_GQA_PROLOGUE", "1"},
    {"controller-fusion", "STRIX_RESIDUAL_CONTROLLER_FUSED", "1"},
    {"residual-fusion", "STRIX_HIP_DECODE_RESIDUAL_FUSION", "1"},
    {"decode-split-fill", "STRIX_HIP_DECODE_SPLIT_FILL", "1"},
    {"moe-fp16", "STRIX_HIP_MOE_FP16", "1"},
    // Prefill: TURBO attention.
    {"prefill-attn", "STRIX_HIP_TURBO_PREFILL_ATTN", "1"},
    // Top-k fused selector of the drafter (HIP default; stated so the receipt names it).
    {"draft-topk-fused", "STRIX_HIP_DFLASH_TOPK_FUSED", "1"},
}};

// Named by the preset, not carried by this build: printed on the receipt as pending, never exported.
inline constexpr std::array<std::string_view, 3> kTurboWidePending{{
    "STRIX_DRAFT_SPLITKV_WINDOW", "STRIX_HIP_PREFILL_MOE_WIDE", "STRIX_HIP_DECODE_PANEL_PAIRS",
}};

inline constexpr std::array<sp::Preset, 1> kPresets{{
    {.name = "turbo-wide", .tier = profile::Name::turbo, .backend = "hip", .members = kTurboWideMembers,
     .pending = kTurboWidePending},
}};

}  // namespace mini_serve_preset

// The one Inkling entry point of the binder (CLI and server). `tier` is the explicit --profile (bound to the preset
// tier when unset).
inline profile::serve_preset::Binding bind_mini_serve_preset(std::string_view backend,
    std::optional<profile::Name>& tier, bool drafter_off, bool speculation_off, std::ostream* log,
    const profile::Lookup& env = {}, const profile::Export& put = profile::export_environment) {
    return profile::serve_preset::bind(mini_serve_preset::kPresets,
        {.tier = tier, .backend = backend, .drafter_off = drafter_off, .speculation_off = speculation_off},
        tier, log, env, put);
}

}  // namespace strix::inkling2
