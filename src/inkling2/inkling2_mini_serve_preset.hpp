#pragma once

// Inkling 2 Mini serve presets (data for the shared binder strix/profile/serve_preset.hpp). The command line
// (apps/inkling2_mini_cli.hpp) and the server (src/inkling2/inkling2_mini_serve.cpp) both bind through the one
// dispatcher below, so STRIX_SERVE_PRESET resolves identically in both.
//
// turbo-wide: the TURBO profile with the block drafter (discovered beside the checkpoint, TURBO default on HIP) at a
// fixed depth K = 7 for every live width, its W6 projections and W6 shared head, the replayed speculative round and
// decode step, and the HIP decode / prefill levers of this configuration. HIP gfx1151 only.
#include "strix/profile/serve_preset.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/serve/serve_switches.hpp"

#include <array>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <optional>
#include <ostream>
#include <span>
#include <string_view>

namespace strix::inkling2 {

namespace mini_serve_preset {

namespace sp = profile::serve_preset;

inline constexpr std::array<sp::Member, 18> kTurboWideMembers{{
    // Drafter: W6 projections, W6 shared head (selector), W6 split-K schedule, one-pass top-k.
    {"draft-w6", "STRIX_DRAFT_W6", "1"},
    {"draft-w6-head", "STRIX_INK_W6_DRAFT_HEAD", "1"},
    {"draft-w6-split-k", "STRIX_INK_W6_DRAFT_SPLIT_K4", "1"},
    {"w6-tiled-split-k", "STRIX_HIP_Q6P32_TILED", "1"},
    {"w6-register-b", "STRIX_INK_W6_REGISTER_B", "1"},
    {"draft-topk-onepass", "STRIX_DFLASH_TOPK_ONEPASS", "1"},
    // Drafter attention: split-KV window block attention (shared drafter lever; HIP TURBO only).
    {"draft-splitkv-window", profile::drafter::kSplitKvWindowEnv, "1"},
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
inline constexpr std::array<std::string_view, 2> kTurboWidePending{{
    "STRIX_HIP_PREFILL_MOE_WIDE", "STRIX_HIP_DECODE_PANEL_PAIRS",
}};

inline constexpr std::array<sp::Preset, 1> kPresets{{
    {.name = "turbo-wide", .tier = profile::Name::turbo, .backend = "hip", .members = kTurboWideMembers,
     .pending = kTurboWidePending},
}};


// Writes a preset switch through the one serve-preset exporter (serve::export_switch; an explicit value stays).
inline bool export_preset_switch(const char* key, const char* value) { return serve::export_switch(key, value); }

}  // namespace mini_serve_preset

// STRIX_SERVE_PRESET values of Inkling 2 Mini. 'wide' is the switch set of strix/profiles/inkling2_mini.hpp (FAST or
// TURBO, CUDA and HIP members); 'turbo-wide' is the serve_preset table above (TURBO, HIP).
enum class MiniServePreset { none, wide, turbo_wide };

// The one dispatcher: reads STRIX_SERVE_PRESET once and names the sub-binder that owns the value. Unset, empty, "0"
// and "off" are none; any other value that neither sub-binder owns throws here (the only refusal of an unknown name).
[[nodiscard]] inline MiniServePreset mini_serve_preset_requested(const profile::Lookup& env = {}) {
    const auto wanted = profile::serve_preset::requested(env);
    if (wanted.empty() || wanted == "0" || wanted == "off") return MiniServePreset::none;
    if (wanted == kMiniServePreset.value) return MiniServePreset::wide;
    for (const auto& preset : mini_serve_preset::kPresets)
        if (preset.name == wanted) return MiniServePreset::turbo_wide;
    throw std::invalid_argument(std::string(profile::serve_preset::kEnv) + "=" + std::string(wanted) +
                                " is not a preset of this model (wide, turbo-wide)");
}

// The turbo-wide sub-binder (serve_preset table), called by the dispatcher right after option parsing because it
// binds the tier when none was requested. Inactive for any other value. Its members are exported to the process and
// bound into `env` (the lookup the profile and the drafter read), so both read the same values.
inline profile::serve_preset::Binding bind_mini_turbo_wide_preset(std::string_view backend,
    std::optional<profile::Name>& tier, bool drafter_off, bool speculation_off, std::ostream* log,
    profile::Lookup& env, const profile::Export& put = mini_serve_preset::export_preset_switch) {
    if (mini_serve_preset_requested(env) != MiniServePreset::turbo_wide) return {};
    auto binding = profile::serve_preset::bind(mini_serve_preset::kPresets,
        {.tier = tier, .backend = backend, .drafter_off = drafter_off, .speculation_off = speculation_off},
        tier, log, env, put);
    std::map<std::string, std::string, std::less<>> bound;
    for (const auto& b : binding.levers)
        if (b.source == profile::serve_preset::Source::preset) bound.emplace(std::string(b.member.env), b.value);
    if (!bound.empty())
        env = [source = std::move(env), values = std::move(bound)](const char* key) -> const char* {
            if (const auto it = values.find(std::string_view(key)); it != values.end()) return it->second.c_str();
            return profile::environment(source, key);
        };
    return binding;
}

// The dispatcher's two call points (the same in the command line and the server):
//   option stage (before the profile default): bind_mini_serve_preset_options -> turbo-wide binds here;
//   tier stage (after the decode step plan):   bind_mini_serve_preset          -> wide binds here.
// Each stage ignores the other's value; both go through mini_serve_preset_requested(), so an unknown value throws once, at the
// option stage.
inline MiniServePreset bind_mini_serve_preset_options(std::string_view backend, std::optional<profile::Name>& tier,
                                                      bool drafter_off, bool speculation_off, std::ostream* log,
                                                      profile::Lookup& env,
                                                      const profile::Export& put = mini_serve_preset::export_preset_switch) {
    const auto kind = mini_serve_preset_requested(env);
    if (kind == MiniServePreset::turbo_wide)
        (void)bind_mini_turbo_wide_preset(backend, tier, drafter_off, speculation_off, log, env, put);
    return kind;
}

// Tier stage: returns whether the wide set is on (its K/V paging default); turbo-wide was bound at the option stage.
[[nodiscard]] inline bool bind_mini_serve_preset(profile::Name requested_tier, std::string_view backend,
                                                 profile::Lookup& env, std::ostream* receipt = nullptr) {
    if (mini_serve_preset_requested(env) != MiniServePreset::wide) return false;
    return bind_mini_wide_preset(requested_tier, backend, env, receipt);
}

}  // namespace strix::inkling2
