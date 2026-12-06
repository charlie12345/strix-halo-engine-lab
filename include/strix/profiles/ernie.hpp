#pragma once

#include "strix/engine_profile.hpp"

#include <charconv>
#include <optional>
#include <stdexcept>
#include "strix/model_data/ernie_5_5_flash_preview.hpp"

namespace strix::ernie {

inline const profile::Name kDefaultProfile = profile::parse(model_data::ernie_5_5_flash_preview::presets::default_);
inline constexpr profile::Lever kProfileRows[] = {
    {.name = "decoded_tile", .env = "STRIX_DECODED_TILE", .option = "--decoded-tile",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .runnable = {false, true, false, true}, .target = "", .off = "0",
     .source = "Shared decoded linear, grouped MXFP4 and flash attention; ERNIE quality and timing gates pending",
     .identity = {{{"0", "ernie-checkpoint-order-v1"}, {"1", "ernie-decoded-tile-v1"}}},
     .env_flag_match = EnvFlagMatch::exact},
    {.name = "prompt_e4m3_f16", .env = "STRIX_ERNIE_PROMPT_E4M3_F16", .option = "--prompt-e4m3-f16",
     .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing, .runnable = {false, true, false, true},
     .target = "", .off = "0",
     .source = "Explicit E4M3 projection tiles (rank-local, layer cut and TP; both ranks agree its program word); "
               "quality and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "e4m3-prompt-f16-v1"}}},
     .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true},
    {.name = "expert_grouping", .env = "STRIX_ERNIE_EXPERT_GROUPING", .option = "--expert-grouping",
     .value = {}, .builtin = "1", .kind = profile::Kind::bit_changing, .target = "", .off = "0",
     .source = "Controls the grouped MXFP4 candidate only when decoded_tile and its shape gate are active",
     .identity = {{{"1", "ernie-mxfp4-group-auto-v1"}, {"0", "ernie-mxfp4-row-sweep-v1"}}},
     .env_flag_match = EnvFlagMatch::exact},
    {.name = "prefill_window", .env = "", .option = "--prefill-window", .value = {}, .builtin = "2048", .kind = profile::Kind::exact,
     .target = "", .off = "",
     .source = "Shared layer pipeline; the fixed width is the fallback when no window calibration selects a width",
     .identity = {{{"2048", "ernie-prefill-window-v1"}}}},
    {.name = "draft", .env = "", .option = "--draft", .value = {}, .builtin = model_data::ernie_5_5_flash_preview::drafter::policy::default_arm,
     .kind = profile::Kind::exact, .target = "", .off = "off", .source = "Shared lane speculation and target verification",
     .identity = {{{"auto", "ernie-draft-auto-v1"}, {"dspark", "ernie-draft-dspark-v1"},
                   {"lookup", "ernie-draft-lookup-v1"}, {"off", "ernie-draft-off-v1"}}}},
    {.name = "draft_depth", .env = "STRIX_ERNIE_DRAFT_DEPTH", .option = "--draft-depth",
     .value = {}, .builtin = "7", .kind = profile::Kind::exact, .target = "", .off = "0",
     .source = "Shared lane verify budget; 0 disables drafts",
     .identity = {{{"7", "ernie-draft-depth-v1"}, {"0", "ernie-draft-off-v1"}}}},
    {.name = "greedy_id_only", .env = "STRIX_ERNIE_GREEDY_ID_ONLY", .option = "--greedy-id-only",
     .value = {}, .builtin = "0", .kind = profile::Kind::exact, .target = "", .off = "0",
     .source = "Serve uses the native pair ID path for greedy requests; device A/B pending",
     .identity = {{{"0", "ernie-pair-score-wire-v1"}, {"1", "ernie-pair-id-wire-v1"}}},
     .env_flag_match = EnvFlagMatch::exact},
};
inline constexpr profile::Engine kProfileEngine{"ernie", "STRIX_ERNIE_PROFILE_ALLOW_PENDING", kProfileRows,
                                                 false, "ernie-turbo-v1"};

// One checkpoint layer for the measurement arm. The default stores no duplicate images.
[[nodiscard]] inline std::optional<unsigned> prefill_iu4_layer(profile::Name tier, std::string_view value) {
    if ((tier != profile::Name::fast && tier != profile::Name::turbo) || value.empty() || value == "off") return {};
    unsigned layer = 0;
    const auto [end, err] = std::from_chars(value.data(), value.data() + value.size(), layer);
    if (err != std::errc{} || end != value.data() + value.size())
        throw std::invalid_argument("STRIX_ERNIE_PREFILL_IU4_LAYER must be off or a routed layer index");
    return layer;
}

[[nodiscard]] constexpr bool permits_expert_sidecar(profile::Name tier) {
    namespace packs = model_data::ernie_5_5_flash_preview::weights::expert_pack;
    switch (tier) {
    case profile::Name::standard: return packs::exact == "sp2_explicit";
    case profile::Name::fast: return packs::fast == "sp2_explicit";
    case profile::Name::turbo: return packs::turbo == "sp2_explicit";
    default: return false;
    }
}

} // namespace strix::ernie
