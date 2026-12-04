#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/grouped_decode.hpp"

namespace strix::lowprec {

inline constexpr profile::Lever kHipGroupedFp16Lever{
    .name = kHipGroupedFp16DecodeIdentity, .env = "STRIX_HIP_MOE_FP16", .option = "",
    .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .runnable = {false, false, false, true}, .target = "1", .off = "0",
    .source = "Opt-in TURBO FP16 WMMA for the HIP gfx1151 N128 NVFP4 pretile. Pending Gate v2 and timing.",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", kHipGroupedFp16DecodeIdentity}}},
    .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true,
};

// Explicit settings in the profile table are requests. Apply the tier and
// backend admission here so the CLI and server publish the same decline.
inline bool request_hip_grouped_fp16(profile::Resolution& resolution, std::string_view backend,
                                    std::ostream& receipt) {
    const auto entry = std::ranges::find_if(resolution.entries, [](const auto& row) {
        return row.lever->name == kHipGroupedFp16Lever.name && row.value == "1";
    });
    if (entry == resolution.entries.end()) return false;
    const bool turbo = resolution.profile == profile::Name::turbo;
    if (turbo && backend == "hip") return true;
    resolution.decline({std::string(kHipGroupedFp16Lever.name), "1", "0",
        turbo ? profile::DeclineOrigin::backend : profile::DeclineOrigin::resolver, {},
        turbo ? "requires HIP gfx1151" : "requires --profile turbo"}, receipt);
    entry->value = "0";
    return false;
}

inline GroupedDecodeCapability bind_hip_grouped_fp16(GroupedDecodeCapability incumbent, bool requested,
                                                    std::string_view arch, std::ostream& receipt) {
    incumbent.hip_fp16 = requested && hip_register_decode_capability(arch).register_wmma;
    if (requested && !incumbent.hip_fp16)
        profile::record_decline({std::string(kHipGroupedFp16Lever.name), "1", "0",
            profile::DeclineOrigin::backend, {}, "requires HIP gfx1151"}, receipt);
    return incumbent;
}

}  // namespace strix::lowprec
