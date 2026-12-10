#pragma once

#include "inkling2_mini_dspark_cache.hpp"
#include "inkling2_mini_multipliers.hpp"
#include "inkling2_mini_resident_model.hpp"
#include "spec/dflash/dflash_resident.hpp"
#include "spec/dspark/device/resident.hpp"
#include "spec/lane/resident_draft_binding.hpp"
#include "spec/lane/resident_target.hpp"
#if defined(__HIPCC__)
#include "serve/resident_rot_lut_head.hpp"
#endif

#include <filesystem>
#include <ostream>

namespace strix::inkling2 {

struct MiniDSparkTraits {
    using Checkpoint = MiniDSparkCheckpoint;
    using Taps = MiniDSparkTapPlan;
    using CachePlan = MiniDSparkCachePlan;
    static constexpr auto weight_alignment = MiniResidentWeightPlan::kAlignment;
    static constexpr auto projection_rows = kMiniDSparkContextProjectionRows;
    static constexpr auto hidden_width = kHiddenWidth;
    static constexpr auto head_width = kHeadWidth;
    static constexpr auto kv_width = kKvWidth;
    static constexpr auto kv_heads = kKvHeads;
    static constexpr auto query_width = kQueryWidth;
    static constexpr auto query_heads = kQueryHeads;
    static constexpr auto vocabulary = kVocabulary;
    static constexpr auto output_vocabulary = kOutputVocabulary;
    static constexpr auto logit_softcap = kLogitSoftcap;
    static constexpr auto max_context = kMaxContext;
    static constexpr float attention_scale = 0.08838834764831845F;
    static constexpr float attention_scale_log2 = attention_scale * 1.4426950408889634F;
};

using MiniDSparkDeviceWeights = spec::dspark::ResidentWeights<MiniDSparkTraits>;

using MiniDFlashTarget = spec::ResidentDFlashTarget<MiniResidentDecoder>;
using MiniDSparkTarget = spec::ResidentDSparkTarget<MiniResidentDecoder>;
using MiniResidentDFlash = spec::dflash::Resident<MiniDFlashTarget>;
using MiniResidentDSpark = spec::dspark::Resident<MiniDSparkTraits, MiniDSparkTarget>;

// The device half of the shared engine multipliers on one decoder (inkling2_mini_multipliers.hpp holds the host half).
// The command line and the server call both once per decoder they build, after its construction and BEFORE a drafter
// or a program records the head, so both entry points execute the same bindings.
//
// STRIX_ROT_LUT_PACK: the pack's vocabulary head as the decoder's head (HIP; elsewhere the binding consumes no class).
inline void mini_bind_rot_lut_head([[maybe_unused]] MiniResidentDecoder& decoder,
                                   [[maybe_unused]] const weight::rot_lut::family::Binding& binding,
                                   [[maybe_unused]] std::ostream& log) {
#if defined(__HIPCC__)
    static_cast<void>(serve::bind_resident_rot_lut_head(decoder, binding, kMiniRotLutHeadTensor, log));
#endif
}
// --dflash-rot-lut and the shortlist head rows of the block drafter at `block_drafter` (empty: none bound).
inline void mini_bind_draft(MiniResidentDecoder& decoder, const dflash_rot_lut::PackRequest& rot_lut,
                            const std::filesystem::path& block_drafter, profile::Name tier, std::ostream& log) {
    const auto policy = mini_shortlist_policy();
    spec::bind_resident_draft(decoder, {rot_lut, block_drafter, tier, policy.geometry, policy.pressure, policy.default_on},
                              log);
}

}  // namespace strix::inkling2
