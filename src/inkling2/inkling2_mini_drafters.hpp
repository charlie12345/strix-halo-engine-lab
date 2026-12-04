#pragma once

// Inkling tensor validation and model asset names for the shared drafter resolver.

#include "strix/model_data/inkling2_mini.hpp"
#include "strix/spec/chain_arm.hpp"
#include "strix/spec/dflash_drafter.hpp"
#include "inkling2_mini_dspark_taps.hpp"
#include "inkling2_mini_weight_options.hpp"
#include "spec/dflash/dflash_rows.hpp"
#include "spec/dflash/resident_plan.hpp"

#include <algorithm>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::inkling2 {

[[nodiscard]] inline std::string mini_dflash_config_problem(const spec::dflash::Config& c) {
    if (c.hidden != kHiddenWidth) return "hidden width differs from the target";
    if (c.mask_token >= kVocabulary || c.vocab < kOutputVocabulary) return "vocabulary differs from the target";
    if (!std::ranges::equal(c.target_layers, MiniDSparkTapPlan::visits)) return "tap visits differ from the tap plan";
    try {
        (void)spec::dflash::ResidentPlan(c, kOutputVocabulary, c.block, spec::dflash::row_ops::kMaxTopK, true);
        return {};
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
}

// Used by both CLI and service before allocating the drafter. Check the
// tensor schema as well as the shape so an incompatible default can decline.
[[nodiscard]] inline std::string mini_dflash_asset_problem(const std::filesystem::path& path) {
    try {
        if (std::filesystem::is_regular_file(path))
            return mini_dflash_config_problem(spec::dflash::open_asset(path).config);
        auto config = spec::dflash::load_config(path);
        if (auto problem = mini_dflash_config_problem(config); !problem.empty()) return problem;
        (void)spec::dflash::open_lookup(config, path);
        return {};
    } catch (const std::exception& error) {
        return error.what();
    }
}

[[nodiscard]] inline std::vector<spec::ChainArm> mini_draft_arms(spec::ChainDrafter* sidecar,
    spec::ChainDrafter* block, bool block_wins_ties, bool hip) {
    const auto order = mini_arm_order(hip);
    std::vector<spec::ChainArm> arms;
    if (block && order.block_first) arms.push_back({block, "dflash2", 0.0, block_wins_ties});
    if (sidecar) arms.push_back({sidecar, "dspark", 0.0, false,
        block && order.block_first ? order.sidecar_probe_max_tokens : std::numeric_limits<double>::infinity()});
    if (block && !order.block_first) arms.push_back({block, "dflash2", 0.0, block_wins_ties});
    if (!arms.empty() && model_data::inkling2_mini::drafter::policy::lookup) arms.push_back({nullptr, "lookup"});
    return arms;
}

[[nodiscard]] constexpr bool mini_resident_block_default(bool hip) noexcept {
    namespace route = model_data::inkling2_mini::drafter::policy::resident_block;
    return hip ? route::hip : route::cuda;
}

using MiniDrafterRequest = spec::dflash::DrafterPairRequest;
using MiniDrafters = spec::dflash::DrafterPair;

inline constexpr weight::LocalCheckpointLayout kMiniCheckpointLayout{
    model_data::inkling2_mini::name, model_data::inkling2_mini::assets::checkpoint_repo,
    model_data::inkling2_mini::assets::checkpoint_shard};

[[nodiscard]] inline MiniDrafters mini_resolve_drafters(const MiniDrafterRequest& request,
    const std::filesystem::path& checkpoint, const spec::dflash::DrafterProblem& block_problem,
    const spec::dflash::DrafterProblem& sidecar_problem) {
    namespace data = model_data::inkling2_mini::drafter::policy;
    return spec::dflash::resolve_drafter_pair(request, checkpoint, data::block_drafter, data::drafter,
        kMiniCheckpointLayout.name, weight::local_assets::repo_basename(kMiniCheckpointLayout.repo), data::block_drafter_repo,
        block_problem, sidecar_problem);
}

}  // namespace strix::inkling2
