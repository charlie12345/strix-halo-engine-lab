#pragma once

// Qwen family binding of the shared drafter contracts: the burst depth policy ([drafter.policy.burst]) and the block
// drafter checkpoint contract ([drafter.policy.block_contract]) of each described Qwen contract, read from the model's
// generated constants. Model data only: the selector, the contract check and the GGUF reader are shared
// (strix/spec/dflash/burst_depth.hpp, strix/spec/dflash/block_drafter_contract.hpp).

#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/spec/dflash/block_drafter_contract.hpp"
#include "strix/spec/dflash/burst_depth.hpp"

#include <optional>
#include <string_view>

namespace strix::qwen::drafter {

// nullopt: the contract declares no burst policy (the route keeps its incumbent depth).
[[nodiscard]] inline std::optional<spec::dflash::BurstDepthPolicy> burst_depth_policy(std::string_view model_name) {
    if (model_name == model_data::qwen4_35b_a3b::name)
        return STRIX_MODEL_BURST_DEPTH_POLICY(::strix::model_data::qwen4_35b_a3b);
    return std::nullopt;
}

// nullopt: the contract declares no block drafter checkpoint.
[[nodiscard]] inline std::optional<spec::dflash::BlockDrafterContract> block_drafter_contract(
    std::string_view model_name) {
    if (model_name == model_data::qwen4_35b_a3b::name)
        return STRIX_MODEL_BLOCK_DRAFTER_CONTRACT(::strix::model_data::qwen4_35b_a3b,
                                                  ::strix::model_data::qwen4_35b_a3b::hc::count);
    if (model_name == model_data::qwen3_8_flash_next::name)
        return STRIX_MODEL_BLOCK_DRAFTER_CONTRACT(::strix::model_data::qwen3_8_flash_next,
                                                  ::strix::model_data::qwen3_8_flash_next::hc::count);
    return std::nullopt;
}

}  // namespace strix::qwen::drafter
