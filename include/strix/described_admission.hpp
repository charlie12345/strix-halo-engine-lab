#pragma once
// Opt-in admission of a described (unqualified) model: STRIX_QWEN_DESCRIBED_MODELS is a comma list of model names; a
// described model loads only when its name is listed. One rule for every engine (HIP contract resolver
// src/model_contract.cpp admit_described_qwen_contract, CUDA Qwen exp shaped builds qwen_prefill_driver.cu).
// A described model with device receipts on a backend is admitted there without the switch (the per-backend lists
// below); the switch still admits any other described name.
#include <algorithm>
#include <string_view>

namespace strix {

inline constexpr const char* kDescribedModelsSwitch = "STRIX_QWEN_DESCRIBED_MODELS";

// HIP: described models admitted by default (no switch). CUDA keeps the switch until its own device checks.
inline constexpr std::string_view kHipDefaultDescribedModels[] = {"qwen4-35b-a3b"};

[[nodiscard]] constexpr bool hip_described_model_default_admitted(std::string_view name) {
    return std::ranges::find(kHipDefaultDescribedModels, name) != std::ranges::end(kHipDefaultDescribedModels);
}

[[nodiscard]] constexpr bool described_model_admitted(std::string_view name, const char* switch_value) {
    std::string_view list = switch_value ? std::string_view(switch_value) : std::string_view{};
    while (!list.empty()) {
        const auto comma = list.find(',');
        if (list.substr(0, comma) == name) return true;
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    }
    return false;
}

}  // namespace strix
