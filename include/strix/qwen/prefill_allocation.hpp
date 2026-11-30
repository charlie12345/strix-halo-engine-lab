#pragma once

#include "strix/weight/prefill_allocation.hpp"

namespace strix::qwen::prefill_lowbit {

[[nodiscard]] constexpr bool cuda_dense_rows(bool window, unsigned rows) {
    return !window && rows >= 64U;
}
[[nodiscard]] constexpr bool cuda_expert_rows(unsigned rows) {
    return rows >= 512U;
}

struct Layer {
    bool gdn_in = false, gdn_out = false;
    bool attention_in = false, attention_out = false;
    bool shared_expert = false, routed_experts = false;
};

// These groups match the input segments and the split GDN/attention epilogues
// of the Flash prefill drivers. A routed bank is dispatched as a whole.
inline Layer bind(const weight::PrefillAllocation& plan, unsigned l,
                  std::optional<weight::PrefillAllocation::Width> dense_width = std::nullopt) {
    return {
        plan.admits(l, {"attn_qkv.weight", "attn_gate.weight"}, dense_width),
        plan.admits(l, {"ssm_out.weight"}, dense_width),
        plan.admits(l, {"attn_q.weight", "attn_k.weight", "attn_v.weight"}, dense_width),
        plan.admits(l, {"attn_output.weight"}, dense_width),
        plan.admits(l, {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}, dense_width),
        plan.admits(l, {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}),
    };
}

}  // namespace strix::qwen::prefill_lowbit
