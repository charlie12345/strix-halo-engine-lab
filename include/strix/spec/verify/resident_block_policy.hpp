#pragma once

#include "strix/exec/draft_graph.hpp"
#include "strix/token_sampling_device.hpp"

namespace strix::spec {

// Use the same admission before loading the drafter and at the point where
// a CLI or a served lane submits its first scored window.
[[nodiscard]] inline bool resident_block_sampling_requested(const TokenSamplingPolicy& policy,
    const TokenSamplerOptions& options, bool sampled_tier) {
    return sampled_tier && token_sampling_enabled(policy) && exec::resident_draft_verify_requested(true) &&
        !options.trace_rng && options.force_reject_row == TokenSamplerOptions::forced_rejection_off &&
        device_draft_sampling_enabled(policy);
}

[[nodiscard]] inline bool resident_block_pass_requested(const TokenSampler* sampler, bool sampled_tier) {
    if (!sampler) return exec::resident_draft_verify_requested();
    return resident_block_sampling_requested(sampler->policy(), sampler->options(), sampled_tier);
}

}  // namespace strix::spec
