#pragma once

#include "strix/execution_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace strix::core::hc {

constexpr bool prefill_fold_rows(std::size_t rows) noexcept {
    return rows >= 16U && rows % 8U == 0U;
}

// For an admitted, unobserved fold, the rounded combine row can stay in the
// epilogue when its only consumer is the immediately following MLP injection.
inline bool prefill_combined_row_is_private(std::span<const ExecutionStep> steps, std::size_t first) {
    if (first >= steps.size() || steps.size() - first < 2U) return false;
    const auto& combine = steps[first];
    const auto& inject = steps[first + 1U];
    if (combine.op != SerialOp::moe_combine || inject.op != SerialOp::mlp_inject || combine.layer != inject.layer)
        return false;
    const auto consumes_combined = [&](const ExecutionStep& step) {
        return std::ranges::find(step.dependencies, combine.id) != step.dependencies.end();
    };
    return consumes_combined(inject) && std::ranges::none_of(steps.subspan(first + 2U), consumes_combined);
}

// Number of subsequent steps that the owner may take with this step. The caller's
// full-entry predicate excludes observed, skipped and differently sliced steps.
template <class FullEntry>
std::size_t prefill_fold_steps(std::span<const ExecutionStep> steps, std::size_t first,
    bool combine, bool inject, const FullEntry& full) {
    const auto stateless_full = [&](std::size_t i) {
        return i < steps.size() && steps[i].reads_state == PersistentState::none &&
            steps[i].writes_state == PersistentState::none && full(i);
    };
    const auto inject_step = [&](std::size_t i) {
        return stateless_full(i) && (steps[i].op == SerialOp::attn_inject || steps[i].op == SerialOp::mlp_inject);
    };
    const auto mix_step = [&](std::size_t i) {
        return stateless_full(i) && (steps[i].op == SerialOp::attn_hyper_mix ||
            steps[i].op == SerialOp::mlp_hyper_mix || steps[i].op == SerialOp::final_hyper_mix);
    };
    if (!stateless_full(first)) return 0U;
    if (combine && steps[first].op == SerialOp::moe_combine && inject_step(first + 1U) && mix_step(first + 2U))
        return 2U;
    if (inject && inject_step(first) && mix_step(first + 1U)) return 1U;
    return 0U;
}

// PF-2 (strix/moe_routed_merge.hpp): the moe_combine step that is the only reader of the routed-expert step `first`'s
// rows, or 0 when the routed merge must stay with its own step. The combine must sit in the same layer and be a full,
// stateless, unobserved entry (the caller's predicate), so the owner can hand it the merge: either its HC fold's
// prologue or the combine itself then forms the routed values, and no step ever reads the routed row. The steps after
// the combine do not matter here (a layer whose inject is followed by PLE, the final mix or an observed step still
// takes the merge into its combine).
template <class FullEntry>
std::size_t prefill_routed_merge_combine_step(std::span<const ExecutionStep> steps, std::size_t first,
    const FullEntry& full) {
    if (first >= steps.size() || steps[first].op != SerialOp::moe_experts || !full(first)) return 0U;
    const auto reads_routed = [&](const ExecutionStep& step) {
        return std::ranges::find(step.dependencies, steps[first].id) != step.dependencies.end();
    };
    std::size_t at = 0U;
    for (std::size_t i = first + 1U; i < steps.size(); ++i) {
        if (!reads_routed(steps[i])) continue;
        if (at || steps[i].op != SerialOp::moe_combine || steps[i].layer != steps[first].layer) return 0U;
        at = i;
    }
    if (!at || steps[at].reads_state != PersistentState::none || steps[at].writes_state != PersistentState::none ||
        !full(at))
        return 0U;
    return at;
}

// That combine when it also starts a full combine + inject + HC fold (prefill_fold_steps == 2): the step whose folded
// prologue can take the merge. 0 otherwise (the combine itself may still take it).
template <class FullEntry>
std::size_t prefill_routed_merge_fold_step(std::span<const ExecutionStep> steps, std::size_t first, bool combine,
    const FullEntry& full) {
    const auto at = prefill_routed_merge_combine_step(steps, first, full);
    return combine && at && prefill_fold_steps(steps, at, true, false, full) == 2U ? at : 0U;
}

}  // namespace strix::core::hc
