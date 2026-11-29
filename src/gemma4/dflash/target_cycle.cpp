#include "gemma4/dflash/dflash.hpp"
#include "spec/dflash/host_checks.hpp"
#include <algorithm>
#include <limits>
#include <chrono>
#include "strix/env_flags.hpp"

namespace strix::gemma4::dflash {

using host_detail::require;
using host_detail::finite;

bool enabled_from_environment() {
    const char* value = strix::envcfg::lookup_unrecorded("STRIX_G4_DFLASH");
    return !value || std::string(value) != "0";
}

CycleResult run_cycle(Target& target, KvTxn& transaction, std::uint32_t anchor, std::uint32_t k,
    const DraftCallback& draft, std::size_t budget, std::span<const std::uint32_t> eos, Acceptance* stats,
    std::uint64_t stream, std::uint64_t generation) {
    CycleResult result;
    result.next_anchor = anchor;
    if (budget == 0) return result;
    const std::uint64_t position = transaction.frontier();
    k = admit_window(k, position, budget, enabled_from_environment(), false);
    std::array<std::uint32_t, max_drafts> tokens{};
    if (k > 0) { require(static_cast<bool>(draft), "missing draft callback"); tokens = draft(); }
    std::vector<RowPlan> plan(k + 1);
    for (std::uint32_t r = 0; r <= k; ++r)
        plan[r] = RowPlan{stream, generation, position + r, r == 0 ? anchor : tokens[r - 1], &transaction, r, true};
    const ForwardResult forward = target.forward_rows(plan);
    require(forward.rows == plan.size() && forward.vocab > 0 &&
            forward.logits.size() == forward.rows * forward.vocab &&
            forward.taps.size() == forward.rows * forward.tap_width, "invalid target forward result");
    finite(forward.logits); finite(forward.taps);
    std::vector<std::uint32_t> greedy(plan.size());
    for (std::size_t r = 0; r < plan.size(); ++r) {
        float best = -std::numeric_limits<float>::infinity();
        for (std::uint32_t id = 0; id < forward.vocab; ++id) {
            const float x = forward.logits[r * forward.vocab + id];
            if (gemma4::better(x, id, best, greedy[r])) { best = x; greedy[r] = id; }
        }
    }
    result.verdict = verify_greedy(std::span<const std::uint32_t>(tokens).first(k), greedy, budget, eos, stats);
    result.committed_taps.assign(forward.taps.begin(), forward.taps.begin() + static_cast<std::ptrdiff_t>(std::size_t{result.verdict.processed} * forward.tap_width));
    for (std::uint32_t r = 0; r < result.verdict.processed; ++r) result.committed_positions.push_back(position + r);
    result.next_anchor = result.verdict.emitted.back();
    transaction.commit(result.verdict.processed);
    return result;
}

}  // namespace strix::gemma4::dflash
