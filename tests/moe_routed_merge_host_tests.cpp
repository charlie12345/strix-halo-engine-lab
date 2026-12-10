// Host checks of the routed MoE merge contract (include/strix/moe_routed_merge.hpp) that the fused HC inject prologue
// (src/core/lowprec_hip/hc_inject_norm.inc) shares with the K-quant prompt merge: the BF16 rule against the literal
// kernel expression over every exponent class, the loop-interchange identity (per-element FMA chains visited k-major or
// element-major give the same bits), the zeroing forms and the fused admission rule.
#include "strix/moe_routed_merge.hpp"
#include "strix/execution_plan.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "core/hc_prefill_fold.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mm = strix::moe_merge;
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
// The K-quant prompt merge's BF16 expression, copied literally.
std::uint32_t literal_bf16(float x) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    if ((u & 0x7f800000U) == 0x7f800000U) return (u >> 16U) | ((u & 0xffffU) ? 0x40U : 0U);
    return (u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U;
}

void bf16_rule() {
    // Every upper half with low halves at the rounding boundaries, plus a random sweep.
    constexpr std::uint32_t lows[] = {0x0000U, 0x0001U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU};
    std::size_t checked = 0;
    for (std::uint32_t hi = 0; hi < 0x10000U; ++hi)
        for (const auto lo : lows) {
            const std::uint32_t u = (hi << 16U) | lo;
            require(mm::merge_bf16_bits(u) == literal_bf16(std::bit_cast<float>(u)), "BF16 rule differs at " + std::to_string(u));
            ++checked;
        }
    std::mt19937 rng(17U);
    for (unsigned i = 0; i < 1000000U; ++i, ++checked) {
        const std::uint32_t u = static_cast<std::uint32_t>(rng());
        require(mm::merge_bf16_bits(u) == literal_bf16(std::bit_cast<float>(u)), "BF16 rule differs (random)");
    }
    // NaN never becomes an infinity; ties go to even; the largest finite rounds up to infinity as the kernel does.
    require(mm::merge_bf16_bits(0x7f800001U) == 0x7fc0U, "signalling NaN payload");
    require(mm::merge_bf16_bits(0x7f800000U) == 0x7f80U, "infinity");
    require(mm::merge_bf16_bits(0x3f808000U) == 0x3f80U && mm::merge_bf16_bits(0x3f818000U) == 0x3f82U, "ties to even");
    require(mm::merge_bf16_bits(0x7f7fffffU) == 0x7f80U, "overflow rounds to infinity");
    std::cout << "BF16 rule == K-quant merge expression: " << checked << " values\n";
}

// The standalone merge runs k innermost per element pair; the fused prologue runs k outermost over an 8-element packet.
// Each element's chain is the same sequence of FMAs, so the sums are bitwise equal (including NaN payloads).
void loop_interchange() {
    std::mt19937 rng(23U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (const unsigned top_k : {1U, 2U, 6U, 8U, 10U}) {
        constexpr unsigned hidden = 256U;
        std::vector<float> slots(static_cast<std::size_t>(top_k) * hidden), weights(top_k);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            slots[i] = normal(rng) * (i % 13U == 0U ? 6.0e4F : 1.0F);
            if (i % 997U == 5U) slots[i] = std::bit_cast<float>(0x7fc00123U);
        }
        for (auto& w : weights) w = std::abs(normal(rng));
        std::vector<float> element_major(hidden), k_major(hidden, 0.0F);
        for (unsigned c = 0; c < hidden; ++c) {
            float a = 0.0F;
            for (unsigned k = 0; k < top_k; ++k) a = std::fma(weights[k], slots[k * hidden + c], a);
            element_major[c] = a;
        }
        for (unsigned packet = 0; packet < hidden; packet += 8U)
            for (unsigned k = 0; k < top_k; ++k)
                for (unsigned j = 0; j < 8U; ++j)
                    k_major[packet + j] = std::fma(weights[k], slots[k * hidden + packet + j], k_major[packet + j]);
        for (unsigned c = 0; c < hidden; ++c)
            require(std::bit_cast<std::uint32_t>(element_major[c]) == std::bit_cast<std::uint32_t>(k_major[c]),
                "loop interchange changed a merged value");
    }
    std::cout << "merge loop interchange: bitwise\n";
}

void forms_and_admission() {
    require(!mm::zeroing_form(false, false) && mm::zeroing_form(true, false) && mm::zeroing_form(false, true) &&
            mm::zeroing_form(true, true), "zeroing forms");
    // H32 checkpoint with BF16 route slots: the standalone merge<true, uint16_t> applies exactly the zeroing rules of
    // merge<false, uint16_t>, so the fused hook routes it to the BF16 form.
    require(mm::zeroing_form(true, true) == mm::zeroing_form(false, true), "H32 + BF16 slots is the BF16 zeroing form");
    require(mm::projection_nonfinite == 8U && mm::status_words_per_row == 64U, "status layout");
    require(mm::fused_inject_admitted(4096U, 4096U, 8U, 2048U), "full pass admitted");
    require(mm::fused_inject_admitted(4096U, 17U, 8U, 2560U), "partial rows admitted");
    require(!mm::fused_inject_admitted(2048U, 4096U, 8U, 2048U), "rows beyond the pass rejected");
    require(!mm::fused_inject_admitted(4096U, 4096U, 0U, 2048U), "top_k 0 rejected");
    require(!mm::fused_inject_admitted(4096U, 4096U, 8U, 2000U), "hidden not a multiple of 256 rejected");
    require(!mm::fused_inject_admitted(4096U, 0U, 8U, 2048U), "empty inject rejected");
    std::cout << "merge forms and fused admission: ok\n";
}

// ---- PF-2 caller binding on the tiled-f16 Qwen4 prompt layer pattern ----
// The serial step order of build_serial_decode_execution_plan (src/execution_plan.cpp), mirrored step for step with
// its dependencies and persistent state, for a 40-layer model with the PLE step before layer 2's attention mix and an
// indexed-attention layer every fourth layer (Qwen4 35B-A3B: hidden 2048, 256 experts, top-8).
namespace xs = strix;
std::vector<xs::ExecutionStep> qwen4_layer_steps(std::uint32_t layers, std::uint32_t ple_layer_1based) {
    std::vector<xs::ExecutionStep> steps;
    const auto add = [&](xs::SerialOp op, std::optional<std::uint32_t> layer, std::vector<std::uint32_t> deps,
                         xs::PersistentState state = xs::PersistentState::none) {
        const auto id = static_cast<std::uint32_t>(steps.size());
        steps.push_back({id, op, layer, std::move(deps), state, state, true, false});
        return id;
    };
    const auto embedding = add(xs::SerialOp::token_embedding, std::nullopt, {});
    const auto position = add(xs::SerialOp::position_prepare, std::nullopt, {}, xs::PersistentState::position_history);
    auto hidden = add(xs::SerialOp::hyper_expand, std::nullopt, {embedding});
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        if (layer + 1U == ple_layer_1based)
            hidden = add(xs::SerialOp::ple, layer, {hidden}, xs::PersistentState::ngram_history);
        const auto attn_mix = add(xs::SerialOp::attn_hyper_mix, layer, {hidden});
        const auto core = (layer + 1U) % 4U == 0U ?
            add(xs::SerialOp::indexed_attention, layer, {attn_mix, position}, xs::PersistentState::attention_kv) :
            add(xs::SerialOp::gated_delta_net, layer, {attn_mix}, xs::PersistentState::recurrent_matrix);
        hidden = add(xs::SerialOp::attn_inject, layer, {attn_mix, core});
        const auto mlp_mix = add(xs::SerialOp::mlp_hyper_mix, layer, {hidden});
        const auto route = add(xs::SerialOp::moe_route, layer, {mlp_mix});
        const auto shared = add(xs::SerialOp::shared_expert, layer, {mlp_mix});
        const auto experts = add(xs::SerialOp::moe_experts, layer, {mlp_mix, route});
        const auto combined = add(xs::SerialOp::moe_combine, layer, {experts, shared});
        hidden = add(xs::SerialOp::mlp_inject, layer, {mlp_mix, combined});
    }
    const auto final_mix = add(xs::SerialOp::final_hyper_mix, std::nullopt, {hidden});
    add(xs::SerialOp::lm_head, std::nullopt, {final_mix});
    return steps;
}

// One prefill block of the owner (src/hip_known_prefix_window.hip prefill_defer_routed_merge / prefill_fold) on that
// step list, with the real planners and the real slot: every routed step is armed through
// prefill_routed_merge_combine_step and deferred through defer_admitted; at its combine the folded HC prologue takes
// the merge when prefill_fold_steps starts a full fold and `hc_admits` (the launcher's handoff admission), else the
// combine takes it when `combine_admits`, else it is flushed standalone. Returns the block's witness counts.
struct BlockCase {
    std::uint32_t rows = 8192U, pass_rows = 16384U, top_k = 8U, hidden = 2048U;
    bool enabled = true, kquant_envelope = true, capability_fold = true, hc_admits = true, combine_admits = true;
    std::size_t observed = SIZE_MAX;  // a step the after_step observer reads (never a full entry)
};
mm::FusedInjectCounts run_block(const std::vector<xs::ExecutionStep>& steps, const BlockCase& c) {
    namespace hc = strix::core::hc;
    mm::FusedInjectCounts counts;
    mm::DeferredMergeSlot slot;
    const auto full = [&](std::size_t s) { return s < steps.size() && s != c.observed; };
    std::vector<std::size_t> folded;
    int routed_view = 0, slots = 0, weights = 0;  // distinct operand identities
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (!folded.empty() && folded.front() == i) { folded.erase(folded.begin()); continue; }
        require(folded.empty(), "a folded step was not reached in order");
        if (i == c.observed) {  // an observed step runs its own launch; a pending merge would already be formed
            require(slot.pending() == nullptr || steps[i].op != xs::SerialOp::moe_combine, "observed combine with a pending merge");
            continue;
        }
        if (c.enabled && steps[i].op == xs::SerialOp::moe_experts) {
            ++counts.routed_steps;
            if (!c.kquant_envelope || !hc::prefill_routed_merge_combine_step(steps, i, full)) continue;
            ++counts.armed;
            // One envelope call of c.rows rows in passes of at most pass_rows (moe_prompt_pass::next_pass).
            for (std::uint32_t r0 = 0; r0 < c.rows;) {
                const std::uint32_t n = c.rows - r0 <= c.pass_rows + 15U ? c.rows - r0 : c.pass_rows;
                if (mm::defer_admitted(c.enabled, true, n, c.rows, c.top_k, c.hidden)) {
                    mm::DeferredMerge m;
                    m.rawdots = &slots; m.weights = reinterpret_cast<const float*>(&weights); m.routed = &routed_view;
                    m.routed_stride = 2U * c.hidden; m.rows = n; m.top_k = c.top_k; m.hidden = c.hidden;
                    require(slot.defer(m), "a merge was still pending at the next routed step");
                    ++counts.deferred;
                }
                r0 += n;
            }
            continue;
        }
        const bool pending = steps[i].op == xs::SerialOp::moe_combine && slot.pending() != nullptr;
        const auto following = hc::prefill_fold_steps(steps, i, c.capability_fold, c.capability_fold, full);
        if (pending) {
            const auto& d = *slot.pending();
            const bool view = mm::handoff_matches(d, &routed_view, 2U * c.hidden, c.rows, c.hidden) &&
                mm::combine_matches(d, &routed_view, 2U * c.hidden, c.rows, c.hidden);
            const bool by_hc = following == 2U && c.hc_admits && view;
            const bool by_combine = !by_hc && c.combine_admits && view;
            const auto taker = mm::merge_taker(by_hc, by_combine);
            require(taker == mm::MergeTaker::hc_prologue ? slot.fused() : taker == mm::MergeTaker::combine ? slot.combined() :
                slot.flush() != nullptr, "the pending merge did not end");
            counts.took(taker);
            if (taker == mm::MergeTaker::combine) continue;  // the combine step is done; the inject may still fold
        }
        for (std::size_t offset = 1U; offset <= following; ++offset) folded.push_back(i + offset);
    }
    require(slot.pending() == nullptr && counts.settled(), "a deferred merge outlived its block");
    require(slot.deferred_count() == counts.deferred && slot.fused_count() == counts.hc_prologue &&
            slot.combined_count() == counts.combine && slot.flushed_count() == counts.standalone && slot.dropped_count() == 0U,
        "slot counters differ from the witness");
    return counts;
}

void tiled_f16_qwen4_fold_sequence() {
    namespace hc = strix::core::hc;
    constexpr std::uint32_t layers = 40U;
    const auto steps = qwen4_layer_steps(layers, 2U);
    const auto all = [&](std::size_t s) { return s < steps.size(); };
    // The planner on the real pattern: every routed step has exactly its layer's combine as reader; the combine starts
    // a full fold everywhere except where the next step after its inject is the PLE step (layer 1 -> layer 2).
    std::size_t routed = 0, full_fold = 0, combine_only = 0;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (steps[i].op != xs::SerialOp::moe_experts) continue;
        ++routed;
        const auto at = hc::prefill_routed_merge_combine_step(steps, i, all);
        require(at == i + 1U && steps[at].op == xs::SerialOp::moe_combine && steps[at].layer == steps[i].layer,
            "the routed rows' reader is not the next step's combine");
        const auto fold = hc::prefill_routed_merge_fold_step(steps, i, true, all);
        require(fold == 0U || fold == at, "fold step differs from the combine step");
        require(hc::prefill_routed_merge_fold_step(steps, i, false, all) == 0U, "a disabled combine fold still folds");
        if (fold) ++full_fold; else { ++combine_only; require(*steps[i].layer == 0U, "only the PLE boundary layer lacks the fold"); }
    }
    require(routed == layers && full_fold == layers - 1U && combine_only == 1U, "Qwen4 routed step census");

    // FAST / TURBO tiled-f16 at both envelopes (11.7K: rows 8192; 256K: rows 16384), default 16384-row pass, K-quant
    // envelope, hc-inject-norm capability fold: every one of the 40 routed merges is deferred and fused, none standalone.
    for (const std::uint32_t rows : {8192U, 16384U}) {
        BlockCase c; c.rows = rows;
        const auto n = run_block(steps, c);
        require(n.routed_steps == layers && n.armed == layers && n.deferred == layers, "tiled-f16: a routed step was not deferred");
        require(n.hc_prologue == layers - 1U && n.combine == 1U && n.standalone == 0U && n.fused() == layers,
            "tiled-f16: a routed merge was not fused");
        // The launcher declines the handoff on every layer: the combine takes all 40 (no standalone merge).
        c.hc_admits = false;
        const auto d = run_block(steps, c);
        require(d.deferred == layers && d.hc_prologue == 0U && d.combine == layers && d.standalone == 0U,
            "tiled-f16: a declined HC handoff fell back to the standalone merge");
        // No HC fold selected at all (FAST without the inject + norm capability): still all 40 through the combine.
        c.hc_admits = true; c.capability_fold = false;
        const auto f = run_block(steps, c);
        require(f.deferred == layers && f.combine == layers && f.standalone == 0U, "tiled-f16: no fold must still fuse");
        // Neither taker admits (views differ): every merge runs standalone before its combine, none is lost.
        c.capability_fold = true; c.hc_admits = false; c.combine_admits = false;
        const auto s = run_block(steps, c);
        require(s.deferred == layers && s.fused() == 0U && s.standalone == layers, "unadmitted takers must flush");
    }
    // A partial tail block (rows below the pass, a multiple of 8) is one pass as well.
    { BlockCase c; c.rows = 3504U; const auto n = run_block(steps, c); require(n.fused() == layers, "partial block"); }
    // A multi-pass step (pass below the block) keeps every merge with its pass: armed, never deferred.
    { BlockCase c; c.rows = 16384U; c.pass_rows = 4096U; const auto n = run_block(steps, c);
      require(n.armed == layers && n.deferred == 0U && n.fused() == 0U, "multi-pass step must keep its merges"); }
    // EXACT (no K-quant envelope) and the switch off: nothing armed, nothing changes.
    { BlockCase c; c.kquant_envelope = false; const auto n = run_block(steps, c);
      require(n.routed_steps == layers && n.armed == 0U && n.deferred == 0U, "exact chain must not arm"); }
    { BlockCase c; c.enabled = false; const auto n = run_block(steps, c);
      require(n.routed_steps == 0U && n.armed == 0U && n.deferred == 0U, "switch off must not arm"); }
    // An observed combine keeps the routed row (its reader is not a full entry); an observed inject only moves the
    // merge from the HC prologue to the combine.
    std::size_t combine5 = 0, inject5 = 0;
    for (std::size_t i = 0; i < steps.size(); ++i) if (steps[i].layer == 5U) {
        if (steps[i].op == xs::SerialOp::moe_combine) combine5 = i;
        if (steps[i].op == xs::SerialOp::mlp_inject) inject5 = i;
    }
    { BlockCase c; c.observed = combine5; const auto n = run_block(steps, c);
      require(n.armed == layers - 1U && n.deferred == layers - 1U && n.fused() == layers - 1U, "observed combine"); }
    { BlockCase c; c.observed = inject5; const auto n = run_block(steps, c);
      require(n.deferred == layers && n.hc_prologue == layers - 2U && n.combine == 2U && n.standalone == 0U, "observed inject"); }
    std::cout << "tiled-f16 Qwen4 fold sequence: " << layers << " routed merges fused per block (rows 8192 / 16384)\n";
}

// The fused combine (src/moe_core/routed_merge_combine.inc) against the two launches it replaces: the standalone merge
// (FP32 fmaf chain, merge BF16 rule, zeroing rules) followed by the combine kernel (shared + routed, BF16 round).
void merge_combine_bits() {
    namespace bf = strix::numeric::bf16_bits;
    std::mt19937 rng(41U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    constexpr unsigned hidden = 256U, top_k = 8U, rows = 24U;
    std::size_t checked = 0, zeroed = 0;
    for (const bool zeroing : {false, true})
        for (const bool bf16_slots : {false, true}) {
            if (bf16_slots && !zeroing) continue;
            for (unsigned r = 0; r < rows; ++r) {
                std::vector<float> slots(std::size_t{top_k} * hidden), weights(top_k);
                std::vector<std::uint16_t> shared(hidden), routed(hidden), reference(hidden), fused(hidden);
                for (auto& w : weights) w = std::abs(normal(rng)) / static_cast<float>(top_k);
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    slots[i] = normal(rng) * (i % 11U == 0U ? 3.0e4F : 1.0F);
                    if (r % 5U == 3U && i % 257U == 9U) slots[i] = std::bit_cast<float>(i % 2U ? 0x7f800000U : 0x7fc00321U);
                    if (bf16_slots) slots[i] = bf::round_bf16(slots[i]);
                }
                for (unsigned c = 0; c < hidden; ++c)
                    shared[c] = c % 61U == 7U ? std::uint16_t{0x8000U} : bf::float_to_bf16(normal(rng) * 4.0F);
                const unsigned error = r % 7U == 6U ? 4U : 0U;  // an envelope row status
                // Reference: the standalone merge writes the routed row, the combine reads it.
                for (unsigned p = 0; p < hidden / 2U; ++p) {
                    float sum[2] = {0.0F, 0.0F};
                    for (unsigned k = 0; k < top_k; ++k)
                        for (unsigned e = 0; e < 2U; ++e) sum[e] = std::fmaf(weights[k], slots[std::size_t{k} * hidden + 2U * p + e], sum[e]);
                    const bool zero = zeroing && (error != 0U || !std::isfinite(sum[0]) || !std::isfinite(sum[1]));
                    for (unsigned e = 0; e < 2U; ++e)
                        routed[2U * p + e] = zero ? std::uint16_t{0U} :
                            static_cast<std::uint16_t>(mm::merge_bf16_bits(std::bit_cast<std::uint32_t>(sum[e])));
                    zeroed += zero ? 1U : 0U;
                }
                for (unsigned c = 0; c < hidden; ++c)
                    reference[c] = bf::float_to_bf16(bf::bf16_to_float(shared[c]) + bf::bf16_to_float(routed[c]));
                // Fused: the kernel's statement order (pair words, routed word 0 when the form zeroes, then the add).
                for (unsigned p = 0; p < hidden / 2U; ++p) {
                    std::uint32_t word = 0U;
                    if (!zeroing || error == 0U) {
                        float a = 0.0F, b = 0.0F;
                        for (unsigned k = 0; k < top_k; ++k) {
                            a = std::fmaf(weights[k], slots[std::size_t{k} * hidden + 2U * p], a);
                            b = std::fmaf(weights[k], slots[std::size_t{k} * hidden + 2U * p + 1U], b);
                        }
                        if (!zeroing || (std::isfinite(a) && std::isfinite(b)))
                            word = mm::merge_bf16_bits(std::bit_cast<std::uint32_t>(a)) |
                                (mm::merge_bf16_bits(std::bit_cast<std::uint32_t>(b)) << 16U);
                    }
                    const std::uint32_t x = static_cast<std::uint32_t>(shared[2U * p]) | (static_cast<std::uint32_t>(shared[2U * p + 1U]) << 16U);
                    const float lo = std::bit_cast<float>(x << 16U) + std::bit_cast<float>(word << 16U);
                    const float hi = std::bit_cast<float>(x & 0xffff0000U) + std::bit_cast<float>(word & 0xffff0000U);
                    fused[2U * p] = bf::float_to_bf16(lo);
                    fused[2U * p + 1U] = bf::float_to_bf16(hi);
                }
                for (unsigned c = 0; c < hidden; ++c, ++checked) {
                    // A NaN sum keeps its sign and quiet bit through the add; compare bits except NaN payload choice,
                    // which the device pins by operand order (shared first) on both sides.
                    const bool nan = (reference[c] & 0x7f80U) == 0x7f80U && (reference[c] & 0x007fU) != 0U;
                    require(nan ? ((fused[c] & 0x7f80U) == 0x7f80U && (fused[c] & 0x007fU) != 0U) : fused[c] == reference[c],
                        "fused merge + combine differs from merge then combine at row " + std::to_string(r) + " column " + std::to_string(c));
                }
            }
        }
    require(zeroed != 0U, "the zeroing forms were not exercised");
    // The combined row never depends on the routed row's storage: -0 shared plus a zeroed routed word is +0.
    require(bf::float_to_bf16(bf::bf16_to_float(0x8000U) + bf::bf16_to_float(0U)) == 0U, "-0 + zeroed routed");
    std::cout << "fused merge + combine == merge then combine: " << checked << " elements bitwise\n";
}
}  // namespace

int main() try {
    bf16_rule();
    loop_interchange();
    forms_and_admission();
    tiled_f16_qwen4_fold_sequence();
    merge_combine_bits();
    std::cout << "strix-moe-routed-merge-host-tests: PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
