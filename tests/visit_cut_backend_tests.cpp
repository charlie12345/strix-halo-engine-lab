// Backend wiring of the visit cut, host only (nothing runs on a GPU):
//   switches   STRIX_VISIT_CUT / STRIX_PERSISTENT_VISIT resolve default OFF, only the exact "1" enables; a site needs
//              the switch, decode (not prefill) and bound rows; the persistent visit is chosen only with both costs
//              measured and a launch dearer than a barrier.
//   recipe     a CUDA recipe in the launch order of a served decode visit (readout, norm, projections, glue, KV store,
//              attention core, finite check, gate, output projection, round, convolution, add, readout, norm, router,
//              route, plan, expert gate/up, activation, expert down, combine, convolution, add): launches per visit
//              today, the cut's target (one per matrix stage plus kept transfers), and the recipe after the cut is
//              consumed: with no fused body the compiled program is the incumbent one, node for node; with a fused
//              body per group every group is one launch at its place and the members keep their launch order.
//   window     the decode-window convolution of site conv_window (a thread per channel: rows in order, the store's
//              residual add, then that channel's history commit) against the split chain it replaces (tape copy,
//              row-owned convolution, history commit, residual add), on the shared scalar functions of
//              core/short_convolution.hpp: tape, history and sum bits, sum in place on the residual included
//              (order and aliasing; infinities, denormals and signed zeros, no NaN operands on the host).
#include "core/short_convolution.hpp"
#include "exec/cuda_program_recipe.hpp"
#include "exec/visit_cut_switch.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace strix::exec;
namespace graph = strix::graph;
namespace conv = strix::core::causal_conv;

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("visit cut backend: FAIL %s\n", what);
    ++failures;
}

void switches() {
    namespace cut = visit_cut;
    check(!cut::kDefault && !cut::resolve(nullptr).on && !cut::resolve("").on, "default is off");
    check(cut::resolve("1").on && cut::resolve("1").from_env, "1 enables");
    check(!cut::resolve("0").on && cut::resolve("0").from_env, "0 is an explicit off");
    for (const char* other : {"2", "11", "true", "on", " 1"})
        check(!cut::resolve(other).on && !cut::resolve(other).from_env, "other values keep the default");
    check(cut::admitted(true, false, true) && !cut::admitted(false, false, true) && !cut::admitted(true, true, true) &&
              !cut::admitted(true, false, false), "site admission: switch, decode, bound rows");
    check(!cut::window_rows(0) && !cut::window_rows(1) && cut::window_rows(2) && cut::window_rows(4) &&
              cut::window_rows(cut::kWindowMaxRows) && !cut::window_rows(cut::kWindowMaxRows + 1U), "window rows");
    check(!cut::persistent_chosen(cut::resolve_persistent(nullptr, "9", "1")), "persistent: off by default");
    check(!cut::persistent_chosen(cut::resolve_persistent("1", nullptr, nullptr)), "persistent: unmeasured, not chosen");
    check(!cut::persistent_chosen(cut::resolve_persistent("1", "5", nullptr)), "persistent: barrier unmeasured");
    check(!cut::persistent_chosen(cut::resolve_persistent("1", "1.5", "1.5")), "persistent: equal costs, not chosen");
    check(!cut::persistent_chosen(cut::resolve_persistent("1", "1.2", "2.5")), "persistent: dearer barrier");
    check(cut::persistent_chosen(cut::resolve_persistent("1", "6.5", "1.1")), "persistent: dearer launch chosen");
    check(cut::parse_cost("abc") == 0.0 && cut::parse_cost("-1") == 0.0 && cut::parse_cost("3x") == 0.0 &&
              cut::parse_cost("2.5") == 2.5, "cost parse");
}

KernelBinding leaf(std::string_view identity) {
    KernelBinding binding;
    binding.fn = +[](std::span<const std::byte>, const Grid&, void*) {};
    binding.identity = binding.exact_identity = std::string(identity);
    binding.grid = {{1U, 1U, 1U}, {32U, 1U, 1U}, 0U};
    binding.predicted.launches = 1U;
    binding.pdl = {PdlWait::before_step_io, PdlOptOut::none};
    return binding;
}

struct Stage {
    std::string_view identity;
    std::optional<graph::Op> anchor;
};

// One served decode visit on CUDA at more than one row, in launch order.
constexpr std::array kVisit{
    Stage{"readout", {}},        Stage{"norm", {}},          Stage{"qkv", graph::Op::linear},
    Stage{"glue", {}},           Stage{"kv_store", {}},      Stage{"flash", graph::Op::attend},
    Stage{"finite", {}},         Stage{"gate", {}},          Stage{"wo", graph::Op::linear},
    Stage{"round", {}},          Stage{"conv", {}},          Stage{"add", {}},
    Stage{"readout", {}},        Stage{"norm", {}},          Stage{"router", graph::Op::linear},
    Stage{"route", {}},          Stage{"plan", {}},          Stage{"gate_up", graph::Op::linear},
    Stage{"activation", {}},     Stage{"down", graph::Op::linear},
    Stage{"combine", {}},        Stage{"conv", {}},          Stage{"add", {}},
};
constexpr std::uint32_t kVisits = 3U, kAnchors = 6U;

CudaProgramRecipe visits(std::vector<float>& tape) {
    CudaProgramRecipe recipe;
    recipe.stage("flags");
    recipe.clear({tape.data(), sizeof(float), 0});
    for (std::uint32_t v = 0; v < kVisits; ++v) {
        recipe.visit(static_cast<std::int32_t>(v));
        for (const auto& stage : kVisit) {
            recipe.stage(stage.identity);
            if (stage.identity == "conv") recipe.copy(CudaNodeKind::copy_d2d, {tape.data() + 1, tape.data(), sizeof(float)});
            if (stage.anchor) recipe.declare(*stage.anchor);
            recipe.kernel(leaf(stage.identity));
        }
    }
    recipe.visit(-1);
    recipe.stage("head");
    recipe.declare(graph::Op::head);
    recipe.kernel(leaf("head"));
    recipe.copy(CudaNodeKind::copy_d2h_pinned, {tape.data() + 2, tape.data(), sizeof(float)});
    return recipe;
}

constexpr auto undeclared = [](std::string_view) { return std::pair<graph::Op, std::string_view>{graph::Op::elementwise, {}}; };

void recipe() {
    std::vector<float> tape(4U);
    const auto incumbent = visits(tape);
    const auto before = incumbent.compile(ProgramKey{}, CudaReadback::executor);
    const auto cut = incumbent.visit_cut(undeclared);
    const auto kernels = static_cast<std::uint32_t>(kVisit.size());
    constexpr std::uint32_t kCopies = 2U;  // the two tape copies of a visit
    check(cut.kernels_before(1) == kernels + kCopies, "nodes of a visit today");
    // Target: one launch per matrix stage plus the kept nodes. Nothing moves across a tape copy, so the row work
    // before it (the round, the combine) keeps its launch; the convolution and the add after it join the next stage.
    check(cut.kernels_after(1) == kAnchors + kCopies + 2U, "nodes of a visit after the cut");
    check(cut_order(cut).size() == incumbent.size(), "cut covers every node");
    {
        const auto order = cut_order(cut);
        bool identity = true;
        for (std::uint32_t i = 0; i < order.size(); ++i) identity = identity && order[i] == i;
        check(identity, "launch order unchanged");
    }
    std::uint32_t in_visit = 0;
    for (const auto& group : cut.groups) in_visit += group.layer == 1 ? 1U : 0U;
    check(in_visit == kAnchors, "one group per matrix stage");

    // No fused body: the recipe replays to the incumbent program.
    auto replay = visits(tape);
    const auto none = replay.apply_visit_cut(cut, [](const CudaCutMembers&) { return std::optional<KernelBinding>{}; });
    check(none.fused == 0U && none.launches_after == none.launches_before && none.groups == cut.groups.size(),
          "no fused body keeps every launch");
    const auto same = replay.compile(ProgramKey{}, CudaReadback::executor);
    bool equal = same.program.launches.size() == before.program.launches.size() &&
                 same.binding.nodes.size() == before.binding.nodes.size();
    for (std::size_t i = 0; equal && i < before.program.launches.size(); ++i) {
        const auto& a = same.program.launches[i];
        const auto& b = before.program.launches[i];
        equal = a.identity == b.identity && a.chain_identity == b.chain_identity && a.kernels == b.kernels &&
                same.binding.nodes[i].kind == before.binding.nodes[i].kind &&
                same.binding.nodes[i].after == before.binding.nodes[i].after;
    }
    check(equal, "replayed recipe compiles to the incumbent program");

    // A fused body for every group: one launch per group, members in launch order.
    auto fused = visits(tape);
    std::uint32_t offered = 0;
    const auto all = fused.apply_visit_cut(cut, [&](const CudaCutMembers& members) {
        ++offered;
        std::string chain;
        for (const auto* p : members.prologue) chain += p->identity + ">";
        chain += "[" + members.anchor->identity + "]";
        for (const auto* e : members.epilogue) chain += ">" + e->identity;
        auto binding = leaf("fused:" + chain);
        return std::optional<KernelBinding>(std::move(binding));
    });
    check(all.fused == offered && all.launches_after == all.launches_target, "every offered group is one launch");
    check(all.launches_before == incumbent.size() && all.launches_after == fused.size(), "node counts");
    const auto program = fused.compile(ProgramKey{}, CudaReadback::executor);
    check(program.program.launches.size() == all.launches_after, "compiled nodes after the cut");
    bool seen_first = false;
    for (const auto& launch : program.program.launches) {
        if (launch.identity == "fused:readout>norm>[qkv]") seen_first = true;
        check(launch.identity.find("fused:") != 0U || launch.kernels == 1U, "a fused group is one kernel");
    }
    check(seen_first, "readout and norm join the projection as its prologue, in order");
    bool crossing = false;
    for (const auto& launch : program.program.launches)
        crossing = crossing || launch.identity == "fused:conv>add>readout>norm>[qkv]";
    check(crossing, "the tail of a visit joins the next visit's first matrix stage");
    std::printf("visit cut backend: visit launches today=%u target=%u; step %u -> %u (fused bodies for all groups)\n",
                cut.kernels_before(1), cut.kernels_after(1), all.launches_before, all.launches_after);

    // The persistent visit: only on SM120, only with the measured launch dearer than the measured barrier; the
    // visits with a kept launch (the tape copies here) stay as launches.
    {
        namespace sw = visit_cut;
        using strix::device::ArchMask;
        const auto measured = sw::resolve_persistent("1", "6.0", "1.0");
        check(!plan_persistent_visits(cut, persistent_visit_policy(sw::resolve_persistent(nullptr, "6", "1"),
                                                                 ArchMask::sm120)).chosen, "persistent: switch off");
        check(!plan_persistent_visits(cut, persistent_visit_policy(sw::resolve_persistent("1", nullptr, nullptr),
                                                                 ArchMask::sm120)).chosen, "persistent: unmeasured");
        check(!plan_persistent_visits(cut, persistent_visit_policy(measured, ArchMask::gfx1151)).chosen,
              "persistent: never on gfx1151");
        const auto broken = plan_persistent_visits(cut, persistent_visit_policy(measured, ArchMask::sm120));
        check(!broken.chosen && broken.visits.empty(), "persistent: a visit with a kept launch is excluded");
        CudaProgramRecipe plain;
        for (std::uint32_t v = 0; v < 3U; ++v) {
            plain.visit(static_cast<std::int32_t>(v));
            for (const auto& stage : kVisit) {
                if (stage.anchor) plain.declare(*stage.anchor);
                plain.kernel(leaf(stage.identity));
            }
        }
        // The last visit's tail has no matrix stage to join here, so that visit keeps its launches.
        const auto plain_cut = plain.visit_cut(undeclared);
        const auto chosen = plan_persistent_visits(plain_cut, persistent_visit_policy(measured, ArchMask::sm120));
        check(chosen.chosen && chosen.visits.size() == 2U && chosen.visits[0].phases.size() == kAnchors &&
                  chosen.visits[0].barriers == kAnchors - 1U, "persistent: phases are the cut groups of a visit");
    }

    // A cut of another recipe is refused.
    CudaProgramRecipe other;
    other.kernel(leaf("x"));
    bool threw = false;
    try {
        (void)other.apply_visit_cut(cut, [](const CudaCutMembers&) { return std::optional<KernelBinding>{}; });
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a foreign cut is refused");
}

std::uint32_t bits(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> values(std::size_t count, std::uint32_t seed) {
    std::vector<float> out(count);
    std::uint32_t state = seed;
    for (auto& v : out) {
        state = state * 1664525U + 1013904223U;
        v = static_cast<float>(static_cast<int>(state >> 16) - 32768) / 4096.0F;
        const auto pick = state % 61U;
        std::uint32_t special = 0;
        // No NaN inputs here: with two NaN operands a host compiler may pick either payload per loop, which says
        // nothing about the kernels. The device fixture (visit_cut_cuda_fixture.cu) carries NaNs of several payloads.
        if (pick == 2U) special = 0x7F800000U;
        else if (pick == 3U) special = state & 0x007FFFFFU;
        else if (pick == 4U) special = 0x80000000U;
        else continue;
        std::memcpy(&v, &special, sizeof(special));
    }
    return out;
}

struct Images {
    std::vector<float> tape, history, sum;
};

float convolved(const strix::core::ShortConvolution& plan, const std::vector<float>& input,
                const std::vector<float>& weights, const std::vector<float>& history, std::size_t row,
                std::size_t channel) {
    using Ops = conv::OrderedOps;
    const auto sample = [&](std::size_t lag) {
        if (lag <= row) return input[(row - lag) * plan.channels + channel];
        return history[(plan.taps - 1 - (lag - row)) * plan.channels + channel];
    };
    const auto weight = [&](std::size_t lag) { return weights[lag * plan.channels + channel]; };
    const float sum = conv::weighted_taps<true, false, Ops>(plan.taps, sample, weight);
    return conv::round_output(conv::epilogue<Ops>(plan, sum, input[row * plan.channels + channel]));
}

float added(float value, float carry, bool convolution_first, bool round_sum) {
    const float sum = convolution_first ? conv::OrderedOps::add(value, carry) : conv::OrderedOps::add(carry, value);
    return round_sum ? conv::round_output(sum) : sum;
}

// rows x channels; `in_place`: the sum overwrites the residual image.
Images run(bool window, std::size_t rows, bool residual, bool in_place, bool convolution_first, bool round_sum) {
    const strix::core::ShortConvolution plan{37U, 4U, 0U, 1.0F, 2.0F};
    const auto elements = rows * plan.channels;
    const auto input = values(elements, 5U + static_cast<std::uint32_t>(rows));
    const auto weights = values(plan.taps * plan.channels, 17U);
    auto history = values((plan.taps - 1U) * plan.channels, 29U);
    auto carry = values(elements, 43U);
    std::vector<float> tape(elements, -1.0F), sum(elements, -2.0F);
    auto& out = residual && in_place ? carry : sum;
    if (window) {
        for (std::size_t channel = 0; channel < plan.channels; ++channel) {
            for (std::size_t row = 0; row < rows; ++row) {
                const auto index = row * plan.channels + channel;
                const float value = convolved(plan, input, weights, history, row, channel);
                tape[index] = input[index];
                out[index] = residual ? added(value, carry[index], convolution_first, round_sum) : value;
            }
            conv::commit_history(plan.taps - 1, rows, plan.channels, channel, history.data(), input.data(),
                                 history.data());
        }
    } else {
        tape = input;
        std::vector<float> scratch(elements);
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t channel = 0; channel < plan.channels; ++channel)
                scratch[row * plan.channels + channel] = convolved(plan, input, weights, history, row, channel);
        for (std::size_t channel = 0; channel < plan.channels; ++channel)
            conv::commit_history(plan.taps - 1, rows, plan.channels, channel, history.data(), input.data(),
                                 history.data());
        for (std::size_t i = 0; i < elements; ++i)
            out[i] = residual ? added(scratch[i], carry[i], convolution_first, round_sum) : scratch[i];
    }
    return {std::move(tape), std::move(history), std::move(out)};
}

void window() {
    unsigned cases = 0;
    for (const std::size_t rows : {2U, 3U, 4U, 5U, 8U, 64U}) {
        for (unsigned form = 0; form < 9U; ++form) {
            const bool residual = form != 0U, in_place = (form & 1U) != 0U, first = form >= 5U, round = form % 3U == 0U;
            const auto split = run(false, rows, residual, in_place, first, round);
            const auto fused = run(true, rows, residual, in_place, first, round);
            check(same_bits(split.tape, fused.tape) && same_bits(split.history, fused.history) &&
                      same_bits(split.sum, fused.sum), "window bits equal the split chain");
            ++cases;
        }
    }
    check(bits(added(1.0F, 2.0F, true, false)) == bits(3.0F), "add");
    std::printf("visit cut backend: window convolution, %u cases bit-identical to the split chain\n", cases);
}

}  // namespace

int main() {
    switches();
    recipe();
    window();
    std::printf("visit cut backend: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
