#include "strix/serial_graph_split.hpp"

#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace strix;
using serial_graph::HostPrefixRecorder;
using serial_graph::ReplayAction;
using serial_graph::StepRoute;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
template <class F>
void rejects(F&& f, const char* what) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, what);
}

ModelContract model(std::uint64_t ple_layer) {
    auto m = ModelContract::qwen38_flash_next();
    m.ple_layer_1based = ple_layer;
    return m;
}

// Graph-mode plans bind every step to a kernel except the position bookkeeping.
bool kernel(const ExecutionStep& step) { return step.op != SerialOp::position_prepare; }

std::size_t ple_index(const SerialExecutionPlan& plan) {
    for (std::size_t i = 0; i < plan.steps.size(); ++i)
        if (plan.steps[i].op == SerialOp::ple) return i;
    return plan.steps.size();
}

const char* plan_refusal(const SerialExecutionPlan& plan) {
    return serial_graph::host_prefix_plan_refusal(std::span<const ExecutionStep>(plan.steps),
        [&](std::size_t i) { return kernel(plan.steps[i]); });
}

// One capture pass over the plan in plan order.
std::vector<StepRoute> record(const SerialExecutionPlan& plan, HostPrefixRecorder& recorder) {
    std::vector<StepRoute> routes;
    for (const auto& step : plan.steps) routes.push_back(recorder.route(step, kernel(step)));
    return routes;
}

void test_real_plans() {
    // PLE after layer 0 (the model default) and PLE ahead of layer 0.
    for (const std::uint64_t layer : {2U, 1U}) {
        const auto plan = build_serial_decode_execution_plan(model(layer));
        const auto ple = ple_index(plan);
        expect(ple < plan.steps.size() && plan.ple_steps == 1U, "the plan has its PLE step");
        expect(plan_refusal(plan) == nullptr, "a plan with its PLE ahead of the first attention layer is admitted");

        HostPrefixRecorder recorder(true);
        const auto routes = record(plan, recorder);
        expect(recorder.complete() && recorder.prefix() == ple + 1U &&
               recorder.prefix() + recorder.captured() == plan.steps.size(), "the prefix closes at the PLE step");
        std::size_t eager = 0, bookkeeping = 0;
        for (std::size_t i = 0; i < routes.size(); ++i) {
            if (i <= ple) {
                expect(routes[i] != StepRoute::captured, "no prefix step is captured");
                expect((routes[i] == StepRoute::bookkeeping) == (plan.steps[i].op == SerialOp::position_prepare),
                       "only the position bookkeeping is a no-launch prefix step");
                eager += routes[i] == StepRoute::eager;
                bookkeeping += routes[i] == StepRoute::bookkeeping;
            } else {
                expect(routes[i] == StepRoute::captured, "every step after the PLE step is captured");
            }
        }
        expect(bookkeeping == 1U && eager == ple, "the prefix is its kernel steps plus one bookkeeping step");
        expect(routes[ple] == StepRoute::eager, "the PLE step itself runs eagerly");
        // Layer 0 runs ahead of a PLE at layer 2; a PLE at layer 1 leaves only embedding and expansion.
        expect(layer == 2U ? ple > 3U : ple == 3U, "prefix extent follows the PLE layer");
        expect(plan.steps.back().op == SerialOp::lm_head && routes.back() == StepRoute::captured,
               "the LM head is inside the capture");

        // Replay phases over the captured order.
        const auto prefix = recorder.prefix();
        std::size_t begins = 0, launches = 0;
        for (std::size_t i = 0; i < routes.size(); ++i) {
            const auto action = serial_graph::replay_action(i, prefix);
            begins += action == ReplayAction::begin_prefix;
            launches += action == ReplayAction::launch;
            expect((action == ReplayAction::begin_prefix || action == ReplayAction::prefix) == (i < prefix),
                   "prefix steps replay eagerly");
            expect((action == ReplayAction::launch) == (i == prefix), "the graph launches at the first captured step");
            expect(action != ReplayAction::begin_prefix || i == 0U, "the token is admitted at its first dispatch");
        }
        expect(begins == 1U && launches == 1U, "one admission and one graph launch per token");

        // The whole-plan graph: every step captured, the launch at the first dispatch as before.
        HostPrefixRecorder whole(false);
        const auto whole_routes = record(plan, whole);
        expect(whole.complete() && whole.prefix() == 0U && whole.captured() == plan.steps.size(), "whole-plan capture");
        for (const auto route : whole_routes) expect(route == StepRoute::captured, "whole-plan steps are captured");
        expect(serial_graph::replay_action(0U, 0U) == ReplayAction::launch &&
               serial_graph::replay_action(1U, 0U) == ReplayAction::none &&
               serial_graph::replay_action(plan.steps.size() - 1U, 0U) == ReplayAction::none,
               "a whole-plan graph launches at its first dispatch and nowhere else");
    }
}

void test_refusals() {
    // An attention layer ahead of the PLE step reads the position history the prefix has not published.
    {
        auto m = model(2U);
        m.ple_layer_1based = m.full_attention_interval + 1U;  // the PLE step follows the first attention layer
        const auto plan = build_serial_decode_execution_plan(m);
        bool attention_ahead = false;
        for (std::size_t i = 0; i < ple_index(plan); ++i)
            attention_ahead = attention_ahead || plan.steps[i].op == SerialOp::indexed_attention;
        expect(attention_ahead, "the refusal fixture places an attention layer ahead of the PLE step");
        const auto* refusal = plan_refusal(plan);
        expect(refusal && std::string_view(refusal).find("position reader") != std::string_view::npos,
               "a position reader ahead of the PLE step refuses the split");
        HostPrefixRecorder recorder(true);
        rejects([&] { (void)record(plan, recorder); }, "the recorder refuses the same plan in dispatch order");
        expect(!recorder.complete(), "a refused pass is not complete");
    }
    auto plan = build_serial_decode_execution_plan(model(2U));
    const auto ple = ple_index(plan);
    {
        auto none = plan;
        none.steps.erase(none.steps.begin() + static_cast<std::ptrdiff_t>(ple));
        expect(plan_refusal(none) != nullptr, "a plan without a PLE step has no split");
        // Every step is still prefix: the pass stops at the first attention layer and never closes.
        HostPrefixRecorder recorder(true);
        rejects([&] { (void)record(none, recorder); }, "a pass without a PLE step stops at the first position reader");
        expect(!recorder.complete() && recorder.captured() == 0U, "a pass that never met the PLE step is incomplete");
        // Without any position reader the pass ends open: still incomplete.
        HostPrefixRecorder open(true);
        for (std::size_t i = 0; i < ple; ++i) (void)open.route(none.steps[i], kernel(none.steps[i]));
        expect(!open.complete() && open.prefix() == ple, "a prefix that never closed is incomplete");
    }
    {
        auto twice = plan;
        twice.steps.push_back(twice.steps[ple]);
        expect(plan_refusal(twice) != nullptr, "two PLE steps refuse the split");
        HostPrefixRecorder recorder(true);
        rejects([&] { (void)record(twice, recorder); }, "the recorder refuses a second PLE step");
    }
    {
        auto last = plan;
        last.steps.resize(ple + 1U);
        expect(plan_refusal(last) != nullptr, "a PLE step with nothing after it leaves no capture");
        HostPrefixRecorder recorder(true);
        (void)record(last, recorder);
        expect(!recorder.complete() && recorder.prefix() == ple + 1U, "a prefix without captured work is incomplete");
    }
    {
        // A host step other than the position bookkeeping, on either side of the PLE step.
        const auto host_at = [&](std::size_t index) {
            return serial_graph::host_prefix_plan_refusal(std::span<const ExecutionStep>(plan.steps),
                [&](std::size_t i) { return i != index && kernel(plan.steps[i]); });
        };
        expect(host_at(0U) != nullptr, "a host embedding step refuses the split");
        expect(host_at(ple) != nullptr, "a host PLE step refuses the split");
        expect(host_at(plan.steps.size() - 1U) != nullptr, "a host step after the PLE step refuses the split");
        HostPrefixRecorder recorder(true);
        rejects([&] { (void)recorder.route(plan.steps[0], false); }, "the recorder refuses a host prefix step");
        HostPrefixRecorder after(true);
        for (std::size_t i = 0; i <= ple; ++i) (void)after.route(plan.steps[i], kernel(plan.steps[i]));
        rejects([&] { (void)after.route(plan.steps[ple + 1U], false); }, "the recorder refuses a captured host step");
    }
    {
        // The position bookkeeping bound to a kernel is not the graph position launcher.
        ExecutionStep position;
        position.op = SerialOp::position_prepare;
        expect(serial_graph::host_prefix_step_refusal(position, true) != nullptr &&
               serial_graph::host_prefix_step_refusal(position, false) == nullptr, "position bookkeeping is a runtime step");
        ExecutionStep writer;
        writer.op = SerialOp::gated_delta_net;
        writer.writes_state = PersistentState::position_history;
        expect(serial_graph::host_prefix_step_refusal(writer, true) != nullptr, "a position writer is refused");
        writer.writes_state = PersistentState::recurrent_matrix | PersistentState::convolution_history;
        expect(serial_graph::host_prefix_step_refusal(writer, true) == nullptr, "a recurrent layer may run in the prefix");
    }
}

static_assert(serial_graph::replay_action(0U, 3U) == ReplayAction::begin_prefix);
static_assert(serial_graph::replay_action(2U, 3U) == ReplayAction::prefix);
static_assert(serial_graph::replay_action(3U, 3U) == ReplayAction::launch);
static_assert(serial_graph::replay_action(4U, 3U) == ReplayAction::none);

}  // namespace

int main() {
    test_real_plans();
    test_refusals();
    if (failures != 0) {
        std::fprintf(stderr, "serial graph split tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("serial graph split tests passed");
    return 0;
}
