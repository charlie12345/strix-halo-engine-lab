#pragma once

#include "strix/env_flags.hpp"
#include "strix/execution_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// Host-prefix split of a captured C1 serial plan (backend-neutral admission and bookkeeping).
//
// A plan whose PLE step needs the host lookup cannot be captured whole. With the split, the steps the
// executor dispatches up to and including the PLE step form an eager prefix that runs at every token with
// host scalars, exactly as the eager route runs them, and every later step is captured once and replayed.
// The prefix is found in dispatch order at capture and replayed in that same order; nothing of the prefix
// is launched while capturing, so building the graph still executes no token.
namespace strix::serial_graph {

// STRIX_SERIAL_GRAPH_HOST_PREFIX=1 (default off): admit the split where a captured serial graph would
// otherwise be refused for its host PLE lookup. Off: that refusal is unchanged.
[[nodiscard]] inline bool host_prefix_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERIAL_GRAPH_HOST_PREFIX", false, EnvFlagMatch::exact);
    return enabled;
}

enum class StepRoute : std::uint8_t {
    captured,     // recorded into the graph, replayed by the graph launch
    eager,        // prefix kernel step: skipped while capturing, launched eagerly at every token
    bookkeeping,  // prefix position bookkeeping: no launch; the replay owner publishes the position
};

// Why a step may not be part of the eager prefix, or nullptr. The prefix runs before the replay uploads the
// device position and before the replay owner publishes the host position history, so it admits no reader
// or writer of that history other than the bookkeeping step itself, and no other host/runtime step.
[[nodiscard]] constexpr const char* host_prefix_step_refusal(const ExecutionStep& step, bool kernel_step) noexcept {
    if (step.op == SerialOp::position_prepare)
        return kernel_step ? "the position bookkeeping of a host-prefix split is a runtime step" : nullptr;
    if (!kernel_step) return "a host-prefix split admits no host step other than the position bookkeeping";
    if (has_state(step.reads_state, PersistentState::position_history) ||
        has_state(step.writes_state, PersistentState::position_history))
        return "a host-prefix split admits no position reader ahead of the PLE step";
    return nullptr;
}

// Plan-order admission, before any capture: exactly one PLE step, with work after it, and only admitted
// steps ahead of it. Returns the refusal or nullptr. `kernel_step(i)` says whether step i is bound to a kernel.
template <class KernelStep>
[[nodiscard]] const char* host_prefix_plan_refusal(std::span<const ExecutionStep> steps, const KernelStep& kernel_step) {
    std::size_t ple = steps.size(), count = 0;
    for (std::size_t i = 0; i < steps.size(); ++i)
        if (steps[i].op == SerialOp::ple) { ple = i; ++count; }
    if (count != 1U) return "a host-prefix split needs exactly one PLE step";
    if (ple + 1U >= steps.size()) return "a host-prefix split leaves no step to capture";
    for (std::size_t i = 0; i <= ple; ++i)
        if (const auto* refusal = host_prefix_step_refusal(steps[i], kernel_step(i))) return refusal;
    for (std::size_t i = ple + 1U; i < steps.size(); ++i)
        if (!kernel_step(i)) return "a host-prefix split captures kernel steps only";
    return nullptr;
}

// Routes the steps of one capture pass in dispatch order. Disabled: every step is captured (the whole-plan
// graph). Enabled: steps are the eager prefix until the PLE step has been routed, then captured.
class HostPrefixRecorder {
public:
    explicit constexpr HostPrefixRecorder(bool enabled) noexcept : enabled_(enabled), open_(enabled) {}

    [[nodiscard]] StepRoute route(const ExecutionStep& step, bool kernel_step) {
        if (!open_) {
            if (enabled_) {
                if (step.op == SerialOp::ple) throw std::invalid_argument("a host-prefix split needs exactly one PLE step");
                if (!kernel_step) throw std::invalid_argument("a host-prefix split captures kernel steps only");
            }
            ++captured_;
            return StepRoute::captured;
        }
        if (const auto* refusal = host_prefix_step_refusal(step, kernel_step)) throw std::invalid_argument(refusal);
        ++prefix_;
        if (step.op == SerialOp::position_prepare) return StepRoute::bookkeeping;
        if (step.op == SerialOp::ple) open_ = false;
        return StepRoute::eager;
    }

    // Steps ahead of the capture (0 for a whole-plan graph) and steps inside it.
    [[nodiscard]] constexpr std::size_t prefix() const noexcept { return prefix_; }
    [[nodiscard]] constexpr std::size_t captured() const noexcept { return captured_; }
    // A finished pass of an enabled recorder closed its prefix at the PLE step and captured work after it.
    [[nodiscard]] constexpr bool complete() const noexcept { return !enabled_ || (!open_ && captured_ != 0U); }

private:
    bool enabled_;
    bool open_;
    std::size_t prefix_ = 0;
    std::size_t captured_ = 0;
};

// Phase of one replayed token of a split graph, in the captured dispatch order.
enum class ReplayAction : std::uint8_t {
    begin_prefix,   // first dispatch of a split token: admit the token, then run this step by its route
    prefix,         // a later prefix step: run it by its route
    launch,         // first captured step: close the prefix (if any) and launch the graph
    none,           // a later captured step: already inside the launched graph
};

[[nodiscard]] constexpr ReplayAction replay_action(std::size_t index, std::size_t prefix) noexcept {
    if (index < prefix) return index == 0U ? ReplayAction::begin_prefix : ReplayAction::prefix;
    return index == prefix ? ReplayAction::launch : ReplayAction::none;
}

}  // namespace strix::serial_graph
