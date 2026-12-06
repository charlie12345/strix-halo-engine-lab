#pragma once

#include "strix/env_flags.hpp"

#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <string>

namespace strix::exec::visit_cut {

// Run-time switches of the visit cut (row_epilogue_plan.hpp, second attachment rule), one resolver for every backend:
//   STRIX_VISIT_CUT=1         the row-local launches of a visit join their neighbours: on a planned program one
//                             launch per cut group that has a fused body, on the resident forward the sites below.
//                             Every fused body runs the separate leaves' inline functions in their launch order, so
//                             the stored bits are those of the split chain (class exact). Default 0: the incumbent
//                             launches. Only the exact "1" enables.
//   STRIX_PERSISTENT_VISIT=1  a visit's cut groups as phases of one kernel with a grid barrier between phases.
//                             CUDA only, default 0, and chosen only when the measured launch cost is above the
//                             measured barrier cost (STRIX_PERSISTENT_VISIT_LAUNCH_US / _BARRIER_US, microseconds
//                             from the device's own measurement; unset = not measured = never chosen).
inline constexpr const char* kSwitch = "STRIX_VISIT_CUT";
inline constexpr const char* kPersistentSwitch = "STRIX_PERSISTENT_VISIT";
inline constexpr const char* kLaunchCost = "STRIX_PERSISTENT_VISIT_LAUNCH_US";
inline constexpr const char* kBarrierCost = "STRIX_PERSISTENT_VISIT_BARRIER_US";
inline constexpr bool kDefault = false;

struct Resolved {
    bool on = false;
    bool from_env = false;
};

[[nodiscard]] inline Resolved resolve(const char* raw) {
    const bool set = ::strix::detail::env_flag_matches(raw, "1", EnvFlagMatch::exact) ||
                     ::strix::detail::env_flag_matches(raw, "0", EnvFlagMatch::exact);
    return {envcfg::parse_flag(raw, kDefault, EnvFlagMatch::exact), set};
}

// Sites of the resident forward the cut binds (a site keeps its split chain when its own admission fails).
enum class Site : std::uint8_t {
    read_norm,    // CUDA: bank readout + layer-input RMS of a pass-0 site, decode rows of any count
    conv_add,     // CUDA: lane post convolution + residual add of a decode cohort
    conv_window,  // tape store + post convolution + history commit (CUDA: + residual add) of a decode window
    attention_tail,  // CUDA: gate + output projection + round + conv_window of a decode window, the projection's launch
    moe_tail,        // grouped combine + conv_window of a decode window, the combine's launch
};

// Admission of one site: the switch, decode (a prefill chunk keeps its own fusions) and rows bound to the body.
[[nodiscard]] constexpr bool admitted(bool enabled, bool prefill, bool bound) noexcept {
    return enabled && !prefill && bound;
}

// A decode window whose rows one thread per channel convolves in order (the one-row decode, row after row).
inline constexpr unsigned kWindowMaxRows = 64U;
[[nodiscard]] constexpr bool window_rows(std::size_t rows) noexcept { return rows >= 2U && rows <= kWindowMaxRows; }
// A decode window whose rows one CTA of the rows tile holds (eight rows of sixteen outputs): the tail of a projection.
inline constexpr unsigned kTailMaxRows = 8U;
[[nodiscard]] constexpr bool tail_rows(std::size_t rows) noexcept { return rows >= 2U && rows <= kTailMaxRows; }

// Launches of the two tail segments of a decode window visit (rows >= 2, one sequence), counted on the code paths:
// the split chain (switch off), the conv_window site alone, and the tail sites (attention_tail on CUDA, moe_tail).
//   attention  gate, output projection, round, [tape copy], convolution, history commit, [residual add]
//   MoE        grouped combine, [tape copy], convolution, history commit, residual add
// `add`: the visit adds the residual (it does not start a residual block). `taped`: a staged verify window.
enum class TailLevel : std::uint8_t { split, window, tail };
[[nodiscard]] constexpr unsigned attention_tail_launches(TailLevel level, bool add, bool taped) noexcept {
    if (level == TailLevel::tail) return 1U;
    if (level == TailLevel::window) return 3U + 1U;
    return 3U + (taped ? 1U : 0U) + 2U + (add ? 1U : 0U);
}
[[nodiscard]] constexpr unsigned moe_tail_launches(TailLevel level, bool taped) noexcept {
    if (level == TailLevel::tail) return 1U;
    if (level == TailLevel::window) return 1U + 1U;
    return 1U + (taped ? 1U : 0U) + 2U + 1U;
}
// The persistent visit kernel (STRIX_PERSISTENT_VISIT, CUDA): the attention tail of a pass-0 add visit and the
// MoE-site readout + norm that follows it are two phases of one launch.
[[nodiscard]] constexpr unsigned persistent_segment_launches(bool persistent) noexcept { return persistent ? 1U : 2U; }

// Resolved once per process (eager execution and graph capture select the same schedule), with its receipt.
inline bool enabled() {
    static const bool on = [] {
        const char* raw = envcfg::lookup_unrecorded(kSwitch);
        const auto resolved = resolve(raw);
        envcfg::record(kSwitch, raw, resolved.on ? "1" : "0");
        std::fprintf(stderr, "strix-visit-cut/v1 state=%s source=%s sites=read_norm,conv_add,conv_window,attention_tail,moe_tail class=exact\n",
                     resolved.on ? "on" : "off", resolved.from_env ? "env" : "default");
        return resolved.on;
    }();
    return on;
}

struct PersistentCost {
    bool requested = false;
    double launch_us = 0.0;   // 0: not measured
    double barrier_us = 0.0;  // 0: not measured
};

[[nodiscard]] inline double parse_cost(const char* raw) noexcept {
    if (!raw || *raw == '\0') return 0.0;
    char* end = nullptr;
    const double value = std::strtod(raw, &end);
    return end != raw && *end == '\0' && value > 0.0 && value < 1.0e6 ? value : 0.0;
}

[[nodiscard]] inline PersistentCost resolve_persistent(const char* request, const char* launch, const char* barrier) {
    return {resolve(request).on, parse_cost(launch), parse_cost(barrier)};
}

// The measured choice: requested, both costs measured, and a launch dearer than a barrier.
[[nodiscard]] constexpr bool persistent_chosen(const PersistentCost& cost) noexcept {
    return cost.requested && cost.barrier_us > 0.0 && cost.launch_us > cost.barrier_us;
}

inline const PersistentCost& persistent() {
    static const PersistentCost cost = [] {
        const char* request = envcfg::lookup_unrecorded(kPersistentSwitch);
        const char* launch = envcfg::lookup_unrecorded(kLaunchCost);
        const char* barrier = envcfg::lookup_unrecorded(kBarrierCost);
        const auto resolved = resolve_persistent(request, launch, barrier);
        envcfg::record(kPersistentSwitch, request, resolved.requested ? "1" : "0");
        envcfg::record(kLaunchCost, launch, std::to_string(resolved.launch_us));
        envcfg::record(kBarrierCost, barrier, std::to_string(resolved.barrier_us));
        std::fprintf(stderr, "strix-persistent-visit/v1 requested=%d launch_us=%.3f barrier_us=%.3f chosen=%d\n",
                     resolved.requested ? 1 : 0, resolved.launch_us, resolved.barrier_us,
                     persistent_chosen(resolved) ? 1 : 0);
        return resolved;
    }();
    return cost;
}

}  // namespace strix::exec::visit_cut
