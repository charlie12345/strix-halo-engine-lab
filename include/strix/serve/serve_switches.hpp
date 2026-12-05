#pragma once

// Serve-level process switches that a named switch set (strix/profile/switch_set.hpp) may bind. A switch is listed here
// by the change that introduces it in the tree, so a set reports it as (bound) / (explicit) once it exists and as
// (absent) before. Engine lever tables list their own switches; this list holds the serve-core ones only.

#include "strix/env_flags.hpp"

#include <array>
#include <cstdlib>
#include <string>
#include <string_view>

namespace strix::serve {

// STRIX_SERVE_FIXED_DEPTH (strix/serve/fixed_kv_cohort.hpp FixedServeDepth) and STRIX_SERVE_WIDE_MIXED_GRAPHS
// (strix/serve/mixed_verify.hpp) are read from the process environment by the serve core. The MoE decode member of the
// wide set is an engine lever (STRIX_INK_MOE_BLOCK_SCALED_DECODE), not a serve switch.
// STRIX_MOE_EXPERT_GEMM (moe_core/expert_gemm_select.hpp) is the shared MoE core's body override, read the same way.
inline constexpr std::array<std::string_view, 3> kServeSwitches{
    "STRIX_SERVE_FIXED_DEPTH",
    "STRIX_SERVE_WIDE_MIXED_GRAPHS",
    "STRIX_MOE_EXPERT_GEMM",
};

[[nodiscard]] constexpr bool serve_switch_defined(std::string_view env) noexcept {
    for (const auto name : kServeSwitches)
        if (name == env) return true;
    return false;
}

// The serve switches are read by the serve core from the process environment (cached at first read), not from a
// profile lookup: a switch set that bound one into its lookup exports it here, once, before the first read. An
// explicit process value is never replaced; an exported value records as a default (envcfg::note_default_export).
// `lookup(name)` returns the bound value or nullptr. Returns the number of switches exported.
template <class LookupFn>
inline std::size_t export_serve_switches(const LookupFn& lookup) {
    std::size_t exported = 0;
    for (const auto name : kServeSwitches) {
        const std::string key(name);
        const char* value = lookup(key.c_str());
        if (value == nullptr || *value == '\0' || envcfg::lookup_unrecorded(key.c_str()) != nullptr) continue;
#if defined(_WIN32)
        const int rc = ::_putenv_s(key.c_str(), value);
#else
        const int rc = ::setenv(key.c_str(), value, 0);
#endif
        if (rc == 0) {
            envcfg::note_default_export(key.c_str(), value);
            ++exported;
        }
    }
    return exported;
}

}  // namespace strix::serve
