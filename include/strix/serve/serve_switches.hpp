#pragma once

// Serve-level process switches that a named switch set (strix/profile/switch_set.hpp) may bind. A switch is listed here
// by the change that introduces it in the tree, so a set reports it as (bound) / (explicit) once it exists and as
// (absent) before. Engine lever tables list their own switches; this list holds the serve-core ones only.

#include <array>
#include <string_view>

namespace strix::serve {

// Empty until the fixed served depth (STRIX_SERVE_FIXED_DEPTH), wide mixed graphs (STRIX_SERVE_WIDE_MIXED_GRAPHS) and
// W4A4 MoE decode (STRIX_INK_MOE_W4A4_DECODE) switches are in the tree; each adds its name in its own change.
inline constexpr std::array<std::string_view, 0> kServeSwitches{};

[[nodiscard]] constexpr bool serve_switch_defined(std::string_view env) noexcept {
    for (const auto name : kServeSwitches)
        if (name == env) return true;
    return false;
}

}  // namespace strix::serve
