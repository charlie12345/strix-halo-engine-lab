#pragma once

// Host-visible list of the wide HC geometries whose eager split-K projection (single row and known-window rows)
// the HIP launcher compiles (hip_hyper_mix_launcher.hip, HcSplitGeometries; it static_asserts this list). Option
// resolvers admit the split-K lever against it before any launcher exists.

#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

#include <cstdint>

namespace strix::hc_split {

struct Geometry {
    std::uint64_t hidden;
    std::uint64_t streams;
    std::uint64_t rank;
};

inline constexpr Geometry kGeometries[] = {
    {static_cast<std::uint64_t>(model_data::qwen3_8_flash_next::dims::hidden),
     static_cast<std::uint64_t>(model_data::qwen3_8_flash_next::hc::count),
     static_cast<std::uint64_t>(model_data::qwen3_8_flash_next::hc::lowrank)},
    {static_cast<std::uint64_t>(model_data::qwen4_35b_a3b::dims::hidden),
     static_cast<std::uint64_t>(model_data::qwen4_35b_a3b::hc::count),
     static_cast<std::uint64_t>(model_data::qwen4_35b_a3b::hc::lowrank)},
};

[[nodiscard]] constexpr bool admits(std::uint64_t hidden, std::uint64_t streams, std::uint64_t rank) noexcept {
    for (const auto& g : kGeometries)
        if (g.hidden == hidden && g.streams == streams && g.rank == rank) return true;
    return false;
}

} // namespace strix::hc_split
