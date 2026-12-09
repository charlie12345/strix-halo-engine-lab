#pragma once

#include "hc_geometry.hpp"

#include <cstdint>
#include <span>

namespace strix::core::hc {

// Residency-bound prefill HC weight cache entry: keyed by the immutable model
// tensor's device address AND allocation generation so freed/reused addresses
// (e.g. unit-test buffers or reloaded models) can never falsely hit.
struct WeightBankEntry {
    std::uintptr_t source = 0;
    std::uint64_t generation = 0;
    const void* cached = nullptr;
};

[[nodiscard]] constexpr std::uint64_t align_slab_bytes(std::uint64_t bytes, std::uint64_t alignment = 256U) noexcept {
    return alignment ? (bytes + alignment - 1U) / alignment * alignment : bytes;
}

template <class Geometry>
struct PrefillWeightPackLayout {
    static constexpr std::uint64_t down_raw_bytes =
        std::uint64_t{Geometry::rank} * Geometry::stages * 34U;
    static constexpr std::uint64_t down_pack_bytes = Geometry::down_pack_halves * 2U;
    static constexpr std::uint64_t down_slot_bytes = align_slab_bytes(down_pack_bytes, 256U);
    static constexpr std::uint64_t up_raw_bytes =
        std::uint64_t{Geometry::streams} * Geometry::hidden * Geometry::rank_blocks * 34U;
    static constexpr std::uint64_t up_slot_bytes = align_slab_bytes(up_raw_bytes, 256U);

    static constexpr std::uint64_t slab_bytes(std::uint64_t down_count, std::uint64_t up_count) noexcept {
        return down_count * down_slot_bytes + up_count * up_slot_bytes;
    }
};

[[nodiscard]] inline const void* find_weight_entry(std::span<const WeightBankEntry> entries,
                                                   std::uintptr_t source,
                                                   std::uint64_t generation) noexcept {
    if (!source || !generation) return nullptr;
    for (const auto& entry : entries)
        if (entry.source == source && entry.generation == generation) return entry.cached;
    return nullptr;
}

// Default cap: 1 GiB (covers Qwen4 ~494 MiB and Qwen3.8 ~929 MiB cleanly).
inline constexpr std::uint64_t kDefaultWeightCacheCapBytes = 1024ULL * 1024ULL * 1024ULL;

[[nodiscard]] constexpr bool weight_cache_fits(std::uint64_t bytes,
                                               std::uint64_t cap_bytes = kDefaultWeightCacheCapBytes) noexcept {
    return bytes > 0U && bytes <= cap_bytes;
}

}  // namespace strix::core::hc
