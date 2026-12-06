#pragma once
// Host-only choice of G, the query heads per wave (score) or per block (value/gate output) of the KV-head-grouped
// selected-attention kernels. Usable from plain C++ without HIP headers. Per (row, head, slot) the grouped kernels
// compute the products, pairings and chains of the per-head kernels, so G changes speed only, never the result.
#include <initializer_list>

namespace strix::attn_core {

// Group sizes the device kernels are instantiated for.
constexpr bool kv_head_group_admitted(int g) {
    return g == 2 || g == 3 || g == 4 || g == 6 || g == 8 || g == 12;
}

inline constexpr int kDefaultKvHeadGroup = 12;
// Unset and unsupported switch values preserve the 12-head choice. The launcher's divisibility check can decline it.
// Explicit 0 selects per-head kernels; explicit -1 selects the largest admitted divisor of the query heads per KV head.
constexpr unsigned kv_head_group(int requested, unsigned per_kv) {
    if (requested == 0 || kv_head_group_admitted(requested)) return static_cast<unsigned>(requested);
    if (requested != -1) return kDefaultKvHeadGroup;
    for (const unsigned g : {12U, 8U, 6U, 4U, 3U, 2U})
        if (per_kv != 0U && per_kv % g == 0U) return g;
    return 0U;
}

} // namespace strix::attn_core
