#pragma once

#include "strix/attn/hip_decode_wmma.hpp"

namespace strix::attn_core {

// Host metadata can bound the width per cache before enqueue. Replay
// descriptors can instead choose the panel count from the current window.
template <class ContinuesWindow>
inline attn::HipDecodeWmma hip_decode_wmma_window(attn::HipDecodeWmma wmma, unsigned count,
                                                  unsigned visible_keys, ContinuesWindow continues_window) {
    if (!wmma.enabled || count == 0U) return wmma;
    unsigned longest = 1U, rows = 1U;
    for (unsigned row = 1U; row < count; ++row) {
        rows = continues_window(row) ? rows + 1U : 1U;
        if (rows > longest) longest = rows;
    }
    return wmma.for_window(longest, visible_keys);
}

// End an eager launch at a window boundary when the preceding windows
// fit. A window larger than the workspace still makes forward progress.
template <class ContinuesWindow>
inline unsigned hip_decode_wmma_chunk(unsigned capacity, unsigned remaining, ContinuesWindow continues_window) {
    if (remaining <= capacity) return remaining;
    unsigned width = capacity;
    while (width != 0U && continues_window(width)) --width;
    return width != 0U ? width : capacity;
}

// Query columns are (position, head-in-KV-group). Only consecutive
// positions on the same cache can use the same K and V operands.
template <unsigned Group>
struct HipDecodeWmmaTile {
    static_assert(Group > 0U && Group <= attn::HipDecodeWmma::panel_queries);
    static constexpr unsigned panel_rows = attn::HipDecodeWmma::panel_queries / Group;
    static constexpr unsigned tile_rows = attn::HipDecodeWmma::query_pack / Group;

#if defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr bool uses_two_panels(unsigned rows) { return rows > panel_rows; }

    template <class ContinuesWindow>
#if defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr unsigned count(unsigned first, unsigned limit, ContinuesWindow continues_window) {
        if (first >= limit) return 0U;
        // Anchor at the window head so an earlier, independent lane cannot
        // split the window in the middle of a query tile.
        if (first != 0U && continues_window(first)) {
            if (first < tile_rows) return 0U;
            unsigned head = first - 1U;
            while (head != 0U && continues_window(head)) --head;
            if ((first - head) % tile_rows != 0U) return 0U;
        }
        unsigned rows = 1U;
        while (rows < tile_rows && rows < limit - first && continues_window(first + rows)) ++rows;
        return rows;
    }
};

} // namespace strix::attn_core
