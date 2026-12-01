#pragma once

#include "strix/attn/kv_grouped_rows.hpp"

#include <cstdint>

namespace strix::attn_core {

// Bound the search for a window head without a host read or a device scan.
// A window may be cut at a segment boundary. Its lanes keep their original
// positions and every lane belongs to exactly one tile.
struct DecodeLaneTile {
    static constexpr unsigned rows = 4U;

    template <unsigned SegmentRows = rows, class ContinuesWindow>
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr unsigned count(unsigned first, unsigned limit, ContinuesWindow continues_window) {
        static_assert(SegmentRows > 0U);
        if (first >= limit) return 0U;
        const unsigned in_segment = first % SegmentRows;
        if (in_segment != 0U && continues_window(first)) return 0U;
        unsigned count = 1U;
        while (count < SegmentRows - in_segment && count < limit - first && continues_window(first + count)) ++count;
        return count;
    }
};

// All shards start at whole-page boundaries in logical position space.
// A row's shard boundaries depend on the cache geometry and its own absolute
// position. The other rows in the tile only affect which CTAs have work.
struct DecodeLaneKeySplit {
    static constexpr unsigned max_splits = 8U;
    static constexpr unsigned min_keys_per_split = 512U;
    static constexpr unsigned page_rows = attn::kv_grouped_rows::page_rows;
    unsigned keys_per_split;

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr DecodeLaneKeySplit for_capacity(unsigned slots, unsigned window) {
        const unsigned cap = window != 0U && window < slots ? window : slots;
        // Leave one shard for an unaligned first position (or a tile containing
        // up to three later positions of the same sequence in a sliding window).
        const auto keys = (std::uint64_t{cap} + DecodeLaneTile::rows + max_splits - 3U) / (max_splits - 1U);
        const auto rounded = static_cast<unsigned>((keys + page_rows - 1U) / page_rows * page_rows);
        return {rounded < min_keys_per_split ? min_keys_per_split : rounded};
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr unsigned shard(unsigned position) const { return position / keys_per_split; }
};

inline constexpr char kPackedPagedSplitEnv[] = "STRIX_SERVE_PACKED_PAGED_ATTN_SPLIT";

} // namespace strix::attn_core
