#pragma once

#include "masks.hpp"
#include "strix/attention_split_plan.hpp"

#include <algorithm>
#include <cstddef>

namespace strix::attn_core::dense {

inline constexpr unsigned kKeySplitMaxRows = 16U;
inline constexpr unsigned kKeySplitTargetKeys = 128U;
inline constexpr unsigned kKeySplitMaxChunks = 16U;

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::size_t workspace_floats(unsigned rows, unsigned heads, unsigned dim, unsigned splits) {
    return splits > 1U ? std::size_t(splits) * rows * heads * (dim + 2U) : 0U;
}

constexpr std::size_t key_split_workspace_floats(unsigned max_rows, unsigned heads, unsigned dim) {
    return workspace_floats(std::min(max_rows, kKeySplitMaxRows), heads, dim, kKeySplitMaxChunks);
}

// For valid consecutive query positions, use the visible union across the rows.
// Dense flash distributes its 16-key tiles of that union across these chunks.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline unsigned small_row_key_splits(unsigned first_position, unsigned rows, unsigned window,
                                     unsigned fixed_chunk = 0U) {
    if (rows == 0U || rows > kKeySplitMaxRows) return 1U;
    // Fixed identity: the chunk count of the call's union under the configured chunk (fixed_split_interval).
    if (fixed_chunk != 0U)
        return attn_split::fixed_split_interval(mask::window_lo(first_position, window), first_position + rows - 1U,
                                                fixed_chunk).splits;
    const unsigned keys = first_position - mask::window_lo(first_position, window) + rows;
    const unsigned splits = 1U + (keys - 1U) / kKeySplitTargetKeys;
    return splits < kKeySplitMaxChunks ? splits : kKeySplitMaxChunks;
}

// Noncausal rows share their block suffix. The union begins at row
// zero's window edge, so a long absolute prefix adds no split work.
inline constexpr attn_split::SplitShape kBlockKeySplitShape{kKeySplitTargetKeys, kKeySplitMaxChunks, true};

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr auto block_key_split_plan(unsigned anchor, unsigned rows, unsigned window, bool row_window,
                                    unsigned fixed_chunk = 0U) {
    // Fixed identity: absolute chunks of the configured size for every height and window 0 too (no block share form);
    // the union only names the first chunk, so each row reads the chunks it reads alone.
    if (fixed_chunk != 0U && rows != 0U && rows <= kKeySplitMaxRows && rows <= ~0U - anchor)
        return attn_split::fixed_split_interval(mask::window_lo(anchor, window), anchor + rows - 1U, fixed_chunk);
    if (rows == 0U || rows > kKeySplitMaxRows || window == 0U || rows > ~0U - anchor)
        return attn_split::DecodeSplitPlan{};
    const auto keys = row_window ? mask::block_row_range(anchor, rows, 0U, window)
                                 : mask::block_range(anchor, rows, window);
    return attn_split::decode_split_interval(keys.begin, keys.end - 1U, kBlockKeySplitShape);
}

// The fixed identity's attention chunk (keys; 0 = incumbent partitions). Configuration only: the serve device sets it
// once at startup from its context capacity when the fixed identity is on (receipt attention_partition=fixed), the host
// launchers stamp it into the prepared arguments, and every plan above reads it from there.
inline unsigned& fixed_identity_chunk_keys_slot() noexcept {
    static unsigned keys = 0U;
    return keys;
}
inline unsigned fixed_identity_chunk_keys() noexcept { return fixed_identity_chunk_keys_slot(); }
// Grid depth that covers every row of a call whose rows see at most `bound` keys (window or cache slots): the fixed
// plan touches at most ceil(bound / chunk) + 1 chunks; 0 chunk = the incumbent single-row rule of the last slot.
inline unsigned fixed_aware_capacity(unsigned bound, unsigned window, unsigned fixed_chunk) noexcept {
    if (fixed_chunk == 0U) return bound == 0U ? 1U : small_row_key_splits(bound - 1U, 1U, window);
    const unsigned chunks = (bound + fixed_chunk - 1U) / fixed_chunk + 1U;
    return std::min(kKeySplitMaxChunks, std::max(2U, chunks));
}
inline unsigned configure_fixed_identity_partition(unsigned max_context) noexcept {
    // Two rows of chunks beyond the context cover a verify block's tail (kKeySplitMaxRows).
    const unsigned keys = attn_split::fixed_chunk_keys(max_context + kKeySplitMaxRows, kKeySplitMaxChunks,
                                                       kKeySplitTargetKeys);
    fixed_identity_chunk_keys_slot() = keys;
    return keys;
}

constexpr unsigned block_key_split_capacity(unsigned rows, unsigned window) {
    if (rows == 0U || rows > kKeySplitMaxRows || window == 0U || rows > ~0U - window) return 0U;
    return attn_split::decode_split_capacity(window + rows, window + rows, kBlockKeySplitShape);
}

// Segment records are laid out in ascending key order: [max, sum, PV...]
// for every query. This numerical route is distinct from unsplit flash.
struct BlockSplitRecords {
    const float* first;
    std::size_t pitch;
    unsigned splits;

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    const float* segment(unsigned index) const { return first + index * pitch; }
};

template <class Math, bool WithSink = false>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
float merge_block_split_component(BlockSplitRecords records, unsigned component,
                                  float sink_score = mask::excluded_score) {
    float max_score = WithSink ? sink_score : mask::excluded_score;
    for (unsigned i = 0; i < records.splits; ++i) {
        const float* record = records.segment(i);
        if (record[1] != 0.0F && record[0] > max_score) max_score = record[0];
    }
    float numerator = 0.0F, denominator = 0.0F;
    if constexpr (WithSink) {
        if (sink_score != mask::excluded_score) denominator = Math::exp2(sink_score - max_score);
    }
    for (unsigned i = 0; i < records.splits; ++i) {
        const float* record = records.segment(i);
        if (record[1] == 0.0F) continue;
        const float weight = Math::exp2(record[0] - max_score);
        denominator = Math::fma(weight, record[1], denominator);
        numerator = Math::fma(weight, record[2U + component], numerator);
    }
    return numerator / denominator;
}

}  // namespace strix::attn_core::dense
