#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SELECTED_SPLIT_HD __host__ __device__
#else
#define STRIX_SELECTED_SPLIT_HD
#endif

namespace strix::attn_core::eager_selected {

struct SplitK {
    static constexpr unsigned lanes = 32U;
    static constexpr unsigned threads = 256U;
    static constexpr unsigned slots_per_wave = 4U;
    static constexpr unsigned tile = threads / lanes * slots_per_wave;
    static constexpr unsigned max_splits = 8U;

    static constexpr unsigned count(unsigned selected) {
        const auto tiles = selected / tile + (selected % tile != 0U);
        return tiles < max_splits ? tiles : max_splits;
    }

    static constexpr bool fits(unsigned selected, unsigned capacity, unsigned dim) {
        return selected != 0U && selected <= capacity && dim != 0U && dim <= threads && dim % lanes == 0U &&
            count(selected) * dim <= capacity;
    }

    // Balance consecutive ranges, with at least one selected slot in each launched split.
    STRIX_SELECTED_SPLIT_HD static constexpr unsigned boundary(unsigned selected, unsigned splits, unsigned split) {
        const auto extra = selected % splits;
        return split * (selected / splits) + (split < extra ? split : extra);
    }
};

STRIX_SELECTED_SPLIT_HD inline float split_weight(float local_max, float merged_max) {
    return local_max == -HUGE_VALF ? 0.0F : ::expf(local_max - merged_max);
}

STRIX_SELECTED_SPLIT_HD inline float split_rescale(float old_sum, float old_max, float new_max) {
    return old_sum == 0.0F ? 0.0F : split_weight(old_max, new_max);
}

STRIX_SELECTED_SPLIT_HD inline float split_add(float weight, float value, float sum) {
    return ::fmaf(weight, value, sum);
}

// A graph's live count is device-owned, but it can never exceed its context or score arena.
constexpr unsigned graph_score_slots(unsigned context, unsigned capacity) {
    return context < capacity ? context : capacity;
}
constexpr std::uint64_t live_score_blocks(unsigned heads, unsigned selected) {
    return static_cast<std::uint64_t>(heads) * selected;
}

}  // namespace strix::attn_core::eager_selected

#undef STRIX_SELECTED_SPLIT_HD
