#pragma once

#include "attn_core/masks.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strix::spec::dflash {

// Launch geometry of the BF16 resident policy shared by CUDA and HIP.
class ResidentPlan {
public:
    static constexpr unsigned head_dim = 128U;
    static constexpr unsigned group = 4U;
    static constexpr unsigned max_context_chunk = 256U;

    ResidentPlan(const Config& c, unsigned head_vocab, unsigned dense_rows, unsigned candidate_limit,
                 bool query_window)
        : block(c.block), window(c.window), row_window(query_window || c.window == 1U) {
        constexpr auto max = std::numeric_limits<unsigned>::max();
        context_chunk = std::min(max_context_chunk, dense_rows);
        if (block < 2U || block > dense_rows || window == 0U || window > max - block ||
            c.head_dim != head_dim || c.kv_heads == 0U || c.heads % group != 0U || c.heads / group != c.kv_heads ||
            c.heads > max / head_dim || c.heads > max / std::max(block, context_chunk) || c.embed_scale != 1.0F)
            throw std::invalid_argument("DFlash device drafter: unsupported block, window or head geometry");
        if (!c.hidden || !c.intermediate || !c.layers || c.target_layers.empty() ||
            c.target_layers.size() > max / c.hidden / context_chunk ||
            (c.conv_taps && (!c.conv_group || c.hidden % c.conv_group)))
            throw std::invalid_argument("DFlash device drafter: unsupported tap or convolution geometry");
        const std::uint64_t groups = c.conv_groups();
        if (groups != 0U && c.conv_taps > max / 2U / groups)
            throw std::invalid_argument("DFlash device drafter: convolution projection is too wide");
        if (!head_vocab || head_vocab > c.vocab || (c.selector_rank &&
            (!c.selector_top_k || c.selector_top_k > head_vocab || c.selector_top_k > candidate_limit)))
            throw std::invalid_argument("DFlash device drafter: unsupported candidate vocabulary or top-k");

        query_width = c.heads * head_dim;
        kv_width = c.kv_heads * head_dim;
        delta_width = static_cast<unsigned>(2U * groups * c.conv_taps);
        top_k = c.selector_rank ? c.selector_top_k : 1U;
    }

    [[nodiscard]] unsigned max_drafts() const { return block - 1U; }
    [[nodiscard]] unsigned ring_slots() const { return window + block; }
    // The anchored attention API counts preceding keys, while the row window
    // includes the query position. Window 1 must use the row-window API.
    [[nodiscard]] unsigned attention_window() const { return row_window ? window : window - 1U; }

    [[nodiscard]] attn_core::mask::Range context_append(unsigned projected, unsigned end) const {
        if (projected > end || end > std::numeric_limits<unsigned>::max() - block)
            throw std::invalid_argument("invalid committed DFlash context frontier");
        const auto live = attn_core::mask::block_row_range(end, block, 0U, window);
        return {std::max(projected, live.begin), end};
    }

    const unsigned block, window;
    const bool row_window;
    unsigned query_width, kv_width, delta_width, top_k, context_chunk;
};

}  // namespace strix::spec::dflash
