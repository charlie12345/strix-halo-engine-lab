#pragma once

#include "strix/env_flags.hpp"
#include "strix/qpf2k_defaults.hpp"

#include <cstdint>

namespace strix::qsa_cache_only {

// STRIX_QSA_CACHE_ONLY (default on; =0, the baseline, STRIX_QPF2K_DEFAULTS=0 or a GSQ model keep the full step): the known
// prefill runtime marks the last layer's indexed-attention step of a headless block that stops after it (STRIX_PREFILL_PIPE
// bit 64, no step observer), or the prefix rows of the final block's terminal-row QSA cone (STRIX_QSA_FINAL_CONE).
// Nothing reads those rows' attention outputs, so the QSA prefill launcher writes only the layer's persistent
// state: the required input projections (index_k, k, v), the k norm and rotation, and the raw index-key / KV append.
inline bool enabled() noexcept { return qpf2k::long_context_item_enabled("STRIX_QSA_CACHE_ONLY"); }

// QSA input projection matrix bitmask matching {index_q, index_k, q, k, v}.
inline constexpr unsigned kMatrixIndexQ = 1U << 0U;
inline constexpr unsigned kMatrixIndexK = 1U << 1U;
inline constexpr unsigned kMatrixQ = 1U << 2U;
inline constexpr unsigned kMatrixK = 1U << 3U;
inline constexpr unsigned kMatrixV = 1U << 4U;
inline constexpr unsigned kAllInputMatrices = kMatrixIndexQ | kMatrixIndexK | kMatrixQ | kMatrixK | kMatrixV;
// Persistent-state writes depend only on index_k, k and v; index_q and q are dead in cache_only mode.
inline constexpr unsigned kCacheOnlyRequiredInputs = kMatrixIndexK | kMatrixK | kMatrixV;
inline constexpr unsigned kCacheOnlySkippedInputs = kMatrixIndexQ | kMatrixQ;
static_assert((kCacheOnlyRequiredInputs | kCacheOnlySkippedInputs) == kAllInputMatrices &&
              (kCacheOnlyRequiredInputs & kCacheOnlySkippedInputs) == 0U);

// STRIX_QSA_CACHE_ONLY_SKIP_Q (default on with STRIX_QSA_CACHE_ONLY; =0 restores projecting Q and idxQ on cache-only steps).
inline bool skip_queries_enabled() noexcept {
    static const bool on = envcfg::flag("STRIX_QSA_CACHE_ONLY_SKIP_Q", true);
    return enabled() && on;
}

[[nodiscard]] constexpr unsigned input_skip_mask(bool cache_only, bool skip_queries) noexcept {
    return (cache_only && skip_queries) ? kCacheOnlySkippedInputs : 0U;
}

[[nodiscard]] inline unsigned active_input_skip_mask(bool cache_only) noexcept {
    return input_skip_mask(cache_only, skip_queries_enabled());
}

// STRIX_QSA_FINAL_CONE (default on with STRIX_QSA_CACHE_ONLY; =0 restores full-block attention on the final layer's QSA step):
// when the final-block cone (STRIX_PREFILL_FINAL_CONE) stops right after the terminal layer's indexed-attention step,
// rows [0, split_row) only need persistent KV/index writes (cache_only=true), while [split_row, rows) run full QSA
// reading the complete causal prefix written on the same stream. Bit-identical to running the full block.
inline bool terminal_cone_enabled() noexcept {
    return enabled() && qpf2k::long_context_item_enabled("STRIX_QSA_FINAL_CONE");
}

// Returns the row index at which to split the terminal-layer QSA step into [0, split) cache_only + [split, rows) full,
// or 0 if either half does not meet QSA prefill row admission (multiple of 8 rows and >= min_chunk_rows, default 16).
[[nodiscard]] constexpr std::uint32_t terminal_cone_split_row(std::uint32_t rows,
                                                              std::uint32_t cone_first,
                                                              std::uint32_t min_chunk_rows = 16U) noexcept {
    if (!cone_first || cone_first >= rows || (rows % 8U) != 0U || (cone_first % 8U) != 0U) return 0U;
    if (cone_first < min_chunk_rows || (rows - cone_first) < min_chunk_rows) return 0U;
    return cone_first;
}

// Set on the launching thread for the duration of the marked step's launch only.
inline thread_local bool active = false;

class Scope {
public:
    explicit Scope(bool on) noexcept : previous_(active) { active = on; }
    ~Scope() { active = previous_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
private:
    bool previous_;
};

}  // namespace strix::qsa_cache_only
