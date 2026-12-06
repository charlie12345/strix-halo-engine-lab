#pragma once
// Compiled head-shape members of the shared attention specialisations whose kernel bodies (register tiles, lane
// layouts, measured schedules) are written for one head shape. Each member list is the head shape of the models that
// take that path today, read from their generated descriptors (models/*.toml -> include/strix/model_data/*.hpp). The
// admission gate and the dispatch of a path both ask the same set (contains / contains_dim), so they cannot disagree.
// A model whose shape is in a list takes the compiled body; any other shape is refused by the set and keeps its
// generic path. Adding a member is a kernel decision: the body's own static checks name the geometry it needs.
// Host and device; no SDK include.
#include "strix/model/bind.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/model_data/nemotron_3_5_bolt_e4b.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_HEAD_MEMBERS_HD __host__ __device__
#else
#define STRIX_HEAD_MEMBERS_HD
#endif

namespace strix::attn_core::head_members {

// D = head dimension, G = query heads per KV head.
struct HeadShape {
    unsigned dim = 0U;
    unsigned group = 0U;
};

template <HeadShape... Members>
struct ShapeSet {
    static_assert(sizeof...(Members) > 0U, "a compiled path has at least one member");
    STRIX_HEAD_MEMBERS_HD static constexpr bool contains(unsigned dim, unsigned group) {
        return ((dim == Members.dim && group == Members.group) || ...);
    }
    STRIX_HEAD_MEMBERS_HD static constexpr bool contains_dim(unsigned dim) { return ((dim == Members.dim) || ...); }
    // Every member satisfies a body's geometry check.
    template <class Check>
    static constexpr bool all(Check check) { return (check(Members) && ...); }
};

namespace detail {
constexpr unsigned count(std::int64_t value) { return model::narrow<unsigned>(value); }
constexpr unsigned ratio(std::int64_t heads, std::int64_t kv_heads) {
    const unsigned q = count(heads), kv = count(kv_heads);
    if (kv == 0U || q % kv != 0U) model::detail::model_constant_does_not_fit_its_type();
    return q / kv;
}
} // namespace detail

// Inkling 2 Mini prepared GQA attention (every layer).
inline constexpr HeadShape kInkling2Mini{detail::count(model_data::inkling2_mini::dims::head_dim),
                                         detail::ratio(model_data::inkling2_mini::dims::heads,
                                                       model_data::inkling2_mini::dims::kv_heads)};
// Nemotron 3.5 Bolt E4B global attention layers (the Gemma 4 engine's split-K decode).
inline constexpr HeadShape kNemotronBoltGlobal{detail::count(model_data::nemotron_3_5_bolt_e4b::dims::global_head_dim),
                                               detail::count(model_data::nemotron_3_5_bolt_e4b::attention::group)};
// Qwen3.8 Flash Next QSA attention.
inline constexpr HeadShape kQwenFlashNextQsa{detail::count(model_data::qwen3_8_flash_next::dims::head_dim),
                                             detail::ratio(model_data::qwen3_8_flash_next::dims::n_heads,
                                                           model_data::qwen3_8_flash_next::dims::n_kv_heads)};

// dense_flash_prefill.hpp DenseSingleQuerySplit: single-query accumulator of the linear BF16 decode (D and G).
using SingleQueryAccumulator = ShapeSet<kInkling2Mini>;
// hip_decode_wmma.hpp wmma_supported: BQ16/BQ32 WMMA decode of prepared rows (D).
using HipDecodeWmma = ShapeSet<kInkling2Mini>;
// paged_kv_policy.hpp hip_packed_store: per-head packed HIP store of the paged prepared KV, its fused glue and the
// fused-written attention admission (D).
using HipPackedKvStore = ShapeSet<kInkling2Mini>;
// grouped_split_decode.hpp split_kernel: grouped split-K decode body (D and G).
using GroupedSplitDecode = ShapeSet<kNemotronBoltGlobal>;
// indexed_key_walk.hpp long_key_walk: long-context indexed key walk with lookahead (D).
using LongKeyWalk = ShapeSet<kQwenFlashNextQsa>;

} // namespace strix::attn_core::head_members

#undef STRIX_HEAD_MEMBERS_HD
