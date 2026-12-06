#pragma once
// Attention head shapes of the described models (models/*.toml -> include/strix/model_data/<model>.hpp, bound with
// strix::model::narrow) and the compiled head-dimension members of the shared CUDA attention paths derived from them.
// Each path lists the model rows that select it today; its compiled head width (a template argument or kernel constant)
// is read from those rows, so the existing models keep their values and their machine code. One membership predicate
// per path is used by both its plan / admission and its dispatch. Group limits below are kernel capacities (register
// tiles / bucket widths of a compiled body), not model values; every user row is checked against them here.
// Host and device safe: constexpr only, no CUDA or HIP include.
#include <cstddef>
#include <cstdint>

#include "strix/model/bind.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"

namespace strix::attn::head_shapes {

struct HeadShape {
    std::uint32_t head_dim, heads, kv_heads;
    [[nodiscard]] constexpr std::uint32_t group() const { return kv_heads == 0U ? 0U : heads / kv_heads; }
};

namespace detail {
inline void user_rows_disagree() {}  // not constexpr on purpose: reaching it in a constant initialiser is a build error
constexpr std::uint32_t u32(std::int64_t v) { return ::strix::model::narrow<std::uint32_t>(v); }
template <std::size_t N> constexpr std::uint32_t common_head_dim(const HeadShape (&rows)[N]) {
    for (const auto& r : rows)
        if (r.head_dim != rows[0].head_dim) user_rows_disagree();
    return rows[0].head_dim;
}
template <std::size_t N> constexpr std::uint32_t common_group(const HeadShape (&rows)[N]) {
    for (const auto& r : rows)
        if (r.group() != rows[0].group() || r.heads % r.kv_heads != 0U) user_rows_disagree();
    return rows[0].group();
}
template <std::size_t N> constexpr bool groups_within(const HeadShape (&rows)[N], std::uint32_t capacity) {
    for (const auto& r : rows)
        if (r.kv_heads == 0U || r.heads % r.kv_heads != 0U || r.group() > capacity) return false;
    return true;
}
template <std::size_t N> constexpr bool contains(const std::uint32_t (&set)[N], std::uint32_t v) {
    for (const auto m : set)
        if (m == v) return true;
    return false;
}
template <std::size_t N> constexpr bool distinct(const std::uint32_t (&set)[N]) {
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = i + 1U; j < N; ++j)
            if (set[i] == set[j]) return false;
    return true;
}
}  // namespace detail

// One row per described model attention shape (full-attention layers where the model mixes layer kinds).
namespace rows {
namespace q27 = ::strix::model_data::qwen3_8_27b::attention::full;
namespace ink = ::strix::model_data::inkling2_mini::dims;
namespace mm = ::strix::model_data::minimax_m3_1_flash::dims;
namespace ds = ::strix::model_data::deepseek_v4_1_flash::dims;
inline constexpr HeadShape qwen3_8_27b_full{detail::u32(q27::head_dim), detail::u32(q27::heads), detail::u32(q27::kv_heads)};
inline constexpr HeadShape inkling2_mini{detail::u32(ink::head_dim), detail::u32(ink::heads), detail::u32(ink::kv_heads)};
inline constexpr HeadShape minimax_m3_1_flash{detail::u32(mm::head_dim), detail::u32(mm::n_heads), detail::u32(mm::n_kv_heads)};
inline constexpr HeadShape deepseek_v4_1_flash{detail::u32(ds::head_dim), detail::u32(ds::n_heads), detail::u32(ds::n_kv_heads)};
}  // namespace rows

// Native path: short-row production decode and native split (src/cuda/core/attn_production.cu, attn_decode.cu), FP8
// shadow decode (strix/attn/fp8_plan.hpp, attn_flash8.cu) and the plain prompt flash. User today: the qwen35 CUDA
// engine (src/qwen35/cuda, also lowered by src/exec/catalog_cuda_step_rows.cu) on Qwen3.8-27B full-attention layers.
inline constexpr HeadShape kNativeUsers[] = {rows::qwen3_8_27b_full};
inline constexpr std::uint32_t kNativeHeadDim = detail::common_head_dim(kNativeUsers);
// Widest GQA group of the native short-row body: compiled group-width buckets 4/6/8 (attn_group_width).
inline constexpr std::uint32_t kNativeGroupCapacity = 8U;
static_assert(detail::groups_within(kNativeUsers, kNativeGroupCapacity), "a native-path user exceeds the compiled group");

[[nodiscard]] constexpr bool native_admits(std::uint32_t head_dim, std::uint32_t heads, std::uint32_t kv_heads) {
    return head_dim == kNativeHeadDim && kv_heads != 0U && heads % kv_heads == 0U &&
           heads / kv_heads <= kNativeGroupCapacity;
}

// Prepared BF16 flash (attn_flash.cu prepared / projected / lane forms, attn_flash_decode_split.cu, the prepared KV
// writer prepared_kv_write.hpp, the online BF16 branch of attn_decode.cu). User today: the Inkling2 Mini CUDA program
// (src/inkling2). Writer, reader and split workspace share this one width.
inline constexpr HeadShape kPreparedUsers[] = {rows::inkling2_mini};
inline constexpr std::uint32_t kPreparedHeadDim = detail::common_head_dim(kPreparedUsers);
// The packed-query lane step packs exactly one GQA group per kv head.
inline constexpr std::uint32_t kPackedQueryGroup = detail::common_group(kPreparedUsers);
inline constexpr std::uint32_t kPreparedGroupCapacity = 8U;       // prepared flash body
inline constexpr std::uint32_t kPreparedSplitGroupCapacity = 4U;  // decode key split body (per-thread G arrays)
static_assert(detail::groups_within(kPreparedUsers, kPreparedSplitGroupCapacity) &&
              kPreparedSplitGroupCapacity <= kPreparedGroupCapacity, "a prepared-path user exceeds the compiled group");

// Experimental FP16-cache decode flash (attention_decode_prepared_f16x2): no production route today (fixture
// tests/cuda_core/f16_residual_decode_tests.cu). Its pre-existing members are the head widths of these rows.
inline constexpr std::uint32_t kF16x2HeadDims[] = {rows::minimax_m3_1_flash.head_dim, rows::qwen3_8_27b_full.head_dim,
                                                   rows::deepseek_v4_1_flash.head_dim};
inline constexpr std::uint32_t kF16x2GroupCapacity = 16U;
static_assert(detail::distinct(kF16x2HeadDims));
static_assert(rows::minimax_m3_1_flash.group() <= kF16x2GroupCapacity);

[[nodiscard]] constexpr bool f16x2_admits_head_dim(std::uint32_t head_dim) {
    return detail::contains(kF16x2HeadDims, head_dim);
}

// Packed 4-bit KV readers (attn_flash8.cu packed_kv, lowprec/kv_q_read.cuh). The native member serves the qwen35
// engine's NVFP4 shadow; the prepared-width member (Inkling2 / MiniMax width) is a pre-existing instance.
inline constexpr std::uint32_t kPackedReaderHeadDims[] = {kPreparedHeadDim, kNativeHeadDim};
static_assert(detail::distinct(kPackedReaderHeadDims));

[[nodiscard]] constexpr bool packed_reader_admits_head_dim(std::uint32_t head_dim) {
    return detail::contains(kPackedReaderHeadDims, head_dim);
}

// Generic decode plan (attn_core/decode_plan.hpp) and its launch<Dim> dispatch (attn_decode.cu): register-tiled head
// widths. The described-model members are the prepared, native and widest (DeepSeek) widths; 64, 96 and 192 are
// pre-existing library members with no described model. Any other width takes the runtime-dimension walk (class 0).
inline constexpr std::uint32_t kDecodeDimClasses[] = {64U, 96U, kPreparedHeadDim, 192U, kNativeHeadDim,
                                                      rows::deepseek_v4_1_flash.head_dim};
static_assert(detail::distinct(kDecodeDimClasses));

[[nodiscard]] constexpr std::uint32_t decode_dim_class(std::uint32_t head_dim) {
    return detail::contains(kDecodeDimClasses, head_dim) ? head_dim : 0U;
}

}  // namespace strix::attn::head_shapes
