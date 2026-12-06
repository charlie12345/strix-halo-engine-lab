#pragma once
// Index geometry (heads x key dim) of the shared selected-key score forms, read from the model spec
// (models/*.toml -> include/strix/model_data/*.hpp). Each form is compiled for one shape: its member list names
// the described models whose index uses that form, all members must agree, and admission and dispatch both ask
// the same member predicate. A model whose index shape is not a member stays refused.
// Host-only constants (no SDK include): host tests, CUDA and HIP translation units include it.
#include <cstddef>
#include <cstdint>

#include "strix/model/bind.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

namespace strix::attn_core::select_index {

struct Shape {
    unsigned heads, dim;
};

constexpr bool same(Shape a, Shape b) { return a.heads == b.heads && a.dim == b.dim; }

template <std::size_t N>
constexpr bool member(const Shape (&list)[N], unsigned heads, unsigned dim) {
    for (const auto& s : list)
        if (s.heads == heads && s.dim == dim) return true;
    return false;
}

template <std::size_t N>
constexpr bool uniform(const Shape (&list)[N]) {
    for (const auto& s : list)
        if (!same(s, list[0])) return false;
    return true;
}

// 1/sqrt(n) to binary32 from a double Newton iteration. Every use static_asserts the literal it replaces.
constexpr double sqrt_newton(double x) {
    double r = x > 1.0 ? x : 1.0;
    for (int i = 0; i < 64; ++i) r = 0.5 * (r + x / r);
    return r;
}
constexpr float inverse_sqrt(unsigned n) { return static_cast<float>(1.0 / sqrt_newton(static_cast<double>(n))); }

namespace detail {
constexpr unsigned u32(std::int64_t v) { return model::narrow<unsigned>(v); }
namespace qf = ::strix::model_data::qwen3_8_flash_next;
namespace q4 = ::strix::model_data::qwen4_35b_a3b;
namespace ds = ::strix::model_data::deepseek_v4_1_flash;
namespace glm = ::strix::model_data::glm_5_3_flash;
namespace mm = ::strix::model_data::minimax_m3_1_flash;
} // namespace detail

// ReLU forms (relu_tree, the tiled row/shuffle schedules, the interval screen): the Qwen exp QSA indexer
// (src/cuda/models/qwen/qwen_qsa.cu, one shape per build).
inline constexpr Shape relu_models[] = {
    {detail::u32(detail::qf::indexer::n_heads), detail::u32(detail::qf::indexer::head_dim)},
    {detail::u32(detail::q4::indexer::n_heads), detail::u32(detail::q4::indexer::head_dim)},
};

// Weighted forms (weighted_fp4 / bf16 / bf16x3 / fp8): the 32-head indexers. Catalogued launchers; no engine
// launches them on CUDA today.
inline constexpr Shape weighted_models[] = {
    {detail::u32(detail::ds::attention::index_n_heads), detail::u32(detail::ds::attention::index_head_dim)},
    {detail::u32(detail::glm::attention::select::heads), detail::u32(detail::glm::attention::select::head_dim)},
};

// Block-max forms (MiniMax MSA index, src/cuda/models/minimax): heads are a runtime value, the key dim is compiled.
inline constexpr Shape block_max_models[] = {
    {detail::u32(detail::mm::dims::index_heads), detail::u32(detail::mm::dims::index_q / detail::mm::dims::index_heads)},
};

static_assert(uniform(relu_models) && uniform(weighted_models) && uniform(block_max_models),
              "a score form is compiled for one index shape");
inline constexpr Shape relu = relu_models[0];
inline constexpr Shape weighted = weighted_models[0];

// Every score form reads keys of one compiled dim.
inline constexpr unsigned dim = relu.dim;
static_assert(weighted.dim == dim && block_max_models[0].dim == dim, "score forms share one compiled key dim");

// Pinned to the literals they replace, so existing members keep their machine code.
static_assert(relu.heads == 4 && relu.dim == 128 && weighted.heads == 32 && dim == 128);
static_assert(static_cast<float>(dim) == 128.0F, "operand of the ReLU 1/sqrt(dim) normalisation");

constexpr bool relu_member(unsigned heads, unsigned d) { return member(relu_models, heads, d); }
constexpr bool weighted_member(unsigned heads, unsigned d) { return member(weighted_models, heads, d); }

} // namespace strix::attn_core::select_index
