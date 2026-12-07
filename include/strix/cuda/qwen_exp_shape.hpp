#pragma once
// Geometry of the CUDA Qwen exp engine (src/cuda/models/qwen), read from the model spec: the generated model_data
// headers (models/*.toml -> strix-model-gen). The engine is the same source for every described Qwen exp model; its
// translation units are compiled once per shape, selected by STRIX_QWEN_EXP_SHAPE (cmake/QwenCuda.cmake
// strix_qwen_cuda_shape): 0 = Qwen3.8 Flash Next (the default build: every constant keeps its value, so its machine
// code is unchanged), 1 = Qwen4-35B-A3B. One build holds one shape; its binaries carry the shape suffix
// (shape_suffix) and refuse a GGUF of another shape at load (qwen_prefill_driver.cu read_model_geometry).
// Host-only (no CUDA include): the host tests check both shapes against the generated headers.
#include <cstdint>
#include <string_view>

#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

#ifndef STRIX_QWEN_EXP_SHAPE
#define STRIX_QWEN_EXP_SHAPE 0
#endif

namespace strix::cuda::qwen_exp {

struct ModelGeometry {
    std::string_view name;           // model spec name
    std::string_view architecture;   // GGUF general.architecture
    std::string_view shape_suffix;   // binary suffix of this shape's build ("" = the default build)
    std::uint32_t hidden;            // residual width (= PLE embed dim)
    std::uint32_t layers;            // target blocks (the MTP block is blk.<layers>)
    std::uint32_t full_interval;     // every full_interval-th block is QSA, the others GDN
    std::uint32_t qsa_heads, qsa_kv_heads, qsa_head_dim;
    std::uint32_t gdn_key_heads, gdn_value_heads, gdn_head_dim, conv_kernel;
    std::uint32_t hc_streams, hc_rank;
    std::uint32_t experts, top_k, ffn, shared_ffn;
    std::uint32_t index_heads, index_head_dim, index_budget, compress_ratio;
    std::uint32_t ple_heads;         // gathered PLE heads (n-gram orders x heads per n-gram)
    std::uint64_t ple_history_hash_base, ple_history_hash_divisor, ple_history_hash_seed;
    std::uint32_t vocab;

    [[nodiscard]] constexpr std::uint32_t expanded() const { return hidden * hc_streams; }
    [[nodiscard]] constexpr std::uint32_t gdn_key_width() const { return gdn_key_heads * gdn_head_dim; }
    [[nodiscard]] constexpr std::uint32_t gdn_value_width() const { return gdn_value_heads * gdn_head_dim; }
    [[nodiscard]] constexpr std::uint32_t gdn_conv_channels() const { return 2U * gdn_key_width() + gdn_value_width(); }
    [[nodiscard]] constexpr std::uint32_t gdn_ratio() const { return gdn_value_heads / gdn_key_heads; }
    [[nodiscard]] constexpr bool is_qsa(std::uint32_t layer) const { return (layer + 1U) % full_interval == 0; }
    [[nodiscard]] constexpr std::uint32_t gdn_ordinal(std::uint32_t layer) const { return layer - (layer + 1U) / full_interval; }
    [[nodiscard]] constexpr std::uint32_t qsa_ordinal(std::uint32_t layer) const { return layer / full_interval; }
    [[nodiscard]] constexpr std::uint32_t qsa_layers() const { return layers / full_interval; }
    [[nodiscard]] constexpr std::uint32_t gdn_layers() const { return layers - qsa_layers(); }
    [[nodiscard]] constexpr std::uint32_t qsa_group() const { return qsa_heads / qsa_kv_heads; }
    [[nodiscard]] constexpr std::uint32_t ple_head_dim() const { return hidden / ple_heads; }
    [[nodiscard]] constexpr std::uint32_t index_top_k() const { return index_budget / compress_ratio; }
};

using Shape = ModelGeometry;

namespace detail {
template <class T> constexpr std::uint32_t u32(T v) { return static_cast<std::uint32_t>(v); }
}  // namespace detail

// One row per described model; every value comes from that model's generated header.
#define STRIX_QWEN_EXP_SHAPE_ROW(NS, SUFFIX)                                                                          \
    Shape {                                                                                                          \
        NS::name, NS::source::architecture, SUFFIX, detail::u32(NS::dims::hidden), detail::u32(NS::dims::layers),    \
            detail::u32(NS::attention::full_interval), detail::u32(NS::dims::n_heads),                               \
            detail::u32(NS::dims::n_kv_heads), detail::u32(NS::dims::head_dim), detail::u32(NS::gdn::key_heads),     \
            detail::u32(NS::gdn::value_heads), detail::u32(NS::gdn::key_head_dim), detail::u32(NS::gdn::conv_kernel),\
            detail::u32(NS::hc::count), detail::u32(NS::hc::lowrank), detail::u32(NS::moe::experts),                 \
            detail::u32(NS::moe::top_k), detail::u32(NS::moe::intermediate),                                         \
            detail::u32(NS::moe::shared_intermediate), detail::u32(NS::indexer::n_heads),                            \
            detail::u32(NS::indexer::head_dim), detail::u32(NS::indexer::budget),                                    \
            detail::u32(NS::indexer::compress_ratio), 16U,                                                           \
            static_cast<std::uint64_t>(NS::ple::ngram_vocab_size_base),                                              \
            static_cast<std::uint64_t>(NS::ple::ngram_vocab_divisor),                                                \
            static_cast<std::uint64_t>(NS::ple::ngram_hash_seed), detail::u32(NS::dims::vocab)                       \
    }

inline constexpr Shape kFlashNext = STRIX_QWEN_EXP_SHAPE_ROW(::strix::model_data::qwen3_8_flash_next, "");
inline constexpr Shape kQwen4_35b = STRIX_QWEN_EXP_SHAPE_ROW(::strix::model_data::qwen4_35b_a3b, "-qwen4-35b");
#undef STRIX_QWEN_EXP_SHAPE_ROW

inline constexpr Shape kShapes[] = {kFlashNext, kQwen4_35b};

#if STRIX_QWEN_EXP_SHAPE == 0
inline constexpr const Shape& kShape = kFlashNext;
#elif STRIX_QWEN_EXP_SHAPE == 1
inline constexpr const Shape& kShape = kQwen4_35b;
#else
#error "STRIX_QWEN_EXP_SHAPE: 0 (Flash Next) or 1 (Qwen4-35B-A3B)"
#endif

// The shape a GGUF describes (general.architecture + <arch>.embedding_length + <arch>.block_count), or nullptr.
[[nodiscard]] constexpr const Shape* shape_for(std::string_view architecture, std::uint64_t hidden,
                                               std::uint64_t blocks) {
    for (const Shape& s : kShapes)
        if (s.architecture == architecture && s.hidden == hidden && (s.layers == blocks || s.layers + 1U == blocks))
            return &s;
    return nullptr;
}

}  // namespace strix::cuda::qwen_exp
