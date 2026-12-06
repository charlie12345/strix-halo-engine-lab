#pragma once

// Wide hyper-connection (HC) geometries the HIP backend compiles, bound from the model descriptions
// (models/<model>.toml -> strix/model_data/<model>.hpp). One list per body family; the hyper-mix launcher
// instantiates its kernels from these lists and the launcher catalog admits a numerical profile against them,
// so admission and compiled kernels cannot drift apart.

#include "core/hc_geometry.hpp"
#include "strix/hc_split_geometry.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

#include <cstdint>

namespace strix::hc_geometries {

template <std::int64_t Hidden, std::int64_t Count, std::int64_t Lowrank>
using Described = ::strix::core::hc::WideGeometry<::strix::model::narrow<unsigned>(Hidden),
    ::strix::model::narrow<unsigned>(Count), ::strix::model::narrow<unsigned>(Lowrank)>;

namespace flash_next_data = ::strix::model_data::qwen3_8_flash_next;
namespace qwen4_data = ::strix::model_data::qwen4_35b_a3b;
using FlashNext = Described<flash_next_data::dims::hidden, flash_next_data::hc::count, flash_next_data::hc::lowrank>;
using Qwen4 = Described<qwen4_data::dims::hidden, qwen4_data::hc::count, qwen4_data::hc::lowrank>;

// Eager split-K projection bodies (split-K P1/P2, deferred RMS): generic over the tile part count; the standalone
// split-K projection instantiates them for every geometry listed here.
using Split = ::strix::core::hc::GeometryList<FlashNext, Qwen4>;
// Specialised FP32 production routes (split-K admission of the decode, known-window rows, cohort and persistent
// forms, packed persistent C1, fused inject/norm, the lane-chain wide prefill and graph replay, draft fast layout):
// they fix rank-row byte images, LDS layouts and persistent block counts of one geometry.
using Fast = ::strix::core::hc::GeometryList<FlashNext>;
// Prompt-time FP16 WMMA HC route (fast-prefill-f16wmma-v1 arithmetic: the down and up GEMMs over Q8_0 weights
// rebuilt to FP16, FP32 accumulation). Its projection, output and weight-pack kernels take the geometry as a
// template trait; a prompt-only geometry is served by the WMMA forms alone and never by the Fast routes.
using PromptWmma = ::strix::core::hc::GeometryList<FlashNext, Qwen4>;

constexpr bool fast(std::uint64_t hidden, std::uint64_t streams, std::uint64_t rank) noexcept {
    return ::strix::core::hc::find_geometry(Fast{}, hidden, streams, rank) != Fast::size;
}
constexpr bool prompt_wmma(std::uint64_t hidden, std::uint64_t streams, std::uint64_t rank) noexcept {
    return ::strix::core::hc::find_geometry(PromptWmma{}, hidden, streams, rank) != PromptWmma::size;
}

// Split-K HC launcher admission. The catalog (serial kernel ids) and the known-window rows build their launcher
// configs from it, so both name the same kernel: a split-K request runs split-K on the fast-path geometries, and on
// the eager split-K rows geometries (single row + known-window rows) only when the eager rows lever asked for it.
constexpr bool splitk_launcher(bool splitk, bool eager_rows, std::uint64_t hidden, std::uint64_t streams,
                               std::uint64_t rank) noexcept {
    return splitk && (fast(hidden, streams, rank) || (eager_rows && ::strix::hc_split::admits(hidden, streams, rank)));
}
static_assert(splitk_launcher(true, false, FlashNext::hidden, FlashNext::streams, FlashNext::rank) &&
                  !splitk_launcher(true, false, Qwen4::hidden, Qwen4::streams, Qwen4::rank) &&
                  splitk_launcher(true, true, Qwen4::hidden, Qwen4::streams, Qwen4::rank) &&
                  !splitk_launcher(false, true, Qwen4::hidden, Qwen4::streams, Qwen4::rank),
              "split-K HC admission: fast path always, eager rows geometry only with its lever");

}  // namespace strix::hc_geometries
