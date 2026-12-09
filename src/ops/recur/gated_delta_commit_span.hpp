#pragma once
// F9 `recur`, kind gated_delta: multi-layer, multi-span persistent commit (HIP backend body; plan and schedule in
// gated_delta_commit_plan.hpp). One launch applies the pending rows of up to kMaxSpans (layer, session) spans to their
// recurrent matrices and conv histories, where window::commit_kernel takes one launch per span.
//
// Arithmetic. A recurrence unit is commit_kernel's block: one wave owns a (value head, 8-column) state tile, lane l
// holds keys l, l + 32, l + 64, l + 96, and every pending row runs window::step<false> (the step, key_sum tree and
// lane mapping of the window form) on registers loaded once and stored once. A conv unit is commit_kernel's trailing
// block: 32 channels advance their history ring by the pending rows. Same loads, expressions and stores per element,
// so each head's update is the per-layer commit's, bit for bit; the launcher's STRIX_GDN_COMMIT_SPANS_CHECK=1 compares
// both on the device. A span with no pending rows is skipped (commit_kernel reads its tile and stores nothing).
//
// State type and cadence. S is the stored element type. C = row narrows the registers after every pending row
// (commit_kernel); C = window narrows once on store (gated_delta_window_accum.hpp), the standalone commit of the
// window-accumulate cadence.
#include "ops/recur/gated_delta_commit_plan.hpp"
#include "ops/recur/gated_delta_window.hpp"

namespace strix::ops::recur::commit_span {

namespace window = ::strix::ops::recur::window;
namespace rstate = ::strix::attn_core::rstate;
using ::strix::GdnRecurrentStorage;
using ::strix::RecurrentStateCadence;
using ::strix::RecurrentStateType;

static_assert(kColumns == window::kWindowColumns, "a recurrence unit is one window tile");

// commit_kernel's recurrence block (recurrence<B, 0, Storage, kWindowColumns>) for an explicit tile index.
template <class B, GdnRecurrentStorage Storage, RecurrentStateType S, RecurrentStateCadence C>
__device__ __forceinline__ void commit_tile(typename rstate::Codec<S>::Elem* state, const window::SavedRows& saved,
    std::uint32_t pending, std::uint32_t slot, std::uint32_t key_heads, std::uint32_t head_dim, std::uint32_t tile,
    std::uint32_t lane) {
    constexpr std::uint32_t Columns = kColumns, max_rows = B::max_rows;
    const auto tiles = head_dim / Columns;
    const auto value_head = tile / tiles;
    const auto value_base = tile % tiles * Columns;
    const auto key_offset = value_head % key_heads * head_dim;
    const auto value_offset = static_cast<std::uint64_t>(value_head) * head_dim + value_base;
    const auto pending_inputs = [&](std::uint32_t row) {
        window::Inputs<Columns> in{};
        const float* key = window::saved_row<max_rows, const float>(saved, slot, row, saved.k) + key_offset;
        const float* value = window::saved_row<max_rows, const float>(saved, slot, row, saved.v) + value_offset;
#pragma unroll
        for (std::uint32_t part = 0; part < 4U; ++part) in.key[part] = key[part * 32U + lane];
#pragma unroll
        for (std::uint32_t column = 0; column < Columns; ++column) in.value[column] = value[column];
        in.beta = window::saved_row<max_rows, const float>(saved, slot, row, saved.beta)[value_head];
        in.gate = window::saved_row<max_rows, const float>(saved, slot, row, saved.gate)[value_head];
        return in;
    };
    float retained[4][Columns];
    constexpr bool packed = S != RecurrentStateType::f32 && Storage == GdnRecurrentStorage::key_value;
    if constexpr (packed) {
#pragma unroll
        for (std::uint32_t part = 0; part < 4U; ++part)
            rstate::load_run<S, Columns>(
                state + window::state_index<Storage>(value_head, part * 32U + lane, value_base, head_dim), retained[part]);
    } else {
#pragma unroll
        for (std::uint32_t part = 0; part < 4U; ++part)
#pragma unroll
            for (std::uint32_t column = 0; column < Columns; ++column)
                retained[part][column] = rstate::Codec<S>::load(
                    state[window::state_index<Storage>(value_head, part * 32U + lane, value_base + column, head_dim)]);
    }
    auto next = pending_inputs(0U);
    for (std::uint32_t row = 0; row < pending; ++row) {
        const auto in = next;
        if (row + 1U < pending) next = pending_inputs(row + 1U);
        window::step<false, Columns, false>(retained, in, nullptr);
        window::round_row<S, C, Columns>(retained);
    }
    if constexpr (packed) {
#pragma unroll
        for (std::uint32_t part = 0; part < 4U; ++part)
            rstate::store_run<S, Columns>(
                state + window::state_index<Storage>(value_head, part * 32U + lane, value_base, head_dim), retained[part]);
    } else {
#pragma unroll
        for (std::uint32_t part = 0; part < 4U; ++part)
#pragma unroll
            for (std::uint32_t column = 0; column < Columns; ++column)
                state[window::state_index<Storage>(value_head, part * 32U + lane, value_base + column, head_dim)] =
                    rstate::Codec<S>::store(retained[part][column]);
    }
}

// commit_kernel's conv-history block for an explicit channel.
template <class B>
__device__ __forceinline__ void commit_conv_channel(typename B::Codec::Slot* conv_state, const window::SavedRows& saved,
    std::uint32_t pending, std::uint32_t slot, std::uint32_t channel) {
    using Slot = typename B::Codec::Slot;
    constexpr std::uint32_t taps = B::taps, max_rows = B::max_rows;
    auto* history = conv_state + static_cast<std::uint64_t>(channel) * taps;
    Slot ring[taps];
#pragma unroll
    for (std::uint32_t index = 0; index < taps; ++index) ring[index] = history[index];
    for (std::uint32_t row = 0; row < pending; ++row)
        ::strix::core::causal_conv::ring_advance(ring, window::saved_row<max_rows, const Slot>(saved, slot, row, 0)[channel]);
#pragma unroll
    for (std::uint32_t index = 0; index < taps; ++index) history[index] = ring[index];
}

// Launch: grid = groups(total_units) work groups of kWaves waves. `layout` carries the saved-row offsets shared by
// every span (its base is ignored; each span supplies its own).
template <class B, GdnRecurrentStorage Storage, RecurrentStateType S, RecurrentStateCadence C>
__global__ __launch_bounds__(kWaves * 32U)
void commit_spans_kernel(Table table, std::uint32_t spans, window::SavedRows layout, std::uint32_t key_heads,
    std::uint32_t value_heads, std::uint32_t head_dim, std::uint32_t conv_width) {
    using Elem = typename rstate::Codec<S>::Elem;
    using Slot = typename B::Codec::Slot;
    constexpr std::uint32_t max_rows = B::max_rows;
    // Wave-uniform values as scalars: every lane of a wave runs the same unit.
    const auto uniform = [](std::uint32_t value) {
        return static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(value)));
    };
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const auto wave = uniform(static_cast<std::uint32_t>(blockIdx.x) * kWaves + static_cast<std::uint32_t>(threadIdx.x) / 32U);
    const auto waves = static_cast<std::uint32_t>(gridDim.x) * kWaves;
    const Geometry g = geometry(value_heads, head_dim, conv_width);
    const std::uint32_t total = total_units(g, spans);
    for (std::uint32_t index = wave; index < total; index += waves) {
        const Unit u = unit(index, spans);
        const Span& span = table.span[u.span];
        const auto* control = reinterpret_cast<const typename B::Control*>(span.control);
        const auto pending = uniform(window::pending_rows<max_rows>(control));
        if (pending == 0U) continue;
        const auto slot = uniform(control->pending_slot & 1U);
        window::SavedRows saved = layout;
        saved.base = span.saved;
        if (u.local < g.tiles)
            commit_tile<B, Storage, S, C>(reinterpret_cast<Elem*>(span.state), saved, pending, slot, key_heads, head_dim,
                u.local, lane);
        else
            commit_conv_channel<B>(reinterpret_cast<Slot*>(span.conv_state), saved, pending, slot,
                (u.local - g.tiles) * kConvGroup + lane);
    }
}

}  // namespace strix::ops::recur::commit_span
