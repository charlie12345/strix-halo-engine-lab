#pragma once
// Host-only TP2 token ownership and wire offsets. Odd chunks use the legacy path:
// Channel exchanges equal byte counts in each direction.
#include "glm_traits.hpp"
#include "strix/session/prefill_session.hpp"
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <string_view>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::glm::xfer {
inline unsigned prefill_pipeline(unsigned requested, const char* value) {
    if (value) {
        const std::string_view v(value);
        if (v != "1" && v != "2") throw std::invalid_argument("STRIX_GLM_PF_PIPELINE must be 1 or 2");
        requested = v == "2" ? 2U : 1U;
    }
    if (requested != 1 && requested != 2) throw std::invalid_argument("pf_pipeline must be 1 or 2");
    return requested;
}
// Actual SeqparExchange owners: two depth-sized coherent channel rings,
// one full-row normalized consumer, and runtime/event reserve. Pipeline 2
// takes disjoint halves of the existing engine rows; column scratch is shared.
inline std::size_t seqpar_workspace_bytes(unsigned rows, unsigned depth, std::size_t capacity) {
    if (depth < 2 || depth > 64) throw std::invalid_argument("glm seqpar: channel depth must be 2..64");
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (capacity > max-sizeof(Trailer)-4095U) throw std::overflow_error("glm seqpar stride overflow");
    const auto stride = (capacity+sizeof(Trailer)+4095U) & ~std::size_t{4095};
    const auto side = GlmSchedule::row_bytes(rows) + (8U << 20U);
    if (stride > (max-side)/(2U*depth)) throw std::overflow_error("glm seqpar workspace overflow");
    return 2U*depth*stride + side;
}
struct SeqparRows {
    unsigned first, count;
    [[nodiscard]] constexpr std::size_t elements(unsigned width = 4096) const {
        return std::size_t{first} * width;
    }
    [[nodiscard]] constexpr std::size_t bytes(std::size_t row_bytes = kRowF32) const {
        return std::size_t{count} * row_bytes;
    }
};
[[nodiscard]] constexpr bool seqpar_admits(unsigned rows) { return rows >= 2 && rows % 2 == 0; }
// Rows of the next prefill piece: with sequence-parallel prefill on, every multi-row piece is even (an odd piece
// gives its last row to the next piece), so an odd prompt keeps seqpar for all but a final 1-row piece.
[[nodiscard]] constexpr unsigned seqpar_piece_rows(unsigned remaining, unsigned max_rows, bool seqpar_on) {
    return strix::session::even_piece_rows(remaining, max_rows, seqpar_on);
}
// Grouped prompt pass (Engine::prefill_mtp_group): whole prompts of several slots, each one piece of its solo prefill
// (rows <= max_rows), keep their solo route per row. Forward A carries every member's sequence-parallel piece (even rows,
// so the summed rows are even and admitted); forward B, run with seqpar forced off, carries what the solo prefill runs on
// the legacy path: a 1-row prompt whole, the final row of an odd prompt (its second piece), or every prompt when seqpar
// is off. A member's B run follows its A run (KV / recurrent state order of the solo pieces). Runs keep member order.
struct GroupRun {
    unsigned member = 0, first = 0, count = 0;  // the member's prompt rows [first, first + count)
};
struct GroupPieces {
    std::vector<GroupRun> a, b;  // forward A (seqpar), forward B (legacy)
    [[nodiscard]] unsigned rows_a() const { return sum(a); }
    [[nodiscard]] unsigned rows_b() const { return sum(b); }
    static unsigned sum(const std::vector<GroupRun>& runs) {
        unsigned n = 0;
        for (const auto& r : runs) n += r.count;
        return n;
    }
};
[[nodiscard]] inline GroupPieces group_pieces(std::span<const std::uint32_t> member_rows, unsigned max_rows, bool seqpar_on) {
    GroupPieces g;
    if (max_rows == 0U) throw std::invalid_argument("glm group pieces: max_rows");
    for (unsigned m = 0; m < member_rows.size(); ++m) {
        const auto n = member_rows[m];
        if (n == 0U || n > max_rows) throw std::invalid_argument("glm group pieces: a member is one prefill piece of 1..max_rows rows");
        const unsigned p = strix::session::even_piece_rows(n, max_rows, seqpar_on);
        if (seqpar_on && seqpar_admits(p)) g.a.push_back({m, 0U, p});
        else g.b.push_back({m, 0U, p});
        if (n != p) g.b.push_back({m, p, n - p});  // the odd prompt's final 1-row piece
    }
    if (g.rows_a() > max_rows || g.rows_b() > max_rows) throw std::invalid_argument("glm group pieces: summed rows exceed max_rows");
    if (!seqpar_admits(g.rows_a()) && !g.a.empty()) throw std::logic_error("glm group pieces: forward A must be even");
    return g;
}
[[nodiscard]] constexpr SeqparRows seqpar_rows(unsigned rows, unsigned rank) {
    if (!seqpar_admits(rows) || rank > 1) throw std::invalid_argument("glm seqpar: even rows >= 2 and rank 0/1 required");
    return {rank * (rows / 2), rows / 2};
}
[[nodiscard]] constexpr unsigned seqpar_last_source(unsigned rows, unsigned rank) {
    const auto own = seqpar_rows(rows, rank);
    return rank == 0 ? own.first : own.first + own.count - 1U;
}

// Keep the pipeline's column calls at R/2 rows. Each call owns a contiguous
// quarter on each rank, so its RS need not wait for the other column call.
// Odd half sizes keep the original SP schedule, without changing admission.
[[nodiscard]] constexpr unsigned seqpar_tiles(unsigned rows, unsigned pipeline) {
    return pipeline == 2 && rows >= 4 && rows % 4 == 0 ? 2U : 1U;
}
[[nodiscard]] constexpr SeqparRows seqpar_tile(unsigned rows, unsigned pipeline, unsigned tile) {
    if (!seqpar_admits(rows) || tile >= seqpar_tiles(rows, pipeline))
        throw std::invalid_argument("glm seqpar: invalid tile");
    const unsigned count = rows / seqpar_tiles(rows, pipeline);
    return {tile * count, count};
}
[[nodiscard]] constexpr SeqparRows seqpar_owner(SeqparRows tile, unsigned rank) {
    const auto own = seqpar_rows(tile.count, rank);
    return {tile.first + own.first, own.count};
}

// Scheduling only: ownership, wire tiles and numerical contracts are unchanged.
// Keep the qualified two-stream organization as the default during measurement.
[[nodiscard]] constexpr unsigned seqpar_compute_streams(std::string_view value = "2") {
    if (value == "1") return 1;
    if (value == "2") return 2;
    throw std::invalid_argument("STRIX_GLM_PF_STREAMS must be 1 or 2");
}
[[nodiscard]] constexpr SeqparRows seqpar_moe_piece(unsigned rows, unsigned first) {
    if (first >= rows) throw std::invalid_argument("glm seqpar: invalid MoE piece");
    return {first, rows - first < 8192U ? rows - first : 8192U};
}

enum class SeqparStep { pre_attn, attn, reduce_attn, post_attn, pre_ffn, ffn, reduce_ffn, post_ffn };
// One compute queue, independent DMA queue. Publish attention A's RS before
// computing B; publish AG A before RS B, as in the legacy wire protocol. The
// grouped FFN consumes BOTH gathers, then publishes each half's RS separately.
// Keep this host-only schedule executable by the ownership/lifetime tests.
template<class Emit> void seqpar_single_layer(unsigned tiles, Emit&& emit) {
    if (tiles != 1 && tiles != 2) throw std::invalid_argument("glm seqpar: invalid tile count");
    emit(SeqparStep::pre_attn, 0);
    if (tiles == 2) emit(SeqparStep::pre_attn, 1);
    emit(SeqparStep::attn, 0);
    emit(SeqparStep::reduce_attn, 0);
    if (tiles == 2) emit(SeqparStep::attn, 1);
    emit(SeqparStep::post_attn, 0);
    emit(SeqparStep::pre_ffn, 0);
    if (tiles == 2) {
        emit(SeqparStep::reduce_attn, 1);
        emit(SeqparStep::post_attn, 1);
        emit(SeqparStep::pre_ffn, 1);
    }
    emit(SeqparStep::ffn, 0);
    emit(SeqparStep::reduce_ffn, 0);
    if (tiles == 2) emit(SeqparStep::reduce_ffn, 1);
    emit(SeqparStep::post_ffn, 0);
    if (tiles == 2) emit(SeqparStep::post_ffn, 1);
}

// A separate plan prevents an AR peer from silently interpreting an SP phase.
// Reuse Channel's publication, framing, CRC and drain/seal lifecycle unchanged.
struct GlmSeqparTraits : GlmTraits {
    static constexpr std::uint64_t kPlan = 0x3350534d4c47ULL; // GLMSP3: direct AG payload + separate trailer
};
}  // namespace strix::glm::xfer
