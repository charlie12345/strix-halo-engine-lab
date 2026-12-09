#pragma once

#include "strix/dist/link_cost.hpp"
#include "strix/fnv.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/pair/state_commit.hpp"
#include "strix/pair/state_owners.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::pair::prefill_decode {

namespace detail {
using Hello = std::array<std::uint64_t, 8>;
} // namespace detail

// A byte range in one native state piece. Adapters resolve (piece, layer) in their own layout.
struct Range {
    std::size_t piece;
    std::uint32_t layer;
    std::uint64_t offset;
    std::size_t bytes;
};

struct Frame {
    std::uint64_t frontier;
    std::size_t bytes = 0;
    std::vector<Range> ranges;
};

class Plan {
public:
    // `frontiers` are the ends of the native prefill windows in Family::rows_of units. `append_only`
    // contains indices in Family::pieces, not kinds (several declarations may share a kind).
    // A row declared append-only must already have its final bits when its frontier is reached.
    // `continuation_bytes` is the native entry to the first decode step (e.g. the prompt logits).
    Plan(const state::Family& family, std::span<const std::uint64_t> frontiers,
         std::span<const std::size_t> append_only, std::size_t continuation_bytes,
         std::size_t frame_bytes = seam_piece_bytes) {
        constexpr std::size_t max_plan_entries = 1U << 20U;
        if (family.world != 1U || family.name.empty() || family.pieces.empty() || family.pieces.size() > max_plan_entries ||
            frontiers.empty() || frontiers.size() > max_plan_entries || frame_bytes == 0U || frame_bytes > seam_piece_bytes ||
            continuation_bytes == 0U || continuation_bytes > frame_bytes)
            throw std::invalid_argument("prefill/decode: invalid whole-model state, windows or frame size");
        std::vector<bool> early(family.pieces.size());
        for (const auto piece : append_only) {
            if (piece >= family.pieces.size() || early[piece] || family.pieces[piece].extent != state::Extent::rows)
                throw std::invalid_argument("prefill/decode: invalid append-only piece");
            early[piece] = true;
        }
        // Bound both the stored plan and the work of visiting every piece at each frontier.
        if (family.pieces.size() > max_plan_entries / frontiers.size())
            throw std::invalid_argument("prefill/decode: oversized state schedule");
        for (const auto& p : family.pieces) {
            if (p.name.empty() || p.bytes == 0U || p.layers == 0U || p.layer_stride == 0U || p.row_div == 0U ||
                std::uint64_t{p.layers - 1U} * p.layer_stride + p.layer0 > std::numeric_limits<std::uint32_t>::max() ||
                state::stored_rows(p, frontiers.back()) > std::numeric_limits<std::uint64_t>::max() / p.bytes)
                throw std::invalid_argument("prefill/decode: invalid state piece geometry");
        }

        std::uint64_t previous = 0;
        std::size_t entries = 0;
        for (const auto frontier : frontiers) {
            if (frontier <= previous) throw std::invalid_argument("prefill/decode: windows must be increasing");
            windows_.push_back(frontier);
            window_first_.push_back(frames_.size());
            for (std::size_t i = 0; i < family.pieces.size(); ++i) {
                const auto& p = family.pieces[i];
                if (!early[i] && frontier != frontiers.back()) continue;
                const auto begin = early[i] ? state::stored_rows(p, previous) * p.bytes : 0U;
                const auto bytes = state::piece_bytes(p, early[i] ? previous : 0U, frontier);
                if (bytes == 0U) continue;
                for (std::uint32_t layer = 0; layer < p.layers; ++layer) {
                    std::uint64_t remaining = bytes;
                    for (auto offset = begin; remaining != 0U;) {
                        if (++entries > max_plan_entries)
                            throw std::invalid_argument("prefill/decode: oversized frame directory");
                        if (frames_.size() == window_first_.back() || frames_.back().bytes == frame_bytes)
                            frames_.push_back({frontier, 0, {}});
                        auto& frame = frames_.back();
                        const auto length = static_cast<std::size_t>(std::min<std::uint64_t>(remaining, frame_bytes - frame.bytes));
                        frame.ranges.push_back({i, p.layer0 + layer * p.layer_stride, offset, length});
                        frame.bytes += length;
                        remaining -= length;
                        offset += length;
                    }
                }
            }
            previous = frontier;
        }
        if (frames_.empty()) throw std::invalid_argument("prefill/decode: empty native state");
        frames_.push_back({frontiers.back(), continuation_bytes, {}});
        window_first_.push_back(frames_.size());

        // Same-build wire identity of the complete schedule, including the semantic piece labels.
        const auto words = [&](auto... values) {
            ((hash_ = host_fnv::word(hash_, static_cast<std::uint64_t>(values))), ...);
        };
        hash_ = host_fnv::field(host_fnv::field(hash_, family.name), family.rows_of);
        words(family.pieces.size());
        for (const auto& p : family.pieces) {
            words(p.kind, p.owner, p.extent);
            hash_ = host_fnv::field(hash_, p.name);
        }
        words(windows_.size());
        for (std::size_t i = 0; i < windows_.size(); ++i) words(windows_[i], window_first_[i]);
        for (const auto& frame : frames_) {
            words(frame.bytes, frame.ranges.size());
            for (const auto& r : frame.ranges) words(r.piece, r.layer, r.offset, r.bytes);
        }
    }

    [[nodiscard]] std::span<const std::uint64_t> windows() const { return windows_; }
    [[nodiscard]] std::span<const Frame> frames() const { return frames_; }
    [[nodiscard]] std::size_t first_frame(std::size_t window) const { return window_first_.at(window); }
    [[nodiscard]] std::uint64_t hash() const { return hash_; }

private:
    std::vector<std::uint64_t> windows_;
    std::vector<std::size_t> window_first_;
    std::vector<Frame> frames_;
    std::uint64_t hash_ = host_fnv::offset64;
};

struct Budget {
    std::uint64_t payload_bytes = 0;
    double wire_us = 0.0;
    double extra_us = 0.0;              // extra wall beyond the same compute alone (including producer backpressure)
    double wire_requests_per_s = 0.0;   // link-only ceiling for a stream of these requests
};

// Window compute times exclude staging and wire waits. Uses the same two-slot and delayed-ACK ordering as Pipe.
// This prices only transport. Supply a loaded-link calibration and measure D2H/H2D, checksum and queueing separately.
[[nodiscard]] inline Budget budget(const Plan& plan, const dist::LinkCost& link, std::span<const double> window_us,
                                   bool landing_vote = false) {
    if (!link.valid() || link.us_per_byte == 0.0 || window_us.size() != plan.windows().size())
        throw std::invalid_argument("prefill/decode: measured link and window times are required");
    constexpr std::uint64_t overhead = sizeof(PipeHeader) + 2U * sizeof(std::uint32_t) + 2U * sizeof(std::uint64_t);
    Budget result;
    double compute = 0.0, producer = link.exchange_us(sizeof(detail::Hello));
    if (landing_vote) producer += link.exchange_us(sizeof(std::uint64_t) * 2U);
    double wire = producer;
    result.wire_us = wire;
    for (std::size_t win = 0; win < window_us.size(); ++win) {
        const auto elapsed = window_us[win];
        if (!std::isfinite(elapsed) || elapsed < 0.0) throw std::invalid_argument("prefill/decode: invalid window time");
        compute += elapsed;
        producer += elapsed;
        for (std::size_t i = plan.first_frame(win); i < plan.first_frame(win + 1U); ++i) {
            if (i >= 2U) producer = std::max(producer, wire);
            const auto payload = plan.frames()[i].bytes;
            const double cost = link.exchange_us(payload + overhead) + 4.0 * link.latency_us;
            wire = std::max(wire, producer) + cost;
            result.payload_bytes += payload;
            result.wire_us += cost;
        }
    }
    result.extra_us = wire - compute;
    result.wire_requests_per_s = 1e6 / result.wire_us;
    return result;
}

// The binder covers model assets, numerical/storage identity, layout and prompt/continuation identity in `binding`.
// Request IDs distinguish repeated prompts. Each transfer owns its link until both sides return.
struct Request {
    std::uint64_t id;
    state::ImportBinding binding;
    // Engages the admission handshake. Zero asks for prompt backing only.
    std::optional<std::uint64_t> lookahead_rows{};
};

enum class TransferResult { committed, retry };
using ReserveLanding = std::function<std::shared_ptr<void>(std::uint64_t)>;

namespace detail {
inline constexpr std::uint64_t version = 1;
inline constexpr std::uint64_t magic = 0x5354524958504644ULL; // STRIXPFD

inline void agree(dist::Transport& link, const Plan& plan, const Request& request, std::uint64_t role) {
    if (!link.supports_peer_abort() || request.id == 0U || request.binding == state::ImportBinding{})
        throw std::invalid_argument("prefill/decode: request binding and abortable transport are required");
    const auto negotiation = version + (request.lookahead_rows ? 1U : 0U);
    Hello local{magic ^ negotiation, request.id, plan.hash(), role}, remote{};
    std::memcpy(local.data() + 4, request.binding.data(), request.binding.size());
    link.exchange(std::as_bytes(std::span(local)), std::as_writable_bytes(std::span(remote)));
    local[3] = 1U - role;
    if (remote != local) throw std::runtime_error("prefill/decode: request, role, identity or state schedule differs");
}

inline std::uint64_t landing_rows(const Plan& plan, const Request& request) {
    const auto rows = plan.windows().back();
    const auto lookahead = request.lookahead_rows.value_or(0U);
    if (lookahead > UINT64_MAX - rows) throw std::length_error("prefill/decode: landing rows overflow");
    return rows + lookahead;
}

inline bool landing_vote(dist::Transport& link, std::uint64_t rows, bool ready) {
    const std::array<std::uint64_t, 2> local{rows, ready ? 1U : 0U};
    std::array<std::uint64_t, 2> remote{};
    link.exchange(std::as_bytes(std::span(local)), std::as_writable_bytes(std::span(remote)));
    if (remote[0] != rows || remote[1] > 1U) throw std::runtime_error("prefill/decode: landing extent differs");
    return ready && remote[1] == 1U;
}

inline PipeHeader header(const Plan& plan, std::uint64_t sequence) {
    const auto& frame = plan.frames()[static_cast<std::size_t>(sequence)];
    PipeHeader h{};
    h[0] = magic;
    h[1] = sequence;
    h[3] = frame.frontier;
    h[4] = frame.bytes;
    h[41] = 1U;
    h[42] = version;
    return h;
}

inline Pipe open_pipe(dist::Transport& link, const Plan& plan, unsigned role, Pipe::Checksum checksum) {
    PipeOptions opts;
    opts.wire_version = version;
    opts.delivery_verified = link.verifies_delivery();  // no second host CRC over a verifying link
    opts.validate = [&](const PipeHeader& h, std::uint64_t seq) {
        if (h != header(plan, seq)) throw std::runtime_error("prefill/decode: unexpected state frame header");
        return plan.frames()[static_cast<std::size_t>(seq)].bytes;
    };
    return Pipe(role, plan.frames().size(), [&](auto bytes) { link.send(bytes); },
                [&](auto bytes) { link.receive(bytes); }, [&] { link.abort("prefill/decode: state pipe failed"); },
                std::move(opts), {}, std::move(checksum));
}
} // namespace detail

// advance runs exactly one native window up to `frontier`. save snapshots the requested bytes into the current slot.
// continuation writes the native first-step input after the final window and its state have been captured.
template <class Advance, class Save, class Continuation>
TransferResult send(dist::Transport& link, const Plan& plan, const Request& request, Advance&& advance, Save&& save,
                    Continuation&& continuation, Pipe::Checksum checksum = {}) {
    try {
        detail::agree(link, plan, request, 0U);
        if (request.lookahead_rows && !detail::landing_vote(link, detail::landing_rows(plan, request), true))
            return TransferResult::retry;
        auto pipe = detail::open_pipe(link, plan, 0U, std::move(checksum));
        for (std::size_t win = 0; win < plan.windows().size(); ++win) {
            advance(plan.windows()[win]);
            for (std::size_t i = plan.first_frame(win); i < plan.first_frame(win + 1U); ++i) {
                const auto& f = plan.frames()[i];
                auto& slot = pipe.acquire(i);
                slot.header = detail::header(plan, i);
                slot.resize(f.bytes);
                auto bytes = slot.payload;
                for (const auto& range : f.ranges) {
                    save(range, bytes.first(range.bytes));
                    bytes = bytes.subspan(range.bytes);
                }
                if (f.ranges.empty()) continuation(bytes);
                pipe.release(i);
            }
        }
        pipe.finish(plan.frames().size());
        return TransferResult::committed;
    } catch (...) {
        link.abort("prefill/decode: producer failed");
        throw;
    }
}

// The incumbent caller reserves a private decode slot before calling.
// With negotiated lookahead, acquire it through reserve before the producer
// runs a window. An empty lease returns retry on both ends with no state sent.
// publish receives the lease and takes ownership together with the continuation.
// restore must finish using each span before it returns. publish atomically installs the complete request and
// must either succeed or throw before making it visible. The final ACK denotes publication; if the ACK is lost,
// the sender's outcome is unknown and the scheduler must deduplicate by Request::id before retrying.
template <class Restore, class Publish>
TransferResult receive(dist::Transport& link, const Plan& plan, const Request& request, Restore&& restore, Publish&& publish,
                       Pipe::Checksum checksum = {}, const ReserveLanding& reserve = {}) {
    try {
        constexpr bool accepts_lease = std::invocable<Publish&, std::span<const std::byte>, std::shared_ptr<void>>;
        if (request.lookahead_rows && (!reserve || !accepts_lease))
            throw std::invalid_argument("prefill/decode: landing lease requires reservation and publication hooks");
        detail::agree(link, plan, request, 1U);
        std::shared_ptr<void> landing;
        if (request.lookahead_rows) {
            const auto rows = detail::landing_rows(plan, request);
            landing = reserve(rows);
            if (!detail::landing_vote(link, rows, bool(landing))) return TransferResult::retry;
        }
        auto pipe = detail::open_pipe(link, plan, 1U, std::move(checksum));
        for (std::size_t i = 0; i < plan.frames().size(); ++i) {
            const auto& f = plan.frames()[i];
            const auto& slot = pipe.acquire(i);
            std::span<const std::byte> bytes = slot.payload;
            for (const auto& range : f.ranges) {
                restore(range, bytes.first(range.bytes));
                bytes = bytes.subspan(range.bytes);
            }
            if (f.ranges.empty()) {
                if constexpr (accepts_lease) publish(bytes, std::move(landing));
                else publish(bytes);
            }
            pipe.release(i);
        }
        pipe.finish(plan.frames().size());
        return TransferResult::committed;
    } catch (...) {
        link.abort("prefill/decode: decoder failed");
        throw;
    }
}

} // namespace strix::pair::prefill_decode
