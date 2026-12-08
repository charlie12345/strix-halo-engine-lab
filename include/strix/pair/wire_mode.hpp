#pragma once

// Pair prefill wire-mode agreement, engine-neutral. Before either rank starts a pipe worker (the two-stage Pipe at v = 1,
// the interleaved StagePipes over a LinkMux at v > 1, or a fixed-tile hello), both ranks exchange one fixed-size
// descriptor of the protocol they are about to speak and compare it. A rank that picked a different form, map, frame
// plan or fixed-tile contract then fails on both sides at this point, instead of one rank waiting for a control reply
// while the other waits for a seam header. Every rank calls agree_wire_mode unconditionally at the same program point.
//
// SerialAbort: the pipe workers, their destructors and a mux reader may each abort the same link concurrently; the link's
// cancellation (for example dist::Communicator::cancel_pending) mutates shared state. The adapter serializes callers and
// forwards only the first abort; later callers return after the first teardown completed.

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::pair {

enum class WireForm : std::uint64_t { two_stage = 1, interleaved = 2 };

struct WireMode {
    static constexpr std::uint64_t kMagic = 0x31574d5052495453ULL;  // descriptor tag (version 1)
    static constexpr std::size_t kWords = 6;
    WireForm form = WireForm::two_stage;
    std::uint64_t map_fnv = 0;       // the interleaved StageMap::fnv(); 0 for the two-stage form
    std::uint64_t frames = 0;        // seam frames of the agreed prompt plan
    bool fixed_tiles = false;        // the fixed-tile hello (agree_prefill) follows
    bool handoff = false;            // post-prefill protocol: decode state handoff (true) or prefill-only exit (false)

    std::array<std::uint64_t, kWords> words() const noexcept {
        return {kMagic, static_cast<std::uint64_t>(form), map_fnv, frames, fixed_tiles ? 1ULL : 0ULL, handoff ? 1ULL : 0ULL};
    }
};

// Pipeline admission of a handoff pair, agreed before either rank leaves for solo decode or opens a pipe worker: both
// ranks take the same pipelined prefix (0: no pipeline, both decode solo on rank 0) and the same post-prefill protocol.
// Same word count as WireMode, so a rank that skipped this exchange fails on the descriptor tag instead of waiting.
struct PairAdmission {
    static constexpr std::uint64_t kMagic = 0x31415050524b5453ULL;  // descriptor tag (version 1)
    static constexpr std::size_t kWords = WireMode::kWords;
    bool handoff = false;            // decode follows the prompt (state handoff to rank 0)
    std::uint64_t prefix = 0;        // pipelined prompt rows; 0 = solo
    std::uint64_t prompt = 0;        // prompt rows of the request

    std::array<std::uint64_t, kWords> words() const noexcept {
        return {kMagic, handoff ? 1ULL : 0ULL, prefix, prompt, 0ULL, 0ULL};
    }
    bool solo() const noexcept { return handoff && prefix == 0U; }
};

// Empty when the peer speaks the same protocol, else the first difference in words.
inline std::string wire_mode_mismatch(const WireMode& mine, std::span<const std::uint64_t, WireMode::kWords> peer) {
    const auto own = mine.words();
    static constexpr std::array<const char*, WireMode::kWords> names{"descriptor tag", "pipe form (1 two-stage, 2 interleaved)",
        "stage map", "frame count", "fixed-tile contract", "post-prefill protocol (1 state handoff, 0 prefill-only)"};
    for (std::size_t i = 0; i < WireMode::kWords; ++i)
        if (own[i] != peer[i])
            return std::string("pair prefill wire mode differs between the ranks: ") + names[i] + " " +
                std::to_string(own[i]) + " here, " + std::to_string(peer[i]) + " on the peer";
    return {};
}

// exchange(out_bytes, in_bytes): one symmetric control exchange on the link (both ranks send and receive kWords words).
template <class Exchange>
void agree_wire_mode(const WireMode& mine, Exchange&& exchange) {
    const auto own = mine.words();
    std::array<std::uint64_t, WireMode::kWords> peer{};
    exchange(std::as_bytes(std::span(own)), std::as_writable_bytes(std::span(peer)));
    if (auto why = wire_mode_mismatch(mine, peer); !why.empty()) throw std::runtime_error(std::move(why));
}

inline std::string pair_admission_mismatch(const PairAdmission& mine, std::span<const std::uint64_t, PairAdmission::kWords> peer) {
    const auto own = mine.words();
    static constexpr std::array<const char*, PairAdmission::kWords> names{"admission tag", "post-prefill protocol (1 state handoff)",
        "pipelined prefix rows (0 solo)", "prompt rows", "reserved word", "reserved word"};
    for (std::size_t i = 0; i < PairAdmission::kWords; ++i)
        if (own[i] != peer[i])
            return std::string("pair pipeline admission differs between the ranks: ") + names[i] + " " +
                std::to_string(own[i]) + " here, " + std::to_string(peer[i]) + " on the peer";
    return {};
}

template <class Exchange>
void agree_pair_admission(const PairAdmission& mine, Exchange&& exchange) {
    const auto own = mine.words();
    std::array<std::uint64_t, PairAdmission::kWords> peer{};
    exchange(std::as_bytes(std::span(own)), std::as_writable_bytes(std::span(peer)));
    if (auto why = pair_admission_mismatch(mine, peer); !why.empty()) throw std::runtime_error(std::move(why));
}

class SerialAbort {
public:
    explicit SerialAbort(std::function<void(const std::string&)> abort) : abort_(std::move(abort)) {
        if (!abort_) throw std::invalid_argument("pair serial abort: empty link abort");
    }
    SerialAbort(const SerialAbort&) = delete;
    SerialAbort& operator=(const SerialAbort&) = delete;

    void operator()(const std::string& why) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (fired_) return;
        fired_ = true;
        reason_ = why;
        abort_(why);
    }
    bool fired() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return fired_;
    }
    std::string reason() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return reason_;
    }

private:
    std::function<void(const std::string&)> abort_;
    mutable std::mutex mutex_;
    bool fired_ = false;
    std::string reason_;
};

} // namespace strix::pair
