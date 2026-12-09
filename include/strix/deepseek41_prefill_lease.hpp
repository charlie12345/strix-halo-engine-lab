#pragma once

// Transport lease of the deepseek41 device prefill: which progress owner drives the pair transport during a prefill
// run, and what happens to the Channel between runs. Host only: the prefill binds it to its Channel and communicator,
// the tests to recorders.
//
// The communicator and a Channel must never progress the same transport together. A run that takes the lease has the
// communicator relinquish the transport (between complete exchanges), drives every exchange of the run through the
// Channel and yields at the end, after the Channel has drained: from then on the communicator owns the transport
// again. A drained Channel is idle (its progress thread waits for a job and does not touch the transport), so it may
// stay resident between runs:
//
//   per-run     the Channel is created at the acquire and destroyed at the yield (STRIX_DS41_PREFILL_LEASE=1).
//   persistent  the Channel of the first leased run is kept and reused by the next ones: one registration of its
//               slots and one progress thread for the whole session (also STRIX_DS41_PREFILL_LEASE_PERSIST=1).
//
// Both ranks resolve the same decision for the same run, so their Channels are created, reused and discarded at the
// same points and their sequence state stays paired. A run that ends without a drained Channel (an exception) discards
// it on both forms: its wire state is unknown, and the next leased run starts a fresh one.

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace strix::deepseek41::prefill_lease {

struct Request {
    bool requested = false;    // STRIX_DS41_PREFILL_LEASE=1 (and not the baseline)
    bool persist = false;      // STRIX_DS41_PREFILL_LEASE_PERSIST=1
    bool distributed = false;  // the run exchanges with the other rank
    bool task = false;         // a PrefillTask owns the run: it parks at unit boundaries with other communicator users between
};

struct Decision {
    bool requested = false, effective = false, persistent = false;
    const char* reason = "off";  // off | not-distributed | task-transport-ownership | draft-channel | persistent-channel
    [[nodiscard]] constexpr bool operator==(const Decision& o) const noexcept {
        return requested == o.requested && effective == o.effective && persistent == o.persistent;
    }
};

// persist without requested is nothing: the lease is the switch, persistence its form.
[[nodiscard]] constexpr Decision resolve(const Request& r) noexcept {
    if (!r.requested) return {false, false, false, "off"};
    if (r.task) return {true, false, false, "task-transport-ownership"};
    if (!r.distributed) return {true, false, false, "not-distributed"};
    return {true, true, r.persist, r.persist ? "persistent-channel" : "draft-channel"};
}

struct Counters {
    std::uint64_t acquires = 0;  // leased runs
    std::uint64_t creates = 0;   // Channels made
    std::uint64_t reuses = 0;    // leased runs on a resident Channel
    std::uint64_t yields = 0;    // leases returned to the communicator with the Channel drained
    std::uint64_t discards = 0;  // Channels destroyed (per-run yields, unclean ends, a decision that stops persisting)
    [[nodiscard]] constexpr bool operator==(const Counters&) const noexcept = default;
};

// Who owns the transport, and the resident Channel. One ledger per prefill instance.
template <class Channel>
class Ledger {
public:
    Ledger() = default;
    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;

    // Start of a run. Not effective: the communicator keeps the transport, nullptr. Effective: `relinquish()` has the
    // communicator give up the transport, then the resident Channel is reused or `make()` (-> std::unique_ptr<Channel>)
    // creates one. The Channel is touched only after the communicator has let go; if either callback throws, the
    // ledger is not leased.
    template <class Relinquish, class Make>
    [[nodiscard]] Channel* acquire(const Decision& decision, Relinquish&& relinquish, Make&& make) {
        if (leased_) throw std::logic_error("deepseek41 prefill lease: acquire while the Channel holds the transport");
        if (!decision.effective) return nullptr;
        std::forward<Relinquish>(relinquish)();
        if (channel_ && !decision.persistent) discard();  // the form changed: a per-run lease makes its own
        if (channel_) {
            ++counters_.reuses;
        } else {
            channel_ = std::forward<Make>(make)();
            if (!channel_) throw std::logic_error("deepseek41 prefill lease: no Channel was made");
            ++counters_.creates;
        }
        persistent_ = decision.persistent;
        leased_ = true;
        ++counters_.acquires;
        return channel_.get();
    }

    // End of a run that acquired (a no-op otherwise). drained: the Channel completed its drain, so the communicator
    // may progress the transport again; the Channel stays resident on a persistent lease. Not drained, or a per-run
    // lease: the Channel is destroyed here (its destructor ends its own progress).
    void yield(bool drained) noexcept {
        if (!leased_) return;
        leased_ = false;
        if (drained) ++counters_.yields;
        if (!drained || !persistent_) discard();
    }

    // Drop a resident Channel (teardown, or before another owner rebuilds the transport). Never while leased.
    void reset() {
        if (leased_) throw std::logic_error("deepseek41 prefill lease: reset while the Channel holds the transport");
        if (channel_) discard();
    }

    [[nodiscard]] bool leased() const noexcept { return leased_; }      // the Channel owns the transport now
    [[nodiscard]] bool resident() const noexcept { return channel_ != nullptr; }
    [[nodiscard]] const Counters& counters() const noexcept { return counters_; }

private:
    void discard() noexcept {
        channel_.reset();
        ++counters_.discards;
    }
    std::unique_ptr<Channel> channel_;
    bool leased_ = false, persistent_ = false;
    Counters counters_;
};

// Returns the lease at scope exit; drained() marks the clean end. Declare it before the Channel's users so that they
// are destroyed first.
template <class Channel>
class Scope {
public:
    explicit Scope(Ledger<Channel>& ledger) noexcept : ledger_(ledger) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { ledger_.yield(drained_); }
    void drained() noexcept { drained_ = true; }

private:
    Ledger<Channel>& ledger_;
    bool drained_ = false;
};

}  // namespace strix::deepseek41::prefill_lease
