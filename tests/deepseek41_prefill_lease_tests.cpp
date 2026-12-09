// Host tests of the deepseek41 prefill transport lease (deepseek41_prefill_lease.hpp): the decision of a run and the
// ownership ledger with a recorded Channel and communicator. The property under test is the one the device cannot
// show by itself: the communicator and the Channel never progress the transport together, on every path.
#include "strix/deepseek41_prefill_lease.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace lease = strix::deepseek41::prefill_lease;

int failures = 0;
void expect(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
}
#define EXPECT(x) expect((x), #x, __LINE__)
bool same(const char* a, const char* b) { return std::string(a) == b; }

// One transport with one progress owner at a time. The communicator progresses it whenever it exchanges; it has let go
// after release_transport() until its next exchange. A Channel progresses it from an exchange until its drain (or its
// destruction). Violations: the communicator exchanging or relinquishing while a Channel is undrained, and a Channel
// made or exchanging while the communicator has not let go.
struct Transport {
    bool released = false;  // the communicator relinquished and has not progressed since
    int active = 0;         // undrained Channels
    int violations = 0;
    int live_channels = 0, made = 0, destroyed = 0;
    std::uint64_t channel_exchanges = 0, communicator_exchanges = 0;
    std::vector<std::string> log;
};

struct Communicator {
    Transport& t;
    void exchange() {
        if (t.active != 0) ++t.violations;
        t.released = false;
        ++t.communicator_exchanges;
    }
    void release_transport() {
        if (t.active != 0) ++t.violations;
        t.released = true;
        t.log.emplace_back("release");
    }
};

struct Channel {
    Transport& t;
    int id;
    std::uint64_t sent = 0;
    bool drained = true;
    explicit Channel(Transport& transport) : t(transport), id(transport.made++) {
        if (!t.released) ++t.violations;  // made only once the communicator has let go
        ++t.live_channels;
        t.log.emplace_back("make");
    }
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    ~Channel() {
        --t.live_channels;
        ++t.destroyed;
        if (!drained) --t.active;  // its progress ends with it
        t.log.emplace_back("destroy");
    }
    void exchange() {
        if (!t.released) ++t.violations;
        if (drained) ++t.active;
        drained = false;
        ++sent;
        ++t.channel_exchanges;
    }
    void drain() {
        if (!drained) --t.active;
        drained = true;
        t.log.emplace_back("drain");
    }
};

using Ledger = lease::Ledger<Channel>;

// One prefill run as hip_deepseek41_prefill.hip binds it: acquire, the run's exchanges on whichever wire the lease
// gave, drain, the scope's yield. `fail_after` >= 0: an exception after that many exchanges (no drain).
struct RunResult {
    bool leased = false;
    int channel_id = -1;
};
RunResult run(Ledger& ledger, Transport& t, const lease::Decision& decision, int exchanges, int fail_after = -1) {
    Communicator communicator{t};
    RunResult out;
    lease::Scope<Channel> scope(ledger);
    Channel* channel = ledger.acquire(decision, [&] { communicator.release_transport(); }, [&] { return std::make_unique<Channel>(t); });
    out.leased = channel != nullptr;
    if (channel) out.channel_id = channel->id;
    for (int i = 0; i < exchanges; ++i) {
        if (i == fail_after) throw std::runtime_error("run failed");
        if (channel) channel->exchange();
        else communicator.exchange();
    }
    if (channel) channel->drain();
    scope.drained();
    return out;
}

// The recorder itself: it does flag the two ways of sharing the transport.
void test_witness() {
    {
        Transport t;
        Channel channel(t);  // made while the communicator still holds the transport
        EXPECT(t.violations == 1);
    }
    {
        Transport t;
        Communicator communicator{t};
        communicator.release_transport();
        Channel channel(t);
        channel.exchange();
        EXPECT(t.violations == 0);
        communicator.exchange();  // the communicator progresses under an undrained Channel
        EXPECT(t.violations == 1);
        channel.drain();
        communicator.exchange();
        EXPECT(t.violations == 1);
        channel.exchange();  // the Channel progresses without a new relinquish
        EXPECT(t.violations == 2);
    }
}

void test_resolve() {
    using lease::Request;
    // Off unless requested; persist alone is nothing.
    EXPECT(!lease::resolve(Request{}).requested && !lease::resolve(Request{}).effective);
    EXPECT(same(lease::resolve(Request{}).reason, "off"));
    EXPECT(lease::resolve(Request{false, true, true, false}) == lease::Decision{});
    // The incumbent lease and its declines keep their reasons.
    auto d = lease::resolve(Request{true, false, true, false});
    EXPECT(d.requested && d.effective && !d.persistent && same(d.reason, "draft-channel"));
    d = lease::resolve(Request{true, false, false, false});
    EXPECT(d.requested && !d.effective && same(d.reason, "not-distributed"));
    d = lease::resolve(Request{true, false, true, true});
    EXPECT(d.requested && !d.effective && same(d.reason, "task-transport-ownership"));
    // Persistence changes the form of an effective lease only: the declines are the same.
    d = lease::resolve(Request{true, true, true, false});
    EXPECT(d.effective && d.persistent && same(d.reason, "persistent-channel"));
    d = lease::resolve(Request{true, true, true, true});
    EXPECT(!d.effective && !d.persistent && same(d.reason, "task-transport-ownership"));
    d = lease::resolve(Request{true, true, false, false});
    EXPECT(!d.effective && !d.persistent && same(d.reason, "not-distributed"));
    // A task on one rank names the task, as the lease's message always did.
    d = lease::resolve(Request{true, false, false, true});
    EXPECT(!d.effective && same(d.reason, "task-transport-ownership"));
    static_assert(lease::resolve(Request{true, true, true, false}).persistent);
    static_assert(!lease::resolve(Request{false, true, true, false}).effective);
}

const lease::Decision off = lease::resolve({});
const lease::Decision per_run = lease::resolve({true, false, true, false});
const lease::Decision persistent = lease::resolve({true, true, true, false});
const lease::Decision task_run = lease::resolve({true, true, true, true});

void test_off() {
    Transport t;
    Ledger ledger;
    for (int i = 0; i < 3; ++i) EXPECT(!run(ledger, t, off, 5).leased);
    EXPECT(t.violations == 0 && t.made == 0 && t.communicator_exchanges == 15U && t.channel_exchanges == 0U);
    EXPECT(ledger.counters() == lease::Counters{});
    EXPECT(!ledger.leased() && !ledger.resident());
}

void test_per_run() {
    Transport t;
    Ledger ledger;
    Communicator decode{t};
    for (int i = 0; i < 4; ++i) {
        const auto r = run(ledger, t, per_run, 6);
        EXPECT(r.leased && r.channel_id == i);  // a fresh Channel every run
        EXPECT(!ledger.leased() && !ledger.resident() && t.live_channels == 0);
        decode.exchange();  // decode between runs: the communicator owns the transport again
    }
    EXPECT(t.violations == 0 && t.made == 4 && t.destroyed == 4);
    EXPECT((ledger.counters() == lease::Counters{4U, 4U, 0U, 4U, 4U}));
    // The order of one run: the communicator lets go, then the Channel exists, drains, and goes.
    EXPECT(t.log.size() == 16U && t.log[0] == "release" && t.log[1] == "make" && t.log[2] == "drain" && t.log[3] == "destroy");
}

void test_persistent() {
    Transport t;
    Ledger ledger;
    Communicator decode{t};
    for (int i = 0; i < 5; ++i) {
        const auto r = run(ledger, t, persistent, 6);
        EXPECT(r.leased && r.channel_id == 0);  // one Channel for the session
        EXPECT(!ledger.leased() && ledger.resident() && t.live_channels == 1);
        for (int k = 0; k < 3; ++k) decode.exchange();  // the resident Channel is idle: decode progresses alone
    }
    EXPECT(t.violations == 0 && t.made == 1 && t.destroyed == 0);
    EXPECT((ledger.counters() == lease::Counters{5U, 1U, 4U, 5U, 0U}));
    EXPECT(t.channel_exchanges == 30U && t.communicator_exchanges == 15U);
    // Every leased run still has the communicator relinquish first, also on a reused Channel.
    int releases = 0;
    for (const auto& e : t.log) releases += e == "release" ? 1 : 0;
    EXPECT(releases == 5);
    ledger.reset();
    EXPECT(!ledger.resident() && t.live_channels == 0 && t.destroyed == 1 && ledger.counters().discards == 1U);
    ledger.reset();  // nothing resident: nothing to do
    EXPECT(ledger.counters().discards == 1U);
}

void test_unclean_end() {
    Transport t;
    Ledger ledger;
    Communicator decode{t};
    EXPECT(run(ledger, t, persistent, 4).channel_id == 0);
    bool threw = false;
    try {
        (void)run(ledger, t, persistent, 4, 2);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    // The failed run's Channel is gone on both forms (its wire state is unknown) and the lease is back.
    EXPECT(threw && !ledger.leased() && !ledger.resident() && t.live_channels == 0);
    decode.exchange();
    EXPECT(t.violations == 0);
    // The next leased run starts a fresh Channel and persists again.
    EXPECT(run(ledger, t, persistent, 4).channel_id == 1);
    EXPECT(run(ledger, t, persistent, 4).channel_id == 1);
    EXPECT((ledger.counters() == lease::Counters{4U, 2U, 2U, 3U, 1U}));
    EXPECT(t.violations == 0);
    // A failure before any exchange (the Channel is still drained) discards as well: the run did not complete.
    threw = false;
    try {
        (void)run(ledger, t, persistent, 4, 0);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && !ledger.resident());
    EXPECT(run(ledger, t, persistent, 2).leased);
    decode.exchange();
    EXPECT(t.violations == 0);
}

void test_callbacks_throw() {
    Transport t;
    Ledger ledger;
    Communicator communicator{t};
    // The communicator cannot relinquish (an exchange in flight): nothing is made, nothing is leased.
    bool threw = false;
    try {
        (void)ledger.acquire(persistent, [] { throw std::runtime_error("busy"); }, [&] { return std::make_unique<Channel>(t); });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && !ledger.leased() && !ledger.resident() && t.made == 0);
    communicator.exchange();
    EXPECT(t.violations == 0);
    // The Channel cannot be made: not leased either.
    threw = false;
    try {
        (void)ledger.acquire(persistent, [] {}, []() -> std::unique_ptr<Channel> { throw std::runtime_error("no slots"); });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && !ledger.leased() && !ledger.resident());
    threw = false;
    try {
        (void)ledger.acquire(persistent, [] {}, [] { return std::unique_ptr<Channel>(); });
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw && !ledger.leased());
    EXPECT(ledger.counters() == lease::Counters{});
}

void test_misuse() {
    Transport t;
    Ledger ledger;
    Communicator communicator{t};
    Channel* channel = ledger.acquire(persistent, [&] { communicator.release_transport(); }, [&] { return std::make_unique<Channel>(t); });
    EXPECT(channel != nullptr && ledger.leased());
    // One lease at a time, and no teardown under a lease.
    bool threw = false;
    try {
        (void)ledger.acquire(persistent, [] {}, [&] { return std::make_unique<Channel>(t); });
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw);
    threw = false;
    try {
        ledger.reset();
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw && ledger.leased() && ledger.resident());
    channel->exchange();
    channel->drain();
    ledger.yield(true);
    ledger.yield(true);  // a second yield is nothing
    EXPECT(!ledger.leased() && ledger.resident() && ledger.counters().yields == 1U);
    EXPECT(t.violations == 0 && t.made == 1);
}

// Any interleaving of off / per-run / persistent / task runs, failures and decode exchanges keeps one owner.
void test_mixed_sequences() {
    std::mt19937 rng(4141U);
    for (int trial = 0; trial < 400; ++trial) {
        Transport t;
        Ledger ledger;
        Communicator decode{t};
        std::uint64_t acquires = 0;
        for (int step = 0; step < 40; ++step) {
            const auto pick = rng() % 6U;
            if (pick == 0U) {
                decode.exchange();
                continue;
            }
            const auto& decision = pick == 1U ? off : pick == 2U ? per_run : pick == 3U ? task_run : persistent;
            const int exchanges = static_cast<int>(rng() % 5U);
            const int fail_after = rng() % 7U == 0U ? static_cast<int>(rng() % 5U) : -1;
            const bool resident_before = ledger.resident();
            try {
                const auto r = run(ledger, t, decision, exchanges, fail_after);
                EXPECT(r.leased == decision.effective);
                EXPECT(ledger.resident() == (decision.effective ? decision.persistent : resident_before));
            } catch (const std::runtime_error&) {
                if (decision.effective) EXPECT(!ledger.resident());
            }
            acquires += decision.effective ? 1U : 0U;
            EXPECT(!ledger.leased());
            EXPECT(t.live_channels == (ledger.resident() ? 1 : 0));
        }
        const auto& c = ledger.counters();
        EXPECT(c.acquires == acquires);
        EXPECT(c.creates + c.reuses == c.acquires);
        EXPECT(c.creates == static_cast<std::uint64_t>(t.made));
        EXPECT(c.discards == static_cast<std::uint64_t>(t.destroyed));
        EXPECT(c.creates == c.discards + (ledger.resident() ? 1U : 0U));
        EXPECT(c.yields <= c.acquires);
        EXPECT(t.violations == 0);
    }
}

}  // namespace

int main() {
    test_witness();
    test_resolve();
    test_off();
    test_per_run();
    test_persistent();
    test_unclean_end();
    test_callbacks_throw();
    test_misuse();
    test_mixed_sequences();
    if (failures != 0) {
        std::fprintf(stderr, "deepseek41 prefill lease tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("deepseek41 prefill lease tests: PASS");
    return 0;
}
