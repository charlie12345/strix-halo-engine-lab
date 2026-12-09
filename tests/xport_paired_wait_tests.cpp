// Model the TX/RX dependency at two consecutive layer boundaries of a paired
// coupled sampled-MTP verify. The RX poll state machine is the production one.
// Then the replay epoch ring (strix/dist/replay_ring.hpp) and the run-ahead driver of recorded rounds
// (strix/serve/pair_forward_graph.hpp): the ledgers are the production ones, the device and the stream are modelled.
#include "glm/xfer/glm_traits.hpp"
#include "strix/dist/replay_ring.hpp"
#include "strix/serve/pair_forward_graph.hpp"
#include "xport/channel_wait.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <latch>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
namespace x = strix::xport;
using Schedule = strix::glm::xfer::GlmSchedule;

constexpr unsigned kHostDeadlinePolls = 128;
constexpr unsigned kDeviceBudgetPolls = 2 * kHostDeadlinePolls;

struct Flags {
    std::atomic<std::uint64_t> tx{0}, rx{0}, gate{0}, abort{0};
};

struct Poll {
    Flags& flags;
    std::latch* progress = nullptr;
    std::latch* release = nullptr;
    unsigned polls = 0;

    std::uint64_t load_rx() const { return flags.rx.load(std::memory_order_acquire); }
    std::uint64_t load_gate() const { return flags.gate.load(std::memory_order_acquire); }
    bool aborted() const { return flags.abort.load(std::memory_order_acquire) != 0; }
    void release_gate(std::uint64_t seen) { flags.gate.store(seen, std::memory_order_release); }
    bool expired() const { return polls == kDeviceBudgetPolls; }
    void record_abort(std::uint64_t sequence) {
        std::uint64_t expected = 0;
        (void)flags.abort.compare_exchange_strong(expected, sequence);
    }
    void pause_rx() { pause_gate(); }
    void pause_gate() {
        ++polls;
        if (progress != nullptr && polls == kHostDeadlinePolls) {
            // The rank's next TX is absent at the host deadline. Wait here for
            // the progress thread to set the terminal RX word before resuming.
            progress->count_down();
            release->wait();
        }
    }
};

bool paired_verify(unsigned rows, unsigned layer, unsigned delayed_rank, bool missing_rx) {
    // All jobs of the verify are already posted. Start with the completed
    // FFN of layer l-1; the next stream operation that can publish is attn(l).
    constexpr std::uint64_t posted = Schedule::kPerLayer * Schedule::kLayers;
    const std::uint64_t previous = Schedule::kPerLayer * layer;
    const std::uint64_t next = previous + 1;
    const auto bytes = Schedule::row_bytes(rows);
    std::array<Flags, 2> flags;
    std::array<std::uint64_t, 2> received{};
    std::latch tx_posted(2), rx_released(1), progress(2), next_released(1);
    auto stream = [&](unsigned rank) {
        auto& f = flags[rank];
        f.gate.store(previous - 1, std::memory_order_relaxed);
        f.tx.store(previous, std::memory_order_release);
        tx_posted.count_down();
        rx_released.wait();

        // On one rank the resident blocks precede block zero. Model one of
        // them and dispatch block zero only after that block returns.
        const bool first_block = rank != delayed_rank;
        Poll boundary{f, first_block ? nullptr : &progress, first_block ? nullptr : &next_released};
        if (x::wait_rx_lane(previous, true, first_block, boundary)) {
            Poll block_zero{f};
            if (first_block || x::wait_rx_lane(previous, true, true, block_zero))
                f.tx.store(next, std::memory_order_release);
        }
        if (boundary.polls < kHostDeadlinePolls) progress.count_down();

        next_released.wait();
        Poll attention{f};
        if (x::wait_rx_lane(next, true, true, attention)) received[rank] = next;
    };
    std::jthread rank0(stream, 0U), rank1(stream, 1U);

    tx_posted.wait();
    for (unsigned rank = 0; rank < flags.size(); ++rank)
        if (!missing_rx || rank != delayed_rank) flags[rank].rx.store(previous, std::memory_order_release);
    rx_released.count_down();

    progress.wait();
    // The pair only completes the next rendezvous if both producers arrived.
    const auto local_tx = flags[delayed_rank].tx.load(std::memory_order_acquire);
    const auto peer_tx = flags[1U - delayed_rank].tx.load(std::memory_order_acquire);
    const auto local_rx = flags[delayed_rank].rx.load(std::memory_order_acquire);
    const bool forwarded = local_tx == next && peer_tx == next;
    for (auto& f : flags) f.rx.store(forwarded ? next : x::kTerminalRx, std::memory_order_release);
    next_released.count_down();
    rank0.join();
    rank1.join();

    const auto abort = flags[delayed_rank].abort.load();
    const auto expected_rx = missing_rx ? 0 : next;
    const bool result = forwarded == !missing_rx && abort == 0 && local_rx == (missing_rx ? 0 : previous) &&
                        received[0] == expected_rx && received[1] == expected_rx;
    std::printf("%s: %s rows=%u bytes=%zu rank=%u posted=%llu prior=%llu next=%llu"
                " rx_before_abort=%llu local_tx=%llu peer_tx=%llu device_abort=%llu\n",
                result ? "PASS" : "FAIL", missing_rx ? "host abort" : "coupled verify", rows, bytes, delayed_rank,
                static_cast<unsigned long long>(posted), static_cast<unsigned long long>(previous),
                static_cast<unsigned long long>(next), static_cast<unsigned long long>(local_rx),
                static_cast<unsigned long long>(local_tx),
                static_cast<unsigned long long>(peer_tx), static_cast<unsigned long long>(abort));
    return result;
}

bool device_budget() {
    Flags flags;
    Poll first{flags};
    Poll second{flags};
    return !x::wait_rx_lane(7, true, false, first) &&
           !x::wait_rx_lane(8, true, true, second) &&
           flags.abort.load() == 7 && flags.gate.load() == x::kTerminalRx;
}

// ---- Replay epoch ring ----

namespace d = strix::dist;

template<class Error, class Call>
bool throws(Call&& call) {
    try {
        call();
    } catch (const Error&) {
        return true;
    }
    return false;
}

// The ledger alone: admission, epoch numbers, the word of each epoch, completion.
bool ring_ledger() {
    static_assert(d::kReplayRingEpochs == 4 && d::kReplayRunAhead == 2);
    static_assert(d::replay_ring_word(32, 0) == 32 && d::replay_ring_word(32, 1) == 40 && d::replay_ring_word(32, 2) == 48);
    static_assert(d::replay_ring_word(32, 3) == 56 && d::replay_ring_word(32, 4) == 32 && d::replay_ring_word(32, 7) == 56);
    // GLM 91, DeepSeek 81 and MiniMax 122 messages per step: four epochs with their seals fit 512 jobs; a longer
    // step grows the queue.
    static_assert(d::replay_job_capacity(91) == 512 && d::replay_job_capacity(122) == 512 && d::replay_job_capacity(245) == 984);
    using State = d::ReplayRing::State;
    bool ok = true;
    d::ReplayRing ring;
    ok &= ring.can_prepare(0) && ring.outstanding(0) == 0 && ring.launched() == 0 && !ring.prepared();
    ok &= throws<std::logic_error>([&] { ring.launch(1); });       // nothing prepared
    const auto e0 = ring.prepare(0, 91, 0);
    ok &= e0.id == 0 && e0.base == 0 && e0.messages == 91 && ring.prepared() && ring.slot(0).state == State::prepared;
    ok &= !ring.can_prepare(0);                                    // one base is half published
    ok &= throws<std::logic_error>([&] { (void)ring.prepare(91, 91, 0); });
    ring.launch(92);                                               // 91 payloads and the seal
    ok &= ring.launched() == 1 && ring.outstanding(0) == 1 && ring.outstanding(91) == 1 && ring.outstanding(92) == 0;
    ok &= ring.slot(0).state == State::launched && ring.slot(0).end_job == 92;
    const auto e1 = ring.prepare(91, 91, 0);                       // epoch 0 still runs: the second epoch is admitted
    ring.launch(184);
    ok &= e1.id == 1 && ring.outstanding(0) == 2 && !ring.can_prepare(0) && !ring.can_prepare(91);
    ok &= throws<std::logic_error>([&] { (void)ring.prepare(182, 91, 91); });  // a third epoch in flight is refused
    ok &= ring.can_prepare(92) && ring.outstanding(92) == 1;       // epoch 0 complete
    // A prepared round that is never launched keeps its epoch number: the device did not count it.
    const auto abandoned = ring.prepare(182, 91, 92);
    ring.abandon();
    ok &= abandoned.id == 2 && !ring.prepared() && ring.launched() == 2 && ring.slot(2).state == State::free;
    const auto e2 = ring.prepare(182, 91, 92);
    ring.launch(276);
    ok &= e2.id == 2 && ring.outstanding(92) == 2 && ring.outstanding(184) == 1;
    // Around the ring: epoch 4 takes the word of epoch 0, which completed long before.
    std::uint64_t jobs = 276, base = 273;
    for (std::uint64_t id = 3; id < 11; ++id) {
        const auto e = ring.prepare(base, 91, jobs);
        ok &= e.id == id && d::replay_ring_word(32, e.id) == 32 + 8 * (id % 4);
        jobs += 92;
        base += 91;
        ring.launch(jobs);
        ok &= ring.outstanding(jobs - 92) == 1 && ring.outstanding(jobs) == 0;
    }
    std::printf("%s: replay ring ledger (admission, abandon, 4-word wrap, 2 epochs in flight)\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Host model of the channel's replay protocol: the host-mapped base words, the device's base and epoch words in
// stream order, the progress worker's completion count.
struct ReplayModel {
    static constexpr std::size_t kFirst = 32;
    struct Launch {
        std::uint64_t base = 0, messages = 0;
    };
    explicit ReplayModel(bool ring_words) : ring_(ring_words) {}

    // Host: Channel::prepare_replay / submit_replay.
    bool prepare(std::uint64_t messages) {
        const auto completed = done.load(std::memory_order_acquire);
        if (!ledger.can_prepare(completed)) return false;
        const auto epoch = ledger.prepare(next, messages, completed);
        mapped[word(epoch.id)].store(next, std::memory_order_release);
        return true;
    }
    Launch submit(std::uint64_t messages) {
        const Launch launch{next, messages};
        next += messages;
        jobs_posted += messages + 1U;  // the round's messages and its seal
        ledger.launch(jobs_posted);
        return launch;
    }
    // Device and progress worker: the load node of the launched round, its messages, their completion.
    void run(const Launch& launch) {
        const std::uint64_t epoch = device_epoch++;
        device_base = mapped[word(epoch)].load(std::memory_order_acquire);
        for (std::uint64_t k = 1; k <= launch.messages; ++k)
            if (device_base + k != launch.base + k) ++mismatches;  // the TX flag value against the posted job's sequence
        done.fetch_add(launch.messages + 1U, std::memory_order_release);
    }
    [[nodiscard]] std::size_t word(std::uint64_t epoch) const { return ring_ ? d::replay_ring_word(kFirst, epoch) : kFirst; }

    bool ring_;  // false: the former single base word
    std::array<std::atomic<std::uint64_t>, 64> mapped{};
    std::uint64_t device_base = 0, device_epoch = 0, mismatches = 0;
    d::ReplayRing ledger;
    std::uint64_t next = 0, jobs_posted = 0;
    std::atomic<std::uint64_t> done{0};
};

// Two rounds published before the device runs the first one: with the ring each reads its own base; with one word
// the first round reads the second round's base (the defect that forced a host wait per round).
bool ring_run_ahead() {
    bool ok = true;
    for (const bool ring : {true, false}) {
        ReplayModel model(ring);
        std::deque<ReplayModel::Launch> stream;
        for (unsigned round = 0; round < 2; ++round) {
            ok &= model.prepare(91);
            stream.push_back(model.submit(91));
        }
        ok &= !model.prepare(91) && model.ledger.outstanding(model.done.load()) == 2;  // the third waits for a completion
        model.run(stream.front());
        stream.pop_front();
        ok &= model.prepare(91);                                                        // epoch 0 complete: epoch 2 admitted
        stream.push_back(model.submit(91));
        while (!stream.empty()) {
            model.run(stream.front());
            stream.pop_front();
        }
        ok &= ring ? model.mismatches == 0 : model.mismatches != 0;
        ok &= model.device_epoch == 3 && model.ledger.outstanding(model.done.load()) == 0;
    }
    std::printf("%s: two epochs published ahead (ring: every base read; single word: clobbered)\n", ok ? "PASS" : "FAIL");
    return ok;
}

// 10000 rounds, the host launching as far ahead as the ledger admits while a device thread runs them in order.
bool ring_stress() {
    constexpr unsigned kRounds = 10000;
    ReplayModel model(true);
    std::mutex mutex;
    std::deque<ReplayModel::Launch> stream;
    std::atomic<bool> closed{false};
    unsigned max_in_flight = 0, refused = 0;
    std::jthread device([&] {
        unsigned ran = 0;
        for (;;) {
            std::optional<ReplayModel::Launch> launch;
            {
                const std::lock_guard<std::mutex> lock(mutex);
                if (!stream.empty()) {
                    launch = stream.front();
                    stream.pop_front();
                }
            }
            if (launch) {
                if (++ran % 7U == 0) std::this_thread::yield();  // the device falls behind now and then
                model.run(*launch);
            } else if (closed.load(std::memory_order_acquire)) {
                return;
            } else {
                std::this_thread::yield();
            }
        }
    });
    for (unsigned round = 0; round < kRounds; ++round) {
        const std::uint64_t messages = 81U + round % 42U;  // 81..122 messages per round
        while (!model.prepare(messages)) {
            ++refused;
            std::this_thread::yield();
        }
        const auto launch = model.submit(messages);
        const unsigned in_flight = model.ledger.outstanding(model.done.load(std::memory_order_acquire));
        if (in_flight > max_in_flight) max_in_flight = in_flight;
        const std::lock_guard<std::mutex> lock(mutex);
        stream.push_back(launch);
    }
    closed.store(true, std::memory_order_release);
    device.join();
    const bool ok = model.mismatches == 0 && model.device_epoch == kRounds && model.ledger.launched() == kRounds &&
                    model.ledger.outstanding(model.done.load()) == 0 && max_in_flight <= d::kReplayRunAhead;
    std::printf("%s: %u rounds run ahead: sequence mismatches=%llu max in flight=%u host waits=%u\n", ok ? "PASS" : "FAIL",
                kRounds, static_cast<unsigned long long>(model.mismatches), max_in_flight, refused);
    return ok;
}

// ---- Run-ahead driver of recorded rounds ----

namespace sv = strix::serve;

struct ModelGraph {
    using KeyType = unsigned;
    struct Round {
        std::uint64_t wire = 0;
        std::uint64_t producer_publications = 0;
    };
    template <class Record, class Prepare, class Submit>
    bool try_run(const KeyType& key, int, Record&& record, Prepare&& prepare, Submit&& submit) {
        if (!recorded_ || key_ != key) {  // record without executing, publish on every use, then launch once
            record(round_);
            recorded_ = true;
            key_ = key;
            ++instantiations_;
        }
        if (!prepare(round_)) return false;
        submit(round_);
        ++runs_;
        return true;
    }
    [[nodiscard]] unsigned instantiations() const noexcept { return instantiations_; }
    [[nodiscard]] std::uint64_t runs() const noexcept { return runs_; }

    Round round_;
    KeyType key_ = 0;
    bool recorded_ = false;
    unsigned instantiations_ = 0;
    std::uint64_t runs_ = 0;
};

struct ModelExchange {
    ReplayModel model{true};
    std::deque<ReplayModel::Launch> stream;
    bool decline = false;
    [[nodiscard]] std::optional<unsigned> forward_replay_phase(int) const { return 0U; }
    [[nodiscard]] unsigned reduction_messages(unsigned) const { return 1U; }
    template <class Work>
    void record_forward(std::uint64_t& wire, unsigned messages, Work&& work) {
        wire = messages;
        work();
    }
    [[nodiscard]] bool prepare_forward(const std::uint64_t& wire, unsigned messages) {
        return !decline && wire == messages && model.prepare(messages);
    }
    void submit_forward(const std::uint64_t& wire, unsigned) { stream.push_back(model.submit(wire)); }
    void fail_forward() {}
    // The owner's late retirement: the oldest launched round completes on the device.
    void complete_oldest() {
        model.run(stream.front());
        stream.pop_front();
    }
};

bool forward_run_ahead() {
    using Epochs = sv::PairForwardEpochs<unsigned>;
    using State = Epochs::State;
    static_assert(sv::kPairForwardEpochs == 4 && sv::kPairForwardRunAhead == 2);
    bool ok = true;
    {   // the ledger: launched -> retired in launch order, two in flight at most, slots reused four launches later
        Epochs epochs;
        ok &= epochs.can_launch() && epochs.in_flight() == 0 && epochs.oldest() == nullptr && epochs.state(0) == State::empty;
        ok &= throws<std::logic_error>([&] { (void)epochs.retire(); });
        const sv::PairForwardStep step{4, 45, true, false};
        ok &= epochs.launch(step, 100U) == 0 && epochs.launch(step, 101U) == 1;
        ok &= !epochs.can_launch() && epochs.in_flight() == 2 && epochs.oldest()->token == 100U;
        ok &= epochs.state(0) == State::launched && epochs.state(1) == State::launched && epochs.state(2) == State::empty;
        ok &= throws<std::logic_error>([&] { (void)epochs.launch(step, 102U); });
        const auto first = epochs.retire();
        ok &= first.id == 0 && first.token == 100U && first.state == State::retired && first.step.rows == 4 && first.step.layers == 45;
        ok &= epochs.state(0) == State::retired && epochs.can_launch() && epochs.oldest()->token == 101U;
        for (unsigned id = 2; id < 9; ++id) {
            ok &= epochs.launch(step, 100U + id) == id && epochs.in_flight() == 2;
            ok &= epochs.retire().token == 100U + id - 1U && epochs.state(id - 1U) == State::retired;
        }
        ok &= epochs.launched() == 9 && epochs.retired() == 8 && epochs.retire().token == 108U && epochs.in_flight() == 0;
    }

    ModelGraph graph;
    ModelExchange exchange;
    Epochs epochs;
    const sv::ForwardGraphDiagnostics diagnostics{};
    const sv::DecodeGraphStats stats("model", 0);
    float storage[2] = {};
    float* residual = &storage[0];
    float* other = &storage[1];
    unsigned layer = 0, recordings = 0, enqueued = 0, max_in_flight = 0;
    std::uint64_t publications = 0;
    std::vector<unsigned> harvested;
    const sv::PairForwardStep step{1, 45, true, false};
    const auto harvest = [&](const Epochs::Epoch& epoch) {
        exchange.complete_oldest();
        harvested.push_back(epoch.token);
    };
    const auto run = [&](unsigned token) {
        return sv::run_pair_forward_ahead(
            graph, exchange, 0, diagnostics, step, sv::PairForwardState{residual, other, layer, publications}, stats, epochs, token,
            [] { return true; }, [](unsigned& key, unsigned phase) { key = phase; return true; },
            [&](bool on) { recordings += on ? 1U : 0U; },
            [&] { ++enqueued; publications += 90; layer = 44; std::swap(residual, other); }, [&] { publications += 1; }, harvest);
    };
    constexpr unsigned kSteps = 1000;
    for (unsigned token = 0; token < kSteps; ++token) {
        ok &= run(token);
        if (epochs.in_flight() > max_in_flight) max_in_flight = epochs.in_flight();
        // Launched without waiting for the previous round: only the round two steps back had to be complete.
        ok &= harvested.size() == (token == 0 ? 0U : token - 1U) && layer == 44;
    }
    ok &= max_in_flight == 2 && exchange.model.mismatches == 0 && exchange.stream.size() == 2;
    // A step that cannot run as a recorded round launches nothing: the owner retires the rounds in flight and runs
    // it eagerly.
    exchange.decline = true;
    const auto before = epochs.launched();
    ok &= !run(kSteps) && epochs.launched() == before && epochs.in_flight() == 1;
    exchange.decline = false;
    sv::retire_pair_forward(epochs, harvest);
    ok &= epochs.in_flight() == 0 && harvested.size() == kSteps && exchange.stream.empty();
    for (unsigned token = 0; token < kSteps; ++token) ok &= harvested[token] == token;  // retired in launch order
    // One recording served every step; the host cursor of the recording run was restored and replays add its count.
    ok &= graph.instantiations() == 1 && graph.runs() == kSteps && recordings == 1 && enqueued == 1;
    ok &= residual == &storage[0] && publications == 91ULL * kSteps && exchange.model.device_epoch == kSteps;
    std::printf("%s: %u recorded rounds launched one ahead (max in flight=%u, retired in order, mismatches=%llu)\n",
                ok ? "PASS" : "FAIL", kSteps, max_in_flight, static_cast<unsigned long long>(exchange.model.mismatches));
    return ok;
}

}  // namespace

int main() {
    const bool ledger = ring_ledger();
    const bool ahead = ring_run_ahead();
    const bool stress = ring_stress();
    const bool forward = forward_run_ahead();
    if (!(ledger && ahead && stress && forward)) return 1;
    const bool rows3 = paired_verify(3, 20, 1, false);
    const bool rows4 = paired_verify(4, 6, 0, false);
    const bool host_abort = paired_verify(4, 6, 0, true);
    const bool budget = device_budget();
    std::printf("%s: device budget records the first failure and rejects later RX\n", budget ? "PASS" : "FAIL");
    return rows3 && rows4 && host_abort && budget ? 0 : 1;
}
