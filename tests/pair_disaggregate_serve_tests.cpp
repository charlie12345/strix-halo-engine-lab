// --pair-mode=disaggregate serving contract (include/strix/pair/disaggregate_serve.hpp) and its pair-mode admission
// (include/strix/pair/mode.hpp): executor admission and refusal text, the effective-config receipt, the per-request
// route (paired, below the pair rule, prefix-cache hit), request framing between jobs, local requests that never
// touch the link, keepalive, clean shutdown and abort symmetry when either rank fails inside a job.
// Host only: two threads over an in-process byte link.

#include "strix/pair/disaggregate_serve.hpp"
#include "strix/pair/mode.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace pd = strix::pair::disaggregate;
namespace pair = strix::pair;
namespace dp = strix::deploy;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}
bool contains(std::string_view text, std::string_view needle) { return text.find(needle) != std::string_view::npos; }

// Ordered duplex messages; abort() wakes both ends with the cause, as a link abort does.
struct Wire {
    std::mutex mutex;
    std::condition_variable cv;
    std::array<std::deque<std::vector<std::byte>>, 2> queue;  // queue[r]: messages sent by rank r
    std::string aborted;
    std::array<std::uint64_t, 2> sends{};

    void send(unsigned rank, std::span<const std::byte> bytes) {
        std::lock_guard lock(mutex);
        if (!aborted.empty()) throw std::runtime_error("link aborted: " + aborted);
        queue[rank].emplace_back(bytes.begin(), bytes.end());
        ++sends[rank];
        cv.notify_all();
    }
    void receive(unsigned rank, std::span<std::byte> bytes) {
        std::unique_lock lock(mutex);
        auto& pending = queue[1U - rank];
        cv.wait(lock, [&] { return !aborted.empty() || !pending.empty(); });
        if (pending.empty()) throw std::runtime_error("link aborted: " + aborted);
        if (pending.front().size() != bytes.size()) throw std::runtime_error("message size mismatch");
        std::copy(pending.front().begin(), pending.front().end(), bytes.begin());
        pending.pop_front();
    }
    void abort(const std::string& why) {
        std::lock_guard lock(mutex);
        if (aborted.empty()) aborted = why.empty() ? "aborted" : why;
        cv.notify_all();
    }
    pd::Link link(unsigned rank, std::atomic<unsigned>* aborts = nullptr) {
        return {[this, rank](std::span<const std::byte> b) { send(rank, b); },
                [this, rank](std::span<std::byte> b) { receive(rank, b); },
                [this, aborts](const std::string& why) { if (aborts) ++*aborts; abort(why); }};
    }
    std::uint64_t sent(unsigned rank) {
        std::lock_guard lock(mutex);
        return sends[rank];
    }
};

// Pair rule of the fixture: pair prompts of at least 8 rows, all of them.
const pd::PairRule rule = [](std::uint64_t rows) {
    return rows >= 8U ? pd::PairRows{rows, "pipeline-fixture"} : pd::PairRows{0U, "single-short"};
};
const pd::Limits limits{64, 100};

std::vector<std::uint32_t> prompt_of(std::uint32_t rows, std::uint32_t seed) {
    std::vector<std::uint32_t> p(rows);
    for (std::uint32_t i = 0; i < rows; ++i) p[i] = static_cast<std::uint32_t>((seed + i) % limits.vocab);
    return p;
}

// One "handoff" message (the peer's state) after the job frame, so the test sees the paired exchange on the link.
struct Fixture {
    Wire wire;
    std::atomic<unsigned> coordinator_aborts{0}, peer_aborts{0};
    std::vector<std::vector<std::uint32_t>> peer_prompts;
    std::vector<std::pair<std::size_t, pd::Route>> coordinator_prefills;
    std::uint64_t decodes = 0;
    bool fail_peer_on_second = false, fail_coordinator_on_second = false;
    std::optional<std::uint64_t> served;
    std::exception_ptr peer_error;
    std::thread peer_thread;
    std::optional<pd::Coordinator> coordinator;

    Fixture() {
        coordinator.emplace(wire.link(0, &coordinator_aborts), limits, rule,
            [this](std::span<const std::uint32_t> prompt, const pd::RouteDecision& route) -> std::uint32_t {
                coordinator_prefills.emplace_back(prompt.size(), route.route);
                if (route.route == pd::Route::paired) {
                    if (fail_coordinator_on_second && coordinator_prefills.size() == 2U)
                        throw std::runtime_error("rank 0 device failure");
                    std::uint64_t state = 0;
                    wire.receive(0, std::as_writable_bytes(std::span(&state, 1)));
                    return static_cast<std::uint32_t>(state % limits.vocab);
                }
                return prompt.back();
            },
            [this](std::uint32_t token) { ++decodes; return static_cast<std::uint32_t>((token + 1U) % limits.vocab); });
        peer_thread = std::thread([this] {
            try {
                pd::Peer peer(wire.link(1, &peer_aborts), limits, [this](std::span<const std::uint32_t> prompt, std::uint64_t paired) {
                    if (paired != prompt.size()) throw std::runtime_error("paired rows differ from the rule");
                    peer_prompts.emplace_back(prompt.begin(), prompt.end());
                    if (fail_peer_on_second && peer_prompts.size() == 2U) throw std::runtime_error("rank 1 device failure");
                    const std::uint64_t state = prompt.back() + 7U;
                    wire.send(1, std::as_bytes(std::span(&state, 1)));
                });
                served = peer.serve();
            } catch (...) { peer_error = std::current_exception(); }
        });
    }
    ~Fixture() {
        if (peer_thread.joinable()) {
            wire.abort("fixture teardown");
            peer_thread.join();
        }
    }
    void join() { peer_thread.join(); }
    std::vector<std::uint32_t> run(std::span<const std::uint32_t> prompt, std::uint64_t cached, std::uint64_t budget,
                                   pd::Coordinator::Outcome* outcome = nullptr) {
        std::vector<std::uint32_t> tokens;
        auto o = coordinator->request(prompt, cached, [&](std::uint32_t t) { tokens.push_back(t); return tokens.size() < budget; });
        if (outcome) *outcome = o;
        return tokens;
    }
};

void admission_and_receipt() {
    // Executor admission: the first unmet requirement is the refusal, in order.
    const pd::Requirement none[] = {{true, "a"}, {true, "b"}};
    check(pd::executor_refusal(none).empty(), "all requirements met");
    const pd::Requirement mtp[] = {{true, "http"}, {false, "HTTP disaggregate decodes target-only; pass --no-mtp"}, {false, "slots"}};
    check(pd::executor_refusal(mtp) == "HTTP disaggregate decodes target-only; pass --no-mtp", "first unmet requirement named");

    std::vector<dp::DeviceFacts> devices(2);
    for (auto& d : devices) { d.mem_total_bytes = 128ULL << 30; d.mem_free_bytes = 120ULL << 30; d.source = "fixture"; }
    pair::ModeInventory inventory;
    inventory.whole = [](unsigned) { dp::Footprint f; f.weights = 40ULL << 30; f.kv_total = 4ULL << 30; return f; };
    inventory.replica_bound = true;
    // Unbound without a reason keeps the historical text (DeepSeek and every engine without the executor).
    auto d = pair::resolve_mode(pair::StartupMode::disaggregate, devices, 32768, 1, 1ULL << 30, inventory);
    check(!d.effective && d.reason == "disaggregate executor unavailable", "unbound handoff keeps its reason");
    // Unbound with the binding's refusal: inspection and both live ranks name what to change.
    pair::name_unbound_handoff(d, pd::executor_refusal(mtp));
    check(!d.effective && d.reason == "disaggregate executor unavailable: HTTP disaggregate decodes target-only; pass --no-mtp",
          "refusal carried into the decision: " + d.reason);
    check(pair::inspection_status(d) == 2, "refused handoff inspection exits 2");
    // Bound: both whole footprints fit; naming a refusal never touches an admitted or another mode's decision.
    inventory.disaggregate_bound = true;
    d = pair::resolve_mode(pair::StartupMode::disaggregate, devices, 32768, 1, 1ULL << 30, inventory);
    pair::name_unbound_handoff(d, "ignored");
    check(d.effective == pair::StartupMode::disaggregate && d.reason == "both handoff participants fit", "bound handoff admitted");
    auto split = pair::resolve_mode(pair::StartupMode::split, devices, 32768, 1, 1ULL << 30, inventory);
    const auto split_reason = split.reason;
    pair::name_unbound_handoff(split, "ignored");
    check(split.reason == split_reason, "another mode's refusal is unchanged");
    check(pair::inspection_status(d) == 0, "admitted handoff inspection exits 0");
    const auto json = pair::mode_json(d).dump();
    check(contains(json, R"("requested":"disaggregate")") && contains(json, R"("effective":"disaggregate")") &&
          contains(json, R"("role":"handoff-decode")") && contains(json, R"("role":"handoff-prefill")"),
          "effective-config receipt names both handoff roles: " + json);
    // A node that cannot hold the whole model refuses the handoff (never lowers context or slots).
    devices[1].mem_free_bytes = 20ULL << 30;
    d = pair::resolve_mode(pair::StartupMode::disaggregate, devices, 32768, 1, 1ULL << 30, inventory);
    check(!d.effective && d.reason == "disaggregate requires the whole model to fit on both nodes" && d.context == 32768 && d.slots == 1,
          "handoff needs both whole footprints");
    // The other modes are unchanged by a bound handoff executor.
    devices[1].mem_free_bytes = 120ULL << 30;
    check(pair::resolve_mode(pair::StartupMode::automatic, devices, 32768, 1, 1ULL << 30, inventory).effective == pair::StartupMode::replica,
          "auto still resolves replica");
    check(pair::resolve_mode(pair::StartupMode::replica, devices, 32768, 1, 1ULL << 30, inventory).effective == pair::StartupMode::replica,
          "replica unchanged");
    check(!pair::resolve_mode(pair::StartupMode::split, devices, 32768, 1, 1ULL << 30, inventory).effective, "split unchanged");
}

void routes() {
    auto d = pd::choose_route(4, 0, rule);
    check(d.route == pd::Route::local && d.reason == "single-short" && d.paired_rows == 0, "below the pair rule is local");
    d = pd::choose_route(16, 0, rule);
    check(d.route == pd::Route::paired && d.paired_rows == 16 && d.reason == "pipeline-fixture", "admitted prompt is paired");
    d = pd::choose_route(16, 8, rule);
    check(d.route == pd::Route::local && d.reason == "prefix-cache-hit", "cache hit is local");
    d = pd::choose_route(16, 0, {});
    check(d.route == pd::Route::local && d.reason == "no-pair-rule", "no rule is local");
    d = pd::choose_route(16, 0, [](std::uint64_t) { return pd::PairRows{32, "bad"}; });
    check(d.route == pd::Route::local, "a rule pairing more rows than the prompt is local");
    check(pd::accepts_prompt(prompt_of(8, 0), limits) && !pd::accepts_prompt({}, limits) &&
          !pd::accepts_prompt(prompt_of(64, 0), limits) && !pd::accepts_prompt(std::vector<std::uint32_t>{100}, limits),
          "prompt admission: non-empty, below context, inside the vocabulary");
}

void framing_local_and_shutdown() {
    Fixture f;
    // Local prompts (below the rule, and a cache hit) run on rank 0 and never write to the link.
    const auto short_prompt = prompt_of(4, 3);
    auto tokens = f.run(short_prompt, 0, 3);
    check(tokens == std::vector<std::uint32_t>{6, 7, 8} && f.decodes == 2, "local request decodes on rank 0");
    const auto long_prompt = prompt_of(16, 5);
    pd::Coordinator::Outcome outcome;
    tokens = f.run(long_prompt, 12, 1, &outcome);
    check(outcome.route.route == pd::Route::local && outcome.route.reason == "prefix-cache-hit" && tokens.size() == 1,
          "cache hit stays local");
    check(f.wire.sent(0) == 0, "local requests leave the link untouched");
    // Paired requests: the job frame and prompt reach the peer, its handoff reaches rank 0, the peer acknowledges.
    tokens = f.run(long_prompt, 0, 4, &outcome);
    check(outcome.route.route == pd::Route::paired && outcome.position == 19 && outcome.generated == 4, "paired request");
    check(tokens.front() == (long_prompt.back() + 7U) % limits.vocab, "first token from the handed-off state");
    f.coordinator->keepalive();
    const auto second = prompt_of(9, 11);
    tokens = f.run(second, 0, 2);
    tokens = f.run(short_prompt, 0, 1);  // a local request between paired jobs
    tokens = f.run(prompt_of(40, 1), 0, 1);
    check(f.coordinator->counters().paired == 3 && f.coordinator->counters().local == 3, "route counters");
    // Context bound: a prompt one row short of the context emits one token and stops without a decode.
    const auto before = f.decodes;
    tokens = f.run(prompt_of(63, 2), 0, 10, &outcome);
    check(tokens.size() == 2 && outcome.position == 64 && f.decodes == before + 1, "context bound stops at the last row");
    f.coordinator->shutdown();
    f.coordinator->shutdown();  // idempotent
    f.join();
    check(!f.peer_error && f.served == 4, "peer returns after a clean shutdown with every job served");
    check(f.peer_prompts.size() == 4 && f.peer_prompts[0] == long_prompt && f.peer_prompts[1] == second, "peer saw the exact prompts");
    check(f.coordinator_aborts == 0 && f.peer_aborts == 0, "no abort on a clean run");
    // A prompt outside the limits is refused before any route.
    bool refused = false;
    try { (void)f.run(prompt_of(64, 0), 0, 1); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "prompt that fills the context refused");
    // After shutdown a pairable prompt runs locally.
    tokens = f.run(long_prompt, 0, 1, &outcome);
    check(outcome.route.route == pd::Route::local && outcome.route.reason == "pair-closed", "closed pair routes locally");
}

void peer_failure() {
    Fixture f;
    f.fail_peer_on_second = true;
    (void)f.run(prompt_of(16, 1), 0, 1);
    bool failed = false;
    try { (void)f.run(prompt_of(16, 2), 0, 1); } catch (const std::exception& e) { failed = contains(e.what(), "aborted"); }
    f.join();
    check(failed, "rank 0 stops with the peer's cause");
    check(f.peer_error != nullptr && f.peer_aborts >= 1, "peer aborted the link and ended with its failure");
    check(f.coordinator_aborts >= 1, "rank 0 aborted the link too (symmetric)");
    check(!f.coordinator->lost().empty() && f.coordinator->counters().failed == 1, "coordinator records the lost pair");
    // The listener keeps serving: pairable prompts run locally, keepalive and shutdown do not touch the dead link.
    pd::Coordinator::Outcome outcome;
    auto tokens = f.run(prompt_of(16, 3), 0, 2, &outcome);
    check(outcome.route.route == pd::Route::local && outcome.route.reason == "pair-link-lost" && tokens.size() == 2,
          "lost pair degrades to local routing");
    f.coordinator->keepalive();
    f.coordinator->shutdown();
}

void coordinator_failure() {
    Fixture f;
    f.fail_coordinator_on_second = true;
    (void)f.run(prompt_of(16, 1), 0, 1);
    bool failed = false;
    try { (void)f.run(prompt_of(16, 2), 0, 1); } catch (const std::exception& e) { failed = contains(e.what(), "rank 0 device failure"); }
    f.join();  // the peer must not hang: rank 0's abort ends its pending I/O
    check(failed && f.coordinator_aborts >= 1, "rank 0 failure aborts the link");
    check(f.peer_error != nullptr, "peer stops with a cause instead of waiting");
}

void keepalive_failure() {
    Fixture f;
    f.coordinator->keepalive();  // healthy: an idle frame the peer skips
    (void)f.run(prompt_of(16, 1), 0, 1);
    f.wire.abort("link dropped while idle");
    f.join();  // the peer ends with the cause
    bool failed = false;
    try { f.coordinator->keepalive(); } catch (const std::exception&) { failed = true; }
    check(failed && f.coordinator_aborts >= 1 && !f.coordinator->lost().empty(), "failed keepalive takes the pair out of service");
    check(f.peer_error != nullptr && f.served == std::nullopt, "peer stopped by the dropped link");
    f.coordinator->keepalive();  // no-op once lost
    pd::Coordinator::Outcome outcome;
    (void)f.run(prompt_of(16, 2), 0, 1, &outcome);
    check(outcome.route.route == pd::Route::local && outcome.route.reason == "pair-link-lost", "local after a failed keepalive");
}

void protocol_errors() {
    // A peer that receives a done frame, a bad sequence or a wrong hash aborts with a protocol error.
    const auto expect_peer_error = [](const std::function<void(Wire&)>& script, std::string_view needle, const std::string& what) {
        Wire wire;
        std::atomic<unsigned> aborts{0};
        pd::Peer peer(wire.link(1, &aborts), limits, [](std::span<const std::uint32_t>, std::uint64_t) {});
        script(wire);
        bool ok = false;
        try { (void)peer.serve(); } catch (const std::exception& e) { ok = contains(e.what(), needle); }
        check(ok && aborts >= 1, what);
    };
    const auto frame = [](pd::FrameKind kind, std::uint64_t seq, std::uint64_t rows = 0, std::uint64_t hash = 0, std::uint64_t paired = 0) {
        pd::Frame f{pd::frame_magic, static_cast<std::uint64_t>(kind), seq, rows, hash, paired, 0, 0};
        return f;
    };
    expect_peer_error([&](Wire& w) {
        auto f = frame(pd::FrameKind::done, 0);
        w.send(0, std::as_bytes(std::span(&f, 1)));
    }, "acknowledgement", "done frame refused on the peer");
    expect_peer_error([&](Wire& w) {
        auto f = frame(pd::FrameKind::job, 2, 8, 0, 8);
        w.send(0, std::as_bytes(std::span(&f, 1)));
    }, "out-of-order", "skipped job sequence refused");
    expect_peer_error([&](Wire& w) {
        const auto p = prompt_of(8, 0);
        auto f = frame(pd::FrameKind::job, 1, 8, pd::prompt_hash(p) ^ 1U, 8);
        w.send(0, std::as_bytes(std::span(&f, 1)));
        w.send(0, std::as_bytes(std::span(p)));
    }, "hash", "prompt hash mismatch refused");
    expect_peer_error([&](Wire& w) {
        auto f = frame(pd::FrameKind::job, 1, 64, 0, 64);
        w.send(0, std::as_bytes(std::span(&f, 1)));
    }, "context", "job outside the context refused");
    expect_peer_error([&](Wire& w) {
        auto f = frame(pd::FrameKind::idle, 0);
        f.magic ^= 1U;
        w.send(0, std::as_bytes(std::span(&f, 1)));
    }, "magic", "bad magic refused");
    // A lost link while idle ends the peer with the cause (never a hang).
    expect_peer_error([&](Wire& w) { w.abort("rank 0 exited"); }, "rank 0 exited", "closed link ends the peer");
}

} // namespace

int main() {
    try {
        admission_and_receipt();
        routes();
        framing_local_and_shutdown();
        peer_failure();
        coordinator_failure();
        keepalive_failure();
        protocol_errors();
    } catch (const std::exception& e) {
        std::cerr << "pair_disaggregate_serve_tests: " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "pair disaggregate serve: admission, receipt, routes, framing, keepalive, shutdown and abort symmetry passed\n";
    return 0;
}
