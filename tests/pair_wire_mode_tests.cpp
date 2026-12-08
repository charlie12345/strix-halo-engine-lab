// Pair prefill wire-mode agreement and serialized link abort (include/strix/pair/wire_mode.hpp).
// 1. Both ranks run agree_wire_mode at the same point; any difference in form, map, frames or the fixed-tile contract fails
//    on BOTH ranks (no rank waits for a seam header while the other waits for a control reply).
// 2. SerialAbort forwards exactly one abort and never lets two callers into the link's cancellation at once.
#include "strix/pair/wire_mode.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

// A symmetric two-rank control exchange: each side posts its bytes and reads the other's.
struct ControlPair {
    std::promise<std::vector<std::byte>> to[2];
    std::shared_future<std::vector<std::byte>> from[2]{to[0].get_future().share(), to[1].get_future().share()};
    auto exchange(unsigned rank) {
        return [this, rank](std::span<const std::byte> out, std::span<std::byte> in) {
            to[1U - rank].set_value(std::vector<std::byte>(out.begin(), out.end()));
            auto& peer = from[rank];
            if (peer.wait_for(std::chrono::seconds(10)) != std::future_status::ready) throw std::runtime_error("hang");
            const auto bytes = peer.get();
            if (bytes.size() != in.size()) throw std::runtime_error("size");
            std::memcpy(in.data(), bytes.data(), in.size());
        };
    }
};

// Returns {rank 0 threw, rank 1 threw}; a hang throws "hang" on that rank and is reported as a failure.
std::array<bool, 2> agree(const strix::pair::WireMode& r0, const strix::pair::WireMode& r1, bool* hung) {
    ControlPair link;
    std::array<bool, 2> threw{};
    std::array<std::string, 2> what;
    std::thread peer([&] {
        try { strix::pair::agree_wire_mode(r1, link.exchange(1U)); } catch (const std::exception& e) { threw[1] = true; what[1] = e.what(); }
    });
    try { strix::pair::agree_wire_mode(r0, link.exchange(0U)); } catch (const std::exception& e) { threw[0] = true; what[0] = e.what(); }
    peer.join();
    *hung = what[0] == "hang" || what[1] == "hang";
    return threw;
}

// Rank 0 and rank 1 each run their own step (admission or wire mode) over one link; {rank 0 threw, rank 1 threw}.
template <class Step0, class Step1>
std::array<bool, 2> run_pair(Step0 step0, Step1 step1, bool* hung) {
    ControlPair link;
    std::array<bool, 2> threw{};
    std::array<std::string, 2> what;
    std::thread peer([&] {
        try { step1(link.exchange(1U)); } catch (const std::exception& e) { threw[1] = true; what[1] = e.what(); }
    });
    try { step0(link.exchange(0U)); } catch (const std::exception& e) { threw[0] = true; what[0] = e.what(); }
    peer.join();
    *hung = what[0] == "hang" || what[1] == "hang";
    return threw;
}
} // namespace

int main() {
    using strix::pair::WireForm;
    using strix::pair::WireMode;
    const WireMode two{WireForm::two_stage, 0U, 4U, false, false};
    const WireMode inter{WireForm::interleaved, 0x1234abcdULL, 4U, false, false};
    bool hung = false;
    auto r = agree(two, two, &hung);
    expect(!r[0] && !r[1] && !hung, "equal two-stage descriptors agree");
    r = agree(inter, inter, &hung);
    expect(!r[0] && !r[1] && !hung, "equal interleaved descriptors agree");
    // The reviewed case: rank 0 takes the interleaved default, rank 1 pins a two-stage map.
    r = agree(inter, two, &hung);
    expect(r[0] && r[1] && !hung, "interleaved vs two-stage fails on both ranks, no hang");
    auto other_map = inter;
    other_map.map_fnv ^= 1U;
    r = agree(inter, other_map, &hung);
    expect(r[0] && r[1] && !hung, "different stage maps fail on both ranks");
    auto other_frames = two;
    other_frames.frames = 5U;
    r = agree(two, other_frames, &hung);
    expect(r[0] && r[1] && !hung, "different frame plans fail on both ranks");
    auto fixed = two;
    fixed.fixed_tiles = true;
    r = agree(fixed, two, &hung);
    expect(r[0] && r[1] && !hung, "a fixed-tile hello on one rank only fails on both ranks before the hello");
    const auto peer_words = inter.words();
    expect(strix::pair::wire_mode_mismatch(two, peer_words).find("pipe form") != std::string::npos,
        "the mismatch names the pipe form");

    // Post-prefill protocol: a state handoff on one rank only fails on both ranks before any worker starts.
    auto handoff = two;
    handoff.handoff = true;
    r = agree(handoff, two, &hung);
    expect(r[0] && r[1] && !hung, "a one-sided handoff request fails on both ranks at the wire-mode exchange");
    expect(strix::pair::wire_mode_mismatch(handoff, two.words()).find("post-prefill protocol") != std::string::npos,
        "the mismatch names the post-prefill protocol");
    r = agree(handoff, handoff, &hung);
    expect(!r[0] && !r[1] && !hung, "agreed handoff descriptors agree");

    // Pipeline admission of a handoff pair, before the solo exit.
    using strix::pair::PairAdmission;
    const auto admit = [](PairAdmission a) {
        return [a](auto exchange) { strix::pair::agree_pair_admission(a, exchange); };
    };
    const PairAdmission piped{true, 4096U, 4200U, strix::pair::PairStatus::ok, 0U}, solo{true, 0U, 4200U, strix::pair::PairStatus::ok, 0U};
    expect(!piped.solo() && solo.solo(), "solo means a handoff pair with no pipelined prefix");
    r = run_pair(admit(piped), admit(piped), &hung);
    expect(!r[0] && !r[1] && !hung, "equal pipelined admissions agree");
    r = run_pair(admit(solo), admit(solo), &hung);
    expect(!r[0] && !r[1] && !hung, "both ranks solo agree (rank 1 may leave)");
    r = run_pair(admit(piped), admit(solo), &hung);
    expect(r[0] && r[1] && !hung, "a one-sided solo decision (rank 1 solo) fails on both ranks before rank 1 leaves");
    r = run_pair(admit(solo), admit(piped), &hung);
    expect(r[0] && r[1] && !hung, "a one-sided solo decision (rank 0 solo) fails on both ranks");
    // A rank at another exchange (the wire mode) instead of the startup admission: the tags differ on both sides.
    r = run_pair(admit(piped), [&](auto exchange) { strix::pair::agree_wire_mode(two, exchange); }, &hung);
    expect(r[0] && r[1] && !hung, "admission against a peer's wire-mode descriptor fails on both ranks");

    // SerialAbort: many concurrent callers (worker error, destructor, mux reader); one forward, never two inside.
    for (int round = 0; round < 50; ++round) {
        std::atomic<int> inside{0}, calls{0}, overlap{0};
        strix::pair::SerialAbort abort([&](const std::string&) {
            if (inside.fetch_add(1) != 0) overlap.fetch_add(1);
            calls.fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            inside.fetch_sub(1);
        });
        std::atomic<bool> go{false};
        std::vector<std::thread> callers;
        std::atomic<int> returned_before_done{0};
        for (int t = 0; t < 8; ++t)
            callers.emplace_back([&, t] {
                while (!go.load()) std::this_thread::yield();
                abort("caller " + std::to_string(t));
                if (calls.load() != 1 || inside.load() != 0) returned_before_done.fetch_add(1);
            });
        go.store(true);
        for (auto& c : callers) c.join();
        expect(calls.load() == 1, "SerialAbort forwards exactly one abort");
        expect(overlap.load() == 0, "SerialAbort never runs two link aborts at once");
        expect(returned_before_done.load() == 0, "every caller returns only after the first teardown completed");
        expect(abort.fired() && abort.reason().rfind("caller ", 0) == 0, "SerialAbort records the first reason");
    }
    bool refused = false;
    try { strix::pair::SerialAbort empty{nullptr}; } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "SerialAbort refuses an empty link abort");
    if (failures) return 1;
    std::printf("pair wire mode tests: PASS\n");
    return 0;
}
