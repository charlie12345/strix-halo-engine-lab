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

// The agreed transfer mode of each rank (255 when that rank threw).
std::array<std::uint64_t, 2> agreed_modes(strix::pair::TransferMode m0, strix::pair::TransferMode m1, bool* hung) {
    ControlPair link;
    std::array<std::uint64_t, 2> got{255U, 255U};
    std::array<std::string, 2> what;
    strix::pair::WireMode a{strix::pair::WireForm::two_stage, 0U, 4U, false, false, m0}, b = a;
    b.transfer = m1;
    std::thread peer([&] {
        try { got[1] = static_cast<std::uint64_t>(strix::pair::agree_wire_mode(b, link.exchange(1U))); } catch (const std::exception& e) { what[1] = e.what(); }
    });
    try { got[0] = static_cast<std::uint64_t>(strix::pair::agree_wire_mode(a, link.exchange(0U))); } catch (const std::exception& e) { what[0] = e.what(); }
    peer.join();
    *hung = what[0] == "hang" || what[1] == "hang";
    return got;
}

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
    auto elided = two;
    elided.crc_elided = true;
    r = agree(elided, two, &hung);
    expect(r[0] && r[1] && !hung, "seam CRC elision on one rank only fails on both ranks before any worker");
    expect(strix::pair::wire_mode_mismatch(elided, two.words()).find("CRC elision") != std::string::npos,
        "the mismatch names the CRC elision bit");
    r = agree(elided, elided, &hung);
    expect(!r[0] && !r[1] && !hung, "agreed CRC elision passes");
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

    // Device transfer mode: a one-sided STRIX_PAIR_LINK_ONE_WAY=0 (either rank) agrees on symmetric for BOTH ranks; a
    // device-route against a host-only rank is refused on both; equal modes are kept. Never a hang.
    using strix::pair::TransferMode;
    const auto sym = static_cast<std::uint64_t>(TransferMode::symmetric), one = static_cast<std::uint64_t>(TransferMode::one_way);
    auto g = agreed_modes(TransferMode::one_way, TransferMode::symmetric, &hung);
    expect(!hung && g[0] == sym && g[1] == sym, "rank 0 one-way, rank 1 symmetric: both agree on symmetric");
    g = agreed_modes(TransferMode::symmetric, TransferMode::one_way, &hung);
    expect(!hung && g[0] == sym && g[1] == sym, "rank 0 symmetric, rank 1 one-way: both agree on symmetric");
    g = agreed_modes(TransferMode::one_way, TransferMode::one_way, &hung);
    expect(!hung && g[0] == one && g[1] == one, "both one-way keeps one-way");
    g = agreed_modes(TransferMode::symmetric, TransferMode::symmetric, &hung);
    expect(!hung && g[0] == sym && g[1] == sym, "both symmetric keeps symmetric");
    g = agreed_modes(TransferMode::host_only, TransferMode::host_only, &hung);
    expect(!hung && g[0] == 0U && g[1] == 0U, "both host-only keeps host-only");
    g = agreed_modes(TransferMode::one_way, TransferMode::host_only, &hung);
    expect(!hung && g[0] == 255U && g[1] == 255U, "device route against host-only is refused on both ranks");
    g = agreed_modes(TransferMode::host_only, TransferMode::symmetric, &hung);
    expect(!hung && g[0] == 255U && g[1] == 255U, "host-only against a symmetric device route is refused on both ranks");
    expect(strix::pair::wire_mode_mismatch(WireMode{WireForm::two_stage, 0U, 4U, false, false, TransferMode::one_way},
               WireMode{WireForm::two_stage, 0U, 4U, false, false, TransferMode::host_only}.words())
            .find("one-way (1) here, host-only (0) on the peer") != std::string::npos, "the refusal names both transfer modes");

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
