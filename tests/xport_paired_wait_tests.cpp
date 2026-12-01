// Model the TX/RX dependency at two consecutive layer boundaries of a paired
// coupled sampled-MTP verify. The RX poll state machine is the production one.
#include "glm/xfer/glm_traits.hpp"
#include "xport/channel_wait.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <latch>
#include <thread>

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

}  // namespace

int main() {
    const bool rows3 = paired_verify(3, 20, 1, false);
    const bool rows4 = paired_verify(4, 6, 0, false);
    const bool host_abort = paired_verify(4, 6, 0, true);
    const bool budget = device_budget();
    std::printf("%s: device budget records the first failure and rejects later RX\n", budget ? "PASS" : "FAIL");
    return rows3 && rows4 && host_abort && budget ? 0 : 1;
}
