// Host tests of the shared dispatch keepalive (include/strix/device/dispatch_keepalive.hpp): the policy parser, no
// tick while disarmed, ticks at about the period while armed, nested scopes, a failing backend stops ticking without
// affecting the owner, destruction while armed joins.
#include "strix/device/dispatch_keepalive.hpp"
#include "strix/device/dispatch_keepalive_owner.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using strix::device::DispatchKeepalive;
using strix::device::resolve_dispatch_keepalive;

void policy_test() {
    require(resolve_dispatch_keepalive(25U, nullptr).period_us == 25U, "unset: backend default");
    require(resolve_dispatch_keepalive(25U, "").period_us == 25U, "empty: backend default");
    require(std::string(resolve_dispatch_keepalive(25U, nullptr).source) == "backend", "unset source");
    const auto off = resolve_dispatch_keepalive(25U, "0");
    require(!off.on() && std::string(off.source) == "STRIX_DISPATCH_KEEPALIVE_US", "0 = off, from the switch");
    require(resolve_dispatch_keepalive(0U, "40").period_us == 40U, "explicit period");
    require(!resolve_dispatch_keepalive(0U, nullptr).on(), "backend without a default: off");
    for (const char* bad : {"x", "25us", "-1", "1001"}) {
        bool threw = false;
        try { (void)resolve_dispatch_keepalive(25U, bad); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "invalid period accepted");
    }
    require(strix::device::keepalive_receipt(resolve_dispatch_keepalive(40U, nullptr)) == "dispatch keepalive: period=40us (default)",
            "receipt (default)");
    require(strix::device::keepalive_receipt(off) == "dispatch keepalive: off (STRIX_DISPATCH_KEEPALIVE_US)", "receipt (off)");
}

struct CountTick {
    std::atomic<unsigned>* count;
    unsigned fail_after = 0;  // 0 = never fails
    bool operator()() {
        const unsigned n = count->fetch_add(1U) + 1U;
        return fail_after == 0U || n < fail_after;
    }
};

void arm_test() {
    using namespace std::chrono_literals;
    std::atomic<unsigned> count{0};
    DispatchKeepalive<CountTick> k(200us, CountTick{&count});
    std::this_thread::sleep_for(20ms);
    require(count.load() == 0U, "ticked while disarmed");
    {
        const auto outer = k.scope();
        {
            const auto inner = k.scope();
            std::this_thread::sleep_for(10ms);
        }
        std::this_thread::sleep_for(30ms);  // the outer scope still arms it
    }
    const unsigned armed = count.load();
    // 40 ms armed at 200 us = 200 periods; a loaded host may run late, never in a burst (no catch-up).
    require(armed >= 20U && armed <= 215U, "tick count while armed outside [20, 215]");
    std::this_thread::sleep_for(5ms);
    const unsigned settled = count.load();
    require(settled <= armed + 1U, "ticked after the last scope ended");
    std::this_thread::sleep_for(20ms);
    require(count.load() == settled, "ticked while disarmed after a scope");
    require(k.ticks() == count.load() && !k.failed(), "tick accounting");
}

void failure_and_teardown_test() {
    using namespace std::chrono_literals;
    std::atomic<unsigned> count{0};
    {
        DispatchKeepalive<CountTick> k(100us, CountTick{&count, 3U});
        const auto scope = k.scope();
        std::this_thread::sleep_for(20ms);
        require(k.failed() && count.load() == 3U, "a refused tick did not stop the ticker");
        // destroyed while armed: the destructor joins
    }
    std::atomic<unsigned> other{0};
    {
        DispatchKeepalive<CountTick> k(100us, CountTick{&other});
        const auto scope = k.scope();
        std::this_thread::sleep_for(2ms);
    }
    const unsigned after = other.load();
    std::this_thread::sleep_for(5ms);
    require(other.load() == after, "ticked after destruction");
    bool threw = false;
    try { DispatchKeepalive<CountTick> k(0us, CountTick{&count}); } catch (const std::invalid_argument&) { threw = true; }
    require(threw, "zero period accepted");
}

}  // namespace

// SDK-free handle (dispatch_keepalive_owner.hpp): no owner = an empty lease; an owner's leases arm the shared
// keepalive and nest, and the last release disarms it (the shared scope under the handle).
void owner_lease_test() {
    require(!strix::device::lease_dispatch_keepalive(nullptr), "a lease without an owner must be empty");
    struct Owner final : strix::device::DispatchKeepaliveOwner {
        std::atomic<std::uint64_t> ticks{0};
        DispatchKeepalive<std::function<bool()>> keepalive{std::chrono::microseconds(200), [this] { ++ticks; return true; }};
        std::shared_ptr<void> lease() override {
            return std::make_shared<DispatchKeepalive<std::function<bool()>>::Scope>(keepalive.scope());
        }
    } owner;
    {
        const auto outer = strix::device::lease_dispatch_keepalive(&owner);
        {
            const auto inner = strix::device::lease_dispatch_keepalive(&owner);
            require(outer && inner, "an owner returned an empty lease");
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (owner.ticks.load() < 3U && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(owner.ticks.load() >= 3U, "the outer lease stopped ticking when the nested one was released");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const auto after = owner.ticks.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(owner.ticks.load() == after, "the keepalive ticked after the last lease was released");
}

int main() try {
    policy_test();
    arm_test();
    failure_and_teardown_test();
    owner_lease_test();
    std::puts("dispatch keepalive host tests: PASS (policy, disarmed, armed period, nested scopes, refusal, teardown, owner leases)");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "dispatch keepalive host tests: FAIL: %s\n", e.what());
    return 1;
}
