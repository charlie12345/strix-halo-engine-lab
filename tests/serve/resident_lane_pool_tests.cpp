#include "strix/device/memory_budget.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/serve/resident_kv_regime.hpp"
#include "strix/serve/resident_lane_pool.hpp"
#include "strix/serve/row_budget.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL %s\n", message);
    std::exit(1);
}

struct TrackedLane {
    unsigned& live;
    unsigned& peak;
    explicit TrackedLane(unsigned& live_count, unsigned& peak_count) : live(live_count), peak(peak_count) {
        ++live;
        if (live > peak) peak = live;
    }
    ~TrackedLane() { --live; }
};

void pool_lifecycle() {
    unsigned live = 0U, peak = 0U;
    for (const auto cap : {1U, 8U, 64U}) {
        strix::serve::ResidentLanePool<TrackedLane> pool;
        pool.resize(cap);
        const auto allocate = [&] { return std::make_unique<TrackedLane>(live, peak); };
        require(live == 0U && pool.ensure(0U, allocate) && live == 1U, "one lane cost at every configured cap");
        auto* const singleton = pool.at(0U);
        require(!pool.ensure(0U, allocate) && pool.at(0U) == singleton, "reuse keeps the same owner");
        require(pool.get_if(cap) == nullptr, "inspect outside capacity");
        try {
            (void)pool.at(cap);
            require(false, "an invalid slot number should throw");
        } catch (const std::out_of_range&) {}
        if (cap == 1U) continue;
        const auto high = cap - 1U;
        try {
            pool.ensure(high, [&]() -> std::unique_ptr<TrackedLane> {
                auto partial = allocate();
                throw strix::DeviceAllocationError("injected partial reserve", 1);
            });
            require(false, "allocation failure should propagate");
        } catch (const strix::DeviceAllocationError&) {}
        require(live == 1U && pool.get_if(high) == nullptr && pool.at(0U) == singleton, "failed grow publishes nothing");
        try {
            (void)pool.at(high);
            require(false, "unbacked lane access should throw");
        } catch (const std::logic_error&) {}
        require(pool.ensure(high, allocate) && live == 2U && pool.at(0U) == singleton, "sparse grow holds two owners");
        pool.evict(high);
        require(live == 1U && pool.get_if(high) == nullptr, "idle returns physical storage");
        for (auto lane = 1U; lane < cap; ++lane) pool.ensure(lane, allocate);
        require(live == cap && pool.at(0U) == singleton, "full concurrency admits every lane");
    }
    require(live == 0U && peak == 64U, "destruction frees all physical storage");
}

void pressure_budget() {
    using namespace strix::serve;
    constexpr std::size_t gib = 1ULL << 30U;
    const auto uma = strix::device::memory_budget_snapshot(96U * gib, 128U * gib, 20U * gib);
    require(uma.free == 20U * gib && uma.total - uma.free == 32U * gib, "UMA uses host free and preserves device usage");
    const auto no_ram = strix::device::memory_budget_snapshot(96U * gib, 128U * gib, 0U);
    require(no_ram.free == 0U && no_ram.host_available.has_value(), "a measured zero host budget is valid");
    const auto discrete = strix::device::memory_budget_snapshot(96U * gib, 128U * gib);
    require(discrete.free == 96U * gib && discrete.total == 128U * gib, "unclamped device snapshot");

    constexpr ResidentSlotFootprint slot{gib, gib, gib / 4U, 8U};
    require(slot.reserved_bytes(64U) == 50U * gib, "draft memory prices only eligible lane owners");
    require(slot.bytes_for_slot(7U) == gib && slot.bytes_for_slot(8U) == 3U * gib / 4U, "draft slot boundary");
    const ResidentKvBudget budget{0, 0, 64};
    require(budget.plan(discrete.free, discrete.total, slot, 0U).slots == 64U, "device admits the full target");
    require(budget.plan(uma.free, uma.total, slot, 0U).slots == 22U, "UMA admits fewer native slots");
    require(resident_device_free(uma.free, uma.total, 40U * gib) == 8U * gib, "device cap composes with host limit");

    const auto reserved = hip_pretile_kv_reserve(slot, 64U, 0U);
    const HipGroupedMoeDecision grouped{.grouped = true, .identity = "grouped-bf16", .decline = {}};
    constexpr auto pretile = 13759414272ULL;
    require(resolve_hip_pretile({.pretile_bytes = pretile, .free_bytes = discrete.free, .reserve_bytes = reserved,
        .lazy_budget = true},
        grouped).pretile, "pretile fits device budget");
    require(!resolve_hip_pretile({.pretile_bytes = pretile, .free_bytes = uma.free, .reserve_bytes = reserved,
        .lazy_budget = true},
        grouped).pretile, "pretile leaves room for native slot promise");
    require(!resolve_hip_pretile({.explicit_pretile = 1, .pretile_bytes = pretile, .free_bytes = 13U * gib, .lazy_budget = true},
        grouped).pretile, "explicit pretile still needs physical headroom");
}

// One switch: lazy OFF keeps the incumbent INT8 capacity fallback; lazy ON prefers fewer native slots.
void lazy_switch_gates_pressure() {
    using namespace strix::serve;
    require(served_kv_pressure(false) == ResidentKvPressure::compact, "lazy OFF keeps the INT8 capacity fallback");
    if (std::getenv(kServeKvAllowInt8) == nullptr)
        require(served_kv_pressure(true) == ResidentKvPressure::fewer_slots, "lazy ON prefers fewer native slots");
    if (std::getenv(strix::device::kServeKvLazy) == nullptr) {
        // No serve load bound a backend fact: eager incumbent (CUDA and host processes stay here).
        require(!strix::device::served_kv_lazy(), "lazy KV is OFF while no backend fact is bound");
        require(served_kv_pressure() == ResidentKvPressure::compact, "default pressure is the incumbent");
    }
}

// The default follows the backend fact: HIP gfx1151 integrated ON, every other backend OFF; explicit 0/1 wins.
void lazy_default_follows_backend() {
    using strix::device::ServedKvLazyOrigin;
    using strix::device::resolve_served_kv_lazy;
    for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
        const auto hip = resolve_served_kv_lazy(unset, true);
        require(hip.on && hip.origin == ServedKvLazyOrigin::hip_integrated_default, "HIP integrated default is ON");
        const auto other = resolve_served_kv_lazy(unset, false);
        require(!other.on && other.origin == ServedKvLazyOrigin::eager_default, "CUDA/discrete default is OFF");
    }
    for (const bool fact : {false, true}) {
        const auto off = resolve_served_kv_lazy("0", fact);
        require(!off.on && off.origin == ServedKvLazyOrigin::env, "explicit 0 wins on every backend");
        const auto on = resolve_served_kv_lazy("1", fact);
        require(on.on && on.origin == ServedKvLazyOrigin::env, "explicit 1 wins on every backend");
    }
    // CUDA keeps the INT8 capacity policy: its resolved switch is OFF, so the pressure is the incumbent compact.
    require(strix::serve::served_kv_pressure(resolve_served_kv_lazy(nullptr, false).on) ==
            strix::serve::ResidentKvPressure::compact, "CUDA default keeps the INT8 capacity policy");
    require(std::string_view(strix::device::served_kv_lazy_origin_name(ServedKvLazyOrigin::hip_integrated_default)) ==
            "default:hip-gfx1151-integrated", "receipt origin names the backend default");

    // Process binding: the receipt states value and origin; the fact is what later readers see.
    const bool unset = std::getenv(strix::device::kServeKvLazy) == nullptr;
    std::ostringstream receipt;
    const auto bound = strix::device::bind_served_kv_lazy(true, receipt);
    if (unset) {
        require(bound.on && strix::device::served_kv_lazy(), "bound HIP integrated fact turns the default ON");
        require(receipt.str() == "[serve] STRIX_SERVE_KV_LAZY=1 origin=default:hip-gfx1151-integrated\n",
                "one receipt line with value and origin");
    }
    receipt.str("");
    const auto eager = strix::device::bind_served_kv_lazy(false, receipt);
    if (unset) {
        require(!eager.on && !strix::device::served_kv_lazy(), "bound CUDA fact keeps the default OFF");
        require(receipt.str() == "[serve] STRIX_SERVE_KV_LAZY=0 origin=default:eager\n", "eager receipt line");
    }
}

void precision_fallback() {
    using namespace strix::serve;
    struct Service { unsigned slots; };
    ResidentKvMode effective;
    ResidentKvMode compact;
    compact.paged = true; // distinguish the two fixtures without a GPU
    std::vector<bool> loads;
    const auto load = [&](const ResidentKvMode& mode, bool) {
        loads.push_back(mode.paged);
        return Service{mode.paged ? 64U : 22U};
    };
    const auto fewer = load_resident_kv_regime(effective, compact, 64U, 4096U, load, ResidentKvPressure::fewer_slots);
    require(fewer.slots == 22U && !effective.paged && loads == std::vector<bool>{false}, "native decline loads once");
    loads.clear();
    const auto opted = load_resident_kv_regime(effective, compact, 64U, 4096U, load, ResidentKvPressure::compact);
    require(opted.slots == 64U && effective.paged && loads == std::vector<bool>{false, true},
        "explicit compact opt-in can restore requested capacity");
    effective = {};
    const auto needs_smaller_image = [&](const ResidentKvMode& mode, bool probe) {
        if (!mode.paged) throw ResidentKvCapacityError("simulated host RAM pressure");
        return load(mode, probe);
    };
    try {
        (void)load_resident_kv_regime(effective, compact, 64U, 4096U, needs_smaller_image,
            ResidentKvPressure::fewer_slots);
        require(false, "without opt-in a zero-slot native load must surface its error");
    } catch (const ResidentKvCapacityError&) {}
    const auto recovered = load_resident_kv_regime(effective, compact, 64U, 4096U, needs_smaller_image,
        ResidentKvPressure::compact);
    require(recovered.slots == 64U && effective.paged, "opt-in can recover a typed budget refusal");
}

}  // namespace

void test_lazy_planners() {
    using strix::serve::extra_window_prewarm_plan;
    using strix::serve::lazy_growth_wave;
    // The eager warm-up order: rows outer, slots inner, capped by the extra cache entries.
    const auto plan = extra_window_prewarm_plan(64U, 17U, 16U);
    require(plan.size() == 16U && plan.front() == std::pair<std::uint32_t, std::uint32_t>{1U, 2U} &&
            plan.back() == std::pair<std::uint32_t, std::uint32_t>{16U, 2U}, "64 slots warm rows 2 on slots 1..16");
    const auto small = extra_window_prewarm_plan(4U, 4U, 16U);
    require(small.size() == 9U && small[3] == std::pair<std::uint32_t, std::uint32_t>{1U, 3U} &&
            small.back() == std::pair<std::uint32_t, std::uint32_t>{3U, 4U}, "4 slots wrap to wider rows");
    require(extra_window_prewarm_plan(1U, 17U, 16U).empty() && extra_window_prewarm_plan(64U, 1U, 16U).empty(),
            "no extra slots or no window rows: nothing to warm");
    // One wave per burst; staggered arrivals at least double the backed lanes; never beyond the free lanes.
    require(lazy_growth_wave(63U, 1U, 63U) == 63U, "burst of 63 is one wave");
    require(lazy_growth_wave(1U, 1U, 63U) == 1U && lazy_growth_wave(1U, 2U, 62U) == 2U &&
            lazy_growth_wave(1U, 4U, 60U) == 4U, "staggered arrivals grow geometrically");
    require(lazy_growth_wave(1U, 40U, 24U) == 24U, "capped by unbacked free lanes");
    require(lazy_growth_wave(0U, 8U, 56U) == 0U && lazy_growth_wave(4U, 8U, 0U) == 0U, "no demand, no growth");
}

void lane_host_floor() {
    using strix::serve::resident_lane_fits;
    constexpr std::uint64_t gib = 1ULL << 30U;
    require(!resident_lane_fits(7U * gib + gib / 2U, 7U * gib + gib / 2U, 2U * gib, true),
            "integrated: the host floor refuses a lane free/8 admits");
    require(resident_lane_fits(7U * gib + gib / 2U, 7U * gib + gib / 2U, 2U * gib, false),
            "discrete: the relative headroom alone decides");
    require(resident_lane_fits(8U * gib, 8U * gib, 2U * gib, true), "exactly the floor is admitted");
    require(!resident_lane_fits(80U * gib, 80U * gib, 71U * gib, true), "the relative headroom still holds");
    require(!resident_lane_fits(80U * gib, gib, 2U * gib, true), "a pool below the lane refuses without underflow");
}

void idle_lane_hysteresis() {
    using namespace std::chrono_literals;
    using strix::serve::IdleLaneHold;
    IdleLaneHold hold;
    hold.configure(6U, {.hold = 10s, .keep_warm = 2U});
    const auto t0 = IdleLaneHold::Clock::time_point{} + 1h;
    hold.released(0U, t0);  // slot 0 anchors the decoder: never a candidate
    hold.released(3U, t0);
    hold.released(1U, t0 + 2s);
    hold.released(4U, t0 + 4s);
    require(!hold.idle(0U) && hold.idle(3U), "slot 0 is never held idle");
    require(hold.due(t0 + 9s, 6U).empty(), "nothing is returned before the hold expires");
    require(hold.next_due(6U) == t0 + 10s, "the first held lane becomes due after the hold");
    require((hold.due(t0 + 13s, 6U) == std::vector<std::uint32_t>{3U, 1U}), "due lanes oldest idle first");
    require((hold.due(t0 + 13s, 3U) == std::vector<std::uint32_t>{3U}), "never below keep_warm backed lanes");
    require(hold.due(t0 + 60s, 2U).empty() && !hold.next_due(2U), "at keep_warm nothing is pending");
    hold.claimed(3U);  // admitted again before its hold expired
    require((hold.due(t0 + 13s, 6U) == std::vector<std::uint32_t>{1U}), "a claimed lane is no longer idle");
    hold.released(1U, t0 + 12s);
    require((hold.due(t0 + 13s, 6U) == std::vector<std::uint32_t>{1U}), "a second release keeps the first idle time");
    hold.released(9U, t0);
    require(!hold.idle(9U), "lanes outside capacity are ignored");
}

void lazy_backfill() {
    using strix::serve::lazy_backfill_wave;
    using strix::serve::LaneBackfill;
    // The wave starts at 3/4 occupancy of the backed lanes and doubles them, capped by the free unbacked lanes.
    require(lazy_backfill_wave(8U, 8U, 56U) == 8U && lazy_backfill_wave(6U, 8U, 56U) == 8U,
            "C8 on 8 backed lanes: back 8 more");
    require(lazy_backfill_wave(5U, 8U, 56U) == 0U, "below 3/4 occupancy: no backfill");
    require(lazy_backfill_wave(32U, 32U, 32U) == 32U, "C32 on 32 backed lanes backs the C64 lanes");
    require(lazy_backfill_wave(64U, 64U, 0U) == 0U && lazy_backfill_wave(0U, 1U, 63U) == 0U &&
            lazy_backfill_wave(1U, 0U, 63U) == 0U, "nothing free, nothing live or nothing backed: none");
    require(lazy_backfill_wave(1U, 1U, 63U) == 1U && lazy_backfill_wave(1U, 2U, 62U) == 0U,
            "one live lane backs one spare, then stops");
    // The ladder C1 -> C8 -> C32 -> C64: with backfill the C64 burst needs no synchronous growth.
    {
        std::uint32_t backed = 1U;
        const auto burst = [&](std::uint32_t width) {
            const auto grown = width > backed ? width - backed : 0U;  // the admission wave (synchronous)
            backed += grown;
            backed += lazy_backfill_wave(width, backed, 64U - backed);  // the steady cell (background)
            return grown;
        };
        require(burst(1U) == 0U && backed == 2U, "C1 backs one spare lane");
        require(burst(8U) == 6U && backed == 16U, "C8 grows 6 in its burst, backfills to 16");
        require(burst(32U) == 16U && backed == 64U, "C32 grows 16 in its burst, backfills to 64");
        require(burst(64U) == 0U, "C64 burst allocates nothing");
    }
    // The worker: lane order, stop on nullopt, runtime errors kept, other errors rethrown on the owner thread.
    struct Item {
        std::uint32_t lane = 0U;
        std::unique_ptr<int> payload;
    };
    LaneBackfill<Item> fill;
    require(!fill.in_flight() && fill.take(false).empty() && fill.take(true).empty(), "idle backfill is empty");
    fill.start({3U, 4U, 5U}, [](std::uint32_t lane) -> std::optional<Item> {
        if (lane == 5U) return std::nullopt;
        return Item{lane, std::make_unique<int>(static_cast<int>(lane))};
    });
    require(fill.in_flight() && fill.covers(4U) && !fill.covers(6U), "the batch covers its lanes");
    bool threw = false;
    try {
        fill.start({7U}, [](std::uint32_t) -> std::optional<Item> { return std::nullopt; });
    } catch (const std::logic_error&) {
        threw = true;
    }
    require(threw, "one batch at a time");
    auto items = fill.take(true);
    require(items.size() == 2U && items[0].lane == 3U && items[1].lane == 4U && *items[1].payload == 4,
            "lane order, stops at the first lane that does not fit");
    require(!fill.in_flight() && !fill.covers(3U) && fill.error().empty(), "joined after take");
    fill.start({1U, 2U}, [](std::uint32_t lane) -> std::optional<Item> {
        if (lane == 2U) throw std::runtime_error("allocate device buffer: out of memory");
        return Item{lane, nullptr};
    });
    items = fill.take(true);
    require(items.size() == 1U && fill.error() == "allocate device buffer: out of memory",
            "a runtime failure stops the batch and is reported");
    fill.start({1U}, [](std::uint32_t) -> std::optional<Item> { throw std::logic_error("bad plan"); });
    threw = false;
    try {
        (void)fill.take(true);
    } catch (const std::logic_error&) {
        threw = true;
    }
    require(threw && !fill.in_flight(), "a logic error is rethrown on the owner thread");
    {
        LaneBackfill<Item> abandoned;
        abandoned.start({1U, 2U}, [](std::uint32_t lane) -> std::optional<Item> {
            return Item{lane, std::make_unique<int>(1)};
        });
    }  // destruction joins the worker and frees the items not taken
}

// Steady load at 3/4 of the backed lanes: the backfilled wave is never used, the idle hold returns it, and without
// hysteresis the same wave is allocated again at once (one allocate/free cycle per hold period).
void backfill_hysteresis() {
    using namespace std::chrono_literals;
    using strix::serve::BackfillHysteresis;
    using strix::serve::IdleLaneHold;
    using strix::serve::lazy_backfill_wave;
    struct Run {
        std::uint32_t starts = 0U;
        std::uint32_t releases = 0U;
        std::uint32_t backed = 0U;
    };
    const auto steady = [](bool hysteresis, const std::vector<std::uint32_t>& live_by_second) {
        IdleLaneHold hold;
        hold.configure(64U, {.hold = 30s, .keep_warm = 8U});
        BackfillHysteresis gate;
        Run run{.backed = 8U};
        const auto t0 = IdleLaneHold::Clock::time_point{} + 1h;
        for (std::size_t second = 0U; second < live_by_second.size(); ++second) {
            const auto now = t0 + std::chrono::seconds(static_cast<long long>(second));
            const auto live = live_by_second[second];
            // evict_idle_slots: due lanes are the most recent (highest) backed lanes in this model.
            const auto due = hold.due(now, run.backed);
            if (!due.empty()) {
                for (const auto lane : due) hold.claimed(lane);
                run.backed -= static_cast<std::uint32_t>(due.size());
                ++run.releases;
                gate.idle_released(run.backed);
            }
            // backfill_served_slots: the gate observes every step; adopted lanes are held as idle.
            if (hysteresis && !gate.allows(live)) continue;
            const auto wave = lazy_backfill_wave(live, run.backed, 64U - run.backed);
            if (wave == 0U) continue;
            gate.started(live);
            for (std::uint32_t lane = run.backed; lane < run.backed + wave; ++lane) hold.released(lane, now);
            run.backed += wave;
            ++run.starts;
        }
        return run;
    };
    const std::vector<std::uint32_t> six(150U, 6U);
    const auto churn = steady(false, six);
    require(churn.starts >= 4U && churn.releases >= 4U, "without hysteresis the same wave is re-backfilled per hold");
    const auto held = steady(true, six);
    require(held.starts == 1U && held.releases == 1U && held.backed == 8U,
            "with hysteresis one unused wave is returned once and not backfilled again at the same load");
    auto rising = six;
    for (std::size_t second = 125U; second < rising.size(); ++second) rising[second] = 7U;
    const auto grew = steady(true, rising);
    require(grew.starts == 2U && grew.backed == 16U, "a load above the released wave's peak re-arms the backfill");
    // A load that fell from a higher peak re-arms once it needs more than the lanes kept after the release.
    BackfillHysteresis gate;
    gate.started(20U);
    gate.idle_released(8U);
    require(gate.latched() && gate.ceiling() == 8U && !gate.allows(6U) && !gate.allows(8U),
            "after a drop the kept lanes cap the ceiling");
    require(gate.allows(9U) && !gate.latched(), "past the kept lanes the latch clears");
    // ensure_slot order: the adopted batch is held idle first, then the admitted lane is claimed (never idle).
    IdleLaneHold order;
    order.configure(4U, {});
    const auto now = IdleLaneHold::Clock::time_point{} + 1h;
    order.released(2U, now);  // adopt_backfilled_slots holds lane 2 (and the rest of its batch) as idle
    order.claimed(2U);        // then ensure_slot(2) admits it
    require(!order.idle(2U), "an admitted lane adopted from the backfill is not an idle-release candidate");
}

int main() {
    pool_lifecycle();
    test_lazy_planners();
    lazy_backfill();
    backfill_hysteresis();
    pressure_budget();
    precision_fallback();
    lazy_switch_gates_pressure();
    lazy_default_follows_backend();
    idle_lane_hysteresis();
    lane_host_floor();
    std::puts("resident_lane_pool_tests PASS");
}
