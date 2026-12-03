#include "strix/device/memory_budget.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/serve/resident_kv_regime.hpp"
#include "strix/serve/resident_lane_pool.hpp"
#include "strix/serve/row_budget.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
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
    require(resolve_hip_pretile({.pretile_bytes = pretile, .free_bytes = discrete.free, .reserve_bytes = reserved},
        grouped).pretile, "pretile fits device budget");
    require(!resolve_hip_pretile({.pretile_bytes = pretile, .free_bytes = uma.free, .reserve_bytes = reserved},
        grouped).pretile, "pretile leaves room for native slot promise");
    require(!resolve_hip_pretile({.explicit_pretile = 1, .pretile_bytes = pretile, .free_bytes = 13U * gib},
        grouped).pretile, "explicit pretile still needs physical headroom");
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

int main() {
    pool_lifecycle();
    pressure_budget();
    precision_fallback();
    std::puts("resident_lane_pool_tests PASS");
}
