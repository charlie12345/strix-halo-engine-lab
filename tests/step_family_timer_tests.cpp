// Per-kernel-family device timer (strix/serve/step_family_timer.hpp): the packed stamp arithmetic the device stamp
// kernel runs (family partition of the stamped timeline, clock wrap, stale-interval drop, launches charged to the
// family that issued them, rounds), window deltas and the receipt line, and the off switch.
#include "strix/env_flags.hpp"
#include "strix/serve/step_family_timer.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace sv = strix::serve;

namespace {

int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

unsigned f(sv::StepFamily family) { return static_cast<unsigned>(family); }

void partition() {
    std::array<std::uint64_t, sv::kFamilyStateWords> w{};
    // Round: other @100, moe_route @130 (5 nodes before it), moe_experts @150, head @400, host (round end) @450,
    // next round begin other @1450.
    sv::step_family_fold(w.data(), f(sv::StepFamily::other), 100, f(sv::StepFamily::host), 0, false);
    sv::step_family_fold(w.data(), f(sv::StepFamily::moe_route), 130, f(sv::StepFamily::other), 5, false);
    sv::step_family_fold(w.data(), f(sv::StepFamily::moe_experts), 150, f(sv::StepFamily::moe_route), 2, false);
    sv::step_family_fold(w.data(), f(sv::StepFamily::head), 400, f(sv::StepFamily::moe_experts), 7, false);
    sv::step_family_fold(w.data(), f(sv::StepFamily::host), 450, f(sv::StepFamily::head), 1, true);
    sv::step_family_fold(w.data(), f(sv::StepFamily::other), 1450, f(sv::StepFamily::host), 0, false);
    const auto t = sv::StepFamilyTotals::from_words(w.data());
    CHECK(t.ticks[f(sv::StepFamily::other)] == 30U);
    CHECK(t.ticks[f(sv::StepFamily::moe_route)] == 20U);
    CHECK(t.ticks[f(sv::StepFamily::moe_experts)] == 250U);
    CHECK(t.ticks[f(sv::StepFamily::head)] == 50U);
    CHECK(t.ticks[f(sv::StepFamily::host)] == 1000U);
    std::uint64_t sum = 0;
    for (auto x : t.ticks) sum += x;
    CHECK(sum == 1450U - 100U);  // the families partition the stamped timeline
    CHECK(t.launches[f(sv::StepFamily::other)] == 5U);
    CHECK(t.launches[f(sv::StepFamily::moe_experts)] == 7U);
    CHECK(t.launches[f(sv::StepFamily::head)] == 1U);
    CHECK(t.stamps[f(sv::StepFamily::other)] == 2U);
    CHECK(t.rounds == 1U);
}

void clock_edges() {
    // Wrap of the 56-bit clock field.
    const std::uint64_t top = sv::kFamilyTickMask - 9U;
    const auto packed = sv::step_family_pack(top, f(sv::StepFamily::attn_core));
    auto closed = sv::step_family_close(packed, 20U);
    CHECK(closed.family == f(sv::StepFamily::attn_core));
    CHECK(closed.ticks == 30U);
    // No previous stamp, and a stale stamp (idle server): nothing charged.
    closed = sv::step_family_close(0U, 5U);
    CHECK(closed.family == sv::kStepFamilies);
    closed = sv::step_family_close(sv::step_family_pack(0U, 0U), sv::kFamilyMaxInterval + 1U);
    CHECK(closed.family == sv::kStepFamilies);
    // Family 0 (host) packs to a nonzero word.
    CHECK(sv::step_family_pack(0U, 0U) != 0U);
}

void window_line() {
    sv::StepFamilyTotals a, b;
    b.ticks[f(sv::StepFamily::moe_experts)] = 4'000'000U;  // 4 ms of ns over 2 rounds
    b.ticks[f(sv::StepFamily::host)] = 2'000'000U;
    b.launches[f(sv::StepFamily::moe_experts)] = 10U;
    b.stamps[f(sv::StepFamily::moe_experts)] = 4U;
    b.rounds = 2U;
    const auto d = b.since(a);
    const auto line = sv::step_family_line(3, d, 1.0e6, 1);
    CHECK(line.rfind("strix-step-family/v1 window=3 rounds=2 round_ms=3.000 device_ms=2.000", 0) == 0);
    CHECK(line.find(" moe_experts_ms=2.000 moe_experts_launches=5.0 moe_experts_stamps=2.0") != std::string::npos);
    CHECK(line.find(" host_ms=1.000") != std::string::npos);
    CHECK(line.find(" skipped=1") != std::string::npos);
    CHECK(line.find('\n') == std::string::npos);
    for (auto* name : sv::step_family_names) CHECK(line.find(std::string(" ") + name + "_ms=") != std::string::npos);
}

int window_reads = 0;
void window_hooks() {
    static std::array<std::uint64_t, sv::kFamilyStateWords> device{};
    auto& hooks = sv::step_family_hooks();
    hooks.context = &device;
    hooks.round_end = [](void* ctx) {
        auto& w = *static_cast<std::array<std::uint64_t, sv::kFamilyStateWords>*>(ctx);
        w[sv::kFamilyTicksAt + f(sv::StepFamily::head)] += 1'000'000U;
        ++w[sv::kFamilyRoundsAt];
    };
    hooks.read = [](void* ctx, sv::StepFamilyTotals& t, double& rate, std::uint64_t& skipped) {
        ++window_reads;
        t = sv::StepFamilyTotals::from_words(static_cast<std::array<std::uint64_t, sv::kFamilyStateWords>*>(ctx)->data());
        rate = 1.0e6;
        skipped = 0;
        return true;
    };
    sv::StepFamilyWindow window(2);
    CHECK(window.round_end().empty() && window_reads == 0);  // hooks not published yet: no read
    hooks.bound.store(true, std::memory_order_release);
    CHECK(window.round_end().empty());
    const auto first = window.round_end();
    CHECK(first.find("window=0 rounds=2 round_ms=1.000") != std::string::npos);
    CHECK(window.round_end().empty());
    const auto second = window.round_end();
    CHECK(second.find("window=1 rounds=2 ") != std::string::npos);  // a delta, not the running total
    CHECK(second.find(" head_ms=1.000") != std::string::npos);
    CHECK(window_reads == 2);
    hooks.bound.store(false, std::memory_order_release);
    hooks.context = nullptr;
    hooks.round_begin = nullptr;
    hooks.round_end = nullptr;
    hooks.read = nullptr;
}

}  // namespace

int main() {
    partition();
    clock_edges();
    window_line();
    window_hooks();
    // Unset switch: off (the hooks of the serving loop return at once).
    if (!strix::envcfg::lookup_unrecorded("STRIX_STEP_FAMILY_TIMER")) CHECK(sv::step_family_timer_level() == 0U);
    sv::step_family_round_begin();
    sv::step_family_round_end();
    if (failures == 0) std::printf("step-family-timer-tests PASS\n");
    return failures == 0 ? 0 : 1;
}
