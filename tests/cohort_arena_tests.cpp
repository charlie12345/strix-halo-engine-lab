// Host tests for CohortExecutionArena (include/strix/session/cohort_arena.hpp).
#include "strix/session/cohort_arena.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, what);
}

void test_layout_alignment_and_invariance() {
    using namespace strix::session;

    CohortModelArenaShape qwen4_c1;
    qwen4_c1.max_concurrency = 1U;
    CohortModelArenaShape qwen4_c8 = qwen4_c1;
    qwen4_c8.max_concurrency = 8U;
    CohortModelArenaShape qwen4_c32 = qwen4_c1;
    qwen4_c32.max_concurrency = 32U;
    CohortModelArenaShape qwen4_c64 = qwen4_c1;
    qwen4_c64.max_concurrency = 64U;

    const CohortExecutionArenaLayout layout_c1(make_cohort_arena_spec(qwen4_c1));
    const CohortExecutionArenaLayout layout_c8(make_cohort_arena_spec(qwen4_c8));
    const CohortExecutionArenaLayout layout_c32(make_cohort_arena_spec(qwen4_c32));
    const CohortExecutionArenaLayout layout_c64(make_cohort_arena_spec(qwen4_c64));

    check(layout_c1.total_bytes() == layout_c8.total_bytes() &&
              layout_c8.total_bytes() == layout_c32.total_bytes() &&
              layout_c32.total_bytes() == layout_c64.total_bytes(),
          "shared arena footprint is fixed and invariant across C = 1..64");
    check(layout_c64.fits_budget() && layout_c64.total_bytes() <= kCohortDefaultBudgetBytes,
          "Qwen4 C=1..64 arena fits inside 1.35 GiB budget");
    check(layout_c64.total_bytes() > 0ULL && (layout_c64.total_bytes() % layout_c64.alignment()) == 0ULL,
          "total arena size is non-zero and strictly aligned");
    check(layout_c64.used_bytes() <= layout_c64.total_bytes(),
          "used_bytes <= total_bytes with alignment accounting");

    // Verify every present region is non-overlapping, in ascending offset order, and strictly aligned.
    constexpr std::array<ArenaRegion, 6> regions{
        ArenaRegion::hc_streams, ArenaRegion::gdn_scratch, ArenaRegion::qsa_scratch,
        ArenaRegion::moe_scratch, ArenaRegion::head_logits_topk, ArenaRegion::epoch_packets,
    };
    std::uint64_t prev_end = 0ULL;
    for (const auto r : regions) {
        check(layout_c64.present(r), "all primary Qwen4 arena regions are present");
        const auto off = layout_c64.offset(r);
        const auto sz = layout_c64.size(r);
        const auto aligned_sz = layout_c64.slice(r).aligned_size;
        const auto align = layout_c64.region_alignment(r);
        check(off >= prev_end, "regions do not overlap (including aligned spans)");
        check((off % align) == 0ULL && (off % kCohortMinAlign) == 0ULL,
              "region offset satisfies strict >= 128B alignment");
        check(align >= layout_c64.alignment() && align >= kCohortMinAlign,
              "effective region alignment >= arena alignment and >= 128B");
        check(aligned_sz >= sz && (aligned_sz % align) == 0ULL,
              "aligned span covers region size and is strictly aligned");
        prev_end = off + aligned_sz;
    }
    check(!layout_c64.present(ArenaRegion::extra), "optional extra region is absent by default");
    expect_throws([&] { (void)layout_c64.offset(ArenaRegion::extra); }, "reading absent region throws");

    // HC streams include +128B non-4K pitch padding.
    const auto expected_hc = 64ULL * ((4ULL * 2048ULL * 2ULL + kHcNon4kPadBytes) * 2ULL + 256ULL * 4ULL);
    check(layout_c64.size(ArenaRegion::hc_streams) == expected_hc,
          "HC streams region includes +128B non-4K padding");
}

void test_custom_alignment_and_budget_guards() {
    using namespace strix::session;

    CohortArenaSpec custom;
    custom.max_verify_rows = 64U;
    custom.max_concurrency = 64U;
    custom.alignment = 256U;
    custom.budget_bytes = 4096ULL;
    custom.region(ArenaRegion::hc_streams) = {512ULL, 512U};
    custom.region(ArenaRegion::epoch_packets) = {1024ULL, 128U};

    const CohortExecutionArenaLayout layout(custom);
    check(layout.offset(ArenaRegion::hc_streams) == 0ULL, "first region starts at 0");
    check(layout.region_alignment(ArenaRegion::hc_streams) == 512U, "region can request stricter alignment");
    check(layout.offset(ArenaRegion::epoch_packets) == 512ULL, "second region respects arena alignment");
    check(layout.total_bytes() == 1536ULL && layout.remaining_budget_bytes() == 4096ULL - 1536ULL,
          "remaining budget accounting");

    // Mixed alignment non-overlap: region with stricter alignment reserves full aligned span.
    CohortArenaSpec mixed;
    mixed.alignment = 128U;
    mixed.budget_bytes = 4096ULL;
    mixed.region(ArenaRegion::hc_streams) = {100ULL, 512U};
    mixed.region(ArenaRegion::epoch_packets) = {128ULL, 128U};
    const CohortExecutionArenaLayout mixed_layout(mixed);
    check(mixed_layout.offset(ArenaRegion::hc_streams) == 0ULL &&
              mixed_layout.slice(ArenaRegion::hc_streams).aligned_size == 512ULL &&
              mixed_layout.offset(ArenaRegion::epoch_packets) == 512ULL &&
              mixed_layout.total_bytes() == 640ULL,
          "mixed-alignment regions keep strictly disjoint aligned spans");

    // Exceeding budget throws.
    custom.budget_bytes = 1024ULL;
    expect_throws([&] { (void)CohortExecutionArenaLayout(custom); }, "exceeding budget_bytes rejected");

    // Invalid alignments / row bounds / overflow rejected.
    CohortArenaSpec bad = custom;
    bad.budget_bytes = 0ULL;
    bad.alignment = 300U;
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "non-power-of-two alignment rejected");

    bad = custom;
    bad.budget_bytes = 0ULL;
    bad.alignment = 64U;
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "alignment < 128 rejected");

    bad = custom;
    bad.budget_bytes = 0ULL;
    bad.region(ArenaRegion::epoch_packets) = {256ULL, 64U};
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "region alignment < 128 rejected");

    // Dense (non-MoE, non-GDN) model omits absent regions cleanly.
    CohortModelArenaShape dense;
    dense.gdn_qkv_width = 0U;
    dense.gdn_z_width = 0U;
    dense.gdn_value_heads = 0U;
    dense.moe_experts = 0U;
    dense.moe_top_k = 0U;
    const CohortExecutionArenaLayout dense_layout(make_cohort_arena_spec(dense));
    check(!dense_layout.present(ArenaRegion::gdn_scratch) && !dense_layout.present(ArenaRegion::moe_scratch),
          "dense model omits GDN and MoE scratch regions");

    bad = custom;
    bad.budget_bytes = 0ULL;
    bad.max_verify_rows = 65U;
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "max_verify_rows > 64 rejected");

    bad = custom;
    bad.budget_bytes = 0ULL;
    bad.max_concurrency = 65U;
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "max_concurrency > 64 rejected");

    bad = custom;
    bad.budget_bytes = 0ULL;
    bad.region(ArenaRegion::gdn_scratch) = {std::numeric_limits<std::uint64_t>::max(), 256U};
    expect_throws([&] { (void)CohortExecutionArenaLayout(bad); }, "alignment overflow rejected");
}

void test_memory_decoupling_accounting() {
    using namespace strix::session;

    const CohortExecutionArenaLayout layout(make_cohort_arena_spec(CohortModelArenaShape{}));
    // Persistent per-slot: 32.27 MB BF16 GDN + 1.6 MB conv + 0.26 MB ring + 64 KB page table ~ 34.2 MB
    const PersistentSlotStateSpec slot_spec{
        33837056ULL,  // 32.27 MiB BF16 GDN recurrent state
        1677721ULL,   // 1.60 MiB conv history
        272629ULL,    // 0.26 MiB device n-gram / trigram ring
        65536ULL,     // 64 KiB page table
        0ULL,         // drafter ring leased separately when active
    };
    const std::uint64_t persistent_per_slot = slot_spec.total_bytes();
    constexpr std::uint64_t kProvisionalBank = 33837056ULL;
    const CohortMemoryBudget budget{layout.total_bytes(), persistent_per_slot, kProvisionalBank};

    const auto decoupled_c32 = budget.total_bytes(32U, 32U);
    const auto legacy_c32 = budget.legacy_coupled_bytes(32U);
    const auto saved_c32 = budget.saved_bytes(32U, 32U);
    check(saved_c32 > 60ULL * 1024ULL * 1024ULL * 1024ULL,
          "decoupling saves > 60 GiB at C=32 compared to ~2.2 GB/slot coupled scratch");
    check(decoupled_c32 + saved_c32 == legacy_c32, "budget accounting identity holds");
    const auto decoupled_c64 = budget.total_bytes(64U, 64U);
    check(decoupled_c64 < 8ULL * 1024ULL * 1024ULL * 1024ULL,
          "decoupled arena + persistent C=64 GDN state remains bounded under 8 GiB");
}

void test_round_lease_and_fence_lifecycle() {
    using namespace strix::session;

    CohortArenaSpec spec;
    spec.max_verify_rows = 64U;
    spec.max_concurrency = 64U;
    spec.alignment = 256U;
    spec.budget_bytes = kCohortDefaultBudgetBytes;
    spec.region(ArenaRegion::hc_streams) = {4096ULL, 256U};
    spec.region(ArenaRegion::epoch_packets) = {1024ULL, 128U};

    const CohortExecutionArenaLayout layout(spec);

    // Reject unaligned base address and null fence.
    expect_throws([&] { CohortExecutionArena(layout, 0x1004ULL, [] { return true; }); },
                  "unaligned base address rejected");
    expect_throws([&] { CohortExecutionArena(layout, 0x10000ULL, nullptr); },
                  "null fence rejected");

    bool fence_ready = false;
    CohortExecutionArena arena(layout, 0x100000ULL, [&] { return fence_ready; });
    check(arena.available(), "fresh arena is available");

    // Out-of-bounds round requests are refused without modifying phase.
    check(!arena.try_acquire(0U, 1U).has_value(), "zero round_rows rejected");
    check(!arena.try_acquire(65U, 1U).has_value(), "round_rows > 64 rejected");
    check(!arena.try_acquire(1U, 0U).has_value(), "zero active_lanes rejected");
    check(!arena.try_acquire(1U, 65U).has_value(), "active_lanes > 64 rejected");
    check(arena.available(), "failed try_acquire leaves arena idle");

    // Acquire and complete explicitly.
    {
        auto lease = arena.try_acquire(24U, 8U);
        check(lease.has_value(), "valid acquire succeeds");
        check(!arena.available(), "borrowed arena is not available");
        check(!arena.try_acquire(16U, 4U).has_value(), "concurrent acquire refused");
        check(lease->round_id() == 1ULL && lease->active_rows() == 24U && lease->active_lanes() == 8U,
              "lease records round metadata");
        check(lease->region_address(ArenaRegion::hc_streams) == 0x100000ULL,
              "first region pointer matches aligned base");
        check(lease->region_address(ArenaRegion::epoch_packets) == 0x101000ULL,
              "second region pointer matches aligned offset");
        check((lease->region_address(ArenaRegion::epoch_packets) % 256ULL) == 0ULL,
              "device pointer preserves strict alignment");
        lease->complete();
    }
    check(arena.available(), "completed lease returns arena to idle immediately");

    // Uncompleted lease arms fence until fence_ready flips true.
    {
        auto lease = arena.try_acquire(64U, 64U);
        check(lease.has_value(), "C=64 64-row acquire succeeds");
    }
    check(!arena.available(), "uncompleted lease leaves fence armed");
    check(!arena.try_acquire(8U, 4U).has_value(), "cannot acquire while fenced");
    fence_ready = true;
    check(arena.available(), "fence completion releases arena");
    auto next = arena.try_acquire(16U, 32U);
    check(next.has_value() && next->round_id() == 3ULL, "re-acquire succeeds after fence");
    next->complete();
    check(arena.rounds_executed() == 3ULL && arena.peak_round_rows() == 64U && arena.peak_active_lanes() == 64U,
          "arena telemetry tracks rounds and peaks");
}

}  // namespace

int main() {
    test_layout_alignment_and_invariance();
    test_custom_alignment_and_budget_guards();
    test_memory_decoupling_accounting();
    test_round_lease_and_fence_lifecycle();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("cohort arena: PASS");
    return EXIT_SUCCESS;
}
