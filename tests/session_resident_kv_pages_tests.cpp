#include "strix/session/resident_kv_pages.hpp"
#include "strix/lowprec/kv_q.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <latch>
#include <thread>

namespace {

namespace kv = strix::kv;
using namespace strix::session;

std::shared_ptr<const void> slab_bytes(const ResidentKvSlabLayout& slab) {
    return std::shared_ptr<const void>(new std::byte[static_cast<std::size_t>(slab.bytes)], [](const void* storage) {
        delete[] static_cast<const std::byte*>(storage);
    });
}

void exact_budget_and_pins() {
    const auto slab = *resident_kv_slab_layout(kv::Form::bf16, {2, 128}, 16, 3);
    KvCapacity capacity(slab.bytes + 128U, 128U, 2U);
    {
        auto pool = ResidentKvPool(capacity, slab, slab_bytes);
        assert(capacity.reserved_bytes() == slab.bytes + 128U);
        KvCapacity insufficient(slab.bytes - 1U, 0U, 1U);
        bool refused = false;
        try {
            (void)ResidentKvPool(insufficient, slab, slab_bytes);
        } catch (const std::length_error&) {
            refused = true;
        }
        assert(refused && insufficient.reserved_bytes() == 0U);

        ResidentKvVisit live(pool, 1024U, 24U, 16U, kv::Role::target, 1U, 17U);
        assert(live.stage(15U));
        assert(live.staged().end == 15U && live.snapshot().end == 0U);
        live.commit(15U);
        const auto saved = live.capture();
        auto old = saved.table.owners.read(0).id();
        assert(live.stage(16U)); // replacement tail and one new page
        const auto tail = live.tail_copy();
        assert(tail && tail->source == old && tail->destination != old && pool.used_pages() == 3U);
        ResidentKvVisit other(pool, 1024U, 24U, 16U);
        assert(!other.stage(1U) && other.snapshot().end == 0U);
        {
            const auto reader = live.staged();
            live.commit(1U);
            assert(live.snapshot().end == 16U && pool.used_pages() == 3U);
            assert(reader.end == 31U && reader.owners.size() == 2U);
        }
        assert(pool.used_pages() == 2U);
        live.restore(saved);
        assert(live.snapshot().end == 15U && pool.used_pages() == 1U);
        assert(live.stage(1U));
        live.commit(0U);
        assert(live.snapshot().end == 15U && pool.used_pages() == 1U);
        std::array<std::uint32_t, 3> directory{};
        live.snapshot().copy_ids(directory);
        assert((directory == std::array{old, UINT32_MAX, UINT32_MAX}));

        ResidentKvVisit draft(pool, 1024U, 24U, 16U, kv::Role::draft, 1U, 17U);
        refused = false;
        try {
            draft.restore(saved);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        assert(refused && pool.high_water() == 3U);
    }
    assert(capacity.reserved_bytes() == 128U);
}

void sliding_admission_and_concurrency() {
    assert(resident_kv_visit_page_bound(1'048'576U, 0U, 128U, 128U) == 8193U);
    assert(resident_kv_visit_page_bound(1'048'576U, 1024U, 128U, 128U) == 11U);
    assert(!resident_kv_slab_layout(kv::Form::nvfp4_g16_row, {2, 128}, UINT32_MAX, 2));
    const auto slab = *resident_kv_slab_layout(kv::Form::e4m3_e8m0_g32, {1, 32}, 4, 4);
    KvCapacity capacity(slab.bytes, 0U, 2U);
    auto pool = ResidentKvPool(capacity, slab, slab_bytes);
    ResidentKvVisit a(pool, 32, 5, 12), b(pool, 32, 5, 12);
    std::latch ready(2), held(2);
    std::atomic<unsigned> admitted{0};
    const auto stage = [&](ResidentKvVisit& visit) {
        ready.arrive_and_wait();
        const bool accepted = visit.stage(12);
        if (accepted) ++admitted;
        held.arrive_and_wait();
        if (accepted) visit.commit(12);
    };
    std::jthread left(stage, std::ref(a)), right(stage, std::ref(b));
    left.join();
    right.join();
    assert(admitted == 1U && pool.high_water() == 3U && pool.used_pages() == 2U);
    auto& accepted = a.snapshot().end == 12U ? a : b;
    assert(accepted.snapshot().first_page == 1U);
    assert(accepted.stage(4U));
    accepted.commit(4U);
    assert(accepted.snapshot().first_page == 2U && accepted.snapshot().end == 16U && pool.used_pages() == 2U);
}

void logical_masks_and_split() {
    namespace reader = strix::lowprec::kv_q;
    strix::lowprec::KvQReadArgs args{};
    constexpr std::array<std::uint32_t, 3> pages{2U, UINT32_MAX, 0U};
    constexpr std::array<std::uint32_t, 2> limits{2U, 4U};
    constexpr std::array<std::uint64_t, 5> keys{1'048'449U, 1'048'576U, 1'048'581U, 1'048'703U, 1'048'704U};
    args.selection = {nullptr, 384U, limits.data(), pages.data(), 128U, 8'191U, pages.size(), keys.data()};
    args.query_position = 1'048'576U;
    args.window = 128U;
    assert(reader::physical_row(args, 0U) == 257U && reader::physical_row(args, 1U) == 384U &&
           reader::physical_row(args, 4U) == 0U);
    assert(reader::key_visible(args, 0U, 0U) && !reader::key_visible(args, 0U, 2U) &&
           !reader::key_visible(args, 1U, 0U));
    args.selection = {};
    args.kv_position = 1'047'999U;
    args.query_position = 1'048'576U;
    args.window = 0U;
    const auto split = reader::split_tile(args, 0U, 1U, 578U);
    assert(split.plan.splits > 1U && split.interval(0U).begin == 0U &&
           split.interval(split.plan.splits - 1U).end == 578U);
    for (unsigned i = 1U; i < split.plan.splits; ++i)
        assert(split.interval(i - 1U).end == split.interval(i).begin);
    const reader::SplitWorkspace too_large{UINT32_MAX, UINT32_MAX, UINT32_MAX, 256U, 64U};
    assert(too_large.bytes() == 0U);
}

} // namespace

int main() {
    exact_budget_and_pins();
    sliding_admission_and_concurrency();
    logical_masks_and_split();
}
