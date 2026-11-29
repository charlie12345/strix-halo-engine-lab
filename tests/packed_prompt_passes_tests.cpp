// Host test of PackedSlotCohort::set_prompt_passes (strix/serve/packed_slot_cohort.hpp): unset, a prompt shares the
// decode forward's rows and may ride in it (the incumbent geometry); set, a pass of prompts alone takes up to its rows in
// at most its members, a verify forward keeps the row limit and prompts do not ride in decode rounds.
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/session/slot_book.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {
namespace sv = strix::serve;
namespace ss = strix::session;

constexpr std::uint32_t kVocab = 997, kRows = 4, kPromptRows = 16;
std::uint32_t pick(std::uint32_t t, std::uint32_t pos) { return (t * 17U + pos * 3U + 1U) % kVocab; }

struct Engine {
    ss::SlotBook book;
    std::uint32_t widest = 0;
    [[nodiscard]] std::uint32_t vocab() const { return kVocab; }
    void configure_slots(std::uint32_t n) { book.configure(n, 4096, kPromptRows); }
    void reset_slot(std::uint32_t s) { book.reset(s); }
    void release_slot(std::uint32_t s) { book.set_committed(s, 0); }
    void forward_slots(std::span<const ss::SlotRows> groups, std::span<const std::uint32_t> tokens, std::uint32_t eager,
                       std::span<std::uint32_t> top) {
        const auto& plan = book.plan(groups);
        CHECK(book.planned_rows() == tokens.size() && top.size() == tokens.size());
        widest = std::max(widest, book.planned_rows());
        for (const auto& g : plan)
            for (std::uint32_t r = 0; r < g.rows; ++r) top[g.row0 + r] = pick(tokens[g.row0 + r], g.pos0 + r);
        book.finish_eager(eager);
    }
    void commit_slots(std::span<const std::uint32_t> keep) { book.commit(keep); }
    void read_slot_logits(std::uint32_t, std::span<float> logits) const { std::fill(logits.begin(), logits.end(), 0.0F); }
};

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    Engine engine;
    sv::PackedSlotCohort<Engine> cohort(engine, 3, kRows, 4096);
    CHECK(cohort.forward_prompt_rows().enabled() && cohort.prompt_group_capacity().rows == kRows);
    const std::vector<std::uint32_t> wide(12, 7U), other(5, 9U);
    CHECK(throws([&] { cohort.prefill(0, wide, true); }));                     // default: wider than the forward
    CHECK(throws([&] { cohort.set_prompt_passes({kRows - 1U, 1U, false}); }));  // narrower than the forward
    CHECK(throws([&] { cohort.set_prompt_passes({kPromptRows, 4U, false}); })); // members above the slots
    cohort.set_prompt_passes({kPromptRows, 1U, false});
    CHECK(!cohort.forward_prompt_rows().enabled());
    CHECK(cohort.prompt_group_capacity().rows == kPromptRows && cohort.prompt_group_capacity().members == 1U);
    cohort.prefill(0, wide, true);
    CHECK(engine.widest == 12U && engine.book.committed(0) == 12U && cohort.prefill_top(0) == pick(7U, 11U));
    const sv::CohortPrompt two[] = {{1, other, true}, {2, other, true}};
    CHECK(throws([&] { cohort.prefill_group(two); }));  // one member per prompt pass
    cohort.prefill(1, other, true);
    const sv::CohortGroup groups[] = {{.lane = 0, .rows = 2}, {.lane = 1, .rows = 2}};
    const std::uint32_t ids[] = {1, 2, 3, 4};
    std::uint32_t top[4] = {};
    cohort.verify(groups, ids, top);
    CHECK(top[0] == pick(1U, 12U) && top[1] == pick(2U, 13U) && top[2] == pick(3U, 5U) && top[3] == pick(4U, 6U));
    const std::uint32_t keep[] = {1, 2};
    cohort.commit(keep);
    CHECK(engine.book.committed(0) == 13U && engine.book.committed(1) == 7U);
    const sv::CohortGroup over[] = {{.lane = 0, .rows = 3}, {.lane = 1, .rows = 2}};
    const std::uint32_t five[] = {1, 2, 3, 4, 5};
    std::uint32_t top5[5] = {};
    CHECK(throws([&] { cohort.verify(over, five, top5); }));  // a verify forward keeps the row limit
    std::printf("packed prompt passes tests: PASS\n");
    return 0;
}
