// Grid admission of the fused recurrence core (src/ops/recur/gated_delta_core_grid.hpp).
// 1. Rule: whole-grid admission is unchanged; the pairwise form is admitted only on request, on a plain launch, for an
//    even grid with room for one pair.
// 2. Model: the kernel's ticket protocol (a block takes the next arrival ticket, head = ticket / 2, half = ticket % 2,
//    and waits only for the other half of its head, chunk by chunk) run on a device with `capacity` co-resident blocks
//    finishes every block for every admitted pairwise grid, runs at most `capacity` blocks at once, and gives every
//    head both of its halves exactly once. The same model deadlocks on the grids the rule refuses for residency
//    (capacity 1), which is why the rule asks for two.
#include "ops/recur/gated_delta_core_grid.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace strix::ops::recur::gdn_core;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

// One block: its ticket, the chunks it has finished, and whether it has returned.
struct Block {
    std::uint32_t ticket = 0;
    std::uint32_t done = 0;
    bool finished = false;
};

struct Run {
    bool completed = false;
    std::uint32_t peak = 0;               // most blocks resident at once
    std::vector<std::uint32_t> halves;    // blocks that ran per head
};

// Dispatch as slots free; a resident block finishes chunk n only after its partner published chunk n (the partner has
// started and reached chunk n). `ring` bounds how far a block may run ahead of what its partner consumed.
Run simulate(std::uint32_t capacity, std::uint32_t blocks, std::uint32_t chunks, std::uint32_t ring) {
    Run run;
    run.halves.assign(blocks / 2U + 1U, 0U);
    std::vector<Block> resident;
    std::vector<std::uint32_t> published(blocks, 0U);   // chunks published per ticket
    std::uint32_t next_ticket = 0, finished = 0;
    for (std::uint64_t step = 0; step < std::uint64_t{blocks} * (chunks + 2U) * 4U + 16U; ++step) {
        while (resident.size() < capacity && next_ticket < blocks) {
            resident.push_back(Block{next_ticket, 0U, false});
            ++run.halves[next_ticket / 2U];
            ++next_ticket;
        }
        run.peak = std::max<std::uint32_t>(run.peak, static_cast<std::uint32_t>(resident.size()));
        bool progress = false;
        for (auto& block : resident) {
            const auto partner = block.ticket ^ 1U;
            const bool partner_started = partner < next_ticket;
            // Publish: at most `ring` chunks ahead of the partner's consumption (its finished chunks).
            const auto partner_done = partner_started ? published[partner] : 0U;
            if (published[block.ticket] < chunks && published[block.ticket] < block.done + 1U &&
                published[block.ticket] < (partner_started ? partner_done : 0U) + ring) {
                ++published[block.ticket];
                progress = true;
            }
            // Finish chunk n: own and partner partial sums of chunk n are published.
            if (block.done < chunks && published[block.ticket] > block.done && partner_started && published[partner] > block.done) {
                ++block.done;
                progress = true;
            }
            if (block.done == chunks && !block.finished) {
                block.finished = true;
                progress = true;
            }
        }
        for (std::size_t i = 0; i < resident.size();) {
            if (resident[i].finished) {
                resident[i] = resident.back();
                resident.pop_back();
                ++finished;
            } else ++i;
        }
        if (finished == blocks) { run.completed = true; return run; }
        if (!progress && resident.size() == capacity) return run;   // every slot waits: stranded
        if (!progress && next_ticket == blocks) return run;
    }
    return run;
}
}  // namespace

int main() {
    // 1. The rule.
    static_assert(core_grid(40U, 32U, false, false) == CoreGrid::whole);
    static_assert(core_grid(40U, 32U, true, true) == CoreGrid::whole);
    static_assert(core_grid(40U, 40U, false, false) == CoreGrid::whole);
    static_assert(core_grid(40U, 64U, false, false) == CoreGrid::declined, "the incumbent admission is unchanged");
    static_assert(core_grid(40U, 64U, false, true) == CoreGrid::pairwise);
    static_assert(core_grid(40U, 64U, true, true) == CoreGrid::declined, "a cooperative launch keeps whole-grid residency");
    static_assert(core_grid(1U, 64U, false, true) == CoreGrid::declined, "one block cannot hold a pair");
    static_assert(core_grid(2U, 64U, false, true) == CoreGrid::pairwise);
    static_assert(core_grid(40U, 63U, false, true) == CoreGrid::declined, "an odd grid has an unpaired block");
    static_assert(core_grid(0U, 64U, false, true) == CoreGrid::declined, "unknown capacity declines");
    static_assert(core_grid(40U, 0U, false, true) == CoreGrid::declined);
    static_assert(core_grid_admitted(40U, 64U, false, true) && !core_grid_admitted(40U, 64U, false, false));
    static_assert(core_grid_concurrent_pairs(40U, 32U, false, false) == 16U);
    static_assert(core_grid_concurrent_pairs(40U, 64U, false, true) == 20U);
    static_assert(core_grid_concurrent_pairs(41U, 64U, false, true) == 20U);
    static_assert(core_grid_concurrent_pairs(40U, 64U, false, false) == 0U);

    // 2. The ticket protocol under every admitted grid: all blocks finish, never more than the capacity at once, two
    //    halves per head. Chunk counts cover a ring shorter and longer than the call.
    for (const std::uint32_t capacity : {2U, 3U, 5U, 8U, 39U, 40U, 41U, 64U, 100U})
        for (const std::uint32_t heads : {1U, 2U, 16U, 20U, 21U, 32U, 48U})
            for (const std::uint32_t chunks : {1U, 3U, 9U})
                for (const std::uint32_t ring : {1U, 2U, 4U}) {
                    const std::uint32_t blocks = heads * 2U;
                    if (!core_grid_admitted(capacity, blocks, false, true)) continue;
                    const auto run = simulate(capacity, blocks, chunks, ring);
                    check(run.completed, "an admitted grid completes");
                    check(run.peak <= capacity, "never more blocks resident than the capacity");
                    for (std::uint32_t head = 0; head < heads; ++head) check(run.halves[head] == 2U, "each head runs both halves once");
                }
    // The grid the rule refuses for residency strands in the same model: one slot can never hold a pair.
    check(!simulate(1U, 4U, 3U, 2U).completed, "capacity 1 strands the first block");
    std::puts("recur gdn core grid: ok");
    return 0;
}
