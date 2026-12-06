// Pass plan of the routed-expert prompt rows (strix/moe_prompt_pass_plan.hpp): coverage, the rows contract per pass,
// the reserved scratch rows, the 2048-row schedule it replaces, and the tile-batch bound the launches cover.
#include "strix/moe_prompt_pass_plan.hpp"
#include "strix/moe_route_bf16.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    namespace pp = strix::moe_prompt_pass;
    expect(pp::rows_for_choice(0U) == 2048U && pp::rows_for_choice(1U) == 4096U && pp::rows_for_choice(2U) == 8192U,
        "choices map to 2048 / 4096 / 8192");
    expect(pp::rows_for_choice(pp::kDefaultChoice) == 4096U && pp::rows_for_choice(7U) == 4096U, "default pass is 4096 rows");

    for (const unsigned pass : pp::kChoices) {
        bool covered = true, contract = true, reserved = true;
        for (unsigned rows = 16U; rows <= 3U * 8192U + 64U; rows += 8U) {
            const unsigned cap = pp::reserved_rows(rows, pass);
            unsigned sum = 0U, count = 0U;
            for (unsigned r0 = 0U; r0 < rows; ++count) {
                const unsigned n = pp::next_pass(rows - r0, pass);
                if (n < 16U || n % 8U != 0U) contract = false;
                if (n > cap) reserved = false;
                r0 += n;
                sum += n;
            }
            if (sum != rows || count != pp::pass_count(rows, pass)) covered = false;
        }
        expect(covered, "passes cover every row exactly once");
        expect(contract, "every pass has >= 16 rows and a multiple of 8");
        expect(reserved, "every pass fits the reserved scratch rows");
    }

    // The 2048-row schedule this plan replaces: next = left <= 2063 ? left : 2048, reserve = min(2064, rows rounded to 8).
    bool same = true;
    for (unsigned rows = 16U; rows <= 20000U; rows += 8U) {
        if (pp::reserved_rows(rows, 2048U) != std::min(2064U, (rows + 7U) / 8U * 8U)) same = false;
        for (unsigned r0 = 0U; r0 < rows;) {
            const unsigned left = rows - r0, legacy = left <= 2063U ? left : 2048U;
            if (pp::next_pass(left, 2048U) != legacy) same = false;
            r0 += legacy;
        }
    }
    expect(same, "STRIX_MOE_PROMPT_PASS_ROWS=2048 reproduces the previous schedule");

    // Qwen4 MoE geometry (256 experts, top-8): the traced 8K TURBO prompt launched grid Y = 512 per 2048-row pass.
    expect(!pp::wide_tile(2064U, 8U, 256U) && pp::wide_tile(3072U, 8U, 256U) && !pp::wide_tile(3064U, 8U, 256U),
        "128-row tile from 96 assignments per expert (3072 rows at 256 experts, top-8)");
    expect(pp::wide_tile(2048U, 8U, 128U), "128 experts: a 2048-row pass already takes the 128-row tile");
    expect(pp::tile_bound(2048U, 8U, 256U) == 512U, "2048-row pass: 512 batches of 64 rows");
    expect(pp::tile_bound(4096U, 8U, 256U) == 512U, "4096-row pass: 512 batches of 128 rows");
    expect(pp::prompt_tile_bound(8192U, 2048U, 8U, 256U) == 2048U, "8K prompt at 2048: 2048 batches");
    expect(pp::prompt_tile_bound(8192U, 4096U, 8U, 256U) == 1024U, "8K prompt at 4096: 1024 batches");
    expect(pp::prompt_tile_bound(32768U, 4096U, 8U, 256U) * 2U == pp::prompt_tile_bound(32768U, 2048U, 8U, 256U),
        "32K prompt: 4096-row passes halve the tile batches (weight decodes)");
    expect(pp::tile_bound(4096U, 8U, 256U) * 128U == pp::tile_bound(2048U, 8U, 256U) * 64U * 2U,
        "padded-row bound per row unchanged (16 per row)");
    expect(pp::pass_count(8192U, 4096U) == 2U && pp::pass_count(8200U, 4096U) == 2U && pp::pass_count(8216U, 4096U) == 3U,
        "joined tails under 16 rows");
    expect(pp::tile_bound(16U, 8U, 256U) == 128U, "tiny pass: bound by assignments");
    const auto full_bytes = 4096U * strix::moe_route_row_bytes(2048U, 8U, false);
    const auto compact_bytes = 4096U * strix::moe_route_row_bytes(2048U, 8U, true);
    expect(full_bytes == 256U * 1024U * 1024U && compact_bytes == full_bytes / 2U,
        "compact down slots halve the active 4096-row slot image");
    expect(pp::code_tile_rows(4096U, 8U, 256U) == 128U && pp::code_tile_rows(4096U, 10U, 512U) == 128U,
        "full BF16 code passes share a 128-route tile");
    expect(pp::code_tile_rows(4088U, 8U, 256U) == 32U && pp::code_tile_rows(4096U, 4U, 512U) == 32U &&
        pp::code_tile_rows(4096U, 8U, 0U) == 32U, "short or sparse BF16 code passes keep the 32-route tile");

    expect(pp::persistent_batch_workers(512U, 12U, 40U) == 4U, "worker count follows device processors");
    expect(pp::persistent_batch_workers(3U, 1U, 40U) == 3U, "short grid keeps the incumbent schedule");
    expect(pp::persistent_batch_workers(512U, 12U, 0U) == 512U, "unknown processor count keeps the schedule");
    for (unsigned n : {1U, 7U, 128U, 512U}) {
        const unsigned workers = pp::persistent_batch_workers(n, 12U, 40U);
        unsigned visits = 0U;
        for (unsigned worker = 0; worker < workers; ++worker)
            for (unsigned batch = worker; batch < n; batch += workers) ++visits;
        expect(visits == n, "workers cover complete and partial groups");
    }

    if (failures != 0) return EXIT_FAILURE;
    std::puts("moe prompt pass plan: PASS");
    return EXIT_SUCCESS;
}
