// Device fixture of the HIP paged lookup device (src/spec/mtp/hip/hip_mtp_paged_lookup.hip) under the shared draft
// owner (strix/spec/lookup/paged_lookup_draft.hpp): decode rounds of one lane and of an eight-lane cohort with the
// oracle on, so every device proposal is compared with the host statement of the same query; the appends of the
// verified tokens and a rewind are part of the rounds. Exit 77: no device.
#include "strix/spec/mtp/hip_mtp_paged_lookup.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace lk = strix::lookup::paged_engine;
namespace paged = strix::lookup::paged;

namespace {
#define FIXTURE_CHECK(c, ...)                                                                                          \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                  \
            std::fprintf(stderr, __VA_ARGS__);                                                                         \
            std::fprintf(stderr, "\n");                                                                                \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

std::vector<std::uint32_t> prompt_with_repeat(std::uint32_t base) {
    std::vector<std::uint32_t> prompt;
    for (std::uint32_t i = 0; i < 40U; ++i) prompt.push_back(base + i);
    for (std::uint32_t i = 0; i < 3000U; ++i) prompt.push_back(90000U + (i * 7919U) % 50000U);
    for (std::uint32_t i = 0; i < 20U; ++i) prompt.push_back(base + i);
    return prompt;
}

void run(std::uint32_t lanes) {
    lk::PagedLookupDraft::Options options;
    options.config = {lanes, 65536U, 8U};
    options.vocab = 248320U;
    options.check_oracle = true;
    const auto owner = strix::make_hip_paged_lookup_draft(options);
    FIXTURE_CHECK(owner->device_live(), "the device images are bound");
    std::vector<lk::Lane> round;
    for (std::uint32_t slot = 0; slot < lanes; ++slot) {
        FIXTURE_CHECK(owner->open(prompt_with_repeat(100U + 1000U * slot)) == slot, "slot %u", slot);
        round.push_back({slot, 120U + 1000U * slot, lk::lane_room(8U, paged::kMaxHistory, 64U), {}});
    }
    // Rounds: the phrase is copied (the target accepts the copy), then the stream leaves it.
    for (std::uint32_t step = 0; step < 6U; ++step) {
        owner->prefetch(round);
        for (std::uint32_t slot = 0; slot < lanes; ++slot) {
            const std::uint32_t pending = round[slot].pending;
            const auto row = owner->propose(slot, pending, 7U, {}, false, lanes);
            std::vector<std::uint32_t> emitted;
            if (step < 2U) {
                FIXTURE_CHECK(row.count == 7U && row.tokens[0] == pending + 1U, "lane %u step %u copies the phrase", slot, step);
                emitted.assign(row.tokens, row.tokens + 3U);
            } else {
                emitted = {200000U + 16U * slot + step};  // rejected drafts: the target's own token
            }
            owner->finish(slot, pending, emitted, row.count, step < 2U ? 3U : 0U);
            round[slot].pending = emitted.back();
        }
    }
    // A restored shorter prefix uploads the slot again; the next query reads the rebuilt images.
    owner->rewind(0U, 3050U);
    FIXTURE_CHECK(owner->propose(0U, 110U, 7U, {}, false).count == 7U, "the rewound slot proposes from its history");
    owner->cancel(0U);
    owner->flush();
    const auto& stats = owner->stats();
    FIXTURE_CHECK(owner->device_live() && stats.device_faults == 0U, "no device fault");
    FIXTURE_CHECK(stats.oracle_checks == stats.probes && stats.oracle_mismatches == 0U,
        "every device proposal equals the host statement (%llu checks, %llu mismatches)",
        static_cast<unsigned long long>(stats.oracle_checks), static_cast<unsigned long long>(stats.oracle_mismatches));
    FIXTURE_CHECK(stats.device_queries != 0U && stats.device_commits != 0U && stats.device_uploads == lanes + 1U,
        "queries, appends and one upload per open plus the rewind");
    if (lanes > 1U) FIXTURE_CHECK(stats.prefetch_used != 0U, "cohort rows are read from the round's one query");
    std::printf("hip mtp paged lookup: lanes=%u %s\n", lanes, owner->receipt().c_str());
}
}  // namespace

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::puts("hip mtp paged lookup tests: no device, skipped");
        return 77;
    }
    run(1U);
    run(8U);
    std::puts("hip mtp paged lookup tests: ok");
    return 0;
}
