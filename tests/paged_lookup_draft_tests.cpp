// Decode binding of the paged trigram lookup drafter (strix/spec/lookup/paged_lookup_draft.hpp) over a recording
// device: the round of a slot on the host statement and on a device, the cohort prefetch, the queued append of the
// verified tokens (one launch per round, never a second upload), the oracle check, device retirement after a fault,
// slot reuse, rewind and the lossy slot. Every proposal is compared with the host statement. Host only.
#include "strix/spec/lookup/paged_lookup_draft.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace lk = strix::lookup::paged_engine;
namespace paged = strix::lookup::paged;

namespace {
#define LOOKUP_CHECK(c, ...)                                                                                           \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                  \
            std::fprintf(stderr, __VA_ARGS__);                                                                         \
            std::fprintf(stderr, "\n");                                                                                \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

// The device seam answered from the host images it is handed (what the HIP mirror holds byte for byte), with the
// call log a test asserts on and switches that make a call fail or return a row the host would not.
struct Log {
    std::uint32_t uploads = 0, commits = 0, commit_tokens = 0, queries = 0, query_lanes = 0;
    std::uint32_t largest_commit = 0;
    bool fail_query = false, fail_commit = false, fail_upload = false, corrupt = false, out_of_vocab = false;
    std::vector<std::uint32_t> mirrored;  // per slot: tokens the device holds
};
class RecordingDevice final : public lk::DraftDevice {
public:
    RecordingDevice(const lk::PagedLookupDraft** owner, Log& log, std::uint32_t slots, std::uint32_t stride)
        : owner_(owner), log_(log), stride_(stride) { log_.mirrored.assign(slots, 0U); }
    [[nodiscard]] std::uint32_t commit_stride() const noexcept override { return stride_; }
    [[nodiscard]] bool upload(const lk::PagedLookupEngineAdapter& adapter, std::uint32_t slot) override {
        if (log_.fail_upload) return false;
        ++log_.uploads;
        log_.mirrored[slot] = adapter.consumed(slot);
        return true;
    }
    [[nodiscard]] bool commit(const lk::PagedLookupEngineAdapter&, std::span<const lk::LaneTokens> lanes) override {
        if (log_.fail_commit) return false;
        ++log_.commits;
        for (const auto& lane : lanes) {
            LOOKUP_CHECK(!lane.tokens.empty() && lane.tokens.size() <= stride_, "a commit lane holds 1 .. stride tokens");
            log_.commit_tokens += static_cast<std::uint32_t>(lane.tokens.size());
            log_.largest_commit = std::max(log_.largest_commit, static_cast<std::uint32_t>(lane.tokens.size()));
            log_.mirrored[lane.slot] += static_cast<std::uint32_t>(lane.tokens.size());
        }
        return true;
    }
    [[nodiscard]] bool query(std::span<const lk::Lane> lanes, std::span<paged::Proposal> proposals) override {
        if (log_.fail_query) return false;
        ++log_.queries;
        log_.query_lanes += static_cast<std::uint32_t>(lanes.size());
        const std::uint32_t cap = paged::copy_cap(static_cast<std::uint32_t>(lanes.size()));
        for (std::size_t l = 0; l < lanes.size(); ++l) {
            const auto& adapter = (*owner_)->adapter();
            // The device answers from its own images: they must hold every committed token of the slot.
            LOOKUP_CHECK(log_.mirrored[lanes[l].slot] == adapter.consumed(lanes[l].slot),
                "a query runs after the slot's appends (device %u, host %u)", log_.mirrored[lanes[l].slot],
                adapter.consumed(lanes[l].slot));
            proposals[l] = adapter.host(lanes[l].slot).propose(lanes[l].pending, std::min(lanes[l].room, cap));
            if (log_.corrupt && proposals[l].count != 0U) proposals[l].tokens[0] ^= 1U;
            if (log_.out_of_vocab && proposals[l].count != 0U) proposals[l].tokens[0] = 0x7fffffffU;
        }
        return true;
    }

private:
    const lk::PagedLookupDraft** owner_;
    Log& log_;
    std::uint32_t stride_;
};

struct Fixture {
    Log log;
    const lk::PagedLookupDraft* self = nullptr;
    std::unique_ptr<lk::PagedLookupDraft> owner;
    Fixture(std::uint32_t slots, std::uint32_t capacity, bool device, bool oracle = false, std::uint32_t stride = 16U,
        std::uint32_t vocab = 100000U) {
        lk::PagedLookupDraft::Options options;
        options.config = {slots, capacity, 16U};
        options.vocab = vocab;
        options.check_oracle = oracle;
        owner = std::make_unique<lk::PagedLookupDraft>(options,
            device ? std::make_unique<RecordingDevice>(&self, log, slots, stride) : nullptr);
        self = owner.get();
    }
};

// A prompt whose phrase starts again at its end: the next tokens are a copy of the phrase.
std::vector<std::uint32_t> prompt_with_repeat(std::uint32_t base = 100U) {
    std::vector<std::uint32_t> prompt;
    for (std::uint32_t i = 0; i < 40U; ++i) prompt.push_back(base + i);
    for (std::uint32_t i = 0; i < 200U; ++i) prompt.push_back(9000U + i);
    for (std::uint32_t i = 0; i < 20U; ++i) prompt.push_back(base + i);
    return prompt;
}

bool same(const paged::Proposal& a, const paged::Proposal& b) {
    if (a.count != b.count) return false;
    for (std::uint32_t k = 0; k < a.count; ++k)
        if (a.tokens[k] != b.tokens[k]) return false;
    return true;
}

// The decode rounds of one slot: the lookup's drafts are verified against `truth`, the stream the target emits.
std::vector<paged::Proposal> decode(lk::PagedLookupDraft& owner, std::uint32_t slot, std::span<const std::uint32_t> truth,
    std::uint32_t room, std::uint32_t rounds) {
    std::vector<paged::Proposal> proposals;
    std::size_t at = 0;  // truth[at] is the pending token
    for (std::uint32_t round = 0; round < rounds && at + 1U < truth.size(); ++round) {
        const std::uint32_t pending = truth[at];
        const auto row = owner.propose(slot, pending, room, {}, false);
        proposals.push_back(row);
        std::uint32_t accepted = 0;
        while (accepted < row.count && at + 1U + accepted < truth.size() && row.tokens[accepted] == truth[at + 1U + accepted])
            ++accepted;
        // The target emits its own token after the accepted drafts.
        const std::size_t emitted = std::min<std::size_t>(accepted + 1U, truth.size() - at - 1U);
        owner.finish(slot, pending, truth.subspan(at + 1U, emitted), row.count, accepted);
        at += emitted;
    }
    return proposals;
}

void test_host_and_device_agree() {
    const auto prompt = prompt_with_repeat();
    std::vector<std::uint32_t> truth;  // the continuation: the phrase goes on, then leaves it
    for (std::uint32_t i = 20U; i < 40U; ++i) truth.push_back(100U + i);
    for (std::uint32_t i = 0; i < 12U; ++i) truth.push_back(50000U + i);
    Fixture host(1U, 4096U, false), device(1U, 4096U, true, true);
    const auto host_slot = host.owner->open(prompt), device_slot = device.owner->open(prompt);
    LOOKUP_CHECK(host_slot == 0U && device_slot == 0U, "the first request takes slot 0");
    LOOKUP_CHECK(!host.owner->device_bound() && device.owner->device_live() && device.log.uploads == 1U, "one upload at open");
    const auto host_rows = decode(*host.owner, 0U, truth, 7U, 16U);
    const auto device_rows = decode(*device.owner, 0U, truth, 7U, 16U);
    LOOKUP_CHECK(host_rows.size() == device_rows.size(), "the same rounds");
    for (std::size_t r = 0; r < host_rows.size(); ++r)
        LOOKUP_CHECK(same(host_rows[r], device_rows[r]), "round %zu: the device row equals the host statement", r);
    LOOKUP_CHECK(host_rows[0].count == 7U && host_rows[0].tokens[0] == 121U && host_rows[0].tokens[6] == 127U,
        "the first round copies the phrase at the window's room");
    const auto& h = host.owner->stats();
    const auto& d = device.owner->stats();
    LOOKUP_CHECK(h.hits != 0U && h.accepted != 0U && h.proposed == d.proposed && h.accepted == d.accepted &&
        h.committed == d.committed && h.hits == d.hits, "the same counts on both owners");
    LOOKUP_CHECK(d.oracle_checks == d.probes && d.oracle_mismatches == 0U && d.device_faults == 0U, "oracle: every row checked");
    // The history is never uploaded again: the verified tokens reach the device as appends before the next query.
    LOOKUP_CHECK(device.log.uploads == 1U && d.device_uploads == 1U && device.log.commits != 0U &&
        d.device_commit_tokens == device.log.commit_tokens, "appends, not uploads");
    device.owner->flush();
    LOOKUP_CHECK(device.log.mirrored[0] == device.owner->adapter().consumed(0U), "after flush the device holds the history");
    LOOKUP_CHECK(device.owner->receipt().find("\"device\":\"live\"") != std::string::npos &&
        host.owner->receipt().find("\"device\":\"host\"") != std::string::npos, "receipt device state");
}

void test_declines_and_cancel() {
    Fixture f(1U, 4096U, false);
    const auto prompt = prompt_with_repeat();
    LOOKUP_CHECK(f.owner->open(prompt) == 0U, "slot");
    LOOKUP_CHECK(f.owner->propose(0U, 120U, 0U, {}, false).count == 0U && f.owner->stats().no_room == 1U, "no room");
    LOOKUP_CHECK(f.owner->propose(0U, 120U, 7U, {}, true).count == 0U && f.owner->stats().priority == 1U, "a higher-priority source drafted");
    const std::vector<std::uint32_t> stops{123U};
    const auto stopped = f.owner->propose(0U, 120U, 7U, stops, false);
    LOOKUP_CHECK(stopped.count == 3U && stopped.tokens[2] == 123U, "a stop id ends the copy on the row that proposes it");
    f.owner->cancel(0U);
    LOOKUP_CHECK(f.owner->stats().cancelled == 1U && f.owner->adapter().consumed(0U) == prompt.size(), "a cancelled round commits nothing");
    // A round that emitted nothing is a cancel.
    static_cast<void>(f.owner->propose(0U, 120U, 7U, {}, false));
    f.owner->finish(0U, 120U, {}, 0U, 0U);
    LOOKUP_CHECK(f.owner->stats().cancelled == 2U && f.owner->adapter().consumed(0U) == prompt.size(), "empty finish cancels");
    // A miss proposes nothing and counts a probe.
    LOOKUP_CHECK(f.owner->propose(0U, 77777U, 7U, {}, false).count == 0U, "no match, no proposal");
    // The cohort copy cap bounds the row.
    LOOKUP_CHECK(f.owner->propose(0U, 120U, 15U, {}, false, 8U).count == 7U, "more than four lanes copy seven");
    LOOKUP_CHECK(f.owner->propose(0U, 120U, 15U, {}, false, 4U).count == 15U, "up to four lanes copy fifteen");
}

void test_cohort_prefetch() {
    constexpr std::uint32_t kLanes = 8U;
    Fixture f(kLanes, 2048U, true, true);
    std::vector<lk::Lane> lanes;
    for (std::uint32_t slot = 0; slot < kLanes; ++slot) {
        LOOKUP_CHECK(f.owner->open(prompt_with_repeat(100U + 1000U * slot)) == slot, "slots open in order");
        lanes.push_back({slot, 120U + 1000U * slot, lk::lane_room(8U, paged::kMaxHistory, 64U), {}});
    }
    LOOKUP_CHECK(!f.owner->open(prompt_with_repeat()), "a full owner has no slot (the request drafts without the lookup)");
    const std::uint32_t queries = f.log.queries;
    f.owner->prefetch(lanes);
    LOOKUP_CHECK(f.log.queries == queries + 1U && f.log.query_lanes == kLanes && f.owner->stats().prefetch_rounds == 1U,
        "one device query for the cohort round");
    for (std::uint32_t slot = 0; slot < kLanes; ++slot) {
        const auto row = f.owner->propose(slot, lanes[slot].pending, 7U, {}, false, kLanes);
        LOOKUP_CHECK(row.count == 7U && row.tokens[0] == 121U + 1000U * slot, "lane %u reads its cohort row", slot);
    }
    LOOKUP_CHECK(f.log.queries == queries + 1U && f.owner->stats().prefetch_used == kLanes, "no lane queried again");
    // Verified rounds of every lane reach the device in one append launch before the next query.
    const std::uint32_t commits = f.log.commits;
    for (std::uint32_t slot = 0; slot < kLanes; ++slot) {
        const std::uint32_t base = 100U + 1000U * slot;
        const std::vector<std::uint32_t> emitted{base + 21U, base + 22U, base + 23U};
        f.owner->finish(slot, base + 20U, emitted, 7U, 2U);
        lanes[slot].pending = base + 23U;
    }
    LOOKUP_CHECK(f.log.commits == commits, "appends wait for the next query");
    f.owner->prefetch(lanes);
    LOOKUP_CHECK(f.log.commits == commits + 1U && f.log.largest_commit == 3U, "one append launch carries every lane");
    // A row prefetched for another pending token is not used.
    const auto other = f.owner->propose(0U, 77777U, 7U, {}, false, kLanes);
    LOOKUP_CHECK(other.count == 0U && f.log.queries == queries + 3U, "a different pending token queries again");
    // A slot returns to the owner and is reused.
    f.owner->close(3U);
    LOOKUP_CHECK(f.owner->open(prompt_with_repeat(40000U)) == 3U, "the lowest free slot is reused");
    LOOKUP_CHECK(f.owner->propose(3U, 40020U, 7U, {}, false).tokens[0] == 40021U, "the reused slot holds the new history");
    LOOKUP_CHECK(f.owner->stats().oracle_mismatches == 0U, "oracle: no mismatch");
}

void test_commit_stride() {
    // A round longer than the device's stride takes further launches; nothing is dropped.
    Fixture f(1U, 4096U, true, true, 4U);
    LOOKUP_CHECK(f.owner->open(prompt_with_repeat()) == 0U, "slot");
    std::vector<std::uint32_t> emitted;
    for (std::uint32_t i = 21U; i < 32U; ++i) emitted.push_back(100U + i);
    static_cast<void>(f.owner->propose(0U, 120U, 15U, {}, false));
    f.owner->finish(0U, 120U, emitted, 10U, 10U);
    f.owner->flush();
    LOOKUP_CHECK(f.log.commits == 3U && f.log.largest_commit == 4U && f.log.commit_tokens == emitted.size(),
        "11 tokens at stride 4 are three launches (%u, %u)", f.log.commits, f.log.commit_tokens);
    LOOKUP_CHECK(f.log.mirrored[0] == f.owner->adapter().consumed(0U), "the device holds every token");
    bool threw = false;
    try { Fixture zero(1U, 4096U, true, false, 0U); } catch (const std::invalid_argument&) { threw = true; }
    LOOKUP_CHECK(threw, "a device without a commit stride is refused");
}

void test_faults_and_oracle() {
    const auto prompt = prompt_with_repeat();
    // A wrong device row is counted and the host row is used.
    Fixture wrong(1U, 4096U, true, true);
    LOOKUP_CHECK(wrong.owner->open(prompt) == 0U, "slot");
    wrong.log.corrupt = true;
    const auto row = wrong.owner->propose(0U, 120U, 7U, {}, false);
    LOOKUP_CHECK(row.count == 7U && row.tokens[0] == 121U && wrong.owner->stats().oracle_mismatches == 1U,
        "the oracle replaces a wrong device row");
    // Without the oracle a row outside the vocabulary is dropped (never proposed).
    Fixture stray(1U, 4096U, true, false);
    LOOKUP_CHECK(stray.owner->open(prompt) == 0U, "slot");
    stray.log.out_of_vocab = true;
    LOOKUP_CHECK(stray.owner->propose(0U, 120U, 7U, {}, false).count == 0U, "an id past the vocabulary is not a draft");
    // A failed query retires the device: the host statement serves that round and every later one.
    Fixture fault(2U, 4096U, true);
    LOOKUP_CHECK(fault.owner->open(prompt) == 0U && fault.owner->open(prompt) == 1U, "slots");
    fault.log.fail_query = true;
    const auto served = fault.owner->propose(0U, 120U, 7U, {}, false);
    LOOKUP_CHECK(served.count == 7U && served.tokens[0] == 121U && !fault.owner->device_live() && fault.owner->device_bound() &&
        fault.owner->stats().device_faults == 1U, "a query fault falls back to the host statement");
    const std::uint32_t queries = fault.log.queries;
    const std::vector<std::uint32_t> emitted{121U, 122U};
    fault.owner->finish(0U, 120U, emitted, 7U, 1U);
    LOOKUP_CHECK(fault.owner->propose(0U, 122U, 7U, {}, false).tokens[0] == 123U && fault.log.queries == queries &&
        fault.log.commits == 0U, "a retired device takes no further call");
    LOOKUP_CHECK(fault.owner->receipt().find("\"device\":\"retired\"") != std::string::npos, "receipt names the retirement");
    // A failed append and a failed upload retire it as well.
    Fixture append(1U, 4096U, true);
    LOOKUP_CHECK(append.owner->open(prompt) == 0U, "slot");
    static_cast<void>(append.owner->propose(0U, 120U, 7U, {}, false));
    append.owner->finish(0U, 120U, emitted, 7U, 1U);
    append.log.fail_commit = true;
    LOOKUP_CHECK(append.owner->propose(0U, 122U, 7U, {}, false).tokens[0] == 123U && !append.owner->device_live(),
        "an append fault falls back to the host statement");
    Fixture upload(1U, 4096U, true);
    upload.log.fail_upload = true;
    LOOKUP_CHECK(upload.owner->open(prompt) == 0U && !upload.owner->device_live() &&
        upload.owner->propose(0U, 120U, 7U, {}, false).count == 7U, "an upload fault falls back to the host statement");
}

void test_rewind_and_lossy() {
    Fixture f(1U, 300U, true, true);
    const auto prompt = prompt_with_repeat();  // 260 tokens of a 300-token slot
    LOOKUP_CHECK(f.owner->open(prompt) == 0U, "slot");
    // A restored shorter prefix: host rebuild, then the slot is uploaded whole.
    f.owner->rewind(0U, 250U);
    LOOKUP_CHECK(f.owner->adapter().consumed(0U) == 250U && f.log.uploads == 2U && f.log.mirrored[0] == 250U, "rewind uploads the slot");
    LOOKUP_CHECK(f.owner->propose(0U, 110U, 7U, {}, false).tokens[0] == 111U, "the rewound history proposes from its end");
    f.owner->cancel(0U);
    // Tokens past the slot bound are dropped: the slot stops proposing and nothing more is mirrored.
    std::vector<std::uint32_t> flood(80U);
    for (std::uint32_t i = 0; i < flood.size(); ++i) flood[i] = 70000U + i;
    static_cast<void>(f.owner->propose(0U, 110U, 7U, {}, false));
    f.owner->finish(0U, 110U, flood, 7U, 0U);
    LOOKUP_CHECK(!f.owner->adapter().proposing(0U), "a slot that dropped tokens stops proposing");
    const std::uint32_t commits = f.log.commits;
    LOOKUP_CHECK(f.owner->propose(0U, 70079U, 7U, {}, false).count == 0U && f.owner->stats().lossy == 1U && f.log.commits == commits,
        "a lossy slot proposes nothing and mirrors nothing");
    // A rewind to a whole prefix restores it.
    f.owner->rewind(0U, 250U);
    LOOKUP_CHECK(f.owner->adapter().proposing(0U) && f.owner->propose(0U, 110U, 7U, {}, false).count == 7U, "rewind restores the slot");
    // A prompt longer than the slot leaves it not proposing.
    Fixture small(1U, 64U, false);
    LOOKUP_CHECK(small.owner->open(prompt) == 0U && small.owner->propose(0U, 120U, 7U, {}, false).count == 0U, "an oversized prompt");
}
}  // namespace

int main() {
    test_host_and_device_agree();
    test_declines_and_cancel();
    test_cohort_prefetch();
    test_commit_stride();
    test_faults_and_oracle();
    test_rewind_and_lossy();
    std::puts("paged lookup draft tests: ok");
    return 0;
}
