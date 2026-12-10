// Round bookkeeping of the block drafter's acceptance arm (spec::dflash::PostMixShadow,
// strix/spec/dflash/post_mix_drafter.hpp), host only: the fixed-depth speculative loop stated against a scripted
// proposer. A round opens at an anchor the target generated, accepts the proposal while the target's next inputs equal
// it, and closes on the first id that differs or that follows the last proposal; accept() receives the accepted ids
// plus the closing id (ChainDrafter::accept), and the closing id is the next anchor.
#include "strix/spec/dflash/post_mix_drafter.hpp"

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

namespace {

using strix::spec::dflash::PostMixShadow;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

struct Script {
    // The proposal at an anchor position: the true stream shifted, wrong from `wrong_from` proposals on.
    std::vector<std::uint32_t> stream;
    std::vector<std::uint32_t> correct_at;  // [position] -> proposals that match the stream
    std::vector<std::uint64_t> anchors;
    std::vector<std::vector<std::uint32_t>> accepted;
    std::uint64_t committed = 0U;           // positions the drafter holds after its accepts
    bool anchors_follow = true;

    void propose(std::uint32_t anchor, std::uint64_t position, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        if (anchor != stream[position]) anchors_follow = false;
        anchors.push_back(position);
        for (std::uint32_t j = 0U; j < depth; ++j) {
            const auto at = position + 1U + j;
            const bool right = j < correct_at[position] && at < stream.size();
            out.push_back(right ? stream[at] : 0xdeadU + j);
        }
    }
    void accept(std::span<const std::uint32_t> emitted) {
        accepted.emplace_back(emitted.begin(), emitted.end());
        committed += emitted.size();
    }
};

void run(PostMixShadow& shadow, Script& script, std::uint64_t first, std::uint64_t last, std::uint64_t prompt) {
    for (auto position = first; position < last; ++position)
        shadow.observe(script.stream[position], position, position >= prompt,
            [&](std::uint32_t a, std::uint64_t p, std::uint32_t d, std::vector<std::uint32_t>& out) {
                script.propose(a, p, d, out);
            },
            [&](std::span<const std::uint32_t> emitted) { script.accept(emitted); });
}

void fixed_depth_loop() {
    constexpr std::uint32_t depth = 7U;
    constexpr std::uint64_t prompt = 5U;
    Script script;
    for (std::uint32_t i = 0U; i < 64U; ++i) script.stream.push_back(100U + i);
    script.correct_at.assign(script.stream.size(), 0U);
    // Anchors: 5 (3 accepted) -> 9 (0) -> 10 (7, the whole proposal) -> 18 (2) -> 21 ...
    script.correct_at[5] = 3U;
    script.correct_at[9] = 0U;
    script.correct_at[10] = 7U;
    script.correct_at[18] = 2U;
    script.correct_at[21] = 1U;
    PostMixShadow shadow(depth);
    run(shadow, script, 0U, 23U, prompt);

    const std::vector<std::uint64_t> anchors{5U, 9U, 10U, 18U, 21U};
    check(script.anchors == anchors && script.anchors_follow, "anchors: the id that closed a round opens the next");
    check(script.accepted.size() == 4U, "four closed rounds, the fifth still open");
    check(script.accepted[0] == std::vector<std::uint32_t>({106U, 107U, 108U, 109U}), "3 accepted + the closing id");
    check(script.accepted[1] == std::vector<std::uint32_t>({110U}), "nothing accepted: the closing id alone");
    check(script.accepted[2].size() == 8U && script.accepted[2].back() == 118U,
          "a whole proposal accepted closes on the id after it");
    check(script.accepted[3] == std::vector<std::uint32_t>({119U, 120U, 121U}), "2 accepted + the closing id");
    // accept() rows are committed target positions: anchor position + emitted ids = the next anchor position.
    check(prompt + script.committed == 21U, "accepted rows advance the drafter to the next anchor");

    const auto& stats = shadow.stats();
    check(stats.rounds == 4U && stats.proposed == 4U * depth && stats.accepted == 12U, "round totals");
    check(stats.accepted_histogram.size() == depth + 1U && stats.accepted_histogram[0] == 1U &&
          stats.accepted_histogram[2] == 1U && stats.accepted_histogram[3] == 1U && stats.accepted_histogram[7] == 1U,
          "accepted-length histogram");
    check(stats.tokens_per_round() == 4.0, "tokens per round = accepted + 1");
    check(stats.json().find("\"rounds\":4") != std::string::npos &&
          stats.json().find("\"accepted_histogram\":[1,0,1,1,0,0,0,1]") != std::string::npos, "record");
    check(shadow.open(), "the last round is open and unrecorded");
}

void prompt_rows_and_restart() {
    Script script;
    for (std::uint32_t i = 0U; i < 40U; ++i) script.stream.push_back(7U + i);
    script.correct_at.assign(script.stream.size(), 1U);
    PostMixShadow shadow(3U);
    run(shadow, script, 0U, 6U, 6U);
    check(script.anchors.empty() && !shadow.open(), "supplied rows open no round");
    run(shadow, script, 6U, 9U, 6U);  // anchor 6: 1 accepted (7), closes at 8 -> anchor 8
    check(script.anchors == std::vector<std::uint64_t>({6U, 8U}) && shadow.stats().rounds == 1U, "first rounds");
    // The sequence rewinds to position 4 (a restored session): the open round is dropped without a record.
    run(shadow, script, 4U, 5U, 6U);
    check(shadow.restarted() && !shadow.open() && shadow.stats().rounds == 1U, "a rewind drops the open round");
    run(shadow, script, 5U, 6U, 6U);
    check(shadow.restarted(), "the restart holds across supplied rows, until a proposal is made");
    run(shadow, script, 6U, 9U, 6U);
    check(!shadow.restarted() && script.anchors == std::vector<std::uint64_t>({6U, 8U, 6U, 8U}),
          "rounds resume at the next generated anchor");
    check(script.accepted.size() == 2U && shadow.stats().rounds == 2U, "only complete rounds reach accept()");
}

// A plane that does not serve an anchor yet (its held rows do not cover the drafter's context: a prompt computed
// without taps) drops the open round without a record; the rounds resume at the first anchor it serves.
void waiting_plane() {
    Script script;
    for (std::uint32_t i = 0U; i < 40U; ++i) script.stream.push_back(7U + i);
    script.correct_at.assign(script.stream.size(), 1U);
    PostMixShadow shadow(3U);
    run(shadow, script, 6U, 7U, 6U);  // anchor 6 opens a round
    check(shadow.open() && script.anchors == std::vector<std::uint64_t>({6U}), "a round is open");
    shadow.drop();
    ++shadow.stats().waited;
    shadow.stats().waiting = "the committed taps do not cover the drafter's context";
    check(!shadow.open() && shadow.restarted() && shadow.stats().rounds == 0U && script.accepted.empty(),
          "a dropped round is not recorded and reaches no accept()");
    check(shadow.stats().closed.empty(), "waiting is not a closed plane");
    run(shadow, script, 7U, 10U, 6U);  // the next position the plane serves is an anchor again
    check(!shadow.restarted() && script.anchors == std::vector<std::uint64_t>({6U, 7U, 9U}) && shadow.stats().rounds == 1U,
          "rounds resume at the first served anchor");
    const auto json = shadow.stats().json();
    check(json.find("\"waited\":1") != std::string::npos &&
          json.find("\"waiting\":\"the committed taps do not cover the drafter's context\"") != std::string::npos &&
          json.find("\"closed\":\"\"") != std::string::npos, "the record states the wait and no closure");
}

}  // namespace

int main() {
    fixed_depth_loop();
    prompt_rows_and_restart();
    waiting_plane();
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::printf("PASS dflash post-mix shadow tests\n");
    return 0;
}
