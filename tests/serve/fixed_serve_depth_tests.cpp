// Host test of STRIX_SERVE_FIXED_DEPTH (FixedServeDepth, fixed_kv_cohort.hpp): the offered depth is the configured
// maximum capped by K and by the structural round limit only, the switch applies only to batched ordinary rounds,
// and the startup receipt names the switch, the depth and served_block.
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/spec/lane/round_depth.hpp"

#include <cstdio>
#include <string>

namespace {

using strix::serve::FixedServeDepth;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL %s\n", message);
    ++failures;
}

}  // namespace

int main() {
    // Unset (the test environment): default OFF.
    require(!FixedServeDepth::requested(), "default off");
    // Depth: K = 7 whenever the structure allows it; a smaller structural cap or max_draft wins; no price enters.
    require(FixedServeDepth::offer(7U, 7U) == 7U, "K granted");
    require(FixedServeDepth::offer(16U, 63U) == 7U, "capped by K");
    require(FixedServeDepth::offer(7U, 3U) == 3U, "capped by structural limit");
    require(FixedServeDepth::offer(4U, 7U) == 4U, "capped by max_draft");
    require(FixedServeDepth::offer(7U, 0U) == 0U, "no structural room stays plain");
    // C64 / C8 settled cohorts (512 / 64 verify rows): every lane is offered 7.
    for (const unsigned width : {8U, 64U})
        require(FixedServeDepth::offer(7U, strix::spec::round_depth_limit(width, width * 8U, width * 8U)) == 7U,
                "C8/C64 full window");
    // Applies only with the switch, outside the startup trial, on the ordinary batched route of two or more lanes.
    require(FixedServeDepth::applies(true, false, false, true, true, 8U), "applies C8");
    require(FixedServeDepth::applies(true, false, false, true, true, 64U), "applies C64");
    require(!FixedServeDepth::applies(false, false, false, true, true, 64U), "off keeps the policy");
    require(!FixedServeDepth::applies(true, true, false, true, true, 64U), "startup trial keeps its depth");
    require(!FixedServeDepth::applies(true, false, true, true, true, 64U), "wide round keeps its own switch");
    require(!FixedServeDepth::applies(true, false, false, false, true, 64U), "non-adaptive round untouched");
    require(!FixedServeDepth::applies(true, false, false, true, false, 64U), "no batched drafter");
    require(!FixedServeDepth::applies(true, false, false, true, true, 1U), "C1 keeps the singleton route");
    require(!FixedServeDepth::applies(true, false, false, true, true, 64U, true), "EXACT keeps its round shape");
    // Receipt.
    const auto on = FixedServeDepth::receipt(true, true, true);
    require(on == "strix-fixed-depth/v1 fixed_depth=on depth=7 cap=structural cost_gate=bypassed served_block=1 "
                  "round_proposer=1", "receipt on");
    const auto off = FixedServeDepth::receipt(false, false, true);
    require(off == "strix-fixed-depth/v1 fixed_depth=off depth=0 cap=structural cost_gate=on served_block=0 "
                   "round_proposer=1", "receipt off");
    require(on.find("declin") == std::string::npos, "receipt wording");
    if (failures != 0) return 1;
    std::puts("fixed-serve-depth tests: PASS");
    return 0;
}
