// Host tests of the served cohort draft-round lever (include/strix/spec/mtp/cohort_round_draft_batch.hpp): the
// declaration (bitwise, default ON), the switch values, and when a served round asks for the multi-session batch.
#include "strix/spec/mtp/cohort_round_draft_batch.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>

#if defined(_MSC_VER)
#include <crtdbg.h>
#endif

using namespace strix;

namespace {
int failures = 0;
void check(bool value, const char* label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

void declaration() {
    const auto& row = spec::cohort_round_draft_batch_lever;
    check(row.exactness == lever::Exactness::bitwise, "the lever keeps every bit");
    check(row.default_on, "default on (measured C4/C8 gain, bitwise)");
    check(row.regime.axis == lever::Axis::none, "no regime input");
    check(std::string_view(row.env) == "STRIX_COHORT_DRAFT_BATCH", "switch name");
    check(std::string_view(row.env) != "STRIX_MTP_DRAFT_BATCH", "distinct from the every-route batch switch");
}

void switch_values() {
    const auto automatic = spec::cohort_round_draft_batch_choice(nullptr);
    check(automatic.on && automatic.origin == lever::Origin::builtin, "unset: on (built-in default)");
    check(spec::cohort_round_draft_batch_choice("").on, "empty: on");
    const auto off = spec::cohort_round_draft_batch_choice("0");
    check(!off.on && off.origin == lever::Origin::explicit_switch, "0: off (explicit)");
    const auto on = spec::cohort_round_draft_batch_choice("1");
    check(on.on && on.origin == lever::Origin::explicit_switch, "1: on (explicit)");
    bool threw = false;
    try {
        static_cast<void>(spec::cohort_round_draft_batch_choice("yes"));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "any other value is refused");
}

void round_preference() {
    static_assert(!spec::cohort_round_prefers_draft_batch(true, true, 0U));
    static_assert(!spec::cohort_round_prefers_draft_batch(true, false, 1U));
    static_assert(spec::cohort_round_prefers_draft_batch(true, false, 2U));
    static_assert(spec::cohort_round_prefers_draft_batch(true, false, 4U));
    static_assert(spec::cohort_round_prefers_draft_batch(false, true, 4U));
    static_assert(!spec::cohort_round_prefers_draft_batch(false, false, 4U));
    check(!spec::cohort_round_prefers_draft_batch(true, true, 1U), "a lone lane never asks for the batch");
    check(spec::cohort_round_prefers_draft_batch(true, false, 3U), "three lanes ask with the lever on");
    check(!spec::cohort_round_prefers_draft_batch(false, false, 3U), "lever off and no full round: per-lane chains");
}
}  // namespace

int main() {
#if defined(_MSC_VER)
    // A failed assertion or abort must fail the test, never open a dialog.
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
#endif
    declaration();
    switch_values();
    round_preference();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return EXIT_FAILURE;
    }
    std::cout << "cohort round draft batch tests: PASS\n";
    return EXIT_SUCCESS;
}
