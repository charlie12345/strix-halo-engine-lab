#include "strix/exec/cohort_programs.hpp"
#include "strix/serve/forward_graphs.hpp"

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

void check(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    check(argc == 7, "expected width, graph, cohort, mixed, DFlash and Hy4 settings");
    const bool padded = std::string_view(argv[1]) == "classes";
    const bool new_graphs = std::string_view(argv[2]) == "on";
    const bool cohort = std::string_view(argv[3]) == "on";
    const bool mixed = std::string_view(argv[4]) == "on";
    const bool dflash = std::string_view(argv[5]) == "on";
    const bool hy4 = std::string_view(argv[6]) == "on";

    constexpr auto capacity = strix::exec::cohort_decode_capacity(
        64U, strix::exec::cuda_cohort_default_rows(true), false);
    check(capacity.rows == 64U && capacity.slots == 64U, "record single-pass C64 admission changed");
    const auto policy = strix::exec::resolve_cohort_programs(true);
    check(policy.enabled == cohort, "legacy cohort switch changed");
    check(policy.capture_enabled(true, false) == cohort, "legacy CUDA cohort capture changed");
    check(policy.capture_enabled(true, true) == cohort, "explicit HIP cohort capture changed");
    check(policy.capture_enabled(false, true) == (new_graphs && cohort), "automatic HIP cohort capture changed");
    check(!policy.capture_enabled(false, false), "cohort captured without an enabled backend");
    check(policy.widths == (padded ? strix::exec::CohortWidths::classes : strix::exec::CohortWidths::exact),
          "packed cohort width policy changed");
    check(policy.decode_width(11U, 64U) == (cohort ? (padded ? 16U : 11U) : 0U),
          "record cohort of 11 lanes lost its replay or changed physical width");
    check(policy.decode_width(64U, 64U) == (cohort ? 64U : 0U), "record C64 cohort lost its replay");
    check(!policy.capture_output, "record cohort output capture default changed");

    check(strix::serve::capture_eligible({}) == new_graphs, "new forward graph capture changed");
    check(!strix::serve::capture_eligible({.profiling = true}), "capture ignored active profiling");
    check(strix::serve::mixed_forward_graphs_enabled(true) == mixed, "packed mixed graph default changed");
    check(strix::serve::resolve_forward_graph_opt_in("STRIX_DFLASH_GRAPH") == dflash,
          "single-lane DFlash graph policy changed");
    check(strix::serve::resolve_forward_graph_opt_in("STRIX_HY4_WIDTH_GRAPHS") == hy4,
          "Hy4 verify graph policy changed");
}
