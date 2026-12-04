// Host test of the composed full-depth speculative round switch (STRIX_SERVE_FIXED_ROUND): resolution per tier and
// backend, the receipt, the implied defaults of the composed switches with explicit 0/1 winning, and the wide plan.
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/fixed_spec_round.hpp"
#include "strix/serve/resident_arithmetic.hpp"
#include "strix/serve/speculative_replay.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace {

using strix::profile::Name;
using strix::serve::FixedSpecRound;
using strix::serve::ImpliedSwitch;
using strix::serve::WideVerifyPlan;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL %s\n", message);
    ++failures;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

bool contains(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

void resolution() {
    static_assert(FixedSpecRound::resolve(true, Name::fast, false).active);
    static_assert(FixedSpecRound::resolve(true, Name::turbo, false).active);
    static_assert(!FixedSpecRound::resolve(true, Name::standard, false).active, "EXACT never composes");
    static_assert(!FixedSpecRound::resolve(true, Name::quality, false).active);
    static_assert(!FixedSpecRound::resolve(true, Name::fast, true).active, "HIP declines");
    static_assert(!FixedSpecRound::resolve(false, Name::fast, false).active);
    static_assert(FixedSpecRound::depth == WideVerifyPlan::max_drafts);
    static_assert(FixedSpecRound::lane_rows * WideVerifyPlan::max_lanes == WideVerifyPlan::max_rows);
    require(std::string(FixedSpecRound::resolve(true, Name::fast, true).reason) == "hip-priced-wide-round-slower",
            "HIP reason");
    require(std::string(FixedSpecRound::resolve(true, Name::standard, false).reason) == "requires-fast-or-turbo",
            "EXACT reason");
    require(std::string(FixedSpecRound::resolve(false, Name::fast, false).reason) == "unset", "unset reason");
    // The MoE regime table: where the packed image wins at the configured lanes the round stays off.
    static_assert(!FixedSpecRound::resolve(true, Name::fast, false, false).active, "packed regime declines");
    static_assert(FixedSpecRound::resolve(true, Name::fast, false, true).active);
    require(std::string(FixedSpecRound::resolve(true, Name::fast, false, false).reason) == "moe-regime-packed",
            "regime reason");
    require(std::string(FixedSpecRound::resolve(true, Name::fast, true, false).reason) == "hip-priced-wide-round-slower",
            "HIP reason first");
}

void regime() {
    using Policy = strix::serve::ResidentArithmeticPolicy;
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", nullptr);
    // The round binds the grouped image at every configured width (rf_widespec6): its wide verify is the grouped pass.
    require(Policy::fixed_round_grouped_regime(1U) && Policy::fixed_round_grouped_regime(8U) &&
            Policy::fixed_round_grouped_regime(16U) && Policy::fixed_round_grouped_regime(64U),
            "round grouped at 1, 8, 16 and 64 lanes");
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", "1");
    require(Policy::fixed_round_grouped_regime(8U), "explicit grouped 1 keeps the round at 8 lanes");
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", "0");
    require(!Policy::fixed_round_grouped_regime(64U) && !Policy::fixed_round_grouped_regime(8U),
            "explicit grouped 0 keeps the round off");
    std::ostringstream out;
    (void)FixedSpecRound::bind(true, Name::fast, false, &out, Policy::fixed_round_grouped_regime(8U));
    require(contains(out.str(), "strix-fixed-round/v2 state=off reason=moe-regime-packed") && !FixedSpecRound::active(),
            "explicit grouped 0: the round stays off");
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", nullptr);
    std::ostringstream on;
    (void)FixedSpecRound::bind(true, Name::fast, false, &on, Policy::fixed_round_grouped_regime(8U));
    require(contains(on.str(), "strix-fixed-round/v2 state=on reason=none") && FixedSpecRound::active(),
            "C8 receipt: the round is on");
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
}

void receipts() {
    std::ostringstream out;
    (void)FixedSpecRound::bind(true, Name::fast, false, &out);
    const auto on = out.str();
    require(contains(on, "strix-fixed-round/v2 state=on reason=none backend=cuda tier=fast depth=7 lane_rows=8 "
                         "implies=wide-verify,cuda-fast-grouped-moe,draft-replay,full-depth-grant,"
                         "resident-decode-step,fixed-a16-head\n"), "on receipt");
    std::ostringstream hip;
    (void)FixedSpecRound::bind(true, Name::fast, true, &hip);
    require(contains(hip.str(), "state=off reason=hip-priced-wide-round-slower backend=hip") &&
            contains(hip.str(), "implies=none"), "hip receipt");
    std::ostringstream unset;
    (void)FixedSpecRound::bind(false, Name::fast, false, &unset);
    require(unset.str().empty(), "no receipt when the switch is unset");
    require(!FixedSpecRound::active(), "unset binds inactive");
}

void implied_defaults() {
    // An unbound or inactive process keeps every composed default off.
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
    require(!FixedSpecRound::implied(Name::fast), "inactive implies nothing");

    set_env("STRIX_TEST_FIXED_ROUND_UNSET", nullptr);
    set_env("STRIX_TEST_FIXED_ROUND_ZERO", "0");
    set_env("STRIX_TEST_FIXED_ROUND_ONE", "1");
    const ImpliedSwitch unset("STRIX_TEST_FIXED_ROUND_UNSET");
    const ImpliedSwitch zero("STRIX_TEST_FIXED_ROUND_ZERO");
    const ImpliedSwitch one("STRIX_TEST_FIXED_ROUND_ONE");
    require(!unset.value(false) && unset.value(true), "unset follows the implied default");
    require(!zero.value(false) && !zero.value(true), "explicit 0 wins");
    require(one.value(false) && one.value(true), "explicit 1 wins");

    // Active CUDA FAST: the composed defaults turn on; the tier of the bind is the only tier implied.
    (void)FixedSpecRound::bind(true, Name::fast, false, nullptr);
    require(FixedSpecRound::implied(Name::fast) && !FixedSpecRound::implied(Name::standard) &&
            !FixedSpecRound::implied(Name::turbo), "implied only for the bound tier");

    set_env("STRIX_CUDA_FAST_GROUPED_MOE", nullptr);
    require(strix::serve::ResidentArithmeticPolicy::cuda_fixed_grouped_forced(), "grouped MoE default on");
    {
        // The image is bound once at weight load from the mode (rf_gmoe3): under the fixed round the unset switch
        // requests it at every regime, one lane included.
        using Policy = strix::serve::ResidentArithmeticPolicy;
        const bool requested = Policy::cuda_fixed_grouped_requested(Policy::cuda_fixed_grouped_mode(),
                                                                    Policy::ServedMoeRegime{});
        require(requested && Policy::bound(Name::fast, false, requested).cuda_fixed_grouped,
                "CUDA FAST binds the fixed grouped image");
        require(!Policy::bound(Name::fast, true, requested).cuda_fixed_grouped, "HIP never takes the CUDA image");
    }
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", "0");
    require(!strix::serve::ResidentArithmeticPolicy::cuda_fixed_grouped_forced(), "explicit grouped 0 wins");
    set_env("STRIX_CUDA_FAST_GROUPED_MOE", nullptr);

    set_env("STRIX_SERVE_SPECULATIVE_REPLAY", nullptr);
    require(strix::serve::speculative_replay_requested(), "replay default on");
    require(strix::serve::speculative_replay_enabled(Name::fast), "replay on for the bound FAST tier");
    require(!strix::serve::speculative_replay_enabled(Name::standard), "replay never on EXACT");

    set_env("STRIX_SERVE_WIDE_VERIFY", nullptr);
    const WideVerifyPlan::Admission admitted{true, true, true, true, true, 64U};
    require(WideVerifyPlan::from_env(Name::fast, admitted, 1024U, "test").rows == 512U, "wide plan default on");
    require(WideVerifyPlan::from_env(Name::standard, admitted, 1024U, "test").rows == 0U, "EXACT wide plan stays off");
    set_env("STRIX_SERVE_WIDE_VERIFY", "0");
    require(WideVerifyPlan::from_env(Name::fast, admitted, 1024U, "test").rows == 0U, "explicit wide 0 wins");
    set_env("STRIX_SERVE_WIDE_VERIFY", nullptr);

    // Back to inactive: the defaults return to off without re-reading the cached switches.
    (void)FixedSpecRound::bind(false, Name::fast, false, nullptr);
    require(!strix::serve::speculative_replay_enabled(Name::fast), "replay default off again");
    require(!strix::serve::ResidentArithmeticPolicy::cuda_fixed_grouped_forced(), "grouped default off again");
    require(WideVerifyPlan::from_env(Name::fast, admitted, 1024U, "test").rows == 0U, "wide plan default off again");
}

} // namespace

int main() {
    resolution();
    receipts();
    implied_defaults();
    regime();
    if (failures != 0) {
        std::fprintf(stderr, "fixed_spec_round_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("fixed_spec_round_tests: PASS");
    return 0;
}
