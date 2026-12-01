#include "strix/spec/speculative_frontier.hpp"

#include <iostream>
#include <stdexcept>

namespace {
using namespace strix;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void test_speculative_frontier() {
    constexpr std::uint16_t taps = 0;
    exec::ResidentDraftVerifyInput input{
        .lease = {4, 19, 0}, .rng_key = 23, .frontier = 100, .anchor = 11, .context = 128,
        .remaining = 8, .tap_frontier = 96, .window = 4, .stops = {{92}}, .stop_count = 1,
    };
    const exec::DraftGraphInput context{&taps, 97, 3, 100, 11, true};
    const exec::ResidentDraftVerifyOutput decision{
        .lease = input.lease, .frontier = 100, .ids = {2, 8, 41}, .keep = 3, .proposed = 7, .accepted = 2,
        .status = exec::ResidentDraftVerifyStatus::decided,
    };
    const auto next = spec::next_speculative_frontier(input, context, decision, 8, 8);
    require(next.active && next.verify.frontier == 103 && next.verify.anchor == 41 && next.verify.tap_frontier == 103,
            "only the retained prefix may advance the frontier");
    require(next.verify.lease.pass == 20 && next.verify.rng_key == 23 && next.verify.stops.ids[0] == 92,
            "a replay needs the next pass and the same request RNG and stop rules");
    require(next.context.taps == &taps && next.context.tap_begin == 100 && next.context.tap_rows == 3 &&
            next.context.clear_failure, "the next draft must project only the newly committed taps");
    require(spec::matches_speculative_frontier(next, next.verify, 8), "an unchanged replay must reuse its draft");
    require(!spec::matches_speculative_frontier(next, next.verify, 4), "a shorter bucket must bootstrap again");
    auto replaced = next.verify;
    ++replaced.lease.generation;
    require(!spec::matches_speculative_frontier(next, replaced, 8), "a recycled slot must bootstrap again");
    replaced = next.verify;
    replaced.stops.ids[0] = 8;
    require(!spec::matches_speculative_frontier(next, replaced, 8), "a changed stop rule must bootstrap again");
    replaced = next.verify;
    replaced.remaining = 7;
    require(!spec::matches_speculative_frontier(next, replaced, 8), "a replay may not overrun its remaining budget");

    auto stopped = decision;
    stopped.stop = true;
    stopped.status = exec::ResidentDraftVerifyStatus::stopped;
    const auto terminal = spec::next_speculative_frontier(input, context, stopped, 8, 8);
    require(!terminal.active && terminal.context.tap_rows == 0 && terminal.verify.frontier == input.frontier,
            "EOS must leave an inactive, zero-delta descriptor");
    auto malformed = decision;
    malformed.keep = 6;
    require(!spec::next_speculative_frontier(input, context, malformed, 8, 8).active,
            "a reply cannot retain rows past the accepted prefix and fallback token");
    malformed = decision;
    ++malformed.lease.pass;
    require(!spec::next_speculative_frontier(input, context, malformed, 8, 8).active,
            "a stale reply must not publish the next frontier");

    auto full = decision;
    full.lease = next.verify.lease;
    full.frontier = next.verify.frontier;
    full.keep = 8U;
    full.accepted = 7U;
    full.ids[7] = 62U;
    const auto following = spec::next_speculative_frontier(next.verify, next.context, full, 8, 8);
    require(following.active && following.verify.frontier == 111U && following.verify.anchor == 62U &&
            following.verify.lease.pass == 21U && following.context.tap_begin == 108U &&
            following.context.tap_rows == 3U, "a warm full acceptance must reuse the next frontier and clip aged taps");

    input.window = 2;
    const auto short_window = spec::next_speculative_frontier(input, context, decision, 8, 8);
    require(short_window.active && short_window.context.tap_begin == 102 && short_window.context.tap_rows == 1,
            "aged-out tap rows must not move through a sliding window");
    input.context = 110;
    require(!spec::next_speculative_frontier(input, context, decision, 8, 8).active,
            "the next proposal must fit the context too");
}
}  // namespace

int main() {
    try {
        test_speculative_frontier();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
