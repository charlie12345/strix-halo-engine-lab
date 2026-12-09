// Target tap contract (include/strix/spec/target_tap.hpp): the post-mix stream-0 tap point, its plane geometry and
// the one-stream BF16 row copy, and the drafter's side of the contract (ResidentPlan::tap_contract).
#include "spec/dflash/resident_plan.hpp"
#include "strix/spec/target_tap.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using strix::spec::TargetTapContract;
using strix::spec::TargetTapPoint;
namespace tap = strix::spec::target_tap;
namespace rows = strix::attn::cache_rows;

int failures = 0;
void expect(bool ok, const char* what, std::uint64_t a = 0U, std::uint64_t b = 0U) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (%llu %llu)\n", what, static_cast<unsigned long long>(a),
                     static_cast<unsigned long long>(b));
    }
}

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void contract_cases() {
    // A 4-stream target tapped at five layers, hidden 2,048.
    const std::array<std::uint32_t, 5U> layers{19U, 23U, 27U, 31U, 35U};
    const auto contract = TargetTapContract::post_mix_stream0(2048U, 4U, layers);
    expect(contract.point == TargetTapPoint::post_mix_stream0 && contract.tap_count() == 5U &&
           contract.tap_width() == 10240U, "five taps of one 2,048-wide stream");
    expect(contract.bytes_per_token() == 5U * 4096U, "4 KiB per token and tap, whatever the stream count");
    expect(contract.tap_index(19U) == 0U && contract.tap_index(27U) == 2U && contract.tap_index(35U) == 4U &&
           !contract.tap_index(20U).has_value(), "a layer's column block");
    contract.validate(36U);
    expect(throws([&] { contract.validate(35U); }), "a tap past the target's layers is refused");
    auto bad = contract;
    bad.layers[1] = 19U;
    expect(throws([&] { bad.validate(64U); }), "a layer tapped twice is refused");
    bad = contract;
    bad.layers.clear();
    expect(throws([&] { bad.validate(64U); }), "an empty tap list is refused");
    bad = contract;
    bad.hidden = 0U;
    expect(throws([&] { bad.validate(64U); }), "an empty row is refused");

    // The drafter's side comes from its config: same layers, same order, same row width.
    strix::spec::dflash::Config c;
    c.hidden = 2048U;
    c.target_layers = {19U, 23U, 27U, 31U, 35U};
    const auto mine = strix::spec::dflash::ResidentPlan::tap_contract(c, TargetTapPoint::post_mix_stream0);
    expect(mine.tap_width() == c.tap_width() && contract.serves(mine), "the target's contract serves the drafter");
    expect(!contract.serves(strix::spec::dflash::ResidentPlan::tap_contract(c)),
           "an adapter-plane drafter is not served by a post-mix tap");
    c.target_layers = {19U, 27U, 23U, 31U, 35U};
    expect(!contract.serves(strix::spec::dflash::ResidentPlan::tap_contract(c, TargetTapPoint::post_mix_stream0)),
           "the concatenation order is part of the contract");
    c.target_layers = {19U, 23U, 27U, 31U, 35U};
    c.hidden = 1024U;
    expect(!contract.serves(strix::spec::dflash::ResidentPlan::tap_contract(c, TargetTapPoint::post_mix_stream0)),
           "the row width is part of the contract");
}

void copy_cases() {
    constexpr unsigned hidden = 24U, streams = 4U, taps = 5U, rows_n = 6U, slots = 16U;
    constexpr std::uint16_t untouched = 0xbeefU;
    std::mt19937 rng(3U);
    std::normal_distribution<float> normal(0.0F, 1.0F);

    // Each tapped layer has its own post-mix rows [row][stream][hidden].
    std::vector<std::vector<std::uint16_t>> mixed(taps, std::vector<std::uint16_t>(std::size_t{rows_n} * streams * hidden));
    for (auto& layer : mixed)
        for (auto& x : layer) x = rows::encode(normal(rng));

    for (const unsigned ring : {0U, slots}) {
        const std::uint64_t first = ring == 0U ? 3U : 29U;  // the ring case wraps: slots 13, 14, 15, 0, 1, 2
        std::vector<std::uint16_t> plane(std::size_t{ring == 0U ? first + rows_n : slots} * taps * hidden, untouched);
        // Layers 1 and 3 are copied; the others' column blocks must stay as they were.
        for (const unsigned index : {1U, 3U}) {
            const tap::CopyPostMixStream0<std::uint16_t> copy{mixed[index].data(), plane.data(), hidden, streams, index,
                                                              taps, first, ring};
            for (std::size_t i = 0U; i < std::size_t{rows_n} * hidden; ++i) copy(i);
        }
        bool exact = true, others = true;
        std::size_t written = 0U;
        for (std::size_t at = 0U; at < plane.size(); ++at) {
            const auto slot = at / (taps * hidden), index = at / hidden % taps, column = at % hidden;
            // The position this slot holds, if any.
            std::uint64_t row = rows_n;
            for (std::uint64_t r = 0U; r < rows_n; ++r)
                if (rows::slot({taps * hidden, ring}, first + r) == slot) row = r;
            if (row < rows_n && (index == 1U || index == 3U)) {
                exact = exact && plane[at] == mixed[index][row * streams * hidden + column];  // stream 0 only
                ++written;
            } else {
                others = others && plane[at] == untouched;
            }
        }
        expect(exact, "the tap is stream 0 of the post-mix row, bit for bit", ring);
        expect(others && written == std::size_t{2U} * rows_n * hidden, "no other stream, tap or slot is written", ring);
    }

    // FP32 post-mix rows round to nearest even (the cache-row encoding).
    std::vector<float> wide(std::size_t{rows_n} * streams * hidden);
    for (auto& x : wide) x = normal(rng);
    std::vector<std::uint16_t> plane(std::size_t{rows_n} * taps * hidden, untouched);
    const tap::CopyPostMixStream0<float> copy{wide.data(), plane.data(), hidden, streams, 4U, taps, 0U, 0U};
    for (std::size_t i = 0U; i < std::size_t{rows_n} * hidden; ++i) copy(i);
    bool rounded = true;
    for (unsigned row = 0U; row < rows_n; ++row)
        for (unsigned column = 0U; column < hidden; ++column)
            rounded = rounded && plane[(std::size_t{row} * taps + 4U) * hidden + column] ==
                                     rows::encode(wide[std::size_t{row} * streams * hidden + column]);
    expect(rounded, "FP32 rows are stored BF16 round-to-nearest-even");
}

}  // namespace

int main() {
    contract_cases();
    copy_cases();
    if (failures == 0) {
        std::puts("spec target tap: PASS");
        return 0;
    }
    std::fprintf(stderr, "spec target tap: %d failure(s)\n", failures);
    return 1;
}
