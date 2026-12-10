// Target tap contract (include/strix/spec/target_tap.hpp): the post-mix stream-0 tap point, its plane geometry and
// the one-stream BF16 row copy, and the drafter's side of the contract (ResidentPlan::tap_contract).
#include "spec/dflash/resident_plan.hpp"
#include "strix/spec/target_tap.hpp"

#include <array>
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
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
    const std::array<std::uint32_t, taps> layers{19U, 23U, 27U, 31U, 35U};
    const auto contract = TargetTapContract::post_mix_stream0(hidden, streams, layers);
    constexpr std::uint32_t target_layers = 36U;

    // Each tapped layer has its own post-mix rows [row][stream][hidden].
    std::vector<std::vector<std::uint16_t>> mixed(taps, std::vector<std::uint16_t>(std::size_t{rows_n} * streams * hidden));
    for (auto& layer : mixed)
        for (auto& x : layer) x = rows::encode(normal(rng));

    for (const unsigned ring : {0U, slots}) {
        const std::uint64_t first = ring == 0U ? 3U : 29U;  // the ring case wraps: slots 13, 14, 15, 0, 1, 2
        std::vector<std::uint16_t> plane(std::size_t{ring == 0U ? first + rows_n : slots} * taps * hidden, untouched);
        unsigned failure = 0U;
        // Layers 23 and 31 (taps 1 and 3) are copied; the others' column blocks must stay as they were.
        for (const unsigned index : {1U, 3U}) {
            const auto launch = tap::copy_post_mix_stream0(contract, target_layers, layers[index], mixed[index].data(),
                                                           rows_n, plane.data(), first, ring, &failure);
            expect(launch.elements == std::size_t{rows_n} * hidden, "one element per BF16 of stream 0");
            for (std::size_t i = 0U; i < launch.elements; ++i) launch.copy(i);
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
        expect(failure == 0U, "finite rows raise no failure", ring);
    }

    // FP32 post-mix rows round to nearest even (the cache-row encoding).
    std::vector<float> wide(std::size_t{rows_n} * streams * hidden);
    for (auto& x : wide) x = normal(rng);
    std::vector<std::uint16_t> plane(std::size_t{rows_n} * taps * hidden, untouched);
    unsigned failure = 0U;
    const auto launch = tap::copy_post_mix_stream0(contract, target_layers, 35U, wide.data(), rows_n, plane.data(), 0U,
                                                   0U, &failure);
    for (std::size_t i = 0U; i < launch.elements; ++i) launch.copy(i);
    bool rounded = true;
    for (unsigned row = 0U; row < rows_n; ++row)
        for (unsigned column = 0U; column < hidden; ++column)
            rounded = rounded && plane[(std::size_t{row} * taps + 4U) * hidden + column] ==
                                     rows::encode(wide[std::size_t{row} * streams * hidden + column]);
    expect(rounded && failure == 0U, "FP32 rows are stored BF16 round-to-nearest-even");

    // FP32 values that do not store finite raise the failure word, each alone: a NaN, an infinity and a finite value
    // that rounds to a BF16 infinity. A value in another stream never does. The stored bits are still the encoding.
    const float huge = std::numeric_limits<float>::max();
    expect(!rows::finite(rows::encode(huge)), "the largest float rounds to a BF16 infinity");
    for (const float poison : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity(), huge, -huge}) {
        auto bad = wide;
        bad[std::size_t{2U} * streams * hidden + 5U] = poison;  // row 2, stream 0
        failure = 0U;
        const auto flagged = tap::copy_post_mix_stream0(contract, target_layers, 35U, bad.data(), rows_n, plane.data(),
                                                        0U, 0U, &failure);
        for (std::size_t i = 0U; i < flagged.elements; ++i) flagged.copy(i);
        expect(failure == 1U, "a value that does not store finite raises the failure word");
        expect(plane[(std::size_t{2U} * taps + 4U) * hidden + 5U] == rows::encode(poison),
               "the stored bits are the value's encoding");
        bad = wide;
        bad[std::size_t{2U} * streams * hidden + hidden + 5U] = poison;  // row 2, stream 1: not tapped
        failure = 0U;
        const auto clean = tap::copy_post_mix_stream0(contract, target_layers, 35U, bad.data(), rows_n, plane.data(), 0U,
                                                      0U, &failure);
        for (std::size_t i = 0U; i < clean.elements; ++i) clean.copy(i);
        expect(failure == 0U, "a value of another stream is not read");
    }
    // A non-finite BF16 source is flagged under the same rule.
    {
        auto bad = mixed[0];
        bad[7U] = 0x7f80U;  // +Inf, row 0 stream 0
        failure = 0U;
        const auto flagged = tap::copy_post_mix_stream0(contract, target_layers, 19U, bad.data(), rows_n, plane.data(),
                                                        0U, 0U, &failure);
        for (std::size_t i = 0U; i < flagged.elements; ++i) flagged.copy(i);
        expect(failure == 1U, "a non-finite BF16 row raises the failure word");
    }

    // The factory is the only way to build the copy: it refuses what the contract does not cover.
    std::vector<std::uint16_t> ring_plane(std::size_t{slots} * taps * hidden, untouched);
    expect(tap::launch_rows_fit(slots, slots) && !tap::launch_rows_fit(slots + 1U, slots) &&
           tap::launch_rows_fit(1000U, 0U) && !tap::launch_rows_fit(0U, slots), "a launch fits its ring");
    std::vector<std::uint16_t> many(std::size_t{slots + 1U} * streams * hidden, std::uint16_t{0});
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(contract, target_layers, 19U, many.data(), slots + 1U,
                                                ring_plane.data(), 0U, slots, &failure);
           }), "a launch over more rows than the ring holds is refused");
    (void)tap::copy_post_mix_stream0(contract, target_layers, 19U, many.data(), slots, ring_plane.data(), 5U, slots,
                                     &failure);  // exactly one ring of rows: every slot once
    expect(std::ranges::all_of(ring_plane, [&](std::uint16_t x) { return x == untouched; }),
           "building a launch writes nothing");
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(contract, target_layers, 20U, many.data(), 1U, ring_plane.data(), 0U,
                                                slots, &failure);
           }), "a layer the contract does not tap is refused");
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(contract, 35U, 19U, many.data(), 1U, ring_plane.data(), 0U, slots,
                                                &failure);
           }), "a contract that names a layer the target does not have is refused");
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(contract, target_layers, 19U, many.data(), 0U, ring_plane.data(), 0U,
                                                slots, &failure);
           }) && throws([&] {
               (void)tap::copy_post_mix_stream0(contract, target_layers, 19U, many.data(), 1U, ring_plane.data(), 0U,
                                                slots, static_cast<unsigned*>(nullptr));
           }), "an empty launch or a missing failure word is refused");
    auto adapter = contract;
    adapter.point = TargetTapPoint::adapter_plane;
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(adapter, target_layers, 19U, many.data(), 1U, ring_plane.data(), 0U,
                                                slots, &failure);
           }), "an adapter-plane contract has no post-mix copy");
}

// The other declared points of a multi-stream target: the mean over the streams of the post-mix row, and the
// one-stream block input row of the next layer. Same plane geometry; only the stored row differs.
void point_cases() {
    constexpr unsigned hidden = 24U, streams = 4U, taps = 5U, rows_n = 6U;
    constexpr std::uint16_t untouched = 0xbeefU;
    constexpr std::uint32_t target_layers = 40U;
    std::mt19937 rng(5U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const std::array<std::uint32_t, taps> layers{19U, 23U, 27U, 31U, 35U};
    const auto stream0 = TargetTapContract::post_mix_stream0(hidden, streams, layers);
    const auto mean = TargetTapContract::at(TargetTapPoint::post_mix_stream_mean, hidden, streams, layers);
    const auto input = TargetTapContract::at(TargetTapPoint::block_input, hidden, streams, layers);
    expect(TargetTapContract::at(TargetTapPoint::post_mix_stream0, hidden, streams, layers).serves(stream0),
           "at(post_mix_stream0) is the stream-0 contract");
    expect(mean.tap_width() == stream0.tap_width() && input.tap_width() == stream0.tap_width() &&
           mean.bytes_per_token() == stream0.bytes_per_token(), "every point keeps the plane geometry");
    expect(stream0.source_streams() == streams && mean.source_streams() == streams && input.source_streams() == 1U,
           "a block input row is one stream; a post-mix row has the target's streams");
    expect(!stream0.serves(mean) && !mean.serves(input) && !input.serves(stream0) && mean.serves(mean),
           "the tap point is part of the contract: a drafter of one point is not served by another");
    expect(throws([&] { (void)TargetTapContract::at(TargetTapPoint::adapter_plane, hidden, streams, layers); }),
           "adapter_plane is not a shared tap point");
    expect(std::string_view(strix::spec::target_tap_point_name(TargetTapPoint::post_mix_stream0)) == "post_mix_stream0" &&
           std::string_view(strix::spec::target_tap_point_name(TargetTapPoint::post_mix_stream_mean)) ==
               "post_mix_stream_mean" &&
           std::string_view(strix::spec::target_tap_point_name(TargetTapPoint::block_input)) == "block_input",
           "the record names of the points");

    // Mean over the streams: FP32 sum of the widened values in stream order, divided by the count, then RNE.
    std::vector<std::uint16_t> mixed(std::size_t{rows_n} * streams * hidden);
    for (auto& x : mixed) x = rows::encode(normal(rng));
    std::vector<float> wide(mixed.size());
    for (std::size_t i = 0U; i < mixed.size(); ++i) wide[i] = rows::decode(mixed[i]) + 0.001F * normal(rng);
    const auto expected = [&](const auto& source, unsigned row, unsigned column) {
        float sum = 0.0F;
        for (unsigned s = 0U; s < streams; ++s)
            sum += tap::widen(source[(std::size_t{row} * streams + s) * hidden + column]);
        return rows::encode(sum / static_cast<float>(streams));
    };
    const auto check_mean = [&](const auto& source, const char* what) {
        std::vector<std::uint16_t> plane(std::size_t{rows_n + 2U} * taps * hidden, untouched);
        unsigned failure = 0U;
        const auto launch = tap::copy_post_mix_stream_mean(mean, target_layers, 27U, source.data(), rows_n,
                                                           plane.data(), 2U, 0U, &failure);
        expect(launch.elements == std::size_t{rows_n} * hidden, "one element per BF16 of the mean row");
        for (std::size_t i = 0U; i < launch.elements; ++i) launch.copy(i);
        bool exact = true, others = true, differs = false;
        for (std::size_t at = 0U; at < plane.size(); ++at) {
            const auto slot = at / (taps * hidden), index = at / hidden % taps, column = at % hidden;
            if (slot >= 2U && index == 2U) {
                const auto row = static_cast<unsigned>(slot - 2U);
                exact = exact && plane[at] == expected(source, row, static_cast<unsigned>(column));
                differs = differs || plane[at] != tap::bits(source[std::size_t{row} * streams * hidden + column]);
            } else {
                others = others && plane[at] == untouched;
            }
        }
        expect(exact && failure == 0U, what);
        expect(others, "the mean writes its own column block of its own positions only");
        expect(differs, "the mean row is not the stream-0 row");
    };
    check_mean(mixed, "BF16 rows: the stored row is the mean over the streams");
    check_mean(wide, "FP32 rows: the stored row is the mean over the streams");

    // Identical streams: the mean is that stream (a one-layer sanity anchor of the three points).
    std::vector<std::uint16_t> equal(std::size_t{streams} * hidden), plane(std::size_t{taps} * hidden, untouched);
    for (unsigned column = 0U; column < hidden; ++column) {
        const auto value = rows::encode(normal(rng));
        for (unsigned s = 0U; s < streams; ++s) equal[std::size_t{s} * hidden + column] = value;
    }
    unsigned failure = 0U;
    const auto same = tap::copy_post_mix_stream_mean(mean, target_layers, 19U, equal.data(), 1U, plane.data(), 0U, 0U,
                                                     &failure);
    for (std::size_t i = 0U; i < same.elements; ++i) same.copy(i);
    expect(std::equal(plane.begin(), plane.begin() + hidden, equal.begin()) && failure == 0U,
           "equal streams: the mean is the stream");

    // A non-finite value in any stream closes the plane (stream 0 reads only its own stream).
    {
        std::vector<std::uint16_t> wide_plane(std::size_t{rows_n} * taps * hidden, untouched);
        for (unsigned s = 0U; s < streams; ++s) {
            auto bad = wide;
            bad[(std::size_t{1U} * streams + s) * hidden + 3U] = std::numeric_limits<float>::quiet_NaN();
            failure = 0U;
            const auto flagged = tap::copy_post_mix_stream_mean(mean, target_layers, 19U, bad.data(), rows_n,
                                                                wide_plane.data(), 0U, 0U, &failure);
            for (std::size_t i = 0U; i < flagged.elements; ++i) flagged.copy(i);
            expect(failure == 1U, "a non-finite value of any stream raises the failure word", s);
        }
    }

    // Block input: the source row is [hidden] (one stream), copied bit for bit at a stride of one row.
    std::vector<std::uint16_t> block(std::size_t{rows_n} * hidden), input_plane(std::size_t{rows_n} * taps * hidden, untouched);
    for (auto& x : block) x = rows::encode(normal(rng));
    failure = 0U;
    const auto rows_copy = tap::copy_post_mix_stream0(input, target_layers, 31U, block.data(), rows_n, input_plane.data(),
                                                      0U, 0U, &failure);
    for (std::size_t i = 0U; i < rows_copy.elements; ++i) rows_copy.copy(i);
    bool exact = true;
    for (unsigned row = 0U; row < rows_n; ++row)
        for (unsigned column = 0U; column < hidden; ++column)
            exact = exact && input_plane[(std::size_t{row} * taps + 3U) * hidden + column] ==
                                 block[std::size_t{row} * hidden + column];
    expect(exact && failure == 0U, "block input rows are read at a one-stream stride, bit for bit");

    // Each factory serves its own points only.
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(mean, target_layers, 19U, mixed.data(), 1U, plane.data(), 0U, 0U, &failure);
           }) && throws([&] {
               (void)tap::copy_post_mix_stream_mean(stream0, target_layers, 19U, mixed.data(), 1U, plane.data(), 0U, 0U,
                                                    &failure);
           }) && throws([&] {
               (void)tap::copy_post_mix_stream_mean(input, target_layers, 19U, mixed.data(), 1U, plane.data(), 0U, 0U,
                                                    &failure);
           }), "a copy is built only for the point it implements");
}

}  // namespace

int main() {
    contract_cases();
    copy_cases();
    point_cases();
    if (failures == 0) {
        std::puts("spec target tap: PASS");
        return 0;
    }
    std::fprintf(stderr, "spec target tap: %d failure(s)\n", failures);
    return 1;
}
