// Host tests of the fixed WMMA determinism trace (core/bf16_fixed_trace.hpp): digest partition invariance, file
// round trip, and the analyser's race / nondet / width verdicts, including two runs whose weights ordinals differ.
#include "core/bf16_fixed_trace.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

namespace ft = strix::core::fixed_trace;
int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

ft::Record record(std::uint64_t weights, std::uint32_t M, std::uint32_t row, std::uint64_t input, std::uint64_t out) {
    ft::Record r{};
    r.magic = ft::kRecordMagic;
    r.weights = static_cast<std::uint32_t>(weights);
    r.weights_digest = 0xA000U + weights;
    r.K = 2048U;
    r.N = 512U;
    r.M = M;
    r.row = row;
    r.pitch = 4096U;
    r.in_pre = r.in_post = input;
    r.out = out;
    return r;
}

void digest_tests() {
    std::array<std::uint32_t, 37> words{};
    for (std::uint32_t i = 0; i < words.size(); ++i) words[i] = 0x3F800000U + i * 977U;
    const auto whole = ft::row_digest(words);
    // Any partition into strided partial sums (the device block reduction) adds to the same digest.
    for (const std::size_t threads : {1U, 2U, 5U, 16U, 256U}) {
        std::vector<std::uint64_t> partial(threads, 0U);
        for (std::size_t i = 0; i < words.size(); ++i) partial[i % threads] += ft::mix(words[i], i);
        std::uint64_t sum = 0U;
        for (const auto p : partial) sum += p;
        check(sum == whole, "strided partial sums equal the row digest");
    }
    auto swapped = words;
    std::swap(swapped[3], swapped[4]);
    check(ft::row_digest(swapped) != whole, "digest depends on positions");
    auto flipped = words;
    flipped[36] ^= 1U;
    check(ft::row_digest(flipped) != whole, "digest sees one low bit");
    static_assert(ft::mix(0U, 0U) != ft::mix(0U, 1U));
}

void file_tests() {
    const std::vector records{record(1U, 8U, 0U, 11U, 21U), record(2U, 8U, 1U, 12U, 22U)};
    const auto bytes = ft::serialize(records);
    const auto parsed = ft::parse(bytes);
    check(parsed && parsed->size() == 2U && (*parsed)[1].out == 22U && (*parsed)[0].weights_digest == 0xA001U,
          "serialize/parse round trip");
    auto bad = bytes;
    bad[0] = 'X';
    check(!ft::parse(bad), "parse refuses a wrong magic");
    auto truncated = bytes;
    truncated.pop_back();
    check(!ft::parse(truncated), "parse refuses a truncated file");
    check(ft::parse(ft::serialize({})).has_value(), "empty trace parses");
}

void analyse_tests() {
    // Clean: the same weights and input row at widths 1, 8 and 64 store the same bits; another projection of the
    // same input (k beside v, same N) stores other bits without a finding.
    {
        const std::vector records{record(1U, 1U, 0U, 100U, 200U), record(1U, 8U, 3U, 100U, 200U),
                                  record(1U, 64U, 40U, 100U, 200U), record(2U, 8U, 3U, 100U, 999U)};
        const auto v = ft::analyze(records);
        check(v.clean() && v.records == 4U && v.keys == 2U, "clean trace");
    }
    // Race: the input row changed during the call.
    {
        auto r = record(1U, 8U, 0U, 100U, 200U);
        r.in_post = 101U;
        const std::vector records{r};
        const auto v = ft::analyze(records);
        check(v.race == 1U && v.findings.size() == 1U && v.findings[0].kind == ft::FindingKind::race,
              "race when the input digest changes during the call");
    }
    // Nondet: same width, same input, other output.
    {
        const std::vector records{record(1U, 8U, 2U, 100U, 200U), record(1U, 8U, 5U, 100U, 201U)};
        const auto v = ft::analyze(records);
        check(v.nondet == 1U && v.width == 0U && v.findings[0].first_index == 0U && v.findings[0].second_index == 1U,
              "nondet at equal width");
    }
    // Width: other width, same input, other output.
    {
        const std::vector records{record(1U, 8U, 2U, 100U, 200U), record(1U, 9U, 2U, 100U, 201U)};
        const auto v = ft::analyze(records);
        check(v.width == 1U && v.nondet == 0U && v.findings[0].kind == ft::FindingKind::width, "width at other width");
    }
    // Two runs whose first-seen weights ordinals differ: matched on the weights digest, no false finding; a real
    // run-to-run difference is still found.
    {
        auto a = record(1U, 8U, 0U, 100U, 200U);
        auto b = record(1U, 8U, 0U, 100U, 200U);
        b.weights = 7U;
        auto c = record(2U, 8U, 0U, 100U, 300U);
        c.weights = 1U;  // run 2 gave ordinal 1 to the other projection
        const std::vector records{a, b, c};
        check(ft::analyze(records).clean(), "runs matched on weights digest, not ordinal");
        auto d = record(1U, 8U, 0U, 100U, 201U);
        const std::vector mismatch{a, d};
        check(ft::analyze(mismatch).nondet == 1U, "run-to-run difference found");
    }
    // Incomplete records (output digest not landed) are counted, never compared.
    {
        auto r = record(1U, 8U, 0U, 100U, 0U);
        r.magic = 0U;
        const std::vector records{record(1U, 8U, 0U, 100U, 200U), r};
        const auto v = ft::analyze(records);
        check(v.clean() && v.incomplete == 1U && v.records == 1U, "incomplete records skipped");
    }
    // Findings are capped, counts are not.
    {
        std::vector<ft::Record> records;
        for (std::uint32_t i = 0; i < 50U; ++i) {
            auto r = record(1U, 8U, 0U, 100U + i, 200U);
            r.in_post = r.in_pre + 1U;
            records.push_back(r);
        }
        const auto v = ft::analyze(records, 4U);
        check(v.race == 50U && v.findings.size() == 4U, "findings capped, counts complete");
    }
}

}  // namespace

int main() {
    digest_tests();
    file_tests();
    analyse_tests();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::puts("bf16_fixed_trace_tests: PASS");
    return EXIT_SUCCESS;
}
