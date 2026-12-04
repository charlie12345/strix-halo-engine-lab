// strix-bf16-fixed-trace-check <trace.bin>... : analyse STRIX_HIP_BF16_FIXED_TRACE files together (one file per run;
// several runs = run-to-run). Prints one line per finding (the exact call shape for the replay fixture) and a
// verdict line; exit 0 = clean, 1 = findings, 2 = unreadable input.
#include "core/bf16_fixed_trace.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

void print_record(const char* label, const strix::core::fixed_trace::Record& r, unsigned run) {
    std::printf("  %s run=%u call=%u stream=%u weights=%u member=%u M=%u N=%u K=%u pitch=%u align=%u placement=%u "
                "row=%u in_pre=%016llx in_post=%016llx out=%016llx\n",
                label, run, r.call, r.stream, r.weights, r.member, r.M, r.N, r.K, r.pitch, r.align, r.placement,
                r.row, static_cast<unsigned long long>(r.in_pre), static_cast<unsigned long long>(r.in_post),
                static_cast<unsigned long long>(r.out));
}

}  // namespace

int main(int argc, char** argv) {
    namespace ft = strix::core::fixed_trace;
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <trace.bin>...\n", argv[0]);
        return 2;
    }
    std::vector<ft::Record> all;
    std::vector<std::size_t> run_end;
    for (int i = 1; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary);
        const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        const auto records = ft::parse(bytes);
        if (!records) {
            std::fprintf(stderr, "unreadable trace: %s\n", argv[i]);
            return 2;
        }
        all.insert(all.end(), records->begin(), records->end());
        run_end.push_back(all.size());
        std::printf("run %d %s records=%zu\n", i - 1, argv[i], records->size());
    }
    const auto verdict = ft::analyze(all);
    const auto run_of = [&](std::size_t index) {
        unsigned run = 0U;
        while (run + 1U < run_end.size() && index >= run_end[run]) ++run;
        return run;
    };
    for (const auto& finding : verdict.findings) {
        std::printf("%s\n", ft::kind_name(finding.kind));
        print_record("first ", finding.first, run_of(finding.first_index));
        if (finding.kind != ft::FindingKind::race) print_record("second", finding.second, run_of(finding.second_index));
    }
    std::printf("strix-bf16-fixed-trace-check/v1 records=%zu incomplete=%zu keys=%zu race=%zu nondet=%zu width=%zu %s\n",
                verdict.records, verdict.incomplete, verdict.keys, verdict.race, verdict.nondet, verdict.width,
                verdict.clean() ? "CLEAN" : "FINDINGS");
    return verdict.clean() ? 0 : 1;
}
