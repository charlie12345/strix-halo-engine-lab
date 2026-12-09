#include "strix/spec/device_accept.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace {

int failures = 0;

void check(std::span<const std::uint32_t> drafts, std::span<const std::uint32_t> target,
           std::span<const std::uint32_t> stops, const char* label) {
    const auto host = static_cast<std::uint32_t>(strix::spec::greedy_matching_prefix(drafts, target, stops));
    const auto device = strix::spec::device_accept_count(drafts, target, stops);
    bool ok = host == device;
    if (ok && target.size() == drafts.size() + 1U) {
        const auto slot = strix::spec::device_accept_round(drafts.data(), static_cast<std::uint32_t>(drafts.size()),
                                                           target.data(), stops.data(),
                                                           static_cast<std::uint32_t>(stops.size()), 7U);
        ok = slot.accepted == host && slot.bonus == target[host] && slot.next_input == target[host] && slot.round == 7U;
    }
    if (!ok) {
        std::fprintf(stderr, "device accept mismatch (%s): host %u device %u\n", label, host, device);
        ++failures;
    }
}

}  // namespace

int main() {
    const std::vector<std::uint32_t> none;
    const std::vector<std::uint32_t> eos{2U};
    // Edge cases: no drafts, zero accepted, all accepted, EOS inside / at the end of the match.
    check(none, std::vector<std::uint32_t>{5U}, none, "empty window");
    check(std::vector<std::uint32_t>{9U, 4U}, std::vector<std::uint32_t>{8U, 4U, 1U}, none, "zero accepted");
    check(std::vector<std::uint32_t>{8U, 4U, 6U}, std::vector<std::uint32_t>{8U, 4U, 6U, 3U}, none, "all accepted");
    check(std::vector<std::uint32_t>{8U, 2U, 6U}, std::vector<std::uint32_t>{8U, 2U, 6U, 3U}, eos, "eos matched");
    check(std::vector<std::uint32_t>{2U, 4U}, std::vector<std::uint32_t>{2U, 4U, 3U}, eos, "eos first row");
    check(std::vector<std::uint32_t>{8U, 4U}, std::vector<std::uint32_t>{8U, 4U, 2U}, eos, "eos bonus");
    check(std::vector<std::uint32_t>{8U, 5U}, std::vector<std::uint32_t>{8U, 2U, 1U}, eos, "eos on mismatch");
    check(std::vector<std::uint32_t>{8U, 4U, 6U}, std::vector<std::uint32_t>{8U, 4U}, none, "short target");

    std::mt19937 engine(1234U);
    const auto rng = [&engine] { return static_cast<std::uint32_t>(engine()); };
    for (int iter = 0; iter < 200000; ++iter) {
        const auto count = static_cast<std::size_t>(rng() % 40U);
        const auto vocab = 2U + rng() % 6U;
        std::vector<std::uint32_t> target(count + 1U);
        for (auto& token : target) token = rng() % vocab;
        std::vector<std::uint32_t> drafts(target.begin(), target.begin() + static_cast<std::ptrdiff_t>(count));
        for (auto& token : drafts)
            if (rng() % 8U == 0U) token = rng() % vocab;
        std::vector<std::uint32_t> stops;
        for (std::uint32_t s = rng() % 3U; s > 0U; --s) stops.push_back(rng() % (vocab + 2U));
        check(drafts, target, stops, "random");
    }
    if (failures != 0) return 1;
    std::puts("spec device accept: host prefix and device body agree");
    return 0;
}
