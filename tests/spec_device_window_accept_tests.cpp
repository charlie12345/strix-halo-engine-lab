#include "strix/spec/verify/device_window_accept.hpp"

#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Original window rule: compare up to one row before the cap, then scan
// matching rows for EOS. Keep the row that produced the final selection.
std::size_t original_keep(std::span<const std::uint32_t> drafts, std::span<const std::uint32_t> target,
    std::size_t limit, std::span<const std::uint32_t> stops) {
    limit = std::min(limit, target.size());
    if (limit == 0U) return 0U;
    const auto matched = strix::spec::greedy_matching_prefix(drafts, target.first(limit - 1U));
    const auto prefix = target.first(matched);
    const auto eos = std::find_first_of(prefix.begin(), prefix.end(), stops.begin(), stops.end());
    return static_cast<std::size_t>(eos - prefix.begin()) + 1U;
}

void check(std::span<const std::uint32_t> drafts, std::span<const std::uint32_t> target,
    std::uint32_t budget, std::span<const std::uint32_t> stops, std::uint32_t bank) {
    constexpr std::uint64_t position = (1ULL << 32U) + 60U;
    const auto select = [&](std::size_t row) {
        return std::pair{row < drafts.size() ? drafts[row] : 0U, target[row]};
    };
    const auto rows = static_cast<std::uint32_t>(target.size());
    const auto expected = original_keep(drafts, target, budget, stops);
    require(strix::spec::greedy_verified_rows(drafts, target, budget, stops) == expected, "host keep count");
    const auto result = strix::spec::plan_device_window_accept(position, drafts.size(), rows, budget,
        false, {2U, bank}, select, {stops.data(), stops.size()});
    require(result.commit.pending_rows == expected, "device keep count");
    require(result.next_position == position + expected, "next position");
    require(result.commit.pending_slot == (expected == 0U ? bank : bank ^ 1U), "GDN bank");
    require(!strix::spec::can_use_device_window_seed(result, 0U), "zero keep must discard the seed");
    if (expected != 0U) {
        const auto token = target[expected - 1U];
        const auto terminal = expected == budget || std::find(stops.begin(), stops.end(), token) != stops.end();
        require(result.accepted == expected - 1U && result.next_input == token, "correction or bonus");
        require(result.terminal == terminal, "terminal flag");
        require(strix::spec::can_use_device_window_seed(result, static_cast<std::uint32_t>(expected)) == !terminal,
            "publication at committed frontier");
        require(!strix::spec::can_use_device_window_seed(result, static_cast<std::uint32_t>(expected - 1U)),
            "truncation must discard the seed");
    }
    const auto overrun = strix::spec::plan_device_window_accept(position, drafts.size(), rows, budget,
        true, {2U, bank}, select, {stops.data(), stops.size()});
    require(overrun.terminal && overrun.accepted == 0U && overrun.commit.pending_rows == 0U &&
        overrun.commit.pending_slot == bank && overrun.next_position == position, "terminal overrun keeps no rows");
}

} // namespace

int main() {
    try {
        std::mt19937 random(2969U);
        std::array<std::uint32_t,7> drafts{};
        std::array<std::uint32_t,8> target{};
        const std::array<std::uint32_t,2> stops{3U,6U};
        for (std::uint32_t trial = 0; trial < 20000U; ++trial) {
            for (auto& token : drafts) token = static_cast<std::uint32_t>(random() % 9U);
            for (auto& token : target) token = static_cast<std::uint32_t>(random() % 9U);
            const auto draft_count = static_cast<std::size_t>(random() % 8U);
            const auto rows = static_cast<std::size_t>(random() % 9U);
            const auto prefix = static_cast<std::size_t>(random() % 8U);
            std::copy_n(drafts.begin(), prefix, target.begin());
            check(std::span(drafts).first(draft_count), std::span(target).first(rows),
                static_cast<std::uint32_t>(random() % 10U),
                trial % 2U ? std::span<const std::uint32_t>(stops) : std::span<const std::uint32_t>{}, trial % 2U);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
