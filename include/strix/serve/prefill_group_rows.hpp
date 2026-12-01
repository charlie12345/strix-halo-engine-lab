#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

struct PrefillGroupSlice {
    std::size_t member;
    unsigned offset;
    unsigned rows;
};
using PrefillGroupPass = std::vector<PrefillGroupSlice>;

// Divide the physical row budget among waiting members in each pass. Give
// spare rows from short members to unfinished members before emitting the
// pass. Each member occurs at most once in a pass, in input order, so its
// state can be appended exactly once and only after its prior slice commits.
[[nodiscard]] inline std::vector<PrefillGroupPass> plan_prefill_group_rows(
    std::span<const unsigned> lengths, unsigned budget) {
    if (budget == 0U || lengths.size() > budget ||
        std::ranges::any_of(lengths, [](unsigned length) { return length == 0U; }))
        throw std::invalid_argument("invalid sliced prefill group geometry");

    std::vector<PrefillGroupPass> passes;
    std::vector<unsigned> offsets(lengths.size());
    std::size_t live = lengths.size();
    while (live != 0U) {
        auto& pass = passes.emplace_back();
        pass.reserve(live);
        unsigned spare = budget;
        auto remaining = static_cast<unsigned>(live);
        for (std::size_t member = 0; member < lengths.size(); ++member) {
            if (offsets[member] == lengths[member]) continue;
            const unsigned take = std::min(lengths[member] - offsets[member], spare / remaining);
            pass.push_back({member, offsets[member], take});
            spare -= take;
            --remaining;
        }
        for (auto& slice : pass) {
            const unsigned extra = std::min(lengths[slice.member] - slice.offset - slice.rows, spare);
            slice.rows += extra;
            spare -= extra;
            offsets[slice.member] += slice.rows;
            if (offsets[slice.member] == lengths[slice.member]) --live;
        }
    }
    return passes;
}

} // namespace strix::serve
