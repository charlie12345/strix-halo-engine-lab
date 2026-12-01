#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

struct ScoreRowCopy {
    std::uint32_t source, destination, rows;
};

template<class Transfer>
void for_each_score_frame(std::size_t values, std::size_t frame_values, Transfer transfer) {
    if (frame_values == 0U) throw std::invalid_argument("pair score rows: empty frame capacity");
    for (std::size_t first = 0; first < values;) {
        const auto count = std::min(frame_values, values - first);
        transfer(first, count);
        first += count;
    }
}

// Joins a packed run of vocabulary shards on the selecting rank. The shard
// uses row-major order. Transport frames can cross vocabulary row boundaries.
class PairScoreRows {
public:
    template<class Exchange>
    std::span<const float> gather(std::span<const float> local, std::size_t width, bool paired, bool lead,
                                 std::size_t frame_floats, Exchange exchange) {
        if (width == 0U || local.size() % width != 0U || (paired && frame_floats == 0U))
            throw std::invalid_argument("pair score rows: invalid shard geometry");
        if (!paired) return local;

        joined_.resize(lead ? local.size() * 2U : 0U);
        peer_.resize(lead ? local.size() : 0U);
        scratch_.resize(std::min(frame_floats, local.size()));
        for_each_score_frame(local.size(), frame_floats, [&](std::size_t first, std::size_t count) {
            auto scratch = std::span(scratch_).first(count);
            if (lead) exchange(std::span<const float>(scratch), std::span(peer_).subspan(first, count));
            else exchange(local.subspan(first, count), scratch);
        });
        if (lead) {
            for (std::size_t first = 0; first < local.size(); first += width) {
                std::ranges::copy(local.subspan(first, width), joined_.begin() + static_cast<std::ptrdiff_t>(2U * first));
                std::ranges::copy(std::span(peer_).subspan(first, width),
                                  joined_.begin() + static_cast<std::ptrdiff_t>(2U * first + width));
            }
        }
        return joined_;
    }

private:
    std::vector<float> joined_, peer_, scratch_;
};

} // namespace strix::serve
