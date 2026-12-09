#include "strix/moe/routed_window_batch.hpp"

#include <cstdint>
#include <iostream>

namespace {

constexpr bool supported_windows() {
    using strix::moe::routed_window_single_read_supported;
    for (std::uint32_t rows = 0; rows <= 128U; ++rows) {
        const bool expected = rows == 16U || rows == 32U;
        if (routed_window_single_read_supported(rows, true, false) != expected ||
            routed_window_single_read_supported(rows, false, false) ||
            routed_window_single_read_supported(rows, true, true)) return false;
    }
    return true;
}
static_assert(supported_windows());

constexpr bool batch_round_trips(std::uint32_t expert, std::uint32_t begin, std::uint32_t count) {
    using namespace strix::moe;
    const auto batch = unpack_routed_window_batch(pack_routed_window_batch({expert, begin, count}));
    return batch.expert == expert && batch.begin == begin && batch.count == count;
}
static_assert(batch_round_trips(0U, 0U, 1U));
static_assert(batch_round_trips(511U, 319U, 1U));
static_assert(batch_round_trips(511U, 304U, 16U));

bool batch_round_trip() {
    for (std::uint32_t expert = 0; expert < 512U; ++expert) {
        for (std::uint32_t begin = 0; begin < 320U; ++begin) {
            for (std::uint32_t count = 1U; count <= 16U && begin + count <= 320U; ++count) {
                if (!batch_round_trips(expert, begin, count)) return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    if (!batch_round_trip()) {
        std::cerr << "Routed-window batch contract failed\n";
        return 1;
    }
    std::cout << "ROUTED_WINDOW_BATCH PASS rows=16,32 experts=512 assignments=320 cap=16\n";
}
