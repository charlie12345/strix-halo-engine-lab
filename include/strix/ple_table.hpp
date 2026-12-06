#pragma once

#include <cstdint>
#include <limits>

namespace strix {

// Zero means the table type or width cannot be used by a PLE gather.
[[nodiscard]] constexpr std::uint64_t ple_stored_row_bytes(
    std::uint32_t type, std::uint64_t width) noexcept {
    if (type == 30U && width <= std::numeric_limits<std::uint64_t>::max() / 2U)
        return width * 2U;
    if (width % 32U != 0U) return 0;
    if (type == 20U) return width / 32U * 18U;
    if (type == 7U) return width / 32U * 24U;
    if (type == 8U && width / 32U <= std::numeric_limits<std::uint64_t>::max() / 34U)
        return width / 32U * 34U;
    return 0;
}

}  // namespace strix
