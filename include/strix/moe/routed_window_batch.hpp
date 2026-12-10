#pragma once

#include <cstdint>

namespace strix::moe {

// Decode window CSR only. A 32-row window with top-10 has at most 320
// assignments and at most 512 experts. Zero is a valid one-assignment batch.
struct RoutedWindowBatch {
    std::uint32_t expert;
    std::uint32_t begin;
    std::uint32_t count;
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROUTED_BATCH_HD __host__ __device__
#else
#define STRIX_ROUTED_BATCH_HD
#endif

[[nodiscard]] STRIX_ROUTED_BATCH_HD constexpr std::uint32_t pack_routed_window_batch(RoutedWindowBatch batch) noexcept {
    return batch.expert | (batch.begin << 9U) | ((batch.count - 1U) << 18U);
}

[[nodiscard]] STRIX_ROUTED_BATCH_HD constexpr RoutedWindowBatch unpack_routed_window_batch(std::uint32_t word) noexcept {
    return {word & 511U, (word >> 9U) & 511U, (word >> 18U) + 1U};
}

[[nodiscard]] constexpr bool routed_window_single_read_supported(std::uint32_t rows, bool float_down,
    bool wmma) noexcept {
    return float_down && !wmma && (rows == 16U || rows == 32U);
}

#undef STRIX_ROUTED_BATCH_HD

} // namespace strix::moe
