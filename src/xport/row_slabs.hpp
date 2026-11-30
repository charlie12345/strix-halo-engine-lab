#pragma once
// Consumer-side row slabs of one exchanged message of `rows` rows (host only, no device types).
//
// A slab is a whole number of rows that a consumer may start on before the rest of the message has landed. The sender
// is unchanged (one message, one set of wire chunks); only the receiver publishes one flag per slab as the bytes land.
// The slab size is a multiple of `row_tile` rows so every full tile of the consumer's row kernels is preserved and only
// the original masked tail is partial; a message too short to hold two slabs stays whole (0).
#include <cstddef>

namespace strix::xport {
inline constexpr unsigned kMaxRowSlabs = 8;

// Bytes of one slab, or 0 for "no slabs" (`slabs` <= 1, or fewer than two slabs' worth of rows).
[[nodiscard]] inline std::size_t row_slab_bytes(std::size_t rows, unsigned slabs, std::size_t row_bytes,
                                                std::size_t row_tile = 16) noexcept {
    if (slabs <= 1 || row_bytes == 0 || row_tile == 0) return 0;
    const std::size_t per = ((rows + slabs - 1U) / slabs + row_tile - 1U) / row_tile * row_tile;
    return rows >= 2U * per ? per * row_bytes : 0;
}

// Number of slabs of a message of `bytes` (>= 1) bytes; 1 when slabs are off.
[[nodiscard]] inline unsigned row_slab_count(std::size_t bytes, std::size_t slab_bytes) noexcept {
    return slab_bytes == 0 || bytes == 0 ? 1U : static_cast<unsigned>(1U + (bytes - 1U) / slab_bytes);
}

// After `landed` payload bytes are in the receive slot: the number of NON-FINAL slabs fully landed (>= `published`). The
// final slab is never counted here: its flag waits for the message's trailer / CRC gate.
[[nodiscard]] inline unsigned row_slabs_landed(std::size_t bytes, std::size_t slab_bytes, std::size_t landed,
                                               unsigned published) noexcept {
    if (slab_bytes == 0) return published;
    while ((published + 1U) * slab_bytes < bytes && (published + 1U) * slab_bytes <= landed) ++published;
    return published;
}
}  // namespace strix::xport
