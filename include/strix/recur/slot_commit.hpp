#pragma once

#include <cstdint>

namespace strix {

struct GdnRowSpanControl {
    std::uint32_t pending_rows = 0;
    std::uint32_t pending_slot = 0;
};

namespace recur {

// The previous prefix was consumed by the forward. Only a nonempty keep
// publishes the other bank of retained projection operands for the next use.
[[nodiscard]]
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr GdnRowSpanControl commit_gdn_slot_prefix(GdnRowSpanControl previous,
                                                               std::uint32_t keep) noexcept {
    return {keep, previous.pending_slot ^ static_cast<std::uint32_t>(keep != 0U)};
}

}  // namespace recur
}  // namespace strix
