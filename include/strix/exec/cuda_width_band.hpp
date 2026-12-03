#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace strix::exec {

enum class CudaRowWeightRole : std::uint8_t { dense, head, attention };
enum class CudaRowWeightRoute : std::uint8_t { incumbent, w8a16, w8a8 };

inline constexpr unsigned kTensorW8A16MaxRows = 16U;
inline constexpr unsigned kTensorCudaHeadW8A8MaxRows = 32U;

struct CudaWidthBand {
    unsigned last;
    CudaRowWeightRoute dense, head, attention;
    bool short_decode_packing;
};

inline constexpr std::array kCudaWidthBands{
    CudaWidthBand{7U,
        CudaRowWeightRoute::w8a16, CudaRowWeightRoute::incumbent, CudaRowWeightRoute::w8a16, true},
    CudaWidthBand{kTensorW8A16MaxRows,
        CudaRowWeightRoute::w8a16, CudaRowWeightRoute::incumbent, CudaRowWeightRoute::w8a16, false},
    CudaWidthBand{kTensorCudaHeadW8A8MaxRows,
        CudaRowWeightRoute::w8a8, CudaRowWeightRoute::w8a8, CudaRowWeightRoute::incumbent, false},
    CudaWidthBand{std::numeric_limits<unsigned>::max(),
        CudaRowWeightRoute::w8a8, CudaRowWeightRoute::incumbent, CudaRowWeightRoute::incumbent, false},
};

// Weight routes count live rows of their own operation. Decode packing
// counts live request windows before expanding them into query rows.
[[nodiscard]] constexpr CudaWidthBand cuda_width_band(unsigned width) noexcept {
    for (const auto& band : kCudaWidthBands)
        if (width <= band.last) return band;
    return kCudaWidthBands.back();
}

[[nodiscard]] constexpr CudaRowWeightRoute tensor_cuda_row_weight_route(
    CudaRowWeightRole role, unsigned rows, bool head_all_rows = false) noexcept {
    if (rows == 0U) return CudaRowWeightRoute::incumbent;
    const auto band = cuda_width_band(rows);
    switch (role) {
        case CudaRowWeightRole::dense: return band.dense;
        case CudaRowWeightRole::head: return head_all_rows ? band.dense : band.head;
        case CudaRowWeightRole::attention: return band.attention;
    }
    return CudaRowWeightRoute::incumbent;
}

} // namespace strix::exec
