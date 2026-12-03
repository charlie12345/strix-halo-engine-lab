#pragma once

#include "strix/lowprec/tensor_projection.hpp"

namespace strix::serve {

struct ResidentAttentionWeightPolicy {
    bool tensor_bound{};
    bool cuda_w8_band{};

    [[nodiscard]] constexpr bool retain_bf16() const noexcept {
        return tensor_bound && cuda_w8_band;
    }

    [[nodiscard]] constexpr bool replaces_bf16() const noexcept {
        return tensor_bound && !cuda_w8_band;
    }

    [[nodiscard]] constexpr bool use_tensor(unsigned live_rows) const noexcept {
        return tensor_bound && live_rows != 0U &&
            (!cuda_w8_band || lowprec::tensor_cuda_row_weight_route(
                lowprec::CudaRowWeightRole::attention, live_rows) == lowprec::CudaRowWeightRoute::w8a16);
    }

    [[nodiscard]] constexpr unsigned workspace_rows(unsigned rows) const noexcept {
        return retain_bf16() ? std::min(rows, lowprec::kTensorW8A16MaxRows) : rows;
    }

    // A cached graph binds weights for its whole physical width. Keep its
    // padding in the same band as the live rows that selected those weights.
    [[nodiscard]] constexpr unsigned graph_width(unsigned live_rows, unsigned width) const noexcept {
        return retain_bf16() && use_tensor(live_rows) ? workspace_rows(width) : width;
    }
};

} // namespace strix::serve
