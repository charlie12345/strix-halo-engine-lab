#pragma once

#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/paged_attention_metadata.hpp"

#include <optional>

namespace strix::serve {
namespace paged_attention_device {

namespace address = attn::kv_grouped_rows;

// The runtime copies a kernel's by-value parameters at submission. This lets
// the next step rebuild the host metadata immediately, with no pending host
// source buffers, while device readers are ordered on the same stream.
static __global__ void upload(address::Lane* out, address::LaneBlock block) {
    if (threadIdx.x < block.count) out[block.first_row + threadIdx.x] = block[threadIdx.x];
}

}  // namespace paged_attention_device

class ResidentPagedAttention {
public:
    void clear() noexcept { step_.clear(); uploaded_ = false; }
    [[nodiscard]] const PagedAttentionMetadata& step() const noexcept { return step_; }

    template <class Group>
    void prepare(std::span<const Group> groups, AttentionPhase phase, bool pack, unsigned max_rows,
                 device::native::Stream stream) {
        clear();
        if (!enabled_ || !step_.build(groups, phase) || !pack) return;
        namespace address = attn::kv_grouped_rows;
        const auto& plan = groups.front().state->plan();
        const auto geometries = plan.page_groups();
        for (std::size_t cache = 0; cache < geometries.size(); ++cache) {
            unsigned window = 0U;
            bool wrapped = false;
            for (const auto visit : plan.visits()) {
                const auto& layout = plan.visit(visit);
                if (layout.page_group != cache) continue;
                window = std::max(window, layout.window);
                wrapped = wrapped || layout.kv.ring != 0U;
            }
            if (!address::valid_lanes(step_.lanes(cache), geometries[cache].slots, wrapped, window)) return;
        }
        const auto all = step_.write_slots();
        if (all.size() > UINT32_MAX) throw std::invalid_argument("paged attention metadata is too large");
        const auto capacity = all.size() / step_.rows() * max_rows;
        if (all.size() > capacity || (device_ && all.size() > device_->span().size())) return;
        if (!device_) device_.emplace(capacity);
        for (unsigned first = 0U; first < all.size();) {
            const auto block = address::lane_block(all, first);
            paged_attention_device::upload<<<1U, address::lane_block_width, 0U, stream>>>(device_->data(), block);
#if defined(__HIPCC__)
            device::native::check(hipGetLastError(), "upload paged attention metadata");
#else
            device::native::check(cudaGetLastError(), "upload paged attention metadata");
#endif
            first += block.count;
        }
        uploaded_ = true;
    }

    [[nodiscard]] const attn::kv_grouped_rows::Lane* device_rows(std::size_t cache, unsigned first) const noexcept {
        if (!uploaded_) return nullptr;
        return device_->data() + cache * step_.rows() + first;
    }

private:
    bool enabled_ = env_flag_default_on("STRIX_PAGED_ATTN_METADATA");
    bool uploaded_ = false;
    PagedAttentionMetadata step_;
    std::optional<device::native::Buffer<attn::kv_grouped_rows::Lane>> device_;
};

}  // namespace strix::serve
