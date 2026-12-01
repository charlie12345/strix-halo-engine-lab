#pragma once

#include "core/pointwise.hpp"
#include "strix/device/runtime.hpp"
#include "strix/spec/resident_runtime.hpp"

#include <optional>

namespace strix::spec {

namespace resident_block_detail {

struct Pick {
    std::uint32_t token;
    float confidence;
    unsigned failure;
};
struct Pack {
    const std::uint32_t* tokens;
    const float* confidence;
    const unsigned* failure;
    Pick* output;
    unsigned depth, stride;
    __device__ void operator()(std::size_t i) const {
        const auto row = i % stride;
        if (row >= depth) {
            output[i] = {};
            return;
        }
        const auto pick = i / stride * depth + row;
        output[i] = {tokens[pick], confidence ? confidence[pick] : 0.0F, *failure};
    }
};

}  // namespace resident_block_detail

class ResidentBlockReplies {
    using Pick = resident_block_detail::Pick;
    using Stream = device::native::Stream;

public:
    void start(std::size_t lanes, unsigned stride) {
        stride_ = stride;
        host_.resize(lanes * stride);
        if (!resident_ || resident_->span().size() < host_.size()) resident_.emplace(host_.size());
    }

    // Physical passes reuse the same device scratch, while reply rows are
    // indexed over the whole logical round. Publish only after one readback.
    template <class Job, class Forward, class Publish>
    void collect(std::span<const Job> jobs, unsigned capacity, unsigned stride, Stream stream,
                 Forward forward, Publish publish) {
        start(jobs.size(), stride);
        for_each_resident_draft_pass(jobs, capacity, DraftPassPacking::full, forward);
        read(stream);
        for (std::size_t i = 0; i < jobs.size(); ++i) publish(i, jobs[i]);
    }

    // Every physical pass can reuse its own proposal buffers. Pack its
    // reply before the next pass overwrites them.
    void enqueue(std::size_t first, std::size_t lanes, unsigned depth, const std::uint32_t* tokens,
                 const float* confidence, const unsigned* failure, Stream stream) {
        device::native::check(core::pointwise::elements(lanes * stride_, resident_block_detail::Pack{tokens, confidence, failure,
            resident_->data() + first * stride_, depth, stride_}, stream), "pack block draft replies");
    }

    void read(Stream stream) {
        if (host_.empty()) return;
        const auto host = std::span(host_);
        device::native::copy(host.data(), resident_->data(), host.size_bytes(), device::native::device_to_host, stream);
        device::native::synchronize(stream);
    }

    void offer(std::size_t lane, unsigned depth, unsigned vocab, bool confidence, LaneDraftOffer& output) const {
        const auto rows = std::span(host_).subspan(lane * stride_, depth);
        output.ids.clear();
        output.probability.clear();
        output.ids.reserve(depth);
        if (confidence) output.probability.reserve(depth);
        for (const auto& row : rows) {
            if (row.failure != 0U || row.token >= vocab)
                throw std::runtime_error("invalid block draft reply");
            output.ids.push_back(row.token);
            if (confidence) output.probability.push_back(row.confidence);
        }
    }

private:
    std::optional<device::native::Buffer<Pick>> resident_;
    std::vector<Pick> host_;
    unsigned stride_ = 0U;
};

}  // namespace strix::spec
