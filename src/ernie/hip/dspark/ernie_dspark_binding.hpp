#pragma once
// ERNIE DSpark on rank 1, in the one DSpark home (src/dspark_common): the follower hooks of the pair protocol bound to the
// shared strix/spec/dspark_block_forward.hpp. The taps STAY ON THE DEVICE: the observer of the target forward writes the
// BF16 stream mean of each tap layer into the drafter's position slots (one kernel per tap layer, no download, no fence);
// a commit only moves the frontier; the projection into the draft rings runs at the next proposal, so a decode on another
// arm pays the tap kernels only. The observer detaches when DSpark cannot draft any more (past its ring positions) or
// when the lead retires the arm (set_live(false): the frontier is then stale and the arm stays off for the request).
#include "ernie/hip/dspark/ernie_dspark_device.hpp"
#include "ernie/hip/rank_device.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/dspark_block_forward.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>

namespace strix::ernie::device {

// The rank that owns the model taps and the DSpark weights: rank 1 of the layer cut (HipRank; rank 0 supplies an anchor
// embedding), or rank 0 of the tensor-parallel pair (TpRank with the whole head; every tap layer runs on both ranks).
// Rank: head() (nullptr = no drafter here), weights(), stream(), observe_draft(RankForward::Observer).
template <class Rank>
class RankDsparkBinding {
    static constexpr auto kPositions = model::narrow<unsigned>(draft_data::drafter::policy::context_positions);
    static constexpr auto kWindow = model::narrow<unsigned>(draft_data::attention::sliding_window);

public:
    RankDsparkBinding(Rank& rank, std::string_view mode) : rank_(rank) {
        if (rank.head() == nullptr || (mode != "auto" && mode != dspark_declaration.id)) return;
        const auto& missing = rank.weights().inventory().missing_known;
        if (!rank.weights().has(std::string(dspark_declaration.tensors) + "feature_projection.weight") ||
            std::ranges::any_of(missing, [](std::string_view name) {
                return name.starts_with(dspark_declaration.tensors) && name != dspark_declaration.confidence;
            })) {
            std::fprintf(stderr, "ernie draft dspark unavailable: incomplete checkpoint tensors\n");
            return;
        }
        noise_.resize(kHidden);
        device_ = std::make_unique<DsparkDevice>(rank.weights(), [this](std::uint32_t id, std::span<float> out) {
            const auto row = id == dspark_declaration.noise_token ? std::span<const float>(noise_) : embedding_;
            std::ranges::copy(row, out.begin());
        }, kPositions, dspark_declaration.noise_token, rank.stream());
        binding_.emplace(*device_, dspark_block_policy, kPositions);
        check(hipStreamSynchronize(rank.stream()), "draft load sync");
    }
    ~RankDsparkBinding() { rank_.observe_draft({}); }

    // The lead's arm choice (pair protocol): false retires DSpark for the rest of the request (observer detached).
    void set_live(bool live) {
        if (live || !binding_) return;
        detach();
    }

    pair::FollowerDraft hooks() {
        if (!binding_) return {};
        return {
            [this](std::uint32_t prompt) {
                // the drafter attends its sliding window only: prompt rows before the last window never enter its rings
                first_ = prompt > kWindow ? prompt - kWindow : 0U;
                binding_->reset(first_);
                write_ = 0;
                live_ = prompt != 0U && binding_->can_draft(prompt);
                if (live_) attach();
                else rank_.observe_draft({});
                return live_;
            },
            [this](std::uint32_t position, std::uint32_t keep) {
                if (!live_ || keep == 0U) return;
                if (binding_->can_draft(std::uint64_t{position} + keep)) {
                    const auto end = position + keep, from = std::max(position, binding_->committed_rows());
                    if (end > from) binding_->committed(end - from, from);
                    // bounded tap ring: project before the slots of pending rows could be rewritten
                    if (binding_->pending_rows() >= DsparkDevice::kTapRing / 2U) binding_->flush();
                    write_ = end;  // the next window starts at the frontier (rejected slots are rewritten)
                } else {
                    detach();
                }
            },
            [this](std::span<const float> embedding, std::uint32_t anchor, std::uint32_t position,
                   std::span<std::uint32_t> ids) {
                if (!live_) throw std::logic_error("ernie draft: proposal after the drafter was retired");
                embedding_ = embedding.first(kHidden);
                if (embedding.size() == 2U * kHidden) std::ranges::copy(embedding.last(kHidden), noise_.begin());
                spec::ParallelBlockDrafter drafter(dspark_block_policy, *binding_);
                drafter.start(anchor, position);
                std::vector<std::uint32_t> proposals;
                drafter.draft({}, static_cast<std::uint32_t>(ids.size()), proposals);
                if (proposals.size() != ids.size()) throw std::logic_error("ernie draft: wrong proposal width");
                std::ranges::copy(proposals, ids.begin());
                embedding_ = {};
            },
            [this](bool live) { set_live(live); },  // the lead retired the model arm (WindowOp::live)
        };
    }

private:
    void attach() {
        rank_.observe_draft([this](unsigned layer, const float*, const float* block, unsigned rows) {
            const auto tap = std::ranges::find(dspark_taps, static_cast<std::int32_t>(layer));
            if (tap == dspark_taps.end()) return;
            if (std::uint64_t{write_} + rows > kPositions) return;  // no slot: the commit that reaches it detaches
            const unsigned skip = first_ > write_ ? std::min(rows, first_ - write_) : 0U;  // prompt rows before the window
            const auto index = static_cast<unsigned>(tap - dspark_taps.begin());
            if (skip < rows && host_taps_) {  // diagnostic: the CPU reference of the tap mean (download, mean, upload)
                const unsigned n = rows - skip;
                streams_.resize(std::size_t{n} * kFlat);
                host_.resize(std::size_t{n} * kHidden);
                check(hipMemcpyAsync(streams_.data(), block + std::size_t{skip} * kFlat, streams_.size() * sizeof(float),
                                     hipMemcpyDeviceToHost, rank_.stream()), "draft tap download");
                check(hipStreamSynchronize(rank_.stream()), "draft tap sync");
                for (unsigned r = 0; r < n; ++r)
                    spec::dspark::tap_mean_bf16(std::span<const float>(streams_).subspan(std::size_t{r} * kFlat, kFlat),
                                                kStreams, std::span<float>(host_).subspan(std::size_t{r} * kHidden, kHidden));
                device_->upload_taps(index, host_, n, write_ + skip);
            } else if (skip < rows) {
                device_->write_taps(index, block + std::size_t{skip} * kFlat, rows - skip, write_ + skip);
            }
            if (layer == static_cast<unsigned>(dspark_taps.back())) write_ += rows;  // prompt windows follow each other
        });
    }
    void detach() {
        rank_.observe_draft({});
        live_ = false;
    }

    Rank& rank_;
    std::unique_ptr<DsparkDevice> device_;
    std::optional<spec::dspark::BlockForwardBinding<DsparkDevice>> binding_;
    unsigned write_ = 0;  // position of the next target row the observer sees
    unsigned first_ = 0;  // first position that enters the drafter context (prompt tail)
    bool live_ = false;
    std::span<const float> embedding_;
    std::vector<float> noise_, streams_, host_;
    bool host_taps_ = ::strix::envcfg::flag("STRIX_ERNIE_DSPARK_HOST_TAPS", false);
};
using DsparkBinding = RankDsparkBinding<HipRank>;

}  // namespace strix::ernie::device
