#pragma once

#include "serve/speculative_round.hpp"
#include "strix/serve/forward_graphs.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

template <class Picks>
struct PrepareSpeculativeTarget {
    const exec::CohortTableRow* current;
    exec::CohortTableRow* target;
    const core::GreedyPrefixPass* batch;
    const unsigned* kept;
    const PreparedRoundTokens* prepared;
    Picks current_picks;
    unsigned* usable;

    __device__ void operator()(std::size_t lane) const {
        const auto first = batch->rows[lane];
        const auto count = batch->rows[lane + 1U] - first;
        const auto& draft = prepared[lane];
        // An inactive lane may only touch rows beyond the outgoing window.
        const unsigned keep = kept[lane];
        const bool active = keep != 0U && keep <= count && draft.usable != 0U &&
            draft.frontier.position == current[first].position + keep &&
            draft.frontier.anchor == current_picks(first + keep - 1U);
        const auto position = active ? draft.frontier.position : current[first].position + count;
        unsigned available = 0U;
        if (active) {
            available = count - 1U > draft.frontier.depth ? 1U :
                (count < draft.usable ? count : draft.usable);
        }
        usable[lane] = available;
        const unsigned anchor = active ? draft.ids[0] : 0U;
        for (unsigned row = 0U; row < count; ++row) {
            auto next = current[first + row];
            next.position = position + row;
            next.token = row < available ? draft.ids[row] : anchor;
            target[first + row] = next;
        }
    }
};

// A fixed-shape resident draft can submit the next target after its proposal
// and before exposing the preceding round. The slot owner keeps the physical
// writes tentative until the scheduler confirms IDs, positions and shape.
class SpeculativeTargetPreview {
public:
    using Stream = device::native::Stream;

    struct Row {
        unsigned slot, position, width, anchor;
        std::span<float> history;
    };

    struct Binding {
        exec::CohortProgramKey program;
        std::size_t lanes;
        unsigned first_slot;
        std::uintptr_t tape;
        bool operator==(const Binding&) const = default;
    };

    SpeculativeTargetPreview(Stream stream, unsigned capacity)
        : stream_(stream), table_(capacity), reply_(1U + std::size_t{3U} * capacity),
          host_(reply_.span().size()), host_batch_(1U), batch_(1U) {
        ready_.reserve();
    }

    ~SpeculativeTargetPreview() {
        try { discard(); } catch (...) {}
    }

    [[nodiscard]] bool pending() const noexcept { return pending_; }
    [[nodiscard]] std::span<const Row> rows() const noexcept { return rows_; }

    [[nodiscard]] std::span<const float> checkpoint(std::size_t lane) const {
        return saved_history(lane);
    }

    [[nodiscard]] bool reserve(std::span<const Row> rows) {
        if (pending_) throw std::logic_error("speculative target still owns a preview");
        offsets_.clear();
        std::size_t total = 0U;
        for (const auto& row : rows) {
            offsets_.push_back(total);
            if (row.history.size() > std::numeric_limits<std::size_t>::max() - total) return false;
            total += row.history.size();
        }
        if (!backup_ || backup_->span().size() < total) {
            try {
                backup_ = std::make_unique<device::native::Buffer<float>>(total);
            } catch (const std::exception&) {
                return false;
            }
        }
        rows_.assign(rows.begin(), rows.end());
        return true;
    }

    template <class Work>
    bool record(const Binding& binding, const core::GreedyPrefixPass& batch, Work work) {
        if (binding_ != binding) {
            binding_ = binding;
            bool recording = false;
            if (!graph_.record(stream_, recording, work)) {
#if defined(__HIPCC__)
                (void)hipGetLastError();
#else
                (void)cudaGetLastError();
#endif
                return false;
            }
        }
        if (!graph_.installed()) return false;
        host_batch_.host().front() = batch;
        device::native::copy(batch_.data(), host_batch_.host().data(), sizeof(core::GreedyPrefixPass),
                             device::native::host_to_device, stream_);
        return true;
    }

    [[nodiscard]] const exec::CohortTableRow* table() const noexcept { return table_.data(); }

    [[nodiscard]] bool matches_stops(std::span<const std::span<const unsigned>> stops) const {
        if (stops.size() != rows_.size()) return false;
        const auto& batch = host_batch_.host().front();
        for (std::size_t i = 0U; i < stops.size(); ++i) {
            const auto first = batch.stop_offsets[i];
            const auto count = batch.stop_offsets[i + 1U] - first;
            if (!std::ranges::equal(stops[i], std::span<const unsigned>(batch.stops + first, count))) return false;
        }
        return true;
    }

    void enqueue_reply(core::ResidentGreedy::DevicePicks picks, std::span<const unsigned> flags, unsigned tokens,
                       std::size_t lanes) {
        auto* status = reply_.data();
        auto* top = status + 1U;
        auto* keep = top + tokens;
        auto* usable = keep + lanes;
        device::native::check(core::pointwise::elements(lanes,
            core::GreedyPrefixTransform{batch_.data(), picks, keep, table_.data(), usable}, stream_),
            "decide speculative preview prefix");
        device::native::clear(status, sizeof(unsigned), stream_);
        device::native::check(core::pointwise::elements(flags.size(), CollectRoundStatus{flags.data(), status}, stream_),
                              "collect speculative preview status");
        device::native::check(core::pointwise::elements(tokens,
            SnapshotDecodePicks<core::ResidentGreedy::DevicePicks>{picks, top}, stream_), "snapshot speculative preview picks");
    }

    void submit(const exec::CohortTableRow* current, const unsigned* kept, const PreparedRoundTokens* prepared,
                core::ResidentGreedy::DevicePicks current_picks, unsigned tokens) {
        const auto lanes = rows_.size();
        transfer_history(false);
        pending_ = true;
        device::native::check(core::pointwise::elements(lanes,
            PrepareSpeculativeTarget<core::ResidentGreedy::DevicePicks>{current, table_.data(), batch_.data(),
                kept, prepared, current_picks, reply_.data() + 1U + tokens + lanes}, stream_),
            "bind prepared speculative target");
        graph_.launch(stream_);
        ready_.record(stream_, false);
        transfer_.submit(ready_, [&](auto copy_stream) {
            device::native::copy(host_.host().data(), reply_.data(),
                                 (1U + tokens + 2U * lanes) * sizeof(unsigned), device::native::device_to_host, copy_stream);
        });
    }

    // Only the verified terminal picks predict the next scheduler inputs.
    void expect(std::span<const unsigned> picks, std::span<const unsigned> keep) {
        std::size_t start = 0U;
        for (std::size_t lane = 0U; lane < rows_.size(); ++lane) {
            auto& row = rows_[lane];
            row.position += keep[lane];
            row.anchor = picks[start + keep[lane] - 1U];
            start += row.width;
        }
    }

    [[nodiscard]] bool read(std::span<unsigned> picks, std::span<unsigned> keep, std::span<unsigned> usable) {
        transfer_.wait();
        const auto reply = host_.host();
        if (reply.front() != 0U) return false;
        const auto staged_keep = reply.subspan(1U + picks.size(), keep.size());
        const auto staged_usable = reply.subspan(1U + picks.size() + keep.size(), usable.size());
        for (std::size_t lane = 0U; lane < keep.size(); ++lane)
            if (staged_keep[lane] == 0U || staged_keep[lane] > staged_usable[lane] || staged_usable[lane] > rows_[lane].width)
                return false;
        std::ranges::copy(reply.subspan(1U, picks.size()), picks.begin());
        std::ranges::copy(staged_keep, keep.begin());
        std::ranges::copy(staged_usable, usable.begin());
        return true;
    }

    void publish() noexcept { pending_ = false; }

    void discard() {
        transfer_.drain();
        if (!std::exchange(pending_, false)) return;
        transfer_history(true);
        device::native::synchronize(stream_);
    }

private:
    [[nodiscard]] std::span<float> saved_history(std::size_t lane) const {
        return backup_->span().subspan(offsets_[lane], rows_[lane].history.size());
    }

    void transfer_history(bool restore) {
        for (std::size_t lane = 0U; lane < rows_.size(); ++lane) {
            const auto saved = saved_history(lane);
            const auto live = rows_[lane].history;
            device::native::copy(restore ? live.data() : saved.data(), restore ? saved.data() : live.data(),
                                 saved.size_bytes(), device::native::device_to_device, stream_);
        }
    }

    Stream stream_;
    device::native::Buffer<exec::CohortTableRow> table_;
    device::native::Buffer<unsigned> reply_;
    SpeculativeRoundHostBuffer<unsigned> host_;
    SpeculativeRoundHostBuffer<core::GreedyPrefixPass> host_batch_;
    device::native::Buffer<core::GreedyPrefixPass> batch_;
    SpeculativeReplyFence ready_;
    SpeculativeReplyCopy transfer_;
    std::unique_ptr<device::native::Buffer<float>> backup_;
    std::vector<std::size_t> offsets_;
    std::vector<Row> rows_;
    std::optional<Binding> binding_;
    ForwardGraph graph_;
    bool pending_ = false;
};

}  // namespace strix::serve
