#pragma once

#include "core/cohort_greedy_prefix.hpp"
#include "serve/speculative_graph.hpp"
#include "spec/lane/resident_block_replies.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/spec/round_frontier.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"

#include <algorithm>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// Mapped input is read only before the round's reply event. Captured copies
// target pinned memory and keep the same addresses over the lifetime of a bucket.
template <class T>
class SpeculativeRoundHostBuffer {
public:
    explicit SpeculativeRoundHostBuffer(std::size_t count) : size_(count) {
        void* host{};
        void* mapped{};
#if defined(__HIPCC__)
        device::native::check(hipHostMalloc(&host, count * sizeof(T), hipHostMallocMapped | hipHostMallocCoherent),
                              "allocate round staging");
#else
        device::native::check(cudaHostAlloc(&host, count * sizeof(T), cudaHostAllocMapped), "allocate round staging");
#endif
        host_ = static_cast<T*>(host);
        std::uninitialized_default_construct_n(host_, size_);
        try {
#if defined(__HIPCC__)
            device::native::check(hipHostGetDevicePointer(&mapped, host, 0), "map round staging");
#else
            device::native::check(cudaHostGetDevicePointer(&mapped, host, 0), "map round staging");
#endif
            device_ = static_cast<T*>(mapped);
        } catch (...) {
            free();
            throw;
        }
    }

    ~SpeculativeRoundHostBuffer() { free(); }
    SpeculativeRoundHostBuffer(const SpeculativeRoundHostBuffer&) = delete;
    SpeculativeRoundHostBuffer& operator=(const SpeculativeRoundHostBuffer&) = delete;

    [[nodiscard]] std::span<T> host() const noexcept { return {host_, size_}; }
    [[nodiscard]] T* device() const noexcept { return device_; }

private:
    void free() noexcept {
#if defined(__HIPCC__)
        (void)hipHostFree(host_);
#else
        (void)cudaFreeHost(host_);
#endif
    }

    std::size_t size_;
    T* host_{};
    T* device_{};
};

template <class Picks>
struct AdvanceRoundDrafts {
    const spec::RoundDraftSeed* seeds;
    const std::uint32_t* keep;
    const std::uint32_t* stops;
    const std::uint32_t* offsets;
    Picks picks;
    spec::RoundDraftNext* next;
    unsigned vocabulary;
    const std::uint32_t* usable;

    __device__ void operator()(std::size_t lane) const {
        const auto& seed = seeds[lane];
        const auto accepted = usable && usable[seed.window] != seed.width ? 0U : keep[seed.window];
        const auto id = accepted > 0U && accepted <= seed.width
            ? picks(seed.row + accepted - 1U) : vocabulary;
        bool stopped = false;
        for (auto i = offsets[seed.window]; i < offsets[seed.window + 1U]; ++i) stopped = stopped || id == stops[i];
        next[lane] = spec::advance_round_draft(seed, accepted, id, stopped, vocabulary);
    }
};

struct RoundHistoryRegion {
    float* destination;
    const float* checkpoint;
    const float* tape;
    unsigned rows;
    unsigned width;
};

struct RepairRoundHistory {
    const RoundHistoryRegion* regions;
    std::size_t stride;
    const core::GreedyPrefixPass* windows;
    const std::uint32_t* keeps;
    unsigned lane;

    __device__ void operator()(std::size_t i) const {
        const auto keep = keeps[lane];
        if (keep == 0U || keep >= windows->rows[lane + 1U] - windows->rows[lane]) return;
        const auto& region = regions[i / stride];
        const auto n = std::size_t{region.rows} * region.width;
        const auto element = i % stride;
        if (element < n)
            region.destination[element] = session::resident_history_value(
                region.checkpoint, region.tape, n, region.width, keep, element);
    }
};

// The tape and checkpoint addresses are bound per slot, independent of the
// round's moving positions and keep counts.
class SpeculativeRoundHistory {
public:
    SpeculativeRoundHistory(std::span<const RoundHistoryRegion> regions, device::native::Stream stream)
        : staging_(regions.size()), device_(regions.size()) {
        std::ranges::copy(regions, staging_.host().begin());
        for (const auto& region : regions) stride_ = std::max(stride_, std::size_t{region.rows} * region.width);
        device::native::copy(device_.data(), staging_.host().data(), regions.size_bytes(),
                             device::native::host_to_device, stream);
    }

    void enqueue(unsigned lane, const core::CohortGreedyPrefix& prefix, device::native::Stream stream) const {
        if (stride_ == 0U) return;
        device::native::check(core::pointwise::elements(stride_ * device_.span().size(),
            RepairRoundHistory{device_.data(), stride_, prefix.device_batch(), prefix.device_keeps(), lane}, stream),
            "repair speculative round history");
    }

private:
    SpeculativeRoundHostBuffer<RoundHistoryRegion> staging_;
    device::native::Buffer<RoundHistoryRegion> device_;
    std::size_t stride_ = 0U;
};

struct ResidentRoundInputs {
    const spec::RoundDraftTake* take_by_slot;
    const spec::RoundDraftNext* frontiers;
    const spec::resident_block_detail::Pick* picks;
    unsigned stride;
    unsigned vocabulary;
};

struct ApplyResidentRoundInputs {
    ResidentRoundInputs inputs;
    exec::CohortTableRow* table;
    const core::GreedyPrefixPass* windows;
    std::uint32_t* usable;

    __device__ void operator()(std::size_t lane) const {
        const auto start = windows->rows[lane];
        const auto depth = windows->rows[lane + 1U] - start - 1U;
        unsigned used = 0U;
        if (depth != 0U) {
            const auto& take = inputs.take_by_slot[table[start].slot];
            if (depth <= inputs.stride && depth <= take.expected.depth &&
                (!inputs.frontiers || spec::matches_round_draft(inputs.frontiers[take.index].frontier, take.expected, depth)) &&
                table[start].position == take.expected.position && table[start].token == take.expected.anchor) {
                const auto* picks = inputs.picks + std::size_t{take.index} * inputs.stride;
                for (; used < depth; ++used) {
                    const auto& pick = picks[used];
                    if (pick.failure != 0U || pick.token >= inputs.vocabulary) break;
                    table[start + used + 1U].token = pick.token;
                }
            }
        }
        // Unfilled rows still carry valid anchor placeholders. They are
        // tentative and cannot extend the committed prefix.
        usable[lane] = used + 1U;
    }
};

class SpeculativeRoundDraft {
public:
    virtual ~SpeculativeRoundDraft() = default;
    // A nonzero value identifies the launch bindings for this whole round.
    virtual std::uint64_t prepare(std::span<const session::SlotRows>, std::span<const std::uint32_t>, bool resident) = 0;
    [[nodiscard]] virtual ResidentRoundInputs resident_inputs() const = 0;
    virtual void enqueue(const core::CohortGreedyPrefix&, const core::ResidentGreedy&, bool resident) = 0;
    virtual void enqueue_draft(bool capturing, bool resident) = 0;
    virtual void submitted(bool resident) noexcept = 0;
    virtual void finish_resident_inputs(std::span<const session::SlotRows>, std::span<const std::uint32_t>,
                                        bool consumed) = 0;
};

struct CollectRoundStatus {
    const unsigned* flags;
    unsigned* status;
    __device__ void operator()(std::size_t row) const {
        if (flags[row] != 0U) atomicOr(status, 1U);
    }
};

// One executable per physical row bucket. Addresses that a native operation
// bakes into its launch are part of the binding key. Positions and IDs are table data.
class SpeculativeRoundGraph {
    struct Bucket {
        unsigned rows;
        exec::CohortProgramKey key;
        bool resident;
        device::native::StepGraph graph;
    };

public:
    struct Submission {
        bool launched;
        bool captured;
    };

    SpeculativeRoundGraph(device::native::Stream stream, unsigned capacity)
        : stream_(stream), table_(capacity), staging_(capacity), status_(1U), host_status_(1U) {
        reply_.reserve();
    }

    ~SpeculativeRoundGraph() {
        try { device::native::synchronize(stream_); } catch (...) {}
    }

    template <class Work>
    Submission submit(std::span<const exec::CohortTableRow> rows, const exec::CohortProgramKey& key,
                      bool resident, Work&& work) {
        if (rows.empty() || rows.size() > table_.span().size() || rows.size() != key.width)
            throw std::invalid_argument("invalid speculative round bucket");
        const auto width = static_cast<unsigned>(rows.size());
        auto& bucket = select_bucket(width, key, resident);
        if (bucket.key != key) {
            bucket.graph.reset();
            bucket.key = key;
        }
        std::ranges::copy(rows, staging_.host().begin());
        device::native::copy(table_.data(), staging_.host().data(), rows.size_bytes(),
                             device::native::host_to_device, stream_);
        const auto before = bucket.graph.instantiations();
        const bool ran = bucket.graph.try_launch_resident(stream_, width, [&] {
            work(table_.data(), bucket.graph.capturing());
        }, static_cast<unsigned>(table_.span().size()));
        if (!ran) device::native::synchronize(stream_);
        return {ran, ran && bucket.graph.instantiations() != before};
    }

    void enqueue_resident_inputs(const ResidentRoundInputs& inputs, exec::CohortTableRow* table,
                                 const core::CohortGreedyPrefix& prefix, std::size_t lanes) {
        device::native::check(core::pointwise::elements(lanes,
            ApplyResidentRoundInputs{inputs, table, prefix.device_batch(), prefix.device_usable()}, stream_),
            "apply resident round proposals");
    }

    void enqueue_reply(std::span<const unsigned> flags, bool capturing) {
        device::native::clear(status_.data(), sizeof(unsigned), stream_);
        if (!flags.empty())
            device::native::check(core::pointwise::elements(flags.size(), CollectRoundStatus{flags.data(), status_.data()},
                                 stream_), "collect speculative round status");
        device::native::copy(host_status_.host().data(), status_.data(), sizeof(unsigned),
                             device::native::device_to_host, stream_);
        reply_.record(stream_, capturing);
    }

    [[nodiscard]] unsigned wait_reply() const {
        reply_.wait();
        return host_status_.host().front();
    }

private:
    Bucket& select_bucket(unsigned rows, const exec::CohortProgramKey& key, bool resident) {
        const auto found = std::ranges::find_if(buckets_, [&](const auto& entry) {
            return entry->resident == resident && entry->rows == rows && (!resident || entry->key == key);
        });
        if (found != buckets_.end()) {
            if (!resident) return **found;
            std::rotate(found, found + 1, buckets_.end());
            return *buckets_.back();
        }
        // Bounded reuse across recurrent K and active-width changes.
        constexpr std::ptrdiff_t resident_capacity = 8;
        const auto is_resident = [](const auto& entry) { return entry->resident; };
        if (resident && std::ranges::count_if(buckets_, is_resident) == resident_capacity)
            buckets_.erase(std::ranges::find_if(buckets_, is_resident));
        auto bucket = std::unique_ptr<Bucket>(new Bucket{rows, key, resident, {}});
        buckets_.push_back(std::move(bucket));
        return *buckets_.back();
    }

    device::native::Stream stream_;
    device::native::Buffer<exec::CohortTableRow> table_;
    SpeculativeRoundHostBuffer<exec::CohortTableRow> staging_;
    device::native::Buffer<unsigned> status_;
    SpeculativeRoundHostBuffer<unsigned> host_status_;
    SpeculativeReplyFence reply_;
    std::vector<std::unique_ptr<Bucket>> buckets_;
};

}  // namespace strix::serve
