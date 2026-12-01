#pragma once

#include "core/resident_greedy.hpp"
#include "strix/device/runtime.hpp"
#include "strix/exec/draft_graph.hpp"
#include "strix/spec/resident_runtime.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"
#include "strix/spec/verify/resident_block_policy.hpp"

#if defined(__HIPCC__)
#include "strix/hip_token_sampling_device.hpp"
#else
#include "strix/cuda/token_sampling_device.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace strix::spec {

namespace resident_block_detail {

namespace gpu = device::native;
#if defined(__HIPCC__)
using Sampler = HipTokenSamplerDevice;
inline constexpr auto prepare_verify = hip_prepare_resident_verify;
inline constexpr auto decide_greedy = hip_decide_resident_greedy;
#else
using Sampler = CudaTokenSamplerDevice;
inline constexpr auto prepare_verify = cuda_prepare_resident_verify;
inline constexpr auto decide_greedy = cuda_decide_resident_greedy;
#endif

template <class T>
struct Pinned {
    Pinned() {
        void* address{};
#if defined(__HIPCC__)
        gpu::check(hipHostMalloc(&address, sizeof(T)), "allocate resident pass staging");
#else
        gpu::check(cudaMallocHost(&address, sizeof(T)), "allocate resident pass staging");
#endif
        data = std::construct_at(static_cast<T*>(address));
    }
    ~Pinned() {
#if defined(__HIPCC__)
        (void)hipHostFree(data);
#else
        (void)cudaFreeHost(data);
#endif
    }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    T* data;
};

// Only the CUDA binding opts in to captured host transfers.
[[nodiscard]] inline bool graph_io_requested() {
#if defined(__HIPCC__)
    return false;
#else
    return envcfg::flag("STRIX_RESIDENT_PASS_GRAPH_IO", false, EnvFlagMatch::exact);
#endif
}

class CompletionEvent {
public:
    CompletionEvent() {
#if defined(__HIPCC__)
        gpu::check(hipEventCreateWithFlags(&event_, hipEventDisableTiming), "create resident pass completion");
#else
        gpu::check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming | cudaEventBlockingSync),
                   "create resident pass completion");
#endif
    }
    ~CompletionEvent() {
#if defined(__HIPCC__)
        (void)hipEventDestroy(event_);
#else
        (void)cudaEventDestroy(event_);
#endif
    }
    CompletionEvent(const CompletionEvent&) = delete;
    CompletionEvent& operator=(const CompletionEvent&) = delete;

    void wait(gpu::Stream stream) {
#if defined(__HIPCC__)
        gpu::check(hipEventRecord(event_, stream), "record resident pass completion");
        gpu::check(hipEventSynchronize(event_), "wait for resident pass completion");
#else
        gpu::check(cudaEventRecord(event_, stream), "record resident pass completion");
        gpu::check(cudaEventSynchronize(event_), "wait for resident pass completion");
#endif
    }

private:
#if defined(__HIPCC__)
    hipEvent_t event_{};
#else
    cudaEvent_t event_{};
#endif
};

struct CheckVerifyFlags {
    const unsigned* flags;
    std::size_t count;
    exec::ResidentDraftVerifyOutput* reply;
    __device__ void operator()(std::size_t) const {
        for (std::size_t i = 0U; i < count; ++i) {
            if (flags[i] == 0U) continue;
            *reply = {};
            return;
        }
    }
};

struct HistoryStream {
    float* destination;
    const float* checkpoint;
    const float* tape;
    unsigned rows, width;
};

struct RebuildHistory {
    const HistoryStream* streams;
    const exec::ResidentDraftVerifyOutput* reply;
    std::size_t stride;
    unsigned width;

    __device__ void operator()(std::size_t index) const {
        const auto keep = reply->keep;
        if (keep == 0U || keep >= width) return;
        const auto& stream = streams[index / stride];
        const auto i = index % stride;
        const auto n = std::size_t{stream.rows} * stream.width;
        if (i >= n) return;
        stream.destination[i] = session::resident_history_value(stream.checkpoint, stream.tape, n, stream.width, keep, i);
    }
};

}  // namespace resident_block_detail

// One workspace and ordered stream own every address captured here. The
// caller stages state before submission and observes the compact reply before
// reusing the input or publishing its frontier.
class ResidentBlockPass {
    using HistoryStream = resident_block_detail::HistoryStream;
    using Sampler = resident_block_detail::Sampler;
public:
    struct Input {
        exec::ResidentDraftVerifyInput verify;
        exec::DraftGraphInput context;
    };

    using Output = exec::ResidentDraftVerifyOutput;

    ResidentBlockPass(device::native::Stream stream, unsigned vocabulary, std::size_t stride, unsigned width,
                      bool sampled, bool graph)
        : stream_(stream), stride_(stride), vocabulary_(vocabulary), graph_enabled_(graph),
          graph_io_(graph && resident_block_detail::graph_io_requested()),
          scores_(stride * width), greedy_(sampled ? nullptr : std::make_unique<core::ResidentGreedy>(width, vocabulary)),
          sampler_(sampled ? std::make_unique<Sampler>(vocabulary, width) : nullptr),
          sampled_batch_(sampled ? 1U : 0U),
          choice_ids_(sampled ? std::size_t{width - 1U} * resident_draft_max_support : 0U),
          choice_probabilities_(choice_ids_.span().size()) {}

    [[nodiscard]] bool captures_io() const noexcept { return graph_io_; }
    [[nodiscard]] exec::StepBlock* target_step() const { return &metadata_.data()->step; }
    [[nodiscard]] std::span<float> logits() const { return scores_.span(); }

    template <class State>
    void bind_history(const State& state, std::span<const float> checkpoint) {
        if (history_) return;  // this pass is bound to one physical slot
        state.visit_resident_history(checkpoint, [&](float* dst, const float* base, const float* tape,
                                                       unsigned rows, unsigned width) {
            host_history_.push_back({dst, base, tape, rows, width});
            history_stride_ = std::max(history_stride_, std::size_t{rows} * width);
        });
        history_ = std::make_unique<device::native::Buffer<HistoryStream>>(host_history_.size());
        device::native::copy(history_->data(), host_history_.data(), history_->span().size_bytes(),
                             device::native::host_to_device, stream_);
    }

    template <class Propose, class Forward>
    void submit(const Input& input, unsigned width, unsigned draft_block, const void* drafter, std::uint64_t binding,
                const TokenSampler* sampler, std::span<const unsigned> flags, Propose&& propose, Forward&& forward) {
        if (width < 2U || width > exec::kResidentDraftVerifyRows || width > scores_.span().size() / stride_ || !history_ ||
            ((sampler != nullptr) != (sampler_ != nullptr)))
            throw std::invalid_argument("invalid resident block pass binding");
        const auto work = [&](const Input* device_input) {
            const auto* verify = &device_input->verify;
            const ResidentBlockProposalStorage storage{choice_ids_.span(), choice_probabilities_.span(),
                                                       sampled_batch_.data()};
            const auto proposal = propose(device_input, storage);
            resident_block_detail::prepare_verify({
                .input = verify, .greedy_proposals = sampler ? nullptr : proposal.ids,
                .sampled_proposals = proposal.batch, .draft_failure = proposal.failure,
                .metadata = metadata_.data(), .width = width, .draft_block = draft_block,
                .greedy_count = width - 1U,
            }, stream_);
            forward();
            if (sampler) {
                sampler_->enqueue_resident(sampler->policy(), sampler->options().acceptance,
                    {verify, metadata_.data(), proposal.batch, scores_.data(), stride_, width, output_.data()}, stream_);
            } else {
                enqueue_greedy(width);
                resident_block_detail::decide_greedy(verify, metadata_.data(), greedy_tokens(), output_.data(), stream_);
            }
            device::native::check(core::pointwise::elements(1U,
                resident_block_detail::CheckVerifyFlags{flags.data(), flags.size(), output_.data()}, stream_),
                "check resident target flags");
            if (history_stride_ != 0U)
                device::native::check(core::pointwise::elements(history_stride_ * host_history_.size(),
                    resident_block_detail::RebuildHistory{history_->data(), output_.data(), history_stride_, width},
                    stream_), "rebuild resident verify history");
            if (graph_io_) copy_reply();
        };
        auto& slot = graphs_[width - 1U];
        if (graph_enabled_) {
            const auto policy = sampler ? sampler->policy() : TokenSamplingPolicy{};
            const auto mode = sampler ? sampler->options().acceptance : SampledAcceptance::coupled;
            const auto argmax = sampler ? sampler->options().argmax_draft_below : 0.0F;
            if (slot.drafter != drafter || slot.binding != binding || !same_token_transform(slot.policy, policy) || slot.mode != mode || slot.argmax != argmax) {
                slot.graph.reset();
                slot.drafter = drafter;
                slot.binding = binding;
                slot.policy = policy;
                slot.mode = mode;
                slot.argmax = argmax;
            }
            const auto upload = graph_io_ ? device::native::StepDescriptorUpload::captured
                                          : device::native::StepDescriptorUpload::ahead;
            if (slot.graph.try_launch_bound(stream_, width, input, [&] { work(slot.graph.capture_descriptor()); }, upload))
                return;
        }
        *eager_staging_.data = input;
        device::native::copy(eager_input_.data(), eager_staging_.data, sizeof(input),
                             device::native::host_to_device, stream_);
        work(eager_input_.data());
        ++eager_passes_;
        eager_rows_ += width;
    }

    void enqueue_reply() {
        if (!graph_io_) copy_reply();
    }
    void wait() { completion_.wait(stream_); }
    [[nodiscard]] const Output& reply() const { return *reply_.data; }
    [[nodiscard]] std::uint64_t eager_passes() const { return eager_passes_; }
    [[nodiscard]] std::uint64_t eager_rows() const { return eager_rows_; }
    [[nodiscard]] std::uint64_t graph_launches() const { return graph_submissions().launches; }
    [[nodiscard]] exec::StepGraphSubmissions graph_submissions() const {
        exec::StepGraphSubmissions total{};
        for (const auto& slot : graphs_) {
            const auto& work = slot.graph.submissions();
            total.launches += work.launches;
            total.rows += work.rows;
            total.nodes += work.nodes;
        }
        return total;
    }
    [[nodiscard]] unsigned graph_captures() const {
        unsigned captures = 0U;
        for (const auto& slot : graphs_) captures += slot.graph.instantiations();
        return captures;
    }

private:
    void copy_reply() {
        device::native::copy(reply_.data, output_.data(), sizeof(Output), device::native::device_to_host, stream_);
    }

    void enqueue_greedy(unsigned width) {
        const auto rows = scores_.span().first(std::size_t{width - 1U} * stride_ + vocabulary_);
#if defined(__HIPCC__)
        greedy_->enqueue_rows(rows, width, stride_, stream_);
        greedy_->export_device_tokens(width, greedy_indices_.data(), stream_);
#else
        greedy_->enqueue_rows(rows, width, stride_, stream_, false);
#endif
    }
    [[nodiscard]] const std::uint32_t* greedy_tokens() const {
#if defined(__HIPCC__)
        return greedy_indices_.data();
#else
        return greedy_->step_program_device_token();
#endif
    }

    struct GraphSlot {
        device::native::BasicStepGraph<Input> graph;
        const void* drafter = nullptr;
        std::uint64_t binding = 0U;
        TokenSamplingPolicy policy{};
        SampledAcceptance mode = SampledAcceptance::coupled;
        float argmax = 0.0F;
    };

    device::native::Stream stream_;
    std::size_t stride_;
    unsigned vocabulary_;
    bool graph_enabled_;
    bool graph_io_;
    device::native::Buffer<float> scores_;
    std::unique_ptr<core::ResidentGreedy> greedy_;
    std::unique_ptr<Sampler> sampler_;
#if defined(__HIPCC__)
    device::native::Buffer<std::uint32_t> greedy_indices_{exec::kResidentDraftVerifyRows};
#endif
    device::native::Buffer<ResidentTokenDraftBatch> sampled_batch_;
    device::native::Buffer<std::uint32_t> choice_ids_;
    device::native::Buffer<double> choice_probabilities_;
    device::native::Buffer<session::ResidentVerifyMetadata> metadata_{1U};
    device::native::Buffer<Output> output_{1U};
    device::native::Buffer<Input> eager_input_{1U};
    resident_block_detail::Pinned<Input> eager_staging_;
    resident_block_detail::Pinned<Output> reply_;
    resident_block_detail::CompletionEvent completion_;
    std::unique_ptr<device::native::Buffer<HistoryStream>> history_;
    std::vector<HistoryStream> host_history_;
    std::size_t history_stride_ = 0U;
    std::array<GraphSlot, exec::kResidentDraftVerifyRows> graphs_{};
    std::uint64_t eager_passes_ = 0U;
    std::uint64_t eager_rows_ = 0U;
};

// A slot owner binds the target's state and one drafter. Geometry and
// request leases select the pass before any GPU work is submitted.
class ResidentBlockOwner {
public:
    template <class Target, class Draft>
    [[nodiscard]] exec::ResidentDraftVerifyOutput step(Target& target, Draft& draft,
        unsigned anchor, unsigned first, unsigned room, std::span<const unsigned> stops, TokenSampler* sampler) {
        const auto context = target.resident_draft_context();
        const auto block = draft.resident_block();
        const auto capacity = std::bit_floor(std::min({block, target.max_verify_rows(), exec::kResidentDraftVerifyRows}));
        const auto width = std::bit_floor(std::min(capacity, room));
        if (stops.size() > exec::kStepMaxStops || first >= context || block > context - first ||
            !target.admits_resident_draft_width(first, width)) return {};
        const auto mode = sampler ? 1U : 0U;
        auto& pass = passes_[mode];
        if (!pass)
            pass.emplace(target.resident_draft_stream(), target.scored_vocab(), Target::kLogitPitch, capacity,
                         sampler != nullptr, exec::resident_draft_graph_requested());
        last_pass_ = &*pass;
        exec::ResidentDraftVerifyInput input{
            .lease = target.resident_draft_lease(++pass_id_),
            .rng_key = sampler ? speculation_rng_detail::identity_key(sampler->rng_identity()) : 0U,
            .frontier = first, .anchor = anchor, .context = context, .remaining = room,
            .tap_frontier = draft.projected_tap_frontier(), .window = draft.resident_context_window(),
            .stop_count = static_cast<unsigned>(stops.size()),
        };
        std::ranges::copy(stops, input.stops.ids);
        session::ResidentVerifyTransaction transaction(input);
        const auto verify = [&]() -> const exec::ResidentDraftVerifyOutput& {
            const auto taps = draft.stage_resident_context(input, width - 1U, sampler, pass->captures_io());
            const auto submit = [&](const auto& forward) {
                pass->submit({input, taps}, width, block, &draft, target.resident_draft_identity(), sampler,
                    target.resident_verify_flags(),
                    [&](const ResidentBlockPass::Input* device_input, ResidentBlockProposalStorage storage) {
                        return draft.enqueue_block_proposals(&device_input->verify, &device_input->context,
                                                             width - 1U, sampler, storage);
                    }, forward);
            };
            target.stage_resident_draft(*pass, submit, first, width, transaction);
            draft.publish_resident_context(taps);
            return pass->reply();
        };
        const auto commit = [&](const exec::ResidentDraftVerifyOutput& reply) {
            const auto& committed = transaction.commit(reply.keep, reply.stop,
                [&](unsigned keep) { target.publish_resident_draft(keep); });
            if (sampler) count_decisions(*sampler, committed);
            auto& counters = committed_[mode];
            counters.proposed += committed.proposed;
            counters.accepted += committed.accepted;
            counters.emitted += committed.keep;
            return committed;
        };
        const auto retire = [&] { target.retire_resident_draft(); };
        if (resident_runtime_enabled()) return settle_resident_draft(verify, commit, retire);
        return resident_draft_transaction([&] { return commit(verify()); }, retire);
    }

    void report(const char* source) const {
        if (!last_pass_) return;
        std::fprintf(stderr, "strix-resident-draft/v1 source=%s captures=%u graph_launches=%llu eager_passes=%llu\n",
            source, last_pass_->graph_captures(), static_cast<unsigned long long>(last_pass_->graph_launches()),
            static_cast<unsigned long long>(last_pass_->eager_passes()));
        for (unsigned mode = 0U; mode < passes_.size(); ++mode) {
            if (!passes_[mode]) continue;
            const auto& pass = *passes_[mode];
            const auto graph = pass.graph_submissions();
            const auto& counters = committed_[mode];
            std::fprintf(stderr, "strix-resident-pass-stats/v1 source=%s captures=%u graph_launches=%llu eager_passes=%llu "
                "mode=%s graph_io=%d graph_nodes=%llu graph_rows=%llu eager_rows=%llu "
                "proposed=%llu accepted=%llu emitted=%llu\n",
                source, pass.graph_captures(), static_cast<unsigned long long>(graph.launches),
                static_cast<unsigned long long>(pass.eager_passes()), mode == 0U ? "greedy" : "sampled", pass.captures_io(),
                static_cast<unsigned long long>(graph.nodes), static_cast<unsigned long long>(graph.rows),
                static_cast<unsigned long long>(pass.eager_rows()), counters.proposed, counters.accepted, counters.emitted);
        }
    }

private:
    static void count_decisions(TokenSampler& sampler, const exec::ResidentDraftVerifyOutput& reply) {
        for (unsigned row = 0U; row < reply.proposed; ++row) sampler.count_draft();
        const auto first = std::uint64_t{reply.frontier} - reply.keep + 1U;
        const bool trace = sampler.rng_digest().has_value();
        for (unsigned row = 0U; row < reply.keep; ++row) {
            const bool drafted = row < reply.proposed;
            if (trace) (void)sampler.uniforms(first + row, drafted);
            sampler.count({.token = reply.ids[row], .drafted = drafted, .accepted = row < reply.accepted});
        }
    }

    struct Counters {
        unsigned long long proposed{}, accepted{}, emitted{};
    };
    std::array<std::optional<ResidentBlockPass>, 2> passes_;
    std::array<Counters, 2> committed_{};
    const ResidentBlockPass* last_pass_ = nullptr;
    std::uint64_t pass_id_ = 0U;
};

}  // namespace strix::spec
