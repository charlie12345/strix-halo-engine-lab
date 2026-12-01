#pragma once

#include "spec/lane/resident_block_replies.hpp"
#include "core/markov_head_device.hpp"
#include "core/resident_greedy.hpp"
#include "inkling2_mini_dspark_context.hpp"
#include "inkling2_mini_resident_decoder.hpp"
#include "ops/glu/swiglu_rows.hpp"
#include "spec/draft/compact_picker_device.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/draft/pick_confidence.hpp"

#include <bit>
#include <memory>
#include "strix/serve/cohort_decode.hpp"

namespace strix::inkling2 {

namespace mini_dspark_device {

#if defined(__HIPCC__)
template <bool RowWindow>
struct HipAttentionPolicy
    : attn_core::dense::PreparedBf16Policy<kHeadWidth, kQueryHeads / kKvHeads, false, false, 1U, 16U, true,
                                         false, RowWindow> {
    static constexpr float kScaleLog2 = 0.08838834764831845F * 1.4426950408889634F;
};
#endif

inline void attend(unsigned window, bool row_window, unsigned anchor, session::VisitKvRows cache,
                   const float* q, const float* k, const float* v, float* output, const std::uint16_t* zeros, unsigned* failure,
                   mini_gpu::Stream stream, const std::uint32_t* device_anchor = nullptr) {
    constexpr auto block = MiniDSparkCheckpoint::block;
#if defined(__HIPCC__)
    namespace dense = attn_core::dense;
    const attn_core::PreparedGqaAttentionRows rows{q, k, v, nullptr, nullptr, output, anchor, block};
    const dense::PreparedBf16Cache view{cache.keys, cache.values, zeros, cache.slots, cache.wrapped};
    if (device_anchor) {
        const auto enqueue = [&]<bool RowWindow> {
            using Policy = HipAttentionPolicy<RowWindow>;
            const auto args = dense::bind_prepared_bf16<Policy>(kKvHeads, window, 0U, rows, view, failure);
            return dense::launch_prepared_bf16_block_replay<Policy, RowWindow>(args, device_anchor, stream);
        };
        mini_gpu::check(core::pointwise::elements(std::size_t{block} * kKvWidth,
            spec::dflash::row_ops::StoreIndirectKv{k, v, cache.keys, cache.values, device_anchor, nullptr,
                kKvWidth, cache.wrapped ? cache.slots : 0U, failure}, stream), "store replayed DSpark block");
        mini_gpu::check(row_window ? enqueue.template operator()<true>() : enqueue.template operator()<false>(),
                        "attend replayed DSpark block");
        return;
    }
    const auto status = row_window
        ? dense::append_prepared_bf16<HipAttentionPolicy<true>, true>(kKvHeads, window, 0U, rows, view, failure, stream, {}, 1U)
        : dense::append_prepared_bf16<HipAttentionPolicy<false>, true>(kKvHeads, window, 0U, rows, view, failure, stream, {}, 1U);
    mini_gpu::check(status, "attend DSpark block");
#else
    (void)zeros;
    const cuda_core::AttentionDims dims{kQueryHeads, kKvHeads, kHeadWidth, 0.08838834764831845F, cache.slots};
    const cuda_core::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, cache.wrapped, true, row_window};
    mini_gpu::check(cuda_core::append_attention_prepared_bf16(dims, policy, q, k, v,
        reinterpret_cast<__nv_bfloat16*>(cache.keys), reinterpret_cast<__nv_bfloat16*>(cache.values),
        anchor, block, output, stream, cuda_core::FlashPipe::pad2, failure, device_anchor), "attend DSpark block");
#endif
}

}  // namespace mini_dspark_device

// Request-owned binding. The verifier controls target publication; the shared
// controller supplies the next anchor and the number of proposals to read.
class MiniResidentDSpark final : public spec::ChainDrafter {
    using D = MiniDSparkCheckpoint;
    static constexpr unsigned rank = D::markov_rank;
    static constexpr unsigned recurrent_width = 2U * rank;
    static constexpr unsigned context_width = 2U * kHiddenWidth;
    static constexpr unsigned affine_width = recurrent_width + context_width;
    static constexpr unsigned affine_outputs = 3U * rank;
    static constexpr unsigned max_drafts = D::block - 1U;

    struct LaneJob {
        unsigned slot, anchor, position, count;
        MiniDSparkDeviceContext* context;
        std::span<const std::uint16_t> taps;
    };

public:
    MiniResidentDSpark(MiniResidentDecoder& target, unsigned positions, const std::string& path, unsigned lane_slots = 1U)
        : target_(target), stream_(target.stream_.get()), weights_(path, stream_), context_(positions, weights_),
          batch_lanes_(spec::block_batch_capacity(lane_slots, target.max_rows_, D::block)),
          forward_binding_(*this), controller_(D::policy(), forward_binding_), hidden_(block_rows() * kHiddenWidth),
          normalized_(hidden_.span().size()),
          branch_(hidden_.span().size()), query_(block_rows() * kQueryWidth), attended_(query_.span().size()),
          key_(block_rows() * kKvWidth), value_(key_.span().size()), gate_(block_rows() * D::intermediate),
          up_(gate_.span().size()), zero_(kHeadWidth), failure_(1U), features_(proposal_rows() * context_width),
          context_affine_(proposal_rows() * affine_outputs), recurrent_affine_(std::size_t{batch_lanes_} * affine_outputs),
          recurrent_(std::size_t{batch_lanes_} * recurrent_width), latent_(std::size_t{batch_lanes_} * rank),
          context_matrix_(affine_outputs * context_width), recurrent_matrix_(affine_outputs * recurrent_width),
          folded_(std::size_t{kOutputVocabulary} * rank), bias_(kOutputVocabulary),
          scores_(proposal_rows() * kOutputVocabulary), correction_(std::size_t{batch_lanes_} * kOutputVocabulary),
#if defined(__HIPCC__)
          pick_scratch_(static_cast<std::size_t>(hip_greedy_rows_scratch_bytes(1U, kOutputVocabulary))),
          pick_reply_(1U),
#else
          pick_scratch_(head_argmax::default_chunks(kOutputVocabulary)),
#endif
          picks_(proposal_rows()), pick_confidence_(proposal_rows()) {
        mini_gpu::clear(zero_.data(), zero_.span().size_bytes(), stream_);
        const auto* affine = weights_.get("markov_head.rnn_proj.weight");
        transform(context_matrix_.span().size(),
                  core::markov_device::CopyAffineSlice{affine, context_matrix_.data(), affine_width, context_width,
                                                       recurrent_width});
        transform(recurrent_matrix_.span().size(),
                  core::markov_device::CopyAffineSlice{affine, recurrent_matrix_.data(), affine_width, recurrent_width, 0U});
        // The folded head depends only on weights: build it here, at load, not in the first draft round (it is a
        // 201K x (rank + 1) x 2,304 FP64 dot product, seconds on gfx1151, which landed inside the timed decode).
        fold();
        // Set up on the same stream as the target. Failed setup ends this request.
        mini_gpu::synchronize(stream_);
    }

    void start(std::uint32_t anchor, std::uint32_t position) {
        const auto taps = target_.committed_taps();
        if (taps.size() != MiniDSparkTapPlan::elements(position))
            throw std::logic_error("invalid resident DSpark start frontier");
        const auto sequence = target_.slot0_sequence();
        if (sequence != slot0_sequence_) context_.reset();
        slot0_sequence_ = sequence;
        controller_.start(anchor, position);
    }

    using RoundOffer = spec::LaneDraftOffer;

    [[nodiscard]] static constexpr unsigned resident_block() { return D::block; }
    [[nodiscard]] static constexpr unsigned resident_context_window() { return 0U; }
    [[nodiscard]] unsigned projected_tap_frontier() const {
        return slot0_sequence_ == target_.slot0_sequence() ? context_.projected() : 0U;
    }

    [[nodiscard]] exec::DraftGraphInput stage_resident_context(
        const exec::ResidentDraftVerifyInput& input, unsigned, const TokenSampler* sampler) {
        if (input.frontier == 0U || input.tap_frontier != projected_tap_frontier() ||
            input.lease.generation != target_.slot0_sequence() || input.lease.slot != 0U)
            throw std::invalid_argument("invalid resident DSpark context binding");
        if (sampler && !compact_picker_) compact_picker_ = std::make_unique<spec::CompactDraftPicker>();
        start(input.anchor, input.frontier);
        mini_gpu::clear(failure_.data(), sizeof(unsigned), stream_);
        return context_.stage(target_.committed_taps(), target_.backend_, target_.max_rows_, failure_.data(), stream_);
    }

    void publish_resident_context(const exec::DraftGraphInput& input) { context_.publish(input); }

    [[nodiscard]] spec::ResidentBlockProposals enqueue_block_proposals(const exec::ResidentDraftVerifyInput* input,
        const exec::DraftGraphInput* context, unsigned count, const TokenSampler* sampler,
        spec::ResidentBlockProposalStorage storage) {
        const auto entries = std::size_t{count} * spec::CompactDraftPicker::support_size;
        if (!input || !context || count == 0U || count > max_drafts || (sampler &&
            (!compact_picker_ || !storage.batch || storage.tokens.size() < entries || storage.probabilities.size() < entries)))
            throw std::invalid_argument("invalid resident DSpark proposal binding");
        context_.enqueue(context, target_.backend_, failure_.data(), stream_);
        enqueue_block_rows(0U, 0U, input);
        enqueue_proposals(count, 0U, false, {}, input, sampler, storage.batch, storage.tokens.data(), storage.probabilities.data());
        if (sampler) transform(1U, spec::PublishCompactDraft{input, failure_.data(), storage.batch, count});
        return {picks_.data(), failure_.data(), storage.batch};
    }

    void draft_slots(std::span<const serve::CohortProposal> lanes,
                     std::vector<RoundOffer>& proposals, bool confidence) {
        round_jobs_.clear();
        const auto context_rows = target_.cohort_draft_tap_rows();
        for (const auto& lane : lanes) {
            const auto count = std::min(lane.room, spec::max_drafts(controller_.policy(), 0U));
            if (count == 0U || lane.output != serve::CohortOutput::greedy || lane.pending >= kVocabulary ||
                lane.position > std::min(context_rows, kMaxContext - D::block)) continue;
            const auto position = static_cast<unsigned>(lane.position);
            const auto taps = target_.cohort_committed_taps(lane.lane, position);
            if (taps.empty()) continue;
            auto& context = lane_context(lane.lane, context_rows);
            round_jobs_.push_back({lane.lane, lane.pending, position, count, &context, taps});
            if (proposals.size() <= lane.lane) proposals.resize(std::size_t{lane.lane} + 1U);
        }

        if (round_jobs_.empty()) return;
        try {
            round_replies_.start(round_jobs_.size(), max_drafts);
            spec::for_each_block_batch(std::span<const LaneJob>(round_jobs_), batch_lanes_,
                [&](auto batch, std::size_t first) { draft_lane_pass(batch, first, confidence); });
            round_replies_.read(stream_);
            for (std::size_t i = 0; i < round_jobs_.size(); ++i) {
                const auto& job = round_jobs_[i];
                round_replies_.offer(i, job.count, kOutputVocabulary, confidence, proposals[job.slot]);
            }
        } catch (...) {
            for (const auto& job : round_jobs_) proposals[job.slot] = {};
            failed_ = true;
            try { mini_gpu::synchronize(stream_); } catch (...) {}
            throw;
        }
    }

    [[nodiscard]] unsigned batch_lanes() const noexcept { return batch_lanes_; }

    [[nodiscard]] bool failed() const noexcept { return failed_; }
    [[nodiscard]] std::span<const float> last_confidence() const noexcept { return controller_.last_confidence(); }

    void draft(std::span<const std::uint32_t> prefix, std::uint32_t count, std::vector<std::uint32_t>& out) override {
        if (failed_) throw std::logic_error("invalid resident DSpark session");
        if (controller_.anchor_pos() > kMaxContext - D::block) {
            out.clear();
            return;
        }
        try {
            controller_.draft(prefix, count, out);
        } catch (...) {
            failed_ = true;
            try { mini_gpu::synchronize(stream_); } catch (...) {}
            throw;
        }
    }

    void accept(std::span<const std::uint32_t> emitted) override { controller_.accept(emitted); }
    [[nodiscard]] bool defer_draft() noexcept override { return controller_.defer_draft(); }
    void price_verify(const spec::Arbiter& arbiter, std::uint64_t context, double draft_ms) override {
        controller_.price_verify(arbiter, context, draft_ms);
    }

private:
    // Context is caught up lazily from the target, including lookup-only and
    // serial rounds. This callback runs after the target commits.
    class ForwardBinding final : public spec::BlockForward {
    public:
        explicit ForwardBinding(MiniResidentDSpark& owner) : owner_(owner) {}
        void forward(const spec::BlockRequest& request, std::vector<std::uint32_t>& proposals,
                     std::vector<float>& confidence) override {
            owner_.forward(request, proposals, confidence);
        }
        void accept(std::span<const std::uint32_t>) override {}
    private:
        MiniResidentDSpark& owner_;
    };

    template <class Transform>
    void transform(std::size_t count, Transform operation) {
        mini_gpu::check(core::pointwise::elements(count, operation, stream_), "enqueue DSpark transform");
    }

    void project(const float* input, unsigned width, unsigned rows, const std::uint16_t* weights,
                 unsigned outputs, float* output, bool round = true) {
        const std::array view{core::Bf16RowProjection{weights, outputs, output, round}};
        target_.backend_.dense(input, width, rows, view);
    }

    [[nodiscard]] std::size_t block_rows() const { return std::size_t{batch_lanes_} * D::block; }
    [[nodiscard]] std::size_t proposal_rows() const { return std::size_t{batch_lanes_} * max_drafts; }

    MiniDSparkDeviceContext& lane_context(unsigned slot, unsigned context_rows) {
        const auto sequence = target_.cohort_tap_sequence(slot);
        if (slot == 0U) {
            if (sequence != slot0_sequence_) context_.reset();
            slot0_sequence_ = sequence;
            return context_;
        }
        if (slot_contexts_.size() < slot) slot_contexts_.resize(slot);
        auto& context = slot_contexts_[slot - 1U];
        if (!context.state) context.state = std::make_unique<MiniDSparkDeviceContext>(context_rows, weights_);
        if (context.sequence != sequence) context.state->reset();
        context.sequence = sequence;
        return *context.state;
    }

    void run_layer(unsigned layer, unsigned anchor, std::span<const LaneJob> lanes = {},
                   const std::uint32_t* device_anchor = nullptr) {
        const auto elements = std::size_t{rows} * kHiddenWidth;
        transform(elements, core::pointwise::Add{hidden_.data(), branch_.data(), normalized_.data()});
        transform(elements, core::row_transforms::CopyBf16Round{normalized_.data(), hidden_.data()});
        mini_dspark_device::rms(normalized_.data(), gain, normalized_.data(), rows, kHiddenWidth, stream_);
    }

    void run_layer(unsigned layer, unsigned anchor, std::span<const LaneJob> lanes = {}) {
        const auto blocks = lanes.empty() ? 1U : static_cast<unsigned>(lanes.size());
        const auto rows = blocks * D::block;
        const auto prefix = "layers." + std::to_string(layer) + ".";
        const auto get = [&](std::string_view suffix) { return weights_.get(prefix + std::string(suffix)); };
        const std::array qkv{
            core::Bf16RowProjection{get("self_attn.q_proj.weight"), kQueryWidth, query_.data(), true},
            core::Bf16RowProjection{get("self_attn.k_proj.weight"), kKvWidth, key_.data(), true},
            core::Bf16RowProjection{get("self_attn.v_proj.weight"), kKvWidth, value_.data(), true}};
        target_.backend_.dense(normalized_.data(), kHiddenWidth, rows, qkv);
        const auto window = D::window(layer);
        const auto* q_gain = get("self_attn.q_norm.weight");
        const auto* k_gain = get("self_attn.k_norm.weight");
        // A device anchor (resident capture) binds the single-slot block only.
        const auto* anchor_ptr = lanes.empty() ? device_anchor : nullptr;
        for (unsigned block = 0U; block < blocks; ++block) {
            const auto row = std::size_t{block} * D::block;
            const auto q = row * kQueryWidth, kv = row * kKvWidth;
            const auto position = lanes.empty() ? anchor : lanes[block].position;
            auto& context = lanes.empty() ? context_ : *lanes[block].context;
            mini_dspark_device::norm_rotary(query_.data() + q, q_gain, D::block, kQueryHeads, position, stream_, anchor_ptr);
            mini_dspark_device::norm_rotary(key_.data() + kv, k_gain, D::block, kKvHeads, position, stream_, anchor_ptr);
            mini_dspark_device::attend(window, row_window_ && window != 0U, position, context.cache(layer),
                query_.data() + q, key_.data() + kv, value_.data() + kv, attended_.data() + q, zero_.data(),
                failure_.data(), stream_, anchor_ptr);
        }
        transform(std::size_t{rows} * kQueryWidth, core::row_transforms::Bf16Round{attended_.data()});
        project(attended_.data(), kQueryWidth, rows, get("self_attn.o_proj.weight"), kHiddenWidth, branch_.data());
        residual_norm(get("post_attention_layernorm.weight"), rows);
        const std::array gate_up{
            core::Bf16RowProjection{get("mlp.gate_proj.weight"), D::intermediate, gate_.data(), true},
            core::Bf16RowProjection{get("mlp.up_proj.weight"), D::intermediate, up_.data(), true}};
        target_.backend_.dense(normalized_.data(), kHiddenWidth, rows, gate_up);
        transform(std::size_t{rows} * D::intermediate, ops::glu::Bf16SwiGluProduct{gate_.data(), up_.data()});
        project(gate_.data(), D::intermediate, rows, get("mlp.down_proj.weight"), kHiddenWidth, branch_.data());
        const auto* next = layer + 1U < D::layers
            ? weights_.get("layers." + std::to_string(layer + 1U) + ".input_layernorm.weight") : weights_.get("norm.weight");
        residual_norm(next, rows);
    }

    void fold() {
        using namespace core::markov_device;
        const auto* weight = weights_.get("markov_head.hidden_out.weight");
        const auto* bias = weights_.get("markov_head.hidden_out.bias");
        const auto run = [&](auto head) {
            transform(std::size_t{kOutputVocabulary} * (rank + 1U),
                Fold{head, weight, bias, folded_.data(), bias_.data(), kHiddenWidth, rank});
        };
        if (target_.has_tensor_head()) {
#if defined(__HIPCC__)
            const auto view = target_.tensor_weights_->head->w6_weights();
            if (!view.base) throw std::invalid_argument("DSpark tensor head fold requires Q6P32");
            run(lowprec::hip_backend::w6::ScalarMatrix{view});
#else
            run(target_.tensor_weights_->head->scalar_weights());
#endif
            return;
        }
        if (target_.weights_.compact_head_bound() && !target_.weights_.bf16_bound()) {
            const auto& head = target_.weights_.compact_head();
            const auto stride = static_cast<std::size_t>(head.row_bytes);
            if (head.storage == weight::kSP4TWeightStorage)
                throw std::invalid_argument("Inkling 2 Mini drafter: the head fold has no strix.sp4t reader");
            if (head.storage == weight::kQ4G64WeightStorage)
                run(LowBitMatrix<weight::Q4G64Storage>{head.bytes.data(), stride});
            else if (head.storage == weight::kQ6G64WeightStorage)
                run(LowBitMatrix<weight::Q6G64Storage>{head.bytes.data(), stride});
            else
                run(Q8Matrix{head.bytes.data(), stride});
        } else {
            run(Bf16Matrix{target_.weights_.bf16("unembed.weight").data(), kHiddenWidth});
        }
    }

    void pick(float* scores, std::uint32_t* token) {
#if defined(__HIPCC__)
        const ExecutionBufferAddress logits{{}, reinterpret_cast<std::uintptr_t>(scores), kOutputVocabulary * sizeof(float), 0U};
        const ExecutionBufferAddress scratch{{}, reinterpret_cast<std::uintptr_t>(pick_scratch_.data()),
                                             pick_scratch_.span().size_bytes(), 0U};
        enqueue_hip_greedy_rows_device(std::span(&logits, 1U), kOutputVocabulary, scratch, pick_reply_.data(), stream_);
        transform(1U, core::StoreGreedyReplyToken{pick_reply_.data(), token});
#else
        namespace argmax = strix::cuda::core::head_argmax;
        const auto chunks = head_argmax::default_chunks(kOutputVocabulary);
        mini_gpu::check(argmax::pick_rows({scores, 0U, kOutputVocabulary, 1U, 0U, chunks, pick_scratch_.data()},
            argmax::EmitIndexOrNone{token}, stream_), "select DSpark proposal");
#endif
    }

    void enqueue_proposals(unsigned depth, std::uint32_t anchor, bool confidence,
                           std::span<const LaneJob> lanes = {}, const exec::ResidentDraftVerifyInput* input = nullptr,
                           const TokenSampler* sampler = nullptr, ResidentTokenDraftBatch* batch = nullptr,
                           std::uint32_t* support = nullptr, double* probabilities = nullptr) {
        if ((input || sampler) && !lanes.empty()) throw std::invalid_argument("resident DSpark capture binds one slot");
        using namespace core::markov_device;
        constexpr auto hidden_bytes = kHiddenWidth * sizeof(float);
        const auto blocks = lanes.empty() ? 1U : static_cast<unsigned>(lanes.size());
        for (unsigned lane = 0; lane < blocks; ++lane) {
            const auto* hidden = normalized_.data() + (std::size_t{lane} * D::block + 1U) * kHiddenWidth;
            const auto* markov = lanes.empty() ? context_.markov() : lanes[lane].context->markov();
            for (unsigned j = 0; j < depth; ++j) {
                auto* feature_row = features_.data() + (std::size_t{lane} * depth + j) * context_width;
                mini_gpu::copy(feature_row, hidden + j * kHiddenWidth, hidden_bytes,
                               mini_gpu::device_to_device, stream_);
                mini_gpu::copy(feature_row + kHiddenWidth, markov, hidden_bytes, mini_gpu::device_to_device, stream_);
            }
            if (blocks > 1U)
                mini_gpu::copy(branch_.data() + std::size_t{lane} * depth * kHiddenWidth, hidden,
                               depth * hidden_bytes, mini_gpu::device_to_device, stream_);
        }
        const auto k = blocks * depth;
        project(features_.data(), context_width, k, context_matrix_.data(), affine_outputs, context_affine_.data(), false);
        const auto* head_rows = blocks > 1U ? branch_.data() : normalized_.data() + kHiddenWidth;
        target_.project_head(head_rows, scores_.span(), false, k);
        mini_gpu::clear(recurrent_.data(), std::size_t{blocks} * recurrent_width * sizeof(float), stream_);

        const auto* table = weights_.get("markov_head.markov_w1.weight");
        const auto* affine_bias = weights_.get("markov_head.rnn_proj.bias");
        // Steps within a lane are causal. Each recurrent and folded-head
        // projection takes the same step from all lanes in this pass.
        for (unsigned j = 0; j < depth; ++j) {
            for (unsigned lane = 0; lane < blocks; ++lane) {
                auto* next = picks_.data() + std::size_t{lane} * depth + j;
                const auto token = lanes.empty() ? anchor : lanes[lane].anchor;
                transform(rank, PreviousEmbedding{table, j == 0U ? nullptr : next - 1U, token,
                    kVocabulary, rank, recurrent_.data() + std::size_t{lane} * recurrent_width + rank,
                    input ? &input->anchor : nullptr});
            }
            project(recurrent_.data(), recurrent_width, blocks, recurrent_matrix_.data(),
                    affine_outputs, recurrent_affine_.data(), false);
            for (unsigned lane = 0; lane < blocks; ++lane) {
                const auto row = std::size_t{lane} * depth + j;
                transform(rank, Gate{context_affine_.data() + row * affine_outputs,
                    recurrent_affine_.data() + std::size_t{lane} * affine_outputs, affine_bias,
                    recurrent_.data() + std::size_t{lane} * recurrent_width, latent_.data() + std::size_t{lane} * rank, rank});
            }
            project(latent_.data(), rank, blocks, folded_.data(), kOutputVocabulary, correction_.data(), false);
            for (unsigned lane = 0; lane < blocks; ++lane) {
                const auto row = std::size_t{lane} * depth + j;
                auto* next = picks_.data() + row;
                auto* scores = scores_.data() + row * kOutputVocabulary;
                transform(kOutputVocabulary, ComposeHead{scores, correction_.data() + std::size_t{lane} * kOutputVocabulary,
                                                          bias_.data(), kLogitSoftcap});
                if (sampler)
                    compact_picker_->enqueue(scores, kOutputVocabulary, j, next, input, *sampler, batch,
                                             support, probabilities, failure_.data(), stream_);
                else pick(scores, next);
                if (confidence) {
                    transform(kConfidenceChunks, spec::pick_confidence::PickConfidencePartials{
                        scores, kOutputVocabulary, spec::pick_confidence::kChunk, pick_partials_.data()});
                    transform(1U, spec::pick_confidence::PickConfidence{scores, next, pick_partials_.data(),
                        kOutputVocabulary, kConfidenceChunks, pick_confidence_.data() + row});
                }
            }
        }
    }

    void embed_block(unsigned token, float* output, const exec::ResidentDraftVerifyInput* input = nullptr) {
        const auto embed = target_.weights_.bf16("embed.weight");
        if (input) {
            const spec::dflash::row_ops::EmbedBlock row{embed.data(), 0U, 0U, kHiddenWidth, output};
            transform(kHiddenWidth, spec::dflash::row_ops::AtResidentAnchor{row, input});
        } else {
            transform(kHiddenWidth, core::row_transforms::WidenRepeatedBf16Row{
                embed.data() + std::size_t{token} * kHiddenWidth, output, kHiddenWidth});
        }
        transform(max_drafts * kHiddenWidth, core::row_transforms::WidenRepeatedBf16Row{
            weights_.get("mask_embed"), output + kHiddenWidth, kHiddenWidth});
        mini_dspark_device::rms(output, target_.weights_.bf16("embed_norm.weight").data(), output,
                                1U, kHiddenWidth, stream_);
    }

    void draft_lane_pass(std::span<const LaneJob> lanes, std::size_t first_lane, bool confidence) {
        tap_lanes_.clear();
        for (const auto& lane : lanes) tap_lanes_.push_back({lane.context, lane.taps});
        mini_gpu::clear(failure_.data(), sizeof(unsigned), stream_);
        MiniDSparkDeviceContext::refresh_batch(tap_lanes_, target_.backend_, target_.max_rows_, failure_.data(), stream_);
        for (std::size_t i = 0; i < lanes.size(); ++i)
            embed_block(lanes[i].anchor, hidden_.data() + i * D::block * kHiddenWidth);
        const auto depth = std::ranges::max(lanes, {}, &LaneJob::count).count;
        const auto blocks = static_cast<unsigned>(lanes.size());
        mini_dspark_device::rms(hidden_.data(), weights_.get("layers.0.input_layernorm.weight"), normalized_.data(),
                                blocks * D::block, kHiddenWidth, stream_);
        for (unsigned layer = 0; layer < D::layers; ++layer) run_layer(layer, 0U, lanes);
        enqueue_proposals(depth, 0U, confidence, lanes);

        round_replies_.enqueue(first_lane, blocks, depth, picks_.data(),
                               confidence ? pick_confidence_.data() : nullptr, failure_.data(), stream_);
    }

    void enqueue_block_rows(unsigned token, unsigned anchor, const exec::ResidentDraftVerifyInput* input = nullptr) {
        embed_block(token, hidden_.data(), input);
        mini_dspark_device::rms(hidden_.data(), weights_.get("layers.0.input_layernorm.weight"), normalized_.data(),
                                D::block, kHiddenWidth, stream_);
        for (unsigned layer = 0; layer < D::layers; ++layer) run_layer(layer, anchor, input ? &input->frontier : nullptr);
    }

    void enqueue_block(const spec::BlockRequest& request, bool confidence) {
        const auto taps = target_.committed_taps();
        if (request.anchor_pos == 0U || request.anchor_pos != taps.size() / MiniDSparkTapPlan::width ||
            request.anchor_pos > kMaxContext - D::block || request.ids.size() != D::block || request.prefix != 0U ||
            request.k == 0U || request.k > max_drafts || request.ids.front() >= kVocabulary)
            throw std::invalid_argument("invalid resident DSpark block");
        mini_gpu::clear(failure_.data(), sizeof(unsigned), stream_);
        context_.refresh(taps, target_.backend_, target_.max_rows_, failure_.data(), stream_);
        const auto token = request.ids.front();
        enqueue_block_rows(token, static_cast<unsigned>(request.anchor_pos));
        enqueue_proposals(request.k, token, confidence);
    }

    void forward(const spec::BlockRequest& request, std::vector<std::uint32_t>& proposals,
                 std::vector<float>& confidence) {
        enqueue_block(request, true);
        proposals.resize(request.k);
        confidence.resize(request.k);
        mini_gpu::copy(proposals.data(), picks_.data(), request.k * sizeof(std::uint32_t), mini_gpu::device_to_host, stream_);
        mini_gpu::copy(confidence.data(), pick_confidence_.data(), request.k * sizeof(float), mini_gpu::device_to_host, stream_);
        mini_gpu::copy(&completed_failure_, failure_.data(), sizeof(completed_failure_), mini_gpu::device_to_host, stream_);
        mini_gpu::synchronize(stream_);
        if (completed_failure_ || std::ranges::any_of(proposals, [](unsigned id) { return id >= kOutputVocabulary; }))
            throw std::runtime_error("DSpark rejected non-finite attention or proposal logits");
    }

    MiniResidentDecoder& target_;
    mini_gpu::Stream stream_;
    MiniDSparkDeviceWeights weights_;
    std::unique_ptr<spec::CompactDraftPicker> compact_picker_;
    MiniDSparkDeviceContext context_;
    unsigned batch_lanes_;
    std::vector<LaneJob> round_jobs_;
    std::vector<MiniDSparkDeviceContext::TapLane> tap_lanes_;
    spec::ResidentBlockReplies round_replies_;
    struct SlotContext {
        std::unique_ptr<MiniDSparkDeviceContext> state;
        std::uint64_t sequence = 0U;
    };
    std::vector<SlotContext> slot_contexts_;
    std::uint64_t slot0_sequence_ = 0U;
    // The checkpoint's local layers use a block-anchored context window by default.
    const bool row_window_ = envcfg::flag("STRIX_INK_DSPARK_ROW_WINDOW", false, EnvFlagMatch::exact);
    ForwardBinding forward_binding_;
    spec::ParallelBlockDrafter controller_;
    mini_gpu::Buffer<float> hidden_, normalized_, branch_, query_, attended_, key_, value_, gate_, up_;
    mini_gpu::Buffer<std::uint16_t> zero_;
    mini_gpu::Buffer<unsigned> failure_;
    mini_gpu::Buffer<float> features_, context_affine_, recurrent_affine_, recurrent_, latent_;
    mini_gpu::Buffer<std::uint16_t> context_matrix_, recurrent_matrix_, folded_, bias_;
    mini_gpu::Buffer<float> scores_, correction_;
#if defined(__HIPCC__)
    mini_gpu::Buffer<std::uint8_t> pick_scratch_;
    mini_gpu::Buffer<HipGreedyRowsReply> pick_reply_;
#else
    mini_gpu::Buffer<head_argmax::Pick> pick_scratch_;
#endif
    mini_gpu::Buffer<std::uint32_t> picks_;
    static constexpr unsigned kConfidenceChunks = spec::pick_confidence::chunks(kOutputVocabulary);
    mini_gpu::Buffer<float> pick_partials_{std::size_t{2U} * kConfidenceChunks}, pick_confidence_;
    unsigned completed_failure_{};
    bool failed_{};
};

}  // namespace strix::inkling2
