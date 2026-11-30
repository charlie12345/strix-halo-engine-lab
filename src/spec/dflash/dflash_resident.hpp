#pragma once

// Block-diffusion drafter (the DFlash family), device-resident forward.
// Home: shared (strix::spec::dflash). Same contract as the host reference (include/strix/spec/dflash_drafter.hpp): the
// geometry, block, window, taps, conv and selector are the drafter's config.json (spec::dflash::Config), not code. The
// target supplies its boundary through a small adapter (the Target concept below): its BF16 dense rows, its embedding
// table + embedding norm, its head and its committed tap plane. The composition reuses shared device pieces only: the
// backend's BF16 dense rows, the RMS rows, split-half RoPE, the prepared BF16 attention (bidirectional block + preceding
// window, attn_core::mask::block_row_range), SwiGLU, the KV row store. The pieces this drafter adds are pointwise functors
// (grouped two-tap convolution, the canonical top-k of the target logits, the selector edge scores and its path), so
// one body serves CUDA and HIP.
//
// Numerics: BF16-rounded projections and residual rows (the DSpark device convention); the selector scores in FP32.
// Ties of the top-k keep the lower id (the host reference's order). Exactness of the emitted ids never depends on the
// drafter: verification decides every token.

#include "core/row_transforms.hpp"
#include "spec/dflash/dflash_rows.hpp"
#include "core/weight_slice_loader.hpp"
#include "ops/glu/swiglu_rows.hpp"
#include "ops/rope/split_half_device.hpp"
#include "strix/device/runtime.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/env_flags.hpp"
#include "strix/weight/resident_slices.hpp"
#include "strix/weight/tensor_access.hpp"

#if defined(__HIPCC__)
#include "attn_core/cache_rows.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "core/hip_weight_uploader.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#else
#include "cuda/core/lowprec/row_weight.cuh"
#include "cuda/core/weight_uploader.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/cuda_core/norms.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::spec::dflash {

namespace device_ops {

namespace gpu = strix::device::native;

inline constexpr unsigned kHeadDim = 128U;     // the prepared attention cores' head width
inline constexpr unsigned kGroup = 4U;         // query heads per KV head of the bound geometry (HIP policy)
using namespace row_ops;

inline void check(gpu::Status status, const char* what) { gpu::check(status, what); }

template <class Transform>
void transform(std::size_t count, Transform operation, gpu::Stream stream, const char* what) {
    if (count) check(core::pointwise::elements(count, operation, stream), what);
}

inline void rms(const float* input, const std::uint16_t* gain, float* output, unsigned rows, unsigned width, float eps,
                gpu::Stream stream) {
#if defined(__HIPCC__)
    const auto status = ops::norm::enqueue_rms_bf16_rows({const_cast<float*>(input), gain, output, rows, width, width, width},
        eps, ops::norm::RmsRowsReduction::parallel, stream);
#else
    const cuda_core::GroupedView layout{rows, 1U, width};
    const auto status = cuda_core::rmsnorm_bf16(const_cast<float*>(input), layout, gain, output, layout, eps, stream);
#endif
    check(status, "normalize DFlash rows");
}

struct RotateAtPosition {
    ops::rope::SplitHalfBf16 rotary;
    const std::uint32_t* position;
    __device__ void operator()(std::size_t i) const {
        auto body = rotary;
        body.first_position = *position;
        body(i);
    }
};

inline void norm_rotary(float* rows_data, const std::uint16_t* gain, unsigned rows, unsigned heads, unsigned first,
                        float eps, float theta, gpu::Stream stream, const std::uint32_t* device_first = nullptr) {
    rms(rows_data, gain, rows_data, rows * heads, kHeadDim, eps, stream);
    const auto elements = std::size_t{rows} * heads * (kHeadDim / 2U);
    const ops::rope::SplitHalfBf16 rotary{rows_data, kHeadDim, heads, first, theta};
    if (device_first)
        transform(elements, RotateAtPosition{rotary, device_first}, stream, "rotate resident DFlash heads");
    else
        transform(elements, rotary, stream, "rotate DFlash heads");
}

// One layer's context K/V ring (BF16 prepared rows, slot = position % slots).
struct KvRing {
    KvRing(unsigned capacity, unsigned kv_width)
        : keys(std::size_t{capacity} * kv_width), values(keys.span().size()), slots(capacity), width(kv_width) {}

    void store(const float* k, const float* v, unsigned first, unsigned rows, unsigned heads, unsigned* failure,
               gpu::Stream stream) const {
#if defined(__HIPCC__)
        (void)heads;
        namespace cache = attn_core::cache_rows;
        const attn::cache_rows::Rows layout{width, slots};
        check(cache::store_pair({k, width, nullptr, first, rows, layout, keys.data(), failure},
                                {v, width, nullptr, first, rows, layout, values.data(), failure}, stream),
              "store DFlash KV");
#else
        (void)failure;
        const cuda_core::AttentionDims dims{heads * kGroup, heads, kHeadDim, 1.0F, slots};
        check(cuda_core::kv_store_prepared_bf16(dims, k, v, reinterpret_cast<__nv_bfloat16*>(keys.data()),
                                                reinterpret_cast<__nv_bfloat16*>(values.data()), first, rows, true, stream),
              "store DFlash KV");
#endif
    }

    gpu::Buffer<std::uint16_t> keys, values;
    unsigned slots, width;
};

#if defined(__HIPCC__)
template <bool RowWindow>
struct HipAttentionPolicy
    : attn_core::dense::PreparedBf16Policy<kHeadDim, kGroup, false, false, 1U, 16U, true, false, RowWindow> {
    static constexpr float kScaleLog2 = 0.08838834764831845F * 1.4426950408889634F;
};
#endif

// Block rows always attend every block row. The per-query form bounds the preceding context by each position.
inline void attend(unsigned heads, unsigned kv_heads, unsigned window, bool row_window, unsigned anchor,
                   unsigned rows, const KvRing& ring,
                   const float* q, const float* k, const float* v, float* output, const std::uint16_t* zeros,
                   unsigned* failure, gpu::Stream stream, const std::uint32_t* device_anchor = nullptr) {
#if defined(__HIPCC__)
    (void)heads;
    if (device_anchor) throw std::invalid_argument("resident DFlash block attention is unbound");
    const attn_core::PreparedGqaAttentionRows block{q, k, v, nullptr, nullptr, output, anchor, rows};
    const attn_core::dense::PreparedBf16Cache view{ring.keys.data(), ring.values.data(), zeros, ring.slots, true};
    const auto status = row_window
        ? attn_core::dense::append_prepared_bf16<HipAttentionPolicy<true>, true>(kv_heads, window, 0U, block, view,
                                                                                  failure, stream, {}, 1U)
        : attn_core::dense::append_prepared_bf16<HipAttentionPolicy<false>, true>(kv_heads, window, 0U, block, view,
                                                                                   failure, stream, {}, 1U);
    check(status, "attend DFlash block");
#else
    (void)zeros;
    const cuda_core::AttentionDims dims{heads, kv_heads, kHeadDim, 1.0F / std::sqrt(static_cast<float>(kHeadDim)), ring.slots};
    const cuda_core::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, true, true, row_window};
    check(cuda_core::append_attention_prepared_bf16(dims, policy, q, k, v,
        reinterpret_cast<__nv_bfloat16*>(ring.keys.data()), reinterpret_cast<__nv_bfloat16*>(ring.values.data()),
        anchor, rows, output, stream, cuda_core::FlashPipe::pad2, failure, device_anchor), "attend DFlash block");
#endif
}

template <class Row>
struct AtResidentAnchor {
    Row row;
    const exec::ResidentDraftVerifyInput* input;
    __device__ void operator()(std::size_t i) const {
        auto body = row;
        body.anchor = input->anchor;
        body(i);
    }
};

}  // namespace device_ops

// The drafter's config.json + model.safetensors, resident (BF16, the file's tensors by name).
class ResidentWeights {
public:
    ResidentWeights(const std::filesystem::path& path, device_ops::gpu::Stream stream)
        : ResidentWeights(open_asset(path), stream) {}

private:
    ResidentWeights(Asset asset, device_ops::gpu::Stream stream)
        : config_(std::move(asset.config)), lookup_(std::move(asset.tensors)), plan_(resident_plan(config_, lookup_, 256U)),
          storage_(plan_.bytes()),
          tensors_(weight::ResidentSlices::bind(plan_, storage_.span())) {
#if defined(__HIPCC__)
        core::HipWeightUploader uploader;
#else
        cuda::core::WeightUploader uploader;
#endif
        core::WeightSliceLoader loader(uploader, {});
        loader.load_resident(plan_, storage_.span());
        device_ops::gpu::synchronize(stream);
    }

public:
    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const std::uint16_t* get(const std::string& name) const { return tensors_.bf16(name).data(); }
    [[nodiscard]] const std::uint16_t* layer(unsigned l, const char* rest) const {
        return get("layers." + std::to_string(l) + "." + rest);
    }

private:
    Config config_;
    weight::TensorLookup lookup_;
    weight::ResidentSlicePlan plan_;
    device_ops::gpu::Buffer<std::uint8_t> storage_;
    weight::ResidentSlices tensors_;
};

// Target adapter concept (the only model code):
//   gpu::Stream stream();                             the target's stream (the drafter is ordered after its commit)
//   unsigned max_rows();                              rows of one dense launch
//   void dense(const float* in, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection>);
//   const std::uint16_t* embed_table();               BF16 [vocab][hidden]
//   const std::uint16_t* embed_norm();                BF16 gain of the embedding boundary (nullptr: none)
//   float embed_eps();
//   void head(const float* rows, unsigned count, float* logits);  raw head logits [count][vocab_out()]
//   unsigned vocab_out();
//   std::span<const std::uint16_t> committed_taps();  BF16 [position][tap_width], device
template <class Target>
class Resident final : public ChainDrafter {
    using Projection = core::Bf16RowProjection;
    static constexpr unsigned kChunk = 256U;

public:
    struct ProposalStorage {
        std::span<std::uint32_t> tokens;
        std::span<double> probabilities;
        ResidentTokenDraftBatch* batch = nullptr;
    };

    struct ResidentProposals {
        const std::uint32_t* ids;
        const unsigned* failure;
        const ResidentTokenDraftBatch* batch;
    };

    Resident(Target target, const std::filesystem::path& dir)
        : target_(std::move(target)), stream_(target_.stream()), weights_(dir, stream_), c_(weights_.config()),
          qw_(c_.heads * c_.head_dim), kvw_(c_.kv_heads * c_.head_dim), dw_(2U * c_.conv_taps * c_.conv_groups()),
          top_k_(c_.selector_rank ? c_.selector_top_k : 1U), vocab_out_(target_.vocab_out()),
          forward_binding_(*this), controller_(Drafter::policy(c_), forward_binding_),
          x_(std::size_t{c_.block} * c_.hidden), n_(x_.span().size()), t_(x_.span().size()), branch_(x_.span().size()),
          q_(std::size_t{c_.block} * qw_), att_(q_.span().size()), k_(std::size_t{c_.block} * kvw_), v_(k_.span().size()),
          gate_(std::size_t{c_.block} * c_.intermediate), up_(gate_.span().size()),
          delta_(std::size_t{c_.block} * std::max(dw_, 1U)), zero_(device_ops::kHeadDim), failure_(1U),
          wide_(std::size_t{kChunk} * c_.tap_width()), fused_(std::size_t{kChunk} * c_.hidden),
          ck_(std::size_t{kChunk} * kvw_), cv_(ck_.span().size()),
          logits_(std::size_t{max_drafts()} * vocab_out_),
          top_values_(std::size_t{max_drafts()} * device_ops::kTopChunks * top_k_), top_ids_(top_values_.span().size()),
          mid_values_(top_values_.span().size()), mid_ids_(top_values_.span().size()),
          unary_(std::size_t{max_drafts()} * top_k_), cand_(unary_.span().size()),
          hsel_(std::size_t{max_drafts()} * std::max(c_.selector_rank, 1U)),
          edges_(std::size_t{max_drafts()} * top_k_ * top_k_), picks_(max_drafts()) {
        // The bound geometry of the shared attention cores (head width, GQA group) and of the registers of the top-k.
        if (c_.head_dim != device_ops::kHeadDim || c_.heads != c_.kv_heads * device_ops::kGroup || c_.window == 0U ||
            top_k_ > device_ops::kMaxTopK || c_.embed_scale != 1.0F || (c_.conv_taps && c_.hidden % c_.conv_group))
            throw std::invalid_argument("DFlash device drafter: unsupported geometry in config.json");
        if (c_.selector_rank && vocab_out_ > c_.vocab) throw std::invalid_argument("DFlash: head wider than the codebooks");
        rings_.reserve(c_.layers);
        for (unsigned l = 0; l < c_.layers; ++l) rings_.push_back(std::make_unique<device_ops::KvRing>(c_.window + c_.block, kvw_));
        device_ops::gpu::clear(zero_.data(), zero_.span().size_bytes(), stream_);
        device_ops::gpu::synchronize(stream_);
    }

    [[nodiscard]] const Config& config() const noexcept { return c_; }
    [[nodiscard]] unsigned max_drafts() const noexcept { return c_.block - 1U; }
    [[nodiscard]] unsigned projected_tap_frontier() const noexcept { return projected_; }

#if !defined(__HIPCC__)
    struct RowWeightOffer {
        std::string_view tensor;
        lowprec::Candidate<lowprec::GemmQContract> exact;
        lowprec::Candidate<lowprec::GemmQContract> candidate;
        lowprec::OperandView pack;
        std::span<std::uint16_t> activations;
        std::span<float> partials;
        lowprec::RowWeightPlan plan;
        std::uint64_t image_generation = 0;
        bool fixed_storage = false;
    };

    // The caller pins the packed image, identity strings and both workspaces
    // for the drafter's lifetime. Resolve before capture or tap projection.
    [[nodiscard]] std::string_view bind_row_weight(const RowWeightOffer& offer, lowprec::DeviceCaps caps,
                                                  lowprec::Tier tier) {
        namespace body = cuda::core::lowprec;
        const auto& shape = offer.plan;
        const auto& contract = offer.candidate.contract;
        if (projection_binding_frozen_ || failed_ || !shape || shape.k == 0U ||
            shape != lowprec::row_weight_plan(shape.m, shape.n, shape.k, shape.splits) || offer.image_generation == 0U ||
            (offer.tensor != "fc.weight" && !offer.tensor.starts_with("layers.")) ||
            (!offer.tensor.ends_with("_proj.weight") && offer.tensor != "fc.weight") ||
            contract.a != lowprec::Operand{lowprec::Format::bf16} || contract.b != lowprec::int8_row_weight ||
            contract.output != lowprec::Format::fp32 || lowprec::row_weight_matrix(contract) == lowprec::MatrixClass::none ||
            shape.m > offer.activations.size() / shape.k)
            throw std::invalid_argument("invalid resident DFlash row-weight offer");
        const auto* source = weights_.get(std::string(offer.tensor));
        if (std::ranges::any_of(row_weights_, [&](const auto& bound) {
            return source == bound.source && shape.m == bound.launch.plan.m;
        })) throw std::invalid_argument("duplicate resident DFlash row-weight offer");

        auto candidate = offer.candidate;
        body::RowWeightLaunch launch{};
        candidate.matrix = lowprec::row_weight_matrix(contract);
        candidate.native_body = candidate.native_body &&
            body::prepare_row_weight(contract, shape, false, launch) == cudaSuccess;
        const auto resolved = offer.fixed_storage ? lowprec::resolve_required(caps, tier, offer.exact, candidate) :
            lowprec::resolve(caps, tier, offer.exact, std::span{&candidate, 1U});
        if (!resolved || resolved.identity() == offer.exact.identity) return resolved.identity();
        if (!offer.pack.data || !offer.pack.scales ||
            (resolved.body == lowprec::Body::native && offer.partials.size_bytes() < shape.scratch_bytes))
            throw std::invalid_argument("resident DFlash row-weight storage is incomplete");
        // Fixed-storage fallback uses the same geometry for the dequant body.
        if (!launch.plan) launch.plan = shape;
        row_weights_.push_back({source, resolved, offer.pack, offer.activations, offer.partials, launch,
                                offer.image_generation});
        return resolved.identity();
    }

    // Include this along with the target identity and the arena epoch in the
    // captured program key. No alternate image has the reference identity.
    [[nodiscard]] std::uint64_t row_weight_graph_identity() const noexcept {
        if (row_weights_.empty()) return 0U;
        auto identity = speculation_rng_detail::offset;
        for (const auto& bound : row_weights_) {
            const auto& shape = bound.launch.plan;
            speculation_rng_detail::hash_word(identity, reinterpret_cast<std::uintptr_t>(bound.source));
            speculation_rng_detail::hash_word(identity, bound.image_generation);
            speculation_rng_detail::hash_word(identity, shape.m);
            speculation_rng_detail::hash_word(identity, shape.n);
            speculation_rng_detail::hash_word(identity, shape.k);
            speculation_rng_detail::hash_word(identity, shape.splits);
            for (const auto byte : bound.resolution.identity())
                speculation_rng_detail::hash_word(identity, static_cast<std::uint8_t>(byte));
        }
        return identity == 0U ? 1U : identity;
    }
#endif

    // This submission uses the same forward as the greedy host adapter. The
    // lease owner supplies the device copy of input, and owns storage until
    // the target has published or rolled back. Position-valued attention
    // launches are still keyed to this input's host frontier.
    [[nodiscard]] ResidentProposals enqueue_resident(const exec::ResidentDraftVerifyInput& input,
        const exec::ResidentDraftVerifyInput* device_input, unsigned count, const TokenSampler* sampler = nullptr,
        ProposalStorage storage = {}) {
        if (!device_input || (sampler && input.rng_key != speculation_rng_detail::identity_key(sampler->rng_identity())))
            throw std::invalid_argument("invalid resident DFlash request identity");
        validate_proposal_storage(count, sampler, storage);
        prepare_resident_context(input, count);
        forward_block(input.anchor, input.frontier, count);
        return select_resident_path(device_input, count, sampler, storage);
    }

    // Eager refresh enqueues only the committed tap delta. Keep the same
    // stream through replay so the draft block sees those projected rows.
    void prepare_resident_context(const exec::ResidentDraftVerifyInput& input, unsigned count) {
        if (failed_ || count == 0U || count > max_drafts() || count >= exec::kResidentDraftVerifyRows ||
            count >= exec::resident_draft_verify_room(input) || input.anchor >= c_.vocab ||
            c_.block > input.context - input.frontier || input.tap_frontier != projected_)
            throw std::invalid_argument("invalid resident DFlash proposal window");
        prepare_context(input.frontier);
    }

#if !defined(__HIPCC__)
    // The slot owner prepares context before each replay and guarantees that
    // its device input is the validated request. Enable only on a backend with
    // the device-position block store and flash bound as one append.
    [[nodiscard]] ResidentProposals enqueue_captured_proposal(const exec::ResidentDraftVerifyInput* device_input,
        unsigned count, bool has_resident_block_append, const TokenSampler* sampler = nullptr,
        ProposalStorage storage = {}) {
        if (!device_input || !has_resident_block_append)
            throw std::invalid_argument("resident DFlash block append is unbound");
        validate_proposal_storage(count, sampler, storage);
        forward_block(0U, 0U, count, device_input);
        return select_resident_path(device_input, count, sampler, storage);
    }
#endif

private:
    void validate_proposal_storage(unsigned count, const TokenSampler* sampler, const ProposalStorage& storage) const {
        if (count == 0U || count > max_drafts() || count >= exec::kResidentDraftVerifyRows ||
            (!sampler && storage.batch))
            throw std::invalid_argument("invalid resident DFlash proposal storage");
        if (!sampler) return;
        const auto entries = std::size_t{count} * top_k_;
        if (!storage.batch || storage.tokens.size() < entries || storage.probabilities.size() < entries ||
            sampler->keyed() || sampler->policy().temperature <= 0.0F ||
            sampler->options().force_reject_row != TokenSamplerOptions::forced_rejection_off)
            throw std::invalid_argument("invalid resident DFlash sampling binding");
    }

    [[nodiscard]] ResidentProposals select_resident_path(const exec::ResidentDraftVerifyInput* device_input,
        unsigned count, const TokenSampler* sampler, ProposalStorage storage) {
        if (sampler) {
            device_ops::transform(1U, device_ops::SamplePath{edges_.data(), cand_.data(), count, top_k_, vocab_out_,
                sampler->policy().temperature, sampler->coupled(),
                sampler->coupled() && sampler->policy().temperature < sampler->options().argmax_draft_below,
                device_input, picks_.data(), storage.tokens.data(), storage.probabilities.data(), storage.batch,
                failure_.data()}, stream_, "sample DFlash selector path");
        } else {
            enqueue_greedy_path(count);
        }
        return {picks_.data(), failure_.data(), storage.batch};
    }

public:
    void start(std::uint32_t anchor, std::uint32_t position) {
        if (target_.committed_taps().size() != std::size_t{position} * c_.tap_width())
            throw std::logic_error("invalid resident DFlash start frontier");
        controller_.start(anchor, position);
    }
    // A served slot reused by a new sequence: the next forward re-projects its context from the new taps.
    void restart_sequence() noexcept { projected_ = 0U; }
    [[nodiscard]] bool failed() const noexcept { return failed_; }

    void draft(std::span<const std::uint32_t> prefix, std::uint32_t count, std::vector<std::uint32_t>& out) override {
        if (failed_) throw std::logic_error("invalid resident DFlash session");
        try {
            controller_.draft(prefix, count, out);
        } catch (...) {
            failed_ = true;
            try { device_ops::gpu::synchronize(stream_); } catch (...) {}
            throw;
        }
    }
    void accept(std::span<const std::uint32_t> emitted) override { controller_.accept(emitted); }
    void price_verify(const Arbiter& arbiter, std::uint64_t context, double draft_ms) override {
        controller_.price_verify(arbiter, context, draft_ms);
    }

private:
    class ForwardBinding final : public BlockForward {
    public:
        explicit ForwardBinding(Resident& owner) : owner_(owner) {}
        void forward(const BlockRequest& request, std::vector<std::uint32_t>& proposals, std::vector<float>& confidence) override {
            owner_.forward(request, proposals, confidence);
        }
        void accept(std::span<const std::uint32_t>) override {}
    private:
        Resident& owner_;
    };

    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections) {
#if !defined(__HIPCC__)
        if (!row_weights_.empty()) {
            while (!projections.empty()) {
                const auto first = std::ranges::find_if(projections, [&](const Projection& projection) {
                    return find_row_weight(projection, rows, width) != row_weights_.end();
                });
                const auto count = static_cast<std::size_t>(first - projections.begin());
                if (count != 0U) target_.dense(input, width, rows, projections.first(count));
                projections = projections.subspan(count);
                if (projections.empty()) return;
                const auto& projection = projections.front();
                const auto& bound = *find_row_weight(projection, rows, width);
                device_ops::transform(std::size_t{rows} * width, core::row_transforms::StoreBf16Slice{
                    input, bound.activations.data(), width, width}, stream_, "form DFlash BF16 operand");
                const lowprec::GemmQArgs args{{.data = bound.activations.data()}, bound.pack,
                    {.data = projection.output}, rows, projection.outputs, width};
                device_ops::check(cuda::core::lowprec::gemm_q_enqueue(bound.resolution, args, stream_, bound.launch,
                    bound.partials), "run DFlash row-weight projection");
                if (projection.round_bf16)
                    device_ops::transform(std::size_t{rows} * projection.outputs,
                        core::row_transforms::Bf16Round{projection.output}, stream_, "round DFlash projection");
                projections = projections.subspan(1U);
            }
            return;
        }
#endif
        target_.dense(input, width, rows, projections);
    }

#if !defined(__HIPCC__)
    struct BoundRowWeight {
        const std::uint16_t* source;
        lowprec::Resolution<lowprec::GemmQContract> resolution;
        lowprec::OperandView pack;
        std::span<std::uint16_t> activations;
        std::span<float> partials;
        cuda::core::lowprec::RowWeightLaunch launch;
        std::uint64_t image_generation;
    };

    [[nodiscard]] auto find_row_weight(const Projection& projection, unsigned rows, unsigned width) const {
        return std::ranges::find_if(row_weights_, [&](const BoundRowWeight& bound) {
            const auto& shape = bound.launch.plan;
            return bound.source == projection.weights && shape.m == rows && shape.n == projection.outputs &&
                   shape.k == width;
        });
    }
#endif

    // Context rows [projected_, end): c = hidden_norm(fc taps); per layer K = rope(k_norm(W_k c)), V = W_v c. Only the
    // last `window` positions are read by the next block.
    void refresh(std::span<const std::uint16_t> taps) {
        const auto tw = c_.tap_width();
        const auto count = taps.size() / tw;
        if (taps.size() % tw != 0U || count < projected_) throw std::invalid_argument("invalid committed DFlash context");
        const auto end = static_cast<unsigned>(count);
        auto first = std::max(projected_, end - std::min(end, c_.window));
        const auto max_rows = std::max(1U, std::min(kChunk, target_.max_rows()));
        while (first < end) {
            const auto rows = std::min(max_rows, end - first);
            device_ops::transform(std::size_t{rows} * tw, core::row_transforms::WidenRepeatedBf16Row{
                taps.data() + std::size_t{first} * tw, wide_.data(), rows * tw}, stream_, "widen DFlash taps");
            const std::array fc{Projection{weights_.get("fc.weight"), c_.hidden, fused_.data(), true}};
            dense(wide_.data(), tw, rows, fc);
            device_ops::rms(fused_.data(), weights_.get("hidden_norm.weight"), fused_.data(), rows, c_.hidden, c_.eps, stream_);
            for (unsigned l = 0; l < c_.layers; ++l) {
                const std::array kv{Projection{weights_.layer(l, "self_attn.k_proj.weight"), kvw_, ck_.data(), true},
                                    Projection{weights_.layer(l, "self_attn.v_proj.weight"), kvw_, cv_.data(), true}};
                dense(fused_.data(), c_.hidden, rows, kv);
                device_ops::norm_rotary(ck_.data(), weights_.layer(l, "self_attn.k_norm.weight"), rows, c_.kv_heads, first,
                                        c_.eps, c_.rope_theta, stream_);
                rings_[l]->store(ck_.data(), cv_.data(), first, rows, c_.kv_heads, failure_.data(), stream_);
            }
            first += rows;
        }
        projected_ = end;
    }

    // Side 0 filters `rows` in place after computing the coefficients from it; side 1 filters the sub-block output.
    void conv(unsigned l, const char* which, unsigned side, float* rows) {
        const std::string prefix = std::string(which);
        if (side == 0U) {
            const std::array kp{Projection{weights_.layer(l, (prefix + "kernel_projection.weight").c_str()), dw_, delta_.data(), false}};
            dense(rows, c_.hidden, c_.block, kp);
        }
        device_ops::transform(std::size_t{c_.block} * c_.hidden, device_ops::GroupedConv{rows,
            weights_.layer(l, (prefix + "base_kernel").c_str()), delta_.data(), t_.data(), c_.hidden, c_.conv_taps,
            c_.conv_group, side}, stream_, "DFlash grouped convolution");
        device_ops::gpu::copy(rows, t_.data(), t_.span().size_bytes(), device_ops::gpu::device_to_device, stream_);
    }

    void run_layer(unsigned l, unsigned anchor, const std::uint32_t* device_anchor) {
        const auto R = c_.block;
        device_ops::rms(x_.data(), weights_.layer(l, "input_layernorm.weight"), n_.data(), R, c_.hidden, c_.eps, stream_);
        if (c_.conv_taps) conv(l, "attention_conv.", 0U, n_.data());
        const std::array qkv{Projection{weights_.layer(l, "self_attn.q_proj.weight"), qw_, q_.data(), true},
                             Projection{weights_.layer(l, "self_attn.k_proj.weight"), kvw_, k_.data(), true},
                             Projection{weights_.layer(l, "self_attn.v_proj.weight"), kvw_, v_.data(), true}};
        dense(n_.data(), c_.hidden, R, qkv);
        device_ops::norm_rotary(q_.data(), weights_.layer(l, "self_attn.q_norm.weight"), R, c_.heads, anchor, c_.eps,
                                c_.rope_theta, stream_, device_anchor);
        device_ops::norm_rotary(k_.data(), weights_.layer(l, "self_attn.k_norm.weight"), R, c_.kv_heads, anchor, c_.eps,
                                c_.rope_theta, stream_, device_anchor);
        device_ops::attend(c_.heads, c_.kv_heads, row_window_ ? c_.window : c_.window - 1U, row_window_,
                           anchor, R, *rings_[l], q_.data(), k_.data(), v_.data(),
                           att_.data(), zero_.data(), failure_.data(), stream_, device_anchor);
        device_ops::transform(att_.span().size(), core::row_transforms::Bf16Round{att_.data()}, stream_, "round DFlash attention");
        const std::array o{Projection{weights_.layer(l, "self_attn.o_proj.weight"), c_.hidden, branch_.data(), true}};
        dense(att_.data(), qw_, R, o);
        if (c_.conv_taps) conv(l, "attention_conv.", 1U, branch_.data());
        device_ops::transform(x_.span().size(), device_ops::AddRound{x_.data(), branch_.data()}, stream_, "DFlash residual");
        device_ops::rms(x_.data(), weights_.layer(l, "post_attention_layernorm.weight"), n_.data(), R, c_.hidden, c_.eps, stream_);
        if (c_.conv_taps) conv(l, "mlp_conv.", 0U, n_.data());
        const std::array gate_up{Projection{weights_.layer(l, "mlp.gate_proj.weight"), c_.intermediate, gate_.data(), true},
                                 Projection{weights_.layer(l, "mlp.up_proj.weight"), c_.intermediate, up_.data(), true}};
        dense(n_.data(), c_.hidden, R, gate_up);
        device_ops::transform(gate_.span().size(), ops::glu::Bf16SwiGluProduct{gate_.data(), up_.data()}, stream_, "DFlash SwiGLU");
        const std::array down{Projection{weights_.layer(l, "mlp.down_proj.weight"), c_.hidden, branch_.data(), true}};
        dense(gate_.data(), c_.intermediate, R, down);
        if (c_.conv_taps) conv(l, "mlp_conv.", 1U, branch_.data());
        device_ops::transform(x_.span().size(), device_ops::AddRound{x_.data(), branch_.data()}, stream_, "DFlash residual");
    }

    // Top-k of each proposal row's target logits (canonical order) -> cand_ / unary_.
    void top_k(unsigned k) {
        using namespace device_ops;
        const auto K = top_k_;
        transform(std::size_t{k} * kTopChunks, TopChunks{logits_.data(), vocab_out_, K, top_values_.data(), top_ids_.data(),
                  failure_.data()}, stream_, "DFlash top-k chunks");
        // 1024 lists -> 64 -> 4 -> 1 per row.
        transform(std::size_t{k} * 64U, MergeTop{top_values_.data(), top_ids_.data(), kTopChunks, 16U, K, mid_values_.data(),
                  mid_ids_.data()}, stream_, "DFlash top-k merge");
        transform(std::size_t{k} * 4U, MergeTop{mid_values_.data(), mid_ids_.data(), 64U, 16U, K, top_values_.data(),
                  top_ids_.data()}, stream_, "DFlash top-k merge");
        transform(k, MergeTop{top_values_.data(), top_ids_.data(), 4U, 4U, K, unary_.data(), cand_.data()}, stream_,
                  "DFlash top-k merge");
    }

    void prepare_context(std::uint64_t position) {
        const auto taps = target_.committed_taps();
        if (position == 0U || position > UINT32_MAX || position != taps.size() / c_.tap_width())
            throw std::invalid_argument("invalid resident DFlash tap frontier");
#if !defined(__HIPCC__)
        projection_binding_frozen_ = true;
#endif
        device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
        refresh(taps);
    }

    void forward_block(std::uint32_t token, std::uint32_t anchor, unsigned k,
                       const exec::ResidentDraftVerifyInput* device_input = nullptr) {
        const auto R = c_.block;
        const auto elements = std::size_t{R} * c_.hidden;
        const device_ops::EmbedBlock embedding{target_.embed_table(), token, c_.mask_token, c_.hidden, x_.data()};
        if (device_input)
            device_ops::transform(elements, device_ops::AtResidentAnchor{embedding, device_input}, stream_, "DFlash block embedding");
        else
            device_ops::transform(elements, embedding, stream_, "DFlash block embedding");
        if (const auto* gain = target_.embed_norm())
            device_ops::rms(x_.data(), gain, x_.data(), R, c_.hidden, target_.embed_eps(), stream_);
        for (unsigned l = 0; l < c_.layers; ++l) run_layer(l, anchor, device_input ? &device_input->frontier : nullptr);
        device_ops::rms(x_.data(), weights_.get("norm.weight"), n_.data(), R, c_.hidden, c_.eps, stream_);
        // Proposal j reads block row j + 1.
        const float* rows = n_.data() + c_.hidden;
        target_.head(rows, k, logits_.data());
        top_k(k);
        if (c_.selector_rank) {
            const std::array h{Projection{weights_.get("candidate_selector.hidden_projection.weight"), c_.selector_rank,
                                          hsel_.data(), false}};
            dense(rows, c_.hidden, k, h);
            const auto count = std::size_t{k} * top_k_ * top_k_;
            const device_ops::EdgeScores score{unary_.data(), cand_.data(),
                hsel_.data(), weights_.get("candidate_selector.predecessor_codebook"),
                weights_.get("candidate_selector.successor_codebook"), token, c_.vocab, top_k_,
                c_.selector_rank, c_.softcap, !c_.softcap_after_correction, edges_.data()};
            if (device_input)
                device_ops::transform(count, device_ops::AtResidentAnchor{score, device_input}, stream_, "DFlash selector scores");
            else
                device_ops::transform(count, score, stream_, "DFlash selector scores");
        } else {
            device_ops::gpu::copy(edges_.data(), unary_.data(), std::size_t{k} * sizeof(float), device_ops::gpu::device_to_device,
                                  stream_);
        }
    }

    void enqueue_greedy_path(unsigned count) {
        device_ops::transform(1U, device_ops::GreedyPath{edges_.data(), cand_.data(), count, top_k_, picks_.data(), confidence_.data()}, stream_,
                              "DFlash selector path");
    }

    void forward(const BlockRequest& request, std::vector<std::uint32_t>& proposals, std::vector<float>& confidence) {
        if (request.ids.size() != c_.block || request.ids.empty() || request.prefix != 0U ||
            request.ids.front() >= c_.vocab || request.k == 0U || request.k > max_drafts())
            throw std::invalid_argument("invalid resident DFlash block");
        const auto k = request.k;
        prepare_context(request.anchor_pos);
        forward_block(request.ids.front(), static_cast<unsigned>(request.anchor_pos), k);
        enqueue_greedy_path(k);
        proposals.resize(k);
        confidence.resize(k);  // the selector's softmax of each pick over its K options (the shared row prior's input)
        device_ops::gpu::copy(proposals.data(), picks_.data(), std::size_t{k} * sizeof(std::uint32_t),
                              device_ops::gpu::device_to_host, stream_);
        device_ops::gpu::copy(confidence.data(), confidence_.data(), std::size_t{k} * sizeof(float),
                              device_ops::gpu::device_to_host, stream_);
        device_ops::gpu::copy(&completed_failure_, failure_.data(), sizeof(completed_failure_), device_ops::gpu::device_to_host,
                              stream_);
        device_ops::gpu::synchronize(stream_);
        if (completed_failure_ || std::ranges::any_of(proposals, [&](std::uint32_t id) { return id >= vocab_out_; }))
            throw std::runtime_error("DFlash rejected non-finite attention or proposal logits");
    }

    Target target_;
    device_ops::gpu::Stream stream_;
    ResidentWeights weights_;
    const Config& c_;
    unsigned qw_, kvw_, dw_, top_k_, vocab_out_;
    ForwardBinding forward_binding_;
    ParallelBlockDrafter controller_;
#if !defined(__HIPCC__)
    std::vector<BoundRowWeight> row_weights_;
    bool projection_binding_frozen_ = false;
#endif
    std::vector<std::unique_ptr<device_ops::KvRing>> rings_;
    device_ops::gpu::Buffer<float> x_, n_, t_, branch_, q_, att_, k_, v_, gate_, up_, delta_;
    device_ops::gpu::Buffer<std::uint16_t> zero_;
    device_ops::gpu::Buffer<unsigned> failure_;
    device_ops::gpu::Buffer<float> wide_, fused_, ck_, cv_, logits_, top_values_;
    device_ops::gpu::Buffer<std::uint32_t> top_ids_;
    device_ops::gpu::Buffer<float> mid_values_;
    device_ops::gpu::Buffer<std::uint32_t> mid_ids_;
    device_ops::gpu::Buffer<float> unary_;
    device_ops::gpu::Buffer<std::uint32_t> cand_;
    device_ops::gpu::Buffer<float> hsel_, edges_;
    device_ops::gpu::Buffer<std::uint32_t> picks_;
    device_ops::gpu::Buffer<float> confidence_{std::size_t{max_drafts()}};
    unsigned projected_ = 0U;
    // Window 1 leaves no preceding context. A zero fixed window would read the entire prefix.
    const bool row_window_ = c_.window == 1U || envcfg::flag("STRIX_DFLASH_ROW_WINDOW", false, EnvFlagMatch::exact);
    unsigned completed_failure_ = 0U;
    bool failed_ = false;
};

}  // namespace strix::spec::dflash
