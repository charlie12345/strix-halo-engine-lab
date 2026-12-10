#pragma once
// Resident target adapter for a model whose drafter taps are one H-wide row per tapped layer of a multi-stream
// residual (spec::TargetTapPoint: stream 0 of the post-mix rows, their mean over the streams, or the collapsed input
// row of the next layer's first block; PostMixFacts::point, stream 0 unless the binding declares another) and whose
// embedding and head are GGML Q8_0 matrices already resident on the device. The adapter lends those bytes: no BF16 copy of either table is made (the embedding rows and the full
// head read the Q8_0 blocks in place, row_ops::Q8EmbedBlock / Q8HeadRows).
//
// The state object owns what the drafter reads and the target does not keep: the committed tap plane
// (BF16 [position][taps * hidden], flat) and its failure word. A target writes it per computed row and commits it by
// its frontier (the bookkeeping is spec::dflash::PostMixTapLedger, strix/spec/dflash/post_mix_ledger.hpp):
//   capture(layer, rows, element_bytes, position, stream)   the tap row of the layer (the declared point), for every
//                                                            tapped layer;
//                                                            rows ahead of the frontier (a verify window, a prompt
//                                                            block) are stored and wait for their commit
//   commit(position) / commit_through(end)                   the target committed the position / every position below
//                                                            `end`; positions after `end` are dropped
// A position that is committed without all of its taps or a value that does not store finite closes the plane until
// the next sequence (closed() names the reason) and no draft is read from it: a draft is never produced from taps
// that are not the committed ones.
//
// Model facts (hidden, streams, layer count, vocabulary, the two tables, the plane capacity, the shortlist policy)
// come from the binding; nothing of one model is compiled in. HIP only.
// Home: shared (src/spec/dflash).
#include "spec/dflash/dflash_resident.hpp"
#include "serve/resident_dense_rows.hpp"
#include "strix/spec/dflash/packed_projector.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::spec::dflash {

struct PostMixFacts {
    std::uint32_t hidden = 0U, streams = 0U, target_layers = 0U, vocab = 0U;
    std::vector<std::uint32_t> tap_layers;     // the drafter's capture layers, in plane order
    // Which H-wide row of a tapped layer the plane stores (strix/spec/target_tap.hpp).
    TargetTapPoint point = TargetTapPoint::post_mix_stream0;
    std::uint32_t max_positions = 0U;          // capacity of the flat tap plane
    unsigned dense_rows = 16U;                 // rows of one dense launch (the tight-row height)
    // Shortlist head policy of the model (STRIX_DFLASH_SHORTLIST_HEAD). Unset: the lever is refused by name.
    shortlist::Geometry shortlist{};
    shortlist::PressureConfig pressure{};
    // Optional images of the drafter's projection matrices, owned by the binding (nullptr: the BF16 weights).
    PackedProjector* projector = nullptr;
};

class PostMixState {
    using Stream = device_ops::gpu::Stream;

public:
    PostMixState(PostMixFacts facts, Stream stream)
        : facts_(std::move(facts)),
          contract_(TargetTapContract::at(facts_.point, facts_.hidden, facts_.streams, facts_.tap_layers)),
          stream_(stream), plane_(plane_elements(facts_, contract_)), failure_(1U),
          ledger_(contract_.tap_count(), facts_.max_positions) {
        if (facts_.tap_layers.size() > 32U) throw std::invalid_argument("post-mix taps: more than 32 tapped layers");
        // block_input reads the layer after the tapped one: that layer must exist.
        if (facts_.point == TargetTapPoint::block_input)
            for (const auto layer : facts_.tap_layers)
                if (layer + 1U >= facts_.target_layers)
                    throw std::invalid_argument("post-mix taps: block_input taps a layer with no next layer");
        device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
    }

    [[nodiscard]] const PostMixFacts& facts() const noexcept { return facts_; }
    [[nodiscard]] const TargetTapContract& contract() const noexcept { return contract_; }
    [[nodiscard]] Stream stream() const noexcept { return stream_; }
    [[nodiscard]] bool taps(std::uint32_t layer) const noexcept { return contract_.tap_index(layer).has_value(); }
    [[nodiscard]] std::uint64_t committed() const noexcept { return ledger_.committed(); }
    [[nodiscard]] const std::string& closed() const noexcept { return ledger_.closed(); }

    // The tap row of `layer` at `position` from one source row, enqueued on `producer` (the stream that wrote the
    // row). The source is the layer's post-mix row [streams][hidden] for the post-mix points and the next layer's
    // block input row [hidden] for block_input. element_bytes: 2 = BF16 rows (bit copy; the mean widens, sums and
    // encodes), 4 = FP32 rows (RNE).
    void capture(std::uint32_t layer, const void* mixed, unsigned element_bytes, std::uint64_t position, Stream producer) {
        const auto index = contract_.tap_index(layer);
        if (!index) throw std::invalid_argument("post-mix taps: the layer is not tapped");
        if (element_bytes != sizeof(std::uint16_t) && element_bytes != sizeof(float))
            throw std::invalid_argument("post-mix taps: rows are neither BF16 nor FP32");
        const auto verdict = ledger_.capture(*index, position);
        if (verdict == PostMixTapLedger::Capture::ignore) return;
        // A new sequence: a failure of the previous one does not close this one. The clear precedes the copy on the
        // producer stream.
        if (verdict == PostMixTapLedger::Capture::restart) device_ops::gpu::clear(failure_.data(), sizeof(unsigned), producer);
        const bool mean = contract_.point == TargetTapPoint::post_mix_stream_mean;
        if (element_bytes == sizeof(std::uint16_t)) {
            const auto* rows = static_cast<const std::uint16_t*>(mixed);
            if (mean) launch(tap_mean(layer, rows, position), producer);
            else launch(tap_copy(layer, rows, position), producer);
        } else {
            const auto* rows = static_cast<const float*>(mixed);
            if (mean) launch(tap_mean(layer, rows, position), producer);
            else launch(tap_copy(layer, rows, position), producer);
        }
    }

    // `position` is committed by the target: every tapped layer must have been captured for it.
    void commit(std::uint64_t position) { (void)ledger_.commit(position); }
    // Every position below `end` is committed; positions after it are dropped. False: the plane is closed.
    bool commit_through(std::uint64_t end) { return ledger_.commit_through(end); }

    // Reads the failure word (a synchronizing read on the drafter's stream): a tap that did not store finite closes
    // the plane.
    [[nodiscard]] bool healthy() {
        if (!ledger_.closed().empty()) return false;
        unsigned failure = 0U;
        device_ops::gpu::copy(&failure, failure_.data(), sizeof(failure), device_ops::gpu::device_to_host, stream_);
        device_ops::gpu::synchronize(stream_);
        if (failure != 0U) ledger_.close("a tap value does not store finite");
        return ledger_.closed().empty();
    }

    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const {
        return {plane_.data(), static_cast<std::size_t>(ledger_.committed()) * contract_.tap_width()};
    }

    // The target's own tables, lent in place.
    void bind_tables(row_ops::Q8Rows embed, row_ops::Q8Rows head) {
        if (!embed.valid() || !head.valid() || embed.width != facts_.hidden || head.width != facts_.hidden ||
            embed.rows < facts_.vocab || head.rows != facts_.vocab)
            throw std::invalid_argument("post-mix target: the Q8_0 embedding or head is not [vocab][hidden]");
        embed_ = embed;
        head_ = head;
    }
    [[nodiscard]] bool tables_bound() const noexcept { return embed_.valid() && head_.valid(); }
    [[nodiscard]] row_ops::Q8Rows embed() const noexcept { return embed_; }
    [[nodiscard]] row_ops::Q8Rows head() const noexcept { return head_; }

    // BF16 image of the head for the shortlist kernel, built on first use (the lever is off by default; this is the
    // one BF16 table the binding ever holds, and only while the lever asks for it).
    [[nodiscard]] const std::uint16_t* shortlist_head_table() {
        if (!facts_.shortlist.valid() || !head_.valid()) return nullptr;
        if (!head_bf16_) {
            const auto elements = std::size_t{head_.rows} * head_.width;
            head_bf16_ = std::make_unique<device_ops::gpu::Buffer<std::uint16_t>>(elements);
            device_ops::transform(elements, row_ops::Q8RowsToBf16{head_, head_bf16_->data()}, stream_,
                                  "post-mix target shortlist head image");
        }
        return head_bf16_->data();
    }

    [[nodiscard]] serve::DeviceSideStream& side_stream() noexcept { return side_; }

private:
    [[nodiscard]] static std::size_t plane_elements(const PostMixFacts& facts, const TargetTapContract& contract) {
        contract.validate(facts.target_layers);
        if (facts.vocab == 0U || facts.max_positions == 0U || facts.dense_rows == 0U)
            throw std::invalid_argument("post-mix target: unset vocabulary, plane capacity or dense rows");
        return std::size_t{facts.max_positions} * contract.tap_width();
    }
    template <class Source>
    [[nodiscard]] target_tap::PostMixStream0Launch<Source> tap_copy(std::uint32_t layer, const Source* mixed,
                                                                    std::uint64_t position) {
        return target_tap::copy_post_mix_stream0(contract_, facts_.target_layers, layer, mixed, 1U, plane_.data(),
                                                 position, 0U, failure_.data());
    }
    template <class Source>
    [[nodiscard]] target_tap::PostMixStreamMeanLaunch<Source> tap_mean(std::uint32_t layer, const Source* mixed,
                                                                       std::uint64_t position) {
        return target_tap::copy_post_mix_stream_mean(contract_, facts_.target_layers, layer, mixed, 1U, plane_.data(),
                                                     position, 0U, failure_.data());
    }
    template <class Launch>
    void launch(const Launch& copy, Stream producer) {
        device_ops::transform(copy.elements, copy.copy, producer, "post-mix target tap");
    }
    PostMixFacts facts_;
    TargetTapContract contract_;
    Stream stream_;
    device_ops::gpu::Buffer<std::uint16_t> plane_;
    device_ops::gpu::Buffer<unsigned> failure_;
    std::unique_ptr<device_ops::gpu::Buffer<std::uint16_t>> head_bf16_;
    row_ops::Q8Rows embed_{}, head_{};
    serve::DeviceSideStream side_;
    PostMixTapLedger ledger_;
};

// The handle the resident drafter owns (the Target adapter concept of dflash_resident.hpp).
class PostMixTarget {
public:
    explicit PostMixTarget(std::shared_ptr<PostMixState> state) : state_(std::move(state)) {
        if (!state_ || !state_->tables_bound()) throw std::invalid_argument("post-mix target: the tables are not bound");
    }

    [[nodiscard]] device_ops::gpu::Stream stream() const { return state_->stream(); }
    [[nodiscard]] unsigned max_rows() const { return state_->facts().dense_rows; }
    void dense(const float* input, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection> projections,
               device_ops::gpu::Stream stream) {
        const serve::ResidentDensePolicy policy{};
        for (unsigned first = 0U; first < rows;) {  // tight-row slices; each writes the same row image
            const auto take = std::min(rows - first, max_rows());
            slice_.assign(projections.begin(), projections.end());
            for (std::size_t i = 0U; i < slice_.size(); ++i)
                slice_[i].output = projections[i].output + std::size_t{first} * projections[i].outputs;
            device_ops::check(serve::enqueue_resident_hip_dense(policy, input + std::size_t{first} * width, width, take,
                                                                slice_, max_outputs(projections), stream),
                              "post-mix target dense rows");
            first += take;
        }
    }
    [[nodiscard]] serve::DeviceSideStream& side_stream() const noexcept { return state_->side_stream(); }
    [[nodiscard]] row_ops::Q8Rows embed_q8() const { return state_->embed(); }
    [[nodiscard]] const std::uint16_t* embed_table() const { return nullptr; }  // unused: embed_q8() is the table
    [[nodiscard]] const std::uint16_t* embed_norm() const { return nullptr; }
    [[nodiscard]] static float embed_eps() { return 0.0F; }
    void head(const float* rows, unsigned count, float* logits) {
        const auto head = state_->head();
        // One pass over the table per launch of up to Q8HeadRows::kRows hidden rows (a block's proposals: one launch).
        row_ops::q8_head_launches(count, [&](unsigned first, unsigned take) {
            device_ops::transform(head.rows, row_ops::Q8HeadRows{head, rows + std::size_t{first} * head.width,
                                                                 logits + std::size_t{first} * head.rows, take},
                                  stream(), "post-mix target Q8_0 head rows");
        });
    }
    [[nodiscard]] unsigned vocab_out() const { return state_->facts().vocab; }
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const { return state_->committed_taps(); }
    [[nodiscard]] TargetTapContract tap_contract() const { return state_->contract(); }

    [[nodiscard]] shortlist::Geometry shortlist_geometry() const {
        auto geometry = state_->facts().shortlist;
        geometry.vocab = vocab_out();
        return geometry;
    }
    [[nodiscard]] shortlist::PressureConfig shortlist_pressure() const { return state_->facts().pressure; }
    [[nodiscard]] const std::uint16_t* shortlist_head_table() const { return state_->shortlist_head_table(); }
    [[nodiscard]] PackedProjector* draft_projector() const noexcept { return state_->facts().projector; }

private:
    [[nodiscard]] static unsigned max_outputs(std::span<const core::Bf16RowProjection> projections) {
        unsigned outputs = 1U;
        for (const auto& projection : projections) outputs = std::max(outputs, projection.outputs);
        return outputs;
    }

    std::shared_ptr<PostMixState> state_;
    std::vector<core::Bf16RowProjection> slice_;
};

}  // namespace strix::spec::dflash
