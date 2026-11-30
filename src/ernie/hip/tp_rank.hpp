#pragma once
// ERNIE 5.5 Flash Preview pair tensor-parallel rank (model adapter): both ranks run all 43 layers on the same rows and
// join their halves through the shared pair gather (strix/pair/gather_fn.hpp, xport/tp_rows_join_hip.hpp), instead of the
// 22 / 21 layer cut where one rank waits while the other runs its layers.
// Share of a rank (the Weights row windows are set before any layer loads, so each node keeps only its halves):
//   HCA attention: q_up heads [32r, 32r + 32), gate_proj / o_group groups [4r, 4r + 4), o_proj outputs [2048r, + 2048);
//   q_down, kv, compressor, caches replicated (AttentionLayer::hca_tp). MLA layers: whole on both ranks.
//   MoE: routed experts kept by id (pair::experts::Residency, equal halves), shared GLU by intermediate rows, shared down
//   and fc2 by output rows (FfnTp); dense FFN: gate / up by intermediate rows, down by output rows.
//   Head: lm_head by vocabulary halves (MultiMax hinges are per logit); each rank's first maximum, then the pick of the
//   two (value, id) pairs (the larger value; rank 0's on a tie = the lower id): the one-rank first maximum.
//   Embedding, residual sites, router, latent norm: replicated.
// EXACT: every joined value is a row of the one-rank launch and every reduction reads the joined rows in the one-rank
// order, so both ranks hold the one-rank streams bit for bit and pick the same ids as the layer-cut pair.
#include "ernie/hip/rank_device.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/expert_residency.hpp"
#include "strix/pair/gather_fn.hpp"
#include "xport/tp_rows_join_hip.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strix::ernie::device {

// The row windows of rank `rank` of two (model data of the split: tensor names and halves).
inline void set_tp_windows(Weights& w, unsigned rank, bool head_split) {
    namespace names = data::weights::checkpoint::tensor_names;
    const auto half = [&](const std::string& name) {
        const auto rows = static_cast<std::size_t>(w.tensor(name).shape.at(0));
        if (rows % 2U != 0U) throw std::runtime_error("ERNIE TP: odd rows in " + name);
        w.set_row_window(name, rank * rows / 2U, rows / 2U);
    };
    if (head_split) half("lm_head.weight");  // the head by vocabulary: ids [rank * V / 2, (rank + 1) * V / 2)
    for (unsigned l = 0; l < kLayers; ++l) {
        const auto p = target_layer_prefix(l);
        if (!layer_is_mla(l)) {
            const auto a = p + "self_attn.";
            for (const char* t : {"linear_q_up_proj.weight", "gate_proj.weight", "linear_o_group_proj", "o_proj.weight"}) half(a + t);
        }
        if (layer_has_moe(l)) {
            const auto m = std::string(p).append(names::moe_prefix);
            for (const char* t : {"shared_experts.w1.weight", "shared_experts.w3.weight", "shared_experts.w2.weight", "fc2_latent_proj.weight"})
                half(m + t);
        } else {
            for (const char* t : {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}) half(p + t);
        }
    }
}

class TpRank {
public:
    static constexpr unsigned kRows = FfnTp::kRows;           // rows per layers() call (prompt pieces, verify windows)
    static constexpr std::size_t kWireFloats = 512U * 1024U;  // per-rank wire slot (largest join: 16 rows of MoE slots)

    // stream: the caller's (the pair gather is bound to it); not owned.
    TpRank(unsigned rank, const std::string& model, unsigned positions, ::strix::pair::GatherFn gather, hipStream_t stream)
        : rank_(rank), stream_(stream), w_(model, CheckpointReadPolicy{}) {
        set_tp_windows(w_, rank, head_split_);  // before any layer loads: this node uploads only its halves
        const auto residency = ::strix::pair::experts::Residency::by_rates(kFfnExperts, std::array{1.0, 1.0});
        wire_ = device_alloc<float>(4U * kWireFloats);  // pair::WireRing: two [2][slot] buffers
        join_ = xport::tp_rows_join::RowsJoin(rank, gather, wire_, kWireFloats);
        ffn_.join = &join_;
        ffn_.first = residency.first(rank);
        ffn_.end = residency.end(rank);
        ffn_.local_ids = device_alloc<std::uint32_t>(std::size_t{kRows} * kFfnTopK);
        ffn_.eo = device_alloc<float>(std::size_t{kRows} * kFfnTopK * kFfnLatent);
        ffn_.act = device_alloc<float>(std::size_t{kRows} * FfnTp::kActMax);
        const std::size_t standin = std::size_t{kFfnLatent} * wd::row_bytes(wd::Format::mxfp4_b32, kFfnExpertWidth);
        ffn_.standin = device_alloc<float>(standin / sizeof(float) + 1U);
        check(hipMemset(ffn_.standin, 0, standin), "stand-in");
        forward_ = std::make_unique<RankForward>(w_, 0U, kLayers, positions, 1U, kRows, &ffn_, &join_);
        head_ = std::make_unique<Head>(w_, kRows, !head_split_);  // replicated head: the screened head
        check(hipDeviceSynchronize(), "load sync");
        host_rows_.resize(std::size_t{kRows} * kFlat);
    }
    TpRank(const TpRank&) = delete;
    TpRank& operator=(const TpRank&) = delete;
    ~TpRank() {
        forward_.reset();
        head_.reset();
        for (void* p : {static_cast<void*>(wire_), static_cast<void*>(ffn_.local_ids), static_cast<void*>(ffn_.eo),
                        static_cast<void*>(ffn_.act), static_cast<void*>(ffn_.standin)})
            (void)hipFree(p);
    }

    [[nodiscard]] unsigned rank() const { return rank_; }
    [[nodiscard]] Weights& weights() { return w_; }
    [[nodiscard]] hipStream_t stream() const { return stream_; }
    [[nodiscard]] std::uint64_t joins() const { return join_.calls(); }
    [[nodiscard]] std::uint32_t kept_first() const { return ffn_.first; }
    [[nodiscard]] std::uint32_t kept_end() const { return ffn_.end; }
    void reset() {
        forward_->reset();
        check(hipDeviceSynchronize(), "reset sync");
    }
    // Rows `ids` at positions [position, position + ids.size()) in pieces of kRows; the greedy id of the last row (the
    // screened head when it proves the pick, else the full head + first maximum: the same id either way).
    std::uint32_t step(std::span<const std::uint32_t> ids, unsigned position) {
        unsigned rows = 0;
        for (std::size_t at = 0; at < ids.size(); at += rows) {
            rows = static_cast<unsigned>(std::min<std::size_t>(kRows, ids.size() - at));
            embed_upload(ids.subspan(at, rows));
            forward_->layers(rows, position + static_cast<unsigned>(at), stream_);
        }
        const float* last = forward_->streams() + std::size_t{rows - 1U} * kFlat;
        if (!head_split_) {  // replicated head: every rank picks the same id (screened head, else full head)
            std::uint32_t id = 0;
            if (head_->tokens(last, 1U, std::span(&id, 1), stream_)) return id;
        }
        check(head_->rows(last, 1U, stream_), "head");
        const unsigned share = head_->vocab();  // this rank's vocabulary half
        logits_.resize(share);
        check(hipMemcpyAsync(logits_.data(), head_->logits(), logits_.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
              "logits download");
        check(hipStreamSynchronize(stream_), "head sync");
        const std::uint32_t local = pair::first_argmax(logits_);  // strix::ernie::pair (pair_session.hpp)
        if (!head_split_) return local;
        // (value, id) of this rank through the same join; ids < 2^24 are exact in FP32
        pick_[0] = logits_[local];
        pick_[1] = static_cast<float>(rank_ * share + local);
        check(hipMemcpyAsync(join_.begin(2U), pick_.data(), 2U * sizeof(float), hipMemcpyHostToDevice, stream_), "pick upload");
        check(hipMemcpyAsync(picks_.data(), join_.swap(stream_), 4U * sizeof(float), hipMemcpyDeviceToHost, stream_), "pick download");
        check(hipStreamSynchronize(stream_), "pick sync");
        return static_cast<std::uint32_t>(picks_[0] >= picks_[2] ? picks_[1] : picks_[3]);  // first maximum
    }

private:
    void embed_upload(std::span<const std::uint32_t> ids) {
        const auto rows = static_cast<unsigned>(ids.size());
        for (unsigned r = 0; r < rows; ++r) {
            const auto row = std::span(host_rows_).subspan(std::size_t{r} * kFlat, kFlat);
            w_.host().read(draft_tensors::embedding, row.first(kHidden), std::size_t{ids[r]} * kHidden);
            for (unsigned st = 1; st < kStreams; ++st)
                std::memcpy(row.data() + std::size_t{st} * kHidden, row.data(), kHidden * sizeof(float));
        }
        check(hipMemcpyAsync(forward_->streams(), host_rows_.data(), std::size_t{rows} * kFlat * sizeof(float),
                             hipMemcpyHostToDevice, stream_), "embed upload");
    }

    unsigned rank_;
    hipStream_t stream_ = nullptr;
    // STRIX_ERNIE_TP_HEAD_SPLIT=0: the head replicated on both ranks (default on: the vocabulary halves)
    bool head_split_ = envcfg::flag("STRIX_ERNIE_TP_HEAD_SPLIT", true);
    Weights w_;
    float* wire_ = nullptr;
    xport::tp_rows_join::RowsJoin join_;
    FfnTp ffn_{};
    std::unique_ptr<RankForward> forward_;
    std::unique_ptr<Head> head_;
    std::vector<float> host_rows_, logits_;
    std::array<float, 2> pick_{};   // this rank's (maximum, id)
    std::array<float, 4> picks_{};  // rank 0's then rank 1's (maximum, id)
};

}  // namespace strix::ernie::device
