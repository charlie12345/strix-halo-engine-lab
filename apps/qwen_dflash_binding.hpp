#pragma once
// --dflash DIR on the Qwen single-request serial route: the shared block drafter (spec::dflash::PostMixDrafter) reads
// stream 0 of the post-mix residual of the drafter's capture layers, taken after each tapped layer's MLP injection,
// and the model's resident Q8_0 token embedding and output head in place (no BF16 copy of either table).
//
// This binding is the acceptance arm: the drafter proposes at every round anchor and the proposal is compared with
// the ids the target then commits by itself. No target row reads a draft, so the generated ids are those of the same
// command without --dflash; the record (one `strix-dflash-shadow/v1` line on the error stream) is the accepted length
// per round of the fixed-depth loop. A verify window that spends the proposal is not bound here.
//
// Model-specific content of this file: which serial step carries the post-mix residual (the expanded-hidden write of
// mlp_inject), the two tensor names, and the shortlist policy values of the model file. Every kernel is shared.
#include "dflash_rot_lut_projector.hpp"
#include "hip_decode_options.hpp"
#include "strix/dispatch_resources.hpp"
#include "strix/execution_runtime.hpp"
#include "strix/hip_launch_context.hpp"
#include "strix/model_contract.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/model_manifest.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/post_mix_drafter.hpp"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace strix::qwen_dflash {

// Requests the acceptance arm cannot serve are refused before any device work.
inline void validate(const decode_cli::Options& o) {
    if (o.dflash_directory.empty()) {
        if (!o.dflash_rot_lut_pack.empty()) throw std::invalid_argument("--dflash-rot-lut: requires --dflash DIR");
        return;
    }
    if (o.http_serve) throw std::invalid_argument("--dflash: the acceptance arm is a single-request command line route");
    if (o.mtp.enabled) throw std::invalid_argument("--dflash: pass --no-mtp (the block drafter is not a verify-window arm yet)");
    if (o.execution.mode != DecodeExecutionMode::eager)
        throw std::invalid_argument("--dflash: eager execution only (a replayed graph carries no taps)");
    if (o.generate_tokens == 0U) throw std::invalid_argument("--dflash: requires --generate N");
}

// The tap after each tapped layer's MLP injection; every other step passes through untouched.
class TapStage final : public EagerExecutionDispatcher {
public:
    TapStage(EagerExecutionDispatcher& next, spec::dflash::PostMixDrafter& drafter, std::uint64_t row_elements)
        : next_(next), drafter_(drafter), row_elements_(row_elements) {}

    void dispatch_kernel(const ExecutionDispatchContext& ctx) override {
        next_.dispatch_kernel(ctx);
        if (!tapped(ctx)) return;
        if (ctx.logical_rows != 1U || ctx.writes.size() != 1U ||
            ctx.writes.front().buffer.buffer_class != ExecutionBufferClass::expanded_hidden)
            throw std::logic_error("--dflash: the tapped MLP injection does not write one expanded hidden row");
        const auto row = resolve_dispatch_write(ctx, 0);
        const auto element = row.bytes / row_elements_;
        if (row.bytes % row_elements_ != 0U || (element != 2U && element != 4U))
            throw std::logic_error("--dflash: the post-mix row is neither BF16 nor FP32");
        drafter_.capture(*ctx.layer, reinterpret_cast<const void*>(row.address), static_cast<unsigned>(element),
                         ctx.position, hip_execution_stream());
    }
    void dispatch_runtime_step(const ExecutionDispatchContext& ctx) override { next_.dispatch_runtime_step(ctx); }
    // A folded pair may not materialise the first step's row: a tapped injection runs as its own step.
    bool dispatch_kernel_pair(const ExecutionDispatchContext& a, const ExecutionDispatchContext& b) override {
        if (tapped(a) || tapped(b)) return false;
        return next_.dispatch_kernel_pair(a, b);
    }

private:
    [[nodiscard]] bool tapped(const ExecutionDispatchContext& ctx) const noexcept {
        return ctx.op == SerialOp::mlp_inject && ctx.layer && drafter_.taps(*ctx.layer);
    }

    EagerExecutionDispatcher& next_;
    spec::dflash::PostMixDrafter& drafter_;
    std::uint64_t row_elements_;
};

class Binding {
public:
    Binding(const decode_cli::Options& o, const ModelContract& model, const ModelManifest& manifest,
            const ModelRuntimeBinding& residency, EagerExecutionDispatcher& next)
        : prompt_rows_(o.tokens.size()), projector_(projector(o)),
          drafter_(binding(o, model, manifest, residency, projector_.get())),
          stage_(next, drafter_, model.hidden_size * model.hc_count) {
        const auto& c = drafter_.config();
        std::string layers;
        for (const auto layer : c.target_layers) layers += (layers.empty() ? "" : ",") + std::to_string(layer);
        std::cerr << "strix-dflash-binding/v1 arm=acceptance layers=" << c.layers << " block=" << c.block
                  << " causal=" << (c.causal_block ? 1 : 0) << " taps=" << layers << " tap_point=post_mix_stream0"
                  << " embedding=q8_0-in-place head=q8_0-in-place projections="
                  << (projector_ ? projector_->identity() : std::string_view("bf16")) << '\n';
    }
    ~Binding() {
        try {
            std::cerr << "strix-dflash-shadow/v1 " << drafter_.stats().json() << '\n';
        } catch (...) {
        }
    }

    [[nodiscard]] EagerExecutionDispatcher& dispatcher() noexcept { return stage_; }
    // Around one native token: `position` is the row the target computes for `token`.
    void before_token(std::uint32_t token, std::uint64_t position) {
        drafter_.observe(token, position, position >= prompt_rows_);
    }
    void committed(std::uint64_t position) { drafter_.commit(position); }

private:
    [[nodiscard]] static const std::uint8_t* q8_table(const ModelManifest& manifest, const ModelRuntimeBinding& residency,
                                                      const ModelContract& model, std::string_view name) {
        for (std::size_t i = 0U; i < manifest.tensors.size(); ++i) {
            const auto& tensor = manifest.tensors[i];
            if (tensor.name != name) continue;
            const auto* bound = find_runtime_tensor_binding(residency, static_cast<std::uint32_t>(i));
            const auto bytes = model.vocab_size * (model.hidden_size / 32U * 34U);
            if (tensor.ggml_type != 8U || model.hidden_size % 32U != 0U ||
                tensor.source_q8_layout != q8_decode::Layout::native || !bound || bound->address == 0U ||
                bound->bytes < bytes || bound->storage == RuntimeTensorStorage::remote)
                throw std::invalid_argument("--dflash: " + std::string(name) + " is not a resident native Q8_0 "
                                            "[vocab][hidden] matrix in this pack");
            return reinterpret_cast<const std::uint8_t*>(bound->address);
        }
        throw std::invalid_argument("--dflash: the pack has no " + std::string(name));
    }

    // The optional rot-lut images, admitted against the drafter's own config and checkpoint digest.
    [[nodiscard]] static std::unique_ptr<dflash_rot_lut::Projector> projector(const decode_cli::Options& o) {
        if (o.dflash_rot_lut_pack.empty()) return {};
        const std::filesystem::path directory(o.dflash_directory);
        return std::make_unique<dflash_rot_lut::Projector>(o.dflash_rot_lut_pack, directory / "model.safetensors",
                                                           spec::dflash::open_asset(directory).config);
    }

    [[nodiscard]] static spec::dflash::PostMixDrafterBinding binding(const decode_cli::Options& o, const ModelContract& model,
        const ModelManifest& manifest, const ModelRuntimeBinding& residency, spec::dflash::PackedProjector* held) {
        constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
        if (model.hidden_size > limit || model.hc_count > limit || model.hidden_layers > limit ||
            model.vocab_size > limit || o.context_tokens > limit)
            throw std::invalid_argument("--dflash: the model exceeds the drafter's ranges");
        spec::dflash::PostMixDrafterBinding b;
        b.directory = o.dflash_directory;
        b.projector = held;
        b.tier = o.product_profile.profile;
        b.hidden = static_cast<std::uint32_t>(model.hidden_size);
        b.streams = static_cast<std::uint32_t>(model.hc_count);
        b.target_layers = static_cast<std::uint32_t>(model.hidden_layers);
        b.vocab = static_cast<std::uint32_t>(model.vocab_size);
        b.max_positions = static_cast<std::uint32_t>(o.context_tokens);
        b.embed_q8 = q8_table(manifest, residency, model, "token_embd.weight");
        b.embed_rows = b.vocab;
        b.head_q8 = q8_table(manifest, residency, model, "output.weight");
        // Shortlist head policy of the model file ([drafter.policy.block_shortlist]); other models leave it unset.
        if (model.name == model_data::qwen4_35b_a3b::name) {
            namespace policy = model_data::qwen4_35b_a3b::drafter::policy::block_shortlist;
            b.shortlist.vocab = b.vocab;
            b.shortlist.static_rows = static_cast<std::uint32_t>(policy::static_rows);
            b.shortlist.dynamic_rows = static_cast<std::uint32_t>(policy::dynamic_rows);
            b.shortlist.control[0] = {static_cast<std::uint32_t>(policy::control_begin),
                                      static_cast<std::uint32_t>(policy::control_end)};
            b.shortlist.control_ranges = 1U;
            b.pressure = {static_cast<unsigned>(policy::miss_window), static_cast<unsigned>(policy::miss_trigger)};
        }
        return b;
    }

    std::size_t prompt_rows_;
    std::unique_ptr<dflash_rot_lut::Projector> projector_;  // outlives the drafter that reads it
    spec::dflash::PostMixDrafter drafter_;
    TapStage stage_;
};

}  // namespace strix::qwen_dflash
