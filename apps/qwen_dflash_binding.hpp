#pragma once
// --dflash DIR on Qwen: the shared block drafter (spec::dflash::PostMixDrafter) reads one H-wide row of the residual
// of each of the drafter's capture layers and the model's resident Q8_0 token embedding and output head in place (no
// BF16 copy of either table). The target carries hc_count residual streams, so "the hidden state after layer L" has
// more than one H-wide reading; --dflash-tap names the one the plane stores (spec::TargetTapPoint):
//   stream0       stream 0 of the residual after layer L's MLP injection (the default, the incumbent);
//   mean          the mean over the streams of that residual;
//   block-input   the collapsed row layer L + 1 feeds its first block (its attention input mix of that residual);
//                 acceptance arm only.
// The checkpoint was trained on one of them and its publisher's capture code is not public: the acceptance arm
// (--dflash-score-only) is the device measurement that tells them apart. Two arms:
//
// - speculation (--dflash-speculate; the default with --dflash under --profile fast / turbo on the MTP route): the
//   drafter is the external block proposal source of the MTP route's greedy cycles
//   (HipMtpGreedyRuntime::set_block_proposer). Before each cycle it proposes up to block - 1 ids after the pending
//   id; the route's verify window (HipMtpWindowVerifier: the same 2/4/8-row owners, deferred GDN rows, prefix
//   acceptance and checkpoint restore as MTP drafts) evaluates [pending, proposal...] in one target pass and commits
//   1 + accepted rows. Every emitted id is the target's own greedy selection, so the generated ids equal those of the
//   same command without --dflash. The taps of every target row the request computes reach the plane: serial rows of
//   the target producer, every verify-window row and every tiled prompt block row; the plane commits by the target's
//   frontier at each cycle, so the next proposal reads the taps of the accepted tail. A cycle the drafter cannot
//   serve (a plane without the anchor's taps, a sampled or constrained request) runs the route's own drafts.
// - acceptance (--dflash-score-only; the default otherwise): the serial route (--no-mtp). The drafter proposes at
//   every round anchor and the proposal is compared with the ids the target then commits by itself; no target row
//   reads a draft.
//
// Model-specific content of this file: which serial step carries each tap row (the expanded-hidden write of
// mlp_inject; the hidden write of the next layer's attn_hyper_mix for block-input), the two tensor names, and the
// shortlist policy values of the model file. Every kernel is shared.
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
#include "strix/spec/mtp/hip_mtp_window_verifier.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::qwen_dflash {

enum class Arm : std::uint8_t { none, acceptance, speculation };

// The arm a command runs, from its options alone.
[[nodiscard]] inline Arm arm(const decode_cli::Options& o) {
    if (o.dflash_directory.empty()) return Arm::none;
    if (o.dflash_score_only) return Arm::acceptance;
    if (o.dflash_speculate) return Arm::speculation;
    using Tier = decltype(o.product_profile.profile);
    const auto tier = o.product_profile.profile;
    return (tier == Tier::fast || tier == Tier::turbo) && o.mtp.enabled ? Arm::speculation : Arm::acceptance;
}
[[nodiscard]] inline const char* arm_name(Arm a) noexcept {
    return a == Arm::speculation ? "speculation" : a == Arm::acceptance ? "acceptance" : "none";
}

// --dflash-tap: the row of a tapped layer the plane stores (the parser admits only these names).
[[nodiscard]] inline spec::TargetTapPoint tap_point(const decode_cli::Options& o) noexcept {
    if (o.dflash_tap == "mean") return spec::TargetTapPoint::post_mix_stream_mean;
    if (o.dflash_tap == "block-input") return spec::TargetTapPoint::block_input;
    return spec::TargetTapPoint::post_mix_stream0;
}

// Option settlement before the MTP route is validated and its owners are built: the speculation arm withdraws the
// default wide copy cycle (its wide forward runs on prompt-block owners outside the verify window, so its rows would
// reach the target without their drafter taps). An explicit --mtp-copy-wide-rows is refused by validate().
inline void resolve(decode_cli::Options& o) {
    if (arm(o) != Arm::speculation) return;
    if (o.mtp.copy_wide_default || o.mtp.copy_wide_auto)
        decode_cli::withdraw_mtp_copy_wide(o, "--dflash speculation: the block drafter supplies the verify windows");
}

// Requests an arm cannot serve are refused by name before any device work.
inline void validate(const decode_cli::Options& o) {
    const auto a = arm(o);
    if (a == Arm::none) {
        if (!o.dflash_rot_lut_pack.empty()) throw std::invalid_argument("--dflash-rot-lut: requires --dflash DIR");
        if (o.dflash_speculate || o.dflash_score_only)
            throw std::invalid_argument("--dflash-speculate / --dflash-score-only: require --dflash DIR");
        if (!o.dflash_tap.empty()) throw std::invalid_argument("--dflash-tap: requires --dflash DIR");
        return;
    }
    if (a == Arm::acceptance) {
        if (o.http_serve)
            throw std::invalid_argument("--dflash: the acceptance arm is a single-request command line route "
                                        "(--dflash-speculate serves HTTP on the MTP route)");
        if (o.mtp.enabled)
            throw std::invalid_argument("--dflash: the acceptance arm runs on the serial route: pass --no-mtp, or "
                                        "--dflash-speculate for the verify-window arm");
        if (o.execution.mode != DecodeExecutionMode::eager)
            throw std::invalid_argument("--dflash: eager execution only (a replayed graph carries no taps)");
        if (o.generate_tokens == 0U) throw std::invalid_argument("--dflash: requires --generate N");
        return;
    }
    if (!o.mtp.enabled)
        throw std::invalid_argument("--dflash-speculate: the verify window is the MTP route's (drop --no-mtp, or pass "
                                    "--dflash-score-only for the acceptance arm)");
    if (tap_point(o) == spec::TargetTapPoint::block_input)
        throw std::invalid_argument("--dflash-tap block-input: the acceptance arm only (--no-mtp --dflash-score-only); "
                                    "the verify window and the tiled prompt bind the MLP injection rows");
    if (o.mtp.window_rows == 0U)
        throw std::invalid_argument("--dflash-speculate: the MTP route has no verify window (--mtp-window-rows)");
    if (decode_cli::mtp_sampling(o.mtp))
        throw std::invalid_argument("--dflash-speculate: greedy decoding only (sampled cycles keep the MTP drafts)");
    if (!o.mtp.copy_wide_rows.empty())
        throw std::invalid_argument("--dflash-speculate: drop --mtp-copy-wide-rows (wide rows carry no drafter taps)");
    if (!o.mtp.cohort.empty())
        throw std::invalid_argument("--dflash-speculate: --mtp-cohort lanes own their target producers; serve the "
                                    "cohort over HTTP (slot 0 carries the drafter)");
    if (!o.http_serve && o.generate_tokens == 0U) throw std::invalid_argument("--dflash: requires --generate N");
}

namespace detail {

[[nodiscard]] inline const std::uint8_t* q8_table(const ModelManifest& manifest, const ModelRuntimeBinding& residency,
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
[[nodiscard]] inline std::unique_ptr<dflash_rot_lut::Projector> projector(const decode_cli::Options& o) {
    if (o.dflash_rot_lut_pack.empty()) return {};
    const std::filesystem::path directory(o.dflash_directory);
    return std::make_unique<dflash_rot_lut::Projector>(o.dflash_rot_lut_pack, directory / "model.safetensors",
                                                       spec::dflash::open_asset(directory).config);
}

[[nodiscard]] inline spec::dflash::PostMixDrafterBinding binding(const decode_cli::Options& o, const ModelContract& model,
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
    b.tap_point = tap_point(o);
    b.embed = q8_table(manifest, residency, model, "token_embd.weight");
    b.embed_rows = b.vocab;
    b.head_table = q8_table(manifest, residency, model, "output.weight");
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

[[nodiscard]] inline std::string tap_layers(const spec::dflash::Config& c) {
    std::string layers;
    for (const auto layer : c.target_layers) layers += (layers.empty() ? "" : ",") + std::to_string(layer);
    return layers;
}

}  // namespace detail

// The serial step that carries a tap row, by the drafter's tap point: the MLP injection of a tapped layer (its one
// write is the layer's post-mix residual [streams][hidden]), or for block_input the attention input mix of the layer
// after a tapped one (its first write is that layer's collapsed block input [hidden]).
class TapSite {
public:
    TapSite(const spec::dflash::PostMixDrafter& drafter, std::uint64_t hidden, std::uint64_t streams)
        : drafter_(drafter), block_input_(drafter.tap_point() == spec::TargetTapPoint::block_input),
          row_elements_(block_input_ ? hidden : hidden * streams) {}

    // The capture layer whose tap row this step writes (nullopt: the step carries no tap).
    template <class Layer>
    [[nodiscard]] std::optional<std::uint32_t> capture_layer(SerialOp op, const Layer& layer) const noexcept {
        if (!layer) return std::nullopt;
        const auto at = static_cast<std::uint32_t>(*layer);
        if (!block_input_) return op == SerialOp::mlp_inject && drafter_.taps(at) ? std::optional(at) : std::nullopt;
        return op == SerialOp::attn_hyper_mix && at != 0U && drafter_.taps(at - 1U) ? std::optional(at - 1U)
                                                                                     : std::nullopt;
    }
    [[nodiscard]] std::optional<std::uint32_t> capture_layer(const ExecutionDispatchContext& c) const noexcept {
        return capture_layer(c.op, c.layer);
    }
    // The step's writes have the tapped form: one row, the tap row first.
    [[nodiscard]] bool writes_tap_row(const ExecutionDispatchContext& c) const {
        const auto buffer = block_input_ ? ExecutionBufferClass::hidden : ExecutionBufferClass::expanded_hidden;
        return c.logical_rows == 1U && c.writes.size() == (block_input_ ? 2U : 1U) &&
               c.writes.front().buffer.buffer_class == buffer;
    }
    // Bytes per element of the resolved tap row (0: neither BF16 nor FP32 rows of this width).
    [[nodiscard]] unsigned element_bytes(std::uint64_t row_bytes) const noexcept {
        const auto element = row_bytes / row_elements_;
        return row_bytes % row_elements_ == 0U && (element == 2U || element == 4U) ? static_cast<unsigned>(element) : 0U;
    }
    [[nodiscard]] const char* name() const noexcept { return spec::target_tap_point_name(drafter_.tap_point()); }
    [[nodiscard]] bool block_input() const noexcept { return block_input_; }

private:
    const spec::dflash::PostMixDrafter& drafter_;
    bool block_input_;
    std::uint64_t row_elements_;
};

// The tap after each tap-carrying step; every other step passes through untouched (acceptance arm).
class TapStage final : public EagerExecutionDispatcher {
public:
    TapStage(EagerExecutionDispatcher& next, spec::dflash::PostMixDrafter& drafter, std::uint64_t hidden,
             std::uint64_t streams)
        : next_(next), drafter_(drafter), site_(drafter, hidden, streams) {}

    void dispatch_kernel(const ExecutionDispatchContext& ctx) override {
        next_.dispatch_kernel(ctx);
        tap(ctx);
    }
    // The MLP injection is a kernel step (the incumbent tap); the input mix of block_input may be a runtime step.
    void dispatch_runtime_step(const ExecutionDispatchContext& ctx) override {
        next_.dispatch_runtime_step(ctx);
        if (site_.block_input()) tap(ctx);
    }
    // A folded pair may not materialise a step's row: a tap-carrying step runs as its own step.
    bool dispatch_kernel_pair(const ExecutionDispatchContext& a, const ExecutionDispatchContext& b) override {
        if (site_.capture_layer(a) || site_.capture_layer(b)) return false;
        return next_.dispatch_kernel_pair(a, b);
    }

    [[nodiscard]] const TapSite& site() const noexcept { return site_; }

private:
    void tap(const ExecutionDispatchContext& ctx) {
        const auto layer = site_.capture_layer(ctx);
        if (!layer) return;
        if (!site_.writes_tap_row(ctx))
            throw std::logic_error("--dflash: the tap-carrying step does not write one row of the tapped form");
        const auto row = resolve_dispatch_write(ctx, 0);
        const auto element = site_.element_bytes(row.bytes);
        if (element == 0U) throw std::logic_error("--dflash: the tap row is neither BF16 nor FP32");
        drafter_.capture(*layer, reinterpret_cast<const void*>(row.address), element, ctx.position,
                         hip_execution_stream());
    }

    EagerExecutionDispatcher& next_;
    spec::dflash::PostMixDrafter& drafter_;
    TapSite site_;
};

// The acceptance arm on the serial route.
class Binding {
public:
    Binding(const decode_cli::Options& o, const ModelContract& model, const ModelManifest& manifest,
            const ModelRuntimeBinding& residency, EagerExecutionDispatcher& next)
        : prompt_rows_(o.tokens.size()), projector_(detail::projector(o)),
          drafter_(detail::binding(o, model, manifest, residency, projector_.get())),
          stage_(next, drafter_, model.hidden_size, model.hc_count) {
        const auto& c = drafter_.config();
        std::cerr << "strix-dflash-binding/v1 arm=acceptance layers=" << c.layers << " block=" << c.block
                  << " causal=" << (c.causal_block ? 1 : 0) << " taps=" << detail::tap_layers(c)
                  << " tap_point=" << stage_.site().name()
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
    std::size_t prompt_rows_;
    std::unique_ptr<dflash_rot_lut::Projector> projector_;  // outlives the drafter that reads it
    spec::dflash::PostMixDrafter drafter_;
    TapStage stage_;
};

// The speculation arm on the MTP route: the proposer of the request's greedy cycles and the taps of every target row
// of the request's state (bind() hands them to the MTP bridge's parents). A row context that does not have the
// tapped form is never thrown into the target's execution: the arm stops taking taps, the plane then misses a
// committed position and closes, and the cycles run the route's own drafts.
class Speculation {
public:
    using RowContext = std::function<ExecutionDispatchContext(std::uint32_t)>;

    Speculation(const decode_cli::Options& o, const ModelContract& model, const ModelManifest& manifest,
                const ModelRuntimeBinding& residency, const CompiledSerialExecution& compiled)
        : projector_(detail::projector(o)), drafter_(detail::binding(o, model, manifest, residency, projector_.get())),
          proposer_(drafter_.block_proposer()), site_(drafter_, model.hidden_size, model.hc_count),
          capacity_(o.context_tokens) {
        const auto& steps = compiled.execution.steps;
        for (std::size_t i = 0U; i < steps.size(); ++i)
            if (site_.capture_layer(steps[i].op, steps[i].layer)) tap_steps_.push_back(i);
        const auto& c = drafter_.config();
        if (tap_steps_.size() != c.target_layers.size())
            throw std::invalid_argument("--dflash: a capture layer has no MLP injection step in the serial plan");
        std::cerr << "strix-dflash-binding/v1 arm=speculation layers=" << c.layers << " block=" << c.block
                  << " max_candidates=" << c.block - 1U << " causal=" << (c.causal_block ? 1 : 0)
                  << " taps=" << detail::tap_layers(c)
                  << " tap_point=" << site_.name() << " tap_rows=serial,window,prompt-block"
                  << " verify=mtp-window embedding=q8_0-in-place head=q8_0-in-place projections="
                  << (projector_ ? projector_->identity() : std::string_view("bf16")) << '\n';
    }
    ~Speculation() {
        try {
            std::cerr << "strix-dflash-speculation/v1 " << drafter_.block_stats().json();
            if (!broken_.empty()) std::cerr << " taps_stopped=\"" << broken_ << '"';
            std::cerr << '\n';
        } catch (...) {
        }
    }
    Speculation(const Speculation&) = delete;
    Speculation& operator=(const Speculation&) = delete;

    // The MTP bridge's parents of this request's state (decode_cli::MtpDecodeTargetParents): the proposer, the
    // serial-row observer, the verify-window installer and the tiled prompt's block-row taps.
    template <class Parents>
    void bind(Parents& parents) {
        parents.block_draft.proposer = proposer_;
        parents.block_draft.serial = [this](const ExecutionDispatchContext& c) { tap(c); };
        parents.block_draft.windows = [this](HipMtpWindowVerifier& verifier) { observe(verifier); };
        parents.tiled.tap_steps = [this](std::size_t step) {
            return std::binary_search(tap_steps_.begin(), tap_steps_.end(), step);
        };
        parents.tiled.tap_rows = [this](std::size_t, const RowContext& row, std::uint32_t rows) { tap_rows(row, rows); };
    }

    // Every owner of a verify-window verifier: each row of a tapped step (a cohort member's rows end where its
    // session's rows do).
    void observe(HipMtpWindowVerifier& verifier) {
        for (const auto& owner : verifier.window_owners()) {
            const auto rows = owner->logical_rows();
            owner->set_window_step_observer([this, rows](std::size_t, const RowContext& row) { tap_rows(row, rows); });
        }
    }

    [[nodiscard]] const spec::dflash::PostMixDrafter& drafter() const noexcept { return drafter_; }

private:
    [[nodiscard]] bool tapped(const ExecutionDispatchContext& c) const noexcept {
        return site_.capture_layer(c).has_value();
    }
    void stop(const char* reason) noexcept {
        if (broken_.empty()) broken_ = reason;
    }
    // One computed row of a tapped step.
    void tap(const ExecutionDispatchContext& c) noexcept {
        if (!broken_.empty() || !tapped(c)) return;
        if (c.position >= capacity_) return;  // past the context: never committed
        try {
            if (!site_.writes_tap_row(c)) return stop("a tap-carrying step does not write one row of the tapped form");
            const auto row = resolve_dispatch_write(c, 0);
            const auto element = site_.element_bytes(row.bytes);
            if (element == 0U) return stop("a tap row is neither BF16 nor FP32");
            drafter_.capture(*site_.capture_layer(c), reinterpret_cast<const void*>(row.address), element, c.position,
                             hip_execution_stream());
        } catch (const std::exception&) {
            stop("a tap copy failed");
        }
    }
    void tap_rows(const RowContext& row, std::uint32_t rows) noexcept {
        if (!broken_.empty()) return;
        for (std::uint32_t r = 0U; r < rows; ++r) {
            ExecutionDispatchContext c;
            try {
                c = row(r);
            } catch (const std::invalid_argument&) {
                return;  // past the rows of this session (a cohort member)
            } catch (const std::exception&) {
                return stop("a window row context is unreadable");
            }
            if (!tapped(c)) return;  // one step per call: an untapped step has no tapped row
            tap(c);
        }
    }

    std::unique_ptr<dflash_rot_lut::Projector> projector_;  // outlives the drafter that reads it
    spec::dflash::PostMixDrafter drafter_;
    std::shared_ptr<spec::BlockProposer> proposer_;
    TapSite site_;
    std::uint64_t capacity_;
    std::vector<std::size_t> tap_steps_;  // ascending serial step indices of the tap-carrying steps
    std::string broken_;
};

}  // namespace strix::qwen_dflash
