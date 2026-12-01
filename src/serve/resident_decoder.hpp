#pragma once

#if defined(__HIPCC__)
#include "strix/hip_token_sampling_device.hpp"
#else
#include "strix/cuda/token_sampling_device.hpp"
#endif
#include "strix/serve/device_sampled_windows.hpp"
#include "strix/serve/prefill_group_rows.hpp"
#include "strix/serve/paged_prefix.hpp"
#include "strix/serve/resident_dense_policy.hpp"
#include "serve/resident_async_decode.hpp"
#include "serve/resident_forward_programs.hpp"
#include "strix/serve/resident_kv.hpp"
#include "serve/resident_head.hpp"
#include "strix/weight/formats/microscaled_encode.hpp"
#include "strix/engine_profile.hpp"

#include "core/resident_greedy.hpp"
#include "core/lowprec_resident_projection.hpp"
#include "core/cohort_greedy_prefix.hpp"
#include "core/resident_q8_rows.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/lowprec/grouped_decode.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/levers.hpp"
#include "serve/speculative_round.hpp"
#include "serve/speculative_target_preview.hpp"
#include "serve/resident_sampled_round.hpp"
#include "strix/numeric/bf16_bits.hpp"

#if defined(__HIPCC__)
#include "core/gemv_rows.hpp"
#include "core/hip_screened_head.hpp"
#include "core/lowprec_hip/q6p32.hpp"
#include "moe_core/microscaled_r1.hpp"
#else
#include "cuda/core/head_argmax.cuh"
#include "cuda/core/head_screened.cuh"
#endif

#include "strix/exec/cohort_programs.hpp"
#include "strix/head_argmax.hpp"
#include "strix/logit_rows.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/cycle_receipt.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/session/embed_splice_device.hpp"
#include "strix/exec/verify_program.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"
#include "strix/session/slot_rows.hpp"

#if !defined(__HIPCC__)
#include "cuda/core/step_inputs.cuh"
#include "strix/core/rows.hpp"
#endif

#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace strix::moe { class RouteTap; }
namespace strix::weight::calib { class MomentSet; }

namespace strix::spec {
template <class Decoder> class ResidentDFlashTarget;
template <class Decoder> class ResidentDSparkTarget;
}  // namespace strix::spec

namespace strix::serve {

namespace resident_detail {

#if defined(__HIPCC__)
using NativeSampler = HipTokenSamplerDevice;
#else
using NativeSampler = CudaTokenSamplerDevice;
#endif

struct PinnedLogitsDeleter {
    void operator()(float* address) const noexcept {
#if defined(__HIPCC__)
        (void)hipHostFree(address);
#else
        (void)cudaFreeHost(address);
#endif
    }
};
}  // namespace resident_detail

// One unpadded token stream, bound to the selected device and stream for its
// lifetime. All checkpoint tensors and live cache slots stay on the device.
// The owner is serial. Calls return after the stream and state commit finish.
template <class Binding>
class ResidentDecoder {
    using Model = Binding;
    using Backend = typename Model::Backend;
    using Programs = typename Backend::Programs;
    using WindowProgram = typename Programs::WindowProgram;
    using SessionPlan = typename Model::SessionPlan;
    using AppendState = session::KvStore::RowAppendState<SessionPlan>;
    using AppendGroup = typename AppendState::AppendGroup;
    using Forward = typename Model::Forward;
    using ForwardWorkspace = typename Model::ForwardWorkspace;
    using TapPlan = typename Model::TapPlan;
    using HeadReason = typename Model::HeadReason;
    using GroupFacts = typename Model::GroupFacts;
    using WeightPlan = typename Model::WeightPlan;
    using Weights = typename Model::Weights;
    using TargetTensorWeights = typename Model::TargetTensorWeights;
    using LowBitTiming = typename Model::LowBitTiming;
    using ConstRows = std::span<const float>;
    using MutableRows = std::span<float>;

public:
    using HeadSelection = typename Model::HeadSelection;
    using LowBitRows = typename Model::LowBitRows;
    using TensorFormats = typename Model::TensorFormats;
    using IntegerSelection = typename Model::IntegerSelection;
#if defined(__HIPCC__)
    using DenseProjection = typename Model::DenseProjection;
    using AttentionProjectedPolicy = typename Model::AttentionProjectedPolicy;
#endif
    static constexpr unsigned kMaxVerifyRows = Model::max_verify_rows;
#if defined(__HIPCC__)
    // Rows of one packed cohort decode pass (served route lever, decode_slots_served): the HIP dense rows family keeps
    // its one-row body up to gemv_rows::max_rows rows and runs the tile GEMM past it.
    static constexpr unsigned kCohortPassRows = core::gemv_rows::max_rows;
    static_assert(kCohortPassRows <= moe_core::microscaled_r1::kMaxLaunchRows);
    static constexpr unsigned kMixedVerifyPassLimit = kCohortPassRows;
    static constexpr unsigned kMixedVerifyWidePassLimit = exec::kCohortTableMaxRows;
#else
    static constexpr unsigned kMixedVerifyPassLimit = std::min(cuda_core::kMaxShortRows, exec::kStepMaskRows);
    static constexpr unsigned kMixedVerifyWidePassLimit = exec::kCohortTableMaxRows;
#endif
    // Multi-row score buffers (cohort lanes, verify rows) start every row on the shared head pitch.
    static constexpr std::size_t kLogitPitch = ::strix::head::logit_row_pitch(Model::output_vocabulary);
    static_assert(kLogitPitch >= Model::output_vocabulary &&
                  kLogitPitch * sizeof(float) % ::strix::head::kLogitRowAlignmentBytes == 0U,
                  "every score row starts on the shared head alignment");
    using Rows = std::span<const unsigned>;
    // all: the window's picks; scores: some reader (EngineVerifyTarget's observer, sampled verification) also reads its
    // rows' final scores. Only the verify rows lever's level 2 tells them apart (a lanes screened pick writes no scores).
    enum class LogitRows { all, scores };
    // The resident EXACT screened greedy head of this backend (same plan, core/screened_head_plan.hpp).
#if defined(__HIPCC__)
    using Screen = core::hip_screened_head::ResidentScreen;
#else
    using Screen = ::strix::cuda::core::head_screened::ResidentScreen;
#endif

    // tail_rows: prefill() lets its final chunk take up to tail_rows rows beyond max_chunk_rows when that keeps the
    // bits of the greedy schedule (Model::prefill_tail_rows: the tail takes the same route forms in both schedules and
    // the enlarged chunk passes the device admission); otherwise the tail is dropped and the greedy chunks run. The
    // device chunk capacity is max_chunk_rows + the admitted tail. Only the HIP routes are qualified; CUDA keeps
    // greedy chunks.
    // The served route runs the same policy as the command line. It interprets tail_rows as a capacity
    // and lets each call absorb its actual remainder within the model's admitted row sizes
    // (call_tail_rows; CUDA: none), and HIP cohorts run packed passes (decode_slots_served; a packed CUDA decoder runs
    // packed cohort rows on either route). Without it every path is the incumbent one.
    ResidentDecoder(const std::string& checkpoint, unsigned max_positions, unsigned max_chunk_rows,
                        bool packed_decode = false, bool step_graphs = Backend::default_step_graphs,
                        weight::RoleStorage storage = {}, unsigned verify_rows = 0U,
                        bool capture_draft_taps = false, unsigned decode_rows = 1U, unsigned tail_rows = 0U,
                        bool narrow_experts = false, bool controller_one_plane = false, bool served_route = false,
                        LowBitRows lowbit = {}, unsigned slot_capacity = 0U,
                        bool wide_verify = false, bool explicit_packed_cohort = false,
                        kv::Form kv_form = kv::Form::bf16, unsigned kv_host_tail_rows = 0U, bool sp3_experts = false,
                        unsigned cold_layers = 0U, unsigned mixed_verify_rows = 0U, bool paged_kv = false,
                        TensorFormats tensor_formats = {},
                        weight::microscaled::Nvfp4ScaleSearch narrow_policy = weight::microscaled::Nvfp4ScaleSearch::mse_radius2,
                        const std::filesystem::path& affine_dir = {}, bool resident_draft_window = false,
                        bool wide_serve = false)
        : prefill_rows_(Backend::checked_chunk_rows(max_chunk_rows)),
          tail_rows_((admits_served_route(served_route) ? admitted_tail_capacity : admitted_tail_rows)(
              prefill_rows_, tail_rows <= std::numeric_limits<unsigned>::max() - prefill_rows_
                  ? tail_rows : throw std::invalid_argument("resident decoder: invalid prefill tail"))),
          decode_rows_(Backend::checked_chunk_rows(decode_rows)),
          mixed_verify_rows_(std::max(std::min(decode_rows_, kMixedVerifyPassLimit),
                                      std::min(mixed_verify_rows, kMixedVerifyWidePassLimit))),
          slot_capacity_(std::max(decode_rows_, slot_capacity)),
          verify_limit_(Model::verify_limit(wide_verify, packed_decode)),
          max_rows_(std::max({Backend::checked_chunk_rows(prefill_rows_ + tail_rows_),
                              wide_verify ? verify_limit_ : std::min(verify_limit_, verify_rows),
                              decode_rows_, mixed_verify_rows_})),
          wide_serve_(wide_serve),
          layout_(max_positions, wide_serve_ ? std::min(max_positions, std::max(prefill_rows_ + tail_rows_, verify_limit_))
                                             : max_rows_,
                  Model::kv_form(kv_form, kv_host_tail_rows, paged_kv),
                  kv_host_tail_rows, paged_kv ? Model::head_width : 0U, serve_ring_capacity(wide_serve_, kv_host_tail_rows),
                  paged_kv ? resident_page_rows(true, kv_form, slot_capacity != 0U) : attn::kv_grouped_rows::page_rows),
          resident_draft_window_(resident_draft_window && kv_windows_supported() && cold_layers == 0U),
          weight_plan_(Model::read_weight_plan(checkpoint, storage, lowbit, narrow_experts, sp3_experts,
                                              cold_layers, tensor_formats, narrow_policy, affine_dir)),
          weight_storage_(weight_plan_),
          activations_(Model::activation_elements(max_rows_)),
          history_backup_(session::cache_buffer_elements<float>(layout_.convolution_elements())),
          kv_backup_(Model::kv_checkpoint_elements()), embeddings_(std::size_t{max_rows_} * Model::hidden_width),
          hidden_(embeddings_.span().size()), logits_(std::size_t{std::max(decode_rows_, mixed_verify_rows_)} * kLogitPitch),
          draft_taps_(capture_draft_taps ? TapPlan::elements(max_positions) : 0U),
          tape_rows_(std::min(verify_limit_, verify_rows) > 1U ? std::min(verify_limit_, verify_rows) : 0U),
          convolution_tape_(std::size_t{tape_rows_} * layout_.convolution_row_elements()),
#if !defined(__HIPCC__)
          token_ids_(max_rows_),
#endif
          weights_(weight_storage_.upload(stream_.get(), controller_one_plane, lowbit, tensor_formats.attention())),
          tensor_formats_(tensor_formats),
          tensor_weights_(tensor_formats.target() ? std::make_unique<TargetTensorWeights>(
              checkpoint, tensor_formats, lowprec::kTensorProjectionMaxRows, stream_.get()) : nullptr),
          backend_(weights_, max_rows_, stream_.get(), packed_decode, step_graphs && replayable_kv() && cold_layers == 0U,
                   admits_served_route(served_route) || explicit_packed_cohort, lowbit.arithmetic, verify_limit_,
                   cold_layers ? std::function<void(unsigned)>{[this](unsigned layer) {
                       weight_storage_.load_cold_experts(stream_.get(), layer);
                   }} : std::function<void(unsigned)>{}),
          lowbit_timing_(std::move(lowbit.timing)), served_cli_route_(admits_served_route(served_route)),
          explicit_packed_cohort_(explicit_packed_cohort),
          calibrated_decode_(lowbit.admitted != nullptr && lowbit.decode_only),
          greedy_(std::max(decode_rows_, mixed_verify_rows_), Model::output_vocabulary) {
        backend_.programs().set_cohort_step_graphs(replayable_kv() && cold_layers == 0U &&
            cohort_policy_.capture_enabled(step_graphs, Backend::kBackendHip && decode_rows_ > 1U));
        if (tensor_formats.attention()) backend_.bind_tensor_weights(*tensor_weights_);
#if defined(__HIPCC__)
        // EXACT screened greedy head (core/hip_screened_head.hpp) over the BF16 head: same token and status as the
        // full head. A compact head keeps its own full head.
        if (!has_tensor_head() && (!weights_.compact_head_bound() || weights_.bf16_bound()) &&
            core::hip_screened_head::enabled())
            emplace_screen(1U);
        head_ = {screen_.has_value(), HeadReason::hip_binding};
        // FAST: the decode-only low-bit head keeps its BF16 rows resident, so its score rows take the exact BF16 rows
        // of their largest scores (core::hip_screened_head::ResidentRescore; STRIX_HEAD_RESCORE=0: the SP4 scores).
        if (weights_.compact_head_bound() && weights_.bf16_bound() && core::screened_head_plan::rescore_enabled()) {
            rescore_.emplace(Model::unembed(weights_).data(), Model::output_vocabulary, Model::hidden_width, Model::logit_softcap,
                             std::min(decode_rows_, core::screened_head_plan::kMaxLanes));
            if (!rescore_->usable()) rescore_.reset();
            if (rescore_)
                std::cerr << Model::log_name << " head rescore k " << core::screened_head_plan::kRescoreResidentK << " lanes "
                          << rescore_->max_lanes() << " scratch_kib " << (rescore_->device_bytes() >> 10U) << '\n';
        }
#endif
#if !defined(__HIPCC__)
        if (!replayable_kv()) cohort_policy_.enabled = false;
#endif
        cohort_context_ = max_positions;
        allocate_slots(1U);
        // A staged verify window records the input rows of every convolution stream, so a partial commit rebuilds
        // the histories by copies instead of replaying the kept rows (session::RowAppendState convolution tape).
        if (tape_rows_ != 0U) slots_.front()->bind_convolution_tape(convolution_tape_.span(), tape_rows_);
        reset_gate_session();
    }

    ~ResidentDecoder() {
        try { discard_decode_advance(); } catch (...) {}
        if (envcfg::flag("STRIX_DECODE_GRAPH_STATS", false)) {
            std::fprintf(stderr,
                "strix-decode-advance/v1 model=%s plain_submit=%llu plain_use=%llu plain_discard=%llu "
                "solo_verify_submit=%llu solo_verify_use=%llu mixed_verify_submit=%llu mixed_verify_use=%llu\n",
                Model::model_id, plain_advance_submitted_, plain_advance_used_, plain_advance_discarded_,
                solo_preview_submitted_, solo_preview_used_, mixed_preview_submitted_, mixed_preview_used_);
            const auto report = [](const char* route, const auto& graph) {
                const auto& work = graph.submissions();
                std::fprintf(stderr, "strix-decode-graph/v1 model=%s route=%s enabled=1 "
                             "captures=%u host_graph_launches=%llu graph_nodes=%llu graph_rows=%llu "
                             "host_graph_launches_per_graph_row=%.6f\n",
                             Model::model_id, route, graph.instantiations(), static_cast<unsigned long long>(work.launches),
                             static_cast<unsigned long long>(work.nodes), static_cast<unsigned long long>(work.rows),
                             work.rows ? static_cast<double>(work.launches) / static_cast<double>(work.rows) : 0.0);
            };
            if (backend_.programs().step_graphs()) {
                report("plain", backend_.programs().step_graph());
                report("verify", backend_.programs().window_graphs());
            }
            if (backend_.programs().cohort_step_graphs() && cohort_policy_.enabled) {
                report("cohort", backend_.programs().cohort_graphs());
                if (const auto* programs = backend_.programs().wide_cohort_programs()) report("cohort-wide", *programs);
                if (const auto* programs = backend_.programs().mixed_programs()) report("mixed", *programs);
            } else if (!backend_.programs().step_graphs()) {
                std::fprintf(stderr, "strix-decode-graph/v1 model=%s enabled=0\n", Model::model_id);
            }
        }
        backend_.programs().abandon_capture();
        backend_.programs().invalidate_width_graphs();
        // The run's witness of the lever's screened route (0: no greedy pick ran screened).
        if (head_.reason == HeadReason::lever) std::cerr << Model::log_name << " head screened picks " << screened_picks_ << '\n';
    }

    // Screened-head lever (mini_screened_head), set once after construction through configure_mini_decoder (or the
    // CUDA step program's load). CUDA: selected -> the EXACT screened head (cuda/core/head_screened.cuh) over the BF16
    // head is built now; a compact (Q8_0) head or a plane that cannot be built keeps the full head. Greedy picks that
    // return no score row then run it; host logits, score reads (materialized on the first read), verify rows and
    // cohort programs keep the full head. HIP keeps its own binding (built with the decoder unless
    // STRIX_SCREENED_HEAD=0) and ignores the lever. Returns the effective head and reports it.
    HeadSelection set_screened_head(bool selected) {
#if defined(__HIPCC__)
        static_cast<void>(selected);
#else
        backend_.programs().abandon_capture();
        backend_.programs().invalidate_width_graphs();
        screened_graph_ = false;
        screen_.reset();
        head_ = Model::select_head(selected && !has_tensor_head(), [&] { return build_screen(); });
#endif
        std::cerr << Model::log_name << " head " << Model::head_field(head_);
        if (head_.screened && screen_) std::cerr << " plane_mib " << (screen_->device_bytes() >> 20U);
        std::cerr << '\n';
        return head_;
    }
    [[nodiscard]] HeadSelection head() const noexcept { return head_; }
    // Device bytes of the plane the lever built (0: none; HIP's own binding is not the lever's and reports 0), for the
    // The served slot budget keeps this plane when it costs no KV slot.
    [[nodiscard]] std::uint64_t screen_device_bytes() const noexcept {
        return head_.reason == HeadReason::lever && screen_ ? screen_->device_bytes() : 0U;
    }
    // Frees the lever's plane before the first served pick (the full head picks the same tokens).
    void release_screen() {
        if (head_.reason != HeadReason::lever) return;
        backend_.programs().abandon_capture();
        backend_.programs().invalidate_width_graphs();
        screened_graph_ = false;
        screen_.reset();
        head_ = {false, HeadReason::kv_slot};
        std::cerr << Model::log_name << " head " << Model::head_field(head_) << '\n';
    }
    // Greedy picks that ran screened so far (both routes; the CUDA step program counts its screened steps here).
    [[nodiscard]] std::uint64_t screened_picks() const noexcept { return screened_picks_; }
    // Verify rows level 2: multi-row picks that ran through the lanes screened head (cohorts and verify windows), and the
    // most rows one such pick screens (0 when the lanes pick is not admitted); wider ones keep the full head.
    [[nodiscard]] std::uint64_t lanes_picks() const noexcept { return lanes_picks_; }
    [[nodiscard]] unsigned lanes_pick_capacity() const noexcept {
#if defined(__HIPCC__)
        return verify_lanes_pick_ ? verify_screen_lanes() : 0U;
#else
        return 0U;
#endif
    }

    // Return the token after the last prompt input. Only that row goes through
    // the output projection. If a later chunk fails after an earlier one
    // committed, retire the session so a retry cannot append the prefix twice.
    [[nodiscard]] unsigned prefill(std::span<const unsigned> prompt, std::span<float> logits = {}) {
        backend_.programs().abandon_step_capture();  // the verify window programs stay (prewarm_window_programs)
        return append_prefill(slots_.front()->state(), prompt, true, logits);
    }

    // Pair prefill stage on a visit cut (via strix/pair/first_token.hpp
    // prefill_relay): contiguous appends run visits [first, last) only. A stage after the first finds its window's seam
    // images (the model seam at the first visit) in seam_arena(); a stage before the last leaves them there and projects no head.
    // Each window is the one-node chunk (layers::windows with prefill_tail_for), so every visit sees the same rows.
    void set_visit_range(unsigned first, unsigned last) {
        if (first >= last || last > Model::visits) throw std::invalid_argument("resident decoder: invalid visit range");
        visit_first_ = first;
        visit_last_ = last;
    }
    [[nodiscard]] unsigned prefill_tail_for(std::size_t prompt) const noexcept {
        return served_cli_route_ ? call_tail_rows(prompt) : tail_rows_;
    }
    [[nodiscard]] unsigned prefill_window(std::span<const unsigned> ids, bool pick) {
        backend_.programs().abandon_step_capture();
        auto& state = slots_.front()->state();
        validate_inputs(state, ids, {});
        if (pick && visit_last_ != Model::visits) throw std::logic_error("resident decoder: only the last stage picks");
        return append(state, ids, pick, {});
    }
    // One device running the next stage of the same window (self-cut identity): the frontier steps back over it.
    void reopen_window(unsigned rows) {
        if (visit_last_ == Model::visits) throw std::logic_error("resident decoder: the last stage ends the window");
        slots_.front()->state().reopen_last(rows);
    }
    // Device arena of the activation images (image i of a window of `rows` rows at i * rows * Model::hidden_width floats).
    [[nodiscard]] float* seam_arena() noexcept { return activations_.span().data(); }
    void synchronize() { device::native::synchronize(stream_.get()); }
    [[nodiscard]] auto stream() { return stream_.get(); }
    [[nodiscard]] unsigned committed() { return slots_.front()->state().committed(); }
    // One visit's persistent state (session::visit_state_regions at the committed frontier) to / from host bytes.
    [[nodiscard]] std::uint64_t visit_state_bytes(unsigned visit, bool live_ring_only = true) {
        if (layout_.paged() && !live_ring_only) throw std::invalid_argument("paged KV exports only live state");
        return session::visit_state_bytes(layout_, Model::schedule().at(visit), committed(), live_ring_only);
    }
    void export_visit_state(unsigned visit, std::span<std::byte> out, bool live_ring_only = true) {
        move_visit_state(visit, out.data(), out.size(), true, live_ring_only);
    }
    void import_visit_state(unsigned visit, std::span<const std::byte> in, bool live_ring_only = true) {
        move_visit_state(visit, const_cast<std::byte*>(in.data()), in.size(), false, live_ring_only);
    }
    // Self-cut identity: every KV slot of the visit (the whole ring / cache, not only the exported rows) and every
    // history row become NaN bf16 / FP32 images, so a read of a slot the relay does not carry shows as a difference.
    void poison_visit_state(unsigned visit) {
        if (layout_.paged()) throw std::logic_error("full-cache poison requires linear KV");
        const auto& layout = layout_.visit(Model::schedule().at(visit));
        auto& slot = *slots_.front();
        const auto planes = slot.planes();
        const auto history = slot.history();
        const std::size_t kv = std::size_t(layout.kv_elements());
        const std::vector<std::uint16_t> nan_kv(kv, std::uint16_t{0xffffU});
        device::native::copy(planes.keys.data() + layout.kv_offset, nan_kv.data(), kv * sizeof(std::uint16_t), device::native::host_to_device, stream_.get());
        device::native::copy(planes.values.data() + layout.kv_offset, nan_kv.data(), kv * sizeof(std::uint16_t), device::native::host_to_device, stream_.get());
        for (std::size_t s = 0; s < layout.convolution_offsets.size(); ++s) {
            const std::vector<float> nan_rows(std::size_t(layout.convolution_elements(s)), std::numeric_limits<float>::quiet_NaN());
            device::native::copy(history.data() + layout.convolution_offsets[s], nan_rows.data(), nan_rows.size() * sizeof(float),
                           device::native::host_to_device, stream_.get());
            device::native::synchronize(stream_.get());
        }
        device::native::synchronize(stream_.get());
    }

    // Prefill whose `splice` rows (e.g. the projected rows of an image) replace the looked-up rows. They pass
    // embed_norm like the token rows: the checkpoint keeps the table and proj_out rows unit-norm and puts the
    // channel profile only in the embed_norm gain. Text rows keep their arithmetic; an empty splice is prefill().
    [[nodiscard]] unsigned prefill_spliced(std::span<const unsigned> prompt, const session::EmbedSplice& splice,
                                   std::span<float> logits = {}) {
        if (splice.empty()) return prefill(prompt, logits);
        backend_.programs().abandon_step_capture();
        auto& state = slots_.front()->state();
        validate_inputs(state, prompt, logits);
        splice.validate(prompt.size(), Model::hidden_width);
        if (splice.format != session::EmbedRowFormat::bf16)
            throw std::invalid_argument("resident decoder: provided rows must be BF16");
        return state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool last) {
            // The chunk's first prompt row from the chunk itself, not from what the session committed so far.
            const auto first = static_cast<std::uint64_t>(chunk.data() - prompt.data());
            const auto part = splice.slice(first, first + chunk.size());
            return append(state, chunk, last, last ? logits : std::span<float>{}, ResidentAppendKind::prefill, {}, &part);
        }, prefill_rows_, served_cli_route_ ? call_tail_rows(prompt.size()) : tail_rows_);
    }

    [[nodiscard]] unsigned decode(unsigned token, std::span<float> logits = {}) try {
        auto& state = slots_.front()->state();
        const std::span<const unsigned> ids{&token, 1U};
        validate_inputs(state, ids, logits);
        return append(state, ids, true, logits, ResidentAppendKind::decode);
    } catch (...) {
        backend_.programs().abandon_capture();
        throw;
    }

    // Independent serving lanes. Slot 0 is also the single-session slot used by
    // prefill/decode/verify above. The opt-in mixed route adds bounded tap planes to its other slots.
    [[nodiscard]] std::uint64_t slot_bytes() const {
        const auto tap_bytes = TapPlan::elements(cohort_tap_rows_) * sizeof(std::uint16_t);
        const auto draft_bytes = cohort_tap_rows_ == 0U ? 0U : cohort_drafter_bytes_;
        return layout_.device_kv_bytes() + layout_.convolution_bytes() +
               slot_tape_elements() * sizeof(float) + tap_bytes + draft_bytes;
    }
    // slot zero's KV directory, state and taps already exist at admission.
    // Its mixed rollback scratch and per-lane drafter ring are still lazy.
    [[nodiscard]] serve::ResidentSlotFootprint slot_footprint(bool mixed) const {
        auto footprint = layout_footprint(layout_);
        const auto tape = std::max(convolution_tape_.span().size_bytes(),
                                   conv_tape_ ? conv_tape_->span().size_bytes() : 0U);
        const auto tap_bytes = TapPlan::elements(cohort_tap_rows_) * sizeof(std::uint16_t);
        footprint.first_resident += std::min(slot_tape_elements() * sizeof(float), std::uint64_t{tape}) +
                                    std::min(tap_bytes, draft_taps_.span().size_bytes());
        footprint.bytes = slot_bytes();
        if (mixed)
            footprint.bytes += layout_.convolution_bytes() +
                Model::kv_checkpoint_elements() * sizeof(std::uint16_t);
        return footprint;
    }

    [[nodiscard]] std::uint64_t slot_host_kv_bytes() const { return layout_.host_kv_bytes(); }
    // Predict the slot footprint of a held-back chunk before allocating its workspace or verify tapes.
    [[nodiscard]] static serve::ResidentSlotFootprint held_back_slot_footprint(
        unsigned max_positions, unsigned chunk, unsigned lane_rows, kv::Form form,
        unsigned kv_host_tail_rows, bool paged_kv, bool wide) {
        const auto rows = std::max(Backend::checked_chunk_rows(chunk),
                                   Backend::checked_chunk_rows(lane_rows));
        const SessionPlan layout(max_positions, rows, Model::kv_form(form, kv_host_tail_rows, paged_kv),
                                          kv_host_tail_rows, paged_kv ? Model::head_width : 0U,
                                          serve_ring_capacity(wide, kv_host_tail_rows),
                                          paged_kv ? resident_page_rows(true, form, true) : attn::kv_grouped_rows::page_rows);
        return layout_footprint(layout);
    }

    void allocate_slots(unsigned slots) {
        if (slots == 0U || slots > slot_capacity_) throw std::invalid_argument("invalid resident slot count");
        slots_.reserve(slots);
        typename Slot::PageCopy copy;
        if (paged_kv_block_rows() == attn::kv_grouped_rows::prefix_page_rows) {
            copy = [this](std::span<const std::uint8_t> source, std::span<std::uint8_t> target) {
                transfer_checkpoint([&] {
                    device::native::copy(target.data(), source.data(), source.size_bytes(),
                                         device::native::device_to_device, stream_.get());
                });
            };
        }
        while (slots_.size() < slots) {
            typename Slot::PageUpload upload;
            if (layout_.paged()) {
                auto staging = std::make_shared<ResidentUpload<std::uintptr_t>>(layout_.page_entries(), stream_.get());
                upload = [staging = std::move(staging)](std::span<const std::uintptr_t> host,
                                                       std::span<std::uintptr_t> device) {
                    staging->publish(host, device.data());
                };
            }
            slots_.push_back(std::make_unique<Slot>(layout_, std::move(upload), copy));
        }
        while (cohort_tap_rows_ != 0U && slot_draft_taps_.size() + 1U < slots_.size())
            slot_draft_taps_.push_back(std::make_unique<device::native::Buffer<std::uint16_t>>(
                TapPlan::elements(cohort_tap_rows_)));
        if (cohort_tap_rows_ != 0U) slot_sequences_.resize(slots_.size());
        bind_slot_tapes();
        if (!slot_directory_.span().empty()) publish_slot_directory();
    }

    [[nodiscard]] unsigned paged_kv_block_rows() const {
        return layout_.paged() ? layout_.page_groups().front().block_rows : 0U;
    }

    [[nodiscard]] bool supports_kv_recompute() const {
        return layout_.paged() && layout_.kv_form() == kv::Form::bf16 &&
            layout_.host_kv_elements_per_plane() == 0U && !calibrated_decode_;
    }

    void release_slot(unsigned slot) {
        // The cohort calls this after retiring any pending window on the slot.
        if (layout_.paged()) slots_.at(slot)->release_pages();
    }

    void set_cohort_draft_taps(unsigned rows, std::uint64_t drafter_bytes = 0U) {
        if (slots_.size() > 1U) throw std::logic_error("set per-slot taps before allocating slots");
        cohort_tap_rows_ = rows;
        cohort_drafter_bytes_ = drafter_bytes;
    }

    [[nodiscard]] unsigned cohort_draft_tap_rows() const noexcept { return cohort_tap_rows_; }

    void bind_speculative_round(serve::SpeculativeRoundDraft* binding) {
        if (!binding) {
            speculative_round_graph_.reset();
            speculative_round_histories_.clear();
        }
        speculative_round_draft_ = binding;
    }

    [[nodiscard]] bool prefers_device_greedy_prefix() const noexcept {
        return speculative_round_draft_ && serve::speculative_graph_lookahead_enabled();
    }


    [[nodiscard]] bool admits_resident_round_inputs(std::size_t stop_ids) const {
        return !speculative_round_allocation_failed_ && !resident_round_launch_failed_ &&
               stop_ids <= core::GreedyPrefixPass::max_stops && admits_speculative_round();
    }

    [[nodiscard]] bool admits_resident_sampled() const {
        return samples_windows_in_round() && !resident_sampled_launch_failed_ && admits_resident_round_inputs(0U);
    }

    [[nodiscard]] bool cohort_draft_ready(unsigned slot, std::uint64_t position) const {
        if (cohort_tap_rows_ == 0U || position == 0U || position > cohort_tap_rows_ || slot >= slots_.size())
            return false;
        const auto* state = slots_[slot]->active_state();
        return state && !state->poisoned() && state->committed() == position &&
               (slot != 0U || slot0_taps_complete());
    }

    [[nodiscard]] std::uint64_t slot_prefix_bytes(unsigned slot, std::uint64_t rows) {
        auto& owner = *slots_.at(slot);
        const auto* state = owner.active_state();
        if (layout_.kv_form() != kv::Form::bf16 || calibrated_decode_ || lowbit_timing_ ||
            !state || state->poisoned() || state->staged() || rows == 0U ||
            rows % attn::kv_grouped_rows::prefix_page_rows != 0U || rows != state->committed())
            return 0U;
        const auto bytes = owner.retained_page_bytes(static_cast<unsigned>(rows));
        if (bytes == 0U) return 0U;
        return session::add_cache_bytes(bytes, session::add_cache_bytes(sizeof(PrefixImage),
            owner.history().size_bytes() + prefix_taps(slot, static_cast<unsigned>(rows)).size_bytes()));
    }

    [[nodiscard]] std::unique_ptr<const CohortPrefixImage> capture_slot_prefix(unsigned slot, std::uint64_t rows) {
        if (slot_prefix_bytes(slot, rows) == 0U) return {};
        const auto frontier = static_cast<unsigned>(rows);
        auto& owner = *slots_.at(slot);
        const auto history = std::as_bytes(owner.history());
        const auto taps = std::as_bytes(prefix_taps(slot, frontier));
        auto image = std::make_unique<PrefixImage>(this, frontier, owner.capture_pages(frontier),
                                                   history.size() + taps.size());
        transfer_checkpoint([&] {
            auto* const dst = image->mutable_state.span().data();
            const auto stream = stream_.get();
            if (!history.empty())
                device::native::copy(dst, history.data(), history.size(), device::native::device_to_device, stream);
            if (!taps.empty())
                device::native::copy(dst + history.size(), taps.data(), taps.size(), device::native::device_to_device, stream);
        });
        return image;
    }

    bool restore_slot_prefix(unsigned slot, std::uint64_t rows, const CohortPrefixImage& saved) {
        const auto* image = dynamic_cast<const PrefixImage*>(&saved);
        if (!image || image->owner != this || image->frontier != rows) return false;
        auto& owner = *slots_.at(slot);
        const auto history = std::as_writable_bytes(owner.history());
        const auto taps = std::as_writable_bytes(prefix_taps(slot, image->frontier, false));
        if (history.size() + taps.size() > image->mutable_state.span().size()) return false;
        reset_slot(slot);
        owner.restore_pages(image->pages, image->frontier);
        transfer_checkpoint([&] {
            const auto* const src = image->mutable_state.span().data();
            const auto stream = stream_.get();
            if (!history.empty())
                device::native::copy(history.data(), src, history.size(), device::native::device_to_device, stream);
            if (!taps.empty())
                device::native::copy(taps.data(), src + history.size(), taps.size(), device::native::device_to_device, stream);
        });
        owner.state().adopt_checkpoint(image->frontier);
        last_logit_rows_ = 0U;
        return true;
    }

    [[nodiscard]] std::uint64_t slot_checkpoint_bytes(unsigned slot, std::uint64_t rows) {
        auto& owner = *slots_.at(slot);
        const auto* state = owner.active_state();
        if (!state || state->poisoned() || state->staged() || rows == 0U || rows > state->committed())
            return 0U;
        std::uint64_t bytes = 1U;  // slot-0 tap completeness, the tap rows themselves are append-only
        owner.visit_checkpoint_regions(static_cast<unsigned>(rows), [&](std::span<std::byte> region) {
            bytes += region.size();
        });
        return bytes;
    }

    [[nodiscard]] std::vector<std::uint8_t> capture_slot_checkpoint(unsigned slot, std::uint64_t rows) {
        const auto bytes = slot_checkpoint_bytes(slot, rows);
        if (bytes == 0U || slots_.at(slot)->state().committed() != rows) return {};
        std::vector<std::uint8_t> image(session::cache_buffer_elements<std::uint8_t>(bytes));
        image.front() = slot == 0U && slot0_taps_complete() ? 1U : 0U;
        transfer_slot_checkpoint(slot, static_cast<unsigned>(rows), [&](std::span<std::byte> region, std::size_t offset) {
            device::native::copy(image.data() + offset, region.data(), region.size(), device::native::device_to_host, stream_.get());
        });
        return image;
    }

    bool restore_slot_checkpoint(unsigned slot, std::uint64_t rows, std::span<const std::uint8_t> image) {
        if (image.empty() || image.size() != slot_checkpoint_bytes(slot, rows)) return false;
        transfer_slot_checkpoint(slot, static_cast<unsigned>(rows), [&](std::span<std::byte> region, std::size_t offset) {
            device::native::copy(region.data(), image.data() + offset, region.size(), device::native::host_to_device, stream_.get());
        });
        slots_.at(slot)->state().rewind_checkpoint(static_cast<unsigned>(rows));
        if (slot == 0U) {
            ++slot0_sequence_;
            slot0_taps_stale_ = image.front() == 0U;
        } else if (cohort_tap_rows_ != 0U) {
            ++slot_sequences_.at(slot);
        }
        last_logit_rows_ = 0U;
        return true;
    }

    // Served verify windows (serve::FixedKvCohort): set once after construction and configure_mini_decoder, before
    // the slots are allocated. On, a served lane's group may carry drafts: the window is staged on the lane's slot with
    // the command line's verify arithmetic (append, ResidentAppendKind::verify: every row on its one-row decode body), and
    // under the verify rows lever every slot binds its own convolution tape (a partial commit is copies, no replay).
    // One window is staged at a time (the decoder's one checkpoint workspace). Off: one row per lane, as before.
    // Declined (returns false) where the window rows would not run the one-row decode's target arithmetic (backend
    // lowbit_applies: a dual BF16 / low-bit image decodes and verifies on the low-bit copies, so it keeps its windows).
    bool set_slot_windows(bool enabled) {
        if (slots_.size() > 1U) throw std::logic_error("set slot windows before allocating slots");
        const bool same_target = backend_.lowbit_applies(ResidentAppendKind::decode, 1U) ==
                                 backend_.lowbit_applies(ResidentAppendKind::verify, max_verify_rows());
        slot_windows_ = enabled && max_verify_rows() > 1U && same_target;
        if (slot_windows_) {
            // The window's score and pick scratch exists before the slots are budgeted (the KV slot count reads the
            // free memory after it), not at the first window.
            if (!verify_logits_) verify_logits_.emplace(std::size_t{max_verify_rows()} * kLogitPitch);
            if (!verify_greedy_) verify_greedy_.emplace(max_verify_rows(), Model::output_vocabulary);
        } else {
            backend_.programs().invalidate_window_graphs();
            verify_greedy_.reset();  // a server without windows never stages one (the single-session route is not served)
            verify_logits_.reset();
        }
        return slot_windows_;
    }
    [[nodiscard]] std::uint32_t max_slot_window() const { return slot_windows_ ? max_verify_rows() : 1U; }
    // The staged window shares the slot appends' history checkpoint (session/kv_row_append.hpp): an eager one-row
    // append on another slot would overwrite it, so a window runs alone (serve::FixedKvCohort refuses a mixed verify).
    [[nodiscard]] bool slot_window_alone() const noexcept { return true; }

    void stage_slot_window(std::uint32_t slot, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top,
                           bool reads_scores = false) {
        if (!slot_windows_ || ids.size() < 2U || ids.size() > max_verify_rows() || top.size() != ids.size())
            throw std::invalid_argument("invalid resident served verify window");
        // The staged slot is tracked here: an idle slot holds no state to ask (device ticket t1 try 2).
        if (staged_window_) throw std::logic_error("resident served verify: one staged window at a time");
        auto& state = slots_.at(slot)->state();
        validate_inputs(state, ids, {});
        last_logit_rows_ = 0U;  // the window's score rows are not a decode_slots window
        const auto picks = std::span(verify_top_).first(ids.size());
        (void)append(state, ids, true, {}, ResidentAppendKind::verify, picks, nullptr, reads_scores);
        staged_window_ = slot;
        staged_window_score_rows_ = reads_scores ? static_cast<unsigned>(ids.size()) : 0U;
        std::ranges::copy(picks, top.begin());
    }

    void read_slot_window_logits(std::uint32_t slot, std::uint32_t row, std::span<float> output) {
        if (output.size() != Model::output_vocabulary)
            throw std::logic_error("resident decoder: invalid verify logits destination");
        read_score_row(window_score_address(slot, row), output);
    }

    void set_sampling_profile(profile::Name tier) {
        device_cdf_rows_ = Backend::kBackendHip || resident_device_cdf_candidate(tier);
        device_cdf_windows_ = device_sampled_windows_candidate(tier);
    }
    [[nodiscard]] bool samples_windows_in_round() const noexcept { return device_cdf_windows_; }
    [[nodiscard]] bool samples_rejection_windows() const noexcept { return samples_windows_in_round(); }
    [[nodiscard]] bool mixed_window_sampling_enabled() const noexcept { return samples_windows_in_round(); }
    [[nodiscard]] std::uint32_t max_mixed_score_rows() const noexcept {
        return mixed_window_scores_ ? mixed_window_score_rows_ : max_mixed_rows();
    }

    void reserve_mixed_window_scores() {
        const auto rows = std::min(max_mixed_round_rows(), spec::sampled_window_batch_max_rows);
        if (mixed_window_scores_ || !samples_windows_in_round() || rows <= max_mixed_rows()) return;
        try {
            mixed_window_scores_.emplace(std::size_t{rows} * kLogitPitch);
            mixed_window_score_rows_ = rows;
        } catch (const std::runtime_error& ex) {
            std::fprintf(stderr, "%s sampled windows: retain one physical pass (%s)\n", Model::short_name, ex.what());
        }
    }

    void sample_slot_windows(std::span<serve::CohortSampleWindow> windows, bool mixed) {
        if (!samples_windows_in_round()) return;
        if (mixed) materialize_scores();
        const auto* scores = mixed ? active_slot_scores() : verify_logits_->data();
        const auto rows = mixed ? last_logit_rows_ : staged_window_score_rows_;
        window_sampler_.template sample<std::logic_error>(windows, rows, [&](std::uint32_t row) {
            return scores + ::strix::head::logit_row_offset(row, kLogitPitch);
        }, kLogitPitch, Model::output_vocabulary, spec::sampled_window_max_rows, true, stream_.get(),
           "invalid resident sampled window score row");
    }

    std::uint32_t sample_slot_window_row(std::uint32_t slot, std::uint32_t row, TokenSampler& sampler,
                                         std::uint64_t position) {
        const auto* logits = window_score_address(slot, row);
        const bool cdf = device_cdf_windows_ && !sampler.rng_digest() &&
            sampler.options().force_reject_row == TokenSamplerOptions::forced_rejection_off;
        return sample_score_row(logits, sampler, position, cdf);
    }

    // Keeps the window's leading `keep` rows (0 discards it); `ids` are the staged window's tokens.
    void commit_slot_window(std::uint32_t slot, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        auto& state = slots_.at(slot)->state();
        if (staged_window_ != slot || !state.staged() || keep > ids.size())
            throw std::logic_error("invalid resident served verify commit");
        staged_window_.reset();
        state.commit_staged(backend_.programs(), keep, [&](unsigned kept) {
            (void)append(state, ids.first(kept), kept == 1U, {}, ResidentAppendKind::verify);
        });
    }

    // Mixed verify pass (serve::FixedKvCohort kMixed): the windows (and one-row greedy lanes) of several slots staged in
    // packed passes of at most mixed_verify_rows_ rows, each lane whole inside one pass. A pass is ONE session::stage_batch
    // over its lanes (each lane its own checkpoint images, so each keeps its own prefix at commit) and one packed forward
    // (run_batch: every row on the cohort decode body, each lane's attention and convolutions on its own state), so the
    // dense and expert weights are read once per pass for every lane's rows. Lane bits = its lone window's (the cohort
    // decode's row invariance). HIP only binds this pass with the packed decode body.
    [[nodiscard]] std::uint32_t max_mixed_rows() const noexcept {
#if defined(__HIPCC__)
        return slot_windows_ && backend_.packed_decode() ? mixed_verify_rows_ : 0U;
#else
        return slot_windows_ ? mixed_verify_rows_ : 0U;
#endif
    }
    [[nodiscard]] std::uint32_t max_mixed_round_rows() const noexcept {
        if (!backend_.packed_decode() || max_mixed_rows() == 0U) return max_mixed_rows();
        const auto window = std::min(max_slot_window(), max_mixed_rows());
        return std::max(max_mixed_rows(), serve::cohort_window_rows(slot_capacity_, window, exec::kStepMaxRows));
    }
    [[nodiscard]] bool mixed_slot_scores_supported() const noexcept {
#if defined(__HIPCC__)
        return max_mixed_rows() > 1U;
#else
        return samples_windows_in_round() && max_mixed_rows() > 1U;
#endif
    }
    [[nodiscard]] serve::CohortVerifyWork mixed_slot_work() const noexcept { return mixed_slot_work_; }
    void stage_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, bool reads_scores = false,
                         std::span<const std::span<const std::uint32_t>> stops = {}, std::span<std::uint32_t> keep = {}) {
        stage_mixed_slots(lanes, tokens, top, reads_scores, stops, keep);
    }

    void stage_resident_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<std::uint32_t> tokens,
                                  std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                  std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) {
        stage_mixed_slots(lanes, tokens, top, false, stops, keep, usable, tokens);
    }

    void stage_resident_sampled_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<std::uint32_t> tokens,
                                         std::span<std::uint32_t> top,
                                         std::span<const std::span<const std::uint32_t>> stops,
                                         std::span<std::uint32_t> usable) {
        stage_mixed_slots(lanes, tokens, top, true, stops, {}, usable, tokens);
    }

private:
    void stage_mixed_slots(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                           std::span<std::uint32_t> top, bool reads_scores,
                           std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep,
                           std::span<std::uint32_t> usable = {}, std::span<std::uint32_t> accepted = {}) {
        std::size_t total = 0;
        for (const auto& lane : lanes) {
            if (lane.rows == 0U || lane.rows > max_slot_window()) throw std::invalid_argument("invalid resident mixed lane");
            total += lane.rows;
        }
        if (!slot_windows_ || lanes.empty() || total != tokens.size() || top.size() != total ||
            total > max_mixed_round_rows())
            throw std::invalid_argument("invalid resident mixed verify");
        if (reads_scores && (!mixed_slot_scores_supported() || total > max_mixed_score_rows()))
            throw std::invalid_argument("resident mixed verify cannot retain score rows");
        const bool resident_sampled = reads_scores && !usable.empty();
        if ((!stops.empty() || !keep.empty()) &&
            (stops.size() != lanes.size() || (!resident_sampled && (reads_scores || keep.size() != lanes.size()))))
            throw std::invalid_argument("resident mixed verify needs one stop set and prefix per lane");
        if (!usable.empty() && (!speculative_round_draft_ || usable.size() != lanes.size() ||
                                accepted.size() != tokens.size() || total > max_mixed_rows() ||
                                (resident_sampled && !admits_resident_sampled())))
            throw std::invalid_argument("invalid resident draft round");
        if (staged_window_) throw std::logic_error("resident mixed verify: a window is staged");
        speculative_round_keeps_.clear();
        last_logit_rows_ = 0U;
#if !defined(__HIPCC__)
        split_score_rows_ = 0U;
#endif
        mixed_score_windows_.clear();
        retained_mixed_scores_ = reads_scores && total > max_mixed_rows();
        if (reads_scores && samples_windows_in_round()) mixed_score_windows_.assign(lanes.begin(), lanes.end());
        settle_pending_scores(false);
        pending_scores_ = {};
        ++mixed_calls_;
        mixed_rows_ += total;
        mixed_lanes_ += lanes.size();
        if (mixed_calls_ == 1U || mixed_calls_ % 64U == 0U)
            std::fprintf(stderr, "%s mixed pass calls=%llu lanes=%llu rows=%llu passes=%llu\n", Model::short_name,
                         static_cast<unsigned long long>(mixed_calls_), static_cast<unsigned long long>(mixed_lanes_),
                         static_cast<unsigned long long>(mixed_rows_), static_cast<unsigned long long>(mixed_passes_));
        mixed_slot_work_ = {};
        const auto pass_rows = max_mixed_rows();
        std::size_t lane = 0, row = 0;
        try {
            while (lane < lanes.size()) {
                std::size_t end = lane, rows = 0;
                while (end < lanes.size() && rows + lanes[end].rows <= pass_rows) rows += lanes[end++].rows;
                if (end == lane) throw std::logic_error("resident mixed window exceeds the physical pass");
                auto scores = retained_mixed_scores_
                    ? mixed_window_scores_->span().subspan(row * kLogitPitch, rows * kLogitPitch)
                    : std::span<float>{};
                mixed_pass(lanes.subspan(lane, end - lane), tokens.subspan(row, rows), top.subspan(row, rows),
                           reads_scores, stops.empty() ? stops : stops.subspan(lane, end - lane),
                           keep.empty() ? keep : keep.subspan(lane, end - lane), scores,
                           lane == 0U && end == lanes.size(), usable, accepted);
                lane = end;
                row += rows;
            }
        } catch (...) {
            if (resident_sampled) {
                try { device::native::synchronize(stream_.get()); } catch (...) {}
                speculative_round_draft_->finish_sampled_inputs(lanes, {});
            }
            try {
                commit_slot_rows(lanes, tokens, std::vector<std::uint32_t>(lanes.size()));
            } catch (...) {
                for (const auto& group : lanes)
                    if (auto* state = slots_.at(group.slot)->active_state()) state->poison();
            }
            throw;
        }
        if (reads_scores) last_logit_rows_ = static_cast<unsigned>(total);
    }
public:
    void commit_slot_rows(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep) {
        if (keep.size() != lanes.size()) throw std::logic_error("invalid resident mixed commit");
        mixed_score_windows_.clear();
        retained_mixed_scores_ = false;
        const bool tape_ready = speculative_round_keeps_.size() == lanes.size();
        if (mixed_preview_ && mixed_preview_->pending() &&
            (!tape_ready || !std::ranges::equal(keep, speculative_round_keeps_))) discard_mixed_preview();
        std::size_t row = 0;
        mixed_prefixes_.clear();
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto ids = tokens.subspan(row, lanes[i].rows);
            row += lanes[i].rows;
            auto& state = slots_.at(lanes[i].slot)->state();
            if (!state.staged()) continue;  // a pass that failed retired its lanes (poisoned): nothing staged
            if (keep[i] > ids.size()) throw std::logic_error("invalid resident mixed commit");
            mixed_prefixes_.push_back({&state, ids, keep[i]});
        }
        if (tape_ready && mixed_prefixes_.size() == lanes.size()) {
            for (std::size_t i = 0U; i < keep.size(); ++i)
                if (keep[i] != 0U && keep[i] == speculative_round_keeps_[i])
                    mixed_prefixes_[i].state->publish_resident_tape(keep[i]);
            std::erase_if(mixed_prefixes_, [](const auto& prefix) { return !prefix.state->staged(); });
        }
        speculative_round_keeps_.clear();
        AppendState::commit_staged_batch(backend_.programs(), mixed_prefixes_,
            [&](AppendState& state, std::span<const std::uint32_t> kept) {
                (void)append(state, kept, kept.size() == 1U, {}, ResidentAppendKind::verify);
            });
    }

    // Served prompt route (serve::FixedKvCohort reads it once, at its construction): emits-first (prefill_slot_first)
    // where the decoder was built with the served route lever, or while a W4A4 expert
    // class is bound (the final prompt token is then a prefill row on both entry points, so a served lane quantises
    // exactly the prompt rows of the command line); else the incumbent held-back route (prefill_slot).
    // A calibrated decode-only image (the TURBO low-bit row) takes the same form: the final prompt token is a BF16
    // prefill row on both entry points, never a compact decode row on the server alone (Model::served_prompt_emits_first).
    [[nodiscard]] bool prefill_emits_first() const noexcept {
        return Model::served_prompt_emits_first(served_cli_route_, backend_.moe_w4a4_bound(), calibrated_decode_);
    }
    // The decode expert form this decoder was built with (packed or grouped), for receipts and fixtures.
    [[nodiscard]] bool packed_decode() const noexcept { return backend_.packed_decode(); }

    // FixedKvCohort leases the decoder's one workspace. A prompt call may
    // span multiple physical chunks, each using the same scratch. Slots own
    // their KV, convolution history and verify tapes.
    [[nodiscard]] unsigned prefill_scratch_capacity() const noexcept {
        return std::max(prefill_rows_ + tail_rows_, co_forward_capacity());
    }
    [[nodiscard]] std::size_t prefill_scratch_rows(std::size_t tokens) const noexcept {
        return std::min(tokens, std::size_t{prefill_rows_ + tail_rows_});
    }
    [[nodiscard]] bool prefill_scratch_ready() const {
        // Successful prefills already synchronize before committing. This
        // fence also covers failure after queueing work, such as a slot reset
        // followed by a validation failure before the first chunk ran.
        device::native::synchronize(stream_.get());
        return true;
    }

    // Held-back served prefill (the incumbent served route): a lane's prompt rows by greedy chunks with no score row; the
    // cohort holds back the last prompt token and decodes it as the lane's first decode row.
    void prefill_slot(unsigned slot, std::span<const unsigned> ids, bool first) {
        if (first) reset_slot(slot);
        auto& state = slots_.at(slot)->state();
        validate_inputs(state, ids, {});
        (void)state.append_sequence(ids, [&](std::span<const unsigned> chunk, bool) {
            return append(state, chunk, false, {});
        }, prefill_rows_);
    }

    // Emits-first served prefill (the served route lever): a lane's prompt rows by the same chunks and per-call tail rule
    // as prefill() (the command line), the first id from the final row of the call's last chunk; its score row is
    // read_slot_logits(0) (materialized on the first read when the pick was screened). The cohort issues a whole prompt
    // as calls of whole chunks, or, beside a decoding lane, as pieces cut inside those chunks by prefill_piece_rule()
    // only, so a lane's prompt bits never depend on other lanes.
    [[nodiscard]] unsigned prefill_slot_first(unsigned slot, std::span<const unsigned> ids, bool first) {
        return prefill_slot_piece(slot, ids, first, true);
    }

    [[nodiscard]] unsigned prefill_slot_piece(unsigned slot, std::span<const unsigned> ids, bool first, bool final) {
        if (first) reset_slot(slot);
        const bool project = final || !served_cli_route_;
        last_logit_rows_ = 0U;
        const auto token = append_prefill(slots_.at(slot)->state(), ids, project);
        last_logit_rows_ = project ? 1U : 0U;
        return token;
    }
    void set_co_forward(bool enabled) {
        co_forward_enabled_ = enabled && served_cli_route_ &&
            decode_rows_ > 1U && prefill_rows_ > 1U && kv_windows_supported() && !lowbit_timing_ && !backend_.integer_prefill() &&
            !backend_.lowbit_applies(ResidentAppendKind::decode, 1U) &&
            !backend_.lowbit_applies(ResidentAppendKind::prefill, prefill_rows_);
        co_forward_decode_first_ = co_forward_enabled_ && serve::unified_token_budget_enabled();
    }

    [[nodiscard]] unsigned co_forward_capacity() const noexcept {
        if (!co_forward_enabled_) return 0U;
        return wide_serve_ && co_forward_decode_first_
            ? std::max({prefill_rows_, decode_rows_, mixed_verify_rows_}) : prefill_rows_;
    }

    [[nodiscard]] serve::ForwardPromptRows co_forward_limits() const noexcept {
        if (!co_forward_enabled_) return {};
        // A rejected draft must restore the exact prefix evaluated by this pass.
        // Taped history and the append ring let a partial commit keep it by copies.
        const auto window = co_forward_decode_first_ && slot_tape_elements() != 0U
            ? std::min(max_slot_window(), tape_rows_) : 0U;
        return {.rows = co_forward_capacity(), .lane_rows = prefill_rows_,
                .prompt_rows = std::numeric_limits<unsigned>::max(), .co_forward_rows = co_forward_capacity(),
                .members = decode_rows_, .decode_windows = false,
                .unified_verify_rows = window > 1U ? std::max(decode_rows_, mixed_verify_rows_) : 0U,
                .unified_window_rows = window, .decode_first = co_forward_decode_first_};
    }

    [[nodiscard]] bool co_forward_prompt_eligible(const serve::CohortPrefillScope& scope) const {
        return co_forward_enabled_ && (!prompt_integer_rows_ || !prompt_integer_rows_(scope.prompt_rows, scope.positions));
    }

    // One resident prefill-form layer walk. The shared binding supplies the flat
    // order and score rows. Decode windows stay staged; prompt chunks commit in
    // the same transaction. The prefill arithmetic is a FAST/TURBO candidate.
    void forward_slots_with_prompts(std::span<const serve::CohortForwardMember> members,
                                    std::span<unsigned> picks, std::size_t staged_members) {
        if (!co_forward_enabled_ || members.empty() || members.size() > decode_rows_ ||
            staged_members >= members.size() || staged_window_)
            throw std::invalid_argument("resident decoder: invalid co-forward batch");
        last_logit_rows_ = 0U;
#if !defined(__HIPCC__)
        split_score_rows_ = 0U;
#endif
        pending_scores_ = {};
        groups_.clear();
        staged_groups_.clear();
        pass_ids_.clear();
        co_forward_picks_.clear();
        for (const auto& member : members) {
            if (member.first) reset_slot(member.lane);
            auto& state = slots_.at(member.lane)->state();
            validate_inputs(state, member.tokens, {});
            if (member.scores > member.tokens.size())
                throw std::invalid_argument("resident decoder: invalid co-forward score rows");
            const ::strix::session::KvAppendChunk chunk{state.committed(), static_cast<unsigned>(member.tokens.size())};
            if (groups_.size() < staged_members) {
                stage_cohort_group(member.lane, state, chunk);
                const auto& group = staged_groups_.back();
                if (chunk.rows > 1U && !state.admits_resident_tape(chunk, group.history_checkpoint, group.kv_checkpoint))
                    throw std::logic_error("resident decoder: co-forward requires a copy-only staged prefix");
            }
            groups_.push_back({&state, chunk});
            pass_ids_.insert(pass_ids_.end(), member.tokens.begin(), member.tokens.end());
            for (std::size_t row = pass_ids_.size() - member.scores; row < pass_ids_.size(); ++row)
                co_forward_picks_.push_back(row);
            if (member.lane == 0U && cohort_tap_rows_ == 0U && !draft_taps_.span().empty()) slot0_taps_stale_ = true;
        }
        if (pass_ids_.size() > co_forward_capacity() || co_forward_picks_.size() != picks.size() ||
            picks.size() > std::max(decode_rows_, mixed_verify_rows_))
            throw std::invalid_argument("resident decoder: co-forward exceeds its workspaces");
        const auto rows = static_cast<unsigned>(pass_ids_.size());
        const auto scored = static_cast<unsigned>(picks.size());
        const auto embeddings = embeddings_.span().first(std::size_t{rows} * Model::hidden_width);
        const auto hidden = hidden_.span().first(embeddings.size());
        const auto scores = logits_.span().first(std::size_t{scored} * kLogitPitch);
        // Request-scoped prefill switches may have been left on by a standalone prompt.
        backend_.reset_prompt_operands_for_mixed_forward();
        backend_.programs().set_step_token(std::nullopt);
        Forward forward(backend_, workspace());
        const auto work = [&] {
            forward.run_batch(groups_, rows, embeddings, hidden, [&] {
                embed(pass_ids_, embeddings, rows, ResidentAppendKind::prefill);
            });
        };
        const auto head = [&] {
            if (scored == 0U) return;
            const bool batch_head = resident_batched_head_enabled();
#if !defined(__HIPCC__)
            // The explicit W8A8 tensor head takes the compact rows; otherwise the
            // reference arithmetic is batched when the switch allows it.
            const bool tensor_head = tensor_head_w8a8(scored);
            if (!tensor_head && (scored == 1U || !batch_head)) {
                for (std::size_t i = 0; i < co_forward_picks_.size(); ++i)
                    project_head(hidden.data() + co_forward_picks_[i] * Model::hidden_width,
                                 scores.subspan(i * kLogitPitch, Model::output_vocabulary), true);
                greedy_.enqueue_rows(scores, scored, kLogitPitch, stream_.get());
                return;
            }
#endif
            // Every embedding row has been consumed. Reuse its arena for the compact head input.
            const float* input = hidden.data() + co_forward_picks_.front() * Model::hidden_width;
            if (!batch_head || co_forward_picks_.back() - co_forward_picks_.front() + 1U != scored) {
                for (std::size_t first = 0U; first < scored;) {
                    auto end = first + 1U;
                    while (batch_head && end < scored && co_forward_picks_[end] == co_forward_picks_[end - 1U] + 1U) ++end;
                    device::native::copy(embeddings_.data() + first * Model::hidden_width,
                        hidden.data() + co_forward_picks_[first] * Model::hidden_width,
                        (end - first) * Model::hidden_width * sizeof(float), device::native::device_to_device, stream_.get());
                    first = end;
                }
                input = embeddings_.data();
            }
#if defined(__HIPCC__)
            project_head_rows(input, scored, scores);
#else
            if (tensor_head)
                (void)project_tensor_head(input, scored, scores, static_cast<unsigned>(kLogitPitch), true);
            else
                project_cuda_cohort_scores(input, scored, scores, true);
#endif
            greedy_.enqueue_rows(scores, scored, kLogitPitch, stream_.get());
        };
        const auto validate = [&] {
            for (std::size_t i = 0; i < picks.size(); ++i) picks[i] = checked_token(greedy_, i);
        };
        if (staged_members != 0U) {
            AppendState::stage_batch(backend_.programs(), std::span(staged_groups_), work, validate,
                                                 std::span(groups_).subspan(staged_members),
                                                 [&] { backend_.programs().finish_after(head); });
        } else {
            bool head_due = false;
            AppendState::append_batch(groups_, [&] {
                if (std::exchange(head_due, false)) backend_.programs().finish_after(head);
                else backend_.programs().finish();
            }, [&] {
                work();
                head_due = scored != 0U;
            }, validate);
        }
        last_logit_rows_ = scored;
    }

    // Grouped emits-first prefill (serve::FixedKvCohort::prefill_group, serve::plan_prefill_group): whole waiting prompts
    // run their layers as ONE work, so every dense matrix and routed expert is read once for all members' rows.
    //  - A member is exactly one solo call chunk (rows <= the call chunk, no tail rule splits it) and has more than
    //    Model::group_solo_rows rows (its solo pass takes the tile body, as the group's pass does); route class 1 = alone.
    //  - Members are packed whole, in order, into passes of at most one call chunk (Model::group_pass_members); each pass is
    //    one packed forward (the decode lanes' append_batch) of kind prefill. Each member's attention stage runs as its own
    //    solo chunk (Backend::attention_batch), its convolution histories and KV rows are its own, and its
    //    first id comes from the one-row head of its last row, the head its solo call's last chunk runs (screened pick
    //    where that one is screened, else the full softcap head + greedy), read after the pass completed.
    //  - Score row r of the call is member r's last row (read_slot_logits(r)); a screened pick defers it like a lone pick.
    //  - Refused (capacity members 0) wherever a prompt row is not the EXACT BF16 row of the solo call: a per-chunk low-bit
    //    arithmetic choice, compact prompt weights, the integer prefill class, a narrow expert image, DSpark taps, the
    //    held-back route (Model::group_refusal; the same rule on HIP and CUDA).
    // The incumbent route runs an integer prefill prompt alone (route class 2). The experimental sliced route admits
    // same-arithmetic prompts, including W4A4/IU4A4, into shared passes. Every member keeps its own state and final head row.
    void set_prompt_integer_rows(std::function<bool(std::uint64_t, std::uint64_t)> rule) {
        prompt_integer_rows_ = std::move(rule);
    }
    void set_sliced_prefill_group(bool selected,
        std::function<std::uint32_t(std::uint64_t, std::uint64_t)> arithmetic = {}) {
        sliced_prefill_group_ = selected;
        sliced_prefill_arithmetic_ = std::move(arithmetic);
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows, std::uint64_t positions = 0U) const {
        const auto shape = Model::group_route_class(rows);
        if (sliced_prefill_group_ && sliced_prefill_arithmetic_)
            return shape | (sliced_prefill_arithmetic_(rows, positions) << 2U);
        return shape | (prompt_integer_rows_ && prompt_integer_rows_(rows, positions) ? 2U : 0U);
    }
    void set_group_refuse_draft_taps(bool refuse) noexcept { group_refuse_draft_taps_ = refuse; }

    [[nodiscard]] serve::PrefillGroupCapacity prefill_group_capacity() const noexcept {
        serve::PrefillGroupCapacity capacity;
        if (const char* why = group_refusal()) {
            capacity.members = 0U;
            capacity.reason = why;
            return capacity;
        }
        const unsigned members = sliced_prefill_group_ ? std::min(decode_rows_, prefill_rows_) : decode_rows_;
        capacity.members = members;
        capacity.passes = sliced_prefill_group_ ? members : Model::group_passes;
        capacity.rows = std::uint64_t{capacity.passes} * prefill_rows_;
        capacity.member_rows = prefill_rows_;
        capacity.rejected_class_mask = sliced_prefill_group_ ? 1U : 1U | 2U;
        capacity.reason = sliced_prefill_group_ ? "sliced-prefill-rows" : "bf16-tile-rows";
        capacity.fast = sliced_prefill_group_;
        return capacity;
    }
    void prefill_group_first(std::span<const unsigned> slots, std::span<const std::span<const unsigned>> prompts,
                             std::span<unsigned> tops) {
        if (const char* why = group_refusal())
            throw std::logic_error(std::string("resident decoder: grouped prefill refused: ") + why);
        if (backend_.prefill_iu4_selected() || backend_.moe_w4a4_bound() || backend_.dense_a4w4_selected())
            throw std::logic_error("resident decoder: grouped prefill requires the BF16 prompt route");
        const std::size_t members = slots.size();
        if (members < 2U || members != prompts.size() || members != tops.size() || members > decode_rows_)
            throw std::invalid_argument("resident decoder: invalid prompt group size");
        std::vector<std::size_t> rows(members);
        for (std::size_t m = 0; m < members; ++m) {
            rows[m] = prompts[m].size();
            if (rows[m] <= Model::group_solo_rows || rows[m] > prefill_rows_)
                throw std::logic_error("resident decoder: a group member must be one solo chunk of more than the tight rows");
            if (std::ranges::find(slots.first(m), slots[m]) != slots.begin() + static_cast<std::ptrdiff_t>(m))
                throw std::invalid_argument("resident decoder: duplicate slot in a prompt group");
        }
        std::vector<serve::PrefillGroupPass> passes;
        if (sliced_prefill_group_) {
            const std::vector<unsigned> lengths(rows.begin(), rows.end());
#if defined(__HIPCC__)
            constexpr auto tile_rows = attn_core::dense::positions_per_block<AttentionProjectedPolicy>();
            passes = serve::plan_prefill_group_rows(lengths, prefill_rows_, std::min(tile_rows, prefill_rows_));
#else
            passes = serve::plan_prefill_group_rows(lengths, prefill_rows_);
#endif
        } else {
            std::size_t first = 0U;
            for (const auto count : Model::group_pass_members(rows, prefill_rows_)) {
                auto& pass = passes.emplace_back();
                pass.reserve(count);
                for (std::size_t m = first; m < first + count; ++m)
                    pass.push_back({m, 0U, static_cast<unsigned>(rows[m])});
                first += count;
            }
        }
        for (std::size_t m = 0; m < members; ++m) {
            reset_slot(slots[m]);
            validate_inputs(slots_.at(slots[m])->state(), prompts[m], {});
        }
        // The grouped passes store no DSpark taps: a slot-0 member's plane stays short for this sequence (the lone lane
        // then drafts lookup-only); a group means several live lanes, where no lane speculates.
        taps_skip_group(slots);
        last_logit_rows_ = 0U;
        pending_scores_ = {};  // every forward below rewrites hidden_ (a lone prefill drops it the same way)
        if (!group_heads_) group_heads_.emplace(std::size_t{decode_rows_} * Model::hidden_width);
        backend_.programs().set_step_token(std::nullopt);
        // The prompt head is the lone prefill's: pick_next on the call's last row, no host scores, kind prefill.
        const bool screened = !backend_.lowbit_applies(ResidentAppendKind::prefill, Model::group_solo_rows + 1U) &&
            Model::screened_pick(head_.reason, screen_.has_value(), ResidentAppendKind::prefill, true, false, false);
        const bool batch_screened = sliced_prefill_group_ && screened && members <= screen_->max_lanes();
        std::size_t shared_passes = 0U, slices = 0U;
        for (const auto& pass : passes) {
            shared_passes += pass.size() > 1U ? 1U : 0U;
            slices += pass.size();
            groups_.clear();
            pass_ids_.clear();
            unsigned total = 0;
            for (const auto& slice : pass) {
                auto& state = slots_.at(slots[slice.member])->state();
                groups_.push_back({&state, {state.committed(), slice.rows}});
                const auto ids = prompts[slice.member].subspan(slice.offset, slice.rows);
                pass_ids_.insert(pass_ids_.end(), ids.begin(), ids.end());
                total += slice.rows;
            }
            const auto embeddings = embeddings_.span().first(std::size_t{total} * Model::hidden_width);
            const auto hidden = hidden_.span().first(embeddings.size());
            backend_.set_packed_prompt_projections(sliced_prefill_group_);
            try {
                Forward forward(backend_, workspace());
                forward.append_batch(groups_, total, embeddings, hidden, [&] {
                    embed(pass_ids_, embeddings, total, ResidentAppendKind::prefill);
                }, [](ConstRows) {}, [] {});
            } catch (...) {
                backend_.set_packed_prompt_projections(false);
                backend_.programs().abandon_capture();
                throw;
            }
            backend_.set_packed_prompt_projections(false);
            std::size_t at = 0;
            for (const auto& slice : pass) {
                at += slice.rows;
                const auto m = slice.member;
                if (slice.offset + slice.rows != rows[m]) continue;
                const float* input = hidden_.data() + (at - 1U) * Model::hidden_width;
                device::native::copy(group_heads_->data() + m * Model::hidden_width, input, std::size_t{Model::hidden_width} * sizeof(float),
                               device::native::device_to_device, stream_.get());
                if (batch_screened) continue;
                if (screened) {
#if defined(__HIPCC__)
                    greedy_.enqueue_produced([&](HipGreedyRowsReply* reply) {
                        backend_.check(screen_->enqueue(input, reply, stream_.get()));
                    });
#else
                    greedy_.enqueue_produced([&](std::uint32_t* device_token) {
                        return screen_->enqueue(input, ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_token},
                                                stream_.get());
                    }, stream_.get());
#endif
                    note_screened_pick();
                } else {
                    const auto row_scores = logits_.span().subspan(
                        ::strix::head::logit_row_offset(static_cast<unsigned>(m), kLogitPitch), Model::output_vocabulary);
                    project_head(input, row_scores, true);
                    greedy_.enqueue(row_scores, stream_.get());
                }
                device::native::synchronize(stream_.get());
                tops[m] = checked_token(greedy_, 0U);
            }
        }
        if (batch_screened) {
            const auto heads = static_cast<unsigned>(members);
#if defined(__HIPCC__)
            greedy_.enqueue_produced_rows(heads, [&](HipGreedyRowsReply* replies) {
                return screen_->enqueue_lanes(group_heads_->data(), heads, Model::hidden_width, replies, stream_.get());
            });
#else
            greedy_.enqueue_produced_rows(heads, [&](std::uint32_t* device_tokens) {
                return screen_->enqueue(group_heads_->data(),
                    ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens}, stream_.get(), heads, Model::hidden_width);
            }, stream_.get());
#endif
            device::native::synchronize(stream_.get());
            for (std::size_t m = 0; m < members; ++m) {
                tops[m] = checked_token(greedy_, m);
                note_screened_pick();
            }
        }
        if (sliced_prefill_group_)
            std::cerr << Model::log_name << " prefill_batch members=" << members << " passes=" << passes.size()
                      << " shared_passes=" << shared_passes << " row_budget=" << prefill_rows_
                      << " slices=" << slices << '\n';
        last_logit_rows_ = static_cast<unsigned>(members);
        if (screened) pending_scores_ = {group_heads_->data(), static_cast<unsigned>(members), logits_.data()};
    }
    // Admitted tail capacity (serve::CohortBackend::prompt_tail_rows), the cut rule of served pieces and the first
    // chunk of one prefill call (prompt_piece_rule / prompt_call_chunk).
    [[nodiscard]] unsigned prefill_tail_rows() const noexcept { return tail_rows_; }
    // Pieces cut on the command line's route and on the held-back route of a chunk-invariant backend (CUDA,
    // Model::prefill_piece_rule); never while a bit-changing prefill row is bound (a W4A4 expert class, a calibrated or
    // narrow expert image): those prompts run whole calls.
    [[nodiscard]] serve::PromptPieceRule prefill_piece_rule() const noexcept {
#if defined(__HIPCC__)
        constexpr bool hip = true;
#else
        constexpr bool hip = false;
#endif
        if (!served_cli_route_ && (prefill_emits_first() || weight_plan_.narrow_bytes() != 0U)) return {};
        return Model::prefill_piece_rule(hip, served_cli_route_);
    }
    // The prompt chunk this decoder was built with (its row-scaled workspaces and KV rings hold it).
    [[nodiscard]] unsigned prefill_chunk_rows() const noexcept { return prefill_rows_; }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const noexcept {
        if (!served_cli_route_) return rows;  // the incumbent route: one call is one slice
        return Model::call_first_chunk(rows, prefill_rows_, call_tail_rows(static_cast<std::size_t>(rows)));
    }

#if !defined(__HIPCC__)
    [[nodiscard]] Backend& step_program_backend() noexcept { return backend_; }
    [[nodiscard]] const Weights& step_program_weights() const noexcept { return weights_; }
    [[nodiscard]] AppendState& step_program_state() noexcept { return slots_.front()->state(); }
    [[nodiscard]] ForwardWorkspace step_program_workspace() noexcept {
        return workspace();
    }
    [[nodiscard]] std::span<float> step_program_embeddings() noexcept { return embeddings_.span().first(Model::hidden_width); }
    [[nodiscard]] std::span<float> step_program_hidden() noexcept { return hidden_.span().first(Model::hidden_width); }
    // Verify window programs (Backend::try_window_graph): the device identity fixture
    // proves every stage of the captured window equal to
    // the eager verify pass for the EXACT levers; the owner (the CUDA CLI) turns them on for that profile. Off, every
    // staged verify window runs eagerly.
    void set_window_programs(bool enabled) noexcept { window_programs_ = enabled && kv_windows_supported(); }
    [[nodiscard]] bool window_programs() const noexcept { return window_programs_; }
    // Capture the verify window program of every width 2..max_verify_rows() before the first request (load time, slot 0
    // empty): the first window of a width otherwise captures inside the timed decode (+18..+28 ms per width on the RTX
    // PRO, q53), and those one-time walls steered the arbiter's probe episodes (the q53 / q60 collapses, the q62 prose
    // deficit). Each width runs one staged window of token 0 at position 0 through the program route, then the slot is
    // reset (fresh frontier, histories cleared; the prompt overwrites the rows and taps it wrote). The head form is
    // settled first as the greedy one-row decode step would settle it, so that step does not drop the programs again.
    // Returns the number of widths captured (0: programs off, graphs off, or not at load).
    unsigned prewarm_window_programs() {
#if !defined(__HIPCC__)
        auto& state = slots_.front()->state();
        if (!window_programs_ || !backend_.programs().step_graphs() || state.committed() != 0U || state.staged()) return 0U;
        const bool screened = !backend_.lowbit_applies(ResidentAppendKind::decode, 1U) &&
            Model::screened_pick(head_.reason, screen_.has_value(), ResidentAppendKind::decode, true, false, false);
        if (screened != screened_graph_) {
            backend_.programs().abandon_capture();
            screened_graph_ = screened;
        }
        const auto before = backend_.programs().window_graphs().instantiations();
        const std::array<unsigned, Model::wide_verify_rows> ids{};
        for (unsigned rows = 2U; rows <= max_verify_rows(); ++rows) {
            (void)forward_rows(ids.data(), rows, LogitRows::all);
            reset_slot(0U);
        }
        device::native::synchronize(stream_.get());
        return backend_.programs().window_graphs().instantiations() - before;
#else
        return 0U;
#endif
    }
    // Verify window programs captured over this decoder's lifetime (prewarm included): a count that does not grow during
    // a timed decode shows that no capture wall entered it.
    [[nodiscard]] unsigned window_program_captures() const noexcept {
#if !defined(__HIPCC__)
        return backend_.programs().window_graphs().instantiations();
#else
        return 0U;
#endif
    }
    // The final hidden rows of the last append (device rows, the head inputs) and the DSpark tap plane (device, every
    // position): read-only views for the window program identity fixture.
    [[nodiscard]] std::span<const float> last_hidden_rows(unsigned rows) const {
        return hidden_.span().first(std::size_t{rows} * Model::hidden_width);
    }
    [[nodiscard]] std::span<const std::uint16_t> draft_tap_plane() const noexcept { return draft_taps_.span(); }
    [[nodiscard]] std::span<float> step_program_logits() noexcept { return logits_.span().first(Model::output_vocabulary); }
    [[nodiscard]] core::ResidentGreedy& step_program_greedy() noexcept { return greedy_; }
    // The lever's screened head (nullptr: the full head) and the count of a step the program picked through it.
    [[nodiscard]] const Screen* step_program_screen() const noexcept {
        return head_.reason == HeadReason::lever && screen_ ? &*screen_ : nullptr;
    }
    void step_program_screened_pick() { note_screened_pick(); }
#endif

    void with_decode_overlap(serve::DecodeOverlap& overlap, const serve::DecodeOverlap::Forward& forward) {
        backend_.programs().with_decode_overlap(overlap, forward);
    }

    // FixedKvCohort calls this before operations that may change the live
    // slot set or borrow the forward workspace.
    void discard_plain_decode_advance() {
        if (async_decode_.pending()) ++plain_advance_discarded_;
        try {
            async_decode_.discard(stream_.get());
        } catch (...) {
            for (const auto& row : async_decode_.rows())
                if (auto* state = slots_[row.slot]->active_state()) state->poison();
            throw;
        }
        decode_advance_replay_ = {};
    }

    void discard_mixed_decode_advance() { discard_mixed_preview(); }

    void discard_decode_advance() {
        discard_plain_decode_advance();
        discard_resident_preview();
        discard_mixed_preview();
    }

    // One forward for all lanes. Every row keeps single-row decode arithmetic,
    // so a lane matches its own decode() stream. With DSpark tap capture on, a lone lane steps on its own (slot 0
    // records its taps); two or more lanes keep the one grouped forward, which stores no taps, so a slot-0 row decoded
    // inside it leaves slot 0's plane short of its frontier (taps_skip_group: slot0_taps_complete() false until the
    // slot's next sequence; the lane then drafts without the model). Stepping lanes one at a time to keep the taps
    // would cost every live lane a whole forward (C8: 8 one-row passes per round instead of one).
    // reads_scores (CohortGroup's contract, default true = read): some lane may read its final scores (read_slot_logits)
    // after this call. Only the verify rows lever's level 2 uses it: lanes whose scores nobody reads pick through the
    // lanes form of the screened head (verify_lanes_pick_), an announced read keeps the full head.
    void decode_slots(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                      bool reads_scores = true) {
        decode_slot_work_ = {};
        discard_resident_preview();
        discard_mixed_preview();
        if (async_decode_.pending()) {
            if (!reads_scores && top.size() == slots.size() && consume_decode_advance(slots, ids, top)) return;
            discard_decode_advance();
        }
#if !defined(__HIPCC__)
        split_score_rows_ = 0U;
        if (slots.size() > decode_rows_ && slot_capacity_ > decode_rows_) {
            decode_split_slots(slots, ids, top);
            return;
        }
#endif
#if defined(__HIPCC__)
        // The explicit form shares the packed passes without changing prompt admission.
        if (served_cli_route_ || explicit_packed_cohort_) {
            decode_slots_served(slots, ids, top, reads_scores);
            return;
        }
#endif
        if (slots.empty() || slots.size() != ids.size() || slots.size() != top.size() || slots.size() > decode_rows_)
            throw std::invalid_argument("resident decoder: invalid decode batch size");

        decode_slot_work_.physical_rows = decode_slot_work_.max_pass_rows = static_cast<unsigned>(slots.size());
        decode_slot_work_.passes = 1U;
#if !defined(__HIPCC__)
        decode_slot_work_.eager = 1U;
#endif
        last_logit_rows_ = 0U;
        pending_scores_ = {};  // every forward below rewrites hidden_
        groups_.clear();
        for (std::size_t row = 0; row < slots.size(); ++row) {
            auto& state = slots_.at(slots[row])->state();
            validate_inputs(state, ids.subspan(row, 1U), {});
            groups_.push_back({&state, {state.committed(), 1U}});
        }
#if !defined(__HIPCC__)
        // A cohort decode program per width (captured once, replayed for any slots and positions). The lone
        // slot-0 lane keeps its one-row step graph. The program stores no DSpark taps: with taps captured, a slot-0
        // row decoded inside it leaves slot 0's tap plane short of its frontier (slot0_taps_complete() false until
        // the slot's next sequence), so the cohort keeps its programs and slot 0 drafts without the model afterwards.
        if (!(slots.size() == 1U && slots.front() == 0U)) {
            const auto width = cohort_policy_.decode_width(static_cast<std::uint32_t>(slots.size()), decode_rows_);
            if (width != 0U) {
                taps_skip_group(slots);
                decode_cohort(slots, ids, top, width, reads_scores);
                return;
            }
        }
#endif
        if (groups_.size() == 1U) {
            top[0] = append(*groups_[0].state, ids.first(1U), true, {}, ResidentAppendKind::decode, {}, nullptr, reads_scores);
            last_logit_rows_ = async_decode_.pending() ? 0U : 1U;
            return;
        }
        taps_skip_group(slots);

        const auto rows = static_cast<unsigned>(ids.size());
        const auto embeddings = embeddings_.span().first(ids.size() * Model::hidden_width);
        const auto hidden = hidden_.span().first(embeddings.size());
        const auto logits = logits_.span().first(std::size_t{rows} * kLogitPitch);
        // Verify routing gives each packed row the decode MoE and attention arithmetic.
        const auto kind = rows <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
        // Verify rows level 2: lanes whose scores nobody reads pick through the lanes form of the EXACT screened head
        // (one plane read for the cohort, each lane with its one-row token and status). Their score rows are recomputed
        // on a read all the same (materialize_scores): the lanes' head inputs stay in hidden_.
#if defined(__HIPCC__)
        // Cohort weights follow decode admission even when the packed kernels use verify geometry.
        const bool lanes_screened = !backend_.lowbit_applies(ResidentAppendKind::decode, rows) &&
                                    verify_lanes_pick_ && !reads_scores && rows > 1U && rows <= verify_screen_lanes();
#endif
        select_lowbit_cohort(groups_, rows);
        Forward forward(backend_, workspace());
        const auto batch = [&] {
            forward.template append_batch<true>(groups_, rows, embeddings, hidden, [&] {
                embed(ids, embeddings, rows, kind, rows);
            }, [&](ConstRows output) {
#if defined(__HIPCC__)
                if (lanes_screened) {
                    greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                        return screen_->enqueue_lanes(output.data(), rows, Model::hidden_width, replies, stream_.get());
                    });
                    return;
                }
                if (!try_project_batched_head(output.data(), rows, logits) &&
                    !project_tensor_head(output.data(), rows, logits, static_cast<unsigned>(kLogitPitch), true))
                    for (unsigned row = 0; row < rows; ++row)
                        project_head(output.data() + std::size_t{row} * Model::hidden_width,
                                     logits.subspan(::strix::head::logit_row_offset(row, kLogitPitch), Model::output_vocabulary), true);
#else
                project_cuda_cohort_scores(output.data(), rows, logits, true);
#endif
                greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get());
            }, [&] {
                for (std::size_t row = 0; row < top.size(); ++row) (void)checked_token(greedy_, row);
            }, [&](auto& work) {
#if defined(__HIPCC__)
                submit_hip_cohort(slots, ids, groups_, kind, rows, rows, [&](unsigned) { work(); });
#else
                work();
#endif
            });
        };
        batch();
        for (std::size_t row = 0; row < top.size(); ++row) top[row] = greedy_.token(row);
#if defined(__HIPCC__)
        if (lanes_screened) {
            pending_scores_ = {hidden_.data(), rows, logits.data()};
            ++lanes_picks_;
        }
#endif
        last_logit_rows_ = rows;
    }

#if defined(__HIPCC__)
    // Served route lever only (decoder built with served_route; HIP): packed decode in balanced passes of at most
    // kCohortPassRows lanes, every dense row on its one-row body and the pitched rows head (project_head_rows), so a
    // lane's bits do not depend on the cohort width. The whole cohort is checked before the first pass writes;
    // serve::run_cohort_passes copies the input ids before any pass (ids and top may overlap) and publishes the picks
    // only after every pass finished: a pass that throws retires every lane of the cohort and top stays untouched.
    void decode_slots_served(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                             bool reads_scores) {
        if (slots.empty() || slots.size() != ids.size() || slots.size() != top.size() || slots.size() > decode_rows_)
            throw std::invalid_argument("resident decoder: invalid decode batch size");

        last_logit_rows_ = 0U;
        pending_scores_ = {};  // every forward below rewrites hidden_
        groups_.clear();
        for (std::size_t row = 0; row < slots.size(); ++row) {
            auto& state = slots_.at(slots[row])->state();
            validate_inputs(state, ids.subspan(row, 1U), {});
            groups_.push_back({&state, {state.committed(), 1U}});
        }
        if (groups_.size() == 1U) {
            top[0] = append(*groups_[0].state, ids, true, {}, ResidentAppendKind::decode, {}, nullptr, reads_scores);
            last_logit_rows_ = async_decode_.pending() ? 0U : 1U;
            decode_slot_work_.physical_rows = decode_slot_work_.max_pass_rows = decode_slot_work_.passes = 1U;
            return;
        }
        taps_skip_group(slots);  // the grouped passes store no taps (decode_slots)

        // Lane r's head scores land at logit row r for any pass split.
        const auto lanes = static_cast<unsigned>(ids.size());
        AppendState::require_batch(groups_);
        bool screened = false;
        const auto limit = wide_served_rows_ ? decode_rows_ : kCohortPassRows;
        ::strix::serve::run_cohort_passes(ids, top, Model::cohort_pass_cap(backend_.packed_decode(), limit),
                                          pass_ids_, pass_picks_,
                                          [&](unsigned first, unsigned rows, std::span<const unsigned> pass_ids,
                                              std::span<unsigned> picks) {
            const auto embeddings = embeddings_.span().first(std::size_t{rows} * Model::hidden_width);
            const auto hidden = hidden_.span().first(embeddings.size());
            const auto scores = logits_.span().subspan(::strix::head::logit_row_offset(first, kLogitPitch));
            const auto logits = scores.first(::strix::head::logit_rows_elements(rows, Model::output_vocabulary, kLogitPitch));
            // Verify routing gives each packed row the decode MoE and attention arithmetic.
            const auto kind = rows <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
            const auto groups = std::span<const AppendGroup>(groups_).subspan(first, rows);
            select_lowbit_cohort(groups, lanes);
            // Head (Model::served_pass_screened): a one-pass cohort whose scores nobody reads picks through the lanes
            // form of the EXACT screened head; its score rows are recomputed on a read (pending_scores_ below).
            screened = Model::served_pass_screened(served_lanes_pick_, reads_scores,
                                                 backend_.lowbit_applies(ResidentAppendKind::decode, rows), rows, lanes,
                                                 screen_ ? screen_->max_lanes() : 0U);
            Forward forward(backend_, workspace());
            auto physical_rows = rows;
            const auto pass_slots = slots.subspan(first, rows);
            const bool can_advance = !reads_scores && rows == lanes &&
                backend_.programs().cohort_step_graphs() && reserve_decode_advance(pass_slots);
            bool head_due = false;
            CohortDecodeReplay replay;
            const auto output = [this, screened, rows, hidden, scores, logits, can_advance] {
                if (screened) {
                    greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                        return screen_->enqueue_lanes(hidden.data(), rows, Model::hidden_width, replies, stream_.get());
                    }, !can_advance);
                    return;
                }
                project_head_rows(hidden.data(), rows, scores.first(std::size_t{rows} * kLogitPitch));
                greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get(), !can_advance);
            };
            AppendState::append_batch(groups, [&] {
                if (std::exchange(head_due, false)) {
                    if (replay.launch) {
                        output();
                        submit_decode_advance(
                            {greedy_.device_picks(false), replay.block, replay.table, nullptr, Model::output_vocabulary},
                            [this, replay, rows, output] {
                                replay.launch(replay.graph, stream_.get(), rows);
                                output();
                            });
                    } else if (can_advance) {
                        output();
                        queue_decode_reply(DecodeAdvance::current);
                    } else {
                        backend_.programs().finish_after(output);
                    }
                } else {
                    backend_.programs().finish();
                }
            }, [&] {
                const auto capacity = backend_.packed_decode() ? std::min(decode_rows_, kCohortPassRows) : rows;
                physical_rows = submit_hip_cohort(pass_slots, pass_ids, groups, kind, lanes, capacity, [&](unsigned width) {
                    if (width == rows) {
                        forward.run_batch(groups, rows, embeddings, hidden, [&] {
                            embed(pass_ids, embeddings, rows, kind, lanes);
                        });
                        return;
                    }
                    padded_groups_.assign(groups.begin(), groups.end());
                    padded_groups_.resize(width, groups.front());
                    const auto elements = std::size_t{width} * Model::hidden_width;
                    const auto padded_embeddings = embeddings_.span().first(elements);
                    forward.run_batch(padded_groups_, width, padded_embeddings, hidden_.span().first(elements),
                        [&] { embed(pass_ids, padded_embeddings, width, kind, lanes); });
                }, [&](auto& graphs, unsigned width) {
                    if (can_advance && width == rows) replay.bind(graphs);
                });
                head_due = true;
            }, [&] {
                if (!can_advance)
                    for (unsigned row = 0; row < rows; ++row) (void)checked_token(greedy_, row);
            });
            decode_slot_work_.physical_rows += physical_rows;
            decode_slot_work_.max_pass_rows = std::max(decode_slot_work_.max_pass_rows, physical_rows);
            ++decode_slot_work_.passes;
            if (can_advance) std::ranges::copy(async_decode_.current_tokens(), picks.begin());
            else for (unsigned row = 0; row < rows; ++row) picks[row] = greedy_.token(row);
        }, [&] {
            for (const auto& group : groups_) group.state->poison();
            last_logit_rows_ = 0U;
        });
        if (screened) {
            // The one pass's head inputs stay in hidden_ until the next forward (materialize_scores reads them).
            if (!async_decode_.pending()) pending_scores_ = {hidden_.data(), lanes, logits_.data()};
            ++lanes_picks_;
            if (served_screened_passes_++ == 0U)
                std::cerr << Model::short_name << " HIP served cohort head screened lanes=" << lanes << '\n';
        }
        last_logit_rows_ = async_decode_.pending() ? 0U : lanes;
    }
#endif

    [[nodiscard]] serve::CohortVerifyWork decode_slot_work() const noexcept { return decode_slot_work_; }
#if !defined(__HIPCC__)
    // Effective cohort program policy and the programs installed so far (receipts / effective config).
    [[nodiscard]] const exec::CohortProgramPolicy& cohort_programs() const noexcept { return cohort_policy_; }
    [[nodiscard]] const auto& cohort_graphs() const noexcept { return backend_.programs().cohort_graphs(); }
    // A cohort program of this width (padded or exact rows) has completed at least one replay (the stderr receipt's bit).
    [[nodiscard]] bool cohort_replay_completed(unsigned width) const noexcept {
        return width != 0U && width <= exec::kCohortTableMaxRows &&
               (reported_cohort_replays_.test(width - 1U) || reported_padded_cohort_replays_.test(width - 1U));
    }
    // Completed cohort program replays so far, padded (fewer lanes than the program width) or full-width: a caller reads
    // it before and after a run to witness that THIS run replayed, in the mode its lane count implies.
    [[nodiscard]] std::uint64_t cohort_replay_count(bool padded) const noexcept {
        return padded ? padded_cohort_replays_ : full_cohort_replays_;
    }
#endif

    // Final-row scores of the last decode_slots() call, exactly as the greedy pick saw them (after the
    // output softcap). Lane `row` follows the slot order of that call. Valid until the next decode_slots().
    // With DSpark taps captured, lanes outside a cohort program step one at a time (each overwrites the score row), so
    // several lanes' rows are readable only where every decode width runs a cohort program (CUDA, programs on: one
    // forward per width; a lone lane keeps its own row).
    [[nodiscard]] bool final_logits_supported() const {
        if (draft_taps_.span().empty()) return true;
#if !defined(__HIPCC__)
        if (layout_.paged()) return true;  // the eager grouped forward keeps its packed score rows
        for (unsigned lanes = 2; lanes <= decode_rows_; ++lanes)
            if (cohort_policy_.decode_width(lanes, decode_rows_) == 0U) return false;
        return true;
#else
        // Packed serving keeps all lane scores even when slot 0 captures drafter taps.
        return backend_.packed_decode() && (served_cli_route_ || explicit_packed_cohort_);
#endif
    }
    [[nodiscard]] std::uint32_t logit_width() const { return Model::output_vocabulary; }
    // The last pick was screened and its score row waits for the first score read (materialize_scores): a greedy
    // caller that never reads scores never pays the full head projection.
    [[nodiscard]] bool scores_deferred() const noexcept { return pending_scores_.rows != 0U; }
    void read_slot_logits(std::uint32_t row, std::span<float> output) {
        materialize_scores();
        if (row >= last_logit_rows_ || output.size() != Model::output_vocabulary)
            throw std::logic_error("resident decoder: no final logits for that decode lane");
        read_score_row(active_slot_scores() + ::strix::head::logit_row_offset(row, kLogitPitch), output);
    }

    [[nodiscard]] bool samples_on_device() const noexcept { return device_cdf_rows_; }
    [[nodiscard]] bool samples_policy_on_device(const TokenSamplingPolicy& policy) const {
        return device_token_sampling_enabled(policy) &&
            (samples_on_device() || samples_windows_in_round() || resident_device_single_support(policy));
    }

#if defined(__HIPCC__)
    std::uint32_t decode_sampled(std::uint32_t token, TokenSampler& sampler, std::uint64_t position) {
        (void)append(slots_.front()->state(), std::span<const unsigned>(&token, 1), true, {}, ResidentAppendKind::decode, {}, nullptr, true);
        last_logit_rows_ = 1U;
        return sample_slot_row(0U, sampler, position);
    }
#endif

    std::uint32_t sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position) {
        materialize_scores();
        if (row >= last_logit_rows_) throw std::logic_error("resident decoder: invalid sample row");
        const auto* logits = active_slot_scores() + ::strix::head::logit_row_offset(row, kLogitPitch);
        return sample_score_row(logits, sampler, position, device_cdf_rows_);
    }

    [[nodiscard]] bool samples_in_round() const {
        static const bool enabled = envcfg::flag("STRIX_SERVE_BATCH_SAMPLE_ROWS", true);
        return enabled && (device_cdf_rows_ ? !batch_sample_rows_declined_ : resident_device_exact_sampling_enabled());
    }

    void sample_slot_rows(std::span<CohortSample> samples) {
        materialize_scores();
        if (std::ranges::any_of(samples, [&](const auto& sample) {
                return sample.lane >= last_logit_rows_ || !sample.sampler;
            })) throw std::logic_error("resident decoder: invalid round sample row");
        if (!device_cdf_rows_) {
            sample_single_support_rows(samples);
            return;
        }
        std::array<DeviceSampleRow, device_sample_max_rows> scores{};
        std::array<DeviceSampleGroup, device_sample_max_rows> groups{};
        std::array<CohortSample*, device_sample_max_rows> pending{};
        for (std::size_t first = 0U; first < samples.size(); first += groups.size()) {
            std::size_t count = 0U;
            for (auto& sample : samples.subspan(first, std::min(groups.size(), samples.size() - first))) {
                if (!device_token_sampling_enabled(sample.sampler->policy()) || sample.sampler->rng_digest()) {
                    sample.token = sample_slot_row(sample.lane, *sample.sampler, sample.position);
                    continue;
                }
                scores[count] = device_score(active_slot_scores() + ::strix::head::logit_row_offset(sample.lane, kLogitPitch),
                                             sample.position);
                groups[count] = {sample.sampler, std::span(&scores[count], 1U)};
                pending[count++] = &sample;
            }
            resident_detail::NativeSampler* batch = nullptr;
            if (count > 1U && !batch_sample_rows_declined_) {
                try {
                    batch = &window_sampler_.device(Model::output_vocabulary, spec::sampled_window_max_rows);
                } catch (const std::runtime_error&) {
                    batch_sample_rows_declined_ = true;
                }
            }
            if (!batch) {
                for (auto* sample : std::span(pending).first(count))
                    sample->token = sample_slot_row(sample->lane, *sample->sampler, sample->position);
                continue;
            }
            const auto decisions = batch->decide(std::span(groups).first(count), stream_.get());
            for (std::size_t row = 0; row < count; ++row) {
                auto& sample = *pending[row];
                sample.sampler->count(decisions[row]);
                sample.token = decisions[row].token;
            }
        }
    }

    // Read-only view of one lane's device state for state digests (tests, receipts): its cache plan, K and V
    // planes, recurrent histories and committed frontier. Slots never move; the view holds no copy.
    struct SlotView {
        const SessionPlan& plan;
        session::KvRowPlanes kv;
        std::span<const float> history;
        unsigned committed;
    };
    [[nodiscard]] SlotView slot_view(unsigned slot) {
        discard_decode_advance();
        auto& owner = *slots_.at(slot);
        return {layout_, owner.planes(), owner.history(), owner.state().committed()};
    }

    [[nodiscard]] unsigned max_verify_rows() const { return std::min(max_rows_, verify_limit_); }
    // The DSpark tap rows are valid only up to the slot-0 frontier. A partial
    // verify commit replays the kept positions into the same slots.
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const {
        if (draft_taps_.span().empty()) return {};
        const auto& state = slots_.front()->state();
        if (state.poisoned()) throw std::logic_error("invalid resident resident tap frontier");
        return draft_taps_.span().first(TapPlan::elements(state.committed()));
    }
    // Every committed slot-0 row has its DSpark tap (taps captured and no slot-0 row decoded inside a grouped forward
    // or a cohort program since the slot's sequence started): the model drafter's input is complete.
    [[nodiscard]] bool slot0_taps_complete() const noexcept { return !draft_taps_.span().empty() && !slot0_taps_stale_; }
    // Sequences slot 0 has started (reset_slot(0)): a model drafter reading slot 0's taps restarts its context on a change.
    [[nodiscard]] std::uint64_t slot0_sequence() const noexcept { return slot0_sequence_; }

    [[nodiscard]] bool admits_resident_draft_verify() const {
#if defined(__HIPCC__)
        if (!verify_rows_) return false;
#endif
        return (resident_draft_window_ || backend_.programs().step_graphs()) && backend_.programs().admits_resident_window() && tape_rows_ >= 2U &&
               !slot_directory_.span().empty() && slot0_taps_complete();
    }

    [[nodiscard]] exec::ResidentDraftVerifyLease resident_draft_lease(std::uint64_t pass) const {
        return {slot0_sequence(), pass, 0U};
    }

    [[nodiscard]] std::span<const unsigned> resident_verify_flags() { return backend_.resident_verify_flags(); }

    [[nodiscard]] device::native::Stream resident_draft_stream() const { return stream_.get(); }
    [[nodiscard]] std::uint64_t resident_draft_identity() const {
        return (static_cast<std::uint64_t>(backend_.lowbit_arithmetic()) << 1U) |
               static_cast<std::uint64_t>(backend_.lowbit_chunk());
    }

    [[nodiscard]] unsigned resident_draft_context() const { return cohort_context_; }

    [[nodiscard]] bool admits_resident_draft_width(unsigned first, unsigned width) {
        auto& state = slots_.front()->state();
        return width >= 2U && width <= max_verify_rows() && first == state.committed() &&
               state.admits_resident_tape({first, width}, history_backup_.span(), kv_backup_.span());
    }

    // Check room and rollback safety at the furthest start the accepted
    // prefix can select, including a full-width acceptance.
    [[nodiscard]] bool admits_resident_preview(unsigned first, unsigned width) {
        if (!preview_kv_is_preallocated() || first >= cohort_context_ || width > (cohort_context_ - first) / 2U) return false;
        auto& state = slots_.front()->state();
        return state.admits_resident_tape({first + width, width}, history_backup_.span(), kv_backup_.span());
    }

    [[nodiscard]] bool resident_preview_pending() const noexcept { return resident_preview_; }

    void mark_resident_preview() noexcept {
        resident_preview_ = true;
        ++solo_preview_submitted_;
    }

    void adopt_resident_preview(unsigned first, unsigned width) {
        if (!resident_preview_) throw std::logic_error("resident preview has no target state");
        slots_.front()->state().adopt_resident_tape({first, width}, history_backup_.span());
        resident_preview_ = false;
        ++solo_preview_used_;
    }

    void discard_resident_preview() {
        if (!std::exchange(resident_preview_, false)) return;
        auto& slot = *slots_.front();
        const auto history = slot.history();
        try {
            device::native::copy(history.data(), history_backup_.data(), history.size_bytes(),
                                 device::native::device_to_device, stream_.get());
            device::native::synchronize(stream_.get());
        } catch (...) {
            if (auto* state = slot.active_state()) state->poison();
            throw;
        }
    }

    template <class Pass, class Submit>
    void stage_resident_draft(Pass& pass, Submit&& submit, unsigned first, unsigned width,
                              session::ResidentVerifyTransaction& transaction) {
        auto& state = slots_.front()->state();
        pending_scores_ = {};
        last_logit_rows_ = 0U;
        select_lowbit_arithmetic(ResidentAppendKind::verify, 0U, 1U, width);
        const auto elements = std::size_t{width} * Model::hidden_width;
        const auto embeddings = embeddings_.span().first(elements);
        const auto ws = workspace(&state);
        pass.bind_history(state, ws.convolution_checkpoint);
        const std::array<unsigned, exec::kResidentDraftVerifyRows> placeholder{};
        auto program = window_program(state, std::span(placeholder).first(width), width, false, false);
        if (!program) throw std::logic_error("resident verify window has no device binding");
        const typename Programs::ResidentWindowSubmit enqueue = std::forward<Submit>(submit);
        const std::function<void()> wait = [&] { pass.wait(); };
        program->resident_block = pass.target_step();
        program->resident_submit = &enqueue;
        program->resident_finish = &wait;
        program->resident_checkpoint = pass.captures_io();
        backend_.programs().set_window_program(&*program);
        struct ClearWindow {
            Programs& programs;
            ~ClearWindow() { programs.set_window_program(nullptr); }
        } clear_window{backend_.programs()};

        Forward forward(backend_, state, ws);
        forward.set_visits(visit_first_, visit_last_);
        const auto scores = pass.logits();
        transaction.submit();
        forward.append({first, width}, embeddings, hidden_.span().first(elements),
            [&](session::KvAppendChunk, ConstRows rows) {
#if defined(__HIPCC__)
                project_head_rows(rows.data(), width, scores);
#else
                project_resident_verify_head(rows.data(), width, scores);
#endif
            }, [&] {
                if (!transaction.observe(pass.reply()))
                    throw std::runtime_error("invalid device resident draft verify reply");
            }, [&] {
                if (!backend_.programs().window_capturing())
                    throw std::logic_error("resident verify requires device window metadata");
                embed({}, embeddings, width, ResidentAppendKind::verify);
            }, [&] { pass.enqueue_reply(); }, true);
    }

    void publish_resident_draft(unsigned keep) { slots_.front()->state().publish_resident_tape(keep); }

    void retire_resident_draft() noexcept {
        resident_preview_ = false;
        if (auto* state = slots_.front()->active_state()) {
            state->poison();
            state->drain_or_poison([&] { device::native::synchronize(stream_.get()); });
        }
    }

    // EngineVerifyTarget binding. All replies are validated before exposing the
    // staged rows. A caller may also request the raw scores for every row.
    Rows forward_rows(const unsigned* ids, unsigned rows, LogitRows read, std::span<float> logits = {}) {
        if (rows == 0U || rows > max_verify_rows())
            throw std::invalid_argument("invalid resident resident verify width");
        auto& state = slots_.front()->state();
        const Rows input{ids, rows};
        validate_inputs(state, input, {});
        if (!logits.empty() && logits.size() != std::size_t{rows} * Model::output_vocabulary)
            throw std::invalid_argument("invalid resident verify logits shape");
        auto top = std::span(verify_top_).first(rows);
        (void)append(state, input, true, logits, ResidentAppendKind::verify, top, nullptr, read == LogitRows::scores);
        std::ranges::copy(input, verify_ids_.begin());
        return top;
    }

    void read_top(Rows top, unsigned rows, unsigned* output) {
        if (!slots_.front()->state().staged() || top.data() != verify_top_.data() || top.size() != rows)
            throw std::logic_error("invalid resident resident verify reply");
        std::ranges::copy(top, output);
    }

    // A one-row verify window (a speculator serial step) is the plain decode step, committed at once. A drafting run may
    // bind a plain-row route (set_plain_row_route: the CUDA step program over this decoder's own state, recording the
    // DSpark taps): it takes the step unless the low-bit rows apply to it.
    [[nodiscard]] unsigned decode_committed_row(unsigned token, std::span<float> logits) {
        if (plain_row_ && (backend_.cuda_sp4_decode_bound() || !backend_.lowbit_applies(ResidentAppendKind::decode, 1U))) return plain_row_(token, logits);
        return decode(token, logits);
    }
    using PlainRowRoute = std::function<unsigned(unsigned, std::span<float>)>;
    void set_plain_row_route(PlainRowRoute route) { plain_row_ = std::move(route); }
    [[nodiscard]] bool plain_row_route() const noexcept { return static_cast<bool>(plain_row_); }
    // decode_committed_row takes the plain-row route (not a calibrated low-bit decode row).
    [[nodiscard]] bool plain_row_applies() const noexcept {
        return plain_row_ && (backend_.cuda_sp4_decode_bound() || !backend_.lowbit_applies(ResidentAppendKind::decode, 1U));
    }

    void commit(unsigned rows) {
        auto& state = slots_.front()->state();
        state.commit_staged(backend_.programs(), rows, [&](unsigned keep) {
            (void)append(state, std::span<const unsigned>(verify_ids_).first(keep), keep == 1U, {}, ResidentAppendKind::verify);
        });
    }

    // Forward and prefix commit already wait before publishing results.
    void sync() const noexcept {}

    // Scored windows (spec::EngineVerifyTarget::verify_scored): forward_rows writes every row's host scores and commit(0)
    // discards the whole staged window (KvStore::RowAppendState::commit_staged, keep 0: no replay).
    [[nodiscard]] static unsigned scored_vocab() noexcept { return Model::output_vocabulary; }

    // SCL contrast tap (strix/quality/scl_decode.hpp): head scores of the draft tap plane's row `visit` (a logical visit
    // the plane records, TapPlan; not the final row) at slot 0's last committed position, early-exited as the
    // final row is (RMS norm with norm.weight, then the softcapped head). The plane is recorded by every decode route
    // (resident step, step graph, plain-row program), so the keep path does no extra work. False without the plane or for
    // a visit it does not record. Reads committed rows only; the session state is unchanged.
    bool tap_scores(unsigned visit, std::span<float> host) {
        const auto tap = TapPlan::index(visit);
        auto& state = slots_.front()->state();
        if (tap == TapPlan::count || visit == Model::visits || draft_taps_.span().empty() ||
            state.committed() == 0U || state.staged())
            return false;
        if (host.size() != Model::output_vocabulary) throw std::invalid_argument("invalid resident tap scores shape");
        const auto stream = stream_.get();
        const auto row = draft_taps_.span().subspan(
            TapPlan::elements(state.committed() - 1U) + std::size_t{tap} * Model::hidden_width, Model::hidden_width);
        std::array<std::uint16_t, Model::hidden_width> bits{};
        device::native::copy(bits.data(), row.data(), row.size_bytes(), device::native::device_to_host, stream);
        if (tap_scale_.empty()) {
            std::array<std::uint16_t, Model::hidden_width> scale{};
            device::native::copy(scale.data(), Model::norm(weights_).data(), sizeof(scale), device::native::device_to_host,
                           stream);
            device::native::synchronize(stream);
            tap_scale_.resize(Model::hidden_width);
            for (unsigned i = 0; i < Model::hidden_width; ++i) tap_scale_[i] = numeric::bf16_bits::bf16_to_float(scale[i]);
            tap_row_.emplace(Model::hidden_width);
            tap_logits_.emplace(Model::output_vocabulary);
        }
        device::native::synchronize(stream);
        std::array<float, Model::hidden_width> x{};
        double square = 0.0;
        for (unsigned i = 0; i < Model::hidden_width; ++i) {
            x[i] = numeric::bf16_bits::bf16_to_float(bits[i]);
            square += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        const auto inverse = static_cast<float>(1.0 / std::sqrt(square / Model::hidden_width + 1e-6));
        for (unsigned i = 0; i < Model::hidden_width; ++i) x[i] = (x[i] * inverse) * tap_scale_[i];
        device::native::copy(tap_row_->data(), x.data(), sizeof(x), device::native::host_to_device, stream);
        project_head(tap_row_->data(), tap_logits_->span(), true);
        device::native::copy(host.data(), tap_logits_->data(), host.size_bytes(), device::native::device_to_host, stream);
        device::native::synchronize(stream);
        return true;
    }

    void reset_gate_session() {
        backend_.programs().reset_step_graph();
        reset_slot(0U);
        device::native::synchronize(stream_.get());
    }

    // An empty context for a new request in the same load, with a fresh load's bits: the load's own reset (slot 0's
    // committed and staged rows, histories cleared, a new tap sequence; the step graph recaptured on next use).
    // Positions, chunk capacity, levers and the tap scale cache are unchanged.
    void rewind() { reset_gate_session(); }

    void set_request_compact_weights(bool enabled) noexcept { backend_.set_request_compact_weights(enabled); }
    void set_gate_route_tap(moe::RouteTap* tap) { backend_.set_gate_route_tap(tap); }
    void set_calibration_moments(weight::calib::MomentSet* moments) { backend_.set_calibration_moments(moments); }
    void set_calibration_window(std::optional<std::size_t> window) { backend_.set_calibration_window(window); }
    void set_gate_order_null(bool enabled) { backend_.set_gate_order_null(enabled); }
    // Served held-back route (CUDA): every prefill row on the grouped tile (Backend::keep_prefill_grouped);
    // set once after construction, before any append. The command line never sets it.
    void keep_prefill_grouped() noexcept { backend_.keep_prefill_grouped(); }
    // Resolved prepared-attention round fold; set once after construction. True when the fold
    // runs (admitted on the qualified HIP target; declined elsewhere, CUDA included).
    bool set_prepared_round_fold(bool selected) { return backend_.set_prepared_round_fold(selected); }
    void set_route_prune(bool selected) { backend_.set_route_prune(selected); }
    // Resolved operand class of the FAST W4A4 expert lever (BF16 disables it); set once after
    // construction. No bool form: a bool would drop the class and run nearest@1 for mse / mse-gate-up.
    void set_moe_w4a4(moe_core::grouped_w4a4::Activations activations) { backend_.set_moe_w4a4(activations); }
    void set_wide_served_rows(bool enabled) noexcept {
        wide_served_rows_ = enabled;
        backend_.set_wide_served_rows(enabled);
    }

    void set_wide_grouped_decode(lowprec::GroupedDecodeCapability caps) { backend_.set_wide_grouped_decode(caps); }
    void enable_block_scaled_moe_decode()
        requires requires(Backend& backend) { backend.enable_block_scaled_moe_decode(); }
    {
        backend_.enable_block_scaled_moe_decode();
    }
    void set_prompt_fp8_attention(bool selected) { backend_.set_prompt_fp8_attention(selected); }
    // Bind once at load so the CUDA workspace and its tables are ready before graph capture.
    ResidentDensePolicy bind_dense_profile(profile::Name tier) {
        if (std::max({decode_rows_, mixed_verify_rows_, max_verify_rows()}) <= ResidentDensePolicy::short_rows)
            return {};
        const auto policy = ResidentDensePolicy::from_env(Model::integer_tier(tier), Backend::kBackendHip);
        backend_.bind_dense_policy(policy);
        return policy;
    }

    void set_integer_projection(IntegerSelection selection, profile::Name tier) {
        if (!selection.active()) return;
        backend_.set_integer_projection(selection, Model::integer_tier(tier));
    }
    // Resolved exact down-image lever; set once after construction. True when the image route is
    // active (HIP, qualified target); every entry point that resolves the profile passes the resolved state.
    bool set_combine_image(bool selected) { return backend_.set_combine_image(selected); }
    void set_packed_paged_attention_split(bool selected) {
        backend_.set_packed_paged_attention_split(selected);
    }
    // Resolved projected-bias attention lever; set once after construction.
    void set_attention_projected_bias(bool enabled) {
        backend_.set_attention_projected_bias(enabled && !layout_.paged() && kv_windows_supported());
    }
    // Resolved verify rows level; set once after construction, before any append.
    // Admitted on HIP when verify windows of two or more rows exist: a window's score rows take the pitched rows head
    // (project_head_rows), its attention one lanes launch set, and slot 0 records the convolution inputs of a staged
    // window (the shared session tape), so a partial commit rebuilds the histories by copies instead of replaying the
    // kept rows. Declined on CUDA (0): every window keeps the per-row incumbent. Level 2 adds the
    // lanes pick (verify_lanes_pick_): admitted on HIP when the BF16 screened head exists and its lanes form screens two
    // or more rows on this device; otherwise the effective level stays 1. Returns the effective level.
    unsigned set_verify_rows(unsigned level) {
#if defined(__HIPCC__)
        const bool effective = (level != 0U || verify_limit_ > kMaxVerifyRows) && max_verify_rows() > 1U;
        const bool lanes_pick = effective && level >= 2U && admit_lanes_pick();
        verify_lanes_pick_ = lanes_pick;
        // Served route (decode_slots_served): its cohort passes pick through the lanes form whenever the decoder has
        // its BF16 screen (the HIP binding of the screened head, on unless STRIX_SCREENED_HEAD=0), as the CUDA cohort
        // does; this lever (verify rows) governs verify windows only.
        served_lanes_pick_ = (served_cli_route_ || explicit_packed_cohort_) && (lanes_pick || admit_lanes_pick());
#else
        static_cast<void>(level);
        const bool effective = false;
        const bool lanes_pick = false;
#endif
        const auto admitted = effective ? (lanes_pick ? 2U : 1U) : 0U;
        if (effective == verify_rows_) return admitted;
        auto& slot = *slots_.front();
        if (effective) {
            if (!conv_tape_)
                conv_tape_.emplace(static_cast<std::size_t>(max_verify_rows() * slot.convolution_row_elements()));
            slot.bind_convolution_tape(conv_tape_->span(), max_verify_rows());
        } else {
            slot.bind_convolution_tape({}, 0U);
        }
        backend_.set_verify_lanes(effective);
        verify_rows_ = effective;
        return admitted;
    }
    [[nodiscard]] std::uint64_t projected_attention_dispatches() const { return backend_.projected_attention_dispatches(); }
    // Resolved A4W4 dense lever (mini_dense_a4w4 role bits; 0 = off): multi-row HIP prefill chunks run the covered
    // attention projections on their rotated images. True when active (HIP builds the images; CUDA declines).
    bool set_dense_a4w4(unsigned roles) { return backend_.set_dense_a4w4(roles); }
    [[nodiscard]] std::uint64_t gate_null_applications() const { return backend_.gate_null_applications(); }

    void prefill_gate_rows(std::span<const unsigned> prompt, std::span<float> logits) {
        backend_.programs().abandon_capture();
        settle_pending_scores(false);
        auto& state = slots_.front()->state();
        validate_inputs(state, prompt, {});
        const auto rows = logits.size() / Model::output_vocabulary;
        if (rows == 0U || rows > prompt.size() || logits.size() % Model::output_vocabulary != 0U)
            throw std::invalid_argument("invalid resident prefill gate head shape");
        const auto start = state.committed();
        const auto first_tail_row = prompt.size() - rows;
        const auto score_rows = static_cast<unsigned>(std::min<std::size_t>(prefill_rows_, rows));
        // A prefill gate normally scores one row at a time. Preserve its
        // narrow arm, and score W8A8 with the same pitched head as a live pass.
        device::native::Buffer<float> wide_scores(tensor_head_w8a8(score_rows)
            ? ::strix::head::logit_rows_elements(score_rows, Model::output_vocabulary, kLogitPitch) : 0U);
        (void)state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool /*last*/) {
            const auto first = std::size_t{state.committed() - start};
            const auto end = first + chunk.size();
            if (end <= first_tail_row) return append(state, chunk, false, {});
            const auto offset = std::max(first, first_tail_row) - first_tail_row;
            const auto count = end - std::max(first, first_tail_row);
            return append(state, chunk, false,
                          logits.subspan(offset * Model::output_vocabulary, count * Model::output_vocabulary),
                          ResidentAppendKind::prefill, {}, nullptr, false, wide_scores.span());
        }, prefill_rows_);
    }

private:
    [[nodiscard]] static constexpr session::VisitRingCapacity serve_ring_capacity(bool wide,
                                                                                unsigned host_tail_rows) {
        return wide && host_tail_rows == 0U ? session::VisitRingCapacity::dense_append
                                            : session::VisitRingCapacity::power_of_two;
    }

    [[nodiscard]] static serve::ResidentSlotFootprint layout_footprint(const SessionPlan& layout) {
        const auto full = layout.device_kv_bytes() + layout.convolution_bytes();
        const auto resident = layout.paged() ? layout.page_entries() * sizeof(std::uintptr_t) +
            layout.convolution_bytes() : full;
        return {full, resident};
    }

    friend class spec::ResidentDFlashTarget<ResidentDecoder>;
    friend class spec::ResidentDSparkTarget<ResidentDecoder>;

    [[nodiscard]] bool kv_windows_supported() const {
        return resident_kv_windows_supported(layout_.kv_form(), layout_.paged(),
                                             layout_.host_kv_elements_per_plane() != 0U);
    }

    [[nodiscard]] bool replayable_kv() const {
#if defined(__HIPCC__)
        // OFF retains the incumbent BF16 paged single-step and cohort replay.
        if (layout_.kv_form() == kv::Form::bf16 && layout_.host_kv_elements_per_plane() == 0U) return true;
#endif
        return kv_windows_supported();
    }

#if defined(__HIPCC__)
    using Slot = session::ResidentRowSlot<SessionPlan, device::native::Buffer>;
#else
    using Slot = session::ResidentRowSlot<SessionPlan, device::native::Buffer, device::native::MappedHostBuffer>;
#endif

    struct PrefixImage final : CohortPrefixImage {
        PrefixImage(const ResidentDecoder* decoder, unsigned rows, typename Slot::PageSnapshot saved,
                    std::size_t bytes)
            : owner(decoder), frontier(rows), pages(std::move(saved)), mutable_state(bytes) {}
        const ResidentDecoder* owner;
        unsigned frontier;
        typename Slot::PageSnapshot pages;
        device::native::Buffer<std::uint8_t> mutable_state;
    };

    std::span<std::uint16_t> prefix_taps(unsigned slot, unsigned rows, bool require_complete = true) {
        if (require_complete && slot == 0U && !slot0_taps_complete()) return {};
        const auto taps = slot == 0U ? draft_taps_.span() : group_draft_taps(slot);
        return taps.first(std::min(taps.size(), TapPlan::elements(rows)));
    }

    template <class Transfer>
    void transfer_checkpoint(Transfer transfer) {
        try {
            transfer();
            backend_.programs().finish();
        } catch (...) {
            try { backend_.programs().finish(); } catch (...) {}
            throw;
        }
    }

    static const void* key_lane_base(const session::KvRowPlanes& planes) {
        return planes.page_table ? static_cast<const void*>(planes.page_table) : planes.keys.data();
    }

    // Directory entry of every allocated slot (KV or page table, histories): the state::StateTable layout the
    // cohort programs read. Slots never move, so programs stay valid when slots are added.
    void publish_slot_directory() {
        slot_directory_host_.assign(std::size_t{kResidentLaneStates} * slot_capacity_, state::SlotEntry{});
        for (std::size_t slot = 0; slot < slots_.size(); ++slot) {
            const auto planes = slots_[slot]->planes();
            const auto entry = [&](std::uint32_t lane_state, const void* base, unsigned capacity) {
                slot_directory_host_[std::size_t{lane_state} * slot_capacity_ + slot] = {
                    reinterpret_cast<std::uint64_t>(base), 0U, 0U, capacity, 0U};
            };
            entry(kResidentLaneKeys, key_lane_base(planes), cohort_context_);
            entry(kResidentLaneValues, planes.values.data(), cohort_context_);
            entry(kResidentLaneHistory, slots_[slot]->history().data(), cohort_context_);
            const auto taps = group_draft_taps(static_cast<unsigned>(slot));
            if (!taps.empty())
                entry(kResidentLaneDraftTaps, taps.data(), static_cast<unsigned>(taps.size() / TapPlan::width));
            // The slot's convolution tape (staged windows of a mixed step record their inputs there); 0 = none bound.
            if (const auto* tape = slots_[slot]->convolution_tape_data()) entry(kResidentLaneTape, tape, cohort_context_);
        }
        if (layout_.paged()) {
            if (!slot_directory_upload_) slot_directory_upload_.emplace(slot_directory_.span().size(), stream_.get());
            slot_directory_upload_->publish(slot_directory_host_, slot_directory_.data());
            return;
        }
        device::native::copy(slot_directory_.data(), slot_directory_host_.data(),
                       slot_directory_host_.size() * sizeof(state::SlotEntry), device::native::host_to_device, stream_.get());
        device::native::synchronize(stream_.get());
    }

    [[nodiscard]] ResidentCohortLanes cohort_lanes(unsigned slot, std::uint32_t width,
                                              const exec::CohortTableRow* table = nullptr,
                                              const exec::StepBlock* step = nullptr) {
        auto& owner = *slots_.at(slot);
        const auto planes = owner.planes();
        const auto view = table ? exec::cohort_table_lane_view(table, slot_directory_.data(), slot_capacity_, width)
                                : exec::step_lane_view(step ? step : backend_.programs().cohort_block(), slot_directory_.data(),
                                                       slot_capacity_, width);
        return {.lanes = view,
                .base = {reinterpret_cast<std::uintptr_t>(key_lane_base(planes)),
                         reinterpret_cast<std::uintptr_t>(planes.values.data()),
                         reinterpret_cast<std::uintptr_t>(owner.history().data())},
                .table = table};
    }

#if defined(__HIPCC__)
    template <class Work, class BindReplay = std::nullptr_t>
    unsigned submit_hip_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids,
                               std::span<const AppendGroup> groups, ResidentAppendKind kind,
                               unsigned cohort_width, unsigned capacity, Work&& work, BindReplay bind_replay = nullptr) {
        const auto rows = static_cast<unsigned>(slots.size());
        const bool stable = hip_eager_lanes_ && rows > 1U && backend_.programs().admits_eager_lanes();
        if (!stable) {
            work(rows);
            ++decode_slot_work_.eager;
            return rows;
        }

        cohort_lanes_.clear();
        for (unsigned row = 0; row < rows; ++row)
            cohort_lanes_.push_back({slots[row], groups[row].state->committed(), ids[row]});
        const auto slot_count = static_cast<std::uint32_t>(slots_.size());
        auto width = cohort_policy_.decode_width(rows, capacity);
        if (kind == ResidentAppendKind::verify && width > kMaxVerifyRows) width = rows;
        bool ran = false;
        if (width != 0U && backend_.programs().cohort_step_graphs()) {
            backend_.prepare_route(width, kind, cohort_width);
            const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::decode,
                .layout = static_cast<std::uint64_t>(kind), .format = static_cast<std::uint64_t>(backend_.lowbit_chunk())};
            const auto launch = [&](auto& graphs, const auto& input) {
                const auto before = graphs.instantiations();
                const auto program = [&] { work(width); };
                const auto bind = [&] {
                    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(input)>, exec::CohortTableSubmission>)
                        return cohort_lanes(slots.front(), width, graphs.block());
                    else
                        return cohort_lanes(slots.front(), width);
                };
                ran = backend_.programs().try_bound_cohort_graph(graphs, true, input, bind, program, key);
                if (ran) {
                    if (graphs.instantiations() != before) ++decode_slot_work_.captures;
                    else ++decode_slot_work_.replays;
                    if constexpr (!std::is_same_v<BindReplay, std::nullptr_t>)
                        bind_replay(graphs, width);
                }
            };
            if (width > exec::kStepMaskRows) {
                cohort_table_.resize(width);
                const auto input = exec::fill_cohort_decode_table(cohort_table_, cohort_lanes_, slot_count,
                                                                 cohort_context_);
                auto& graphs = backend_.programs().wide_cohort_graphs(decode_rows_);
                launch(graphs, input);
            } else {
                const auto input = exec::make_cohort_step(cohort_lanes_, width, slot_count, cohort_context_);
                launch(backend_.programs().decode_cohort_graphs(), input);
            }
        }
        if (!ran) {
            const auto eager = [&] { work(rows); };
            if (rows <= exec::kStepMaskRows) {
                const auto input = exec::make_cohort_step(cohort_lanes_, rows, slot_count, cohort_context_);
                backend_.programs().run_eager_lanes(input, cohort_lanes(slots.front(), rows), eager);
            } else {
                eager();
            }
            ++decode_slot_work_.eager;
        }
        if ((served_cli_route_ || explicit_packed_cohort_) && served_lane_passes_++ == 0U)
            std::cerr << Model::short_name << " HIP served cohort lanes rows=" << rows << '\n';
        return ran ? width : rows;
    }
#endif

#if !defined(__HIPCC__)
    // Split a wide logical round using the existing one-pass body. Save full score rows in logical lane order.
    void decode_split_slots(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top) {
        if (slots.size() > slot_capacity_ || slots.size() != ids.size() || slots.size() != top.size())
            throw std::invalid_argument("invalid split cohort dimensions");
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (std::ranges::find(slots.first(i), slots[i]) != slots.first(i).end())
                throw std::invalid_argument("duplicate slot in split cohort");
            validate_inputs(slots_.at(slots[i])->state(), ids.subspan(i, 1U), {});
        }
        serve::CohortVerifyWork total_work;
        ::strix::serve::run_cohort_passes(ids, top, decode_rows_, pass_ids_, pass_picks_,
            [&](unsigned first, unsigned rows, std::span<const unsigned> pass_ids, std::span<unsigned> picks) {
                decode_slots(slots.subspan(first, rows), pass_ids, picks, true);
                total_work.physical_rows += decode_slot_work_.physical_rows;
                total_work.passes += decode_slot_work_.passes;
                total_work.captures += decode_slot_work_.captures;
                total_work.replays += decode_slot_work_.replays;
                total_work.eager += decode_slot_work_.eager;
                total_work.max_pass_rows = std::max(total_work.max_pass_rows, decode_slot_work_.max_pass_rows);
                total_work.h2d_bytes += decode_slot_work_.h2d_bytes;
                total_work.d2h_bytes += decode_slot_work_.d2h_bytes;
                total_work.d2d_bytes += std::size_t{rows} * kLogitPitch * sizeof(float);
                device::native::copy(split_scores_.data() + ::strix::head::logit_row_offset(first, kLogitPitch),
                               logits_.data(), std::size_t{rows} * kLogitPitch * sizeof(float),
                               device::native::device_to_device, stream_.get());
                device::native::synchronize(stream_.get());
            }, [&] {
                for (const auto slot : slots) slots_[slot]->state().poison();
                last_logit_rows_ = 0U;
            });
        decode_slot_work_ = total_work;
        last_logit_rows_ = split_score_rows_ = static_cast<unsigned>(slots.size());
    }
#endif

    // The window program of a staged verify window on `state`: block row r = (id r, position committed + r, the
    // state's slot), every row valid (each stores its own KV row on the sequence's caches). Empty when the window is
    // outside the lanes form (one row, more rows than a lanes launch) or its slot has no directory entry.
    [[nodiscard]] std::optional<WindowProgram> window_program(const AppendState& state,
                                                              std::span<const unsigned> ids, unsigned pick_rows,
                                                              bool lanes_screened, bool screened) {
        const auto rows = static_cast<std::uint32_t>(ids.size());
        if (slot_directory_.span().empty() || rows > attn::lanes::kMaxPreparedBf16Lanes || rows > exec::kStepMaxRows)
            return std::nullopt;
        std::uint32_t slot = 0;
        while (slot < slots_.size() && slots_[slot]->active_state() != &state) ++slot;
        if (slot >= slots_.size()) return std::nullopt;
        // The resident convolution and head are bound at the exact physical width.
        const auto key = exec::verify_program_key({}, rows);
        WindowProgram program{};
        program.block = exec::verify_program_step(key, ids, state.committed(), slot,
                                                session::LinearVerifyRows::inclusive_valid);
        auto& owner = *slots_[slot];
        program.binding = {owner.history().data(), state.convolution_tape_data(), workspace(&state).draft_taps.data(),
                           state.convolution_tape_rows(), pick_rows, lanes_screened, screened, false, false};
        const auto planes = owner.planes();
        program.lanes.lanes.entries = slot_directory_.data();
        program.lanes.lanes.slots = slot_capacity_;
        program.lanes.base = {reinterpret_cast<std::uintptr_t>(key_lane_base(planes)),
                              reinterpret_cast<std::uintptr_t>(planes.values.data()),
                              reinterpret_cast<std::uintptr_t>(owner.history().data())};
        return program;
    }

#if !defined(__HIPCC__)
    // The device descriptor supplies each embedding ID. Padding reads ID 0.
    void embed_lanes(MutableRows output, unsigned rows, ResidentAppendKind kind,
                     const exec::StepBlock* block = nullptr, const exec::CohortTableRow* row_table = nullptr, unsigned cohort_width = 0U) {
        const auto table = Model::embed(weights_);
        const auto gain = Model::embed_norm(weights_);
        backend_.start_chunk(rows, kind, cohort_width);
        if (row_table) {
            backend_.check(cuda::core::step_inputs::enqueue_cohort_tokens(row_table, rows, lane_ids_.data(), stream_.get()));
        } else {
            backend_.check(cuda::core::step_inputs::enqueue(block ? block : backend_.programs().cohort_block(),
                cuda::core::step_inputs::Linear{{lane_anchor_.data(), lane_ids_.data()}}, stream_.get()));
        }
        backend_.check(Model::embed_cuda(table.data(), gain.data(), lane_ids_.data(), output.data(), rows,
                                                    stream_.get()));
    }

    // One cohort decode step through the program of `width` (R = slots.size() <= width lanes; rows past R
    // are padding that repeats lane 0 and writes no state). The head runs on the R real rows.
    // Output capture is available for unpadded programs. When the program declines, the
    // same transaction runs the incumbent eager forward for the R lanes. Each lane's bits are those of its
    // eager row (lane stages: shared EXACT lane forms; row-wise stages: batch invariant).
    void decode_cohort(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top,
                       std::uint32_t width, bool reads_scores) {
        const auto rows = static_cast<unsigned>(slots.size());
        pending_scores_ = {};  // the cohort rewrites hidden_ and every score row it describes (last_logit_rows_)
        // Verify routing gives each packed row the decode MoE and attention arithmetic.
        const auto kind_of = [](unsigned count) {
            return count <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
        };
        backend_.prepare_route(width, kind_of(width));
        // A cohort whose scores nobody reads picks every lane through the lanes form of the EXACT screened head when the
        // screened-head lever built its plane (cuda/core/head_screened.cuh: lane l is bitwise the R=1 head of its row, the
        // incumbent full-head token and status): the plane is read once for the cohort instead of the full BF16 head
        // once per lane. The score rows stay deferred (pending_scores_) and are projected from hidden_ only on a
        // read (materialize_scores), as after the one-row screened pick. A compact head keeps its own full head.
        const bool lanes_screened = Model::cohort_lanes_screened(
            reads_scores, screen_.has_value(), head_.reason, rows,
            screen_ ? exec::kCohortTableMaxRows : 0U,
            backend_.cuda_sp4_decode_bound() || (weights_.compact_head_bound() && backend_.lowbit_chunk()));
        cohort_lanes_.clear();
        for (unsigned row = 0; row < rows; ++row)
            cohort_lanes_.push_back({slots[row], groups_[row].state->committed(), ids[row]});
        const auto logits = logits_.span().first(std::size_t{rows} * kLogitPitch);
        Forward forward(backend_, workspace());
        const bool can_advance = !reads_scores && rows == width && reserve_decode_advance(slots);
        const bool capture_output = cohort_policy_.capture_output && rows == width;
        const auto epilogue = capture_output && lanes_screened ? exec::CohortEpilogue::picks
                                                             : exec::CohortEpilogue::scores;
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::decode,
            .epilogue = epilogue, .format = static_cast<std::uint64_t>(backend_.lowbit_chunk()),
            .profile = static_cast<std::uint64_t>(can_advance && capture_output), .capture_output = capture_output};
        const auto output = [this, lanes_screened, rows, logits, can_advance] {
            if (lanes_screened) {
                greedy_.enqueue_produced_rows(rows, [&](std::uint32_t* device_tokens) {
                    for (unsigned first = 0; first < rows; first += screen_->max_lanes()) {
                        const auto status = screen_->enqueue(hidden_.data() + std::size_t{first} * Model::hidden_width,
                            ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens + first}, stream_.get(),
                            std::min(rows - first, screen_->max_lanes()), Model::hidden_width);
                        if (status != cudaSuccess) return status;
                    }
                    return cudaSuccess;
                }, stream_.get(), !can_advance);
                return;
            }
            project_cuda_cohort_scores(hidden_.data(), rows, logits, false);
            greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get(), !can_advance);
        };
        bool launched = false, replayed = false, dedicated_reply = false;
        std::size_t graph_nodes = 0U, descriptor_bytes = 0U;
        const auto submit = [&](auto& graphs, const auto& input) {
            using Input = std::remove_cvref_t<decltype(input)>;
            const auto table = [&]() -> const exec::CohortTableRow* {
                if constexpr (std::is_same_v<Input, exec::CohortTableSubmission>) return graphs.block();
                return nullptr;
            };
            const auto captures = graphs.instantiations();
            const bool had_failed = graphs.policy().failed(width);
            bool head_due = false;
            AppendState::append_batch(groups_, [&] {
                if (can_advance && (launched || head_due) && !dedicated_reply) {
                    dedicated_reply = true;
                    const bool run_head = std::exchange(head_due, false);
                    if (run_head) output();
                    if (launched) {
                        CohortDecodeReplay replay;
                        replay.bind(graphs);
                        submit_decode_advance(
                            {greedy_.device_picks(false), replay.block, replay.table, nullptr, Model::output_vocabulary},
                            [this, replay, rows, run_head, output] {
                                replay.launch(replay.graph, stream_.get(), rows);
                                if (run_head) output();
                            });
                    } else {
                        queue_decode_reply(DecodeAdvance::current);
                    }
                    return;
                }
                if (std::exchange(head_due, false)) backend_.programs().finish_after(output);
                else backend_.programs().finish();
            }, [&] {
                const auto program_rows = std::size_t{width} * Model::hidden_width;
                const auto program = [&] {
                    padded_groups_.assign(groups_.begin(), groups_.end());
                    padded_groups_.resize(width, groups_.front());
                    forward.run_batch(padded_groups_, width, embeddings_.span().first(program_rows),
                                      hidden_.span().first(program_rows), [&] {
                        embed_lanes(embeddings_.span().first(program_rows), width, kind_of(width), nullptr, table());
                    });
                    if (capture_output) output();
                };
                launched = backend_.programs().try_bound_cohort_graph(graphs, cohort_policy_.enabled, input, [&] {
                    return cohort_lanes(slots.front(), width, table());
                }, program, key);
                if (!launched) {
                    if (!had_failed && graphs.policy().failed(width)) {
                        profile::record_decline({"serve-cohort-graph", "capture", "eager", profile::DeclineOrigin::backend,
                            "model=" + std::string(Model::model_id) + " width=" + std::to_string(width),
                            "could not capture the forward program"}, std::cerr);
                        std::fprintf(stderr, "%s CUDA cohort width=%u capture=declined fallback=eager\n",
                                     Model::short_name, width);
                    }
                    const auto eager_rows = std::size_t{rows} * Model::hidden_width;
                    forward.run_batch(groups_, rows, embeddings_.span().first(eager_rows), hidden_.span().first(eager_rows),
                                      [&] { embed(ids, embeddings_.span().first(eager_rows), rows, kind_of(rows)); });
                }
                if (!launched || !capture_output) head_due = true;
                else greedy_.replayed(rows);
            }, [&] {
                if (!dedicated_reply)
                    for (std::size_t row = 0; row < top.size(); ++row) (void)checked_token(greedy_, row);
            });
            if (launched) {
                replayed = graphs.instantiations() == captures;
                graph_nodes = graphs.nodes(width);
                if constexpr (std::is_same_v<Input, exec::CohortTableSubmission>)
                    descriptor_bytes = input.rows.size_bytes();
                else
                    descriptor_bytes = exec::step_block_bytes(input.h.rows);
            }
        };
        const auto slots_used = static_cast<std::uint32_t>(slots_.size());
        if (width > exec::kStepMaskRows) {
            cohort_table_.resize(width);
            const auto table = exec::fill_cohort_decode_table(cohort_table_, cohort_lanes_, slots_used,
                                                              cohort_context_);
            submit(backend_.programs().wide_cohort_graphs(decode_rows_), table);
        } else {
            const auto block = exec::make_cohort_step(cohort_lanes_, width, slots_used, cohort_context_);
            submit(backend_.programs().decode_cohort_graphs(), block);
        }
        if (lanes_screened) {
            pending_scores_ = {hidden_.data(), rows, logits.data()};
            if (lanes_picks_++ == 0U)
                std::fprintf(stderr, "%s CUDA cohort head screened lanes=%u max_lanes=%u\n", Model::short_name, rows,
                             screen_->max_lanes());
        }
        const auto pass_rows = launched ? width : rows;
        decode_slot_work_ = {pass_rows, 1U, launched && !replayed ? 1U : 0U, replayed ? 1U : 0U,
                             launched ? 0U : 1U, descriptor_bytes,
                             std::size_t{rows} * sizeof(std::uint32_t), 0U, pass_rows};
        if (replayed) {
            ++(rows < width ? padded_cohort_replays_ : full_cohort_replays_);
            auto& reported = rows < width ? reported_padded_cohort_replays_ : reported_cohort_replays_;
            if (!reported.test(width - 1U)) {
                reported.set(width - 1U);
                std::fprintf(stderr, "%s CUDA cohort width=%u replay=complete rows=%u nodes=%zu\n", Model::short_name,
                             width, rows, graph_nodes);
            }
        }
        if (dedicated_reply) std::ranges::copy(async_decode_.current_tokens(), top.begin());
        else for (std::size_t row = 0; row < top.size(); ++row) top[row] = greedy_.token(row);
        last_logit_rows_ = async_decode_.pending() ? 0U : rows;
        if (async_decode_.pending()) pending_scores_ = {};
    }
#endif

    template <class Transfer>
    void transfer_slot_checkpoint(unsigned slot, unsigned rows, Transfer transfer) {
        std::size_t offset = 1U;
        transfer_checkpoint([&] {
            slots_.at(slot)->visit_checkpoint_regions(rows, [&](std::span<std::byte> region) {
                transfer(region, offset);
                offset += region.size();
            });
        });
    }

    void reset_slot(unsigned slot) {
        if (slot == 0U) {  // a fresh sequence: its taps are written from row 0
            slot0_taps_stale_ = false;
            ++slot0_sequence_;
        } else if (cohort_tap_rows_ != 0U) {
            ++slot_sequences_.at(slot);
        }
        // KV visibility is determined by the fresh frontier. No old row is read.
        slots_.at(slot)->reset([&](std::span<float> history) {
            device::native::clear(history.data(), history.size_bytes(), stream_.get());
        });
    }

    [[nodiscard]] ForwardWorkspace workspace(const AppendState* state = nullptr) {
        const auto taps = state ? bound_draft_taps(state) : std::span<std::uint16_t>{};
        ForwardWorkspace work{activations_.span(), history_backup_.span(), kv_backup_.span(),
            taps, !taps.empty() && taps.data() != draft_taps_.data()};
        if (cohort_tap_rows_ != 0U) {
            work.tap_owner = this;
            work.resolve_taps = [](void* owner, const AppendState* member) {
                return static_cast<ResidentDecoder*>(owner)->bound_draft_taps(member);
            };
        }
        return work;
    }

    void select_lowbit_arithmetic(ResidentAppendKind kind, std::uint64_t context, unsigned lanes, unsigned rows) {
        if (!lowbit_timing_) return;
        const auto phase = kind == ResidentAppendKind::prefill ? profile::Phase::prefill : profile::Phase::decode;
        const std::string route = " packed=" + std::to_string(backend_.packed_decode()) +
            " tail=" + std::to_string(tail_rows_) + " served=" + std::to_string(served_cli_route_) +
            " graphs=" + std::to_string(backend_.programs().step_graphs());
        backend_.set_lowbit_arithmetic(lowbit_timing_->select(phase, context, lanes, rows, prefill_rows_, route));
    }

    void select_lowbit_cohort(std::span<const AppendGroup> groups, unsigned lanes) {
        if (!lowbit_timing_) return;
        const auto context = groups.front().state->committed();
        const bool uniform = std::ranges::all_of(groups, [context](const auto& group) {
            return group.state->committed() == context;
        });
        select_lowbit_arithmetic(ResidentAppendKind::decode, uniform ? context + 1U : 0U,
                                 lanes, static_cast<unsigned>(groups.size()));
    }

    [[nodiscard]] static unsigned checked_pick(unsigned selected) {
        if (selected >= Model::output_vocabulary) throw std::runtime_error("resident decoder: non-finite output logits");
        return selected;
    }

    [[nodiscard]] static unsigned checked_token(const core::ResidentGreedy& greedy, std::size_t row) {
        return checked_pick(greedy.token(row));
    }

    // A replayable graph can use paged KV. A tentative successor needs its
    // writes to be preallocated before the host reserves that next frontier.
    [[nodiscard]] bool preview_kv_is_preallocated() const {
        return !layout_.paged() && layout_.kv_form() == kv::Form::bf16 &&
            layout_.host_kv_elements_per_plane() == 0U;
    }

    [[nodiscard]] bool decode_advance_position(unsigned position) const {
        if (!layout_.admits(position, 1U)) return false;
        const session::KvAppendChunk chunk{position, 1U};
        for (const auto visit : SessionPlan::visits())
            if (session::overwrites_committed_row(layout_.visit(visit), chunk)) return false;
        return true;
    }

    [[nodiscard]] bool reserve_decode_advance(std::span<const unsigned> slots) {
        if (!backend_.programs().advances_greedy() || !preview_kv_is_preallocated() || calibrated_decode_ || lowbit_timing_ ||
            !draft_taps_.span().empty() || cohort_tap_rows_ != 0U || speculative_round_draft_) return false;
        async_rows_.clear();
        for (const auto slot : slots) {
            auto& owner = *slots_.at(slot);
            const auto position = owner.state().committed() + 1U;
            if (!decode_advance_position(position)) return false;
            async_rows_.push_back({slot, position, owner.history()});
        }
        if (!async_decode_.reserve(async_rows_, backend_.programs().decode_status_capacity())) return false;
        try {
            greedy_.reserve_device_only();
        } catch (const std::exception&) {
            return false;
        }
        return true;
    }

    enum class DecodeAdvance { current, submit, roll };
    using DecodeAdvanceInput = AdvanceDecodeRows<core::ResidentGreedy::DevicePicks>;

    template <class Replay>
    void submit_decode_advance(const DecodeAdvanceInput& input, Replay replay) {
        decode_advance_replay_ = [this, input, replay] {
            device::native::check(core::pointwise::elements(async_decode_.rows().size(), input, stream_.get()),
                                  "prepare device decode rows");
            replay();
            backend_.programs().prepare_overlap();
        };
        queue_decode_reply(DecodeAdvance::submit);
    }

    void queue_decode_reply(DecodeAdvance action) {
        backend_.programs().publish_and_advance([&](auto flags, const unsigned* auxiliary) {
            const auto validate = [&](std::span<const unsigned> status, unsigned failure) {
                backend_.programs().validate_decode_status(status, failure);
            };
            const auto picks = greedy_.device_picks(false);
            switch (action) {
                case DecodeAdvance::current:
                    backend_.programs().prepare_overlap();
                    async_decode_.read_current(stream_.get(), picks, flags, auxiliary, validate);
                    break;
                case DecodeAdvance::submit:
                    async_decode_.submit(stream_.get(), picks, flags, auxiliary, decode_advance_replay_, validate);
                    break;
                case DecodeAdvance::roll:
                    async_decode_.advance(stream_.get(), picks, flags, auxiliary, decode_advance_replay_, validate);
                    break;
            }
        });
        if (action != DecodeAdvance::current) ++plain_advance_submitted_;
        try {
            for (const auto pick : async_decode_.current_tokens()) (void)checked_pick(pick);
        } catch (...) {
            discard_plain_decode_advance();
            throw;
        }
    }

    bool consume_decode_advance(std::span<const unsigned> slots, std::span<const unsigned> ids, std::span<unsigned> top) {
        if (!async_decode_.matches(slots, ids)) return false;
        groups_.clear();
        for (const auto& row : async_decode_.rows()) {
            auto& state = slots_[row.slot]->state();
            if (state.committed() != row.position) return false;
            groups_.push_back({&state, {row.position, 1U}});
        }
        // Only this append transaction publishes the successor. A changed
        // schedule discards it before using the workspace or slot histories.
        bool roll = decode_advance_replay_ && backend_.programs().advances_greedy() &&
            std::ranges::all_of(async_decode_.rows(), [&](const auto& row) {
                return decode_advance_position(row.position + 1U);
            });
        try {
            AppendState::append_batch(groups_, [&] {
                if (!async_decode_.pending()) return;
                if (std::exchange(roll, false)) {
                    queue_decode_reply(DecodeAdvance::roll);
                    std::ranges::copy(async_decode_.current_tokens(), top.begin());
                } else {
                    async_decode_.receive(top, [&](std::span<const unsigned> status, unsigned failure) {
                        backend_.programs().validate_decode_status(status, failure);
                    });
                    decode_advance_replay_ = {};
                }
            }, [] {}, [&] {
                for (const auto pick : top) (void)checked_pick(pick);
            });
        } catch (...) {
            discard_plain_decode_advance();
            throw;
        }
        pending_scores_ = {};
        last_logit_rows_ = 0U;
#if !defined(__HIPCC__)
        split_score_rows_ = 0U;
#endif
        const auto rows = static_cast<unsigned>(top.size());
        decode_slot_work_ = {rows, 1U, 0U, 1U, 0U, 0U, top.size_bytes(), 0U, rows};
        ++plain_advance_used_;
        return true;
    }

    void embed(std::span<const unsigned> ids, MutableRows output, unsigned rows, ResidentAppendKind kind,
               unsigned decode_cohort_width = 0U) {
        const auto table = Model::embed(weights_);
        const auto gain = Model::embed_norm(weights_);
        // During a step-graph capture the token comes from the device descriptor.
        const auto* step = backend_.programs().capture_descriptor();
        backend_.start_chunk(rows, kind, decode_cohort_width);
#if defined(__HIPCC__)
        if (const auto* row_table = backend_.programs().captured_cohort_table()) {
            backend_.check(core::enqueue_hip_bf16_embedding_step<Model::hidden_width>(table.data(), row_table, output.data(),
                                                                              rows, stream_.get()));
        } else if (backend_.programs().window_capturing() || backend_.programs().cohort_capturing()) {
            auto* block = backend_.programs().window_capturing() ? backend_.programs().window_block() : backend_.programs().cohort_block();
            backend_.check(core::enqueue_hip_bf16_embedding_step<Model::hidden_width>(table.data(), block, output.data(),
                                                                              rows, stream_.get()));
        } else if (step) {
            core::enqueue_hip_bf16_embedding_device_row(table, Model::vocabulary, Model::hidden_width, &step->token,
                                                        output, stream_.get());
        } else {
            Model::embed_hip(table, ids, output, stream_.get());
        }
        backend_.rms(output.data(), gain.data(), output.data(), rows);
#else
        if (backend_.programs().window_capturing()) {
            // A captured verify window reads its ids from the window block (row r = the window's id r).
            backend_.check(cuda::core::step_inputs::enqueue(backend_.programs().window_block(),
                cuda::core::step_inputs::Linear{{lane_anchor_.data(), lane_ids_.data()}}, stream_.get()));
            backend_.check(Model::embed_cuda(table.data(), gain.data(), lane_ids_.data(), output.data(), rows,
                                                        stream_.get()));
            return;
        }
        if (!step) {
            // The caller's token span can be pageable.
            device::native::copy(token_ids_.data(), ids.data(), ids.size_bytes(), device::native::host_to_device, stream_.get());
        }
        backend_.check(Model::embed_cuda(table.data(), gain.data(),
            step ? &step->token : token_ids_.data(), output.data(), rows, stream_.get()));
#endif
    }

    // Provided rows of one chunk: staged on the device, widened over the looked-up rows, then normalized with
    // the embed_norm gain (the same RMS launch the HIP token rows take). Prefill only: never inside a capture.
    void splice_rows(const session::EmbedSplice& splice, MutableRows embeddings) {
        if (backend_.programs().capture_descriptor()) throw std::logic_error("resident decoder: provided rows inside a step capture");
        const auto gain = Model::embed_norm(weights_);
        const auto total = splice.rows();
        if (!splice_staging_) splice_staging_.emplace(std::size_t{max_rows_} * Model::hidden_width);
        if (total > max_rows_ || embeddings.size() < total * Model::hidden_width)
            throw std::invalid_argument("resident decoder: provided rows exceed the chunk");
        std::size_t staged = 0;
        for (const auto& segment : splice.segments) {
            auto* device = splice_staging_->data() + staged * Model::hidden_width;
            device::native::copy(device, segment.data, std::size_t{segment.rows} * Model::hidden_width * sizeof(std::uint16_t),
                           device::native::host_to_device, stream_.get());
            session::enqueue_embed_splice(embeddings.data(), 1U, device, Model::hidden_width, splice.format, segment.run_row,
                                          segment.rows, stream_.get());
            auto* rows = embeddings.data() + std::size_t{segment.run_row} * Model::hidden_width;
            backend_.rms(rows, gain.data(), rows, segment.rows);
            staged += segment.rows;
        }
    }


    void validate_inputs(const AppendState& state, std::span<const unsigned> tokens,
                         std::span<float> logits) const {
        if (state.poisoned()) throw std::runtime_error("resident decoder: device session is invalid");
        if (state.staged()) throw std::logic_error("resident decoder: commit the staged verify rows first");
        if (!layout_.admits_sequence(state.committed(), tokens.size()))
            throw std::invalid_argument("resident decoder: input tokens exceed the session context");
        if (!logits.empty() && logits.size() != Model::output_vocabulary)
            throw std::invalid_argument("resident decoder: logits output must hold one vocabulary row");
        if (std::ranges::any_of(tokens, [](unsigned id) { return id >= Model::vocabulary; }))
            throw std::out_of_range("token id exceeds the resident vocabulary");
    }

    [[nodiscard]] bool has_tensor_head() const noexcept { return tensor_weights_ && tensor_weights_->head; }

    [[nodiscard]] bool tensor_head_w8a8(unsigned rows) const noexcept {
        return has_tensor_head() && tensor_weights_->head->activation(rows) != lowprec::TensorActivation::bf16;
    }

    bool project_tensor_head(const float* input, unsigned rows, std::span<float> output,
                             unsigned pitch, bool softcap) {
        if (!has_tensor_head()) return false;
        if (output.size() < ::strix::head::logit_rows_elements(rows, Model::output_vocabulary, pitch))
            throw std::invalid_argument("invalid tensor head output extent");
        backend_.check(tensor_weights_->head->project(input, rows, output.data(), pitch,
            softcap ? lowprec::TensorEpilogue::bf16_softcap : lowprec::TensorEpilogue::raw,
            *tensor_weights_->workspace, stream_.get(), Model::logit_softcap));
        return true;
    }

    bool try_project_batched_head(const float* input, unsigned rows, std::span<float> scores) {
#if defined(__HIPCC__)
        // The established HIP cohort paths already project pitched rows. Switch only the wide per-row callers.
        if (rows <= kCohortPassRows || !resident_batched_head_enabled()) return false;
        project_head_rows(input, rows, scores);
#else
        if (rows <= 1U || !resident_batched_head_enabled()) return false;
        constexpr auto pitch = static_cast<unsigned>(kLogitPitch);
        if (project_tensor_head(input, rows, scores, pitch, true)) return true;
        if (weights_.compact_head_bound() && backend_.lowbit_chunk()) {
            backend_.check(enqueue_cuda_resident_compact_head(weights_.compact_head(), Model::output_vocabulary,
                pitch, input, rows, scores, Model::logit_softcap, stream_.get(), backend_.lowbit_arithmetic()));
        } else {
            backend_.check(enqueue_cuda_resident_bf16_head(input, rows,
                {Model::hidden_width, Model::vocabulary, Model::output_vocabulary, Model::logit_softcap},
                pitch, Model::unembed(weights_).data(), scores, stream_.get()));
        }
#endif
        return true;
    }

#if defined(__HIPCC__)
    // Softcapped score rows of `rows` consecutive cohort lanes (decode_slots_served, served route lever only) at the
    // decoder's one row pitch: row r lands at logit_row_offset(r, kLogitPitch) for any row count. A BF16 head with more
    // than one row goes through the shared pitched rows head (core::enqueue_bf16_softcap_head_rows): up to
    // gemv_rows::max_rows rows a launch read the head once and keep every row on its one-row body (same chunk order and
    // wave sum), so the bits of the per-row launch; the pad outputs of a row are stored vocabulary rows nobody picks or
    // reads. A compact Q8_0 head takes the shared Q8_0 form of the same contract
    // (core::enqueue_resident_q8_softcap_head_rows). A single row takes the one-row head.
    void project_head_rows(const float* input, unsigned rows, std::span<float> scores) {
        if (rows == 0U || scores.size() / kLogitPitch < rows)
            throw std::invalid_argument("resident decoder: head rows exceed the score rows");
        if (project_tensor_head(input, rows, scores, static_cast<unsigned>(kLogitPitch), true)) return;
        static_assert(kLogitPitch <= Model::vocabulary);
        if (weights_.compact_head_bound() && backend_.lowbit_chunk() && rows > 1U) {
            backend_.check(core::enqueue_resident_q8_softcap_head_rows(
                weights_.compact_head(), Model::output_vocabulary, static_cast<unsigned>(kLogitPitch), input, rows,
                scores.first(std::size_t{rows} * kLogitPitch), Model::logit_softcap, stream_.get(), backend_.lowbit_arithmetic()));
            rescore_head_scores(input, rows, scores.data(), static_cast<unsigned>(kLogitPitch));
            return;
        }
        if (rows > 1U) {
            const auto matrix = Model::unembed(weights_);
            backend_.check(core::enqueue_bf16_softcap_head_rows(
                rows, core::gemv_rows::max_rows, {Model::hidden_width, Model::vocabulary, Model::output_vocabulary, Model::logit_softcap},
                static_cast<unsigned>(kLogitPitch), matrix, scores, stream_.get(),
                [&](unsigned first, unsigned launch, std::span<const DenseProjection> projections) {
                    return Model::dense_rows_hip(input + std::size_t{first} * Model::hidden_width, Model::hidden_width, launch,
                                                       projections, stream_.get());
                }));
            return;
        }
        project_head(input, scores.first(Model::output_vocabulary), true);
    }
#else
    void project_cuda_cohort_scores(const float* input, unsigned rows, std::span<float> logits, bool tensor_batch) {
        if (try_project_batched_head(input, rows, logits)) return;
        const bool packed_head = has_tensor_head();
        if (packed_head && (tensor_batch || tensor_head_w8a8(rows) || lowprec::resident_projection::reuse_row_weights()) &&
            project_tensor_head(input, rows, logits, static_cast<unsigned>(kLogitPitch), true)) return;
        static const bool batch_bf16_head = env_flag_default_off("STRIX_CUDA_COHORT_HEAD_ROWS");
        // A non-tile-aligned vocabulary uses the same FP32 reduction in the
        // single-row dispatcher and the pitched rows launch.
        if (batch_bf16_head && Model::output_vocabulary % core::rows::kTileOut != 0U &&
            rows > 1U && !packed_head &&
            !(weights_.compact_head_bound() && backend_.lowbit_chunk())) {
            const auto matrix = Model::unembed(weights_);
            backend_.check(cuda_core::dense_bf16_fp32_softcap_rows(matrix.data(), input, logits.data(),
                Model::hidden_width, Model::output_vocabulary, rows, static_cast<unsigned>(kLogitPitch), Model::logit_softcap, stream_.get()));
            return;
        }
        for (unsigned row = 0; row < rows; ++row)
            project_head(input + std::size_t{row} * Model::hidden_width,
                         logits.subspan(::strix::head::logit_row_offset(row, kLogitPitch), Model::output_vocabulary), true);
    }
#endif

#if !defined(__HIPCC__)
    void project_resident_verify_head(const float* input, unsigned rows, std::span<float> scores) {
        if (try_project_batched_head(input, rows, scores)) return;
        static const bool batch = envcfg::flag("STRIX_RESIDENT_VERIFY_HEAD_ROWS", false, EnvFlagMatch::exact);
        if (has_tensor_head() && (batch || tensor_head_w8a8(rows) || lowprec::resident_projection::reuse_row_weights()) &&
            project_tensor_head(input, rows, scores, static_cast<unsigned>(kLogitPitch), true)) return;
        if (batch) {
            if (!(weights_.compact_head_bound() && backend_.lowbit_chunk())) {
                // The live vocabulary refuses MMA3 and the single-row head
                // already uses the FP32 dot. Every valid output keeps that order.
                static_assert(Model::output_vocabulary % 16U != 0U && kLogitPitch <= Model::vocabulary);
                static_assert(exec::kResidentDraftVerifyRows <= 8U);
                const auto matrix = Model::unembed(weights_);
                backend_.check(cuda_core::dense_bf16_fp32_softcap_rows(matrix.data(), input, scores.data(),
                    Model::hidden_width, static_cast<unsigned>(kLogitPitch), rows, static_cast<unsigned>(kLogitPitch), Model::logit_softcap,
                    stream_.get()));
                return;
            }
        }
        for (unsigned row = 0U; row < rows; ++row)
            project_head(input + std::size_t{row} * Model::hidden_width,
                         scores.subspan(row * kLogitPitch, Model::output_vocabulary), true);
    }
#endif

    // `rows` consecutive input rows (rows > 1 only without the softcap) into rows x vocabulary scores.
    void project_head(const float* input, std::span<float> row_scores, bool softcap, unsigned rows = 1U) {
        const auto stream = stream_.get();
        if (rows == 0U || (softcap && rows != 1U) || row_scores.size() / Model::output_vocabulary < rows)
            throw std::invalid_argument("invalid head projection rows");
        if (project_tensor_head(input, rows, row_scores, Model::output_vocabulary, softcap)) return;
        if (weights_.compact_head_bound() && backend_.lowbit_chunk()) {
            const auto& head = weights_.compact_head();
            if (softcap) {
                backend_.check(core::enqueue_resident_q8_softcap_head(head, Model::output_vocabulary, input, 1U,
                                                                     row_scores, Model::logit_softcap, stream, backend_.lowbit_arithmetic()));
#if defined(__HIPCC__)
                rescore_head_scores(input, 1U, row_scores.data(), Model::output_vocabulary);
#endif
            } else
                backend_.check(core::enqueue_resident_q8_rows(head, Model::output_vocabulary, input, rows,
                                                             row_scores.data(), stream
#if !defined(__HIPCC__)
                                                             , nullptr
#endif
                                                             , backend_.lowbit_arithmetic()));
            return;
        }
        const auto matrix = Model::unembed(weights_);
        if (!softcap) {
            const std::array project{core::Bf16RowProjection{matrix.data(), Model::output_vocabulary, row_scores.data()}};
#if defined(__HIPCC__)
            backend_.check(Model::dense_rows_hip(input, Model::hidden_width, rows, project, stream));
#else
            backend_.check(Model::dense_rows_cuda(input, Model::hidden_width, rows, project, stream));
#endif
            return;
        }
#if defined(__HIPCC__)
        backend_.check(Model::head_hip(input, 1U, matrix, row_scores, stream));
#else
        backend_.check(Model::logits_cuda(matrix.data(), input, row_scores.data(), 1U, stream));
#endif
    }

    void reserve_staged_logits(std::size_t elements) {
        if (elements <= staged_logits_size_) return;
        void* address{};
#if defined(__HIPCC__)
        device::native::check(hipHostMalloc(&address, elements * sizeof(float)), "allocate resident logits reply");
#else
        device::native::check(cudaMallocHost(&address, elements * sizeof(float)), "allocate resident logits reply");
#endif
        staged_logits_.reset(static_cast<float*>(address));
        staged_logits_size_ = elements;
    }

    [[nodiscard]] unsigned append(AppendState& state, std::span<const unsigned> ids, bool pick_next,
                                  std::span<float> host_logits, ResidentAppendKind kind = ResidentAppendKind::prefill,
                                  std::span<unsigned> verify_top = {}, const session::EmbedSplice* splice = nullptr,
                                  bool scores_read = false, std::span<float> gate_head_scores = {}) {
        static_assert(std::is_same_v<unsigned, std::uint32_t>);
        const auto rows = static_cast<unsigned>(ids.size());
        const auto elements = ids.size() * Model::hidden_width;
        const auto embeddings = embeddings_.span().first(elements);
        reserve_staged_logits(host_logits.size());
        settle_pending_scores(pick_next && verify_top.size() <= 1U);
        const auto context = kind == ResidentAppendKind::verify ? 0U : state.committed() + rows;
        select_lowbit_arithmetic(kind, context, 1U, rows);
        const bool multi_pick = verify_top.size() > 1U;
        if (multi_pick && !verify_greedy_) {
            if (!verify_logits_) verify_logits_.emplace(std::size_t{max_verify_rows()} * kLogitPitch);
            verify_greedy_.emplace(max_verify_rows(), Model::output_vocabulary);
        }
        auto& greedy = multi_pick ? *verify_greedy_ : greedy_;
        auto token = head_argmax::kNone;
        // The one-row decode step of the single session replays from a device step descriptor; its DSpark tap store
        // takes the row from the descriptor too (store_draft_tap), so a drafting run's plain step is the same graph.
        // The other slots bind slot-dependent addresses, so they stay eager.
        const bool decode_step = kind == ResidentAppendKind::decode && rows == 1U && &state == slots_.front()->active_state();
        // A calibrated decode uses its admitted head for both single and lanes picks.
        const bool lowbit = backend_.lowbit_applies(kind, rows);
        // The single-pick screened head is HIP's own binding or the CUDA lever (CUDA verify rows stay full).
        // A captured step graph replays the head it captured, so a change of head drops the graph for recapture.
        bool need_scores = !host_logits.empty();
#if defined(__HIPCC__)
        // Level 2 keeps the full single-row head for announced score reads and screens unread verify windows in lanes.
        need_scores = need_scores || (verify_lanes_pick_ && scores_read);
        const bool lanes_screened = !lowbit && verify_lanes_pick_ && pick_next && multi_pick && !need_scores &&
                                    verify_top.size() <= verify_screen_lanes();
#else
        // A CUDA verify window whose scores nobody reads (no host rows, no announced read) picks every row through the
        // lanes form of the EXACT screened head (cuda/core/head_screened.cuh: lane l is the R=1 head of its row, the
        // incumbent full-head token and status): the plane is read once for the window instead of the full BF16 head
        // once per row. Under the screened-head lever only, like the one-row pick.
        const bool lanes_screened = !lowbit && pick_next && multi_pick && !need_scores && !scores_read && screen_ &&
                                    head_.reason == HeadReason::lever && verify_top.size() <= screen_->max_lanes();
#endif
        const bool screened = !lowbit &&
            Model::screened_pick(head_.reason, screen_.has_value(), kind, pick_next, multi_pick, need_scores);
        const unsigned slot0 = 0U;
        const bool device_only = decode_step && pick_next && verify_top.empty() && host_logits.empty() && !scores_read &&
            backend_.programs().step_graphs() && reserve_decode_advance(std::span<const unsigned>(&slot0, 1U));
        if (decode_step && (screened != screened_graph_ || device_only != device_picks_graph_)) {
#if defined(__HIPCC__)
            backend_.programs().abandon_step_capture();
#else
            backend_.programs().abandon_capture();
#endif
            screened_graph_ = screened;
            device_picks_graph_ = device_only;
        }
        // The verify program binds its head form. A HIP window can export raw
        // scores after replay, so the graph never binds the resizable host buffer.
        std::optional<WindowProgram> window;
        if (kind == ResidentAppendKind::verify && !verify_top.empty() && backend_.programs().step_graphs() &&
#if defined(__HIPCC__)
            (rows == 1U || verify_rows_)
#else
            host_logits.empty() && !scores_read && window_programs_ && multi_pick && !lowbit
#endif
        ) {
            window = window_program(state, ids, static_cast<unsigned>(verify_top.size()), lanes_screened, screened);
            if (window) window->binding.compact = lowbit;
        }
        struct ClearWindow {
            Programs& programs;
            ~ClearWindow() { programs.set_window_program(nullptr); }
        } clear_window{backend_.programs()};
        backend_.programs().set_window_program(window ? &*window : nullptr);
        std::optional<typename Programs::Advance> advance;
        if (device_only) {
            advance.emplace([this] {
                auto* descriptor = backend_.programs().step_replay_descriptor();
                if (backend_.programs().step_replayed() && descriptor) {
                    submit_decode_advance({greedy_.device_picks(false), nullptr, nullptr, descriptor, Model::output_vocabulary},
                                          [this] { backend_.programs().replay_device_step(); });
                } else {
                    queue_decode_reply(DecodeAdvance::current);
                }
                return true;
            });
            backend_.programs().set_step_advance(&*advance);
        }
        struct ClearAdvance {
            Programs& programs;
            ~ClearAdvance() { programs.set_step_advance(nullptr); }
        } clear_advance{backend_.programs()};
        try {
            backend_.programs().set_step_token(decode_step ? std::optional<unsigned>{ids.front()} : std::nullopt);
            Forward forward(backend_, state, workspace(&state));
            forward.set_visits(visit_first_, visit_last_);
            forward.append({state.committed(), rows}, embeddings, hidden_.span().first(elements),
                [&](session::KvAppendChunk, ConstRows hidden) {
                    if (!pick_next && host_logits.empty()) return;
                    const auto head_rows = !verify_top.empty() ? verify_top.size() :
                        (pick_next ? std::size_t{1} : host_logits.size() / Model::output_vocabulary);
                    const auto tail = hidden.last(head_rows * Model::hidden_width);
                    if (!gate_head_scores.empty() && tensor_head_w8a8(static_cast<unsigned>(head_rows))) {
                        (void)project_tensor_head(tail.data(), static_cast<unsigned>(head_rows), gate_head_scores,
                                                  static_cast<unsigned>(kLogitPitch), true);
                        for (std::size_t row = 0U; row < head_rows; ++row)
                            device::native::copy(staged_logits_.get() + row * Model::output_vocabulary,
                                gate_head_scores.data() + row * kLogitPitch, Model::output_vocabulary * sizeof(float),
                                device::native::device_to_host, stream_.get());
                        return;
                    }
                    const auto scores = multi_pick ? verify_logits_->span() : logits_.span();
                    // Batch scored verify windows on the single-row arithmetic. A single pick stays in the loop below.
                    bool rows_head = false;
#if defined(__HIPCC__)
                    if (lanes_screened) {
                        greedy.enqueue_produced_rows(static_cast<unsigned>(head_rows), [&](HipGreedyRowsReply* replies) {
                            return screen_->enqueue_lanes(tail.data(), static_cast<unsigned>(head_rows), Model::hidden_width,
                                                          replies, stream_.get());
                        });
                        return;
                    }
                    if (verify_rows_ && multi_pick) {
                        project_head_rows(tail.data(), static_cast<unsigned>(head_rows), scores);
                        rows_head = true;
                    }
#else
                    if (lanes_screened) {
                        greedy.enqueue_produced_rows(static_cast<unsigned>(head_rows), [&](std::uint32_t* device_tokens) {
                            return screen_->enqueue(tail.data(),
                                ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens}, stream_.get(),
                                static_cast<unsigned>(head_rows), Model::hidden_width);
                        }, stream_.get());
                        return;
                    }
#endif
                    if (multi_pick && !rows_head) {
                        const auto count = static_cast<unsigned>(head_rows);
                        rows_head = try_project_batched_head(tail.data(), count, scores) ||
                            project_tensor_head(tail.data(), count, scores, static_cast<unsigned>(kLogitPitch), true);
                    }
                    for (std::size_t row = 0; row < head_rows; ++row) {
                        const auto* input = tail.data() + row * Model::hidden_width;
                        if (screened) {
#if defined(__HIPCC__)
                            greedy.enqueue_produced([&](HipGreedyRowsReply* reply) {
                                backend_.check(screen_->enqueue(input, reply, stream_.get()));
                            }, !device_only);
#else
                            greedy.enqueue_produced([&](std::uint32_t* device_token) {
                                return screen_->enqueue(input,
                                    ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_token}, stream_.get());
                            }, stream_.get(), !device_only);
#endif
                            continue;
                        }
                        const auto row_scores = scores.subspan(
                            ::strix::head::logit_row_offset(multi_pick ? static_cast<unsigned>(row) : 0U, kLogitPitch), Model::output_vocabulary);
                        if (!rows_head) project_head(input, row_scores, true);
                        if (pick_next && !multi_pick) greedy.enqueue(row_scores, stream_.get(), !device_only);
                        if (!decode_step && !window && !host_logits.empty())
                            device::native::copy(staged_logits_.get() + row * Model::output_vocabulary, row_scores.data(),
                                           row_scores.size_bytes(), device::native::device_to_host, stream_.get());
                    }
                    if (multi_pick) {
                        const auto picked = static_cast<unsigned>(head_rows);
                        greedy.enqueue_rows(scores.first(::strix::head::logit_rows_elements(picked, Model::output_vocabulary, kLogitPitch)), picked,
                                            kLogitPitch, stream_.get());
                    }
                },
                [&] {
                    if (!pick_next) return;
                    // A replayed window program re-ran the captured picks and their pinned reply copy.
                    if (backend_.programs().window_replayed()) greedy.replayed(static_cast<unsigned>(verify_top.size()));
                    if (decode_step && backend_.programs().step_replayed()) greedy.replayed(1U);
                    if (device_only) token = async_decode_.current_tokens().front();
                    else if (verify_top.empty()) token = checked_token(greedy, 0U);
                    else for (std::size_t row = 0; row < verify_top.size(); ++row)
                        verify_top[row] = checked_token(greedy, row);
                }, [&] {
                    embed(ids, embeddings, rows, kind);
                    if (splice && !splice->empty()) splice_rows(*splice, embeddings);
                }, [&] {
                    // The optional host reply buffer can grow between calls.
                    if (host_logits.empty() || (!window && !decode_step)) return;
                    const auto scores = multi_pick ? verify_logits_->span() : logits_.span();
                    const auto score_rows = host_logits.size() / Model::output_vocabulary;
                    for (std::size_t row = 0; row < score_rows; ++row) {
                        const auto offset = ::strix::head::logit_row_offset(static_cast<unsigned>(row), kLogitPitch);
                        device::native::copy(staged_logits_.get() + row * Model::output_vocabulary, scores.data() + offset,
                                       std::size_t{Model::output_vocabulary} * sizeof(float),
                                       device::native::device_to_host, stream_.get());
                    }
                }, !verify_top.empty());
        } catch (...) {
            backend_.programs().abandon_capture();
            state.drain_or_poison([&] { device::native::synchronize(stream_.get()); });
            throw;
        }
        if (!host_logits.empty()) std::copy_n(staged_logits_.get(), host_logits.size(), host_logits.data());
        if (screened) {
            // The screened pick skipped the score row; a later score read recomputes it from this head input.
            if (!async_decode_.pending()) pending_scores_ = {hidden_.data() + elements - Model::hidden_width, 1U, logits_.data()};
            note_screened_pick();
        }
#if defined(__HIPCC__)
        if (lanes_screened) ++lanes_picks_;
#endif
        return token;
    }

    // Counts a greedy pick that ran screened; the lever's first one is reported once (the route ran, not only built).
    void note_screened_pick() {
        if (screened_picks_++ == 0U && head_.reason == HeadReason::lever)
            std::cerr << Model::log_name << " head screened first pick\n";
    }

#if !defined(__HIPCC__)
    // The lever's plane over the BF16 head (true: built and usable). A compact (Q8_0) head has its own full head; a
    // plane that cannot be built (e.g. no device memory left for it) keeps the full head and says why.
    bool build_screen() {
        if (weights_.compact()) return false;
        try {
            // Scratch for a whole verify window (the lanes pick of append) and a whole cohort pass (decode_cohort, one
            // row per slot); the one-row pick uses lane 0.
            screen_.emplace(Model::unembed(weights_).data(), Model::output_vocabulary, Model::hidden_width, Model::logit_softcap,
                            stream_.get(), 8U, std::min(Model::screen_lanes(max_verify_rows(), decode_rows_),
                                                       core::screened_head_plan::kMaxLanes));
        } catch (const std::exception& error) {
            screen_.reset();
            static_cast<void>(cudaGetLastError());
            std::cerr << Model::log_name << " head screened plane not built: " << error.what() << '\n';
            return false;
        }
        if (screen_->usable()) return true;
        screen_.reset();
        return false;
    }
#endif

    // The score rows a screened pick skipped (the one-row pick, or a level-2 lanes pick of a cohort): recomputed on the
    // first score read (read_slot_logits, e.g. a sampled served lane) from the head inputs that pick used (still in
    // hidden_: no forward ran since), with the same arithmetic and pitch as the unscreened pick.
    // The descriptor stays until every row is projected: a projection that throws leaves it pending, so a retried read
    // recomputes the rows from the same inputs instead of reading the score rows of an earlier step.
    void materialize_scores() {
        if (pending_scores_.rows == 0U) return;
        const auto pending = pending_scores_;
        const auto scores = std::span<float>(pending.scores, std::size_t{pending.rows} * kLogitPitch);
        if (!try_project_batched_head(pending.input, pending.rows, scores)) {
            for (unsigned row = 0; row < pending.rows; ++row)
                project_head(pending.input + std::size_t{row} * Model::hidden_width,
                             scores.subspan(::strix::head::logit_row_offset(row, kLogitPitch), Model::output_vocabulary), true);
        }
        pending_scores_ = {};
    }

    // Before an operation overwrites hidden_ (the head inputs of a deferred pick): score rows that stay readable after it
    // (last_logit_rows_ still describes them: a multi-row verify writes its scores to verify_logits_, a prompt chunk
    // writes none) are materialized first, so a late read_slot_logits gets this step's bits exactly as with eager scores;
    // rows the operation itself rewrites (one deferred row and a one-row pick into row 0) or no longer describes
    // (last_logit_rows_ == 0) are dropped. The one-row screened pick followed by the next one-row pick never projects.
    void settle_pending_scores(bool rewrites_row0) {
        if (pending_scores_.rows == 0U) return;
        if (last_logit_rows_ == 0U || (rewrites_row0 && pending_scores_.rows == 1U)) {
            pending_scores_ = {};
            return;
        }
        materialize_scores();
    }

#if defined(__HIPCC__)
    // The BF16 EXACT screened head, its scratch sized for `lanes` rows per enqueue_lanes call (1: the one-row pick).
    void emplace_screen(unsigned lanes) {
        screen_.reset();
        screen_.emplace(Model::unembed(weights_).data(), Model::output_vocabulary, Model::hidden_width, Model::logit_softcap,
                        stream_.get(), 8U, lanes);
        if (!screen_->usable()) screen_.reset();
        head_.screened = screen_.has_value();
    }

    // Verify rows level 2: rebuild the screened head with as many lanes as one pass-1 group holds on this device (the
    // plane is read once for all of them, screened_head_plan::pass1_lanes against the shared memory of the device the
    // screen launches on); the served route sizes it for its cohort width (Model::screen_lanes: its pass-1 groups read the
    // plane rows together). Declined (the one-row screen kept) without a screened head or with fewer than two lanes.
    bool admit_lanes_pick() {
        if (!screen_) return false;
        int device = 0;
        device::native::check(hipGetDevice(&device), "query the resident head device");
        const auto group = core::hip_screened_head::pass1_lanes(Model::hidden_width, kMaxVerifyRows, device);
        const auto lanes = Model::screen_lanes(served_cli_route_ || explicit_packed_cohort_, served_head_wide_, group,
                                             std::min(decode_rows_, kCohortPassRows), core::screened_head_plan::kMaxLanes);
        if (lanes < 2U) return false;
        emplace_screen(lanes);
        if (screen_) {
            screen_group_lanes_ = std::min(group, lanes);
            return true;
        }
        emplace_screen(1U);
        return false;
    }

    // Rows a verify window (or the incumbent cohort body) screens through the lanes pick: one pass-1 group, as before the
    // served screen was sized for the cohort width.
    [[nodiscard]] unsigned verify_screen_lanes() const noexcept {
        return screen_ ? std::min(screen_->max_lanes(), screen_group_lanes_) : 0U;
    }
#endif

    // Why grouped prompt prefill is off for this decoder (nullptr: it may group); see prefill_group_first.
    [[nodiscard]] const char* group_refusal() const noexcept {
        GroupFacts facts;
        facts.emits_first_route = served_cli_route_ && prefill_emits_first();
        facts.decode_rows = decode_rows_;
        facts.lowbit_timing = static_cast<bool>(lowbit_timing_);
        facts.compact_prompt_weights = backend_.lowbit_applies(ResidentAppendKind::prefill, Model::group_solo_rows + 1U);
        // Static integer projections are load-wide. Request-scoped classes are checked per candidate.
        facts.integer_class = backend_.integer_prefill() || (!sliced_prefill_group_ && !prompt_integer_rows_ &&
            (backend_.prefill_iu4_selected() || backend_.moe_w4a4_bound() || backend_.dense_a4w4_selected()));
        facts.narrow_expert_image = !sliced_prefill_group_ && weight_plan_.narrow_bytes() != 0U;
        facts.draft_taps = !draft_taps_.span().empty() &&
            (group_refuse_draft_taps_ ? *group_refuse_draft_taps_ : Model::refuse_group_taps());
        return Model::group_refusal(facts);
    }

    void move_visit_state(unsigned visit, std::byte* host, std::size_t bytes, bool save, bool live_ring_only) {
        if (layout_.paged() && !live_ring_only) throw std::invalid_argument("paged KV transfers only live state");
        const auto entry = Model::schedule().at(visit);
        const auto regions = session::visit_state_regions(layout_, entry, committed(), live_ring_only);
        auto& slot = *slots_.front();
        const auto planes = slot.planes();
        const auto kv = slot.state().visit(entry).kv;
        const auto history = slot.history();
        std::size_t at = 0;
        const auto move = [&](std::span<std::byte> region) {
            const auto n = region.size();
            if (n > bytes - at) throw std::invalid_argument("resident decoder: visit state buffer too small");
            if (save) device::native::copy(host + at, region.data(), n, device::native::device_to_host, stream_.get());
            else device::native::copy(region.data(), host + at, n, device::native::host_to_device, stream_.get());
            at += n;
        };
        for (const auto& region : regions) {
            if (region.plane == session::VisitStatePlane::history) {
                move(std::as_writable_bytes(history.subspan(region.offset, region.elements)));
                continue;
            }
            const bool value = region.plane == session::VisitStatePlane::values;
            if (kv.host_pages) {
                const auto& layout = layout_.visit(entry);
                const auto words = layout.kv_row_words();
                const auto start = static_cast<unsigned>((region.offset - layout.kv_offset) / words);
                session::visit_page_regions(kv.host_pages, start, region.elements / words, value,
                                             words * sizeof(std::uint16_t), move);
            } else {
                const auto plane = value ? planes.values : planes.keys;
                move(std::as_writable_bytes(plane.subspan(region.offset, region.elements)));
            }
        }
        if (at != bytes) throw std::invalid_argument("resident decoder: visit state bytes differ from the layout");
        device::native::synchronize(stream_.get());
    }

    unsigned append_prefill(AppendState& state, std::span<const unsigned> prompt, bool project_final,
                            std::span<float> logits = {}) {
        validate_inputs(state, prompt, logits);
        return state.append_sequence(prompt, [&](std::span<const unsigned> chunk, bool last) {
            const bool project = last && project_final;
            return append(state, chunk, project, project ? logits : std::span<float>{});
        }, prefill_rows_, served_cli_route_ ? call_tail_rows(prompt.size()) : tail_rows_);
    }

    // Tail rows one prefill call of `rows` rows absorbs (Model::call_tail_rows within the admitted capacity).
    [[nodiscard]] unsigned call_tail_rows(std::size_t rows) const noexcept {
#if defined(__HIPCC__)
        return Model::call_tail_rows(rows, prefill_rows_, tail_rows_,
                                   [](unsigned enlarged) { return Backend::admits_chunk_rows(enlarged); });
#else
        (void)rows;
        return 0U;
#endif
    }

    static unsigned admitted_tail_rows(unsigned chunk_rows, unsigned tail_rows) noexcept {
#if defined(__HIPCC__)
        if (tail_rows == 0U) return 0U;
        return Model::prefill_tail_rows(chunk_rows, tail_rows, Backend::admits_chunk_rows(chunk_rows + tail_rows));
#else
        (void)chunk_rows;
        (void)tail_rows;
        return 0U;
#endif
    }

    // Served route lever: the tail capacity a reusable served decoder reserves (the largest admitted tail up to
    // tail_rows); each prefill call then absorbs its actual remainder within it (call_tail_rows).
    static unsigned admitted_tail_capacity(unsigned chunk_rows, unsigned tail_rows) noexcept {
#if defined(__HIPCC__)
        return Model::admitted_tail_capacity(chunk_rows, tail_rows,
                                           [](unsigned enlarged) { return Backend::admits_chunk_rows(enlarged); });
#else
        (void)chunk_rows;
        (void)tail_rows;
        return 0U;
#endif
    }

    // The served route lever is admitted on both backends (Model::served_prefill_emits_first).
    static constexpr bool admits_served_route(bool requested) noexcept {
#if defined(__HIPCC__)
        return Model::served_prefill_emits_first(true, requested);
#else
        return Model::served_prefill_emits_first(false, requested);
#endif
    }

    unsigned prefill_rows_, tail_rows_, decode_rows_, mixed_verify_rows_, slot_capacity_, verify_limit_, max_rows_;
    bool wide_serve_ = false;
    SessionPlan layout_;
    const bool resident_draft_window_;
    WeightPlan weight_plan_;
    device::native::StreamOwner stream_;
    typename Model::WeightStorage weight_storage_;
    device::native::Buffer<float> activations_, history_backup_;
    unsigned visit_first_ = 0U, visit_last_ = Model::visits;   // set_visit_range (pair prefill stage)
    device::native::Buffer<std::uint16_t> kv_backup_;
    device::native::Buffer<float> embeddings_, hidden_, logits_;
    std::optional<device::native::Buffer<std::uint16_t>> splice_staging_;  // allocated by the first provided-rows prefill
    device::native::Buffer<std::uint16_t> draft_taps_;
    // SCL contrast tap (tap_scores): norm.weight on the host, the early-exit row and its head scores (first use).
    std::vector<float> tap_scale_;
    std::optional<device::native::Buffer<float>> tap_row_, tap_logits_;
    unsigned tape_rows_;
    device::native::Buffer<float> convolution_tape_;
#if !defined(__HIPCC__)
    device::native::Buffer<std::uint32_t> token_ids_;
#endif
    Weights weights_;
#if defined(__HIPCC__)
    // One immutable target image for consumers of the raw proposal head.
    std::unique_ptr<lowprec::hip_backend::w6::ResidentImage> selector_w6_head_;
#endif
    TensorFormats tensor_formats_{};
    std::unique_ptr<TargetTensorWeights> tensor_weights_;
    Backend backend_;
    std::optional<LowBitTiming> lowbit_timing_;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<AppendGroup> groups_;
    std::vector<unsigned> pass_ids_;    // decode_slots input snapshot
    std::vector<unsigned> pass_picks_;  // decode_slots picks, published after the last pass
    bool co_forward_enabled_ = false;
    bool co_forward_decode_first_ = false;
    std::vector<std::size_t> co_forward_picks_;
    std::optional<device::native::Buffer<float>> group_heads_;  // the last row of each member of the last prompt group
    std::optional<bool> group_refuse_draft_taps_;  // resolved at HIP server load
    bool served_cli_route_;             // served route lever, fixed at construction (admits_served_route)
    [[maybe_unused]] bool explicit_packed_cohort_;  // HIP decode form independent of prefill
    std::function<bool(std::uint64_t, std::uint64_t)> prompt_integer_rows_;
    std::function<std::uint32_t(std::uint64_t, std::uint64_t)> sliced_prefill_arithmetic_;
    bool sliced_prefill_group_ = false;  // set_prompt_integer_rows (empty: no integer class)
    bool calibrated_decode_;            // calibrated decode-only image bound (BF16 prefill rows, compact decode rows)
    core::ResidentGreedy greedy_;
    unsigned long long plain_advance_submitted_ = 0U, plain_advance_used_ = 0U, plain_advance_discarded_ = 0U;
    ResidentAsyncDecode async_decode_;
    std::vector<ResidentAsyncDecode::Row> async_rows_;
    std::function<void()> decode_advance_replay_;
    std::optional<core::CohortGreedyPrefix> mixed_greedy_prefix_;
    std::optional<device::native::Buffer<float>> verify_logits_;
    std::optional<core::ResidentGreedy> verify_greedy_;
    // Verify rows lever (set_verify_rows): effective state and slot 0's convolution tape.
    bool verify_rows_{false};
    std::optional<device::native::Buffer<float>> conv_tape_;
    // Served verify windows (set_slot_windows) and the convolution tapes of slots 1.. (slot 0 binds conv_tape_).
    bool slot_windows_{false};
    std::optional<std::uint32_t> staged_window_;  // the slot holding the one staged served window
    unsigned staged_window_score_rows_ = 0U;
    bool device_cdf_rows_ = Backend::kBackendHip;
    bool device_cdf_windows_ = false;
    bool batch_sample_rows_declined_ = false;
    DeviceWindowSampler<resident_detail::NativeSampler> window_sampler_;
    std::optional<device::native::Buffer<float>> mixed_window_scores_;
    std::uint32_t mixed_window_score_rows_ = 0U;
    bool retained_mixed_scores_ = false;
    std::vector<session::SlotRows> mixed_score_windows_;
    std::unique_ptr<resident_detail::NativeSampler> token_sampler_;
    std::vector<float> sampling_host_;

    [[nodiscard]] static DeviceSampleRow device_score(const float* logits, std::uint64_t position) {
        return {{{}, reinterpret_cast<std::uintptr_t>(logits),
                 std::uint64_t{Model::output_vocabulary} * sizeof(float), 0U}, position};
    }

    [[nodiscard]] const float* window_score_address(std::uint32_t slot, std::uint32_t row) {
        unsigned offset = 0U;
        for (const auto& window : mixed_score_windows_) {
            if (window.slot == slot && row < window.rows) {
                materialize_scores();
                if (offset + row >= last_logit_rows_)
                    throw std::logic_error("resident decoder: no packed scores for that verify row");
                return active_slot_scores() + ::strix::head::logit_row_offset(offset + row, kLogitPitch);
            }
            offset += window.rows;
        }
        if (staged_window_ != slot || row >= staged_window_score_rows_)
            throw std::logic_error("resident decoder: no scores for that verify row");
        return verify_logits_->data() + ::strix::head::logit_row_offset(row, kLogitPitch);
    }

    void read_score_row(const float* logits, std::span<float> output) {
        reserve_staged_logits(Model::output_vocabulary);
        device::native::copy(staged_logits_.get(), logits, output.size_bytes(), device::native::device_to_host, stream_.get());
        device::native::synchronize(stream_.get());
        std::ranges::copy(std::span(staged_logits_.get(), output.size()), output.begin());
    }

    std::uint32_t sample_score_row(const float* logits, TokenSampler& sampler, std::uint64_t position, bool cdf) {
        if (cdf && device_token_sampling_enabled(sampler.policy())) {
            if (!token_sampler_)
                token_sampler_ = std::make_unique<resident_detail::NativeSampler>(Model::output_vocabulary, 1U);
            const auto score = device_score(logits, position);
            const auto decision = token_sampler_->decide(sampler, std::span(&score, 1U), stream_.get()).front();
            sampler.count(decision);
            return decision.token;
        }
        if (resident_device_single_support(sampler.policy())) {
            greedy_.enqueue_rows(std::span(logits, Model::output_vocabulary), 1U, kLogitPitch, stream_.get());
            device::native::synchronize(stream_.get());
            return count_single_support(sampler, position, 0U);
        }
        sampling_host_.resize(Model::output_vocabulary);
        read_score_row(logits, sampling_host_);
        return sampler.decide(sampling_host_, position, nullptr).token;
    }
    std::uint32_t count_single_support(TokenSampler& sampler, std::uint64_t position, std::size_t reply_row) {
        const auto token = checked_token(greedy_, reply_row);
        (void)sampler.uniforms(position, false);
        sampler.count(TokenDecision{token});
        return token;
    }

    void sample_single_support_rows(std::span<CohortSample> samples) {
        const auto capacity = std::max(decode_rows_, mixed_verify_rows_);
        while (!samples.empty()) {
            auto& first = samples.front();
            if (!resident_device_single_support(first.sampler->policy())) {
                first.token = sample_slot_row(first.lane, *first.sampler, first.position);
                samples = samples.subspan(1U);
                continue;
            }

            // A pitched contiguous run can share the native argmax without
            // gathering or moving vocabulary-sized rows.
            std::uint32_t count = 1U;
            const auto limit = std::min<std::size_t>(samples.size(), capacity);
            while (count < limit && samples[count].lane == first.lane + count &&
                   resident_device_single_support(samples[count].sampler->policy()))
                ++count;
            const auto* logits = active_slot_scores() + ::strix::head::logit_row_offset(first.lane, kLogitPitch);
            const auto elements = ::strix::head::logit_rows_elements(count, Model::output_vocabulary, kLogitPitch);
            greedy_.enqueue_rows(std::span(logits, elements), count, kLogitPitch, stream_.get());
            device::native::synchronize(stream_.get());
            for (std::uint32_t row = 0U; row < count; ++row) {
                auto& sample = samples[row];
                sample.token = count_single_support(*sample.sampler, sample.position, row);
            }
            samples = samples.subspan(count);
        }
    }

    std::unique_ptr<device::native::Buffer<float>> slot_tapes_;

    [[nodiscard]] std::uint64_t slot_tape_elements() const {
        const bool taped = verify_rows_ || (verify_limit_ > kMaxVerifyRows && tape_rows_ != 0U);
        return slot_windows_ && taped && Model::serve_slot_tapes()
            ? std::uint64_t{max_verify_rows()} * layout_.convolution_row_elements() : 0U;
    }

    // Under served windows and the verify rows lever, every slot past slot 0 binds its own tape (slot 0: set_verify_rows).
    void bind_slot_tapes() {
        const auto per_slot = static_cast<std::size_t>(slot_tape_elements());
        if (per_slot == 0U || slots_.size() < 2U) return;
        const auto needed = per_slot * (slots_.size() - 1U);
        for (std::size_t slot = 1; slot < slots_.size(); ++slot)
            if (const auto* state = slots_[slot]->active_state(); state && state->staged())
                throw std::logic_error("bind resident slot tapes outside a staged append");
        std::unique_ptr<device::native::Buffer<float>> replacement;
        if (!slot_tapes_ || slot_tapes_->span().size() < needed) {
            replacement = std::make_unique<device::native::Buffer<float>>(needed);
            backend_.programs().invalidate_window_graphs();
        }
        auto& tape = replacement ? *replacement : *slot_tapes_;
        for (std::size_t slot = 1; slot < slots_.size(); ++slot)
            slots_[slot]->bind_convolution_tape(tape.span().subspan((slot - 1U) * per_slot, per_slot),
                                                max_verify_rows());
        if (replacement) slot_tapes_ = std::move(replacement);
    }
    // Head inputs and pitched score rows of the last pick that skipped its scores (materialize_scores).
    struct PendingScores {
        const float* input = nullptr;
        unsigned rows = 0U;
        float* scores = nullptr;
    } pending_scores_;
    std::optional<Screen> screen_;
#if defined(__HIPCC__)
    // Rescore of the decode-only low-bit head's score rows (set at construction; empty: the scores stay as computed).
    std::optional<core::hip_screened_head::ResidentRescore> rescore_;
    void rescore_head_scores(const float* input, unsigned rows, float* scores, unsigned pitch) {
        if (rescore_) backend_.check(rescore_->enqueue(input, rows, Model::hidden_width, scores, pitch, stream_.get()));
    }
#endif
    PlainRowRoute plain_row_;  // set_plain_row_route: the speculator's one-row steps (empty: this decoder's decode)
    unsigned cohort_tap_rows_ = 0U;
    std::uint64_t cohort_drafter_bytes_ = 0U;
    std::vector<std::unique_ptr<device::native::Buffer<std::uint16_t>>> slot_draft_taps_;
    std::vector<std::uint64_t> slot_sequences_;

    [[nodiscard]] std::span<std::uint16_t> bound_draft_taps(const AppendState* state) {
        if (state == slots_.front()->active_state()) return draft_taps_.span();
        for (std::size_t slot = 1U; slot <= slot_draft_taps_.size(); ++slot)
            if (state == slots_[slot]->active_state()) return slot_draft_taps_[slot - 1U]->span();
        return {};
    }
    [[nodiscard]] std::span<std::uint16_t> group_draft_taps(unsigned slot) {
        if (cohort_tap_rows_ == 0U) return {};
        return slot == 0U ? draft_taps_.span() : slot_draft_taps_.at(slot - 1U)->span();
    }
    [[nodiscard]] std::span<const std::uint16_t> cohort_committed_taps(unsigned slot, unsigned position) {
        if (!cohort_draft_ready(slot, position)) return {};
        return group_draft_taps(slot).first(TapPlan::elements(position));
    }
    [[nodiscard]] std::uint64_t cohort_tap_sequence(unsigned slot) const {
        return slot == 0U ? slot0_sequence_ : slot_sequences_.at(slot);
    }

    bool slot0_taps_stale_{false};  // a slot-0 row ran in a grouped forward (no tap store) since the slot's reset
    std::uint64_t slot0_sequence_{0};  // reset_slot(0) calls (slot0_sequence)
    void stage_cohort_group(unsigned slot, AppendState& state, ::strix::session::KvAppendChunk chunk) {
        if (mixed_history_.size() < slot_capacity_) {
            mixed_history_.resize(slot_capacity_);
            mixed_kv_.resize(slot_capacity_);
        }
        auto& history = mixed_history_.at(slot);
        auto& kv = mixed_kv_.at(slot);
        if (!history)
            history = std::make_unique<device::native::Buffer<float>>(session::cache_buffer_elements<float>(layout_.convolution_elements()));
        if (!kv) kv = std::make_unique<device::native::Buffer<std::uint16_t>>(Model::kv_checkpoint_elements());
        staged_groups_.push_back({&state, chunk, history->span(), kv->span()});
    }

    [[nodiscard]] const float* active_slot_scores() const {
        if (retained_mixed_scores_) return mixed_window_scores_->data();
#if !defined(__HIPCC__)
        if (split_score_rows_ != 0U && split_score_rows_ == last_logit_rows_) return split_scores_.data();
#endif
        return logits_.data();
    }

    void mixed_pass(std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> ids,
                    std::span<std::uint32_t> top, [[maybe_unused]] bool reads_scores,
                    std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep,
                    std::span<float> retained_scores, bool whole_round,
                    std::span<std::uint32_t> usable, std::span<std::uint32_t> accepted) {
        const bool resident = !usable.empty();
        const bool resident_sampled = resident && reads_scores;
        const auto rows = static_cast<unsigned>(ids.size());
        if (mixed_preview_ && mixed_preview_->pending()) {
            if (resident && whole_round && consume_mixed_preview(lanes, ids, top, stops, keep, usable, accepted)) {
                ++mixed_slot_work_.passes;
                ++mixed_slot_work_.replays;
                mixed_slot_work_.physical_rows += rows;
                mixed_slot_work_.max_pass_rows = rows;
                mixed_slot_work_.d2h_bytes += (1U + ids.size() + 2U * lanes.size()) * sizeof(unsigned);
                ++mixed_passes_;
                return;
            }
            discard_mixed_preview();
        }
        bool prefix = false;
        if (!keep.empty() || resident_sampled) {
            if (!mixed_greedy_prefix_) mixed_greedy_prefix_.emplace();
            prefix = mixed_greedy_prefix_->prepare(lanes, ids, stops);
        }
        staged_groups_.clear();
        groups_.clear();
        std::size_t at = 0;
        bool includes_slot0 = false;
        for (const auto& lane : lanes) {
            auto& state = slots_.at(lane.slot)->state();
            validate_inputs(state, ids.subspan(at, lane.rows), {});
            at += lane.rows;
            const ::strix::session::KvAppendChunk chunk{state.committed(), lane.rows};
            stage_cohort_group(lane.slot, state, chunk);
            groups_.push_back({&state, chunk});
            includes_slot0 = includes_slot0 || lane.slot == 0U;
        }
        if (includes_slot0 && cohort_tap_rows_ == 0U && !draft_taps_.span().empty()) slot0_taps_stale_ = true;
        const auto embeddings = embeddings_.span().first(std::size_t{rows} * Model::hidden_width);
        const auto hidden = hidden_.span().first(embeddings.size());
        const auto score_storage = retained_scores.empty() ? logits_.span() : retained_scores;
        const auto logits = score_storage.first(std::size_t{rows} * kLogitPitch);
#if defined(__HIPCC__)
        // The aggregate may exceed the solo verify width. Every query still
        // needs the solo verify attention geometry.
        constexpr auto kind = ResidentAppendKind::verify;
#else
        const auto kind = rows <= kMaxVerifyRows ? ResidentAppendKind::verify : ResidentAppendKind::decode;
#endif
        pass_ids_.assign(ids.begin(), ids.end());
        select_lowbit_cohort(groups_, rows);
#if defined(__HIPCC__)
        const bool lanes_screened = Model::served_pass_screened(served_lanes_pick_, reads_scores,
            backend_.lowbit_applies(ResidentAppendKind::decode, rows), rows, rows, screen_ ? screen_->max_lanes() : 0U);
#else
        const bool lanes_screened = !reads_scores && mixed_screened_head_enabled() && Model::cohort_lanes_screened(
            false, screen_.has_value(), head_.reason, rows, screen_ ? screen_->max_lanes() : 0U,
            weights_.compact_head_bound() && backend_.lowbit_chunk());
#endif
        Forward forward(backend_, workspace());
        const auto width = mixed_program_width(lanes, rows, kind, resident);
        const auto bucket = width == 0U ? rows : width;
        const auto cohort_width = width == 0U ? rows : 0U;
        auto* graphs = width == 0U ? nullptr : &backend_.programs().mixed_graphs(mixed_verify_rows_);
        const auto captures_before = graphs ? graphs->instantiations() : 0U;
        bool graphed = false;
        auto* draft = whole_round && prefix && (!reads_scores || resident_sampled) ? speculative_round_draft_ : nullptr;
        ResidentRoundInputs sampled_inputs{};
        std::uint64_t draft_key = 0U;
        bool repair_tapes = false;
        if (draft && !speculative_round_allocation_failed_ && admits_speculative_round()) {
            try {
                if (resident_sampled) {
                    if (bucket <= exec::kCohortTableMaxRows) {
                        if (!sampled_input_reply_) sampled_input_reply_.emplace(exec::kCohortTableMaxRows);
                        sampled_inputs = draft->enqueue_sampled_inputs();
                        draft_key = reinterpret_cast<std::uintptr_t>(sampled_inputs.picks);
                    }
                } else {
                    draft_key = draft->prepare(lanes, ids, resident);
                }
                if (draft_key != 0U && bucket <= exec::kCohortTableMaxRows) {
                    if (!speculative_round_graph_)
                        speculative_round_graph_.emplace(stream_.get(), std::min(max_mixed_rows(), exec::kCohortTableMaxRows));
                    if (speculative_round_graph_->native_reply()) greedy_.reserve_device_only();
                    if (!resident_sampled) repair_tapes = prepare_speculative_histories(lanes);
                }
            } catch (const std::runtime_error& error) {
                if (resident_sampled) resident_sampled_launch_failed_ = true;
                else speculative_round_allocation_failed_ = true;
                draft_key = 0U;
                profile::record_decline({"serve-speculative-round", "capture", "eager", profile::DeclineOrigin::backend,
                    "model=" + std::string(Model::model_id), error.what()}, std::cerr);
                std::fprintf(stderr, "%s speculative round setup declined: %s\n", Model::short_name, error.what());
            }
        }
        serve::SpeculativeRoundGraph::Submission speculative{};
        const auto output = [&](const exec::CohortTableRow* resident_table = nullptr, bool device_only = false,
                                bool decide_prefix = true) {
            // Batched head (mixed_graph): the mixed pass's picks are read as tokens only (the shared decoder accepts on
            // ids), so every row picks through the lanes form of the EXACT screened head (one plane read for the pass,
            // each row bitwise its one-row token, as decode_cohort) instead of one full BF16 head read per row.
            if (lanes_screened) {
#if defined(__HIPCC__)
                greedy_.enqueue_produced_rows(rows, [&](HipGreedyRowsReply* replies) {
                    return screen_->enqueue_lanes(hidden.data(), rows, Model::hidden_width, replies, stream_.get());
                }, !device_only);
#else
                greedy_.enqueue_produced_rows(rows, [&](std::uint32_t* device_tokens) {
                    return screen_->enqueue(hidden.data(),
                        ::strix::cuda::core::head_argmax::EmitIndexOrNone{device_tokens}, stream_.get(), rows,
                        Model::hidden_width);
                }, stream_.get(), !device_only);
#endif
            } else {
#if defined(__HIPCC__)
                project_head_rows(hidden.data(), rows, logits);
#else
                project_cuda_cohort_scores(hidden.data(), rows, logits, true);
#endif
                greedy_.enqueue_rows(logits, rows, kLogitPitch, stream_.get(), !device_only);
            }
            if (prefix && decide_prefix && !resident_sampled)
                mixed_greedy_prefix_->enqueue(lanes.size(), greedy_, stream_.get(), resident_table);
        };
        const auto pick = [&](unsigned row) {
            if (speculative.launched && speculative_round_graph_->native_reply()) return speculative_round_graph_->pick(row);
            return greedy_.token(row);
        };
        AppendState::stage_batch(backend_.programs(), std::span<const typename AppendState::StagedGroup>(staged_groups_), [&] {
            if (draft_key != 0U) {
                speculative = submit_speculative_round(lanes, ids, bucket, kind, cohort_width, lanes_screened,
                    draft_key, repair_tapes, resident, sampled_inputs, [&](const exec::CohortTableRow* table) {
                        run_mixed_program(forward, bucket, kind, cohort_width, table);
                    }, output);
                if (speculative.launched) {
                    greedy_.replayed(rows);
                    if (!resident_sampled) draft->submitted(resident);
                    return;
                }
            }
            if (graphs) graphed = mixed_program(lanes, width, kind, forward, *graphs);
            if (!graphed) {
                forward.run_batch(groups_, rows, embeddings, hidden, [&] {
                    embed(pass_ids_, embeddings, rows, kind, rows);
                });
            }
            output();
        }, [&] {
            for (unsigned r = 0; r < rows; ++r) (void)checked_pick(pick(r));
        }, {}, [&] {
            if (speculative.launched) {
                backend_.programs().finish_speculative_round([&] { return speculative_round_graph_->wait_reply(); });
            } else {
                backend_.programs().finish();
            }
        });
        for (unsigned r = 0; r < rows; ++r) top[r] = pick(r);
        if (resident_sampled) {
            if (speculative.launched) {
                mixed_greedy_prefix_->read_usable(usable);
                sampled_input_reply_->read(accepted);
            } else {
                std::ranges::fill(usable, 1U);
                resident_sampled_launch_failed_ = true;
                std::fprintf(stderr, "%s sampled resident round declined: target graph unavailable\n", Model::short_name);
            }
            speculative_round_draft_->finish_sampled_inputs(lanes, usable);
        } else if (resident) {
            if (speculative.launched) {
                mixed_greedy_prefix_->read_resident(lanes, top, accepted, keep, usable);
                if (repair_tapes) speculative_round_keeps_.assign(keep.begin(), keep.end());
                if (mixed_preview_ && mixed_preview_->pending()) mixed_preview_->expect(top, keep);
            } else {
                std::ranges::fill(keep, 1U);
                std::ranges::fill(usable, 1U);
                if (draft_key != 0U) {
                    resident_round_launch_failed_ = true;
                    profile::record_decline({"serve-resident-round-inputs", "on", "off", profile::DeclineOrigin::backend,
                        "model=" + std::string(Model::model_id), "target graph unavailable"}, std::cerr);
                    std::fprintf(stderr, "%s resident round inputs declined: target graph unavailable\n", Model::short_name);
                }
            }
            speculative_round_draft_->finish_resident_inputs(lanes, usable, speculative.launched);
        } else if (prefix) {
            mixed_greedy_prefix_->read(keep);
            if (speculative.launched && repair_tapes) speculative_round_keeps_.assign(keep.begin(), keep.end());
        } else if (!keep.empty()) {
            std::size_t offset = 0U;
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                const auto count = lanes[i].rows;
                keep[i] = serve::greedy_window_keep(ids.subspan(offset, count), top.subspan(offset, count), stops[i]);
                offset += count;
            }
        }
        if (lanes_screened) {
            pending_scores_ = {hidden.data(), rows, logits.data()};  // a score read projects from hidden_ (materialize)
            ++mixed_screened_;
        }
        const auto physical_rows = graphed || speculative.launched ? bucket : rows;
        mixed_slot_work_.physical_rows += physical_rows;
        mixed_slot_work_.max_pass_rows = std::max(mixed_slot_work_.max_pass_rows, physical_rows);
        ++mixed_slot_work_.passes;
        if (!graphed && !speculative.launched) ++mixed_slot_work_.eager;
        if (speculative.launched) {
            mixed_slot_work_.h2d_bytes += std::size_t{bucket} * sizeof(exec::CohortTableRow);
            if (speculative.captured) ++mixed_slot_work_.captures;
            else ++mixed_slot_work_.replays;
            if (speculative_round_launches_++ == 0U)
                std::fprintf(stderr, "%s %s speculative round lanes=%zu rows=%u bucket=%u resident_inputs=%u sampled=%u\n",
                             Model::short_name, Model::backend_kind.data(), lanes.size(), rows, bucket, resident ? 1U : 0U,
                             resident_sampled ? 1U : 0U);
            if (stages_speculative_bucket() && (speculative.captured || speculative.continuation_captured)) {
                static const bool trace = envcfg::flag("STRIX_DECODE_GRAPH_STATS", false);
                if (trace)
                    std::fprintf(stderr, "strix-decode-graph/v1 model=%s route=speculative-bucket width=%u "
                        "lanes=%zu rows=%u forward_capture=%u continuation_capture=%u\n",
                        Model::short_name, bucket, lanes.size(), rows, unsigned{speculative.captured},
                        unsigned{speculative.continuation_captured});
            }
        }
        ++mixed_passes_;
        if (graphed) mixed_slot_work_.h2d_bytes += std::size_t{width} * sizeof(exec::CohortTableRow);
        mixed_slot_work_.d2h_bytes += std::size_t{rows} * sizeof(std::uint32_t);
        if (graphs && graphs->instantiations() != captures_before) ++mixed_slot_work_.captures;
        else if (graphed) ++mixed_slot_work_.replays;
        if (graphed && mixed_graphed_++ == 0U)
            std::fprintf(stderr, "%s %s mixed program width=%u rows=%u lanes=%zu\n", Model::short_name,
                         Backend::kBackendHip ? "HIP" : "CUDA", width, rows, lanes.size());
    }

    [[nodiscard]] std::uint32_t mixed_program_width(std::span<const ::strix::session::SlotRows> lanes, unsigned rows,
                                                    [[maybe_unused]] ResidentAppendKind kind,
                                                    bool resident = false) const {
        if (!mixed_graphs_enabled_ || !backend_.programs().cohort_step_graphs() ||
            !cohort_policy_.enabled || lanes.size() < 2U || slot_directory_.span().empty() || !kv_windows_supported()) return 0U;
        if (cohort_policy_.widths == exec::CohortWidths::classes) {
            auto capacity = mixed_verify_rows_;
#if !defined(__HIPCC__)
            if (kind == ResidentAppendKind::verify) capacity = std::min(capacity, kMaxVerifyRows);
#endif
            if (serve::dense_verify_buckets_enabled()) return serve::padded_verify_width(rows, capacity);

            static const bool pad_depth = serve::dynamic_draft_depth_enabled();
            if (!resident && pad_depth) {
                const auto worst_case = serve::cohort_verify_rows(static_cast<std::uint32_t>(lanes.size()),
                                                                 max_slot_window(), capacity);
                if (const auto width = cohort_policy_.decode_width(std::max(rows, worst_case), capacity); width != 0U)
                    return width;
            }
        }
        const auto width = cohort_policy_.decode_width(rows, mixed_verify_rows_);
#if !defined(__HIPCC__)
        if (width > kMaxVerifyRows && kind == ResidentAppendKind::verify) return rows;
#endif
        return width;
    }

    template <class Forward>
    bool mixed_program(std::span<const ::strix::session::SlotRows> lanes, std::uint32_t width, ResidentAppendKind kind,
                       Forward& forward, exec::CohortTableGraphs& graphs) {
        const auto taped = describe_mixed_windows(lanes);
        cohort_table_.resize(width);
        const auto table = exec::fill_cohort_window_table(cohort_table_, mixed_windows_, pass_ids_,
            static_cast<std::uint32_t>(slots_.size()), cohort_context_);
        backend_.prepare_route(width, kind);
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::mixed,
            .epilogue = exec::CohortEpilogue::scores,
            .layout = static_cast<std::uint64_t>(kind) * 2U + unsigned{taped < lanes.size()},
            .format = static_cast<std::uint64_t>(backend_.lowbit_chunk())};
        const auto program = [&] { run_mixed_program(forward, width, kind, 0U, graphs.block()); };
        const auto bind = [&] {
            auto view = cohort_lanes(lanes.front().slot, width, graphs.block());
            if (taped < lanes.size()) {
                view.tape_group = taped;
                view.tape_base = reinterpret_cast<std::uintptr_t>(groups_[taped].state->convolution_tape_data());
            }
            return view;
        };
        return backend_.programs().try_bound_cohort_graph(graphs, true, table, bind, program, key);
    }

    std::uint64_t mixed_graphed_ = 0;

    std::size_t describe_mixed_windows(std::span<const ::strix::session::SlotRows> lanes) {
        mixed_windows_.clear();
        std::size_t taped = lanes.size();
        bool refresh_directory = false;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& state = *groups_[i].state;
            // The directory must name the tape this lane records into (tapes are rebound when slots are added).
            const auto* tape = state.convolution_tape_data();
            const auto& entry = slot_directory_host_.at(std::size_t{kResidentLaneTape} * slot_capacity_ + lanes[i].slot);
            const bool records = state.taping_rows() != 0U;
            if (records) {
                refresh_directory |= !tape || entry.base != reinterpret_cast<std::uint64_t>(tape);
                taped = std::min(taped, i);
            }
            mixed_windows_.push_back({lanes[i].slot, state.committed(), lanes[i].rows, records});
        }
        if (refresh_directory) publish_slot_directory();
        return taped;
    }

    [[nodiscard]] bool admits_speculative_round() const {
        return prefers_device_greedy_prefix() && backend_.programs().admits_speculative_round() && !slot_directory_.span().empty() &&
               backend_.programs().cohort_step_graphs() && cohort_policy_.enabled && replayable_kv();
    }

    [[nodiscard]] bool stages_speculative_bucket() const {
        // The fixed forward uses the lane directory for all KV and history
        // accesses. Eager page metadata remains on its existing capture route.
        return speculative_bucket_graph_enabled() && !eager_kv();
    }

    template <class Forward>
    void run_mixed_program(Forward& forward, unsigned width, ResidentAppendKind kind, unsigned cohort_width,
                           const exec::CohortTableRow* table) {
        padded_groups_.assign(groups_.begin(), groups_.end());
        for (auto rows = static_cast<std::uint32_t>(pass_ids_.size()); rows < width; ++rows)
            padded_groups_.push_back({groups_.front().state, {groups_.front().chunk.first_position, 1U}});
        const auto elements = std::size_t{width} * Model::hidden_width;
        const auto embeddings = embeddings_.span().first(elements);
        forward.run_batch(padded_groups_, width, embeddings, hidden_.span().first(elements), [&] {
#if defined(__HIPCC__)
            (void)table;
            embed(pass_ids_, embeddings, width, kind, cohort_width);
#else
            embed_lanes(embeddings, width, kind, nullptr, table, cohort_width);
#endif
        });
    }

    bool prepare_speculative_histories(std::span<const ::strix::session::SlotRows> lanes) {
        for (const auto& group : staged_groups_)
            if (!group.state->admits_resident_tape(group.chunk, group.history_checkpoint, group.kv_checkpoint))
                return false;
        if (speculative_round_histories_.empty()) speculative_round_histories_.resize(slot_capacity_);

        const bool staged = stages_speculative_bucket();
        bool rebind = false;
        if (staged) {
            speculative_round_graph_->reserve_history();
            speculative_round_history_views_.resize(lanes.size());
        } else {
            rebind = speculative_round_history_slots_.size() != lanes.size() ||
                !std::ranges::equal(lanes, speculative_round_history_slots_, {}, &::strix::session::SlotRows::slot);
            if (rebind) {
                speculative_round_history_slots_.clear();
                for (const auto& lane : lanes) speculative_round_history_slots_.push_back(lane.slot);
            }
        }
        for (std::size_t i = 0U; i < lanes.size(); ++i) {
            const auto& group = staged_groups_[i];
            auto& history = speculative_round_histories_[lanes[i].slot];
            const auto* tape = group.state->convolution_tape_data();
            if (!history.plan || history.tape != tape) {
                std::vector<serve::RoundHistoryRegion> regions;
                group.state->visit_resident_history(group.history_checkpoint,
                    [&](float* dst, const float* checkpoint, const float* source, unsigned rows, unsigned width) {
                        regions.push_back({dst, checkpoint, source, rows, width});
                    });
                history.plan = std::make_unique<serve::SpeculativeRoundHistory>(regions, stream_.get());
                history.tape = tape;
                rebind = true;
            }
            if (staged) speculative_round_history_views_[i] = history.plan->view();
        }
        if (rebind && !staged) ++speculative_round_history_epoch_;
        return true;
    }

    template <class Forward, class Output>
    serve::SpeculativeRoundGraph::Submission submit_speculative_round(
        std::span<const ::strix::session::SlotRows> lanes, std::span<const std::uint32_t> ids,
        unsigned width, ResidentAppendKind kind, unsigned cohort_width, bool screened,
        std::uint64_t draft_key, bool repair_tapes, bool resident, const ResidentRoundInputs& sampled_inputs,
        Forward&& forward, Output&& output) {
        if (width > exec::kCohortTableMaxRows) return {};
        backend_.prepare_route(width, kind, cohort_width);
        const auto taped = describe_mixed_windows(lanes);
        const bool records = taped < lanes.size();
        speculative_round_table_.resize(width);
        const auto submission = exec::fill_cohort_window_table(speculative_round_table_, mixed_windows_, ids,
            static_cast<unsigned>(slots_.size()), cohort_context_);
        const auto rows = static_cast<unsigned>(ids.size());
        const auto tape_base = records ? reinterpret_cast<std::uintptr_t>(groups_[taped].state->convolution_tape_data()) : 0U;
        const auto enqueue_target = [&](const exec::CohortTableRow* table) {
            auto lane_view = cohort_lanes(lanes.front().slot, width, table);
            if (records) {
                lane_view.tape_group = taped;
                lane_view.tape_base = tape_base;
            }
            backend_.programs().with_speculative_round_lanes(lane_view, [&] { forward(table); });
        };
        auto& tail = *speculative_round_draft_;
        const bool native_reply = speculative_round_graph_->native_reply();
        const bool sampled = sampled_inputs.picks != nullptr;
        const auto enqueue_inputs = [&](auto* table) {
            if (resident)
                speculative_round_graph_->enqueue_resident_inputs(sampled ? sampled_inputs : tail.resident_inputs(),
                                                                 table, *mixed_greedy_prefix_, lanes.size());
        };
        const auto enqueue_tail = [&](bool capturing) {
            tail.enqueue(*mixed_greedy_prefix_, greedy_, resident);
            speculative_round_graph_->enqueue_reply(backend_.resident_verify_flags(), capturing, greedy_.device_picks(), rows);
            tail.enqueue_draft(capturing, resident);
            if (resident) speculative_round_graph_->prepare_next_inputs(tail.resident_inputs());
        };
        const auto epilogue = screened ? exec::CohortEpilogue::picks : exec::CohortEpilogue::scores;
        const exec::CohortProgramKey key{.width = width, .step = exec::CohortStepClass::mixed,
            .epilogue = epilogue,
            .layout = (static_cast<std::uint64_t>(lanes.size()) << 32U) | taped,
            .format = ((repair_tapes ? speculative_round_history_epoch_ : 0U) << 3U) |
                      (static_cast<std::uint64_t>(sampled_inputs.picks != nullptr) << 2U) |
                      (static_cast<std::uint64_t>(resident) << 1U) |
                      static_cast<std::uint64_t>(backend_.lowbit_chunk()),
            .profile = (static_cast<std::uint64_t>(kind) << 32U) |
                       (static_cast<std::uint64_t>(ids.size()) << 16U) | cohort_width,
            .arena_epoch = draft_key, .capture_output = true};
        // The provisional target has its own preview key; the verify bucket binding
        // below never selects it. It is enqueued after the proposal tail and the
        // device preparation of the next ids.
        bool submit_preview = false;
        if (resident && rows == width && repair_tapes && native_reply &&
            tail.resident_inputs().next_lanes == lanes.size() && reserve_mixed_preview(lanes)) {
            const SpeculativeTargetPreview::Binding preview_binding{key, lanes.size(), lanes.front().slot, tape_base};
            submit_preview = mixed_preview_->record(preview_binding, mixed_greedy_prefix_->host_batch(), [&] {
                enqueue_target(mixed_preview_->table());
                output(nullptr, true, false);
                mixed_preview_->enqueue_reply(greedy_.device_picks(), backend_.resident_verify_flags(), rows, lanes.size());
            });
        }
        const auto finish_preview = [&](serve::SpeculativeRoundGraph::Submission submitted) {
            if (submitted.launched && submit_preview) {
                mixed_preview_->submit(speculative_round_graph_->device_table(), mixed_greedy_prefix_->device_keeps(),
                                       speculative_round_graph_->prepared_tokens(), greedy_.device_picks(false), rows);
                ++mixed_preview_submitted_;
            }
            return submitted;
        };
        // Sampled rounds keep their own continuation (scored draft inputs, no
        // proposal tail); they use the keyed whole-round graph below.
        if (stages_speculative_bucket() && !sampled) {
            const auto tape_rows = records ? groups_[taped].state->convolution_tape_rows() : 0U;
            const auto identity = resident_draft_identity();
            const serve::SpeculativeForwardBinding binding{identity, static_cast<unsigned>(kind), cohort_width, tape_rows};
            std::size_t history_work = 0U;
            if (repair_tapes) {
                speculative_round_graph_->stage_history(speculative_round_history_views_);
                for (const auto& history : speculative_round_history_views_)
                    history_work = std::max(history_work, history.elements());
            }
            const exec::CohortProgramKey finish_key{.width = width, .step = exec::CohortStepClass::mixed,
                .epilogue = epilogue, .layout = (static_cast<std::uint64_t>(lanes.size()) << 32U) | cohort_width,
                .format = (identity << 8U) | static_cast<std::uint64_t>(kind),
                .profile = (static_cast<std::uint64_t>(ids.size()) << 32U) | history_work,
                .arena_epoch = draft_key, .capture_output = true};
            return finish_preview(speculative_round_graph_->submit_bucket(submission.rows, binding, finish_key, resident,
                rows, enqueue_inputs, enqueue_target, [&](const auto* table, bool capturing) {
                    output(resident ? table : nullptr, native_reply);
                    if (repair_tapes)
                        speculative_round_graph_->enqueue_history(*mixed_greedy_prefix_, lanes.size(), history_work);
                    enqueue_tail(capturing);
                }));
        }
        return finish_preview(speculative_round_graph_->submit(submission.rows, key, resident, rows,
            [&](auto* table, bool capturing) {
                enqueue_inputs(table);
                enqueue_target(table);
                output(resident ? table : nullptr, native_reply);
                if (sampled) {
                    sampled_input_reply_->enqueue(table, ids.size(), stream_.get());
                    speculative_round_graph_->enqueue_reply(backend_.resident_verify_flags(), capturing,
                                                            greedy_.device_picks(), rows);
                    return;
                }
                if (repair_tapes)
                    for (unsigned i = 0U; i < lanes.size(); ++i)
                        speculative_round_histories_[lanes[i].slot].plan->enqueue(i, *mixed_greedy_prefix_, stream_.get());
                enqueue_tail(capturing);
            }));
    }

    [[nodiscard]] bool reserve_mixed_preview(std::span<const ::strix::session::SlotRows> lanes) {
        if (!preview_kv_is_preallocated() || mixed_preview_unavailable_) return false;
        mixed_preview_rows_.clear();
        for (const auto& lane : lanes) {
            auto& owner = *slots_[lane.slot];
            auto& state = owner.state();
            const auto position = state.committed();
            if (position >= cohort_context_ || lane.rows > (cohort_context_ - position) / 2U) return false;
            const session::KvAppendChunk furthest{position + lane.rows, lane.rows};
            for (const auto visit : SessionPlan::visits())
                if (session::overwrites_committed_row(layout_.visit(visit), furthest)) return false;
            mixed_preview_rows_.push_back({lane.slot, position, lane.rows, 0U, owner.history()});
        }
        try {
            if (!mixed_preview_)
                mixed_preview_ = std::make_unique<SpeculativeTargetPreview>(stream_.get(), max_mixed_rows());
            return mixed_preview_->reserve(mixed_preview_rows_);
        } catch (const std::exception&) {
            mixed_preview_unavailable_ = true;
            return false;
        }
    }

    void discard_mixed_preview() {
        if (!mixed_preview_ || !mixed_preview_->pending()) return;
        try {
            mixed_preview_->discard();
        } catch (...) {
            for (const auto& row : mixed_preview_->rows())
                if (auto* state = slots_[row.slot]->active_state()) state->poison();
            throw;
        }
    }

    bool consume_mixed_preview(std::span<const ::strix::session::SlotRows> lanes, std::span<const unsigned> ids,
                               std::span<unsigned> picks, std::span<const std::span<const unsigned>> stops,
                               std::span<unsigned> keep, std::span<unsigned> usable, std::span<unsigned> accepted) {
        const auto expected = mixed_preview_->rows();
        if (expected.size() != lanes.size() || !speculative_round_draft_->resident_inputs().reuses_prepared ||
            !mixed_preview_->matches_stops(stops)) return false;
        std::size_t base = 0U;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& row = expected[i];
            if (lanes[i].slot != row.slot || lanes[i].rows != row.width || ids[base] != row.anchor ||
                slots_[row.slot]->state().committed() != row.position) return false;
            base += row.width;
        }
        if (!mixed_preview_->read(picks, keep, usable)) return false;
        for (const auto pick : picks)
            if (pick >= Model::output_vocabulary) return false;
        // Prevalidate the lane leases and checkpoints before publishing the group.
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& row = expected[i];
            auto& state = slots_[row.slot]->state();
            const session::KvAppendChunk chunk{row.position, row.width};
            state.require_append(chunk);
            if (!state.admits_resident_tape(chunk, mixed_preview_->checkpoint(i), {})) return false;
        }
        speculative_round_draft_->finish_resident_inputs(lanes, usable, true);
        base = 0U;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& row = expected[i];
            slots_[row.slot]->state().adopt_resident_tape({row.position, row.width}, mixed_preview_->checkpoint(i));
            std::ranges::copy(picks.subspan(base, keep[i] - 1U), accepted.begin() + static_cast<std::ptrdiff_t>(base + 1U));
            base += row.width;
        }
        mixed_preview_->publish();
        ++mixed_preview_used_;
        return true;
    }

    std::vector<exec::CohortWindow> mixed_windows_;
    std::vector<exec::CohortTableRow> speculative_round_table_;
    struct RoundHistoryBinding {
        const float* tape = nullptr;
        std::unique_ptr<serve::SpeculativeRoundHistory> plan;
    };
    std::vector<RoundHistoryBinding> speculative_round_histories_;
    std::vector<serve::RoundHistoryView> speculative_round_history_views_;
    std::vector<std::uint32_t> speculative_round_history_slots_, speculative_round_keeps_;
    std::uint64_t speculative_round_history_epoch_ = 0U;
    bool speculative_round_allocation_failed_ = false;
    bool resident_round_launch_failed_ = false;
    bool resident_sampled_launch_failed_ = false;
    std::optional<ResidentSampleInputReply> sampled_input_reply_;
    std::optional<serve::SpeculativeRoundGraph> speculative_round_graph_;
    std::unique_ptr<SpeculativeTargetPreview> mixed_preview_;
    std::vector<SpeculativeTargetPreview::Row> mixed_preview_rows_;
    bool mixed_preview_unavailable_ = false;
    unsigned long long mixed_preview_submitted_ = 0U, mixed_preview_used_ = 0U;
    serve::SpeculativeRoundDraft* speculative_round_draft_ = nullptr;
    std::uint64_t speculative_round_launches_ = 0U;
#if !defined(__HIPCC__)
    static bool mixed_screened_head_enabled() {
        static const bool on = Model::mixed_screened_head();
        return on;
    }
#endif
    serve::CohortVerifyWork mixed_slot_work_{};
    std::vector<typename AppendState::StagedGroup> staged_groups_;
    std::vector<typename AppendState::StagedPrefix> mixed_prefixes_;
    std::vector<std::unique_ptr<device::native::Buffer<float>>> mixed_history_;
    std::vector<std::unique_ptr<device::native::Buffer<std::uint16_t>>> mixed_kv_;
    std::uint64_t mixed_passes_ = 0, mixed_calls_ = 0, mixed_rows_ = 0, mixed_lanes_ = 0, mixed_screened_ = 0;
    void taps_skip_group(std::span<const unsigned> slots) noexcept {
        if (cohort_tap_rows_ == 0U && !draft_taps_.span().empty() &&
            std::ranges::find(slots, 0U) != slots.end()) slot0_taps_stale_ = true;
    }
#if !defined(__HIPCC__)
    bool window_programs_{false};  // set_window_programs: the owner decides (the CUDA CLI: on for the EXACT levers)
#endif
#if defined(__HIPCC__)
    bool served_lanes_pick_{false};  // served cohort passes may pick through the lanes screen (set_verify_rows)
    bool verify_lanes_pick_{false};  // verify rows level 2 admitted (set_verify_rows): lanes screened picks
    unsigned screen_group_lanes_{0};  // lanes one pass-1 group stages (admit_lanes_pick): the verify windows' cap
    // Served cohort head (Model::screen_lanes): the screen sized for the cohort width (default on);
    // If disabled, wider served passes use the pitched rows head.
    const bool served_head_wide_{Model::served_head_wide()};
#endif
    bool wide_served_rows_ = false;
    bool screened_graph_{false};
    bool device_picks_graph_ = false;
    bool resident_preview_ = false;
    unsigned long long solo_preview_submitted_ = 0U, solo_preview_used_ = 0U;
    HeadSelection head_{};                  // the effective greedy head (set_screened_head / release_screen)
    std::uint64_t screened_picks_{};  // greedy picks that ran screened (note_screened_pick)
    std::uint64_t lanes_picks_{};     // multi-row picks through the lanes screened head (lanes_picks)
    std::uint64_t served_lane_passes_{};  // served cohort passes run in lane mode (mini_served_pass_lanes)
    std::uint64_t served_screened_passes_{};  // served passes picked by the screened lanes head
    std::array<unsigned, Model::wide_verify_rows> verify_ids_{}, verify_top_{};
    std::unique_ptr<float, resident_detail::PinnedLogitsDeleter> staged_logits_;
    std::size_t staged_logits_size_{};
    unsigned last_logit_rows_{};
    unsigned cohort_context_{};
    std::vector<state::SlotEntry> slot_directory_host_;
#if defined(__HIPCC__)
    // Cohort lane mode (EXACT: each lane keeps its one-row step bits), on by default for the served passes and the
    // incumbent cohort body; if disabled, those stages launch per lane.
    const bool hip_eager_lanes_{Model::hip_eager_lanes()};
    device::native::Buffer<state::SlotEntry> slot_directory_{(hip_eager_lanes_ || backend_.programs().step_graphs() || resident_draft_window_) ?
        std::size_t{kResidentLaneStates} * slot_capacity_ : 0U};
#else
    device::native::Buffer<state::SlotEntry> slot_directory_{std::size_t{kResidentLaneStates} * slot_capacity_};
#endif
    std::optional<ResidentUpload<state::SlotEntry>> slot_directory_upload_;
    std::vector<exec::CohortLane> cohort_lanes_;
    serve::CohortVerifyWork decode_slot_work_{};
    exec::CohortProgramPolicy cohort_policy_{exec::resolve_cohort_programs(backend_.packed_decode())};
    // Packed decode and wide serving replay the mixed pass by default.
    const bool mixed_graphs_enabled_{serve::mixed_forward_graphs_enabled(backend_.packed_decode() || wide_serve_)};
    std::vector<exec::CohortTableRow> cohort_table_;
    std::vector<AppendGroup> padded_groups_;
#if !defined(__HIPCC__)
    device::native::Buffer<float> split_scores_{slot_capacity_ > decode_rows_ ? std::size_t{slot_capacity_} * kLogitPitch : 0U};
    unsigned split_score_rows_ = 0U;
    device::native::Buffer<std::uint32_t> lane_ids_{std::max({exec::kStepMaskRows, decode_rows_, mixed_verify_rows_})};
    device::native::Buffer<std::uint32_t> lane_anchor_{1U};
    std::bitset<exec::kCohortTableMaxRows> reported_cohort_replays_;
    std::bitset<exec::kCohortTableMaxRows> reported_padded_cohort_replays_;
    std::uint64_t full_cohort_replays_ = 0;
    std::uint64_t padded_cohort_replays_ = 0;
#endif
};

}  // namespace strix::serve
