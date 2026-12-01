#pragma once

#include "strix/serve/device_sampled_windows.hpp"
#if !defined(__HIPCC__)
#include "strix/cuda/token_sampling_device.hpp"
#endif
#include "inkling2_mini_drafters.hpp"
#include "inkling2_mini_resident_decoder.hpp"
#include "inkling2_mini_serve_lanes.hpp"
#include "inkling2_mini_serve_options.hpp"
#include "inkling2_mini_weight_device.hpp"
#include "strix/device/gate.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/prefill_chunk_fallback.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/spec/drafter_source.hpp"

#include <functional>
#include <stdexcept>
#include <string>
#include <iostream>

namespace strix::inkling2 {

inline device::Request mini_serve_device_request(const MiniServeOptions& opt) {
    device::Request request;
    request.select = opt.device_id;
    request.profile = opt.device_profile;
    return request;
}

#if defined(__HIPCC__)
inline constexpr bool kServeHip = true;
#else
inline constexpr bool kServeHip = false;
#endif

inline MiniServeCohort make_mini_device_cohort(
    const MiniServeOptions& opt, const device::MemoryBudget& budget, std::string_view backend,
    unsigned cold_layers = 0U,
    lowprec::GroupedDecodeCapability wide_grouped_moe = {}) {
    // Packed rows preserve the same arithmetic when a logical round is divided into different passes.
    const bool packed_decode =
        mini_served_packed_decode(kServeHip, opt.served_cli_route, opt.packed_decode_flag, opt.grouped_decode_flag);
    const auto geometry = mini_serve_geometry(opt);
    const auto requested = geometry.slot_cap;
    const auto capacity = kServeHip ? mini_hip_cohort_capacity(opt)
        : mini_cuda_cohort_capacity(opt, packed_decode);
    const auto [rows, slot_cap] = capacity;
    // The physical row cap of a CUDA pass: the explicit STRIX_CUDA_COHORT_ROWS override, else the cohort table cap.
    const auto cohort_override = exec::cuda_cohort_row_override();
    const auto row_limit = cohort_override != 0U ? cohort_override : exec::kCohortTableMaxRows;
    const bool wide_rows = packed_decode && serve::wide_cohort_rows_enabled();
    const bool wide_enabled = serve::wide_cohort_enabled();
    const bool wide = wide_enabled && slot_cap > serve::kCohortServingSlots;
    const bool wide_dflash = mini_serve_wide_dflash(opt, slot_cap);
    const bool mixed_requested = mini_serve_mixed_rounds(opt, slot_cap);
    const auto step_limits = serve::resolve_cohort_step_limits(serve::unified_token_budget_enabled());
    const auto round_limit = step_limits.rows(exec::kCohortTableMaxRows);
    // Reserve verify rows independently of the plain decode width. A wider
    // CUDA pass uses the same table geometry as the wide decode programs.
    const auto native_verify = std::min(row_limit, MiniResidentDecoder::kMixedVerifyWidePassLimit);
    const auto verify_limit = step_limits.rows(wide_enabled ? native_verify : std::min(native_verify, 512U));
    const auto mixed_override = !packed_decode || (kServeHip && !wide_rows) ? 0U :
        envcfg::number<unsigned>("STRIX_INKLING_MIXED_VERIFY_ROWS",
            wide && opt.speculation && mixed_requested ? verify_limit : 0U, 0U, verify_limit);
    const auto mixed_pass_limit = std::max(MiniResidentDecoder::kMixedVerifyPassLimit, mixed_override);
    const auto verify_pass = kServeHip ? rows : std::max(std::min(rows, exec::kStepMaskRows), mixed_override);
    // A split round can stage packed windows across physical passes.
    const bool split_spec_default = (packed_decode && mixed_requested) ||
                                    (!kServeHip && opt.tier != profile::Name::standard);
    const bool spec_blocked = !serve::windows_in_split_round(verify_pass, slot_cap, split_spec_default);
    const auto extent = mini_serve_weight_extent(opt, slot_cap);
    const auto probe = mini_weight_scope(opt.checkpoint, opt.tier, opt.weight_options, extent);
    const auto promotion = kServeHip ? profile::PromotionScope{}
        : profile::promotion_scope(!kMiniCudaSp4Bands.empty(), probe.cost_device, opt.checkpoint, "serve", 1U);
    const MiniPromptExecution decode_run{probe.cost_device, opt.context, opt.prefill_rows, kMiniBuildBackend, &promotion};
    const auto weight_selection = mini_serve_decode_weights(opt, probe.device_class, extent, decode_run, kServeHip,
                                                           serve::request_weight_routing_enabled());
    const auto& weight_options = weight_selection.options;
    const auto& lowbit_head = weight_selection.instance;
    const auto integer = opt.integer_projection;
    if (weight_selection.per_request && weight_selection.residency.resident) {
        std::cerr << weight_selection.residency.reason << '\n';
    } else {
        if (!lowbit_head.ladder.empty()) std::cerr << lowbit_head.ladder << '\n';
        if constexpr (kServeHip) {
            if (auto decline = mini_lowbit_head_decline(opt.weight_options, lowbit_head, probe.device_class, extent, decode_run))
                profile::record_decline(std::move(*decline), std::cerr);
        }
    }
    // Any served route admits the calibrated row: its decoder serves prompts emits-first (mini_served_prompt_emits_first),
    // so the final prompt token stays a BF16 prefill row. Outside the row's measured regime the incumbent loads.
    if (const auto decline = mini_lowbit_row_decline(opt.tier, weight_options, kMiniWeightBackend, extent);
        !decline.empty()) {
        std::cerr << "strix-lowbit-pack/v2 declined (" << decline << "); using incumbent weights\n";
        profile::record_decline({std::string(kMiniLowBitTurbo), "1", "0", profile::DeclineOrigin::load,
                                 profile::decline_regime("decode", extent.context, extent.lanes), decline},
                                std::cerr);
    }
    const auto scope = mini_weight_scope(opt.checkpoint, opt.tier, weight_options, extent);
    auto weights = resolve_mini_resident_weight_load(opt.tier, weight_options, scope.view(), extent);
    if (!(scope.checkpoint == weight::Digest256{})) std::cerr << weight::weight_load_scope_receipt(scope.view()) << '\n';
    std::uint64_t slot_bytes = 0;
    std::uint64_t slot_host_kv_bytes = 0;
    unsigned lanes = 0;
    MiniDecoderLevers levers;
    bool windows = false;
    std::string_view windows_declined = "decoder declined verify windows";
    std::function<std::uint64_t()> projected_bias_dispatches;
#if !defined(__HIPCC__)
    exec::CohortProgramPolicy programs;
#endif
    // Lone-lane speculation (either backend): the command line's drafters for this tier (mini_resolve_drafters, the
    // command line's resolver with nothing named: the DSpark sidecar beside the checkpoint, and the block drafter beside
    // it in the tiers of [drafter.policy.block_by_default] where the command line binds it by default: HIP, and CUDA
    // through its [drafter.policy.block_lead] row, mini_block_by_default), validated like the command line's (absent or
    // declined: the lone lane drafts lookup-only). Found, the decoder captures slot 0's taps and the cohort binds the
    // drafters (MiniServeLaneBinding: both under the shared selector, in the backend's order) before the slots are
    // budgeted.
    const auto block_arm = mini_block_arm(opt.tier);
    MiniDrafters drafters{{{}, spec::DrafterSource::context, {}}, {{}, spec::DrafterSource::context, {}}};
    if (opt.speculation && !spec_blocked) {
        const bool named_block = !opt.dflash.empty();
        if (named_block) {
            if (auto problem = mini_dflash_asset_problem(opt.dflash); !problem.empty())
                throw std::invalid_argument("--dflash " + opt.dflash + ": " + problem);
        }
        drafters = mini_resolve_drafters(
            {.dflash = opt.dflash, .dspark_off = named_block, .speculating = true,
             .block_by_default = mini_block_by_default(opt.tier, kServeHip)}, opt.checkpoint, mini_dflash_asset_problem,
            [](const std::filesystem::path& file) { return MiniDSparkDeviceWeights::sidecar_problem(file.string()); });
    }
    auto& drafter = drafters.dspark;
    const bool draft_taps = opt.speculation && !spec_blocked && envcfg::flag("STRIX_INKLING_SERVE_DRAFT_TAPS", true) &&
                            (drafter.enabled() || drafters.block.enabled());
    unsigned round_tap_rows = 0U;
    bool lanes_bound = false;
    std::string lanes_name = "lookup";  // the bound drafters (MiniServeLaneBinding::drafters_name)
    [[maybe_unused]] bool window_programs = false, window_programs_declined = false;
    [[maybe_unused]] unsigned window_prewarmed = 0U;
    // The admitted prompt chunk (serve::load_with_chunk_ladder) and the free device bytes the slot plan read.
    unsigned chunk_rows = opt.prefill_rows;
    unsigned chunk_slot_floor = 0;
    std::uint64_t admission_free = 0;
    auto cohort = load_mini_weights(opt.checkpoint, weights, opt.tier, weight_options, scope.view(), extent, "serve", [&](MiniLowBitRows lowbit) {
        const bool calibrated = lowbit.admitted != nullptr;
        const bool automatic_weights = weight_selection.per_request && geometry.chunk_slot_floor != 0U;
        const bool decode_only_pack = lowbit.decode_only;
        using Cohort = serve::FixedKvCohort<MiniResidentDecoder>;
        using Admission = serve::ChunkAdmission<std::unique_ptr<Cohort>>;
        // The served route is admitted before constructing the decoder. ONE load transaction per candidate chunk builds
        // the decoder, checks capacity and allocates the slots before publishing the cohort. The automatic target lets
        // more memory go to the CLI chunk once useful concurrency fits. Explicit slots keep the incumbent-capacity rule.
        // A smaller candidate uses held-back prefill while keeping the requested decode form.
        std::uint64_t incumbent_free = 0, incumbent_slot_bytes = 0, incumbent_plane = 0;
        const auto ladder = mini_served_chunk_ladder(opt.prefill_rows, opt.prefill_fallback_rows,
                                                      mini_prefill_chunk_intermediate(kServeHip, opt.tier));
        const auto load = [&](std::uint32_t chunk, bool last) {
            const bool route = opt.served_cli_route && chunk == ladder.rows[0];
            if (calibrated && weight_selection.per_request && !route)
                throw std::runtime_error("request weight residency requires the admitted CLI prefill route");
            const bool wants_windows = opt.speculation && !spec_blocked;
            const bool resident_draft = wants_windows && draft_taps && cold_layers == 0U &&
                !opt.kv_paged && !opt.kv.changes_output() && opt.kv_host_tail_rows == 0U &&
                exec::resident_draft_verify_requested(mini_resident_sampling_tier(opt.tier));
            const bool step_graphs = MiniResidentBackend::resolve_step_graphs() ||
                (resident_draft && exec::resident_draft_verify_requested());

            // CUDA: slot 0 binds the command line's verify window tape (the constructor's verify rows, as the command
            // line's load.verify_rows) when windows may be served: a staged window is then taped, so it replays its
            // window program and a partial commit rebuilds by copies. Without it (q63) every served window ran eagerly
            // and every partial commit replayed its kept rows: served code 100.9 tok/s vs 180.6 on the command line.
#if defined(__HIPCC__)
            const unsigned tape_rows = resident_draft ? mini_verify_limit(packed_decode) : 0U;
#else
            const unsigned tape_rows = wants_windows && envcfg::flag("STRIX_INKLING_SERVE_TAPES", true)
                ? mini_verify_limit(packed_decode) : 0U;
#endif
            const auto spec_limit = mini_serve_speculation_limit(opt, packed_decode, slot_cap);
            // Use the activation workspace already admitted by this chunk.
            // The common bound budgets actual verify rows, independently of plain decode lanes.
            const auto verify_capacity = wide_rows && mixed_override == 0U
                ? std::max(mixed_pass_limit, std::max(chunk, rows)) : mixed_pass_limit;
            const auto mixed_verify_rows = wants_windows && spec_limit > 1U
                ? serve::cohort_window_rows(spec_limit, kMiniMaxVerifyRows, verify_capacity) : 0U;
            const auto tensor_formats = mini_tensor_weights(opt.weight_options.tier, kServeHip, scope.device_class, extent);
            if (tensor_formats.attention() && (integer.active() || opt.dense_a4w4 != 0U))
                throw std::invalid_argument("choose one attention projection format");
            auto decoder = std::make_unique<MiniResidentDecoder>(opt.checkpoint, opt.context, chunk,
                packed_decode, step_graphs,
                weights.roles(), tape_rows, draft_taps, rows, route ? opt.prefill_tail : 0U,
                opt.experts_nvfp4, opt.controller_one_plane, route, lowbit, slot_cap,
                wants_windows && mini_verify_limit(packed_decode) == kMiniWideVerifyRows,
                kServeHip && packed_decode, mini_kv_form(opt.kv), opt.kv_host_tail_rows, opt.experts_sp3,
                cold_layers, mixed_verify_rows, opt.kv_paged, tensor_formats, opt.expert_nvfp4_policy,
                opt.expert_affine4_dir, resident_draft, wide);
            if (serve::device_sampled_windows_candidate(opt.tier)) {
#if defined(__HIPCC__)
                using Sampler = HipTokenSamplerDevice;
#else
                using Sampler = CudaTokenSamplerDevice;
#endif
                auto sampler = std::make_shared<std::unique_ptr<Sampler>>();
                decoder->bind_sampled_windows([sampler](std::span<serve::CohortSampleWindow> jobs,
                    const float* logits, unsigned score_count, std::uint32_t pitch, void* stream) {
                    const auto device_sampler = [&]() -> Sampler& {
                        if (!*sampler) *sampler = std::make_unique<Sampler>(kOutputVocabulary, spec::sampled_window_max_rows);
                        return **sampler;
                    };
                    serve::sample_device_windows(device_sampler, jobs, [&](std::uint32_t row, std::size_t count) {
                        if (row >= score_count || count > score_count - row)
                            throw std::logic_error("invalid Inkling sampled window score row");
                        return logits + ::strix::head::logit_row_offset(row, pitch);
                    }, pitch, kOutputVocabulary, true, stream);
                });
            }
            decoder->set_integer_projection(integer, opt.tier);
            decoder->set_wide_served_rows(wide_rows);
            decoder->set_wide_grouped_decode(wide_grouped_moe);
            if (!mini_decode_only_pack_route_ok(calibrated, decode_only_pack, decoder->prefill_emits_first())) {
                if (weight_selection.per_request)
                    throw std::runtime_error("request weight residency requires the admitted emits-first route");
                throw std::logic_error("calibrated decode image on the held-back served prompt route");
            }
            // Held-back route: every prompt row on the prefill form whatever chunk or piece cuts it (CUDA; HIP no-op).
            if (!route) decoder->keep_prefill_grouped();
#if defined(__HIPCC__)
            // A TURBO load whose prompts may select the rotated integer class builds its images now, not in the first
            // prompt.
            if (mini_prompt_moe_may_select(weight_options, scope.device_class,
                                           moe_core::grouped_w4a4::Activations::iu4_rot,
                                           MiniPromptExecution{scope.cost_device, opt.context, chunk}))
                decoder->set_moe_w4a4(moe_core::grouped_w4a4::Activations::iu4_rot);
#endif
            const auto draft_verify_rows = kServeHip && resident_draft && opt.tier != profile::Name::standard
                ? std::max(opt.verify_rows, 1U) : opt.verify_rows;
            levers = configure_mini_decoder(*decoder, opt.moe_w4a4, opt.combine_image, opt.prepared_round_fold,
                                            opt.attn_projected_bias, opt.screened_head, draft_verify_rows,
                                            opt.route_prune, opt.dense_a4w4, opt.fp8_attention);
            // Admitted speculation: one-lane verify windows on any slot (per-slot tapes count in the slot's bytes). The
            // decoder declines windows on a calibrated low-bit target (mini_speculation_policy never requests both).
            windows = decoder->set_slot_windows(wants_windows);
            if (windows) decoder->reserve_mixed_window_scores();
            windows_declined = "decoder declined verify windows";
            const bool verify_matches_decode = packed_decode;

            const bool model_round = !integer.active() && windows && spec_limit > 1U && draft_taps &&
                                     decoder->max_mixed_round_rows() > spec_limit;
            const bool mixed_dspark = model_round && drafter.enabled() &&
                                     envcfg::flag("STRIX_INKLING_MIXED_DSPARK", true);
            const bool mixed_dflash = model_round && drafters.block.enabled();
            round_tap_rows = mixed_dflash || mixed_dspark ? opt.context : 0U;
#if !defined(__HIPCC__)
            // Verify window programs for the staged windows: the command line's rule (on by default,
            // STRIX_INKLING_WINDOW_PROGRAMS=0 turns them off) and its proven levers (identity fixture q52r: EXACT levers only), so a served window runs the command
            // line's window arithmetic and wall.
            window_programs = cold_layers == 0U && windows && !integer.active() && !opt.kv_paged && !opt.kv.changes_output() &&
                              opt.kv_host_tail_rows == 0U && mini_window_programs_requested();
            // The fold the backend runs (levers), not the request: CUDA declines the default-on fold.
            if (window_programs && !mini_window_programs_proven(opt.combine_image, levers.prepared_round_fold,
                                                                opt.experts_nvfp4, opt.controller_one_plane,
                                                                opt.moe_w4a4, opt.attn_projected_bias, weights.roles())) {
                window_programs = false;
                window_programs_declined = true;
            }
            decoder->set_window_programs(window_programs);
#endif
            // The drafter's device weights and context exist before the slots read the free memory.
            std::unique_ptr<MiniServeLaneBinding> binding;
            if (windows && draft_taps)
                binding = std::make_unique<MiniServeLaneBinding>(*decoder, opt.context, drafter.path, drafters.block.path,
                                                                 block_arm.wins_ties, opt.tier,
                                                                 slot_cap, mixed_dspark, mixed_dflash);
            if (spec_blocked && opt.speculation) windows_declined = "split round uses one row per lane";
            auto memory = mini_gpu::memory_info();
            auto plane = decoder->screen_device_bytes();
            const auto footprint = [&] {
                if (wide) return decoder->slot_footprint(windows && packed_decode);
                const auto bytes = decoder->slot_bytes();
                return serve::ResidentSlotFootprint{bytes, opt.kv_paged ? 0U : bytes};
            };
            const auto slot_plan = [&] {
                return serve::resident_kv_slots_with_plane(memory.free, memory.total, budget.device_bytes,
                    opt.kv_bytes, footprint(), slot_cap, plane);
            };
            if (round_tap_rows != 0U) {
                const auto incumbent = slot_plan();
                const auto fits = [&](unsigned tap_rows) {
                    decoder->set_cohort_draft_taps(tap_rows, binding->round_bytes_per_slot(tap_rows));
                    const auto with_taps = slot_plan();
                    if (wide_dflash && mixed_dflash) return with_taps.slots != 0U;
                    return incumbent.slots == with_taps.slots && incumbent.keep_plane == with_taps.keep_plane;
                };
                if (!fits(round_tap_rows)) {
                    const auto short_taps = std::min(round_tap_rows, MiniDSparkCheckpoint::context_window);
                    if (!(wide_dflash && mixed_dflash) && short_taps < round_tap_rows && fits(short_taps)) {
                        round_tap_rows = short_taps;
                    } else {
                        round_tap_rows = 0U;
                        decoder->set_cohort_draft_taps(0U);
                    }
                }
            }
            // Apply the screened-plane policy once, with the admitted slot size.
            const auto admit_slots = [&] {
                const auto count = mini_serve_kv_slots(*decoder, memory.free, memory.total, budget.device_bytes,
                    opt.kv_bytes, footprint(), slot_cap);
                if (plane != 0U && decoder->screen_device_bytes() == 0U) {
                    plane = 0U;
                    memory = mini_gpu::memory_info();
                }
                return count;
            };
            slot_bytes = footprint().bytes;
            slot_host_kv_bytes = decoder->slot_host_kv_bytes();
            lanes = admit_slots();
            if (calibrated && weight_selection.per_request && opt.speculation &&
                (!windows || (!automatic_weights && lanes < slot_cap)))
                throw std::runtime_error("request weight residency cannot retain the speculative slot");
            const bool keep_wide_dflash = wide_dflash && mixed_dflash && round_tap_rows != 0U;
            if (windows && opt.slots != 0U && lanes < slot_cap && !keep_wide_dflash) {
                // The windows' tapes and scratch would cost a configured slot: the slots win, the lanes decode one row.
                binding.reset();
                round_tap_rows = 0U;
                decoder->set_cohort_draft_taps(0U);
                windows = decoder->set_slot_windows(false);
                windows_declined = "slot capacity";
#if !defined(__HIPCC__)
                window_programs = false;
                decoder->set_window_programs(false);
#endif
                slot_bytes = footprint().bytes;
                memory = mini_gpu::memory_info();
                lanes = admit_slots();
            }
            admission_free = memory.free;
            if (last) {
                incumbent_free = memory.free;
                incumbent_slot_bytes = wide ? footprint().first_resident : slot_bytes;
                incumbent_plane = plane;
            } else if (lanes == 0U) {
                return Admission{};  // a larger candidate holds no slot: the ladder declines it
            }
            if (lanes == 0U)
                throw std::runtime_error("Inkling KV budget holds no session slots (prefill chunk " +
                                         std::to_string(chunk) + " rows, KV and history bytes per slot " +
                                         std::to_string(slot_bytes) + ", free device bytes " +
                                         std::to_string(memory.free) + ")");
            if (last || lanes >= slot_cap)
                require_mini_weight_slot_capacity(lanes, slot_cap, calibrated && !automatic_weights);
            if constexpr (kServeHip) {
                const auto group_spec_limit = round_tap_rows == 0U
                    ? mini_serve_speculation_limit(opt, verify_matches_decode, lanes) : 1U;
                decoder->set_group_refuse_draft_taps(mini_serve_group_refuses_draft_taps(group_spec_limit));
            }
            levers.head = decoder->head();
#if !defined(__HIPCC__)
            programs = decoder->cohort_programs();
#endif
            // The cohort owns the decoder while the server observes its projected-bias dispatches.
            auto* observed = decoder.get();
            Cohort::PrefillPolicy policy;
            if (!kMiniProfile.ladder.empty()) {
                const auto select_prompt = [options = weight_options, device = scope.device_class,
                                            product = scope.cost_device, context = opt.context, chunk, route](
                                               std::uint64_t tokens, std::uint64_t positions, bool receipt,
                                               profile::Resolution* selected) {
                    const auto run = mini_served_prompt_execution({product, context, chunk}, kServeHip && route,
                                                                  tokens, positions);
                    return mini_prompt_moe(options, device, tokens, receipt, selected, run);
                };
                // Resolve the request's MoE arithmetic class and explicit A4W4 projection selection together.
                policy = [select_prompt](MiniResidentDecoder& resident, const serve::CohortPrefillScope& request,
                                         bool first) {
                    profile::Resolution selected;
                    resident.set_moe_w4a4(select_prompt(request.prompt_rows, request.positions, first, &selected));
                    resident.set_prompt_fp8_attention(mini_prompt_fp8_attention(selected));
                    static_cast<void>(resident.set_dense_a4w4(mini_dense_a4w4(selected)));
                };
                // Route classification and execution resolve the same request. Integer prompts keep their solo pass.
                decoder->set_prompt_integer_rows([select_prompt](std::uint64_t tokens, std::uint64_t positions) {
                    profile::Resolution selected;
                    const auto activations = select_prompt(tokens, positions, false, &selected);
                    return activations != moe_core::grouped_w4a4::Activations::bf16 ||
                           mini_prompt_fp8_attention(selected) || (kServeHip && mini_dense_a4w4(selected) != 0U);
                });
                if (opt.sliced_prefill && route) {
                    decoder->set_sliced_prefill_group(true, [select_prompt](std::uint64_t tokens, std::uint64_t positions) {
                        profile::Resolution selected;
                        const auto experts = select_prompt(tokens, positions, false, &selected);
                        return static_cast<std::uint32_t>(experts) | (mini_dense_a4w4(selected) << 8U) |
                               (static_cast<std::uint32_t>(mini_prompt_fp8_attention(selected)) << 16U);
                    });
                }
            }
            const bool co_forward = mini_co_forward_requested(opt.tier, opt.weight_options.tier.env,
                {profile::Phase::prefill, opt.context, lanes, scope.device_class});
            decoder->set_co_forward(co_forward && route && !calibrated && cold_layers == 0U &&
                                    opt.prefill_rows_decoding == 0U && opt.prefill_gap_ms.value_or(0.0) == 0.0);
            // HIP packed decode splits a wide round over the resident pass limit. The slot count still
            // sizes the decoder's logical row images. A lone verify window has its own forward budget.
            auto decode_pass_rows = rows;
#if defined(__HIPCC__)
            if (packed_decode && !wide_rows) decode_pass_rows = std::min(rows, MiniResidentDecoder::kCohortPassRows);
#endif
            const auto forward_rows = std::max({decode_pass_rows, windows ? decoder->max_slot_window() : 1U,
                                                decoder->max_mixed_rows()});
            const auto offered_round = std::max({forward_rows, lanes, decoder->max_mixed_round_rows()});
            const auto round_rows = wide ? std::min(offered_round, round_limit) : offered_round;
            auto candidate =
                std::make_unique<Cohort>(std::move(decoder), opt.context, forward_rows, lanes, std::move(policy),
                                         round_rows);
            const bool request_weights = weight_selection.per_request && calibrated;
            candidate->bind_request_weights(
                [request_weights, governed_sp4 = weight_options.governed_sp4, calibrated, lanes,
                 cuda_sp4 = !kServeHip && mini_cuda_sp4_qualification(weight_options), options = opt.weight_options,
                 device = scope.device_class,
                 product = scope.cost_device, chunk](MiniResidentDecoder& resident,
                                                      const serve::CohortPrefillScope& request) {
                    if (!request_weights) {
                        if (!calibrated) return "incumbent";
                        if (cuda_sp4) return kMiniCudaSp4Identity.data();
                        if (governed_sp4) return "sp4t-attn";
                        return lanes == 1U ? "resident-pack" : "resident-pack-by-width";
                    }
                    const bool compact = mini_serve_request_compact(options, device, {product, 0U, chunk},
                                                                    request, kServeHip);
                    resident.set_request_compact_weights(compact);
                    return compact ? "sp4t-attn" : "incumbent";
                }, request_weights && automatic_weights);
            lanes_bound = binding != nullptr;
            if (binding) lanes_name = binding->drafters_name();
            if (binding) candidate->bind_lanes(std::move(binding));
#if !defined(__HIPCC__)
            // Every window width captured now, slots allocated and slot 0 empty (MiniResidentDecoder::
            // prewarm_window_programs): no capture wall enters a served decode; prompts keep the programs.
            window_prewarmed = window_programs ? observed->prewarm_window_programs() : 0U;
#endif
            projected_bias_dispatches = nullptr;
            if (opt.attn_projected_bias)
                projected_bias_dispatches = [observed] { return observed->projected_attention_dispatches(); };
            return Admission{std::move(candidate), lanes};
        };
        // A candidate's slots cannot exceed the incumbent's budget with its slot 0 returned and the candidate's own
        // slot 0 taken (its row-scaled workspaces are never smaller than the incumbent's): host arithmetic only. An
        // implicit CUDA chunk (and the explicit HIP tall-chunk option) has more than one candidate; the bound leaves
        // verify tapes out, so it can only over-estimate and the candidate's own load decides.
        const auto bound = [&](std::uint32_t chunk) -> std::uint32_t {
            const auto memory = mini_gpu::memory_info();
            if (wide) {
                const auto slot = MiniResidentDecoder::held_back_slot_footprint(opt.context, chunk, 1U,
                    mini_kv_form(opt.kv), opt.kv_host_tail_rows, opt.kv_paged, true);
                const auto before_slot = incumbent_free + incumbent_slot_bytes;
                const auto free = before_slot > slot.first_resident ? before_slot - slot.first_resident : 0U;
                return serve::resident_kv_slots_with_plane(free, memory.total, budget.device_bytes,
                    opt.kv_bytes, slot, slot_cap, incumbent_plane).slots;
            }
            const auto bytes = MiniResidentDecoder::held_back_slot_bytes(opt.context, chunk, rows, mini_kv_form(opt.kv),
                                                                      opt.kv_host_tail_rows, opt.kv_paged);
            const std::uint64_t returned = incumbent_free + incumbent_slot_bytes;
            const std::uint64_t room = opt.kv_paged ? incumbent_free : returned > bytes ? returned - bytes : 0U;
            return serve::resident_kv_slots_with_plane(room, memory.total, budget.device_bytes, opt.kv_bytes, bytes,
                                                       slot_cap, incumbent_plane, !opt.kv_paged).slots;
        };
        chunk_slot_floor = calibrated && !automatic_weights ? 0U : geometry.chunk_slot_floor;
        auto admitted = serve::load_with_chunk_ladder(ladder.view(), slot_cap, std::cerr, load, bound, chunk_slot_floor);
        chunk_rows = admitted.chunk;
        return std::move(admitted.service);
    });
    // The served route lever as admitted: at the command line's chunk only (a smaller candidate runs held-back).
    const bool served_route = opt.served_cli_route && chunk_rows == opt.prefill_rows;
    const bool cohort_verify_matches_decode = packed_decode;
    auto shown = opt;
    shown.served_cli_route = served_route;
    if (opt.served_cli_route && !served_route)
        std::cerr << "Inkling served_route declined: the command line's chunk " << opt.prefill_rows
                  << " rows could not keep the slot target; held-back route at chunk " << chunk_rows << " rows\n";
    std::cerr << "kv_layout=" << (opt.kv_paged ? "paged128" : "linear") << '\n';
    if (opt.kv_paged || opt.kv.changes_output() || opt.kv_host_tail_rows != 0U)
        std::cerr << "Inkling KV schedule=eager-resident\n";
    if (opt.kv_host_tail_rows != 0U)
        std::cerr << "kv_placement=device+mapped-host host_tail_rows=" << opt.kv_host_tail_rows
                  << " host_kv_bytes_per_slot=" << slot_host_kv_bytes
                  << " total_host_kv_bytes=" << slot_host_kv_bytes * lanes << '\n';
    const auto ready_memory = mini_gpu::memory_info();
    std::cerr << "Inkling " << backend << " slots " << lanes << " context " << opt.context
              << " slots_requested " << requested << " slot_cap " << slot_cap << " slot_target " << opt.lane_target
              << " chunk_slot_floor " << chunk_slot_floor
              << " weight_routing " << (cohort->live_decode_weight_routes() ? "live-width" : "instance")
              << " physical_rows " << cohort->rows_per_forward() << " round_rows " << cohort->rows_per_round()
              << " wide_reservation " << (wide ? "on" : "off")
              << " verify_rows " << cohort->max_batch_verify_rows()
              << " wide_cohort " << ((wide_rows || !kServeHip) && cohort->rows_per_forward() > exec::kStepMaskRows ? "on" : "off")
              << " slot_limit " << (lanes < slot_cap ? "resident-memory" : slot_cap < requested ? "geometry" : "requested")
              << " prefill_chunk " << chunk_rows
              << " co_forward_requested " << ((opt.co_forward_requested || cohort->forward_prompt_rows().enabled()) ? "on" : "off")
              << " co_forward_tokens " << cohort->forward_prompt_rows().co_forward_rows
              << " moe_decode " << mini_decode_form_name(packed_decode)
              << " wide_moe " << (wide_grouped_moe.min_rows != 0U &&
                                    std::min(rows, lanes) >= wide_grouped_moe.min_rows
                  ? lowprec::kGroupedBf16DecodeIdentity : std::string_view("off"))
              << " " << opt.kv.identity()
              << " KV and history bytes per slot " << slot_bytes
              << " slot budget free bytes " << admission_free
              << " resident_ready_bytes " << ready_memory.total - ready_memory.free
              << " resident_slot_bytes " << slot_bytes * lanes
              << " profile " << mini_profile_name(opt.tier)
              << " moe_prefill " << moe_core::grouped_w4a4::identity(opt.moe_w4a4)
              << (opt.fp8_attention ? " prefill_attention qkvr-wo-row-e4m3@1" : "")
              << (opt.sliced_prefill ? " prefill_batch " : "")
              << (opt.sliced_prefill ? cohort->prompt_group_capacity().reason : "")
              << (opt.route_prune ? " route_prune " : "") << (opt.route_prune ? kMiniRoutePrune : std::string_view{})
              << " served_route " << mini_served_route_startup_field(shown, cohort->prompt_tail_rows())
              << " prepared_round_fold " << mini_round_fold_startup_field(opt, levers)
              << " verify_rows "
              << mini_verify_rows_name(mini_served_verify_rows(levers.verify_rows, lanes), opt.verify_rows)
              << " down_image " << mini_down_image_name(levers.down_image, opt.combine_image)
              << " dense_a4w4 " << (levers.dense_a4w4 ? opt.dense_a4w4 : 0U)
              << " head " << mini_head_field(levers.head)
              << " experts " << (!opt.expert_affine4_dir.empty() ? "affine4" : opt.experts_sp3 ? "sp3" : opt.experts_nvfp4 ? "nvfp4" : "checkpoint")
              << " speculation " << (windows ? "auto" : opt.speculation_requested ? "declined" : "off")
              << " verify_window_rows " << cohort->max_window(0U)
              << " prefill_route " << (cohort->prefill_emits_first() ? "emits-first" : "plain")
              << " weight_storage " << weights.storage.name << '@' << weights.storage.revision
              << (weights.head_storage != weights.storage ? " weight_head_storage " : "")
              << (weights.head_storage != weights.storage ? weights.head_storage.name : "")
#if !defined(__HIPCC__)
              << " cohort_programs " << (programs.enabled ? "on" : "off")
              << " widths " << exec::cohort_widths_name(programs.widths)
              << " graph_output " << (programs.capture_output ? "requested" : "off")
#endif
              << " weight_status " << profile::status_name(weights.status) << " (" << weights.reason << ")"
              << (weights.turbo_quality.empty() ? "" : " turbo_quality ") << weights.turbo_quality << '\n'
              << weight::weight_load_regime_receipt(weights) << '\n';
    // The command line's speculation line (mini_speculation_line), with the decoder's admission.
    auto speculation = opt.speculation_policy;
    if (speculation.admitted && !windows) speculation.reason = windows_declined;
    speculation.admitted = windows;
    std::cerr << mini_speculation_line(speculation, opt.verify_rows) << '\n';
    if (windows) {
        // Learned arms use slot 0's tap plane. Each other lane has its own lookup context.
        for (auto* found : {&drafter, &drafters.block})
            if (!lanes_bound && found->enabled()) *found = spec::decline_drafter(*found, "verify windows declined");
        std::cerr << spec::drafter_receipt("served", drafter) << '\n';
        std::cerr << spec::drafter_receipt("served-block", drafters.block) << '\n';
        if (round_tap_rows != 0U)
            std::cerr << "Inkling " << backend << " mixed drafter tap_rows=" << round_tap_rows << '\n';
        std::cerr << "Inkling lane_speculation on max_live "
                  << (mixed_requested && cohort->max_round_verify_rows() > cohort->lanes()
                         ? mini_serve_speculation_limit(opt, cohort_verify_matches_decode, lanes)
                         : serve::lane_speculation_max_live(1U))
                  << " drafter " << lanes_name << '\n';
#if !defined(__HIPCC__)
        std::cerr << "Inkling verify window programs "
                  << (window_programs ? "on prewarmed " + std::to_string(window_prewarmed)
                                      : window_programs_declined ? std::string("declined (unproven for this profile)")
                                                                 : std::string("off"))
                  << '\n';
#endif
    }
    // Prompt pieces beside decoding lanes (mini_serve_pieces): the shared long pieces where the admitted route cuts
    // prompt rows (CUDA either route, HIP the command line's route), the short ones on the HIP held-back route.
    const auto pieces = mini_serve_pieces(kServeHip, served_route);
    return {std::move(cohort), weights, std::move(projected_bias_dispatches), chunk_rows, pieces, served_route,
            cohort_verify_matches_decode};
}

} // namespace strix::inkling2
