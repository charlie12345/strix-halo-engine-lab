        // --pair-mode=disaggregate on the HTTP server (strix/pair/disaggregate_serve.hpp binds the request contract).
        // Both ranks hold the whole model. Rank 0 owns the listener, every local prompt and every decode step. For a
        // prompt the pair regime rule admits, both ranks run the tiled prefill over the whole-layer cut (rank 0 the
        // layers before it, rank 1 the rest and the head) and rank 1 hands its layer state and the terminal logits to
        // rank 0 (qwen_pp::handoff_overlap, the CLI handoff's transfer). Rank 0 runs any serial prompt rows and the
        // decode on the whole model. Prompts the rule does not pair never touch the link.
        namespace pd = strix::pair::disaggregate;
        const auto rank = QwenDeployment::rank();
        auto& wire = *disaggregate_link;
        if (!options.http_serve) throw std::logic_error("disaggregate executor outside HTTP serving");
        if (!known_prefill_plan || !known_prefix_backend || !deferred_moe || moe_overlap || gdn_islands || graph)
            throw std::invalid_argument("--pair-mode=disaggregate needs the tiled prefill and direct eager D1 launchers");
        const auto layers = static_cast<std::uint32_t>(model.hidden_layers);
        // The CLI pair prefill's whole-layer cut rule (STRIX_QWEN_PF_PIPE_CUT pins it), after the PLE prelude.
        const auto legal = strix::qwen_pp::legal_cuts(compiled.execution.steps, strix::SerialOp::attn_hyper_mix,
            strix::SerialOp::attn_inject, true, layers);
        const auto cut = strix::qwen_pp::parse_cut(::strix::levers::raw("STRIX_QWEN_PF_PIPE_CUT"), legal,
            strix::qwen_pp::PairGeometry::of(model.hidden_layers, model.hidden_size, model.hc_count));
        if (model.ple_layer_1based > cut) throw std::invalid_argument("--pair-mode=disaggregate requires a whole-layer cut after PLE");
        strix::pair::PairHello execution_hello;
        execution_hello.protocol = 0x51574447U; // QWDG
        execution_hello.rank = rank;
        execution_hello.model_sha256 = mapped.file_sha256().bytes;
        execution_hello.profile = compiled.kernel_plan_identity;
        execution_hello.route = compiled.execution_identity;
        execution_hello.context = options.context_tokens;
        execution_hello.slots = 1U;
        execution_hello.max_rows = known_prefill_plan->logical_rows;
        execution_hello.contract = {cut, session.state_layout_identity, known_prefill_plan->prefill_execution_identity,
                                    known_prefill_plan->prefill_kernel_plan_identity, model.vocab_size,
                                    options.qwen_pair_native_tail ? 1U : 0U};
        constexpr std::string_view execution_fields[] = {"layer cut", "state layout", "prefill execution",
                                                         "prefill kernels", "vocabulary", "native tile tail"};
        (void)strix::pair::exchange_hello(execution_hello,
            [&](auto out, auto in) { wire.exchange_control(out, in); }, execution_fields);
        std::fprintf(stderr, "qwen-disaggregate rank=%u cut=%u tile-rows=%u context=%llu role=%s\n", rank, cut,
            static_cast<unsigned>(known_prefill_plan->logical_rows), static_cast<unsigned long long>(options.context_tokens),
            rank == 0U ? "listener+decode" : "prefill-peer");

        auto stage_resources = deferred_moe->resources();
        const auto initial_session = session;
#include "hip_qwen_pair_tiled_prefill.inc"
        const auto select = [&](std::span<const float> logits) {
            return strix::select_greedy_token(logits, model.vocab_size);
        };
        // One whole-model row on rank 0 (serial prompt rows after the tiled frames and every decode step).
        const auto whole_row = [&](std::uint32_t input) -> std::uint32_t {
            deferred_moe->begin();
            try {
                strix::HipLaunchScope launch_scope(deferred_moe->scope());
                (void)strix::execute_serial_token(compiled, session, stage_resources, input, direct_dispatcher,
                    [&] { deferred_moe->complete_before_commit(); });
            } catch (...) {
                deferred_moe->abort();
                throw;
            }
            const auto lm = strix::resolve_execution_buffer(compiled.execution_identity, compiled.arena,
                memory.scratch(), lm_io.writes.front());
            std::vector<float> logits(static_cast<std::size_t>(model.vocab_size));
            strix::hip_check(hipMemcpy(logits.data(), reinterpret_cast<const void*>(lm.address),
                logits.size() * sizeof(float), hipMemcpyDeviceToHost), "disaggregate logits");
            return select(logits);
        };
        // The state rank 1 computed ([cut, L) at the tiled frontier) and, when the frames end the prompt, its
        // terminal logits: rank 1 produces, rank 0 installs. Both ranks derive the same parts from the agreed frames.
        const auto handoff = [&](bool producer, const strix::pair::PrefillFramePlan& frames, std::size_t prompt_rows,
                                 std::vector<float>& logits) {
            strix::hip_check(hipDeviceSynchronize(), "disaggregate handoff state fence");
            std::vector<std::pair<strix::qwen_pp::StatePart, strix::SessionStateAddress>> views;
            for (const auto& view : strix::resolve_layer_states(state_layout, memory.state(), model, cut, layers, session.next_position))
                views.push_back({{view.layer, static_cast<std::uint32_t>(view.state.component), view.state.bytes}, view.state});
            std::vector<strix::qwen_pp::StatePart> parts;
            for (const auto& view : views) parts.push_back(view.first);
            const bool with_logits = frames.rows == prompt_rows;
            if (with_logits) {
                parts.push_back({layers, 0xffffffffU, model.vocab_size * sizeof(float)});
                if (!producer) logits.assign(static_cast<std::size_t>(model.vocab_size), 0.0f);
                else if (logits.size() != model.vocab_size) throw std::logic_error("disaggregate handoff has no terminal logits");
            }
            auto staging = strix::qwen_pp::make_hip_state_staging();
            const auto bytes = strix::qwen_pp::handoff_overlap(producer, parts,
                known_prefill_plan->prefill_execution_identity ^ frames.identity ^ session.state_layout_identity,
                session.next_position, cut, *staging,
                [&](std::span<const std::byte> data) { wire.send(data); },
                [&](std::span<std::byte> data) { wire.receive(data); },
                [&](bool save, std::size_t index, std::uint64_t offset, std::span<std::byte> data) {
                    if (index == views.size()) {
                        auto logits_bytes = std::as_writable_bytes(std::span(logits)).subspan(static_cast<std::size_t>(offset), data.size());
                        if (save) std::copy(logits_bytes.begin(), logits_bytes.end(), data.begin());
                        else std::copy(data.begin(), data.end(), logits_bytes.begin());
                    } else {
                        staging->copy_device(save, reinterpret_cast<void*>(views[index].second.address + offset), data);
                    }
                }, [](std::span<const std::byte> data) { return strix::dist::crc32c(data); },
                [&] { wire.abort("disaggregate handoff state transfer failed"); }, layers);
            strix::hip_check(hipDeviceSynchronize(), "disaggregate handoff installed state fence");
            return bytes;
        };
        const pd::Limits limits{options.context_tokens, model.vocab_size};
        const pd::Link link{[&](std::span<const std::byte> bytes) { wire.send(bytes); },
                            [&](std::span<std::byte> bytes) { wire.receive(bytes); },
                            [&](const std::string& why) { wire.abort(why); }};
        if (rank == 1U) {
            pd::Peer peer(link, limits, [&](std::span<const std::uint32_t> prompt, std::uint64_t) {
                const auto start = std::chrono::steady_clock::now();
                auto tiled = qwen_pair_tiled_prefill(prompt, 1U, cut, &wire);
                std::vector<float> logits = tiled.logits ? std::move(*tiled.logits) : std::vector<float>{};
                const auto bytes = handoff(true, tiled.frames, prompt.size(), logits);
                std::fprintf(stderr, "qwen-disaggregate rank=1 rows=%zu frames=%llu handoff-bytes=%llu seconds=%.6f\n",
                    prompt.size(), static_cast<unsigned long long>(tiled.frames.units), static_cast<unsigned long long>(bytes),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            });
            const auto served = peer.serve();
            std::fprintf(stderr, "qwen-disaggregate rank=1 shutdown jobs=%llu\n", static_cast<unsigned long long>(served));
            // Rank 1 never owns an HTTP listener: under strix-serve it ends as the idle pair rank.
            return scoped ? strix::qwen::pair_idle_status : 0;
        }
        // The CLI pair route's per-prompt rule (choose_prompt_route) on the served tile: a prompt it keeps on one node
        // is local. Without a measured cost bucket it is the conservative end-to-end estimate.
        const pd::PairRule rule = [&](std::uint64_t prompt_rows) {
            const auto route = strix::qwen_pp::choose_prompt_route(prompt_rows, known_prefill_plan->logical_rows, nullptr, {});
            return pd::PairRows{route.prefix, route.reason};
        };
        pd::Coordinator coordinator(link, limits, rule,
            [&](std::span<const std::uint32_t> prompt, const pd::RouteDecision& route) -> std::uint32_t {
                const bool paired = route.route == pd::Route::paired;
                auto tiled = qwen_pair_tiled_prefill(prompt, 0U, cut, paired ? &wire : nullptr);
                if (paired) {
                    std::vector<float> logits;
                    (void)handoff(false, tiled.frames, prompt.size(), logits);
                    if (tiled.frames.rows == prompt.size()) tiled.logits = std::move(logits);
                }
                std::optional<std::uint32_t> next;
                if (tiled.logits) next = select(*tiled.logits);
                for (auto i = static_cast<std::size_t>(tiled.frames.rows); i < prompt.size(); ++i) next = whole_row(prompt[i]);
                if (session.next_position != prompt.size() || !next)
                    throw std::logic_error("disaggregate prefill frontier differs from the prompt");
                return *next;
            }, whole_row);
        // Preserve a bounded transport timeout while the link is idle (the coordinator serializes link use).
        std::exception_ptr idle_error;
        std::mutex idle_mutex;
        std::condition_variable_any idle;
        std::jthread keepalive([&](std::stop_token stop) {
            std::unique_lock lock(idle_mutex);
            while (!stop.stop_requested()) {
                idle.wait_for(lock, stop, std::chrono::seconds(15), [] { return false; });
                if (stop.stop_requested()) break;
                lock.unlock();  // the coordinator serializes the link; never hold the request gate across link I/O
                std::exception_ptr failure;
                try { coordinator.keepalive(); }
                catch (...) { failure = std::current_exception(); }
                lock.lock();
                if (failure) { idle_error = failure; return; }
            }
        });
        strix::serve::DeploymentCallbacks callbacks = deployment.callbacks(strix::decode_cli::http_request_contract(options));
        callbacks.deployment_json = [&] {
            auto out = strix::serve::Json::object();
            out.set("schema", strix::serve::Json("strix-pair-disaggregate/v1"));
            if (pair_decision) out.set("pair_mode", strix::pair::mode_json(*pair_decision));
            out.set("cut", strix::serve::Json(static_cast<std::uint64_t>(cut)));
            const auto counters = coordinator.counters();
            out.set("paired_requests", strix::serve::Json(counters.paired));
            out.set("local_requests", strix::serve::Json(counters.local));
            out.set("failed_requests", strix::serve::Json(counters.failed));
            out.set("link", strix::serve::Json(coordinator.lost().empty() ? std::string("serving") : "lost: " + coordinator.lost()));
            return out.dump();
        };
        const strix::decode_cli::MtpServeRunner run = [&](const strix::decode_cli::MtpServeRequest& request) {
            {
                std::lock_guard lock(idle_mutex);
                if (idle_error) {
                    // A dead idle link only removes the paired route; the coordinator already routes locally.
                    try { std::rethrow_exception(idle_error); }
                    catch (const std::exception& e) { std::fprintf(stderr, "qwen-disaggregate keepalive failed: %s\n", e.what()); }
                    idle_error = nullptr;
                }
            }
            return strix::decode_cli::run_disaggregate_http_request(coordinator, request);
        };
        strix::decode_cli::make_http_serve(options, "disaggregate pair, profile " + std::string(optimization_profile.selected) +
            ", context " + std::to_string(options.context_tokens), {}, startup_preflight, release_assets,
            {}, callbacks, scoped)(run, false);
        keepalive.request_stop();
        idle.notify_all();
        keepalive.join();
        try { coordinator.shutdown(); }
        catch (const std::exception& e) { std::fprintf(stderr, "qwen-disaggregate shutdown: %s\n", e.what()); }
        return 0;
