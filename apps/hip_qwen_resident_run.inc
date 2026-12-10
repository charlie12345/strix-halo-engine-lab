        // Only the coordinator serves HTTP. The peer owns the tail of every
        // admitted epoch and never enters the legacy prefill-state handoff.
        namespace qr = strix::qwen_resident;
        const auto rank = resident_pair.rank;
        const auto cut = resident_pair.route.cut;
        auto& wire = *resident_pair.link;
        if (!known_prefill_plan || !known_prefix_backend || !deferred_moe || moe_overlap || gdn_islands || graph)
            throw std::invalid_argument("layer-pair-serve needs the tiled prefill and direct eager D1 launchers");
        const auto first = std::find_if(compiled.execution.steps.begin(), compiled.execution.steps.end(),
            [&](const auto& step) { return step.layer == cut; });
        if (first == compiled.execution.steps.end() || first->op != strix::SerialOp::attn_hyper_mix ||
            model.ple_layer_1based > cut)
            throw std::invalid_argument("layer-pair-serve requires a whole-layer HC cut after PLE");
        strix::pair::PairHello execution_hello;
        execution_hello.protocol = 0x51575245U; // QWRE
        execution_hello.rank = rank;
        execution_hello.profile = compiled.kernel_plan_identity;
        execution_hello.route = compiled.execution_identity;
        execution_hello.contract = {session.state_layout_identity, known_prefill_plan->prefill_execution_identity,
                                    known_prefill_plan->prefill_kernel_plan_identity, options.qwen_pair_native_tail ? 1U : 0U};
        constexpr std::string_view execution_fields[] = {"state layout", "prefill execution", "prefill kernels", "native tile tail"};
        (void)strix::pair::exchange_hello(execution_hello, resident_pair.exchange(), execution_fields);

        qr::SerialStage stage(rank, cut, static_cast<std::size_t>(qr::shape_of(model).decode_seam_row_bytes()), direct_dispatcher, wire);
        auto stage_resources = deferred_moe->resources();
        if (rank == 1) stage_resources.ple_prefetch = nullptr;
        const auto initial_session = session;
        const bool print_logits = strix::envcfg::flag("STRIX_QWEN_PAIR_LOGITS_DIGEST", false);
        const auto select = [&](std::span<const float> logits, std::uint64_t position) {
            if (print_logits) std::cerr << "qwen-resident logits position=" << position << " sha256="
                << strix::model_content_identity_hex(strix::sha256_bytes(std::as_bytes(logits))) << '\n';
            return strix::select_greedy_token(logits, model.vocab_size);
        };
        const auto serial_row = [&](std::uint32_t input) -> std::optional<std::uint32_t> {
            deferred_moe->begin();
            try {
                strix::HipLaunchScope launch_scope(deferred_moe->scope());
                (void)strix::execute_serial_token(compiled, session, stage_resources, input, stage,
                    [&] { deferred_moe->complete_before_commit(); });
            } catch (...) {
                deferred_moe->abort();
                throw;
            }
            if (rank == 0) return {};
            const auto lm = strix::resolve_execution_buffer(compiled.execution_identity, compiled.arena,
                memory.scratch(), lm_io.writes.front());
            std::vector<float> logits(static_cast<std::size_t>(model.vocab_size));
            strix::hip_check(hipMemcpy(logits.data(), reinterpret_cast<const void*>(lm.address),
                logits.size() * sizeof(float), hipMemcpyDeviceToHost), "resident pair logits");
            return select(logits, session.next_position - 1U);
        };
#include "hip_qwen_pair_tiled_prefill.inc"
        const auto prefill = [&](std::span<const std::uint32_t> prompt) -> std::optional<std::uint32_t> {
            auto tiled = qwen_pair_tiled_prefill(prompt, rank, cut, &wire);
            std::optional<std::uint32_t> next;
            if (tiled.logits) next = select(*tiled.logits, session.next_position - 1U);
            for (auto i = static_cast<std::size_t>(tiled.frames.rows); i < prompt.size(); ++i) next = serial_row(prompt[i]);
            if (session.next_position != prompt.size()) throw std::logic_error("resident prefill frontier differs from the prompt");
            return next;
        };
        qr::DecodePair pair_runner(rank, *resident_pair.session, [&](auto bytes) { wire.send(bytes); },
            [&](auto bytes) { wire.receive(bytes); }, options.context_tokens, model.vocab_size, prefill, serial_row);
        if (rank == 1) { pair_runner.serve_peer(); return 0; }
        if (options.http_serve) {
            // Preserve a bounded transport timeout while the server is idle.
            std::mutex pair_io;
            std::condition_variable_any idle;
            std::exception_ptr idle_error;
            std::jthread keepalive([&](std::stop_token stop) {
                std::unique_lock lock(pair_io);
                while (!stop.stop_requested()) {
                    idle.wait_for(lock, stop, std::chrono::seconds(15), [] { return false; });
                    if (stop.stop_requested()) break;
                    try { pair_runner.keepalive(); }
                    catch (...) { idle_error = std::current_exception(); return; }
                }
            });
            strix::serve::DeploymentCallbacks callbacks;
            callbacks.deployment_json = [&] { return resident_pair.json().dump(); };
            callbacks.deployment_id = [&] { return resident_pair.route.digest; };
            const strix::decode_cli::MtpServeRunner run = [&](const strix::decode_cli::MtpServeRequest& request) {
                std::unique_lock pair_lock(pair_io);
                if (idle_error) std::rethrow_exception(idle_error);
                qr::AbortOnUnwind request_abort(&wire);
                return strix::decode_cli::run_resident_http_request(pair_runner, request);
            };
            strix::decode_cli::make_http_serve(options, "resident layer pair", {}, startup_preflight, release_assets,
                {}, callbacks, scoped)(run, false);
        } else {
            auto tokens = strix::serve::Json::array();
            std::uint64_t count = 0;
            qr::DecodePair::Emit emit;
            if (options.generate_tokens) emit = [&](std::uint32_t token) {
                tokens.push(strix::serve::Json(static_cast<std::uint64_t>(token)));
                return ++count < options.generate_tokens && token != generation_eos;
            };
            pair_runner.request(options.tokens, emit);
            auto output = strix::serve::Json::object();
            output.set("generated_tokens", std::move(tokens));
            output.set("resident_pair", resident_pair.json());
            std::cout << output.dump() << '\n';
        }
        pair_runner.shutdown();
        return 0;
