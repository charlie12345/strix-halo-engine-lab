#include "gemma4/engine/cohort_service.hpp"

#include "strix/env_flags.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/request_fields.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <utility>

namespace strix::gemma4::engine {
namespace {

namespace sv = strix::serve;
constexpr std::uint32_t kRows = 8U;  // the native decode/verify frame

class Slots {
public:
    explicit Slots(Backend& backend) : backend_(backend) {}

    void allocate_slots(std::uint32_t slots) { slots_.resize(slots); }
    void release_slot(std::uint32_t lane) { slots_.at(lane).state.reset(); }
    void bind_slot(std::uint32_t lane, std::uint64_t, std::span<const std::uint32_t> traits) {
        slots_.at(lane).scores = !traits.empty() && traits.front() != 0U;
    }
    void prefill_scope(const sv::CohortPrefillScope& scope) {
        admitted_ = scope.positions == 0U ? backend_.config().max_positions
            : static_cast<std::uint32_t>(std::min<std::uint64_t>(scope.positions, backend_.config().max_positions));
    }

    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> ids, bool first) {
        if (!first || ids.empty()) throw std::logic_error("Gemma4 cohort requires a whole prompt");
        auto& slot = slots_.at(lane);
        auto& state = slot.state;
        state = backend_.create_stream(admitted_);
        state->bind_request(static_cast<std::uint32_t>(ids.size()), 1U);
        for (std::size_t at = 0; at + 1U < ids.size();) {
            const auto width = prompt_chunk_rows(ids.size(), at, state->frontier(), backend_.prefill_chunk_rows());
            if (width != 0U) {
                auto txn = state->begin();
                backend_.prefill_rows(*txn, ids.subspan(at, width), HiddenDemand::none, false);
                txn->commit(width);
                at += width;
            } else {
                const auto rows = std::min<std::size_t>(kRows, ids.size() - at - 1U);
                auto txn = state->begin();
                std::array<RowPlan, kRows> plan{};
                for (std::size_t i = 0; i < rows; ++i)
                    plan[i] = {lane, 0U, txn->frontier() + i, ids[at + i], txn.get(), i, true, false, false, false};
                (void)backend_.forward_rows(std::span(plan).first(rows));
                txn->commit(rows);
                at += rows;
            }
        }
        std::uint32_t top = 0U;
        decode_slots(std::span(&lane, 1U), ids.last(1U), std::span(&top, 1U), slot.scores);
        return top;
    }

    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const { return backend_.config().vocab; }
    [[nodiscard]] sv::CohortVerifyWork decode_slot_work() const {
        const auto rows = static_cast<std::uint32_t>(reply_.rows);
        return {.physical_rows = rows, .passes = 1U, .max_pass_rows = rows};
    }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        std::ranges::copy(logits(row), out.begin());
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> top, bool scores) {
        std::array<std::unique_ptr<KvTxn>, kRows> transactions;
        std::array<RowPlan, kRows> plan{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            auto& txn = transactions[row];
            txn = slots_.at(lanes[row]).state->begin();
            plan[row] = {lanes[row], 0U, txn->frontier(), ids[row], txn.get(), row, true, false, scores, false};
        }
        reply_ = backend_.forward_rows(std::span(plan).first(lanes.size()));
        const bool device_picks = reply_.selected.size() == lanes.size();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (device_picks) top[row] = reply_.selected[row];
            else {
                const auto values = logits(row);
                top[row] = static_cast<std::uint32_t>(std::ranges::max_element(values) - values.begin());
            }
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) transactions[row]->commit(1U);
    }

private:
    [[nodiscard]] std::span<const float> logits(std::size_t row) const {
        const auto vocab = logit_width();
        if (row >= reply_.rows || reply_.logits.size() != reply_.rows * vocab)
            throw std::runtime_error("Gemma4 cohort: target did not return logits");
        return std::span(reply_.logits).subspan(row * vocab, vocab);
    }
    Backend& backend_;
    struct Lane { std::unique_ptr<StreamState> state; bool scores = false; };
    std::vector<Lane> slots_;
    std::uint32_t admitted_ = 0U;
    ForwardResult reply_;
};

sv::CohortConfig schedule(std::uint32_t context) {
    sv::CohortConfig config;
    config.prompt_slice = context;
    config.context_draft = false;
    config.max_draft = 0U;
    config.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
    return config;
}

sv::CohortSessionHooks request_hooks(std::uint32_t vocab) {
    sv::CohortSessionHooks hooks;
    hooks.validate = [vocab](const sv::GenerationJob& job) {
        if (job.prompt.empty() || job.copy_rows || job.window_rows ||
            std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid Gemma4 cohort prompt or per-request row override");
    };
    hooks.prepare = [](const sv::GenerationJob&, sv::CohortRequest& req) {
        req.traits = {static_cast<std::uint32_t>(token_sampling_enabled(req.sampling))};
    };
    return hooks;
}

class PlainService final : public sv::SessionService {
public:
    PlainService(const ServePreparation& p, SessionAssets assets, const std::string& input)
        : assets_(std::move(assets)), settings_(p),
          stops_{assets_.tokenizer->find("<eos>"), assets_.tokenizer->find("<turn|>")},
          backend_(std::make_unique<Slots>(*assets_.backend), assets_.backend->config().max_positions, kRows,
                   static_cast<std::uint32_t>(serve_slots(p.deployment_slots)),
                   [](Slots& slots, const sv::CohortPrefillScope& scope, bool) { slots.prefill_scope(scope); }),
          session_(queue_, backend_, schedule(backend_.max_positions()), request_hooks(assets_.backend->config().vocab)),
          api_(configure(), sv::ApiTokenizerBinding(gemma4::serve::api_tokenizer(assets_.tokenizer)), queue_,
               backend_.max_positions(), backend_.supports_final_logits()) {
        if (!input.empty()) {
            std::cout << sv::run_token_cli(runtime(), queue_, input,
                static_cast<std::uint32_t>(p.options.request.max_tokens), stops_).dump() << '\n';
            startup_ = 0;
        }
    }

    sv::SessionRuntime& runtime() override { return session_.runtime(); }
    std::optional<int> startup() override { return startup_; }
    void handle(const sv::HttpRequest& request, sv::HttpResponseWriter& writer) override {
        api_.handle(request, writer);
    }
    void configure_listener(sv::HttpServerConfig& config) const override {
        if (settings_.bind_given) config.bind_address = settings_.options.bind;
        if (settings_.port_given) config.port = settings_.options.port;
    }

private:
    [[nodiscard]] sv::ApiConfig configure() const {
        sv::ApiConfig config;
        config.model_id = "nemotron-bolt-e4b";
        config.engine_description = "Gemma4 plain completion cohort";
        config.deployment = settings_.deployment;
        const auto& request = settings_.options.request;
        config.default_temperature = request.sampling.temperature;
        config.default_top_p = request.sampling.top_p;
        config.default_top_k = request.sampling.top_k;
        config.default_min_p = request.sampling.min_p;
        config.default_seed = request.sampling.seed;
        config.float_sampling_parameters = true;
        config.default_max_tokens = static_cast<std::uint32_t>(request.max_tokens);
        config.strict_context_limit = true;
        config.request_timings = true;
        config.stop_tokens.assign(stops_.begin(), stops_.end());
        config.responses = false;
        config.ollama_api = false;
        config.validate_request = [](const sv::HttpRequest& req, const sv::Json& body) {
            if (req.path == "/v1/chat/completions" || req.path == "/v1/messages" || req.path == "/v1/responses")
                throw sv::RequestFieldError("route", "the Gemma4 cohort serves /v1/completions");
            if (body.find("dflash")) throw sv::RequestFieldError("dflash", "the Gemma4 cohort uses plain decode");
        };
        session_.configure_api(config);
        return config;
    }

    SessionAssets assets_;
    ServePreparation settings_;
    std::array<std::uint32_t, 2> stops_;
    sv::FixedKvCohort<Slots> backend_;
    sv::GenerationQueue queue_;
    sv::CohortSession session_;
    sv::ApiService api_;
    std::optional<int> startup_;
};

} // namespace

std::unique_ptr<sv::SessionService> make_cohort_service(const ServePreparation& p, SessionAssets assets,
                                                       const std::string& prompt_u32) {
    return std::make_unique<PlainService>(p, std::move(assets), prompt_u32);
}

} // namespace strix::gemma4::engine
