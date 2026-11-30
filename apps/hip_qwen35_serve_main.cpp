#include "strix/env_flags.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/hip_engine.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/run.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include "strix/session/speculation_default.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <csignal>
#include <iostream>
#include <memory>
#include <string_view>
#include <utility>

namespace {
namespace q = strix::qwen35;
namespace sv = strix::serve;

std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void stop(int) { stopping.store(true, std::memory_order_relaxed); }

struct Options {
    std::string model;
    sv::HttpServerConfig http;
    q::HipEngineOptions engine;
    sv::PrefillGroupPolicy prompt_groups;
    std::uint32_t slots = 8;
    bool draft = true, mtp = true, mixed = true, trace = false;
};

// Per-lane MTP drafts of the packed cohort: the model's MTP layer (in the GGUF) on each slot's own MTP cache, every
// asked lane drafted in one MTP round (HipEngine::mtp_slot_rows).
using Drafts = sv::SlotMtpDrafts<q::HipEngine, q::HipChainDev>;
static_assert(strix::spec::MtpRoundEngine<q::HipEngine>, "HipEngine: MTP round hook");

std::uint32_t number(std::string_view text, std::string_view option) {
    std::uint32_t value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument(std::string(option) + " expects an unsigned integer");
    return value;
}

Options parse(int argc, char** argv) {
    Options o;
    constexpr auto group_rows = sv::PrefillGroupPolicy::kDefaultMaxRows;
    o.prompt_groups = sv::PrefillGroupPolicy::from_env([](const char* name) {
        const char* value = strix::envcfg::text(name);
        return std::string(value ? value : "");
    }, sv::PrefillGroupPolicy::Mode::automatic, group_rows + 1U);
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto next = [&]() -> std::string_view {
            if (++i == argc) throw std::invalid_argument(std::string(flag) + " needs a value");
            return argv[i];
        };
        if (flag == "--model") o.model = next();
        else if (flag == "--slots") o.slots = number(next(), flag);
        else if (flag == "--packed-rows") o.engine.packed_rows = number(next(), flag);
        else if (flag == "--context") o.engine.max_positions = number(next(), flag);
        else if (flag == "--bind") o.http.bind_address = next();
        else if (flag == "--port") {
            const auto port = number(next(), flag);
            if (port > 65535U) throw std::invalid_argument("--port exceeds 65535");
            o.http.port = static_cast<std::uint16_t>(port);
        } else if (flag == "--no-draft") o.draft = false;
        else if (flag == "--no-mtp") o.mtp = false;
        else if (flag == "--separate-prefill") o.mixed = false;
        else if (flag == "--linear-kv") o.engine.packed_paged_kv = false;
        else if (flag == "--group-rows") {
            o.prompt_groups.max_rows = number(next(), flag);
            o.prompt_groups.mode = o.prompt_groups.max_rows == 0U
                ? sv::PrefillGroupPolicy::Mode::off : sv::PrefillGroupPolicy::Mode::automatic;
        }
        else if (flag == "--trace-steps") o.trace = true;
        else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    if (o.engine.packed_rows != q::HipEngine::max_rows() && o.engine.packed_rows != 32U)
        throw std::invalid_argument("--packed-rows expects 16 or 32");
    if (o.model.empty() || o.engine.max_positions == 0 || o.slots == 0 || o.slots > o.engine.packed_rows)
        throw std::invalid_argument("--model, positive --context, and --slots within the packed row limit are required");
    // Paged K/V uses the packed width. Linear K/V can use the exact wide
    // prefill window when a prompt runs alone.
    if (o.engine.packed_paged_kv) o.engine.prefill_rows = o.engine.packed_rows;
    if (o.slots > 1U && o.prompt_groups.groups()) {
        const auto slot_rows = std::uint64_t{o.slots} * o.engine.max_positions;
        o.engine.slot_group_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>({o.prompt_groups.max_rows, group_rows, slot_rows}));
    }
    if (strix::session::speculation_environment_requested_off()) o.draft = o.mtp = false;
    return o;
}

using Backend = sv::PackedSlotCohort<q::HipEngine, Drafts>;

sv::CohortConfig schedule(Backend& backend, const q::HipEngine& engine, const Options& o) {
    const auto solo = engine.slot_prompt_rows();
    const auto grouped = engine.slot_group_rows();
    const auto decode = o.engine.packed_rows;
    // EXACT prefill may be cut at any row. Paged KV already uses the decode-sized solo slice.
    const bool cuttable = solo > decode;
    backend.set_prompt_passes({.rows = solo, .members = grouped != 0U ? 0U : 1U, .group_rows = grouped,
                               .pieces = {cuttable ? 1U : 0U, 0U}});
    sv::CohortConfig config;
    config.prompt_slice = solo;
    config.prompt_slice_decoding = cuttable ? decode : 0U;
    config.prompt_group = o.prompt_groups;
    config.burst_admission = grouped != 0U;
    if (grouped == 0U) config.prompt_group.mode = sv::PrefillGroupPolicy::Mode::off;
    config.prompt_share = 0;
    config.forward_prompts = o.mixed;
    config.context_draft = o.draft;
    if (!o.draft) config.max_draft = 0;
    config.trace_steps = o.trace;
    return config;
}

class DenseService final : public sv::SessionService {
public:
    explicit DenseService(const Options& o)
        : tokenizer_(sv::BpeTokenizer::load_gguf(o.model)), engine_(load(o)),
          backend_(*engine_, o.slots, o.engine.packed_rows, o.engine.max_positions,
                   Drafts::Declared{q::HipEngine::mtp_max_rows(), strix::model_data::qwen3_8_27b::drafter::arms}),
          queue_(64),
          session_(queue_, backend_, schedule(backend_, *engine_, o), [vocab = engine_->vocab()](const sv::GenerationJob& job) {
              if (job.copy_rows || job.window_rows)
                  throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
              if (job.prompt.empty() || std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
                  throw std::invalid_argument("invalid dense prompt token IDs");
          }),
          api_(api_config(o), tokenizer_, queue_, o.engine.max_positions, backend_.supports_final_logits()) {}

    sv::SessionRuntime& runtime() override { return session_.runtime(); }
    bool stop_requested() const noexcept override { return stopping.load(std::memory_order_relaxed); }
    void listening(const sv::HttpServerConfig&, std::uint16_t port) override {
        std::cerr << "Qwen dense cohort listening on port " << port
                  << " packed_rows=" << backend_.rows_per_forward() << std::endl;
    }
    void handle(const sv::HttpRequest& request, sv::HttpResponseWriter& response) override {
        api_.handle(request, response);
    }

private:
    // The MTP layer rides in the IU4 pack (blk.<layers>.nextn.*): loaded before the slots are configured.
    static std::unique_ptr<q::HipEngine> load(const Options& o) {
        auto engine = q::HipEngine::from_gguf(o.model, o.engine);
        if (o.draft && o.mtp && q::HipEngine::has_mtp_layer(o.model)) engine->load_mtp(o.model);
        return engine;
    }

    sv::ApiConfig api_config(const Options& o) {
        sv::ApiConfig config;
        session_.configure_api(config);
        config.model_id = "qwen3.8-27b";
        config.engine_description = "HIP dense packed CohortDecoder";
        config.default_temperature = 0.0;
        config.request_timings = true;
        config.stop_tokens = {tokenizer_->eos_token()};
        config.capabilities_extra = [cohort = std::move(config.capabilities_extra), mixed = o.mixed, draft = o.draft,
                                     mtp = engine_->has_mtp(), paged = o.engine.packed_paged_kv,
                                     group_rows = engine_->slot_group_rows()](sv::Json& value) {
            cohort(value);
            value.set("scheduler", "cohort");
            value.set("mixed_prefill", mixed);
            value.set("kv_layout", paged ? "paged" : "linear");
            value.set("prefill_group_rows", sv::Json(static_cast<std::uint64_t>(group_rows)));
            value.set("drafter", !draft ? "off" : mtp ? "mtp+context" : "context");
        };
        return config;
    }

    std::shared_ptr<const sv::BpeTokenizer> tokenizer_;
    std::unique_ptr<q::HipEngine> engine_;
    Backend backend_;
    sv::GenerationQueue queue_;
    sv::CohortSession session_;
    sv::ApiService api_;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "strix-hip-qwen35-serve --model FILE [--slots N] [--packed-rows 16|32] [--context N] [--bind ADDRESS] [--port N]"
                         " [--no-draft] [--no-mtp] [--separate-prefill] [--linear-kv] [--group-rows N] [--trace-steps]\n";
            return 0;
        }
        const auto options = parse(argc, argv);
        DenseService service(options);
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        sv::serve_session(options.http, service, true);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "strix-hip-qwen35-serve: " << error.what() << '\n';
        return 1;
    }
}
