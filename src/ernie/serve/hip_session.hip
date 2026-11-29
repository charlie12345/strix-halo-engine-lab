// ERNIE serve device binding: the thin backend declaration of the shared server. Rank 0 declares ONE resident pair slot
// (pair::PairSlot over the HIP rank and the pair link, a fresh slot per request as on the command line) as a shared
// FixedKvCohort with the pair drafter (pair::PairDraft) bound as lane data; the shared CohortSession owns scheduling,
// lone-lane speculation, the queue and HTTP. Rank 1 runs pair::follow, the command line's follower loop.
#include "dspark_common/ernie_dspark_binding.hpp"
#include "ernie/serve/session_service.hpp"
#include "strix/ernie/pair_speculation.hpp"
#include "strix/pair/link.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::ernie::serve_engine {
namespace {

using Rank = device::HipRank;
using Link = ::strix::dist::Transport;
using Slot = pair::PairSlot<Rank, Link>;

// The resident slot: owns the device and the link for the server lifetime. Each request opens a fresh PairSlot (its
// position, noise row and model flag start as in pair::generate) with the header values the command line sends: the
// prompt window of this prompt, the chat counter and the context ceiling.
class ResidentSlot {
public:
    explicit ResidentSlot(const Options& options)
        : rank_(0U, options.pair.model, options.pair.context), settings_(options.pair),
          model_(options.pair.draft == "auto" || options.pair.draft == dspark_declaration.id) {
        link_ = ::strix::pair::open_link(0U, "ERNIE", options.pair.port);
        request_.context = std::min(options.pair.context, pair::kContextMax);
        request_.max_tokens = request_.context;
        request_.final_logits = true;  // sampled lanes: the follower returns the last row's scores (shared sampler)
    }
    ~ResidentSlot() {
        try { pair::lead_done(*link_); } catch (const std::exception&) {}  // the follower leaves its loop
    }
    ResidentSlot(const ResidentSlot&) = delete;
    ResidentSlot& operator=(const ResidentSlot&) = delete;

    [[nodiscard]] const std::string& mode() const { return settings_.draft; }
    void allocate_slots(std::uint32_t) {}
    [[nodiscard]] std::uint32_t max_slot_window() const { return pair::kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t lane) const {
        return slot_ ? slot_->max_slot_window(lane) : pair::kVerifyRows;
    }
    [[nodiscard]] bool model_ready() const { return slot_ && slot_->model_ready(); }
    // Sampled requests through the shared cohort: the last row's scores of the open request (PairSlot).
    [[nodiscard]] bool final_logits_supported() const { return request_.final_logits; }
    [[nodiscard]] std::uint32_t logit_width() const { return slot_ ? slot_->logit_width() : vocab_width_; }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const { open_const().read_slot_logits(row, out); }

    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> prompt, bool first) {
        request_.window = pair::prompt_window(settings_, prompt.size());
        pair::check_window(request_.window);
        request_.chat = chats_++;
        slot_.emplace(rank_, *link_, request_, model_);
        return slot_->prefill_slot_first(lane, prompt, first);
    }
    void stage_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        open().stage_slot_window(lane, ids, top);
    }
    void commit_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        open().commit_slot_window(lane, ids, keep);
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> top) {
        open().decode_slots(lanes, ids, top);
    }
    void release_slot(std::uint32_t lane) {
        if (slot_) slot_->release_slot(lane);
        slot_.reset();
    }
    void set_live(bool live) {  // the shared selector retired the model arm (PairDraft)
        if (slot_) slot_->set_live(live);
    }
    void propose(std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        open().propose(anchor, depth, out);
    }
    // A failed request leaves the wire out of step: the link is aborted (the follower leaves) and later requests fail.
    void abort() {
        if (slot_) slot_->abort();
        slot_.reset();
    }

private:
    const Slot& open_const() const {
        if (!slot_) throw std::logic_error("ernie serve: no open request on the pair slot");
        return *slot_;
    }
    Slot& open() {
        if (!slot_) throw std::logic_error("ernie serve: no open request on the pair slot");
        return *slot_;
    }
    Rank rank_;
    std::unique_ptr<Link> link_;
    pair::Settings settings_;
    bool model_;
    pair::LeadRequest request_;
    unsigned chats_ = 0;
    std::uint32_t vocab_width_ = static_cast<std::uint32_t>(draft_data::dims::vocab);
    std::optional<Slot> slot_;
};

}  // namespace

SessionAssets load_hip_service(const Options& options, const TokenSamplerOptions&) {
    SessionAssets assets;
    if (options.pair.rank == 1U) {
        assets.follow = [options] {
            device::HipRank rank(1U, options.pair.model, options.pair.context);
            device::DsparkBinding draft(rank, options.pair.draft);
            auto link = ::strix::pair::open_link(1U, "ERNIE", options.pair.port);
            std::printf("ernie rank 1 ready layers [%u, %u) device GiB=%.2f\n", rank.first(), rank.last(),
                        double(rank.weights().device_bytes()) / 1073741824.0);
            std::fflush(stdout);
            const auto steps = pair::follow(rank, *link, draft.hooks());
            std::printf("ernie rank 1 done steps=%llu\n", static_cast<unsigned long long>(steps));
            return 0;
        };
        return assets;
    }
    const auto context = std::min(options.pair.context, pair::kContextMax);
    auto slot = std::make_unique<ResidentSlot>(options);
    auto* const resident = slot.get();
    auto backend = std::make_unique<sv::FixedKvCohort<ResidentSlot>>(std::move(slot), context, pair::kVerifyRows, 1U);
    backend->bind_lanes(std::make_unique<pair::PairDraft<ResidentSlot>>(*resident, resident->mode()));
    assets.leader.tokenizer = sv::load_ernie_tokenizer(tokenizer_path(options));
    assets.leader.backend = std::move(backend);
    assets.leader.config = pair::cohort_config(context, resident->mode());
    assets.leader.abort = [resident] { resident->abort(); };
    std::printf("ernie rank 0 ready context %u\n", options.pair.context);
    std::fflush(stdout);
    return assets;
}

}  // namespace strix::ernie::serve_engine
