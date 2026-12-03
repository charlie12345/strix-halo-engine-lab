#pragma once

#include "strix/ernie/pair_session.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

namespace strix::ernie::pair {

// One resident pair slot. The shared cohort owns verify/commit and drives LaneSpeculator.
template <class Device, class Link>
class PairSlot {
public:
    PairSlot(Device& device, Link& link, const LeadRequest& request, bool model,
             std::optional<std::uint32_t> cohort_lane = {})
        : device_(device), link_(link), request_(request), model_requested_(model), cohort_lane_(cohort_lane) {}

    void allocate_slots(std::uint32_t) {}
    [[nodiscard]] std::uint32_t max_slot_window() const { return kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t) const { return verify_room(position_); }
    [[nodiscard]] bool model_ready() const { return model_ready_ && live_; }

    [[nodiscard]] static constexpr const char* prefill_group_refusal() noexcept {
        return "ernie-pair-single-prompt-executor";
    }

    std::uint32_t prefill_slot_first(std::uint32_t, std::span<const std::uint32_t> prompt, bool first) {
        if (!first) throw std::logic_error("ernie pair: prompt must use the layer pipeline as one call");
        device_.reset();
        position_ = static_cast<std::uint32_t>(prompt.size());
        const auto limit = std::min(request_.max_tokens, request_.context - position_);
        end_ = position_ + limit;
        const auto flags = kSpeculate | (model_requested_ ? kModel : 0U) | (scores_ ? kSample : 0U);
        started_ = true;
        if (cohort_lane_) send_value(link_, CohortCommand{CohortOp::open, *cohort_lane_});
        send_value(link_, RequestHeader{kRequestProtocol, position_, limit, request_.chat, flags, request_.window});
        link_.send(std::as_bytes(prompt));
        (void)prefill_prompt(device_, link_, 0U, prompt, request_.window, request_.chat);
        std::uint32_t id = 0;
        receive_value(link_, id);
        if (model_requested_) {
            std::uint32_t ready = 0;
            receive_value(link_, ready);
            model_ready_ = ready != 0U;
        }
        if (scores_) {
            receive_scores(link_, final_);
            vocab_ = static_cast<std::uint32_t>(final_.size());
        }
        live_ = model_ready_;
        opened_ = true;
        return id;
    }

    void stage_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top,
                           bool read_scores = false) {
        if (ids.size() != top.size()) throw std::logic_error("ernie pair: verify ids and top differ");
        issue_window(ids, read_scores);
        receive_window(top);
        if (read_scores && final_.size() != ids.size() * vocab_)
            throw std::logic_error("ernie pair: follower did not return every verify row");
    }
    // One-row decode split for strix/pair/lane_overlap.hpp: issue_decode runs stage 0 and sends the row, finish_decode
    // takes the last stage's id and commits the row. decode_slots = issue_decode + finish_decode.
    void issue_decode(std::span<const std::uint32_t> ids) {
        if (ids.size() != 1U) throw std::logic_error("ernie pair: a decode step is one row");
        issue_window(ids);
    }
    void finish_decode(std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        if (ids.size() != 1U || top.size() != 1U) throw std::logic_error("ernie pair: a decode step is one row");
        receive_window(top);
        commit_slot_window(0U, ids, 1U);
    }
    // Another lane may run between this lane's issue_decode and finish_decode: the commit of a whole one-row window is
    // host bookkeeping on both ranks, and the reply is one id. Not for a sampled lane (the reply carries the scores)
    // nor a lane that feeds the model drafter (the follower's draft.keep reads the last forward's rows).
    [[nodiscard]] bool decode_overlappable() const { return !scores_ && !live_; }
    [[nodiscard]] std::uint32_t decode_frontier(std::uint32_t rows = 1U) const {
        if (!opened_ || position_ >= end_ - 1U || rows > verify_room(position_) || rows > end_ - 1U - position_)
            throw std::logic_error("ernie pair: decode round exceeds a lane's frontier");
        return position_;
    }
    void receive_group_scores() {
        if (scores_) receive_scores(link_, final_);
    }
    void finish_group_decode() {
        receive_group_scores();
        ++position_;
    }
    void commit_group_window(std::uint32_t rows, std::uint32_t keep) {
        if (keep < rows) device_.rewind(position_ + keep);
        position_ += keep;
    }

private:
    void issue_window(std::span<const std::uint32_t> ids, bool read_scores = false) {
        if (ids.empty() || ids.size() > verify_room(position_))
            throw std::logic_error("ernie pair: verify outside compressor group");
        if (read_scores && !scores_) throw std::logic_error("ernie pair: verify scores were not enabled");
        send_window(WindowCommand{WindowOp::verify, static_cast<std::uint32_t>(ids.size()), read_scores ? 1U : 0U});
        // The window in ONE forward of k rows (shared verify window): the rank's rows are batch invariant (bits of every
        // row = the serial one-row step, decode-timing identity of fd5cd0e0f9); one contiguous seam send.
        const auto rows = static_cast<unsigned>(ids.size());
        const auto seam = device_.lead_rows(ids, StepInfo{request_.chat, position_, rows, false});
        if (seam.size() != std::size_t{rows} * kFlatFloats) throw std::logic_error("ernie pair: wrong verify seam size");
        link_.send(std::as_bytes(seam));
    }
    void receive_window(std::span<std::uint32_t> top) {
        link_.receive(std::as_writable_bytes(top));
        if (scores_) receive_scores(link_, final_);
    }

public:
    // Sampled lanes (LeadRequest::final_logits / sample): the scores of the last window's last row (or the prompt's).
    [[nodiscard]] bool final_logits_supported() const { return scores_; }
    [[nodiscard]] std::uint32_t logit_width() const { return vocab_; }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        if (row != 0U || out.size() != final_.size()) throw std::logic_error("ernie pair: final logits row");
        std::copy(final_.begin(), final_.end(), out.begin());
    }
    void read_slot_window_logits(std::uint32_t, std::uint32_t row, std::span<float> out) const {
        const auto vocab = logit_width();
        if (out.size() != vocab || std::size_t(row + 1U) * vocab > final_.size())
            throw std::logic_error("ernie pair: missing verify logits row");
        std::ranges::copy(std::span(final_).subspan(std::size_t(row) * vocab, vocab), out.begin());
    }
    // The lead's selector left the model arm: the follower stops feeding the drafter for this request (once).
    void set_live(bool live) {
        if (!opened_ || live || !live_) return;
        send_window(WindowCommand{WindowOp::live, 0U});
        live_ = false;
    }
    void commit_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        if (keep < ids.size()) device_.rewind(position_ + keep);
        send_window(WindowCommand{WindowOp::commit, keep});
        position_ += keep;
    }
    void decode_slots(std::span<const std::uint32_t>, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        issue_decode(ids);
        finish_decode(ids, top);
    }
    void release_slot(std::uint32_t) {
        if (!opened_) return;
        send_window(WindowCommand{WindowOp::end, 0U});
        opened_ = started_ = false;
    }
    void abort() {
        if constexpr (requires { link_.abort(std::string{}); }) {
            if (started_) link_.abort("ernie pair verify stopped");
        }
    }
    void propose(std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        constexpr auto width = static_cast<std::size_t>(draft_data::dims::hidden);
        std::vector<float> embedding(width * (send_noise_ ? 2U : 1U));
        device_.read_embedding(anchor, std::span(embedding).first(width));
        if (send_noise_) {
            device_.read_embedding(dspark_declaration.noise_token, std::span(embedding).last(width));
            send_noise_ = false;
        }
        send_window(WindowCommand{WindowOp::propose, depth, anchor});
        link_.send(std::as_bytes(std::span(embedding)));
        out.resize(depth);
        link_.receive(std::as_writable_bytes(std::span(out)));
    }

private:
    void send_window(const WindowCommand& command) {
        if (cohort_lane_) send_value(link_, CohortCommand{CohortOp::window, *cohort_lane_});
        send_value(link_, command);
    }
    Device& device_;
    Link& link_;
    const LeadRequest& request_;
    bool model_requested_, model_ready_ = false;
    bool send_noise_ = true, started_ = false, opened_ = false, live_ = false;
    bool scores_ = static_cast<bool>(request_.sample) || request_.final_logits || token_sampling_enabled(request_.sampling);
    std::optional<std::uint32_t> cohort_lane_;
    std::vector<float> final_;
    std::uint32_t position_ = 0, end_ = 0, vocab_ = 0;
};

// Lead half of the packed decode command. Each slot owns its score row and
// frontier, as with a solo verify. The caller aborts the pair on a wire error.
template <class Device, class Link, class SlotFor>
void lead_group_decode(Device& device, Link& link, ::strix::pair::layers::CohortLayers& payload,
                       ::strix::pair::layers::LayerDecodeRound& round,
                       std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                       std::span<std::uint32_t> top, SlotFor&& slot_for) {
    if (lanes.size() != ids.size() || ids.size() != top.size())
        throw std::invalid_argument("ernie pair: decode round token extent");
    const auto plan = round.plan(lanes, [&](std::uint32_t lane) { return slot_for(lane).decode_frontier(); });
    const auto hidden = device.lead_group(plan, ids);
    if (hidden.size() != lanes.size() * kFlatFloats)
        throw std::logic_error("ernie pair: wrong decode round seam size");
    send_value(link, CohortCommand{CohortOp::decode_round, static_cast<std::uint32_t>(lanes.size())});
    link.send(std::as_bytes(lanes));
    payload.send(std::as_bytes(hidden));
    payload.receive(std::as_writable_bytes(top));
    for (const auto lane : lanes) slot_for(lane).finish_group_decode();
}

// One grouped target pass, with a separate prefix commit for each slot.
template <class Device, class Link, class SlotFor>
void lead_group_verify(Device& device, Link& link, ::strix::pair::layers::CohortLayers& payload,
                       session::SlotBook& windows, std::span<const session::SlotRows> groups,
                       std::span<const std::uint32_t> ids, std::span<std::uint32_t> top, SlotFor&& slot_for) {
    if (!windows.pending().empty()) throw std::logic_error("ernie pair: unresolved grouped verify");
    for (const auto& group : groups)
        windows.set_committed(group.slot, slot_for(group.slot).decode_frontier(group.rows));
    const auto& plan = windows.plan(groups);
    const auto rows = windows.planned_rows();
    if (rows != ids.size() || rows != top.size())
        throw std::invalid_argument("ernie pair: grouped verify token extent");
    const auto hidden = device.lead_group(plan, ids);
    if (hidden.size() != std::size_t{rows} * kFlatFloats)
        throw std::logic_error("ernie pair: grouped verify seam size");
    send_value(link, CohortCommand{CohortOp::verify_round, static_cast<std::uint32_t>(groups.size())});
    link.send(std::as_bytes(groups));
    payload.send(std::as_bytes(hidden));
    payload.receive(std::as_writable_bytes(top));
    for (const auto& group : groups) slot_for(group.slot).receive_group_scores();
    windows.finish(false);
}

template <class Device, class Link, class SlotFor>
void lead_group_commit(Device& device, Link& link, session::SlotBook& windows,
                       std::span<const std::uint32_t> keep, SlotFor&& slot_for) {
    windows.check_accept(keep);
    send_value(link, CohortCommand{CohortOp::commit_round, static_cast<std::uint32_t>(keep.size())});
    link.send(std::as_bytes(keep));
    for (std::size_t i = 0; i < keep.size(); ++i) {
        const auto& group = windows.pending()[i];
        device.select_slot(group.slot);
        slot_for(group.slot).commit_group_window(group.rows, keep[i]);
    }
    windows.commit(keep);
}

template <class Slot>
class PairDraft final : public serve::FixedKvLaneBinding {
public:
    PairDraft(Slot& slot, std::string_view mode, std::uint32_t model_lanes = 1U, std::uint32_t offer_rows = 0U)
        : slot_(slot), mode_(mode), offer_rows_(offer_rows), offers_(offer_rows ? model_lanes : 0U) {
        chains_.reserve(model_lanes);
        for (std::uint32_t lane = 0; lane < model_lanes; ++lane) chains_.emplace_back(slot_, lane);
    }

    bool ready(std::uint32_t lane) const override {
        return lane < chains_.size() && (mode_ == draft_data::drafter::policy::lookup_arm || chains_[lane].ready());
    }

    spec::ChainDrafter* chain_drafter(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        if (lane >= chains_.size() || !chains_[lane].ready()) return nullptr;
        auto& chain = chains_[lane];
        chain.bind(anchor, position);
        return &chain;
    }

    std::vector<spec::ChainArm> chain_arms(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        if (mode_ != "auto" || !ready(lane)) return {};
        std::vector<spec::ChainArm> arms;  // the model's preference order (speculation.arms): arm 0 starts
        for (const auto name : draft_data::drafter::arms) {
            if (name == draft_data::drafter::policy::lookup_arm)  // the cheap base: fast exits return to it
                arms.push_back({.name = std::string(name),
                                .probe_max_tokens = draft_data::drafter::policy::lookup_probe_max_tokens, .base = true});
            else if (name == dspark_declaration.id)
                arms.push_back({.chain = chain_drafter(lane, anchor, position), .name = std::string(name),
                                .available = [](std::uint64_t at, std::uint32_t rows) { return rows > 1U && fits(at); },
                                .copy = false,
                                // the shared selector retires DSpark for the request (repeated fast exits, or past its
                                // ring positions): the follower stops feeding the drafter (taps observer detached)
                                .retired = [this, lane] { chains_[lane].retire(); },
                                .expired = [](std::uint64_t at) { return !fits(at); }});
        }
        return arms;
    }
    [[nodiscard]] bool round_drafts() const override {
        return offer_rows_ != 0U && (mode_ == "auto" || mode_ == dspark_declaration.id);
    }
    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        for (auto& offer : offers_) offer.clear();
        if (lanes.empty()) return;
        // A DSpark launch and its pair exchange cost one full block even for
        // a single proposal. Fill one prefix before opening another and age
        // the starting lane so the physical extra rows rotate across requests.
        std::uint32_t remaining = offer_rows_;
        auto next = offer_cursor_ % lanes.size();
        for (std::size_t visited = 0; remaining != 0U && visited < lanes.size(); ++visited) {
            const auto& lane = lanes[next];
            next = (next + 1U) % lanes.size();
            if (lane.output != serve::CohortOutput::greedy || lane.room == 0U) continue;
            if (auto* chain = chain_drafter(lane.lane, lane.pending, lane.position)) {
                auto& offer = offers_.at(lane.lane);
                chain->draft({}, std::min(lane.room, remaining), offer);
                remaining -= static_cast<std::uint32_t>(offer.size());
            }
        }
        offer_cursor_ = next;
    }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& ids,
                 std::vector<double>& probabilities) override {
        const auto& offer = offers_.at(lane);
        ids.assign(offer.begin(), offer.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(room, offer.size())));
        probabilities.clear();
    }
    void tune(spec::BlockConfig& config) const override {
        if (std::ranges::none_of(chains_, &Chain::ready)) return;
        config = spec::parallel_block_config(dspark_block_policy, draft_data::drafter::policy::pass_prior_ms, config);
        config.copy = mode_ != dspark_declaration.id;
        config.hybrid = false;
    }
    void seed(spec::BlockDrafter& drafter) const override {
        drafter.seed_verify_curve(std::span(draft_data::drafter::policy::verify_prior_ms), kVerifyRows);
    }

private:
    static bool fits(std::uint64_t position) {
        return position <= model::narrow<std::uint64_t>(draft_data::drafter::policy::context_positions) -
                           dspark_declaration.block;
    }

    class Chain final : public spec::ChainDrafter {
    public:
        Chain(Slot& slot, std::uint32_t lane) : slot_(slot), lane_(lane) {}
        [[nodiscard]] bool ready() const {
            if constexpr (requires { slot_.model_ready(lane_); }) return slot_.model_ready(lane_);
            else return slot_.model_ready();
        }
        void bind(std::uint32_t anchor, std::uint64_t position) {
            anchor_ = anchor;
            position_ = position;
        }
        void retire() {
            if constexpr (requires { slot_.set_live(lane_, false); }) slot_.set_live(lane_, false);
            else if constexpr (requires { slot_.set_live(false); }) slot_.set_live(false);
        }
        void draft(std::span<const std::uint32_t>, std::uint32_t depth, std::vector<std::uint32_t>& out) override {
            out.clear();
            if (!fits(position_) || !ready()) return;
            if constexpr (requires { slot_.propose(lane_, anchor_, depth, out); })
                slot_.propose(lane_, anchor_, depth, out);
            else
                slot_.propose(anchor_, depth, out);
        }
        void accept(std::span<const std::uint32_t> emitted) override {
            if (!emitted.empty()) anchor_ = emitted.back();
            position_ += emitted.size();
        }

    private:
        Slot& slot_;
        std::uint32_t lane_;
        std::uint32_t anchor_ = 0;
        std::uint64_t position_ = 0;
    };

    Slot& slot_;
    std::string_view mode_;
    std::vector<Chain> chains_;
    std::uint32_t offer_rows_;
    std::size_t offer_cursor_ = 0U;
    std::vector<std::vector<std::uint32_t>> offers_;
};

// The one scheduling resolver of the pair cohort: the command line (generate) and the server (src/ernie/serve) read it.
// The whole prompt is one layer-pipeline call (prompt_slice = context); drafts come from the lone-lane speculator only.
[[nodiscard]] inline serve::CohortConfig cohort_config(std::uint32_t context, std::string_view mode,
                                                        std::uint32_t depth = kVerifyRows - 1U,
                                                        std::uint32_t slots = 1U, bool drafted_rounds = false) {
    serve::CohortConfig config;
    config.prompt_slice = context;
    config.context_draft = false;
    config.sampled_drafts = mode != "off" && depth != 0U;
    config.lane_speculation = {.enabled = mode != "off" && depth != 0U, .max_rows = depth + 1U, .log = true};
    if (drafted_rounds) {
        config.context_draft = mode == "auto" || mode == draft_data::drafter::policy::lookup_arm;
        config.max_draft = depth;
        config.lane_speculation.max_live = slots;
        config.lane_speculation.batch_verify = true;
        config.price_mixed_rows = true;
    }
    return config;
}

template <class Device, class Link>
LeadResult generate(Device& device, Link& link, const LeadRequest& request,
                    std::string_view mode = draft_data::drafter::policy::default_arm, std::uint32_t depth = kVerifyRows - 1U) {
    const auto context = std::min(request.context, kContextMax);
    if (mode == "off" || depth == 0U || request.sample || request.prompt.empty() ||
        request.prompt.size() >= context || request.max_tokens <= 1U) {
        if (!token_sampling_enabled(request.sampling)) return lead_generate(device, link, request);
        TokenSampler sampler(request.sampling, {});
        auto sampled = request;
        sampled.sample = [&](std::span<const float> logits, std::uint64_t position) {
            return sampler.decide(logits, position, nullptr).token;
        };
        return lead_generate(device, link, sampled);
    }
    check_window(request.window);
    const bool model = mode == "auto" || mode == dspark_declaration.id;
    // The session uses the same context ceiling in the wire header and the cohort.
    auto bounded = request;
    bounded.context = context;
    auto slot = std::make_unique<PairSlot<Device, Link>>(device, link, bounded, model);
    auto* const resident = slot.get();
    serve::FixedKvCohort<PairSlot<Device, Link>> backend(std::move(slot), context, kVerifyRows, 1U);
    backend.bind_lanes(std::make_unique<PairDraft<PairSlot<Device, Link>>>(*resident, mode));
    serve::CohortDecoder decoder(backend, cohort_config(context, mode, depth));
    serve::CohortRequest run;
    run.prompt.assign(request.prompt.begin(), request.prompt.end());
    run.max_tokens = request.max_tokens;
    run.context_tokens = context - static_cast<std::uint32_t>(request.prompt.size());
    run.stop.assign(request.stops.begin(), request.stops.end());
    run.sampling = request.sampling;
    run.sampler_options.acceptance = SampledAcceptance::coupled;
    run.publish = request.publish;
    run.reuse = run.retain = false;
    decoder.submit(std::move(run));
    try {
        decoder.run();
    } catch (...) {
        resident->abort();
        throw;
    }
    auto results = decoder.take_finished();
    const auto& result = results.at(0);
    if (!result.error.empty()) {
        resident->abort();
        throw std::runtime_error(result.error);
    }
    return {static_cast<std::uint32_t>(result.ids.size()), result.first_ms - result.submit_ms,
            result.done_ms - result.submit_ms, std::string(result.finish), result.steps + 1U, result.lane_speculation};
}

}  // namespace strix::ernie::pair
