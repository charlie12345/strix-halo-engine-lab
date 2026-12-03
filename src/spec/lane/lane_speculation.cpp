// Lone-lane speculation of the shared cohort decoder (strix/serve/lane_speculation.hpp).
#include "strix/spec/lane/lane_speculation.hpp"

#include "strix/env_flags.hpp"
#include "strix/spec/selector/block_setup.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>

namespace strix::serve {

struct LaneDepthCosts {
    struct Draft {
        std::vector<double> ms;
        std::vector<double> acceptance;
    };
    std::vector<double> verify;
    std::map<std::string, Draft, std::less<>> drafts;
    bool use_draft_seeds = false;
};

std::shared_ptr<const LaneDepthCosts> read_lane_depth_costs(std::istream& in) {
    auto costs = std::make_shared<LaneDepthCosts>();
    std::string line;
    if (!std::getline(in, line) || (line != "strix-lane-depth-cost/v1" && line != "strix-lane-depth-cost/v1\r"))
        throw std::invalid_argument("lane depth calibration: expected strix-lane-depth-cost/v1");
    const auto append = [](std::vector<double>& series, std::size_t row, double ms, std::size_t cap) {
        if (row != series.size() + 1U || row > cap || !std::isfinite(ms) || ms <= 0.0)
            throw std::invalid_argument("lane depth calibration: expected contiguous rows and positive finite costs");
        series.push_back(ms);
    };
    while (std::getline(in, line)) {
        if (const auto comment = line.find('#'); comment != std::string::npos) line.resize(comment);
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        std::string kind;
        if (!(row >> kind)) continue;
        std::size_t depth = 0;
        double ms = 0.0;
        if (kind == "verify" && row >> depth >> ms) {
            append(costs->verify, depth, ms, spec::max_proposal + 1U);
        } else if (kind == "draft") {
            std::string name;
            double acceptance = 0.0;
            if (!(row >> name >> depth >> ms >> acceptance) || !(acceptance >= 0.0 && acceptance <= 1.0))
                throw std::invalid_argument("lane depth calibration: expected draft <arm> <depth> <ms> <acceptance>");
            auto& draft = costs->drafts[name];
            append(draft.ms, depth, ms, spec::max_proposal);
            draft.acceptance.push_back(acceptance);
        } else {
            throw std::invalid_argument("lane depth calibration: expected verify <rows> <ms> or a draft row");
        }
        std::string extra;
        if (row >> extra) throw std::invalid_argument("lane depth calibration: unexpected field");
    }
    if (!in.eof() || costs->verify.empty())
        throw std::invalid_argument("lane depth calibration: could not read verify costs");
    return costs;
}

void bind_lane_depth_costs(CohortConfig::LaneSpeculation& config, bool admitted, const CycleCost* prior) {
    if (!admitted) return;
    const char* path = envcfg::text("STRIX_SERVE_CHAIN_DEPTH_COSTS");
    const bool calibrated = path && *path && std::string_view(path) != "0";
    if (calibrated) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("STRIX_SERVE_CHAIN_DEPTH_COSTS: cannot open calibration");
        config.depth_costs = read_lane_depth_costs(in);
    } else {
        if (!prior || !envcfg::flag("STRIX_SERVE_CHAIN_WORK_PRICING", true, EnvFlagMatch::exact)) return;
        auto costs = std::make_shared<LaneDepthCosts>();
        const auto limit = std::min(config.max_rows, spec::max_proposal + 1U);
        for (std::uint32_t rows = 1U; rows <= limit; ++rows) {
            const auto ms = prior->fixed_ms + prior->lane_ms + prior->row_ms * rows;
            if (!(ms > 0.0) || !std::isfinite(ms))
                throw std::invalid_argument("lane depth work prior: expected positive finite verify costs");
            costs->verify.push_back(ms);
        }
        costs->use_draft_seeds = true;
        config.depth_costs = std::move(costs);
    }
    std::fprintf(stderr, "strix-lane-depth-cost/v1 verify_rows=%zu calibrated_drafters=%zu source=%s\n",
                 config.depth_costs->verify.size(), config.depth_costs->drafts.size(),
                 calibrated ? "table" : "work-prior");
}

LaneSpeculator::Linear::Linear(const Config& config, spec::ChainDrafter* model)
    : selector_([&] {
          spec::ArmSelectorConfig policy;
          policy.clock_ms = config.clock_ms;
          return policy;
      }()) {
    spec::BlockSetup setup;
    setup.max_rows = config.rows;
    setup.tune = [&](spec::BlockConfig& c) {
        c.copy = config.copy;
        c.proposer.index.capacity = config.lookup_tokens;
        c.clock_ms = config.clock_ms;
    };
    auto& lookup = spec::make_block_drafter(lookup_, setup);
    const auto add_lookup = [&] { selector_.add(lookup, config.copy ? "lookup" : "serial"); };
    if (!model || !config.prefer_model) add_lookup();
    if (model) {
        setup.tune = [&](spec::BlockConfig& c) {
            c.copy = false;
            c.chain_max_k = config.model_depth;
            c.clock_ms = config.clock_ms;
        };
        setup.chain = [model](spec::BlockConfig&) { return model; };
        selector_.add(spec::make_block_drafter(model_, setup), std::string(config.model_name), 0.0,
                      [this](std::uint64_t, std::uint32_t rows) { return model_ready_ && rows > 1; });
        if (config.prefer_model) add_lookup();
    }
}

void LaneSpeculator::Linear::start(std::span<const std::uint32_t> prompt, std::uint32_t anchor) {
    selector_.commit(prompt);
    selector_.commit(std::span(&anchor, 1));
    anchor_ = anchor;
}

std::span<const std::uint32_t> LaneSpeculator::Linear::prepare(const spec::StepParams& params, bool model_ready) {
    if (!rows_.empty() || params.max_rows == 0 || params.remaining == 0 || params.tree_rows != 0)
        throw std::logic_error("linear lane: invalid prepare");
    model_ready_ = model_ready;
    context_ = params.context;
    arm_ = selector_.begin_pass(context_, std::min(params.max_rows, params.remaining));
    started_ms_ = selector_.now_ms();
    block_ = selector_.drafter(arm_).next(params);
    rows_.push_back(anchor_);
    rows_.insert(rows_.end(), block_.drafts.begin(), block_.drafts.end());
    return rows_;
}

spec::StepRecord LaneSpeculator::Linear::finish(std::span<const std::uint32_t> greedy,
                                              std::span<const std::uint32_t> stops, double verify_ms,
                                              std::vector<std::uint32_t>& emitted) {
    if (rows_.empty() || greedy.size() != rows_.size())
        throw std::logic_error("linear lane: wrong verify row count");
    const auto accepted = static_cast<std::uint32_t>(spec::greedy_matching_prefix(block_.drafts, greedy, stops));
    const auto kept = greedy.first(accepted + 1);
    selector_.drafter(arm_).observe(block_, accepted, verify_ms, kept, context_);
    selector_.end_pass(arm_, kept, selector_.now_ms() - started_ms_, {}, !block_.drafts.empty());
    anchor_ = kept.back();
    emitted.assign(kept.begin(), kept.end());
    rows_.clear();
    spec::StepRecord record;
    record.source = block_.source;
    record.rows = block_.rows();
    record.proposed = static_cast<std::uint32_t>(block_.drafts.size());
    record.accepted = accepted;
    record.copy = block_.copy;
    record.ext = block_.ext;
    record.emitted = accepted + 1;
    record.verify_ms = verify_ms;
    record.draft_ms = block_.draft_ms;
    return record;
}

void CohortLaneTarget::verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) {
    if (tokens.empty()) throw std::logic_error("cohort lane target: a verify needs the anchor row");
    if (rows_ != 0U) throw std::logic_error("cohort lane target: verify over an uncommitted window");
    const CohortGroup group{lane_, static_cast<std::uint32_t>(tokens.size()), sampler_ != nullptr};
    greedy.assign(tokens.size(), 0U);
    backend_.verify(std::span<const CohortGroup>(&group, 1U), tokens, greedy);
    rows_ = group.rows;
    if (sampler_) {
        try {
            device_selected_ = !sampler_->rng_digest() && backend_.sample_window(lane_, *sampler_, first_position_, greedy);
            if (device_selected_) return;
            spec::select_linear_rows(tokens.subspan(1), greedy, [&](std::uint32_t row) {
                const auto position = first_position_ + row;
                if (backend_.samples_policy_on_device(sampler_->policy()))
                    return backend_.sample_row(lane_, row, *sampler_, position);
                return sampler_->decide(backend_.read_row_logits(lane_, row), position, nullptr).token;
            }, stops_);
        } catch (...) {
            try { backend_.discard_verify(); } catch (...) {}
            rows_ = 0;
            throw;
        }
    }
}

void CohortLaneTarget::commit(std::uint32_t k) {
    if (rows_ == 0U || k < 1U || k > rows_) throw std::logic_error("cohort lane target: commit outside the verified window");
    const std::uint32_t keep[1] = {k};
    backend_.commit(keep);
    if (device_selected_) {
        for (std::uint32_t i = 0; i < k; ++i) sampler_->count(TokenDecision{});
        device_selected_ = false;
    }
    rows_ = 0;
}

spec::StepRecord NativeLaneDecoder::step(CohortBackend& backend, NativeLaneDraftPolicy* policy,
                                         const NativeLaneRequest& request) {
    if (request.room == 0U) throw std::logic_error("native lane decode needs a target row");
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](auto start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    spec::StepRecord record;
    kept_ = 0U;
    rows_.assign(1U, request.anchor);
    const bool draft = policy && request.room > 1U && policy->plan(request);
    if (draft) {
        const auto start = Clock::now();
        const CohortProposal proposal{request.lane, request.room - 1U, 0U, request.position, request.anchor,
            request.sampler ? CohortOutput::sampled : CohortOutput::greedy, request.sampler};
        backend.propose_round(std::span(&proposal, 1U));
        drafts_.clear();
        probability_.clear();
        backend.propose(proposal, drafts_, probability_);
        if (drafts_.size() > proposal.room || drafts_.size() != probability_.size())
            throw std::logic_error("native lane decode received an invalid proposal");
        if (!drafts_.empty()) {
            const auto rows = policy->choose_rows(request, probability_);
            if (rows == 0U || rows > drafts_.size() + 1U)
                throw std::logic_error("native lane window exceeds its offer");
            rows_.insert(rows_.end(), drafts_.begin(), drafts_.begin() + (rows - 1U));
        }
        record.draft_ms = elapsed(start);
    }
    CohortLaneTarget target(backend, request.lane, request.sampler);
    target.set_first_position(request.position + 1U);
    target.set_stops(request.stops);
    const auto start = Clock::now();
    target.verify(rows_, top_);
    const auto offered = std::span(rows_).subspan(1U);
    const auto accepted = static_cast<std::uint32_t>(spec::greedy_matching_prefix(offered, top_, request.stops));
    target.commit(accepted + 1U);
    kept_ = accepted + 1U;
    record.verify_ms = elapsed(start);
    record.rows = static_cast<std::uint32_t>(rows_.size());
    record.proposed = record.rows - 1U;
    record.emitted = accepted + 1U;
    record.accepted = accepted;
    record.source = record.proposed != 0U ? spec::Source::model : spec::Source::serial;
    if (policy) policy->observe(request, record);
    return record;
}

void LaneSpeculator::Chain::attach(spec::ChainDrafter* target) {
    engine_ = target;
    if (engine_ && rule_) engine_->set_row_rule(*rule_);
}

void LaneSpeculator::Chain::set_row_rule(const spec::RowRule& rule) {
    rule_ = rule;
    if (engine_) engine_->set_row_rule(rule);
}

void LaneSpeculator::Chain::set_first_position(std::uint64_t position) {
    if (engine_) engine_->set_first_position(position);
}

void LaneSpeculator::Chain::draft(std::span<const std::uint32_t> prefix, std::uint32_t k,
                                  std::vector<std::uint32_t>& out) {
    if (!engine_) throw std::logic_error("lane speculator: chain draft without a model drafter");
    engine_->draft(prefix, k, out);
}

bool LaneSpeculator::Chain::draft_prelaunch(std::span<const std::uint32_t> prefix, std::uint32_t k,
                                            std::vector<std::uint32_t>& out, const spec::PrelaunchFn& launch) {
    if (!engine_) throw std::logic_error("lane speculator: chain draft without a model drafter");
    return engine_->draft_prelaunch(prefix, k, out, launch);
}

void LaneSpeculator::Chain::accept(std::span<const std::uint32_t> emitted) {
    if (engine_) engine_->accept(emitted);
}

std::span<const std::uint32_t> LaneSpeculator::Chain::runner_ups() const {
    return engine_ ? engine_->runner_ups() : std::span<const std::uint32_t>();
}

std::span<const float> LaneSpeculator::Chain::runner_up_gaps() const {
    return engine_ ? engine_->runner_up_gaps() : std::span<const float>();
}

void LaneSpeculator::Chain::accept_path(std::span<const std::uint32_t> emitted, std::span<const std::uint32_t> rows) {
    if (engine_) engine_->accept_path(emitted, rows);
}

namespace {
// The cohort's block setup: the engine's tuning and seeds, the configured probe-loss keys, learned prices (the
// command line's auto mode without a persisted cost table), greedy rows.
spec::BlockSetup lane_setup(const CohortBackend& backend, const CohortConfig::LaneSpeculation& config,
                            std::uint32_t max_rows, spec::ChainDrafter* chain) {
    spec::BlockSetup setup;
    setup.max_rows = max_rows;
    setup.probe_loss = config.probe_loss;
    setup.tune = [&backend](spec::BlockConfig& c) { backend.tune_lane_speculation(c); };
    setup.chain = [chain](spec::BlockConfig&) { return chain; };
    setup.seed = [&backend](spec::BlockDrafter& d) { backend.seed_lane_speculation(d); };
    return setup;
}

void bind_depth_costs(spec::BlockSetup& setup, const LaneDepthCosts& costs, std::string_view name,
                      bool steady_arm = false, std::span<const double> prior = {}, bool separate_lookup = false) {
    const auto found = costs.drafts.find(name);
    const auto* draft = found == costs.drafts.end() ? nullptr : &found->second;
    setup.max_rows = std::min(setup.max_rows, static_cast<std::uint32_t>(costs.verify.size()));
    setup.prices = [&costs, draft, steady_arm, prior, separate_lookup](spec::BlockConfig& c, spec::ChainDrafter* chain) {
        c.fixed_costs = true;
        c.frozen_prices = true;
        c.hybrid = false;  // draft costs apply to proposals from the anchor
        c.arbiter.fixed_verify_ms = costs.verify;
        std::erase_if(c.arbiter.windows, [&](auto rows) { return rows > costs.verify.size(); });
        c.max_block = std::min(c.max_block, c.arbiter.windows.back());
        if (draft) {
            c.chain_max_k = std::min(c.chain_max_k, static_cast<std::uint32_t>(draft->ms.size()));
            c.fixed_chain_ms = draft->ms;
            c.arbiter.model_position_prior = draft->acceptance;
        } else if (!costs.use_draft_seeds) {
            c.chain = false;  // a series is required to price this model's drafts
        }
        if (steady_arm && chain) {
            if (c.arbiter.model_position_prior.empty())
                c.arbiter.model_position_prior.assign(prior.begin(), prior.end());
            c.arbiter.separate_model_positions = true;
            if (separate_lookup) c.copy = false;
        }
    };
}
}  // namespace

std::uint32_t validate_lane_speculation(const CohortBackend& backend, const CohortConfig::LaneSpeculation& config) {
    if (config.max_live == 0U) throw std::invalid_argument("cohort decoder: lane speculation needs max_live >= 1");
    if (config.max_rows < 2U) throw std::invalid_argument("cohort decoder: lane speculation needs max_rows >= 2");
    const std::uint32_t rows = std::max(std::min(config.max_rows, backend.rows_per_forward()), 1U);
    std::optional<spec::BlockDrafter> probe;
    (void)spec::make_block_drafter(probe, lane_setup(backend, config, rows, nullptr));
    return rows;
}

LaneSpeculator::LaneSpeculator(CohortBackend& backend, std::uint32_t lane, const CohortConfig::LaneSpeculation& config,
                               std::uint32_t max_rows, TokenSampler* sampler)
    : backend_(backend), lane_(lane), config_(config), max_rows_(max_rows),
      row_rule_(sampler ? spec::RowRule(sampler->policy(), sampler->options().request_identity) : spec::RowRule{}),
      target_(backend, lane, sampler) {
    if (sampler) config_.depth_costs.reset();
}

bool LaneSpeculator::chained() const noexcept {
    if (selector_) return std::ranges::any_of(arms_, [](const auto& arm) { return arm->chain.engine() != nullptr; });
    return chain_.engine() != nullptr;
}

const spec::BlockDrafter& LaneSpeculator::drafter() const {
    if (selector_) return selector_->drafter(selector_->active());
    if (!drafter_) throw std::logic_error("lane speculator: not started");
    return *drafter_;
}

std::vector<const spec::BlockDrafter*> LaneSpeculator::drafters() const {
    std::vector<const spec::BlockDrafter*> all;
    if (drafter_) all.push_back(&*drafter_);
    for (const auto& arm : arms_) all.push_back(&*arm->drafter);
    return all;
}

void LaneSpeculator::reset() {
    speculator_.reset();
    selector_.reset();
    arms_.clear();
    drafter_.reset();
    seen_ = 0;
}

void LaneSpeculator::build(bool with_chain) {
    reset();
    auto setup = lane_setup(backend_, config_, max_rows_, with_chain ? &chain_ : nullptr);
    if (config_.depth_costs) bind_depth_costs(setup, *config_.depth_costs, {});
    (void)spec::make_block_drafter(drafter_, setup);
    speculator_.emplace(*drafter_, target_, row_rule_);
}

void LaneSpeculator::build_arms(const std::vector<spec::ChainArm>& offered) {
    reset();
    // The selector runs on the lane drafters' clock (the engine's tuning; default steady_clock, as the command line's).
    spec::BlockConfig tuned;
    backend_.tune_lane_speculation(tuned);
    auto policy = config_.arm_selector;
    if (tuned.clock_ms) policy.clock_ms = tuned.clock_ms;
    if (!config_.depth_costs || offered.size() < 2U) policy.steady_probe_tokens = 0U;
    const bool steady = policy.steady_probe_tokens != 0U;
    const bool separate_lookup = std::ranges::any_of(offered, [](const auto& arm) { return !arm.chain && arm.copy; });
    selector_.emplace(std::move(policy));
    for (const auto& offer : offered) {
        auto& arm = *arms_.emplace_back(std::make_unique<Arm>());
        arm.name = offer.name;
        arm.has_chain = offer.chain != nullptr;
        arm.chain.attach(offer.chain);
        auto* const chain = arm.has_chain ? &arm.chain : nullptr;
        auto setup = lane_setup(backend_, config_, max_rows_, chain);
        spec::bind_chain_arm(setup, offer, chain);
        if (config_.depth_costs)
            bind_depth_costs(setup, *config_.depth_costs, arm.name, steady, offer.position_prior, separate_lookup);
        (void)spec::make_block_drafter(arm.drafter, setup);
        const auto index = selector_->add(*arm.drafter, offer.name, offer.probe_min_tokens, offer.available,
                                          offer.wins_ties, offer.probe_max_tokens);
        if (offer.base) selector_->set_base(index);
        if (!offer.base && (offer.retired || offer.expired)) selector_->on_retire(index, offer.retired, offer.expired);
    }
    speculator_.emplace(*selector_, target_, row_rule_);
}

bool LaneSpeculator::same_arms(const std::vector<spec::ChainArm>& offered) const {
    if (offered.size() != arms_.size()) return false;
    for (std::size_t a = 0; a < offered.size(); ++a)
        if (offered[a].name != arms_[a]->name || (offered[a].chain != nullptr) != arms_[a]->has_chain) return false;
    return true;
}

void LaneSpeculator::start(std::uint32_t anchor, std::span<const std::uint32_t> stream) {
    if (stream.empty() || stream.back() != anchor)
        throw std::invalid_argument("lane speculator: the stream must end with the anchor");
    if (target_.open()) throw std::logic_error("lane speculator: start over an uncommitted window");
    const std::uint64_t position = stream.size() - 1U;  // committed positions; the anchor is the next row
    // The engine's model drafter, restarted at (anchor, position) when its inputs for the lane are complete.
    const auto restart = [&]() -> spec::ChainDrafter* {
        if (!backend_.lane_speculation_ready(lane_)) {
            ++ready_refusals_;
            return nullptr;
        }
        spec::ChainDrafter* const engine = backend_.lane_chain_drafter(lane_, anchor, position);
        if (!engine) ++chain_refusals_;
        return engine;
    };
    if (!started()) {
        if (!backend_.lane_speculation_ready(lane_)) {
            lookup_only_ = true;
            ++ready_refusals_;
        }
        // Two or more arms: the shared selector (the command line's rule: fewer arms = the single drafter).
        auto offered = lookup_only_ ? std::vector<spec::ChainArm>{} : backend_.lane_chain_arms(lane_, anchor, position);
        if (offered.size() >= 2U || (config_.depth_costs && !offered.empty())) {
            build_arms(offered);
            ++chain_starts_;
        } else {
            spec::ChainDrafter* const engine =
                lookup_only_ ? nullptr : backend_.lane_chain_drafter(lane_, anchor, position);
            if (!lookup_only_ && !engine) ++chain_refusals_;
            chain_.attach(engine);
            if (engine) ++chain_starts_;
            build(engine != nullptr);
        }
    } else if (selector_) {
        std::vector<spec::ChainArm> offered;
        if (!backend_.lane_speculation_ready(lane_)) {
            ++ready_refusals_;
        } else {
            offered = backend_.lane_chain_arms(lane_, anchor, position);
            if (!same_arms(offered)) {
                ++chain_refusals_;
                offered.clear();
            }
        }
        if (!offered.empty()) {
            for (std::size_t a = 0; a < offered.size(); ++a) arms_[a]->chain.attach(offered[a].chain);
            ++chain_starts_;
        } else {
            // The arms' chains are fixed at construction: a lookup-only lane gets one drafter without a chain (the
            // lookup index is rebuilt from the whole stream below).
            lookup_only_ = true;
            chain_.attach(nullptr);
            build(false);
        }
    } else if (chain_.engine() != nullptr) {
        if (spec::ChainDrafter* const engine = restart()) {
            chain_.attach(engine);
            ++chain_starts_;
        } else {
            // The BlockDrafter's chain is fixed at construction: a lookup-only lane gets a drafter without one (the
            // lookup index is rebuilt from the whole stream below).
            lookup_only_ = true;
            chain_.attach(nullptr);
            build(false);
        }
    }
    if (seen_ > stream.size()) throw std::logic_error("lane speculator: the stream is shorter than the one it saw");
    const auto unseen = stream.subspan(static_cast<std::size_t>(seen_));
    if (selector_)
        selector_->commit(unseen);
    else
        drafter_->commit(unseen);
    seen_ = stream.size();
    speculator_->start(anchor);
    active_ = true;
}

spec::StepRecord LaneSpeculator::step(std::vector<std::uint32_t>& out, const spec::StepParams& params) {
    if (!active_ || !speculator_) throw std::logic_error("lane speculator: step while not active");
    const std::size_t before = out.size();
    target_.set_stops(params.stop_tokens);
    const auto record = speculator_->step(out, params);
    seen_ += out.size() - before;  // the drafter committed the emitted ids (the last one is the new anchor)
    return record;
}

spec::BlockSpeculator::Offer LaneSpeculator::offer(const spec::StepParams& params) {
    if (!active_ || target_.open()) throw std::logic_error("lane speculator: offer outside a step boundary");
    return speculator_->offer(params);
}

CohortChainDraft LaneSpeculator::chain_job(spec::BlockSpeculator::Offer& offer) {
    auto& plan = offer.plan;
    auto& wrapper = static_cast<Chain&>(speculator_->prepare_chain(offer));
    return {lane_, *wrapper.engine(), plan.block.drafts, plan.chain_depth, plan.chain_ids,
            plan.chain_wall_ms, drafter()};
}

spec::Block LaneSpeculator::complete(spec::BlockSpeculator::Offer& offer, std::vector<double>& survival) {
    auto block = speculator_->complete(offer);
    survival.resize(block.drafts.size());
    for (std::uint32_t k = 0; k < survival.size(); ++k)
        survival[k] = speculator_->survival(block, k + 1U);
    return block;
}

spec::StepRecord LaneSpeculator::settle(const spec::BlockSpeculator::Offer& offer, spec::Block&& block,
                                       std::span<const std::uint32_t> greedy, std::uint32_t keep, double verify_ms) {
    const auto record = speculator_->settle(offer, std::move(block), greedy, keep, verify_ms);
    seen_ += record.emitted;
    return record;
}

}  // namespace strix::serve
