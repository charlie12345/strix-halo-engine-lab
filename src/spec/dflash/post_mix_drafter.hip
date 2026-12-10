// The one instantiation of the resident block drafter over a post-mix tap target
// (strix/spec/dflash/post_mix_drafter.hpp). Every kernel here is a shared drafter kernel; the target adapter lends
// its Q8_0 tables and the committed tap plane. Home: shared (src/spec/dflash).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/spec/dflash/post_mix_drafter.hpp"

#include "spec/dflash/post_mix_target.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>

namespace strix::spec::dflash {

namespace {

using Stream = device_ops::gpu::Stream;

[[nodiscard]] Stream native(void* stream) noexcept { return static_cast<Stream>(stream); }

// The drafter's config against the target it is bound to, before any device memory is taken.
[[nodiscard]] Config admitted_config(const PostMixDrafterBinding& b) {
    const auto asset_config = open_asset(b.directory).config;
    if (b.hidden == 0U || b.streams == 0U || b.target_layers == 0U || b.vocab == 0U || b.max_positions == 0U)
        throw std::invalid_argument("post-mix drafter: unset target facts");
    if (asset_config.hidden != b.hidden || asset_config.vocab != b.vocab)
        throw std::invalid_argument("post-mix drafter: the drafter's hidden width or vocabulary is not the target's");
    if (asset_config.mask_token >= b.embed_rows)
        throw std::invalid_argument("post-mix drafter: the mask token has no row in the target's embedding");
    // A capture id names a layer whose post-mix row is taken: it must be one of the target's layers.
    for (const auto layer : asset_config.target_layers)
        if (layer >= b.target_layers)
            throw std::invalid_argument("post-mix drafter: a capture id is outside the target's layers");
    return asset_config;
}

[[nodiscard]] std::shared_ptr<PostMixState> make_state(const PostMixDrafterBinding& b, const Config& config) {
    PostMixFacts facts;
    facts.hidden = b.hidden;
    facts.streams = b.streams;
    facts.target_layers = b.target_layers;
    facts.vocab = b.vocab;
    facts.tap_layers.assign(config.target_layers.begin(), config.target_layers.end());
    facts.point = b.tap_point;
    facts.max_positions = b.max_positions;
    facts.shortlist = b.shortlist;
    facts.pressure = b.pressure;
    facts.projector = b.projector;
    auto state = std::make_shared<PostMixState>(std::move(facts), native(b.stream));
    state->bind_tables({b.embed_q8, b.embed_rows, b.hidden}, {b.head_q8, b.vocab, b.hidden});
    return state;
}

}  // namespace

// The drafter operations of the speculation arm (spec::dflash::BlockProposalController).
struct SpeculationOps {
    PostMixDrafter::Impl* self = nullptr;
    [[nodiscard]] bool commit_through(std::uint64_t end);
    [[nodiscard]] std::string closed() const;
    void restart(std::uint32_t anchor, std::uint64_t position);
    void draft(std::uint32_t depth, std::vector<std::uint32_t>& out);
    void accept(std::span<const std::uint32_t> emitted);
    [[nodiscard]] std::uint32_t max_depth() const;
};

struct PostMixDrafter::Impl {
    explicit Impl(const PostMixDrafterBinding& b)
        : config(admitted_config(b)), state(make_state(b, config)),
          drafter(PostMixTarget{state}, b.directory, b.tier), shadow(config.block - 1U) {}

    Config config;
    std::shared_ptr<PostMixState> state;
    Resident<PostMixTarget> drafter;
    PostMixShadow shadow;
    bool started = false;
    std::vector<std::uint32_t> none;
    std::shared_ptr<BlockProposalController<SpeculationOps>> speculation;
};

// Taps arrive on the target's producer streams (serial rows, verify windows, prompt blocks); the drafter reads the
// plane on its own stream. The commit is a device-wide completion, so every tap of a committed row precedes the read.
// The plane's capacity (PostMixDrafterBinding::max_positions, 32-bit) bounds every committed position.
bool SpeculationOps::commit_through(std::uint64_t end) {
    auto& state = *self->state;
    device_ops::check(hipDeviceSynchronize(), "post-mix drafter: tap completion");
    return state.commit_through(end) && state.healthy() && state.committed() == end;
}
std::string SpeculationOps::closed() const { return self->state->closed(); }
void SpeculationOps::restart(std::uint32_t anchor, std::uint64_t position) {
    self->drafter.restart_sequence();
    self->drafter.start(anchor, static_cast<std::uint32_t>(position));
    self->started = true;
}
void SpeculationOps::draft(std::uint32_t depth, std::vector<std::uint32_t>& out) {
    self->drafter.draft(self->none, depth, out);
}
void SpeculationOps::accept(std::span<const std::uint32_t> emitted) { self->drafter.accept(emitted); }
std::uint32_t SpeculationOps::max_depth() const { return self->config.block - 1U; }

PostMixDrafter::PostMixDrafter(const PostMixDrafterBinding& binding) : impl_(std::make_unique<Impl>(binding)) {}
PostMixDrafter::~PostMixDrafter() = default;

const Config& PostMixDrafter::config() const noexcept { return impl_->config; }
bool PostMixDrafter::taps(std::uint32_t layer) const noexcept { return impl_->state->taps(layer); }
spec::TargetTapPoint PostMixDrafter::tap_point() const noexcept { return impl_->state->contract().point; }

void PostMixDrafter::capture(std::uint32_t layer, const void* mixed, unsigned element_bytes, std::uint64_t position,
                             void* producer) {
    impl_->state->capture(layer, mixed, element_bytes, position, native(producer));
}

void PostMixDrafter::commit(std::uint64_t position) { impl_->state->commit(position); }

void PostMixDrafter::observe(std::uint32_t token, std::uint64_t position, bool generated) {
    auto& self = *impl_;
    if (self.speculation) throw std::logic_error("post-mix drafter: the speculation arm owns this drafter");
    auto& stats = self.shadow.stats();
    if (!stats.closed.empty()) return;
    // A draft reads the plane of every position below this one: all of them committed with their taps, finite.
    const bool round = generated || self.shadow.open();
    if (round && (!self.state->healthy() || self.state->committed() != position)) {
        stats.closed = !self.state->closed().empty() ? self.state->closed()
                                                    : std::string("the committed taps do not reach the anchor");
        return;
    }
    self.shadow.observe(token, position, generated,
        [&](std::uint32_t anchor, std::uint64_t at, std::uint32_t depth, std::vector<std::uint32_t>& out) {
            if (at > UINT32_MAX) throw std::invalid_argument("post-mix drafter: the position exceeds the drafter's range");
            const auto begin = std::chrono::steady_clock::now();
            if (!self.started || self.shadow.restarted()) {
                self.drafter.restart_sequence();
                self.drafter.start(anchor, static_cast<std::uint32_t>(at));
                self.started = true;
            }
            self.drafter.draft(self.none, depth, out);
            stats.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        },
        [&](std::span<const std::uint32_t> emitted) { self.drafter.accept(emitted); });
}

const PostMixShadowStats& PostMixDrafter::stats() const noexcept { return impl_->shadow.stats(); }

std::shared_ptr<spec::BlockProposer> PostMixDrafter::block_proposer() {
    auto& self = *impl_;
    if (!self.speculation) {
        if (self.started || self.shadow.stats().rounds != 0U)
            throw std::logic_error("post-mix drafter: the acceptance arm owns this drafter");
        if (self.config.block < 2U) throw std::invalid_argument("post-mix drafter: a block of one row proposes nothing");
        self.speculation = std::make_shared<BlockProposalController<SpeculationOps>>(SpeculationOps{&self});
    }
    return self.speculation;
}

BlockProposalStats PostMixDrafter::block_stats() const {
    return impl_->speculation ? impl_->speculation->stats() : BlockProposalStats{};
}

}  // namespace strix::spec::dflash
