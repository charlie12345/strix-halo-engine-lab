#pragma once

#include "strix/ernie/pair_session.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_book.hpp"
#include "strix/session/state_image.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

// One-node ERNIE serving on the shared FixedKvCohort: the resident rank runs all 43 layers and the head for every lane,
// and one cohort round is one grouped device forward (rows of several slots packed in one step, each slot attending its own
// KV history). The layer pair keeps the per-lane PairSlot protocol of hip_session.hip (pair::PairSlot / follow_cohort);
// nothing here is a second pair protocol.
namespace strix::ernie::pair {

inline constexpr std::uint32_t kServeSlots = 16U;
inline constexpr std::uint32_t kServeRows = kServeSlots + kVerifyRows - 1U;

struct ServeGroup {
    session::SlotRows extent;
    std::uint32_t scores = 0;
};
static_assert(sizeof(ServeGroup) == 12U);

// Layout upper bound per model row: a MLA KV row and its 128 FP32 index entries.
inline constexpr std::uint64_t kStateBytesPerRow = kLayers * (576U * sizeof(std::uint16_t) + 128U * sizeof(float));

struct ServeSnapshot {
    std::uint32_t rows;
    std::vector<std::byte> image;
};

struct ServeReply {
    std::vector<std::uint32_t> ids;
    std::vector<std::vector<float>> scores;
};

// Committed-frontier book of the local rank: the SlotBook plans grouped rows, commit rolls rejected rows back.
template<class Device>
class ServeState {
public:
    ServeState(Device& device, std::uint32_t slots, std::uint32_t context, FollowerDraft draft = {})
        : device_(device), draft_(std::move(draft)) {
        book_.configure(slots, context, kServeRows);
    }

    const session::SlotBook& book() const { return book_; }
    void reset(std::uint32_t lane, std::uint32_t draft_rows) {
        if (!book_.pending().empty()) throw std::logic_error("ernie serve: reset during verify");
        book_.reset(lane);
        device_.select_slot(lane);
        device_.reset();
        if (lane == 0U) draft_live_ = draft_.start && draft_.start(draft_rows);
    }
    void rewind(std::uint32_t lane, std::uint32_t rows) {
        if (!book_.pending().empty() || rows > book_.committed(lane) || rows % kPoolRows != 0U)
            throw std::logic_error("ernie serve: invalid retained frontier");
        device_.select_slot(lane);
        device_.rewind(rows);
        book_.set_committed(lane, rows);
        if (lane == 0U) retire_draft();
    }
    std::span<const session::SlotBook::Group> plan(std::span<const ServeGroup> groups, bool prompt) {
        if (!book_.pending().empty()) throw std::logic_error("ernie serve: unresolved verify");
        extents_.clear();
        for (const auto& g : groups) {
            if (g.scores > 1U || (!prompt && g.extent.rows > verify_room(book_.committed(g.extent.slot))))
                throw std::invalid_argument("ernie serve: invalid grouped row policy");
            extents_.push_back(g.extent);
        }
        return book_.plan(extents_, prompt ? kMaxRows : kServeRows);
    }
    void finish(bool prompt) {
        if (prompt && draft_live_)
            for (const auto& g : book_.planned())
                if (g.slot == 0U) draft_.keep(g.pos0, g.rows);
        book_.finish(prompt);
    }
    void commit(std::span<const std::uint32_t> kept) {
        book_.check_accept(kept);
        const auto& pending = book_.pending();
        for (std::size_t i = 0; i < pending.size(); ++i) {
            const auto& g = pending[i];
            if (kept[i] != g.rows) {
                device_.select_slot(g.slot);
                device_.rewind(g.pos0 + kept[i]);
            }
            if (g.slot == 0U && draft_live_) draft_.keep(g.pos0, kept[i]);
        }
        book_.commit(kept);
    }
    void restored(std::uint32_t lane, std::uint32_t rows) {
        if (!book_.pending().empty()) throw std::logic_error("ernie serve: restore during verify");
        book_.set_committed(lane, rows);
        if (lane == 0U) retire_draft();
    }
    bool draft_live() const { return draft_live_; }
    void retire_draft() {
        if (draft_live_ && draft_.live) draft_.live(false);
        draft_live_ = false;
    }
    void propose(std::span<const float> embeddings, std::uint32_t anchor, std::span<std::uint32_t> out) {
        const auto position = book_.committed(0U);
        if (!draft_live_ || !book_.pending().empty() || out.empty() || out.size() > dspark_declaration.max_k ||
            position + dspark_declaration.block > draft_data::drafter::policy::context_positions)
            throw std::logic_error("ernie serve: invalid draft proposal");
        draft_.propose(embeddings, anchor, position, out);
    }

private:
    Device& device_;
    FollowerDraft draft_;
    session::SlotBook book_;
    std::vector<session::SlotRows> extents_;
    bool draft_live_ = false;
};

// Adapter of the shared FixedKvCohort for a resident rank that holds the complete model (no link).
template<class Device>
class LocalSlots {
public:
    static constexpr bool stage_whole_round = true;

    LocalSlots(Device& device, Settings settings, std::uint32_t slots, FollowerDraft draft = {},
               bool resident_reuse = true)
        : device_(device), settings_(std::move(settings)),
          state_(device, slots, settings_.context, std::move(draft)), lanes_(slots), resident_reuse_(resident_reuse) {}

    void allocate_slots(std::uint32_t slots) const {
        if (slots != lanes_.size()) throw std::logic_error("ernie serve: inconsistent slot plan");
    }
    bool final_logits_supported() const { return true; }
    std::uint32_t logit_width() const { return static_cast<std::uint32_t>(draft_data::dims::vocab); }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        const auto& scores = reply_.scores.at(row);
        if (out.size() != scores.size()) throw std::logic_error("ernie serve: missing score row");
        std::ranges::copy(scores, out.begin());
    }
    // Per-request score policy (--greedy-id-only): one trait word, 0 = ids only, 1 = full scores; none = full scores.
    void bind_slot(std::uint32_t lane, std::uint64_t, std::span<const std::uint32_t> traits) {
        if (traits.size() > 1U || (!traits.empty() && traits.front() > 1U))
            throw std::logic_error("ernie serve: invalid score policy");
        lanes_.at(lane).scores = traits.empty() || traits.front() != 0U;
    }
    void abort() { failed_ = true; }
    void close() noexcept {}

    std::uint32_t max_slot_window() const { return kVerifyRows; }
    std::uint32_t max_slot_window(std::uint32_t lane) const { return verify_room(state_.book().committed(lane)); }
    std::uint32_t max_mixed_rows() const { return kServeRows; }
    serve::CohortVerifyWork mixed_slot_work() const {
        const auto rows = state_.book().planned_rows();
        return {.physical_rows = rows, .passes = 1U, .max_pass_rows = rows};
    }

    void stage_slot_rows(std::span<const session::SlotRows> lanes, std::span<const std::uint32_t> ids,
                         std::span<std::uint32_t> top) {
        groups_.clear();
        for (const auto& lane : lanes) groups_.push_back({lane, lanes_.at(lane.slot).scores});
        forward(groups_, ids, false, true);
        std::ranges::copy(reply_.ids, top.begin());
    }
    void commit_slot_rows(std::span<const session::SlotRows>, std::span<const std::uint32_t>,
                          std::span<const std::uint32_t> keep) {
        state_.commit(keep);
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> top) {
        extents_.clear();
        for (const auto lane : lanes) extents_.push_back({lane, 1U});
        stage_slot_rows(extents_, ids, top);
        keep_.assign(lanes.size(), 1U);
        commit_slot_rows(extents_, ids, keep_);
    }

    serve::PrefillGroupCapacity prefill_group_capacity() const {
        return {.members = static_cast<std::uint32_t>(lanes_.size()), .rows = kMaxRows,
                .member_rows = kMaxRows, .windows = static_cast<std::uint32_t>(lanes_.size()),
                .local_rows = kMaxRows, .window_rows = kMaxRows, .rejected_class_mask = kMultiWindow,
                .burst_rows = kMaxRows};
    }
    std::uint32_t prefill_route_class(std::uint64_t rows) const {
        const auto window = prompt_window(settings_, rows);
        return rows <= window ? window : window | kMultiWindow;
    }
    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> ids, bool first) {
        if (first) reset(lane, static_cast<std::uint32_t>(ids.size()));
        const auto start = state_.book().committed(lane);
        const auto window = prompt_window(settings_, start + ids.size());
        check_window(window);
        for (std::size_t at = 0; at < ids.size();) {
            const auto rows = std::min<std::size_t>(window - (start + at) % window, ids.size() - at);
            const bool final = at + rows == ids.size();
            const ServeGroup group{{lane, static_cast<std::uint32_t>(rows)}, final && lanes_[lane].scores};
            forward(std::span(&group, 1U), ids.subspan(at, rows), true, final);
            at += rows;
        }
        return reply_.ids.at(0);
    }
    void prefill_group_first(std::span<const std::uint32_t> lanes,
                             std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> top) {
        groups_.clear();
        prompt_ids_.clear();
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto lane = lanes[i];
            const auto rows = static_cast<std::uint32_t>(prompts[i].size());
            if (rows > prompt_window(settings_, rows))
                throw std::logic_error("ernie serve: grouped prompt exceeds its native window");
            reset(lane, rows);
            groups_.push_back({{lane, rows}, lanes_[lane].scores});
            prompt_ids_.insert(prompt_ids_.end(), prompts[i].begin(), prompts[i].end());
        }
        forward(groups_, prompt_ids_, true, true);
        std::ranges::copy(reply_.ids, top.begin());
    }
    bool model_ready() const { return state_.draft_live(); }
    void set_live(bool live) {
        if (!live && model_ready()) state_.retire_draft();
    }
    void release_slot(std::uint32_t lane) {
        if (!failed_ && lane == 0U) set_live(false);
    }
    void propose(std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        const auto width = static_cast<std::size_t>(draft_data::dims::hidden);
        embeddings_.resize(width * (noise_ ? 2U : 1U));
        device_.read_embedding(anchor, std::span(embeddings_).first(width));
        if (noise_) device_.read_embedding(dspark_declaration.noise_token, std::span(embeddings_).last(width));
        noise_ = false;
        out.resize(depth);
        state_.propose(embeddings_, anchor, out);
    }

    std::uint64_t resident_prefix_rows(std::uint32_t lane, std::span<const std::uint32_t> prompt,
                                       std::span<const std::uint32_t>) const noexcept {
        if (!resident_reuse_ || lane >= lanes_.size() || prompt.empty() || settings_.decoded_tile) return 0;
        const auto& cached = lanes_[lane].retained;
        const auto candidate = std::mismatch(cached.begin(), cached.end(), prompt.begin(), prompt.end());
        const auto rows = std::min(static_cast<std::size_t>(candidate.first - cached.begin()), prompt.size() - 1U);
        return rows - rows % kPoolRows;
    }
    std::uint64_t restore_slot(std::uint32_t lane, std::span<const std::uint32_t> prompt) {
        const auto rows = static_cast<std::uint32_t>(resident_prefix_rows(lane, prompt, {}));
        lanes_.at(lane).retained.clear();
        if (rows != 0U) state_.rewind(lane, rows);
        return rows;
    }
    bool slot_state_supported() const { return !settings_.decoded_tile; }
    bool decode_rows_reusable() const { return slot_state_supported(); }
    std::uint64_t restore_alignment() const { return kPoolRows; }
    session::RankState capture_slot_state(std::uint32_t lane, std::uint64_t committed,
                                          serve::CohortBackend::LaneStatePurpose) {
        if (!slot_state_supported() || committed > state_.book().committed(lane) || committed < kPoolRows)
            throw std::runtime_error("ernie serve: state has no aligned prefix");
        const auto rows = static_cast<std::uint32_t>(committed - committed % kPoolRows);
        auto snapshot = std::make_shared<ServeSnapshot>();
        snapshot->rows = rows;
        snapshot->image = device_.capture_image(lane, rows);
        const auto bytes = sizeof(ServeSnapshot) + snapshot->image.size();
        return {std::move(snapshot), bytes};
    }
    bool restore_slot_state(std::uint32_t lane, const session::RankState& state, std::uint64_t requested) {
        if (failed_ || !slot_state_supported() || !state.owner || requested == 0U ||
            requested > settings_.context || requested % kPoolRows != 0U) return false;
        const auto& snapshot = *std::static_pointer_cast<const ServeSnapshot>(state.owner);
        const auto rows = static_cast<std::uint32_t>(requested);
        if (rows > snapshot.rows) return false;
        device_.restore_image(lane, snapshot.rows, rows, snapshot.image);
        state_.restored(lane, rows);
        lanes_.at(lane).retained.clear();
        return true;
    }
    void capture_slot(std::uint32_t lane, std::span<const std::uint32_t> ids) {
        if (!resident_reuse_ || settings_.decoded_tile) return;
        if (ids.size() > state_.book().committed(lane))
            throw std::logic_error("ernie serve: retained tokens past the slot frontier");
        lanes_.at(lane).retained.assign(ids.begin(), ids.end());
    }

    std::string slot_state_layout() const {
        return "ernie-kv-v1|" + settings_.model + "|" + std::to_string(settings_.context) + "|local";
    }
    std::vector<std::uint8_t> encode_slot_state(const session::RankState& state) const {
        const auto& snapshot = *std::static_pointer_cast<const ServeSnapshot>(state.owner);
        session::state_image::Image image;
        image.layout = slot_state_layout();
        image.position = snapshot.rows;
        image.regions.push_back({"lead", snapshot.image});
        const auto bytes = session::state_image::encode(image);
        std::vector<std::uint8_t> encoded(bytes.size());
        std::memcpy(encoded.data(), bytes.data(), bytes.size());
        return encoded;
    }
    session::RankState decode_slot_state(std::vector<std::uint8_t> encoded) {
        auto image = session::state_image::decode(std::as_bytes(std::span(encoded)), slot_state_layout());
        if (image.position == 0U || image.position > settings_.context || image.position % kPoolRows != 0U ||
            !image.tokens.empty() || image.regions.size() != 1U)
            throw std::runtime_error("ernie serve: invalid cache image shape");
        const auto rows = static_cast<std::uint32_t>(image.position);
        if (image.regions[0].name != "lead" || image.regions[0].bytes.size() != device_.image_bytes(rows))
            throw std::runtime_error("ernie serve: invalid cache region shape");
        auto snapshot = std::make_shared<ServeSnapshot>();
        snapshot->rows = rows;
        snapshot->image = std::move(image.regions[0].bytes);
        const auto size = sizeof(ServeSnapshot) + snapshot->image.size();
        return {std::move(snapshot), size};
    }

private:
    static constexpr std::uint32_t kMultiWindow = 1U << 31U;

    void reset(std::uint32_t lane, std::uint32_t rows) {
        if (failed_) throw std::runtime_error("ernie serve: cohort stopped");
        const bool model = settings_.draft_depth != 0U && (settings_.draft == "auto" || settings_.draft == dspark_declaration.id);
        const auto draft_rows = lane == 0U && model ? rows : 0U;
        lanes_.at(lane).retained.clear();
        state_.reset(lane, draft_rows);
        if (lane == 0U) noise_ = true;
    }

    void forward(std::span<const ServeGroup> groups, std::span<const std::uint32_t> ids, bool prompt, bool final) {
        if (failed_) throw std::runtime_error("ernie serve: cohort stopped");
        const auto plan = state_.plan(groups, prompt);
        if (state_.book().planned_rows() != ids.size()) throw std::logic_error("ernie serve: inconsistent token rows");
        device_.local_groups(plan, groups, ids, prompt, final, reply_);
        state_.finish(prompt);
    }

    struct Lane {
        std::uint32_t scores = 1U;
        std::vector<std::uint32_t> retained;
    };
    Device& device_;
    Settings settings_;
    ServeState<Device> state_;
    std::vector<Lane> lanes_;
    std::vector<ServeGroup> groups_;
    std::vector<session::SlotRows> extents_;
    std::vector<std::uint32_t> prompt_ids_, keep_;
    std::vector<float> embeddings_;
    ServeReply reply_;
    bool resident_reuse_;
    bool failed_ = false, noise_ = true;
};

}  // namespace strix::ernie::pair
