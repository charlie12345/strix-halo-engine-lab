#pragma once

#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/conversation_snapshot_cache.hpp"

#include <algorithm>
#include <exception>

namespace strix::serve {

// A resident checkpoint belongs to one physical lane. The cache owns its
// mutable image. Append-only planes stay resident on that lane.
class ConversationLaneCache final : public CohortLaneHome {
public:
    ConversationLaneCache(CohortBackend& backend, std::uint64_t bytes, std::uint32_t slice)
        : backend_(backend), cache_(bytes), slice_(slice), tail_(backend.prompt_tail_rows()),
          held_back_(!backend.prefill_emits_first()) {}

    [[nodiscard]] std::uint64_t resident_prefix_rows(std::uint32_t lane,
                                                     const CohortRequest& request) const noexcept override {
        if (!request.reuse) return 0U;
        const auto* entry = cache_.find(identity(lane), lookup_key(request));
        return entry ? entry->frontier : 0U;
    }

    [[nodiscard]] unsigned idle_lane_priority(std::uint32_t lane) const noexcept override {
        if (!cache_.get(id(lane))) return 2U;
        return cache_.oldest() == id(lane) ? 1U : 0U;
    }

    std::uint64_t admit(std::uint32_t lane, const CohortRequest& request) override {
        if (request.reuse) {
            const auto* entry = cache_.lookup(identity(lane), lookup_key(request));
            if (entry) {
                try {
                    if (backend_.restore_lane_checkpoint(lane, entry->frontier, *cache_.state(entry->id))) {
                        cache_.touch(entry->id);
                        (void)cache_.acquire(entry->id);
                        return entry->frontier;
                    }
                } catch (const std::exception&) {
                    // Cold prefill resets the lane if restoring its image failed.
                }
            }
        }
        forget_resident(lane);
        return 0U;
    }

    void prefill_checkpoint(std::uint32_t lane, const CohortRequest& request,
                            std::span<const std::uint32_t> key) noexcept override {
        if (!request.retain || key.empty() || key.size() != checkpoint(request)) return;
        const auto lane_id = id(lane);
        if (const auto* entry = cache_.get(lane_id); entry && entry->frontier >= key.size()) return;
        try {
            const auto bytes = backend_.lane_checkpoint_bytes(lane, key.size());
            if (bytes == 0U || ConversationKeep::charged_bytes(bytes, key.size()) > cache_.budget()) return;
            forget_resident(lane);
            // Preserve the other lanes' checkpoints if the configured grant is full.
            if (!cache_.can_stage(bytes, key.size())) return;
            auto state = backend_.capture_lane_checkpoint(lane, key.size());
            if (state.size() != bytes) return;
            KeepCandidate candidate{lane_id, identity(lane), KeepKind::prompt_end,
                                    {key.begin(), key.end()}, key.size(), bytes};
            if (!cache_.prepare(std::move(candidate), std::move(state))) return;
            cache_.commit(true);
            (void)cache_.acquire(lane_id);
        } catch (const std::exception&) {
            // Retention is optional. Capture only reads committed state.
        }
    }

    void prompt_read(std::uint32_t, const CohortRequest&, std::span<const std::uint32_t>) noexcept override {}

    void retire(std::uint32_t lane, const CohortRequest&, std::span<const std::uint32_t>,
                bool complete) noexcept override {
        cache_.release(id(lane));
        if (!complete) forget_resident(lane);
    }

    void forget_resident(std::uint32_t lane) noexcept override {
        cache_.release(id(lane));
        (void)cache_.erase(id(lane), KeepEvict::replaced);
    }

private:
    static constexpr std::uint64_t id(std::uint32_t lane) { return std::uint64_t{lane} + 1U; }
    static constexpr KeepIdentity identity(std::uint32_t lane) { return {0U, id(lane)}; }

    [[nodiscard]] std::size_t checkpoint(const CohortRequest& request) const noexcept {
        // Complete nonterminal slices only. Leave more than the largest
        // absorbable tail so a different suffix cannot change the saved pass.
        if (request.prompt.size() <= static_cast<std::size_t>(held_back_)) return 0U;
        const auto rows = request.prompt.size() - static_cast<std::size_t>(held_back_);
        return slice_ != 0U && rows > tail_ ? (rows - tail_ - 1U) / slice_ * slice_ : 0U;
    }
    [[nodiscard]] std::span<const std::uint32_t> lookup_key(const CohortRequest& request) const noexcept {
        const auto prompt = std::span<const std::uint32_t>(request.prompt);
        return prompt.first(std::min(prompt.size(), checkpoint(request) + 1U));
    }

    CohortBackend& backend_;
    ConversationSnapshotCache cache_;
    std::size_t slice_, tail_;
    bool held_back_;
};

} // namespace strix::serve
