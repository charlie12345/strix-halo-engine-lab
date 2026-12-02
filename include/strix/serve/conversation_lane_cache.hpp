#pragma once

#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/conversation_snapshot_cache.hpp"
#include "strix/serve/paged_prefix.hpp"

#include <algorithm>
#include <exception>
#include <iterator>
#include <list>
#include <optional>
#include <unordered_map>

namespace strix::serve {

// The incumbent conversation checkpoint borrows append-only planes on one
// lane. A paged checkpoint instead owns page references across all lanes of
// the same backend, including after the producer retires.
class ConversationLaneCache final : public CohortLaneHome {
public:
    enum class Storage { lane, paged };

    ConversationLaneCache(CohortBackend& backend, std::uint64_t bytes, std::uint32_t slice,
                          Storage storage = Storage::lane)
        : backend_(backend), cache_(storage == Storage::lane ? bytes : 0U),
          slice_(slice), tail_(backend.prompt_tail_rows()), held_back_(!backend.prefill_emits_first()) {
        if (storage == Storage::paged) paged_.emplace(bytes);
    }

    [[nodiscard]] static bool uses_lane_checkpoint(const CohortBackend& backend, std::uint64_t bytes) {
        return bytes != 0U && backend.paged_kv_block_rows() == 0U;
    }

    // Only ordinary nonterminal slices are candidates: both prompts run the
    // same physical chunk here, even if they can absorb different final tails.
    [[nodiscard]] std::size_t common_checkpoint(const CohortRequest& request,
                                                 const CohortRequest& producer) const {
        if (!request.reuse || !producer.retain || !eligible(request) || !eligible(producer)) return 0U;
        if (const auto limit = std::min(checkpoint(request), checkpoint(producer)); limit >= slice_) {
            const auto first = std::span(request.prompt).first(slice_);
            if (std::ranges::equal(first, std::span(producer.prompt).first(slice_))) return slice_;
        }
        return 0U;
    }

    [[nodiscard]] bool has_paged_prefix(const CohortRequest& request) const {
        if (!paged_ || !request.reuse || !eligible(request)) return false;
        try {
            return paged_->find(lookup_key(request)).entry != 0U;
        } catch (const std::exception&) {
            return false;
        }
    }

    [[nodiscard]] std::uint64_t resident_prefix_rows(std::uint32_t lane,
                                                     const CohortRequest& request) const noexcept override {
        // Shared pages have the same affinity for every slot.
        if (paged_ || !request.reuse) return 0U;
        const auto* entry = cache_.find(identity(lane), lookup_key(request));
        return entry ? entry->frontier : 0U;
    }

    [[nodiscard]] unsigned idle_lane_priority(std::uint32_t lane) const noexcept override {
        if (!cache_.get(id(lane))) return 2U;
        return cache_.oldest() == id(lane) ? 1U : 0U;
    }

    std::uint64_t admit(std::uint32_t lane, const CohortRequest& request) override {
        if (paged_) {
            if (!request.reuse || !eligible(request)) return 0U;
            try {
                const auto hit = paged_->find(lookup_key(request));
                if (hit.entry && backend_.restore_lane_prefix(lane, hit.tokens, paged_->state(hit.entry))) {
                    paged_->touch(hit.entry);
                    return hit.tokens;
                }
            } catch (const std::exception&) {
                // A failed restore falls back to the lane's fresh prefill.
            }
            return 0U;
        }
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
        if (paged_) {
            if (request.retain && eligible(request) && !key.empty() &&
                key.size() <= checkpoint(request) && key.size() % slice_ == 0U) {
                try {
                    const auto suffix = std::span(request.prompt).first(key.size() + 1U);
                    if (paged_->find(suffix).tokens == key.size()) return;
                    const auto bytes = backend_.lane_prefix_bytes(lane, key.size());
                    if (bytes == 0U) return;
                    const auto charge = PagedEntries::charge(bytes, key.size());
                    if (!paged_->make_room(charge)) return;
                    if (auto image = backend_.capture_lane_prefix(lane, key.size()))
                        paged_->insert(key, charge, std::move(image));
                } catch (const std::exception&) {
                    // Retention is optional; the committed lane stays usable.
                }
            }
            return;
        }
        if (!request.retain || key.empty() || key.size() != checkpoint(request)) return;
        const auto lane_id = id(lane);
        const auto* previous = cache_.get(lane_id);
        if (previous && previous->frontier >= key.size()) return;
        try {
            const auto bytes = backend_.lane_checkpoint_bytes(lane, key.size());
            const auto charge = ConversationKeep::charged_bytes(bytes, key.size());
            const auto budget = cache_.budget();
            const auto other_bytes = cache_.bytes() - (previous ? previous->bytes : 0U);
            // Appends leave the previous checkpoint's borrowed prefix intact.
            // Keep it if the replacement cannot fit alongside the other lanes.
            if (bytes == 0U || charge > budget || other_bytes > budget - charge) return;
            forget_resident(lane);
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
    class PagedEntries {
    public:
        explicit PagedEntries(std::uint64_t budget) : budget_(budget) {}

        [[nodiscard]] static std::uint64_t charge(std::uint64_t bytes, std::size_t tokens) noexcept {
            // Reserve index and owner metadata as well as payload and exact key.
            constexpr std::uint64_t per_block = 64U;
            const auto blocks = tokens / attn::kv_grouped_rows::prefix_page_rows;
            if (blocks > (UINT64_MAX - bytes) / per_block) return UINT64_MAX;
            return ConversationKeep::charged_bytes(bytes + blocks * per_block, tokens);
        }

        [[nodiscard]] PrefixMatch find(std::span<const std::uint32_t> tokens) const {
            return index_.lookup({}, tokens);
        }
        [[nodiscard]] const CohortPrefixImage& state(std::uint64_t id) const {
            return *entries_.at(id)->image;
        }
        void touch(std::uint64_t id) {
            lru_.splice(lru_.end(), lru_, entries_.at(id));
        }
        bool make_room(std::uint64_t charge) {
            if (charge > budget_) return false;
            while (bytes_ > budget_ - charge) {
                const auto& entry = lru_.front();
                index_.withdraw(entry.id);
                entries_.erase(entry.id);
                bytes_ -= entry.charge;
                lru_.pop_front();
            }
            return true;
        }
        void insert(std::span<const std::uint32_t> tokens, std::uint64_t charge,
                    std::unique_ptr<const CohortPrefixImage> image) {
            const auto id = index_.seal({}, tokens);
            if (id == 0U) return;
            try {
                lru_.push_back({id, charge, std::move(image)});
                try {
                    entries_.emplace(id, std::prev(lru_.end()));
                } catch (...) {
                    lru_.pop_back();
                    throw;
                }
            } catch (...) {
                index_.withdraw(id);
                throw;
            }
            bytes_ += charge;
        }

    private:
        struct Entry {
            std::uint64_t id, charge;
            std::unique_ptr<const CohortPrefixImage> image;
        };

        std::uint64_t budget_, bytes_ = 0U;
        PrefixDirectory index_{attn::kv_grouped_rows::prefix_page_rows, attn::kv_grouped_rows::prefix_page_rows};
        std::list<Entry> lru_;
        std::unordered_map<std::uint64_t, std::list<Entry>::iterator> entries_;
    };

    [[nodiscard]] bool eligible(const CohortRequest& request) const noexcept {
        return slice_ != 0U && slice_ % attn::kv_grouped_rows::prefix_page_rows == 0U &&
               !request.turn && request.traits.empty();
    }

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
    std::optional<PagedEntries> paged_;
    std::size_t slice_, tail_;
    bool held_back_;
};

} // namespace strix::serve
