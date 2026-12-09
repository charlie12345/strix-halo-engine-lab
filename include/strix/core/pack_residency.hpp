#pragma once
// Residency of repacked weight images (backend-neutral policy; the device allocation and the pack kernel
// stay with the backend's kernel family).
//
// A kernel family that repacks weights into a step-ordered image keeps a few scratch slots for that image.
// That suits a prompt block (one layer's launches back to back) but a decode round visits every layer once,
// so a small slot cache misses on every layer and repacks the whole model per round. A resident table keeps
// images keyed exactly like the scratch slots, under one process-wide byte budget:
//   * a capacity planner can defer residency until required allocations are funded, then cap optional
//     images by the space left after its commitments. Unbound callers use the first-use budget.
//   * admitted images are never evicted for another image (a cyclic layer order would make any LRU of
//     fewer entries than layers miss on every call), so images over the budget use the scratch slots
//     as before and the pack count never exceeds the incumbent's;
//   * an epoch change (weights rewritten in place) makes every entry stale; the owner releases them.
// The image is a pure function of its key, so a resident hit returns the same bytes a repack would write.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strix::core {

class PackResidencyBudget {
public:
    static constexpr std::uint64_t kFreeShare = 16U;
    static constexpr std::uint64_t kAuto = ~std::uint64_t{0};

    // Budget for `free_bytes` of free device memory; override_mib = kAuto takes the free-memory share.
    static constexpr std::uint64_t budget_for(std::uint64_t free_bytes, std::uint64_t override_mib) noexcept {
        if (override_mib == kAuto) return free_bytes / kFreeShare;
        return override_mib > (kAuto >> 20U) ? kAuto : override_mib << 20U;
    }
    bool resolved() const noexcept { return resolved_; }
    bool awaiting_capacity() const noexcept { return awaiting_capacity_; }
    void defer_until_capacity() noexcept { awaiting_capacity_ = true; }
    void resolve(std::uint64_t free_bytes, std::uint64_t override_mib) noexcept {
        if (resolved_ || awaiting_capacity_) return;
        budget_ = budget_for(free_bytes, override_mib);
        resolved_ = true;
    }
    // Both availability readings exclude already allocated bytes. A zero reading (including unknown)
    // grants no additional space. An explicit setting can request bytes, but cannot spend headroom.
    void resolve_capacity(std::uint64_t device_free, std::uint64_t host_available,
                          std::uint64_t headroom, std::uint64_t override_mib) noexcept {
        if (!awaiting_capacity_) return;
        const auto available = std::min(device_free, host_available);
        const auto optional = available > headroom ? available - headroom : 0U;
        budget_ = used_ + std::min({optional, budget_for(available, override_mib), kAuto - used_});
        resolved_ = true;
        awaiting_capacity_ = false;
    }
    // Reserves `bytes` when they fit the remaining budget.
    bool admit(std::uint64_t bytes) noexcept {
        if (!resolved_ || awaiting_capacity_ || bytes == 0U || bytes > budget_ - used_) return false;
        used_ += bytes;
        return true;
    }
    void release(std::uint64_t bytes) noexcept { used_ = bytes > used_ ? 0U : used_ - bytes; }
    std::uint64_t budget() const noexcept { return budget_; }
    std::uint64_t used() const noexcept { return used_; }

private:
    std::uint64_t budget_ = 0, used_ = 0;
    bool resolved_ = false, awaiting_capacity_ = false;
};

// The Q8 lane pack tables across HIP translation units draw from this same process budget.
inline PackResidencyBudget& q8_lane_residency_budget() {
    static PackResidencyBudget budget;
    return budget;
}

// Resident images of one image family. Key needs operator==; base is the backend's allocation.
template <class Key> class ResidentPackTable {
public:
    struct Entry {
        Key key{};
        void* base = nullptr;
        std::uint64_t bytes = 0;
        unsigned epoch = 0;
    };

    // The resident image of `key` in `epoch`, or nullptr.
    void* find(const Key& key, unsigned epoch) const {
        for (const auto& e : entries_)
            if (e.epoch == epoch && e.key == key) return e.base;
        return nullptr;
    }
    bool has_stale(unsigned epoch) const {
        for (const auto& e : entries_)
            if (e.epoch != epoch) return true;
        return false;
    }
    // Removes the entries of other epochs, returns their budget to `budget` and hands them to the caller to free
    // (after the device no longer reads them).
    std::vector<Entry> take_stale(unsigned epoch, PackResidencyBudget& budget) {
        std::vector<Entry> stale, kept;
        for (auto& e : entries_) (e.epoch == epoch ? kept : stale).push_back(e);
        for (const auto& e : stale) budget.release(e.bytes);
        entries_ = std::move(kept);
        return stale;
    }
    // Records an image whose bytes `budget.admit` already reserved.
    void add(const Key& key, void* base, std::uint64_t bytes, unsigned epoch) { entries_.push_back(Entry{key, base, bytes, epoch}); }
    std::size_t size() const noexcept { return entries_.size(); }

private:
    std::vector<Entry> entries_;
};

} // namespace strix::core
