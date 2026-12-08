#pragma once
// Residency of repacked weight images (backend-neutral policy; the device allocation and the pack kernel
// stay with the backend's kernel family).
//
// A kernel family that repacks weights into a step-ordered image keeps a few scratch slots for that image.
// That suits a prompt block (one layer's launches back to back) but a decode round visits every layer once,
// so a small slot cache misses on every layer and repacks the whole model per round. A resident table keeps
// images keyed exactly like the scratch slots, under one process-wide byte budget:
//   * the budget is the free device memory at first use divided by kFreeShare, or an explicit override in
//     MiB (0 turns residency off and leaves the scratch slots as the only cache);
//   * admitted images are never evicted for another image (a cyclic layer order would make any LRU of
//     fewer entries than layers miss on every call), so images over the budget use the scratch slots
//     as before and the pack count never exceeds the incumbent's;
//   * an epoch change (weights rewritten in place) makes every entry stale; the owner releases them.
// The image is a pure function of its key, so a resident hit returns the same bytes a repack would write.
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
    void resolve(std::uint64_t free_bytes, std::uint64_t override_mib) noexcept {
        if (resolved_) return;
        budget_ = budget_for(free_bytes, override_mib);
        resolved_ = true;
    }
    // Reserves `bytes` when they fit the remaining budget.
    bool admit(std::uint64_t bytes) noexcept {
        if (!resolved_ || bytes == 0U || bytes > budget_ - used_) return false;
        used_ += bytes;
        return true;
    }
    void release(std::uint64_t bytes) noexcept { used_ = bytes > used_ ? 0U : used_ - bytes; }
    std::uint64_t budget() const noexcept { return budget_; }
    std::uint64_t used() const noexcept { return used_; }

private:
    std::uint64_t budget_ = 0, used_ = 0;
    bool resolved_ = false;
};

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
