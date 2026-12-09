#pragma once
// Residency of repacked weight images (backend-neutral policy; the device allocation and the pack kernel
// stay with the backend's kernel family).
//
// A kernel family that repacks weights into a step-ordered image keeps a few scratch slots for that image.
// That suits a prompt block (one layer's launches back to back) but a decode round visits every layer once,
// so a small slot cache misses on every layer and repacks the whole model per round. A resident table keeps
// images keyed exactly like the scratch slots, under one process-wide byte budget:
//   * the capacity planner funds required allocations before it grants space for optional images.
//     Until a planner grants a budget, every miss uses the scratch slots.
//   * admitted images are never evicted for another image (a cyclic layer order would make any LRU of
//     fewer entries than layers miss on every call), so images over the budget use the scratch slots
//     as before and the pack count never exceeds the incumbent's;
//   * retiring a weight range invalidates its images; an explicit epoch change invalidates all images.
// The image is a pure function of its key, so a resident hit returns the same bytes a repack would write.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace strix::core {

class PackResidencyBudget {
public:
    static constexpr std::uint64_t kFreeShare = 16U;
    static constexpr std::uint64_t kAuto = ~std::uint64_t{0};

    // Requested budget; override_mib = kAuto takes the free-memory share.
    static constexpr std::uint64_t budget_for(std::uint64_t free_bytes, std::uint64_t override_mib) noexcept {
        if (override_mib == kAuto) return free_bytes / kFreeShare;
        return override_mib > (kAuto >> 20U) ? kAuto : override_mib << 20U;
    }
    bool resolved() const noexcept { return resolved_; }
    // An owner that grants capacity after its own allocations (resolve_capacity) claims the budget first; until then
    // nothing is admitted and first-use resolution stays off.
    void defer_until_capacity() noexcept { resolved_ = false; owner_managed_ = true; }
    bool owner_managed() const noexcept { return owner_managed_; }
    // First use without a capacity owner (the incumbent policy for every engine that does not bind resolve_capacity):
    // the free-memory share, or the explicit request, of the device memory free at the first image.
    void resolve_first_use(std::uint64_t device_free, std::uint64_t override_mib) noexcept {
        if (resolved_ || owner_managed_) return;
        budget_ = used_ + std::min(budget_for(device_free, override_mib), kAuto - used_);
        resolved_ = true;
    }
    // Both availability readings exclude already allocated bytes. A zero reading (including unknown)
    // grants no additional space. An explicit setting can request bytes, but cannot spend headroom.
    void resolve_capacity(std::uint64_t device_free, std::uint64_t host_available,
                          std::uint64_t headroom, std::uint64_t override_mib) noexcept {
        if (resolved_) return;
        const auto available = std::min(device_free, host_available);
        const auto optional = available > headroom ? available - headroom : 0U;
        budget_ = used_ + std::min({optional, budget_for(available, override_mib), kAuto - used_});
        resolved_ = true;
    }
    bool can_admit(std::uint64_t bytes) const noexcept {
        return resolved_ && bytes != 0U && bytes <= budget_ - used_;
    }
    // Reserves `bytes` when they fit the remaining budget.
    bool admit(std::uint64_t bytes) noexcept {
        if (!can_admit(bytes)) return false;
        used_ += bytes;
        return true;
    }
    void release(std::uint64_t bytes) noexcept { used_ = bytes > used_ ? 0U : used_ - bytes; }
    std::uint64_t budget() const noexcept { return budget_; }
    std::uint64_t used() const noexcept { return used_; }

private:
    std::uint64_t budget_ = 0, used_ = 0;
    bool resolved_ = false, owner_managed_ = false;
};

// The Q8 lane pack tables across HIP translation units draw from this same process budget.
inline PackResidencyBudget& q8_lane_residency_budget() {
    static PackResidencyBudget budget;
    return budget;
}

struct PackWeightRange {
    std::uintptr_t base;
    std::uint64_t bytes;

    bool contains(const void* pointer) const noexcept {
        const auto address = reinterpret_cast<std::uintptr_t>(pointer);
        return base && address >= base && address - base < bytes;
    }
};

// A release marks cache metadata before the backing address can be reused. Each cache owns
// its device allocations and reclaims retired images once queued readers are safe.
class PackWeightRetirement {
public:
    using Invalidate = void (*)(void*, PackWeightRange) noexcept;

    PackWeightRetirement(void* cache, Invalidate invalidate) noexcept : cache_(cache), invalidate_(invalidate) {
        const auto lock = lock_cache();
        next_ = head_;
        head_ = this;
    }

    ~PackWeightRetirement() {
        const auto lock = lock_cache();
        auto** link = &head_;
        while (*link != this) link = &(*link)->next_;
        *link = next_;
    }

    PackWeightRetirement(const PackWeightRetirement&) = delete;
    PackWeightRetirement& operator=(const PackWeightRetirement&) = delete;

    // Hold while accessing the cache metadata that the callback can invalidate.
    static std::lock_guard<std::mutex> lock_cache() { return std::lock_guard{mutex_}; }

    static void retire(PackWeightRange range) noexcept {
        if (!range.base || !range.bytes) return;
        const auto lock = lock_cache();
        for (auto* entry = head_; entry; entry = entry->next_) entry->invalidate_(entry->cache_, range);
    }

private:
    void* cache_;
    Invalidate invalidate_;
    PackWeightRetirement* next_ = nullptr;
    inline static PackWeightRetirement* head_ = nullptr;
    inline static constinit std::mutex mutex_{};
};

// Resident images of one image family. Key needs operator==; base is the backend's allocation.
template <class Key> class ResidentPackTable {
public:
    struct Entry {
        Key key{};
        void* base = nullptr;
        std::uint64_t bytes = 0;
        unsigned epoch = 0;
        bool retired = false;
    };

    // The resident image of `key` in `epoch`, or nullptr.
    void* find(const Key& key, unsigned epoch) const {
        for (const auto& e : entries_)
            if (!e.retired && e.epoch == epoch && e.key == key) return e.base;
        return nullptr;
    }
    template <class Predicate> void retire_if(Predicate matches) noexcept {
        for (auto& e : entries_)
            if (matches(e.key)) e.retired = true;
    }
    bool has_stale(unsigned epoch) const {
        for (const auto& e : entries_)
            if (e.retired || e.epoch != epoch) return true;
        return false;
    }
    // Removes retired and old-epoch entries, returns their budget and hands them to the caller to free
    // (after the device no longer reads them).
    std::vector<Entry> take_stale(unsigned epoch, PackResidencyBudget& budget) {
        std::vector<Entry> stale, kept;
        for (auto& e : entries_) (!e.retired && e.epoch == epoch ? kept : stale).push_back(e);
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
