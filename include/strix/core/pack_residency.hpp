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

// Placement of resident images inside a few large backend allocations (slabs) instead of one allocation per image.
// A budget grant admits hundreds of images of 1-2 MiB, all first met by one prompt; a device allocation per image put
// one allocator call per image into that prompt. Slabs of kSlabBytes cut that to ceil(held / kSlabBytes) calls.
//   * the slabs never hold more than the budget: a slab is opened only within the budget no slab holds yet, so an image
//     that fits neither the open slabs nor that remainder takes the scratch path (the pack count stays the incumbent's);
//   * the image bytes and keys are unchanged (only their addresses move), so a hit returns the same bytes;
//   * a released image's bytes are reused only after every image is released (all slabs rewind, never freed): callers
//     release after the device no longer reads the images, as before.
// Addresses are integers: the backend allocates a slab and records it with add().
class PackSlabArena {
public:
    static constexpr std::uint64_t kSlabBytes = 64ULL << 20U;
    static constexpr std::uint64_t kAlign = 256U;
    static constexpr std::uint64_t align_up(std::uint64_t bytes) noexcept { return (bytes + kAlign - 1U) & ~(kAlign - 1U); }

    // Address of `bytes` in a recorded slab (the open one, then later ones), or 0 when none has room.
    std::uintptr_t take(std::uint64_t bytes) noexcept {
        const auto need = align_up(bytes);
        if (need == 0U) return 0U;
        for (; open_ < slabs_.size(); ++open_) {
            auto& s = slabs_[open_];
            if (need <= s.bytes - s.top) {
                const auto at = s.base + static_cast<std::uintptr_t>(s.top);
                s.top += need;
                live_ += need;
                return at;
            }
        }
        return 0U;
    }
    // Bytes of the slab to open when take(bytes) found no room: kSlabBytes, at least the image, at most the part of
    // `budget` that no slab holds yet. 0: no slab may be opened (the image takes the scratch path).
    std::uint64_t slab_for(std::uint64_t bytes, std::uint64_t budget) const noexcept {
        const auto need = align_up(bytes);
        const auto unheld = budget > held_ ? budget - held_ : 0U;
        if (need == 0U || need > unheld) return 0U;
        return std::min(std::max(kSlabBytes, need), unheld);
    }
    // Records a slab the backend allocated (`bytes` as slab_for returned); it becomes the open slab.
    void add(std::uintptr_t base, std::uint64_t bytes) {
        slabs_.push_back(Slab{base, bytes, 0U});
        held_ += bytes;
        open_ = slabs_.size() - 1U;
    }
    bool owns(std::uintptr_t address) const noexcept {
        return std::any_of(slabs_.begin(), slabs_.end(),
                           [&](const Slab& s) { return address >= s.base && address - s.base < s.bytes; });
    }
    // An image taken with take(bytes) is no longer read. When nothing is live, every slab rewinds.
    void release(std::uint64_t bytes) noexcept {
        const auto n = align_up(bytes);
        live_ = n > live_ ? 0U : live_ - n;
        if (live_ != 0U) return;
        for (auto& s : slabs_) s.top = 0U;
        open_ = 0U;
    }
    std::uint64_t held() const noexcept { return held_; }
    std::uint64_t live() const noexcept { return live_; }
    std::size_t slabs() const noexcept { return slabs_.size(); }

private:
    struct Slab {
        std::uintptr_t base = 0;
        std::uint64_t bytes = 0, top = 0;
    };
    std::vector<Slab> slabs_;
    std::size_t open_ = 0;
    std::uint64_t held_ = 0, live_ = 0;
};

// The slabs of the Q8 lane images (every pack table shares them, under the same cache lock).
inline PackSlabArena& q8_lane_residency_arena() {
    static PackSlabArena arena;
    return arena;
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
