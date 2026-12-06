#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <unordered_map>
#include <vector>

namespace strix::moe_core {
// Only the scalar gate row is resident. The router keeps reading its
// selected coefficient storage (F32 original or registered BF16 copy).
struct SharedRouterGateLayout {
    std::uint64_t bytes = 0;

    static constexpr SharedRouterGateLayout make(std::uint64_t hidden) noexcept {
        if (!hidden || hidden > UINT32_MAX) return {};
        return {hidden * sizeof(float)};
    }
};

// Non-owning index from a router tensor address to the gate rows of the
// resident owners. Each owner allocates, reports and frees its own rows and
// removes its entries before freeing them. Several owners may index the same
// router (reload keeps the old owner alive until its last user); the newest
// live entry answers, and an entry answers only for its own width.
template <typename Owner>
class SharedRouterGateIndex {
public:
    struct Entry {
        const Owner* owner = nullptr;
        const float* gate = nullptr;
        std::uint32_t hidden = 0;
    };

    bool add(const void* router, Entry entry) {
        if (!router || !entry.owner || !entry.gate || !entry.hidden) return false;
        auto& entries = rows_[router];
        if (std::any_of(entries.begin(), entries.end(), [&](const Entry& e) { return e.owner == entry.owner; }))
            return false;
        entries.push_back(entry);
        return true;
    }

    void remove(const Owner* owner) {
        for (auto it = rows_.begin(); it != rows_.end();) {
            auto& entries = it->second;
            entries.erase(std::remove_if(entries.begin(), entries.end(),
                [&](const Entry& e) { return e.owner == owner; }), entries.end());
            it = entries.empty() ? rows_.erase(it) : std::next(it);
        }
    }

    [[nodiscard]] std::optional<Entry> find(const void* router, std::uint32_t hidden) const {
        const auto it = rows_.find(router);
        if (it == rows_.end() || it->second.empty() || it->second.back().hidden != hidden) return std::nullopt;
        return it->second.back();
    }

    [[nodiscard]] std::size_t size() const noexcept {
        std::size_t n = 0;
        for (const auto& [router, entries] : rows_) n += entries.size();
        return n;
    }

private:
    std::unordered_map<const void*, std::vector<Entry>> rows_;
};

// The multi-row (verify window) form of the same extra row. Each row's sigmoid
// goes to the F32 slot after that row's top-k weights; the router kernel's last
// blocks take one row each, and the shared-expert rows epilogue reads the slot
// instead of the scalar gate dot of its activation launch.
struct SharedRouterGateRows {
    // Router forms that stage every row's activations in LDS and have a consumer: the one-row
    // decode and the four-row window (two-row windows keep their own scalar gate; eight rows
    // are not staged).
    static constexpr bool admits_rows(std::uint32_t rows) noexcept {
        return rows == 1U || rows == 4U;
    }
    static constexpr std::uint64_t slot_offset(std::uint32_t top_k) noexcept {
        return std::uint64_t{top_k} * sizeof(float);
    }
    // The buffer plan reserves exactly one float after the weights (logical_rows 1).
    static constexpr bool admits_route_bytes(std::uint64_t route_weight_bytes, std::uint32_t top_k) noexcept {
        return top_k != 0U && route_weight_bytes == slot_offset(top_k) + sizeof(float);
    }
    // First row block b of a grid of g blocks computes; later rows step by g. Returns
    // >= rows when the block computes none.
    static constexpr std::uint32_t block_row(std::uint32_t grid, std::uint32_t block) noexcept {
        return grid - 1U - block;
    }
    // A row's record is consumed only by the shared-expert step right after its
    // router, on the same hidden row and behind the router's stream.
    template <typename Record>
    static constexpr bool consumes(const Record* record, std::uintptr_t hidden, std::uint32_t step,
        const void* stream) noexcept {
        return record && record->gate && record->hidden == hidden && record->route_step + 1U == step &&
            record->stream == stream;
    }
};
}
