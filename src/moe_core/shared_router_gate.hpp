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
}
