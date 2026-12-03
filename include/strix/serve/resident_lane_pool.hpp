#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// Logical lane numbers survive both first-use allocation and idle eviction.
// Each committed owner has a stable address until its lane is evicted.
template <class Slot>
class ResidentLanePool {
public:
    void resize(std::size_t capacity) { slots_.resize(capacity); }
    [[nodiscard]] std::size_t size() const noexcept { return slots_.size(); }
    [[nodiscard]] Slot* get_if(std::size_t lane) const noexcept {
        return lane < slots_.size() ? slots_[lane].get() : nullptr;
    }
    [[nodiscard]] Slot* at(std::size_t lane) const {
        const auto* const entry = &slots_.at(lane);
        if (!*entry) throw std::logic_error("resident lane used before first prefill or restore");
        return entry->get();
    }
    [[nodiscard]] Slot* operator[](std::size_t lane) const { return at(lane); }
    [[nodiscard]] Slot* front() const { return at(0U); }

    template <class Allocate>
    bool ensure(std::size_t lane, Allocate allocate) {
        auto& slot = slots_.at(lane);
        if (slot) return false;
        slot = allocate();
        return true;
    }
    void evict(std::size_t lane) { slots_.at(lane).reset(); }

private:
    std::vector<std::unique_ptr<Slot>> slots_;
};

}  // namespace strix::serve
