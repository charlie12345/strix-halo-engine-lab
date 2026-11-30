#pragma once

#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/cuda_spec.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"

#include <array>
#include <span>

namespace strix::qwen35 {

// Bind the CUDA slot API to the shared packed engine contract. The slot forward
// keeps each row's arithmetic and lets the shared cohort commit decode windows.
class CudaCohortSlots {
public:
    static constexpr std::uint32_t max_rows = 32;

    explicit CudaCohortSlots(CudaEngine& engine) : engine_(engine) {}
    [[nodiscard]] CudaEngine& engine() const { return engine_; }
    operator CudaEngine&() const { return engine_; }  // SlotMtpDrafts shares the engine's MTP execution.
    [[nodiscard]] std::uint32_t vocab() const { return engine_.config().vocab; }
    [[nodiscard]] bool aborts_slot_windows() const { return true; }
    void configure_slots(std::uint32_t slots) { engine_.configure_slots(slots, engine_.has_mtp()); }
    void reset_slot(std::uint32_t slot) { engine_.reset_slot(slot); }
    void release_slot(std::uint32_t) {}  // reset by the next request's first prefill
    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> top, bool want_head) {
        std::array<SlotRows, max_rows> slots{};
        for (std::size_t i = 0; i < groups.size(); ++i) slots[i] = {groups[i].slot, groups[i].rows};
        const auto members = static_cast<std::uint32_t>(groups.size());
        const bool all_eager = eager == members;
        rows_ = engine_.forward_slots(slots.data(), members, ids.data(), want_head ? LogitRows::all : LogitRows::none,
                                      all_eager, all_eager ? 0U : eager);
        if (!want_head) return;
        try {
            engine_.read_top(rows_, static_cast<std::uint32_t>(top.size()), top.data());
        } catch (...) {
            if (!all_eager) {
                const std::array<std::uint32_t, max_rows> discard{};
                engine_.commit_slots(discard.data());
            }
            throw;
        }
    }
    [[nodiscard]] RowsOut slot_rows() const { return rows_; }
    void read_slot_logits(std::uint32_t row, std::span<float> logits) const {
        engine_.read_logits(rows_, row, logits.data());
    }
    void commit_slots(std::span<const std::uint32_t> keep) { engine_.commit_slots(keep.data()); }

private:
    CudaEngine& engine_;
    RowsOut rows_{};
};

using CudaCohortDrafts = serve::SlotMtpDrafts<CudaEngine, CudaChainDev>;
using CudaCohortBackend = serve::PackedSlotCohort<CudaCohortSlots, CudaCohortDrafts>;

inline CudaCohortBackend cuda_cohort_backend(CudaCohortSlots& slots, std::uint32_t lanes) {
    constexpr auto width = CudaCohortSlots::max_rows;
    CudaCohortBackend backend(slots, lanes, width, slots.engine().options().max_positions,
                              CudaCohortDrafts::Declared{width, model_data::qwen3_8_27b::drafter::arms});
    backend.set_prompt_passes({.group_rows = width, .emits_first = false});
    return backend;
}

}  // namespace strix::qwen35
