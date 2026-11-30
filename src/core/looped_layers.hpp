#pragma once

#include "strix/core/loop_plan.hpp"

#include <array>
#include <stdexcept>

namespace strix::core {

// Weight identity is physical. Persistent state identity is a visit in
// execution order and is independent of the transient residual snapshots.
// Compile-time view of a per-pass LoopPlan: every index rule is LoopPlan's.
template <unsigned Layers, unsigned First, unsigned End, unsigned Passes>
struct LoopedLayers {
    static_assert(First < End && End <= Layers && Passes > 0);
    static constexpr LoopPlan plan{Layers, First, End, Passes};
    static_assert(plan.valid());
    static constexpr unsigned core_width = plan.core_width();
    static constexpr unsigned core_end_visit = plan.core_end_visit();
    static constexpr unsigned visits = plan.visits();

    static constexpr bool is_core(unsigned layer) { return plan.is_core(layer); }

    static constexpr unsigned state_slot(unsigned layer, unsigned pass) { return plan.state_slot(layer, pass); }

    static constexpr std::array<LayerVisit, visits> schedule() {
        std::array<LayerVisit, visits> result{};
        for (unsigned ordinal = 0; ordinal < visits; ++ordinal) result[ordinal] = plan.visit(ordinal);
        return result;
    }

    // Validate a family-supplied physical/pass/logical tuple before addressing
    // persistent storage for the visit.
    static constexpr bool valid_visit(LayerVisit visit) { return plan.valid_visit(visit); }

    // The adapter captures the previous pass before restoring the entry.
    // Persistent state is only addressed by run_layer's visit.
    template <class Adapter>
    static void run(Adapter& adapter) {
        constexpr auto order = schedule();
        for (const LayerVisit visit : order) {
            if (visit.physical_layer == First) {
                if (visit.pass == 0) {
                    adapter.save_core_entry();
                } else {
                    adapter.capture_previous_pass(visit.pass - 1);
                    adapter.restore_core_entry();
                }
            }
            adapter.run_layer(visit);
        }
    }
};

}  // namespace strix::core
