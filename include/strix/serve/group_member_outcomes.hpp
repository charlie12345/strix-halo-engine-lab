#pragma once

#include <exception>
#include <type_traits>
#include <utility>

#include "strix/known_prefill_cancelled.hpp"

// Per-member outcomes of a grouped prompt pass (engine-neutral; every runner that serves several requests in one
// prompt pass binds these instead of its own loop).
namespace strix::serve {

// The grouped prompt loop of one cohort pass. `next()` returns the member whose prompt runs next (a pointer, null when
// no member is prefilling); `run(m)` runs its next unit (alone or with peers). A member whose request is cancelled
// before its unit ends at no boundary (`cancel(m, false)`); a member whose own native unit stops at a cancel point
// (KnownPrefillCancelled) ends alone at that boundary (`cancel(m, true)`). In both cases the loop continues with its
// peers: one request's cancel never ends the pass of the others. `cancel` must leave `m` out of `next()`. Any other
// exception propagates to the pass owner unchanged.
template <class Next, class Run, class Requested, class Cancel>
void run_group_prompts(Next&& next, Run&& run, Requested&& requested, Cancel&& cancel) {
    for (auto* member = next(); member != nullptr; member = next()) {
        try {
            if (requested(*member)) cancel(*member, false);
            else run(*member);
        } catch (const KnownPrefillCancelled&) {
            cancel(*member, true);
        }
    }
}

// Retirement of the slots one failure made unusable (for example a failed fence left their destinations
// indeterminate), in two phases:
//   phase 1, for every slot with `affected(s)`: `fence(s)` (noexcept, allocation-free) marks it retired, so no
//            admission leases it again, and establishes the device drain or the fail-stop;
//   phase 2, for every slot: `report(s)` (fallible: formats the error, ends the request; a no-op for a slot phase 1
//            did not fence) runs isolated, so a failure while reporting one slot (std::bad_alloc while formatting)
//            neither skips the next slots nor un-retires any slot.
// No slot is reported before every affected slot is fenced. The first report failure is rethrown after the last
// report; nothing here allocates. `affected` is evaluated once per slot, so `fence` records in the slot what `report`
// needs (for example a pending-report bit).
template <class Slots, class Affected, class Fence, class Report>
void retire_failed_slots(Slots&& slots, Affected&& affected, Fence&& fence, Report&& report) {
    for (auto&& slot : slots) {
        static_assert(noexcept(fence(slot)), "retire_failed_slots: the fence phase must not throw");
        static_assert(noexcept(affected(slot)), "retire_failed_slots: the selection must not throw");
        if (affected(slot)) fence(slot);
    }
    std::exception_ptr first;
    for (auto&& slot : slots) {
        try {
            report(slot);
        } catch (...) {
            if (!first) first = std::current_exception();
        }
    }
    if (first) std::rethrow_exception(first);
}

}  // namespace strix::serve
