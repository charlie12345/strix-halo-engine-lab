#pragma once

// HIP device of the shared paged lookup draft owner (strix/spec/lookup/paged_lookup_draft.hpp): the cohort's device
// images (paged_lookup_engine_hip.hpp DeviceMirror) on a stream of their own. The lookup images are independent of
// every model buffer, so their launches need no order against the target's or the predictor's streams; a query
// returns after its proposals are on the host.

#include "strix/spec/lookup/paged_lookup_draft.hpp"

#include <memory>

namespace strix {

// Throws std::runtime_error when the device images cannot be allocated (the caller then keeps the host statement).
[[nodiscard]] std::unique_ptr<lookup::paged_engine::DraftDevice> make_hip_paged_lookup_device(
    const lookup::paged_engine::Config& config);

// The owner with the HIP device bound. An allocation failure is reported on stderr and the owner is returned with the
// host statement only: proposals and emitted ids are the same, the query runs on the host.
[[nodiscard]] std::shared_ptr<lookup::paged_engine::PagedLookupDraft> make_hip_paged_lookup_draft(
    const lookup::paged_engine::PagedLookupDraft::Options& options);

} // namespace strix
