#pragma once

#include <cstdint>

namespace strix::exec {

// Physical rows in a wide cohort table. The short verification ABI has its own limit.
inline constexpr std::uint32_t kCohortTableMaxRows = 512U;

}  // namespace strix::exec
