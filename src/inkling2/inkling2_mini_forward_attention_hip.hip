// MiniForwardBackend grouped attention on HIP: the twin of inkling2_mini_forward_attention_cuda.cu. Host launch code
// only; every kernel it launches is an instantiation of a shared family template, compiled in this unit.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2_mini_forward_backend.hpp"

namespace strix::inkling2 {

#include "inkling2_mini_forward_attention_adapter.inc"

void MiniForwardBackend::attention_grouped(LayerVisit visit, const MiniResidentAttentionGroup* single,
                           std::span<const MiniResidentAttentionGroup> groups,
                           MiniConstRows query, MiniConstRows key, MiniConstRows value, MiniMutableRows output)
#include "inkling2_mini_forward_attention_grouped.inc"

}  // namespace strix::inkling2
