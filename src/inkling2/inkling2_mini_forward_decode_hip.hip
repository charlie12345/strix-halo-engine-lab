// MiniForwardBackend MoE on HIP: the twin of inkling2_mini_forward_decode_cuda.cu. Host launch code only; every
// kernel it launches is an instantiation of a shared family template, compiled in this unit.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2_mini_forward_backend.hpp"

namespace strix::inkling2 {

#include "inkling2_mini_forward_packed_moe.inc"

template <class Tail>
void MiniForwardBackend::moe_with(LayerVisit visit, MiniConstRows input, MiniMutableRows output, const Tail& tail)
#include "inkling2_mini_forward_moe_with.inc"

void MiniForwardBackend::moe(LayerVisit visit, MiniConstRows input, MiniMutableRows output)
#include "inkling2_mini_forward_moe.inc"

// moe_tail() (inkling2_mini_forward_backend.hpp) binds the convolution and residual tail from the header.
template void MiniForwardBackend::moe_with<moe_core::r1_tail::ConvResidualTail<kConvTaps>>(
    LayerVisit, MiniConstRows, MiniMutableRows, const moe_core::r1_tail::ConvResidualTail<kConvTaps>&);

}  // namespace strix::inkling2
