// attn_core::dense::PreparedBf16StepEpilogue: the one-row step takes its epilogue only with both the gate's
// operands; a partial or empty request is the incumbent step (tickets alone never change the route).
#include "attn_core/step_epilogue.hpp"

#include <cassert>
#include <cstdio>

int main() {
    using strix::attn_core::dense::PreparedBf16StepEpilogue;
    float logits[1] = {0.0F};
    float gated[1] = {0.0F};
    unsigned tickets[1] = {0U};

    static_assert(!PreparedBf16StepEpilogue{}.admits());
    assert(!PreparedBf16StepEpilogue{}.admits());
    assert(!PreparedBf16StepEpilogue{logits, nullptr, nullptr}.admits());
    assert(!PreparedBf16StepEpilogue{nullptr, gated, nullptr}.admits());
    assert(!PreparedBf16StepEpilogue{nullptr, nullptr, tickets}.admits());
    assert(!PreparedBf16StepEpilogue{nullptr, gated, tickets}.admits());
    assert(PreparedBf16StepEpilogue{logits, gated, nullptr}.admits());
    assert(PreparedBf16StepEpilogue{logits, gated, tickets}.admits());
    assert(!PreparedBf16StepEpilogue{}.gated_written);
    std::puts("step epilogue host tests passed");
    return 0;
}
