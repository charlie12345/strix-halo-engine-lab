// Host regression for the default and explicit choices of grouped selected-attention kernels.
#include "attn_core/kv_head_group.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using strix::attn_core::kv_head_group;
constexpr int kAuto = -1;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void expect(int requested, unsigned per_kv, unsigned want) {
    const unsigned got = kv_head_group(requested, per_kv);
    require(got == want, "kv_head_group(" + std::to_string(requested) + ", " + std::to_string(per_kv) + ") = " +
        std::to_string(got) + ", want " + std::to_string(want));
}

static_assert(kv_head_group(kAuto, 12U) == 12U);
static_assert(kv_head_group(kAuto, 8U) == 8U);
} // namespace

int main() {
    try {
        expect(kAuto, 12U, 12U); // 24 query heads / 2 KV heads: unchanged default
        expect(kAuto, 8U, 8U);   // 16 / 2: was the per-head fallback (8 % 12 != 0)
        expect(kAuto, 16U, 8U);
        expect(kAuto, 6U, 6U);
        expect(kAuto, 4U, 4U);
        expect(kAuto, 9U, 3U);
        expect(kAuto, 2U, 2U);
        expect(kAuto, 1U, 0U);   // MHA: nothing to share
        expect(kAuto, 7U, 0U);
        expect(kAuto, 0U, 0U);   // shape not divisible: per_kv reported as 0 by the caller
        expect(0, 8U, 0U);        // explicit per-head kernels
        expect(12, 8U, 12U);      // explicit admitted G is used as given (caller's divisibility check rejects it)
        expect(4, 8U, 4U);
        expect(8, 24U, 8U);
        expect(5, 8U, 12U);       // not instantiated: preserve the incumbent choice
        expect(strix::attn_core::kDefaultKvHeadGroup, 8U, 12U);
        expect(16, 12U, 12U);
        std::cout << "kv_head_group tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "kv_head_group tests failed: " << e.what() << '\n';
        return 1;
    }
}
