#pragma once

#include "strix/env_flags.hpp"
#include "strix/serve/resident_attention_weight_policy.hpp"

#include <cstdio>
#include <set>
#include <utility>

namespace strix::serve {

class ResidentAttentionWeights {
public:
    void bind(ResidentAttentionWeightPolicy policy) noexcept { policy_ = policy; }

    void select(unsigned rows, unsigned live_rows) {
        use_tensor_ = policy_.use_tensor(live_rows);
        static const bool receipt = envcfg::flag("STRIX_RESIDENT_ATTENTION_WEIGHT_RECEIPT", false, EnvFlagMatch::exact);
        if (receipt && live_rows != 0U && reported_.emplace(live_rows, rows).second) {
            const char* route = policy_.retain_bf16() ? (use_tensor_ ? "cuda-w8-band" : "bf16")
                                                     : (use_tensor_ ? "tensor" : "incumbent");
            std::fprintf(stderr, "strix-resident-attention-weights/v1 rows=%u physical_rows=%u route=%s\n",
                         live_rows, rows, route);
        }
    }

    [[nodiscard]] bool use_tensor() const noexcept { return use_tensor_; }

private:
    ResidentAttentionWeightPolicy policy_{};
    bool use_tensor_{};
    std::set<std::pair<unsigned, unsigned>> reported_;
};

} // namespace strix::serve
