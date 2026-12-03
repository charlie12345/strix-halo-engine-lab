// Host test: shared FAST default resolver for the HIP grouped BF16 MoE decode and its pretile image.
#include "strix/serve/hip_grouped_moe_default.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
}
}  // namespace

int main() {
    using namespace strix::serve;
    constexpr std::uint64_t GiB = 1ULL << 30;
    // Not a profile default (explicit or EXACT): the resolver leaves everything alone.
    auto d = resolve_hip_grouped_moe({});
    require(!d.grouped && d.decline.empty(), "no default outside FAST");
    // CUDA, non-RDNA3, non-packed routes decline to packed R1 with a reason.
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "cuda", .grouped_device = true, .packed_route = true});
    require(!d.grouped && d.identity == "packed-r1" && !d.decline.empty(), "CUDA declines");
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "hip", .grouped_device = false, .packed_route = true});
    require(!d.grouped && !d.decline.empty(), "device declines");
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "hip", .grouped_device = true, .packed_route = false});
    require(!d.grouped && !d.decline.empty(), "route declines");
    HipGroupedMoeInputs in{.profile_default = true, .backend = "hip", .grouped_device = true, .packed_route = true};
    d = resolve_hip_grouped_moe(in);
    require(d.grouped && d.identity == "grouped-bf16" && d.decline.empty(), "HIP FAST grouped");
    // Pretile admitted when free memory covers the image plus the KV/slot reserve.
    in.pretile_bytes = 13759414272ULL;  // Inkling B2 receipt
    in.free_bytes = 100 * GiB;
    in.reserve_bytes = 60 * GiB;
    auto p = resolve_hip_pretile(in, d);
    require(p.pretile && p.identity == "grouped-bf16+pretile", "pretile admitted");
    in.free_bytes = 70 * GiB;  // 70 - 12.8 < 60
    p = resolve_hip_pretile(in, d);
    require(!p.pretile && p.grouped && p.identity == "grouped-bf16" && !p.decline.empty(), "low memory: grouped only");
    in.free_bytes = 10 * GiB; in.reserve_bytes = 0;  // image larger than free
    p = resolve_hip_pretile(in, d);
    require(!p.pretile, "image larger than free memory");
    in.free_bytes = 100 * GiB; in.explicit_pretile = 0;
    p = resolve_hip_pretile(in, d);
    require(!p.pretile && p.decline == "pretile forced off", "explicit off wins");
    in.explicit_pretile = 1; in.free_bytes = 0;
    p = resolve_hip_pretile(in, d);
    require(p.pretile, "explicit on wins");
    in.explicit_pretile = -1; in.pretile_bytes = 0;
    p = resolve_hip_pretile(in, d);
    require(!p.pretile && !p.decline.empty(), "no NVFP4 bank");
    // Switch parsing matches EnvFlagMatch::exact.
    require(explicit_switch(nullptr) == -1 && explicit_switch("") == -1 && explicit_switch("1") == 1 &&
            explicit_switch("0") == 0 && explicit_switch("yes") == 0, "switch parsing");
    // One load-time identity: first bind wins, a different later value is refused.
    require(hip_pretile_load::bind(true) && hip_pretile_load::enabled(), "first bind");
    require(hip_pretile_load::bind(true) && !hip_pretile_load::bind(false) && hip_pretile_load::enabled(), "frozen");
    std::puts("hip_grouped_moe_default_tests PASS");
    return 0;
}
