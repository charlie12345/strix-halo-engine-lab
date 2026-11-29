// Loop adapter sidecar map (strix/core/loop_adapter.hpp): the Qwen3.8-27B gated_workspace layout is rebuilt from its
// rules (no third-party data in the tree) and must map to 682 tensors / 62,853,632 parameters, the counts of the
// published v3.1 header; broken variants must be refused naming the tensor; the LoRA host reference is checked.
#include "strix/core/loop_adapter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace {
using strix::core::AdapterTensorInfo;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; }
}
void add(std::vector<AdapterTensorInfo>& v, std::string name, std::vector<std::uint64_t> shape) {
    std::uint64_t n = 4;
    for (const auto d : shape) n *= d;
    v.push_back({std::move(name), "F32", std::move(shape), 0, n});
}
// Qwen3.8-27B: H 5120, full attention on every 4th layer (layer % 4 == 3), GDN qkv 10240 / a,b 48 / out in 6144,
// attention q 12288 (gated) / k,v 1024 / o in 6144, MLP 17408. Core 24..39, coda 40..51, ranks 128/128/16, 7 rows.
std::vector<AdapterTensorInfo> qwen27_layout() {
    constexpr std::uint64_t H = 5120, R = 16, P = 7, Rm = 128, Re = 128, F = 17408;
    std::vector<AdapterTensorInfo> v;
    const auto e = std::string("workspace_entry.");
    add(v, e + "entry_a", {Re, 2 * H}); add(v, e + "entry_b", {H, Re});
    for (const char* g : {"g_mix", "g_state"}) {
        add(v, e + g + "_base", {H}); add(v, e + g + "_pass", {P, H}); add(v, e + g + "_rem", {P, H});
    }
    add(v, e + "norm_a.weight", {H}); add(v, e + "norm_s.weight", {H});
    const auto sites = [&](const std::string& p, unsigned layer, bool cond) {
        const auto lora = [&](const std::string& s, std::uint64_t in, std::uint64_t out) {
            add(v, p + s + ".lora_a", {R, in}); add(v, p + s + ".lora_b", {out, R});
            if (cond) { add(v, p + s + ".pass_delta", {P, R}); add(v, p + s + ".rem_delta", {P, R}); }
        };
        if (layer % 4 == 3) {
            lora("self_attn.q_proj", H, 12288); lora("self_attn.k_proj", H, 1024);
            lora("self_attn.v_proj", H, 1024); lora("self_attn.o_proj", 6144, H);
        } else {
            lora("linear_attn.in_proj_qkv", H, 10240); lora("linear_attn.in_proj_a", H, 48);
            lora("linear_attn.in_proj_b", H, 48); lora("linear_attn.out_proj", 6144, H);
        }
        lora("mlp.up_proj", H, F); lora("mlp.down_proj", F, H);
    };
    for (unsigned s = 0; s < 16; ++s) {
        const auto p = "core_steps." + std::to_string(s) + ".";
        sites(p + "layer.", 24 + s, true);
        add(v, p + "mixer.norm.weight", {H}); add(v, p + "mixer.gamma", {H}); add(v, p + "mixer.delta_kappa", {H});
        for (const char* g : {"gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"}) add(v, p + "mixer." + g, {P, H});
        add(v, p + "mixer.mix_a", {Rm, H}); add(v, p + "mixer.mix_b", {H, Rm});
    }
    for (unsigned c = 0; c < 12; ++c) sites("coda." + std::to_string(c) + ".", 40 + c, false);
    return v;
}
strix::core::LoopPlan plan(unsigned passes) {
    strix::core::LoopSpec s;
    s.declared = true; s.layers = 64; s.first = 24; s.last = 39; s.passes_native = 1; s.passes_max = 8;
    return s.plan(passes);
}
bool refuses(const std::function<void()>& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}
}  // namespace

int main() {
    using namespace strix::core;
    const auto layout = qwen27_layout();
    check(layout.size() == 682, "layout has 682 tensors");
    const auto m = map_loop_adapter(layout, plan(4), 5120);
    check(m.parameters == 62853632ULL, "62,853,632 parameters");
    check(m.payload_bytes == 4ULL * 62853632ULL, "fp32 payload");
    check(m.entry_rank == 128 && m.mixer_rank == 128 && m.lora_rank == 16, "ranks from data");
    check(m.conditioning_rows == 7 && m.max_passes() == 8, "7 conditioning rows = 8 passes");
    check(m.anchor_layer == 23, "mixer anchor = layer 23");
    check(m.layers.size() == 28, "16 core + 12 coda layers");
    const auto* l27 = m.find(27);
    check(l27 && l27->core && l27->mixer && (l27->lora.count(AdapterSite::attn_q) != 0) &&
              !(l27->lora.count(AdapterSite::gdn_qkv) != 0), "layer 27 = attention core step with mixer");
    const auto* l40 = m.find(40);
    check(l40 && !l40->core && !l40->mixer && l40->lora.at(AdapterSite::gdn_qkv).out == 10240 &&
              !l40->lora.at(AdapterSite::gdn_qkv).pass_delta, "layer 40 = plain GDN coda LoRA");
    check(m.find(51) && m.find(51)->lora.count(AdapterSite::attn_o) != 0 && !m.find(52), "coda ends at 51");
    check(!loop_adapter_semantics_known, "execution stays refused until the formula is reviewed");
    check(map_loop_adapter(layout, plan(8), 5120).max_passes() == 8, "8 passes accepted");

    check(refuses([&] { (void)map_loop_adapter(layout, plan(4), 4096); }), "wrong hidden refused");
    check(refuses([&] { auto v = layout; v.push_back({"lm_head.weight", "F32", {1}, 0, 4}); (void)map_loop_adapter(v, plan(4), 5120); }),
          "unknown tensor refused");
    check(refuses([&] { auto v = layout; v.push_back({"core_steps.16.mixer.gamma", "F32", {5120}, 0, 4}); (void)map_loop_adapter(v, plan(4), 5120); }),
          "core step past range refused");
    check(refuses([&] { auto v = layout; v.push_back({"coda.24.mlp.up_proj.lora_a", "F32", {16, 5120}, 0, 4}); (void)map_loop_adapter(v, plan(4), 5120); }),
          "coda past trunk refused");
    check(refuses([&] { auto v = layout; v.erase(std::remove_if(v.begin(), v.end(), [](const auto& t) { return t.name == "core_steps.5.mixer.mix_b"; }), v.end()); (void)map_loop_adapter(v, plan(4), 5120); }),
          "incomplete mixer refused");
    check(refuses([&] { auto v = layout; v.erase(std::remove_if(v.begin(), v.end(), [](const auto& t) { return t.name == "core_steps.0.layer.mlp.up_proj.rem_delta"; }), v.end()); (void)map_loop_adapter(v, plan(4), 5120); }),
          "missing conditioning refused");
    check(refuses([&] { auto v = layout; for (auto& t : v) if (t.name == "coda.0.mlp.up_proj.lora_a") t.shape = {8, 5120}; (void)map_loop_adapter(v, plan(4), 5120); }),
          "rank mismatch refused");
    check(refuses([&] { auto v = layout; v[0].dtype = "I8"; (void)map_loop_adapter(v, plan(4), 5120); }), "dtype refused");

    // LoRA reference: x = [1,2], A = [[1,0],[0,1],[1,1]] (rank 3), B = [[1,1,1]], scale 2 -> y += 2 * (1+2+3) = 12.
    const float x[] = {1.F, 2.F}, a[] = {1.F, 0.F, 0.F, 1.F, 1.F, 1.F}, b[] = {1.F, 1.F, 1.F};
    float y[] = {0.5F}, scratch[3];
    lora_row_reference(x, a, b, 3, 2.F, y, scratch);
    check(y[0] == 12.5F, "lora_row_reference");

    if (failures == 0) std::puts("strix-loop-adapter-tests PASS");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
