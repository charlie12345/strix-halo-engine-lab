// The weight packs the Qwen3.8-Flash-Next family declares to the shared admission (strix/weight_pack.hpp).
// Declaration only: the routes are the shared CUDA cores (A8 dense/MoE kernels, load-time transcode, native-type
// MoE through the shared decoders of strix/cuda_qwen_quant.cuh). Order matters: the first pack admitting a file wins.
//   qwen38-ud-q4kxl-a8-v1      the product file: routed Q4_K/Q5_K gate/up, Q5_1/Q8_0 down, dense Q8_0/F32 -> exact A8.
//   qwen38-gsq-rco-iq3s-v1     ISTA-DASLab GSQ-RCO IQ3_S (and its IQ3_XXS / IQ2_XS siblings: same type ladders):
//                              routed IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS gate/up, IQ4_NL/Q2_0 down; dense K-/IQ-quants/BF16.
//                              FAST route: dense -> Q8_0 at load (quantize_row_q8_0 rule on the exactly decoded
//                              values), routed experts native (FP32 dots on the exact host-oracle decode).
//   qwen38-gguf-native-v1      any other mix the shared decoders read (e.g. a production/GSQ composite): same FAST
//                              route, labelled so it is never mistaken for a qualified pack.
#pragma once

#include "strix/gguf_reader.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/weight_pack.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace strix::qwen_packs {

inline constexpr std::string_view gsq_a8_contract="gsq-iq3s-a8-dot4-cuda-v1";
// Tensor-core GSQ experts with exact operands (BF16 rows, integer codes, FP32 group scales; src/cuda/core/native_mma.hpp).
// FAST until its gate passes; explicit selection only, never a default.
inline constexpr std::string_view gsq_bf16_contract="gsq-iq-bf16mma-cuda-v1";
// TURBO integer tensor-core GSQ experts (shared A8 int8 activations x integer codes, exact int32 group dots, one FP32 FMA per
// group; src/cuda/core/turbo_i8.hpp). TURBO class: selected by the TURBO profile or explicitly, never by EXACT/FAST.
inline constexpr std::string_view gsq_i8_turbo_contract="gsq-iq-i8mma-turbo-cuda-v1";
enum class ExpertArithmetic : std::uint8_t { incumbent, gsq_a8_dot4, gsq_bf16_mma, gsq_i8_turbo };
inline constexpr std::string_view expert_arithmetic_name(ExpertArithmetic arithmetic) {
    return arithmetic==ExpertArithmetic::incumbent?"incumbent":
           arithmetic==ExpertArithmetic::gsq_a8_dot4?gsq_a8_contract:
           arithmetic==ExpertArithmetic::gsq_bf16_mma?gsq_bf16_contract:gsq_i8_turbo_contract;
}

namespace t {
inline constexpr std::uint32_t f32 = 0, f16 = 1, q5_1 = 7, q8_0 = 8, q4_k = 12, q5_k = 13, q6_k = 14, iq3_xxs = 18,
                               iq4_nl = 20, iq3_s = 21, iq2_s = 22, iq4_xs = 23, bf16 = 30, q2_0 = 42;
}
inline constexpr std::array<std::uint32_t, 2> a8_gate{t::q4_k, t::q5_k}, a8_down{t::q5_1, t::q8_0},
    a8_dense{t::q8_0, t::f32}, ple{t::iq4_nl}, indexer{t::bf16, t::f32}, gsq_down{t::iq4_nl, t::q2_0};
inline constexpr std::array<std::uint32_t, 4> gsq_gate{t::iq2_s, t::iq3_xxs, t::iq3_s, t::iq4_xs};
// every type the load-time transcode and the native MoE decode (strix/cuda_qwen_quant.cuh geometry table)
inline constexpr std::array<std::uint32_t, 14> decodable{t::f32, t::f16, t::q5_1, t::q8_0, t::q4_k, t::q5_k, t::q6_k,
                                                         t::iq3_xxs, t::iq4_nl, t::iq3_s, t::iq2_s, t::iq4_xs, t::bf16,
                                                         t::q2_0};

inline constexpr std::array<weight_pack::Rule, 5> product_rules{{
    {"routed gate/up", "_gate_exps", a8_gate}, {"routed gate/up", "_up_exps", a8_gate},
    {"routed down", "_down_exps", a8_down}, {"PLE table", "per_layer_token_embd", ple},
    {"indexer", ".indexer.", indexer}}};
inline constexpr std::array<weight_pack::Rule, 6> product_all{{
    product_rules[0], product_rules[1], product_rules[2], product_rules[3], product_rules[4],
    {"dense", "", a8_dense}}};
inline constexpr std::array<weight_pack::Rule, 5> gsq_all{{
    {"routed gate/up", "_gate_exps", gsq_gate}, {"routed gate/up", "_up_exps", gsq_gate},
    {"routed down", "_down_exps", gsq_down}, {"PLE table", "per_layer_token_embd", ple},
    {"dense (transcoded)", "", decodable}}};
inline constexpr std::array<weight_pack::Rule, 1> native_all{{{"any (decoded)", "", decodable}}};
inline constexpr std::array<std::uint32_t,5> gsq_a8_gate{t::iq2_s,t::iq3_xxs,t::iq3_s,t::iq4_xs,t::q2_0};
inline constexpr std::array<weight_pack::Rule,5> gsq_a8_rules{{
    {"routed gate/up","_gate_exps",gsq_a8_gate},{"routed gate/up","_up_exps",gsq_a8_gate},
    {"routed down","_down_exps",gsq_down},{"PLE table","per_layer_token_embd",ple},
    {"dense (transcoded)","",decodable}}};
// Explicit-only: never insert this candidate ahead of a historical first-match
// declaration. Selecting a new arithmetic contract must not change old packs.
inline constexpr weight_pack::Decl gsq_a8_pack{
    "qwen38-gsq-rco-iq3s-a8-v1","fast:gsq-iq3s-a8-dot4-cuda-v1",
    "legacy dense images; routed GSQ signed-group A8 dp4a/IMMA, ordered four-chain products (unqualified FAST)",gsq_a8_rules};
// Same storage rules as the A8 candidate; only the expert arithmetic differs (BF16 MMA, no activation quantization).
inline constexpr weight_pack::Decl gsq_bf16_pack{
    "qwen38-gsq-rco-iq3s-bf16mma-v1","fast:gsq-iq-bf16mma-cuda-v1",
    "legacy dense images; routed GSQ integer codes x BF16 rows on BF16 MMA, FP32 group scales (unqualified FAST)",gsq_a8_rules};
// Same storage rules again; the expert arithmetic is the TURBO integer tensor-core contract (unqualified TURBO).
inline constexpr weight_pack::Decl gsq_i8_turbo_pack{
    "qwen38-gsq-rco-iq3s-i8turbo-v1","turbo:gsq-iq-i8mma-turbo-cuda-v1",
    "legacy dense images; routed GSQ integer codes x A8 int8 rows on int8 IMMA, one FP32 FMA per group (unqualified TURBO)",gsq_a8_rules};

// Qwen4-35B-A3B as published by Unsloth (UD-Q4_K_XL, imatrix), read as is: fused-row tensors are split at load
// (strix/qwen_fused_rows.hpp), every tensor keeps its published type, the HIP generic families run it (EXACT on those
// bits). Explicit-only: never part of `family` (first match), so no existing file changes pack or label.
inline constexpr std::array<std::uint32_t, 2> ud_routed_gate{t::q4_k, t::q5_k}, ud_routed_down{t::q5_k, t::q6_k};
inline constexpr std::array<std::uint32_t, 1> ud_embedding{t::iq4_nl}, ud_head{t::q6_k};
inline constexpr std::array<std::uint32_t, 5> ud_dense{t::q8_0, t::q5_k, t::f32, t::f16, t::bf16};
inline constexpr std::array<weight_pack::Rule, 9> qwen4_ud_rules{{
    {"routed gate/up", "_gate_exps", ud_routed_gate}, {"routed gate/up", "_up_exps", ud_routed_gate},
    {"routed down", "_down_exps", ud_routed_down}, {"PLE table", "per_layer_token_embd", ple},
    {"embedding", "token_embd", ud_embedding}, {"indexer", ".indexer.", indexer},
    {"dense", "attn_output", ud_dense}, {"lm head", "output.weight", ud_head},
    {"dense", "", ud_dense}}};
inline constexpr weight_pack::Decl qwen4_ud_pack{
    "qwen4-ud-q4kxl-v1", "exact",
    "published UD-Q4_K_XL types kept; fused rows split at load; HIP generic families (embedding/head/experts native)",
    qwen4_ud_rules};
// Admission of the split tensor list (after strix::qwen_fused::read_model_header) against the UD declaration only.
inline weight_pack::Admission admit_qwen4_ud(const gguf::FileInfo& info) {
    std::vector<weight_pack::Tensor> v;
    v.reserve(info.tensors.size());
    for (const auto& tensor : info.tensors) v.push_back({tensor.name, tensor.ggml_type, tensor.dimensions});
    static constexpr std::array<weight_pack::TypePair, 1> paired{{{"_gate_exps", "_up_exps"}}};
    return weight_pack::admit(std::span<const weight_pack::Decl>(&qwen4_ud_pack, 1), v, paired);
}

// Qwen4-35B-A3B UD+5 (tools/qwen4/convert.py --take-from): our Q8_0 dense / embedding / head, the published UD routed
// experts byte for byte, a Q5_1 PLE table (39.86 GB). The Qwen4 TURBO-class 4-bit pack (USER 12-05): the HIP generic
// families run it bit-exact on its bits; the quality class of the bits against the BF16 release is TURBO, unqualified:
// gate v2 fails 1 of 52 windows (code8-a-o3 free-running KL 0.199 > 0.12, a near tie at rows 50-51; replay passes).
// Explicit-only like UD (never in `family`), so no existing file changes pack or label.
inline constexpr std::array<std::uint32_t, 1> udplus_ple{t::q5_1}, udplus_q8{t::q8_0};
inline constexpr std::array<std::uint32_t, 3> udplus_dense{t::q8_0, t::f32, t::bf16};
inline constexpr std::array<weight_pack::Rule, 9> qwen4_udplus_rules{{
    {"routed gate/up", "_gate_exps", ud_routed_gate}, {"routed gate/up", "_up_exps", ud_routed_gate},
    {"routed down", "_down_exps", ud_routed_down}, {"PLE table", "per_layer_token_embd", udplus_ple},
    {"embedding", "token_embd", udplus_q8}, {"indexer", ".indexer.", indexer},
    {"dense", "attn_output", udplus_dense}, {"lm head", "output.weight", udplus_q8},
    {"dense", "", udplus_dense}}};
inline constexpr std::string_view qwen4_udplus_pack_id = "qwen4-udplus-q5ple-v1";
inline constexpr weight_pack::Decl qwen4_udplus_pack{
    qwen4_udplus_pack_id, "turbo:qwen4-udplus-native-v1",
    "Q8_0 dense/embedding/head + UD routed experts + Q5_1 PLE; HIP generic families (unqualified TURBO: 1/52 gate windows)",
    qwen4_udplus_rules};
// Qwen4-35B-A3B G5 (tools/qwen4/convert.py --reuse UD+5 --expert-raise gate_up:q5_k@0-23): UD+5 with every routed
// gate/up tensor at Q5_K (UD keeps Q4_K in blocks 0-23), 41.47 GB. The Qwen4 TURBO pack (USER 12-06): gate v2 TURBO
// passes 52/52 (code8-a-o3 free-running KL 0.0906); FAST fails like UD+5 (flip ratio 2.05). Same kernels and
// arithmetic as UD+5. Its rules are UD+5's with gate/up narrowed to Q5_K, so it is declared first: a UD+5 file (Q4_K
// gate/up) never matches it, and G5 never falls through to the UD+5 label.
inline constexpr std::array<std::uint32_t, 1> g5_routed_gate{t::q5_k};
inline constexpr std::array<weight_pack::Rule, 9> qwen4_g5_rules{{
    {"routed gate/up", "_gate_exps", g5_routed_gate}, {"routed gate/up", "_up_exps", g5_routed_gate},
    {"routed down", "_down_exps", ud_routed_down}, {"PLE table", "per_layer_token_embd", udplus_ple},
    {"embedding", "token_embd", udplus_q8}, {"indexer", ".indexer.", indexer},
    {"dense", "attn_output", udplus_dense}, {"lm head", "output.weight", udplus_q8},
    {"dense", "", udplus_dense}}};
inline constexpr std::string_view qwen4_g5_pack_id = "qwen4-udplus-g5-q5ple-v1";
inline constexpr weight_pack::Decl qwen4_g5_pack{
    qwen4_g5_pack_id, "turbo:qwen4-udplus-native-v1",
    "UD+5 with routed gate/up Q5_K in every block; HIP generic families (TURBO: gate v2 52/52)", qwen4_g5_rules};
// The Qwen4 TURBO pack: models/qwen4-35b-a3b.toml [presets.turbo.hip] model_pack names it.
inline constexpr std::string_view qwen4_turbo_pack_id = qwen4_g5_pack_id;

// Explicit target file emitted by tools/qwen4/convert.py --pack mixpack. Its on-disk tag selects these
// rules before legacy detection, and the MTP sidecar uses the existing Q8_0 contract.
inline constexpr auto qwen4_mixpack_key = "strix.qwen4.weight_pack";
inline constexpr std::string_view qwen4_mixpack_id = "qwen4-turbo-mixpack-v1";
inline constexpr std::array<std::uint32_t, 1> mix_q4{t::q4_k}, mix_q6{t::q6_k}, mix_bf16{t::bf16}, mix_f32{t::f32};
inline constexpr std::array<weight_pack::Rule, 23> qwen4_mixpack_rules{{
    {"routed gate/up", "_gate_exps.weight", mix_q4}, {"routed gate/up", "_up_exps.weight", mix_q4},
    {"routed down", "_down_exps.weight", mix_q4}, {"PLE table", "per_layer_token_embd.weight", udplus_ple},
    {"PLE key", ".ple_key.weight", mix_bf16}, {"PLE value", ".ple_value.weight", mix_bf16},
    {"normalization", "_norm.weight", mix_f32}, {"normalization", ".ple_norm_", mix_f32},
    {"indexer matrices", ".indexer.", mix_bf16},
    {"router", ".ffn_gate_inp", mix_f32}, {"convolution", "_conv1d.weight", mix_f32},
    {"recurrence projection", ".ssm_alpha.weight", udplus_q8},
    {"recurrence gains", ".ssm_a", mix_f32}, {"recurrence gains", ".ssm_dt.bias", mix_f32},
    {"mixing", "_hc_down.weight", mix_q6}, {"mixing", "_hc_up.weight", mix_q6},
    {"mixing", ".hc_attn_", mix_q6}, {"mixing", ".hc_ffn_", mix_q6},
    {"attention", ".attn_q.weight", mix_q6}, {"attention", ".attn_k.weight", mix_q6},
    {"attention", ".attn_v.weight", mix_q6}, {"attention", ".attn_output.weight", mix_q6},
    {"other matrices", "", udplus_q8}}};
inline constexpr weight_pack::Decl qwen4_mixpack{
    qwen4_mixpack_id, "turbo:qwen4-mixpack-native-v1",
    "Q4_K routed experts, Q6_K mixing/attention, Q8_0 dense and drafter, Q5_1 PLE; HIP (gate v2 pending)",
    qwen4_mixpack_rules};

inline bool declares_qwen4_mixpack(const gguf::FileInfo& info) {
    return info.find_metadata(qwen4_mixpack_key) != nullptr;
}

// The untagged Qwen4 4-bit packs (UD keeps an IQ4_NL embedding and a Q6_K head, UD+5 and G5 Q8_0 for both; G5 is the
// narrower of the last two and comes first).
inline constexpr std::array<weight_pack::Decl, 3> qwen4_explicit{{qwen4_ud_pack, qwen4_g5_pack, qwen4_udplus_pack}};
inline weight_pack::Admission admit_qwen4_pack(const gguf::FileInfo& info) {
    std::vector<weight_pack::Tensor> v;
    v.reserve(info.tensors.size());
    for (const auto& tensor : info.tensors) v.push_back({tensor.name, tensor.ggml_type, tensor.dimensions});
    static constexpr std::array<weight_pack::TypePair, 1> paired{{{"_gate_exps", "_up_exps"}}};
    const auto* marker = info.find_metadata(qwen4_mixpack_key);
    auto admission = marker
        ? weight_pack::admit(std::span<const weight_pack::Decl>(&qwen4_mixpack, 1), v, paired)
        : weight_pack::admit(qwen4_explicit, v, paired);
    if (marker && marker->string_value != qwen4_mixpack_id) {
        admission.pack = nullptr;
        admission.reason = "unknown strix.qwen4.weight_pack value";
    }
    if (marker && admission.pack) {
        namespace dims = model_data::qwen4_35b_a3b::dims;
        const auto* arch = info.find_metadata("general.architecture");
        const auto* width = info.find_metadata("qwen4exp.embedding_length");
        const auto* blocks = info.find_metadata("qwen4exp.block_count");
        const auto* nextn = info.find_metadata("qwen4exp.nextn_predict_layers");
        if (!arch || arch->string_value != "qwen4exp" ||
            !width || width->unsigned_value != static_cast<std::uint64_t>(dims::hidden) ||
            !blocks || blocks->unsigned_value != static_cast<std::uint64_t>(dims::layers) ||
            !nextn || nextn->unsigned_value != 0U) {
            admission.pack = nullptr;
            admission.reason = "mixpack requires the Qwen4-35B-A3B target header";
        }
    }
    // The rules check the types of the tensors present; a Qwen4 4-bit pack must also carry its defining tensors, so an
    // all-Q8_0 file of another model (no routed experts, no PLE table) is never labelled with it.
    static constexpr std::array<std::string_view, 6> required{
        "_gate_exps", "_up_exps", "_down_exps", "per_layer_token_embd.weight", "token_embd.weight", "output.weight"};
    for (const auto need : required) {
        if (admission.pack == nullptr) break;
        bool found = false;
        for (const auto& tensor : v)  // '_..._exps' by substring; the whole-model tensors by exact name
            found |= need.front() == '_' ? tensor.name.find(need) != std::string_view::npos : tensor.name == need;
        if (!found) {
            admission.reason = std::string(admission.pack->id) + " requires a tensor matching " + std::string(need);
            admission.pack = nullptr;
        }
    }
    if (marker && admission.pack) {
        static constexpr std::array<std::string_view, 3> projections{
            ".attn_output.weight", "output_hc_down.weight", "output_hc_up.weight"};
        for (const auto name : projections) {
            if (std::none_of(v.begin(), v.end(), [name](const auto& tensor) { return tensor.name.ends_with(name); })) {
                admission.pack = nullptr;
                admission.reason = std::string(qwen4_mixpack_id) + " requires a tensor ending with " + std::string(name);
                break;
            }
        }
    }
    return admission;
}
// A TURBO-class pack (arithmetic "turbo:...") carries lossy bits: a run on it is labelled TURBO whatever the profile.
inline constexpr bool turbo_class(const weight_pack::Decl& decl) { return decl.arithmetic.starts_with("turbo:"); }

inline constexpr std::array<weight_pack::Decl, 3> family{{
    {"qwen38-ud-q4kxl-a8-v1", "exact", "A8 dense + A8 MoE kernels (cuda-qwen-a8-*)", product_all},
    {"qwen38-gsq-rco-iq3s-v1", "fast:gsq-iq-q8transcode-v1",
     "dense/HC/PLE-proj/embd/head -> Q8_0 at load, small vectors/router -> F32; routed experts native IQ (FP32 dots)",
     gsq_all},
    {"qwen38-gguf-native-v1", "fast:gguf-native-q8transcode-v1",
     "as qwen38-gsq-rco-iq3s-v1 for any mix of decodable types (unqualified composite)", native_all}}};

inline weight_pack::Admission admit(std::span<const weight_pack::Tensor> tensors,std::string_view requested_arithmetic={}) {
    static constexpr std::array<weight_pack::TypePair, 1> paired{{{"_gate_exps", "_up_exps"}}};
    if(requested_arithmetic==gsq_a8_contract || requested_arithmetic==gsq_bf16_contract || requested_arithmetic==gsq_i8_turbo_contract) {
        const auto* decl=requested_arithmetic==gsq_a8_contract?&gsq_a8_pack:
                         requested_arithmetic==gsq_bf16_contract?&gsq_bf16_pack:&gsq_i8_turbo_pack;
        auto admission=weight_pack::admit(std::span<const weight_pack::Decl>(decl,1),tensors,paired);
        if(admission.pack) {
            bool gate=false,down=false;
            for(const auto& tensor:tensors) { gate|=tensor.name.find("_gate_exps")!=std::string_view::npos; down|=tensor.name.find("_down_exps")!=std::string_view::npos; }
            if(!gate || !down) { admission.pack=nullptr; admission.reason=std::string(requested_arithmetic)+" requires routed gate/up and down tensors"; }
        }
        return admission;
    }
    if(!requested_arithmetic.empty() && requested_arithmetic!="incumbent") {
        auto admission=weight_pack::admit({},tensors,paired);
        admission.reason="unsupported explicit Qwen expert arithmetic: "+std::string(requested_arithmetic);
        return admission;
    }
    return weight_pack::admit(family, tensors, paired);
}
// CUDA's driver and --print-effective-config share the merged tensor inventory and admission.
inline weight_pack::Admission admit_file(const gguf::FileInfo& info,std::string_view requested_arithmetic={}) {
    std::vector<weight_pack::Tensor> v;
    v.reserve(info.tensors.size());
    for (const auto& t : info.tensors) v.push_back({t.name, t.ggml_type, t.dimensions});
    if (declares_qwen4_mixpack(info)) {
        auto admission = weight_pack::admit({}, v);
        admission.reason = "Qwen4 mixpack admission is currently HIP-only";
        return admission;
    }
    return admit(v,requested_arithmetic);
}
// Header-only read of every split part of `path` (no tensor data): the admission of a model path.
inline weight_pack::Admission admit_model(const std::string& path,std::string_view requested_arithmetic={}) {
    gguf::FileInfo all;
    for (const auto& p : weight_pack::gguf_parts(path)) {
        auto part = gguf::read_file(p);
        if (declares_qwen4_mixpack(part)) return admit_file(part, requested_arithmetic);
        for (auto& t : part.tensors) all.tensors.push_back(std::move(t));
    }
    return admit_file(all,requested_arithmetic);
}
using weight_pack::hex64;

}  // namespace strix::qwen_packs
