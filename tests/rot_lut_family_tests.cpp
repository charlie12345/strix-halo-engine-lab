// Host suite of the model-family rot-lut binding (strix/weight/rot_lut_family.hpp) and of the three families that bind
// it: Hy4 (src/hy4/hy4_rot_lut.hpp), ERNIE (strix/ernie/rot_lut.hpp) and Inkling 2 Mini
// (src/inkling2/inkling2_mini_multipliers.hpp).
//   contract   default off, the baseline / tier / stale-checkpoint / undeclared-tensor / wrong-source refusals by name,
//              the per-stage declines (strix-decline/v1), the receipt and the stage accounting
//   families   each naming map on its own checkpoint names, and one real pack bound through each family's request
// Packs are coded here from in-memory BF16 matrices with the pack builder's own coding hook.
// Prints one PASS / FAIL line; exit 0 only on PASS.
#include "hy4/hy4_rot_lut.hpp"
#include "inkling2/inkling2_mini_multipliers.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/weight/rot_lut_family.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace fam = strix::weight::rot_lut::family;
using strix::profile::Name;

int g_failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}
template <class Call> std::string refusal_of(Call&& call) {
    try {
        call();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}
bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }
std::size_t declines() { return strix::profile::process_declines().snapshot().size(); }

// A BF16 source matrix held in memory, as the pack tools see a checkpoint tensor.
struct SourceMatrix {
    std::size_t rows = 0, columns = 0;
    std::vector<std::uint8_t> bf16;
    wei::PackMatrixSource source{};
    wei::Digest256 digest{};
    std::vector<float> values;
};

SourceMatrix make_source(std::size_t rows, std::size_t columns, std::uint32_t seed) {
    SourceMatrix m;
    m.rows = rows;
    m.columns = columns;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 0.05F);
    m.bf16.resize(rows * columns * 2U);
    for (std::size_t i = 0; i < rows * columns; ++i) {
        const float v = dist(rng) * (1.0F + static_cast<float>(i % 7U));
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof bits);
        const auto top = static_cast<std::uint16_t>(bits >> 16U);
        m.bf16[2U * i] = static_cast<std::uint8_t>(top & 0xffU);
        m.bf16[2U * i + 1U] = static_cast<std::uint8_t>(top >> 8U);
    }
    m.source.encoding = wei::PackMatrixSource::Encoding::bf16;
    m.source.rows = rows;
    m.source.columns = columns;
    m.source.codes = {wei::memory_source(std::as_bytes(std::span(m.bf16))), {0, m.bf16.size()}};
    const auto status = m.source.decode(m.values, &m.digest);
    if (!status) std::fprintf(stderr, "source: %s\n", status.detail.c_str());
    check(static_cast<bool>(status), "source decode");
    return m;
}

wei::Digest256 checkpoint_identity(std::string_view seed) {
    return wei::digest_bytes(std::as_bytes(std::span(seed.data(), seed.size())));
}

struct Planned {
    std::string name, role;
    const SourceMatrix* source;
    unsigned bits;
};

// A checkpoint held in memory: its identity and its matrices by name.
struct Checkpoint {
    wei::Digest256 digest{};
    std::map<std::string, const SourceMatrix*, std::less<>> matrices;
    [[nodiscard]] fam::SourceResolver resolver() const {
        return [this](std::string_view tensor, wei::PackMatrixSource& out) {
            const auto found = matrices.find(tensor);
            if (found == matrices.end()) return wei::Status{wei::Error::malformed, "no such tensor in the checkpoint"};
            out = found->second->source;
            return wei::Status{wei::Error::ok, {}};
        };
    }
};

// Publishes a checked pack bound to `checkpoint` and registers the matrices in it.
bool write_pack(const std::string& path, Checkpoint& checkpoint, const std::vector<Planned>& items) {
    try {
        std::vector<std::string_view> names;
        for (const auto& item : items) names.push_back(item.name);
        wei::LowbitPackWriter writer(checkpoint.digest, path, names, wei::PackVersion::checked);
        for (const auto& item : items) {
            std::vector<float> w = item.source->values;
            rl::build::Recipe recipe;
            recipe.bits = item.bits;
            recipe.threads = 2U;
            auto coded = rl::build::code_matrix(w, item.source->rows, item.source->columns, {}, recipe);
            rl::build::add_matrix(writer, item.name, item.role, item.source->digest, {}, std::move(coded));
            checkpoint.matrices[item.name] = item.source;
        }
        const auto status = writer.finish();
        if (!status) std::fprintf(stderr, "pack: %s\n", status.detail.c_str());
        return static_cast<bool>(status);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "pack: %s\n", error.what());
        return false;
    }
}

fam::Request request_of(std::string_view family, std::string pack, Name tier, unsigned forms, fam::Classifier classify) {
    fam::Request request;
    request.family = family;
    request.pack = std::move(pack);
    request.tier = tier;
    request.stage_forms = forms;
    request.classify = std::move(classify);
    return request;
}

// ---- names and stage classes ------------------------------------------------------------------------------------------
void test_names() {
    check(fam::bank_of("blk.3.ffn_gate_exps.weight#17") == "blk.3.ffn_gate_exps.weight" &&
              fam::expert_of("blk.3.ffn_gate_exps.weight#17") == 17U && fam::bank_of("output.weight") == "output.weight" &&
              !fam::expert_of("output.weight") && fam::bank_of("a#b") == "a#b" && !fam::expert_of("a#") &&
              fam::bank_of("a#") == "a#",
        "BANK#EXPERT entry names");
    using wei::Role;
    check(fam::stage_of(Role::head) == fam::Stage::head && fam::stage_of(Role::attention_o) == fam::Stage::dense &&
              fam::stage_of(Role::dense_up) == fam::Stage::dense && fam::stage_of(Role::expert_down) == fam::Stage::moe &&
              !fam::stage_of(Role::norm) && !fam::stage_of(Role::embedding) && !fam::stage_of(Role::router),
        "shared tensor roles by stage class");
    check(fam::tier_refusal("fast", "t", Name::fast, false).empty() && fam::tier_refusal("fast", "t", Name::turbo, false).empty() &&
              fam::tier_refusal("turbo", "t", Name::turbo, false).empty() &&
              contains(fam::tier_refusal("fast", "t", Name::standard, false), "FAST or TURBO") &&
              contains(fam::tier_refusal("fast", "t", Name::quality, false), "FAST or TURBO") &&
              contains(fam::tier_refusal("turbo", "t", Name::fast, false), "requires a TURBO") &&
              contains(fam::tier_refusal("fast", "t", Name::turbo, true), "baseline"),
        "the tier admits the pack's first gate");
    check(fam::pack_from_environment().empty(), "STRIX_ROT_LUT_PACK is unset by default");
}

void test_family_maps() {
    using fam::Stage;
    // Hy4 (GGUF names).
    namespace hy4 = strix::hy4;
    check(hy4::rot_lut_stage("output.weight") == Stage::head && hy4::rot_lut_stage("blk.12.attn_output.weight") == Stage::dense &&
              hy4::rot_lut_stage("blk.0.ffn_down.weight") == Stage::dense &&
              hy4::rot_lut_stage("blk.7.ffn_up_shexp.weight") == Stage::dense &&
              hy4::rot_lut_stage("blk.7.ffn_routed_down.weight") == Stage::dense &&
              hy4::rot_lut_stage("blk.41.ffn_gate_exps.weight") == Stage::moe &&
              hy4::rot_lut_stage("blk.41.ffn_down_exps.weight") == Stage::moe,
        "Hy4 naming map");
    check(!hy4::rot_lut_stage("output_norm.weight") && !hy4::rot_lut_stage("blk.3.ffn_gate_inp.weight") &&
              !hy4::rot_lut_stage("blk.x.ffn_up.weight") && !hy4::rot_lut_stage("blk..ffn_up.weight") &&
              !hy4::rot_lut_stage("per_layer_token_embd.weight") && !hy4::rot_lut_stage("blk.3.attn_q_a.weight"),
        "Hy4: norms, the router, the embedding and undeclared projections have no stage");
    check(hy4::kRotLutStageForms == fam::stage_bit(Stage::head),
        "Hy4 binds the head stage form only (dense and routed classes stay declined)");
    {
        const auto request = hy4::rot_lut_request(strix::profile::Name::fast, "pack");
        check(request.stage_forms == fam::stage_bit(Stage::head) && request.family == hy4::kRotLutFamily &&
                  (request.stage_forms & fam::stage_bit(Stage::dense)) == 0U &&
                  (request.stage_forms & fam::stage_bit(Stage::moe)) == 0U,
            "Hy4 request carries the head form");
        fam::Binding binding;
        check(hy4::rot_lut_route(nullptr).empty() && hy4::rot_lut_route(&binding).empty(),
            "Hy4: no pack adds nothing to an execution identity");
    }

    // Inkling 2 Mini (safetensors names).
    namespace ink = strix::inkling2;
    check(ink::mini_rot_lut_stage("model.llm.unembed.weight") == Stage::head &&
              ink::mini_rot_lut_stage("model.llm.layers.5.attn.wq_du.weight") == Stage::dense &&
              ink::mini_rot_lut_stage("model.llm.layers.5.attn.wo_ud.weight") == Stage::dense &&
              ink::mini_rot_lut_stage("model.llm.layers.19.mlp.experts.w13_weight") == Stage::moe &&
              ink::mini_rot_lut_stage("model.llm.layers.19.mlp.experts.w2_weight") == Stage::moe,
        "Inkling2 naming map");
    check(!ink::mini_rot_lut_stage("unembed.weight") && !ink::mini_rot_lut_stage("model.llm.embed.weight") &&
              !ink::mini_rot_lut_stage("model.llm.layers.5.mlp.gate.weight") &&
              !ink::mini_rot_lut_stage("model.llm.layers.5.mlp.experts.w2_weight_scale") &&
              !ink::mini_rot_lut_stage("model.llm.layers.a.attn.wq_du.weight") && !ink::mini_rot_lut_stage("model.llm.norm.weight"),
        "Inkling2: the embedding, the router, scale planes and norms have no stage");
    check(ink::kMiniRotLutStageForms == 0U, "Inkling2 declares no rot-lut stage form yet");

    // ERNIE (the checkpoint schema classifies every tensor).
    namespace ernie = strix::ernie;
    const auto schema = ernie::checkpoint_schema_inventory();
    std::size_t head = 0, dense = 0, moe = 0, none = 0;
    bool matrices_only = true;
    for (const auto& [name, tensor] : schema.tensors) {
        const auto stage = ernie::rot_lut_stage(schema, name);
        if (!stage) {
            ++none;
            continue;
        }
        matrices_only = matrices_only && tensor.shape.size() == 2U && !tensor.drafter && tensor.wire_dtype != "F32" &&
                        tensor.wire_dtype != "F8_E8M0";
        if (*stage == Stage::head) {
            ++head;
            matrices_only = matrices_only && tensor.module == ernie::Module::lm_head;
        } else if (*stage == Stage::dense) {
            ++dense;
        } else {
            ++moe;
            matrices_only = matrices_only && tensor.module == ernie::Module::routed_expert;
        }
    }
    check(head == 1U && dense != 0U && moe != 0U && none != 0U && matrices_only,
        "ERNIE naming map: one head, dense and routed matrices only, no scale plane");
    check(moe % (3U * ernie::kExpertCount) == 0U, "ERNIE: three projections per routed expert");
    check(!ernie::rot_lut_stage(schema, "no.such.tensor"), "ERNIE: an unknown name has no stage");
    check(ernie::kRotLutStageForms == 0U, "ERNIE declares no rot-lut stage form yet");
}

// ---- the contract -------------------------------------------------------------------------------------------------------
void test_contract(const std::string& dir) {
    const auto head = make_source(24U, 256U, 21U), dense = make_source(16U, 512U, 22U), expert0 = make_source(8U, 256U, 23U),
               expert1 = make_source(8U, 256U, 24U), other = make_source(16U, 512U, 25U);
    Checkpoint checkpoint;
    checkpoint.digest = checkpoint_identity("family-contract");
    const auto classify = [](std::string_view tensor) -> std::optional<fam::Stage> {
        if (tensor == "output.weight") return fam::Stage::head;
        if (tensor == "blk.0.ffn_up.weight") return fam::Stage::dense;
        if (tensor == "blk.0.ffn_gate_exps.weight") return fam::Stage::moe;
        return std::nullopt;
    };
    const auto lut6 = dir + "/lut6.pack", mixed = dir + "/mixed.pack", stray = dir + "/stray.pack", misfiled = dir + "/misfiled.pack";
    check(write_pack(lut6, checkpoint, {{"output.weight", "head", &head, 6U}, {"blk.0.ffn_up.weight", "dense", &dense, 6U},
              {"blk.0.ffn_gate_exps.weight#0", "moe", &expert0, 6U}, {"blk.0.ffn_gate_exps.weight#1", "moe", &expert1, 6U}}),
        "write the 6-bit pack");
    check(write_pack(mixed, checkpoint, {{"output.weight", "head", &head, 6U}, {"blk.0.ffn_up.weight", "dense", &dense, 4U}}),
        "write the mixed pack");
    std::ostringstream log;

    // Off: nothing is opened, nothing is recorded.
    {
        const auto before = declines();
        const auto off = fam::bind_pack(request_of("test-family", {}, Name::turbo, 0U, classify), checkpoint.digest,
            checkpoint.resolver(), log);
        check(!off.enabled() && off.matrices.empty() && !off.consumes(fam::Stage::head) && log.str().empty() &&
                  declines() == before && off.receipt("test-family") == "strix-rot-lut-pack/v1 family=test-family effective=off",
            "no pack: off, nothing read, nothing recorded");
        check(!fam::bind_pack(request_of("test-family", {}, Name::turbo, 0U, classify), "/no/such/checkpoint", log).enabled(),
            "no pack: the checkpoint is not even opened");
    }
    // Tier and baseline refusals.
    {
        const auto exact = refusal_of([&] {
            static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::standard, 0U, classify), checkpoint.digest,
                checkpoint.resolver(), log));
        });
        check(contains(exact, "STRIX_ROT_LUT_PACK") && contains(exact, "rot-lut6-g32-v1@") && contains(exact, "FAST or TURBO"),
            "EXACT refuses a pack with its identity");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::quality, 0U, classify), checkpoint.digest,
                      checkpoint.resolver(), log));
              }), "FAST or TURBO"),
            "quality refuses a pack");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", mixed, Name::fast, 0U, classify), checkpoint.digest,
                      checkpoint.resolver(), log));
              }), "requires a TURBO"),
            "a pack with a 4-bit entry needs TURBO");
        auto baseline = request_of("test-family", lut6, Name::turbo, 0U, classify);
        baseline.baseline = true;
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(baseline, checkpoint.digest, checkpoint.resolver(), log));
              }), "baseline"),
            "a baseline run refuses a pack");
        check(log.str().empty(), "a refusal records no decline");
    }
    // Stale checkpoint, pinned identity, missing naming map.
    {
        check(!refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, classify),
                      checkpoint_identity("another checkpoint"), checkpoint.resolver(), log));
              }).empty(),
            "a pack coded from another checkpoint is refused");
        check(!refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", dir + "/absent.pack", Name::fast, 0U, classify),
                      checkpoint.digest, checkpoint.resolver(), log));
              }).empty(),
            "a missing pack is refused");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, {}), checkpoint.digest,
                      checkpoint.resolver(), log));
              }), "naming map"),
            "a family without a naming map is refused");
        auto pinned = request_of("test-family", lut6, Name::fast, 0U, classify);
        const auto wrong = checkpoint_identity("not this pack");
        pinned.pinned = &wrong;
        check(!refusal_of([&] { static_cast<void>(fam::bind_pack(pinned, checkpoint.digest, checkpoint.resolver(), log)); }).empty(),
            "a pinned identity refuses another pack");
    }
    // Bound, no stage form: every stage class is declined by name and nothing is consumed.
    {
        const auto before = declines();
        std::ostringstream out;
        const auto bound = fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, classify), checkpoint.digest,
            checkpoint.resolver(), out);
        check(bound.enabled() && bound.matrices.size() == 4U && bound.bound[0] == 1U && bound.bound[1] == 1U && bound.bound[2] == 2U &&
                  bound.summary.identity == rl::kLut6Identity && bound.summary.first_gate == "fast",
            "a FAST run binds every entry of a 6-bit pack");
        check(!bound.consumes(fam::Stage::head) && !bound.consumes(fam::Stage::dense) && !bound.consumes(fam::Stage::moe),
            "without a stage form nothing is consumed");
        check(declines() == before + 3U && contains(out.str(), "strix-decline/v1 lever=STRIX_ROT_LUT_PACK:head") &&
                  contains(out.str(), "lever=STRIX_ROT_LUT_PACK:dense") && contains(out.str(), "lever=STRIX_ROT_LUT_PACK:moe") &&
                  contains(out.str(), "origin=backend") && contains(out.str(), "test-family has no rot-lut moe stage form bound (2 pack"),
            "each bound stage class without a form is declined in the strix-decline/v1 form");
        const auto receipt = bound.receipt("test-family");
        check(contains(receipt, "effective=bound identity=rot-lut6-g32-v1@") && contains(receipt, "head=1:declined") &&
                  contains(receipt, "moe=2:declined"),
            "the receipt names the identity and each stage class");
        // The matrices are the pack's, verified against their sources.
        const auto* h = bound.find("output.weight");
        const auto* e1 = bound.find_expert("blk.0.ffn_gate_exps.weight", 1U);
        check(h != nullptr && h->stage == fam::Stage::head && h->matrix.rows == 24U && h->matrix.columns == 256U && h->matrix.bits == 6U &&
                  h->matrix.source.bytes == head.digest.bytes && !h->expert,
            "the head matrix binds against its checkpoint source");
        check(e1 != nullptr && e1->stage == fam::Stage::moe && e1->expert == 1U && e1->bank == "blk.0.ffn_gate_exps.weight" &&
                  e1->matrix.source.bytes == expert1.digest.bytes && bound.find_expert("blk.0.ffn_gate_exps.weight", 2U) == nullptr &&
                  bound.find("no.such") == nullptr,
            "expert entries bind by bank and index");
    }
    // Stage forms: a declared class is consumed, the others still decline.
    {
        const auto before = declines();
        std::ostringstream out;
        const auto bound = fam::bind_pack(request_of("forms-family", lut6, Name::turbo, fam::stage_bit(fam::Stage::head), classify),
            checkpoint.digest, checkpoint.resolver(), out);
        check(bound.consumes(fam::Stage::head) && !bound.consumes(fam::Stage::dense) && declines() == before + 2U &&
                  !contains(out.str(), "STRIX_ROT_LUT_PACK:head") && contains(bound.receipt("forms-family"), "head=1:consumed"),
            "a family with a head form consumes the head and declines the rest");
        const auto all = fam::bind_pack(request_of("all-forms", mixed, Name::turbo,
                fam::stage_bit(fam::Stage::head) | fam::stage_bit(fam::Stage::dense) | fam::stage_bit(fam::Stage::moe), classify),
            checkpoint.digest, checkpoint.resolver(), out);
        check(all.consumes(fam::Stage::head) && all.consumes(fam::Stage::dense) && !all.consumes(fam::Stage::moe) &&
                  all.summary.identity == rl::kMixedIdentity && contains(all.receipt("all-forms"), "moe=0"),
            "TURBO binds a mixed pack; a class the pack does not cover is not consumed and not declined");
    }
    // An entry the family does not declare, an expert entry of a dense tensor, a source that is not the entry's.
    {
        Checkpoint with_stray = checkpoint;
        check(write_pack(stray, with_stray, {{"output.weight", "head", &head, 6U}, {"blk.0.attn_q_a.weight", "dense", &other, 6U}}),
            "write a pack with an undeclared tensor");
        const auto undeclared = refusal_of([&] {
            static_cast<void>(fam::bind_pack(request_of("test-family", stray, Name::fast, 0U, classify), with_stray.digest,
                with_stray.resolver(), log));
        });
        check(contains(undeclared, "declares no matrix stage for tensor blk.0.attn_q_a.weight"), "an undeclared tensor is refused by name");
        Checkpoint with_misfiled = checkpoint;
        check(write_pack(misfiled, with_misfiled, {{"blk.0.ffn_up.weight#3", "dense", &expert0, 6U}}), "write a misfiled expert entry");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", misfiled, Name::fast, 0U, classify),
                      with_misfiled.digest, with_misfiled.resolver(), log));
              }), "not a routed bank"),
            "an expert entry of a tensor that is not a bank is refused");
        Checkpoint swapped = checkpoint;
        swapped.matrices["blk.0.ffn_up.weight"] = &other;  // same shape, other bytes
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, classify), swapped.digest,
                      swapped.resolver(), log));
              }), "blk.0.ffn_up.weight"),
            "an entry whose checkpoint source differs is refused by name");
        Checkpoint missing = checkpoint;
        missing.matrices.erase("output.weight");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, classify), missing.digest,
                      missing.resolver(), log));
              }), "output.weight"),
            "an entry the checkpoint does not hold is refused by name");
    }
}

// ---- one real pack through each family's request ------------------------------------------------------------------------
void test_families(const std::string& dir) {
    const auto head = make_source(24U, 256U, 31U), dense = make_source(16U, 512U, 32U), bank = make_source(8U, 256U, 33U);

    // Hy4.
    {
        Checkpoint checkpoint;
        checkpoint.digest = checkpoint_identity("hy4");
        const auto path = dir + "/hy4.pack";
        check(write_pack(path, checkpoint, {{"output.weight", "head", &head, 6U}, {"blk.4.ffn_down.weight", "dense", &dense, 6U},
                  {"blk.4.ffn_up_exps.weight#9", "moe", &bank, 6U}}),
            "write the Hy4 pack");
        std::ostringstream out;
        const auto bound = fam::bind_pack(strix::hy4::rot_lut_request(Name::fast, path), checkpoint.digest, checkpoint.resolver(), out);
        check(bound.enabled() && bound.bound[0] == 1U && bound.bound[1] == 1U && bound.bound[2] == 1U &&
                  bound.find_expert("blk.4.ffn_up_exps.weight", 9U) != nullptr,
            "Hy4 binds head, dense and expert entries");
        check(bound.consumes(fam::Stage::head) && !bound.consumes(fam::Stage::dense) && !bound.consumes(fam::Stage::moe) &&
                  !contains(out.str(), "hy4-flash has no rot-lut head") && contains(out.str(), "hy4-flash has no rot-lut dense") &&
                  contains(out.str(), "hy4-flash has no rot-lut moe"),
            "Hy4 consumes the head class and declines the dense and routed classes by name");
        check(contains(bound.receipt(strix::hy4::kRotLutFamily), "head=1:consumed") &&
                  contains(bound.receipt(strix::hy4::kRotLutFamily), "dense=1:declined") &&
                  contains(bound.receipt(strix::hy4::kRotLutFamily), "moe=1:declined"),
            "Hy4 receipt states the consumed and the declined classes");
        check(strix::hy4::rot_lut_route(&bound) == "|rot-lut-head=" + bound.summary.tag,
            "Hy4: a consumed head pack is part of the execution identity");
        {
            // A pack without the head class: nothing is consumed and no identity moves.
            const auto dense_path = dir + "/hy4-dense.pack";
            check(write_pack(dense_path, checkpoint, {{"blk.4.ffn_down.weight", "dense", &dense, 6U}}), "write the Hy4 dense pack");
            std::ostringstream quiet;
            const auto dense_only = fam::bind_pack(strix::hy4::rot_lut_request(Name::fast, dense_path), checkpoint.digest,
                checkpoint.resolver(), quiet);
            check(dense_only.enabled() && !dense_only.consumes(fam::Stage::head) && strix::hy4::rot_lut_route(&dense_only).empty(),
                "Hy4: a pack without the head consumes nothing");
        }
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(strix::hy4::rot_lut_request(Name::standard, path), checkpoint.digest,
                      checkpoint.resolver(), out));
              }), "FAST or TURBO"),
            "Hy4: EXACT refuses the pack");
        // The launch hook: off without the switch; a split pack is refused by name.
        const std::vector<std::filesystem::path> one{"model.gguf"}, two{"a.gguf", "b.gguf"};
        check(!strix::hy4::bind_rot_lut_pack(one, Name::fast, out).enabled(), "Hy4 launch hook: off by default");
        check(strix::hy4::forward_rot_lut_pack(one, Name::fast, out) == nullptr,
            "Hy4 forward hook: no binding object without the switch (the incumbent forward)");
        check(contains(refusal_of([&] { static_cast<void>(strix::hy4::bind_rot_lut_pack(two, Name::fast, out, path)); }), "2 GGUF parts"),
            "Hy4 launch hook: a split checkpoint is refused by name");
    }
    // ERNIE: real schema names.
    {
        namespace ernie = strix::ernie;
        const auto schema = ernie::checkpoint_schema_inventory();
        std::string head_name, dense_name, expert_name;
        for (const auto& [name, tensor] : schema.tensors) {
            const auto stage = ernie::rot_lut_stage(schema, name);
            if (!stage) continue;
            if (*stage == fam::Stage::head && head_name.empty()) head_name = name;
            if (*stage == fam::Stage::dense && dense_name.empty()) dense_name = name;
            if (*stage == fam::Stage::moe && expert_name.empty()) expert_name = name;
        }
        Checkpoint checkpoint;
        checkpoint.digest = checkpoint_identity("ernie");
        const auto path = dir + "/ernie.pack";
        const std::vector<Planned> ernie_items{
            {head_name, "head", &head, 6U},
            {dense_name, "dense", &dense, 6U},
            {expert_name, "moe", &bank, 6U},
        };
        check(!head_name.empty() && !dense_name.empty() && !expert_name.empty() &&
                  write_pack(path, checkpoint, ernie_items),
            "write the ERNIE pack");
        std::ostringstream out;
        const auto bound = fam::bind_pack(ernie::rot_lut_request(Name::turbo, path), checkpoint.digest, checkpoint.resolver(), out);
        check(bound.enabled() && bound.bound[0] == 1U && bound.bound[1] == 1U && bound.bound[2] == 1U &&
                  bound.find(expert_name) != nullptr && !bound.find(expert_name)->expert && contains(out.str(), "ernie has no rot-lut"),
            "ERNIE binds head, dense and per-expert tensors and declines its stages by name");
        check(!ernie::bind_rot_lut_pack("/no/such/checkpoint", Name::fast, out).enabled(), "ERNIE launch hook: off by default");
    }
    // Inkling 2 Mini.
    {
        namespace ink = strix::inkling2;
        Checkpoint checkpoint;
        checkpoint.digest = checkpoint_identity("inkling2");
        const auto path = dir + "/inkling2.pack";
        check(write_pack(path, checkpoint, {{"model.llm.unembed.weight", "head", &head, 6U},
                  {"model.llm.layers.2.attn.wo_ud.weight", "dense", &dense, 6U},
                  {"model.llm.layers.2.mlp.experts.w2_weight#5", "moe", &bank, 6U}}),
            "write the Inkling2 pack");
        std::ostringstream out;
        const auto bound = fam::bind_pack(ink::mini_rot_lut_request(Name::fast, path), checkpoint.digest, checkpoint.resolver(), out);
        check(bound.enabled() && bound.bound[0] == 1U && bound.bound[1] == 1U && bound.bound[2] == 1U &&
                  bound.find_expert("model.llm.layers.2.mlp.experts.w2_weight", 5U) != nullptr &&
                  contains(out.str(), "inkling2-mini has no rot-lut"),
            "Inkling2 binds head, dense and expert entries and declines its stages by name");
        check(contains(bound.receipt(ink::kMiniMultiplierFamily), "family=inkling2-mini effective=bound"), "Inkling2 receipt");
        check(!ink::mini_bind_rot_lut_pack("/no/such/checkpoint", Name::fast, out).enabled(), "Inkling2 launch hook: off by default");
    }
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("strix-rot-lut-family-tests-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    try {
        test_names();
        test_family_maps();
        test_contract(dir.string());
        test_families(dir.string());
    } catch (const std::exception& error) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: exception: %s\n", error.what());
    }
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::printf("%s rot_lut_family_tests failures=%d\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
