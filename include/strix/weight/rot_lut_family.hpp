#pragma once
// Model-family binding of a rot-lut pack (strix/weight/rot_lut_pack.hpp): one opt-in contract for every engine that
// wants rot-lut4-g32-v1 / rot-lut6-g32-v1 matrices for its vocabulary head, its dense projections or its routed expert
// banks. Host side, any model and backend; the device half is strix/hip_rot_lut_family.hpp.
//
//   STRIX_ROT_LUT_PACK   path of a checked pack (strix-lowbit-pack/v3) built by strix-rot-lut-pack-build from the
//                        checkpoint the engine loads. Unset (default): nothing is opened and the engine is the
//                        incumbent path, byte for byte.
//
// What a family supplies (and nothing else): its tensor naming map, as a classifier from a checkpoint tensor name to
// the stage class that tensor feeds (head / dense / moe), and the set of stage classes its forward can evaluate from a
// rot-lut matrix today (`stage_forms`). An expert bank may be packed whole or as BANK#EXPERT entries: the classifier
// sees the bank name.
//
// What the binding does, in this order, and refuses by name (std::invalid_argument, never a downgrade):
//   1. a baseline run keeps the incumbent weights;
//   2. the pack opens through rot_lut::open_pack against the SHA-256 of the checkpoint (a pack coded from other bytes
//      is stale), optionally pinned to a content identity;
//   3. the tier admits the pack's first gate: a pack of 6-bit entries only needs FAST or TURBO, any 4-bit entry needs
//      TURBO. EXACT, the default profile and quality never admit a pack;
//   4. every entry is a tensor the family declares, and binds against its checkpoint source (shape, source digest,
//      payload digest: rot_lut::bind_matrix).
// A bound stage class the family's forward has no rot-lut form for is recorded as a decline (strix-decline/v1,
// origin=backend): the matrices of that class stay on the incumbent weights and the receipt says so. A stage class the
// pack does not cover is not a decline: the pack decides what it replaces.
//
// Identity. A consumer states Binding::summary.tag in its receipts and keys its caches with it; a rot-lut evaluation
// is its own numerical identity, never the incumbent's.
// Home: shared (backend-neutral loading).
#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/rot_lut_pack.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::weight::rot_lut::family {

inline constexpr const char* kPackEnv = "STRIX_ROT_LUT_PACK";

// Stage class of a matrix: which evaluation of the forward it feeds.
enum class Stage : std::uint8_t { head, dense, moe };
inline constexpr std::size_t kStages = 3;
[[nodiscard]] constexpr std::string_view stage_name(Stage stage) noexcept {
    switch (stage) {
        case Stage::head: return "head";
        case Stage::dense: return "dense";
        case Stage::moe: return "moe";
    }
    return "head";
}
[[nodiscard]] constexpr unsigned stage_bit(Stage stage) noexcept { return 1U << static_cast<unsigned>(stage); }

// The shared tensor roles (strix/weight/types.hpp) by stage class; no value for a role rot-lut matrices never carry.
[[nodiscard]] constexpr std::optional<Stage> stage_of(Role role) noexcept {
    switch (role) {
        case Role::head: return Stage::head;
        case Role::attention_q:
        case Role::attention_k:
        case Role::attention_v:
        case Role::attention_o:
        case Role::dense_gate:
        case Role::dense_up:
        case Role::dense_down: return Stage::dense;
        case Role::expert_gate:
        case Role::expert_up:
        case Role::expert_down: return Stage::moe;
        default: return std::nullopt;
    }
}

// BANK of a BANK#EXPERT entry name (weight::packed_expert_name), or the name itself.
[[nodiscard]] constexpr std::string_view bank_of(std::string_view tensor) noexcept {
    const auto mark = tensor.rfind('#');
    if (mark == std::string_view::npos || mark + 1U == tensor.size()) return tensor;
    for (const char c : tensor.substr(mark + 1U))
        if (c < '0' || c > '9') return tensor;
    return tensor.substr(0, mark);
}
// Expert index of a BANK#EXPERT entry name.
[[nodiscard]] constexpr std::optional<std::uint32_t> expert_of(std::string_view tensor) noexcept {
    const auto bank = bank_of(tensor);
    if (bank.size() == tensor.size()) return std::nullopt;
    std::uint64_t value = 0;
    for (const char c : tensor.substr(bank.size() + 1U)) {
        value = value * 10U + static_cast<std::uint64_t>(c - '0');
        if (value > 0xffffffffULL) return std::nullopt;
    }
    return static_cast<std::uint32_t>(value);
}

// The family's tensor naming map: the stage class of a checkpoint tensor (the bank name of an expert entry), or no
// value for a tensor the family does not evaluate as a matrix.
using Classifier = std::function<std::optional<Stage>(std::string_view tensor)>;
// The checkpoint source of a pack entry by name (weight::resolve_pack_matrix over the engine's checkpoint).
using SourceResolver = std::function<Status(std::string_view tensor, PackMatrixSource& out)>;

struct Request {
    std::string_view family;       // receipt name of the engine ("inkling2-mini", "hy4", "ernie")
    std::string pack;              // empty: off
    profile::Name tier = profile::Name::standard;
    bool baseline = false;
    unsigned stage_forms = 0U;     // stage_bit() of every class the engine's forward evaluates from a rot-lut matrix
    Classifier classify{};
    const Digest256* pinned = nullptr;  // optional: the content identity a receipt pinned
};

struct BoundMatrix {
    Stage stage = Stage::head;
    std::optional<std::uint32_t> expert{};  // BANK#EXPERT entries
    std::string bank;                       // classifier key
    PackMatrix matrix;
};

struct Binding {
    std::shared_ptr<const LowbitPack> pack;  // null: off
    PackSummary summary{};
    std::vector<BoundMatrix> matrices;       // every entry of the pack, in pack order
    unsigned stage_forms = 0U;               // the request's
    std::array<std::size_t, kStages> bound{};  // entries per stage class

    [[nodiscard]] bool enabled() const noexcept { return pack != nullptr; }
    // The engine evaluates this stage class from the pack (it has the form and the pack covers the class).
    [[nodiscard]] bool consumes(Stage stage) const noexcept {
        return enabled() && (stage_forms & stage_bit(stage)) != 0U && bound[static_cast<std::size_t>(stage)] != 0U;
    }
    [[nodiscard]] const BoundMatrix* find(std::string_view tensor) const noexcept {
        for (const auto& m : matrices)
            if (m.matrix.tensor == tensor) return &m;
        return nullptr;
    }
    // Expert `expert` of a bank packed as BANK#EXPERT entries.
    [[nodiscard]] const BoundMatrix* find_expert(std::string_view bank, std::uint32_t expert) const noexcept {
        for (const auto& m : matrices)
            if (m.bank == bank && m.expert && *m.expert == expert) return &m;
        return nullptr;
    }
    // One line for the startup stream and --print-effective-config.
    [[nodiscard]] std::string receipt(std::string_view family_name) const {
        std::string out = "strix-rot-lut-pack/v1 family=" + std::string(family_name);
        if (!enabled()) return out + " effective=off";
        out += " effective=bound identity=" + summary.tag + " first_gate=" + std::string(summary.first_gate);
        for (const Stage stage : {Stage::head, Stage::dense, Stage::moe}) {
            out += " " + std::string(stage_name(stage)) + "=" + std::to_string(bound[static_cast<std::size_t>(stage)]);
            if (bound[static_cast<std::size_t>(stage)] != 0U) out += consumes(stage) ? ":consumed" : ":declined";
        }
        return out;
    }
};

// Empty when `tier` admits a pack whose first gate is `first_gate` ("fast" or "turbo"), else the refusal.
[[nodiscard]] inline std::string tier_refusal(std::string_view first_gate, std::string_view tag, profile::Name tier,
    bool baseline) {
    const std::string value = std::string(kPackEnv) + " (" + std::string(tag) + ")";
    if (baseline) return value + " refused: a baseline run keeps the incumbent weights";
    const bool fast = tier == profile::Name::fast, turbo = tier == profile::Name::turbo;
    if (first_gate == "fast" ? (fast || turbo) : turbo) return {};
    return value + " requires a " + (first_gate == "fast" ? "FAST or TURBO" : "TURBO") + " profile";
}

// The binding over an already indexed checkpoint: `checkpoint` is its SHA-256 and `source` resolves an entry's source
// matrix. Throws std::invalid_argument for every refusal of the header comment; declines go to `log`.
[[nodiscard]] inline Binding bind_pack(const Request& request, const Digest256& checkpoint, const SourceResolver& source,
    std::ostream& log) {
    Binding out;
    if (request.pack.empty()) return out;
    const std::string name(request.family);
    if (request.baseline) throw std::invalid_argument(tier_refusal("turbo", request.pack, request.tier, true));
    if (!request.classify) throw std::invalid_argument(name + ": no rot-lut tensor naming map");
    std::shared_ptr<const LowbitPack> pack;
    PackSummary summary;
    if (const auto status = open_pack(request.pack, checkpoint, pack, summary, request.pinned); !status)
        throw std::invalid_argument(std::string(kPackEnv) + "=" + request.pack + ": " + status.detail);
    if (const auto refusal = tier_refusal(summary.first_gate, summary.tag, request.tier, false); !refusal.empty())
        throw std::invalid_argument(refusal);
    out.matrices.reserve(pack->entries().size());
    for (const auto& entry : pack->entries()) {
        BoundMatrix bound;
        bound.bank = std::string(bank_of(entry.tensor));
        bound.expert = expert_of(entry.tensor);
        const auto stage = request.classify(bound.bank);
        if (!stage)
            throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + name +
                                        " declares no matrix stage for tensor " + entry.tensor);
        bound.stage = *stage;
        if (bound.expert && *stage != Stage::moe)
            throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor +
                                        " is an expert entry of a tensor that is not a routed bank");
        PackMatrixSource matrix_source;
        if (const auto status = source(entry.tensor, matrix_source); !status)
            throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor + ": " +
                                        status.detail);
        if (const auto status = bind_matrix(*pack, entry.tensor, matrix_source, bound.matrix); !status)
            throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor + ": " +
                                        status.detail);
        ++out.bound[static_cast<std::size_t>(bound.stage)];
        out.matrices.push_back(std::move(bound));
    }
    out.pack = std::move(pack);
    out.summary = std::move(summary);
    out.stage_forms = request.stage_forms;
    for (const Stage stage : {Stage::head, Stage::dense, Stage::moe}) {
        const auto count = out.bound[static_cast<std::size_t>(stage)];
        if (count == 0U || (request.stage_forms & stage_bit(stage)) != 0U) continue;
        profile::record_decline({std::string(kPackEnv) + ":" + std::string(stage_name(stage)), out.summary.tag, "incumbent",
            profile::DeclineOrigin::backend, {},
            name + " has no rot-lut " + std::string(stage_name(stage)) + " stage form bound (" + std::to_string(count) +
                " pack matrices stay on the incumbent weights)"}, log);
    }
    return out;
}

// The binding for an engine that loads `checkpoint_path` (a safetensors or GGUF file, a checkpoint directory or its
// index: weight::PackCheckpoint). Off without reading anything when the request names no pack. The checkpoint digest
// is a full read of the checkpoint, paid only by a run that sets the switch.
[[nodiscard]] inline Binding bind_pack(const Request& request, const std::string& checkpoint_path, std::ostream& log) {
    if (request.pack.empty()) return {};
    if (request.baseline) throw std::invalid_argument(tier_refusal("turbo", request.pack, request.tier, true));
    PackCheckpoint checkpoint;
    if (const auto status = PackCheckpoint::open(checkpoint_path, checkpoint); !status)
        throw std::invalid_argument(std::string(kPackEnv) + ": index " + checkpoint_path + ": " + status.detail);
    Digest256 digest{};
    if (const auto status = checkpoint.digest(digest); !status)
        throw std::invalid_argument(std::string(kPackEnv) + ": checkpoint digest: " + status.detail);
    return bind_pack(request, digest, [&checkpoint](std::string_view tensor, PackMatrixSource& out) {
        return resolve_pack_matrix(checkpoint, tensor, out);
    }, log);
}

// The switch (read once per process, recorded for --print-effective-config). Empty: off.
[[nodiscard]] inline const std::string& pack_from_environment() {
    static const std::string path = [] {
        const char* value = envcfg::text("STRIX_ROT_LUT_PACK");
        return std::string(value != nullptr ? value : "");
    }();
    return path;
}

}  // namespace strix::weight::rot_lut::family
