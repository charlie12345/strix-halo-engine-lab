#pragma once
// A rot-lut pack (strix/weight/rot_lut_pack.hpp) against a GGUF model manifest: the switch names, the list of model
// matrices a family offers and the checked plan of a pack. Host side, any backend. A family supplies one function,
// its Classifier: which manifest tensors are sites its launchers dispatch through a bound pack, and how the routed
// banks of a layer group. Everything else (tier admission, entry matching, receipt) is strix/weight/rot_lut_binding.hpp.
//
// Switch (opt-in, default off, every tier but EXACT):
//   --rot-lut-pack PATH     STRIX_ROT_LUT_PACK     the pack to bind (strix-rot-lut-pack-build output)
//   --rot-lut-source PATH   STRIX_ROT_LUT_SOURCE   the checkpoint the pack was coded from, when it is not the model
//                                                  file the engine loads (for example the BF16 release of a Q8_0
//                                                  serving file); the pack must be bound to that file's SHA-256
// A pack of 6-bit entries only may bind under --profile fast and turbo, a pack holding a 4-bit entry under turbo only.
// A pack names model matrices; one that names a tensor the family does not offer is refused whole.
// Home: shared (backend-neutral binding).
#include "strix/model_manifest.hpp"
#include "strix/weight/rot_lut_binding.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::rot_lut_manifest {

inline constexpr std::string_view kPackOption = "--rot-lut-pack", kSourceOption = "--rot-lut-source";
inline constexpr std::string_view kPackEnv = "STRIX_ROT_LUT_PACK", kSourceEnv = "STRIX_ROT_LUT_SOURCE";
// The CLI spellings: `--rot-lut-pack PATH` (value_option) and `--rot-lut-pack=PATH` (inline_option).
[[nodiscard]] constexpr bool value_option(std::string_view a) noexcept { return a == kPackOption || a == kSourceOption; }
[[nodiscard]] constexpr bool inline_option(std::string_view a) noexcept {
    const auto with_value = [a](std::string_view flag) {
        return a.size() > flag.size() + 1U && a.starts_with(flag) && a[flag.size()] == '=';
    };
    return with_value(kPackOption) || with_value(kSourceOption);
}
// What the command line asked for (empty = not given; the environment switch then applies).
struct Request {
    std::string pack, source;
};
// The tier a profile name admits a pack under: "fast", "turbo", anything else is EXACT (no pack).
[[nodiscard]] constexpr weight::rot_lut::Tier tier_of(std::string_view profile) noexcept {
    return profile == "turbo" ? weight::rot_lut::Tier::turbo
         : profile == "fast" ? weight::rot_lut::Tier::fast
                             : weight::rot_lut::Tier::exact;
}

// A family's answer for one manifest tensor: the site that evaluates it, and for a routed bank the group its layer's
// gate / up / down share. nullopt: not a site this family dispatches through a bound pack.
struct SiteOf {
    weight::rot_lut::Site site = weight::rot_lut::Site::dense;
    std::string group;
};
using Classifier = std::optional<SiteOf> (*)(const ManifestTensor&);

// The matrices a family offers, in manifest order. GGUF dimensions are [inputs, outputs] for a matrix and
// [inputs, outputs, experts] for a bank; a tensor whose rank does not fit its site is not offered.
struct Model {
    std::vector<weight::rot_lut::ModelMatrix> matrices;
    std::vector<std::uint32_t> tensor_index;  // manifest index of matrices[i]
};
[[nodiscard]] inline Model model_matrices(const ModelManifest& manifest, Classifier classify) {
    Model out;
    if (!classify) return out;
    for (std::size_t i = 0; i < manifest.tensors.size(); ++i) {
        const auto& t = manifest.tensors[i];
        const auto site = classify(t);
        if (!site) continue;
        const bool bank = weight::rot_lut::routed(site->site);
        if (t.dimensions.size() != (bank ? 3U : 2U)) continue;
        weight::rot_lut::ModelMatrix m;
        m.name = t.name;
        m.site = site->site;
        m.columns = t.dimensions[0];
        m.rows = t.dimensions[1];
        m.experts = bank ? t.dimensions[2] : 1U;
        m.group = site->group;
        out.matrices.push_back(std::move(m));
        out.tensor_index.push_back(static_cast<std::uint32_t>(i));
    }
    return out;
}

// An opened and planned pack: index only, no payload read and nothing on a device.
struct Plan {
    std::shared_ptr<const weight::LowbitPack> pack;
    weight::rot_lut::PackSummary summary;
    weight::rot_lut::BindingPlan binding;
    Model model;
    weight::rot_lut::Tier tier = weight::rot_lut::Tier::exact;
    std::string content_identity;  // 64 hex digits
    std::string receipt;           // weight::rot_lut::receipt_json

    [[nodiscard]] bool active() const noexcept { return static_cast<bool>(pack); }
};
// Opens `pack_path` bound to `checkpoint` (raw SHA-256 of the file the pack was coded from), admits it under `tier`
// and matches every entry to a matrix the family offers. Throws std::invalid_argument naming the pack and the reason.
[[nodiscard]] inline Plan plan(const ModelManifest& manifest, Classifier classify, const std::string& pack_path,
                               const weight::Digest256& checkpoint, weight::rot_lut::Tier tier) {
    Plan out;
    out.tier = tier;
    if (const auto status = weight::rot_lut::open_pack(pack_path, checkpoint, out.pack, out.summary); !status)
        throw std::invalid_argument("rot-lut pack " + pack_path + ": " + status.detail);
    if (const auto refusal = weight::rot_lut::tier_refusal(tier, out.summary); !refusal.empty())
        throw std::invalid_argument(refusal);
    out.model = model_matrices(manifest, classify);
    if (const auto status = weight::rot_lut::plan_binding(*out.pack, out.model.matrices, out.binding); !status)
        throw std::invalid_argument("rot-lut pack " + pack_path + ": " + status.detail);
    out.content_identity = weight::rot_lut::hex(out.pack->identity());
    out.receipt = weight::rot_lut::receipt_json(out.summary, out.pack->identity(), tier, out.binding);
    return out;
}

// When the device copies of a pack are made, relative to the residency of the model they are bound to
// (strix/hip_rot_lut_manifest_binding.hpp states why the order matters). Same copies and bits either way.
enum class UploadOrder : std::uint8_t { before_model, after_model };
[[nodiscard]] constexpr std::string_view upload_order_name(UploadOrder order) noexcept {
    return order == UploadOrder::before_model ? "before_model" : "after_model";
}
// What the decision reads. The memory facts are optional observations (absent: not observed on this host).
struct UploadFacts {
    bool early_requested = true;             // STRIX_ROT_LUT_UPLOAD_EARLY (default on)
    std::uint64_t pack_device_bytes = 0;     // BindingPlan::device_bytes
    std::uint64_t model_backing_bytes = 0;   // what the model residency will register or copy after the pack
    std::optional<std::uint64_t> host_available, device_limit, device_used;
};
struct UploadDecision {
    UploadOrder order = UploadOrder::after_model;
    std::string_view reason;
};
// before_model only when the pack and the model backing that follows it both fit every observed headroom: an early
// upload must never take the memory the model registration needs. Otherwise the pack is made after the model, where
// the owner's own admission check decides (and refuses a pack that does not fit).
[[nodiscard]] constexpr UploadDecision upload_order(const UploadFacts& f) noexcept {
    if (!f.early_requested) return {UploadOrder::after_model, "switch off"};
    if (f.pack_device_bytes == 0U) return {UploadOrder::after_model, "no device bytes"};
    if (f.model_backing_bytes > UINT64_MAX - f.pack_device_bytes) return {UploadOrder::after_model, "size overflow"};
    const std::uint64_t both = f.pack_device_bytes + f.model_backing_bytes;
    if (f.host_available && both > *f.host_available)
        return {UploadOrder::after_model, "pack and model exceed the observed available memory"};
    if (f.device_limit && f.device_used &&
        (*f.device_used > *f.device_limit || both > *f.device_limit - *f.device_used))
        return {UploadOrder::after_model, "pack and model exceed the observed device headroom"};
    return {UploadOrder::before_model, "fits before the model"};
}

// How the pack file is read for the device copies.
struct UploadOptions {
    // Release the page cache of the pack file as its matrices reach the device and when the upload ends
    // (STRIX_ROT_LUT_RELEASE_PAGE_CACHE, default on). Hints only: the copies and their checks are the same.
    bool release_page_cache = true;
};

// What a bound pack holds beside its model, in bytes: the device copies, the pack file they were read from and how
// much of that file's page cache was drop-hinted after the copies, and the stored tensors the copies stand in for.
// Stored tensors are released only where no site reads them; prompt rows read every bound tensor today, so
// stored_released_bytes is 0 and the stored tensors stay registered (strix/hip_rot_lut_manifest_binding.hpp).
struct ResidencyAccount {
    std::uint64_t pack_device_bytes = 0;
    std::uint64_t pack_file_bytes = 0, pack_cache_released_bytes = 0;
    std::uint64_t stored_resident_bytes = 0, stored_released_bytes = 0;

    // Bytes not covered by an accepted drop hint; this is not measured cache residency.
    [[nodiscard]] constexpr std::uint64_t pack_cache_kept_bytes() const noexcept {
        return pack_file_bytes > pack_cache_released_bytes ? pack_file_bytes - pack_cache_released_bytes : 0U;
    }
    // Device-visible bytes of the bound sites while serving: the pack copies and the stored tensors beside them.
    [[nodiscard]] constexpr std::uint64_t device_visible_bytes() const noexcept {
        return pack_device_bytes > UINT64_MAX - stored_resident_bytes ? UINT64_MAX : pack_device_bytes + stored_resident_bytes;
    }
    // Historical host accounting name: bytes covered by accepted drop hints, not measured host savings.
    [[nodiscard]] constexpr std::uint64_t host_saved_bytes() const noexcept {
        return pack_cache_released_bytes < pack_file_bytes ? pack_cache_released_bytes : pack_file_bytes;
    }
    [[nodiscard]] constexpr std::uint64_t device_saved_bytes() const noexcept { return stored_released_bytes; }
};
// The one-line accounting of the startup stream.
[[nodiscard]] inline std::string residency_line(const ResidencyAccount& a) {
    const auto n = [](std::uint64_t v) { return std::to_string(v); };
    return "rot-lut residency: pack device bytes " + n(a.pack_device_bytes) + "; pack file bytes " + n(a.pack_file_bytes) +
           ", page cache drop-hinted " + n(a.host_saved_bytes()) + ", unhinted " + n(a.pack_cache_kept_bytes()) +
           " (residency unmeasured); stored tensors resident " + n(a.stored_resident_bytes) +
           " (prompt rows and unserved sites read them), released " +
           n(a.stored_released_bytes) + "; device-visible " + n(a.device_visible_bytes()) + "; saved device " +
           n(a.device_saved_bytes());
}

}  // namespace strix::rot_lut_manifest
