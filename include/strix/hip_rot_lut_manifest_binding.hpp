#pragma once
// A planned rot-lut pack (strix/rot_lut_manifest_plan.hpp) made resident on the HIP device against the runtime
// binding of a GGUF model: every planned matrix is checked (payload digest, header, row scales), uploaded and
// registered under the device address of the tensor it replaces (strix/hip_rot_lut_binding.hpp). The stored tensors
// stay resident: prompt rows and every site the pack evaluation does not serve read them (ManifestResidency::
// stored_bytes is what stays registered next to the pack for that reason).
// One call for every manifest-based engine; the family supplies only the Classifier of its plan.
//
// Order. The pack is the largest allocation an engine makes beside its model. Made after the model is registered,
// the allocation and the page cache of the pack file are found by reclaiming and compacting memory under the
// registered (userptr) model pages, and an invalidated registration evicts every queue of the process until it is
// revalidated. upload_manifest_pack therefore runs before the model's residency exists (the copies need no model
// address) and bind_manifest_pack registers them once the binding does. load_manifest_pack is both, after the model:
// the order before. rot_lut_manifest::upload_order decides (STRIX_ROT_LUT_UPLOAD_EARLY=0 keeps the order before).
// Same copies, same registry, same bits in either order.
//
// Page cache. Reading the pack fills the page cache with the whole file, a second host copy of what the device then
// holds. With UploadOptions::release_page_cache (the default; STRIX_ROT_LUT_RELEASE_PAGE_CACHE=0 keeps the cache) the
// whole-file identity check warms the cache before upload, then the upload maps, checks, copies and drop-hints one
// matrix at a time, with a whole-file hint at the end. Verification may temporarily cache the full pack; no closing
// hash rereads pages after the upload hints them away. Accepted hints do not establish actual cache residency.
// The stored model tensors are not released: they are the model's registered backing and prompt rows read them.
// Home: shared (HIP backend binding).
#include "strix/hip_rot_lut_binding.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/rot_lut_manifest_plan.hpp"
#include "strix/uma_owner_inventory.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix::hip_rot_lut {

class ManifestResidency {
public:
    std::shared_ptr<const Residency> residency;
    std::string tag, content_identity, plan_receipt;
    std::uint64_t matrices = 0, device_bytes = 0;
    // Bytes of the stored tensors the bound matrices replace at their decode sites; they stay device-resident.
    std::uint64_t stored_bytes = 0;
    rot_lut_manifest::UploadOrder order = rot_lut_manifest::UploadOrder::after_model;
    double seconds = 0.0;
    // The pack file read for the copies, and the bytes covered by accepted page-cache drop hints after them.
    std::uint64_t pack_file_bytes = 0, page_cache_released_bytes = 0;

    // The byte accounting of this binding (rot_lut_manifest::residency_line prints it).
    [[nodiscard]] rot_lut_manifest::ResidencyAccount account() const noexcept {
        return {device_bytes, pack_file_bytes, page_cache_released_bytes, stored_bytes, 0U};
    }
    // The device copies as owner views (category "rot_lut_pack") pinned by `owner`, which must be this object.
    [[nodiscard]] UmaOwnerInventory owner_inventory(std::shared_ptr<const ManifestResidency> owner) const;
    // `  "rot_lut_pack":{...},\n`: the plan receipt plus the resident matrices, their device bytes, the bytes of the
    // stored tensors that stay resident beside them (and of those released: none), the pack file bytes and the bytes
    // covered by page-cache drop hints (the historical released_bytes key), the upload order and the upload time.
    [[nodiscard]] std::string receipt_json() const;
};

// The device copies of a planned pack, not registered yet: nothing dispatches through them.
class ManifestUpload {
public:
    std::shared_ptr<Residency> residency;
    std::vector<std::uint32_t> tensor_index;  // manifest index of the tensor copy i replaces
    std::vector<std::string> names;           // its name, for the refusals of bind_manifest_pack
    std::string tag, content_identity, plan_receipt;
    double seconds = 0.0;
    std::uint64_t pack_file_bytes = 0, page_cache_released_bytes = 0;
};
using rot_lut_manifest::UploadOptions;

// Throws std::invalid_argument when a pack entry fails its checks or the pack changed while it was read,
// std::runtime_error on a HIP failure. The pack file is read here (every planned payload is verified).
[[nodiscard]] std::shared_ptr<ManifestUpload> upload_manifest_pack(const rot_lut_manifest::Plan& plan,
                                                                   UploadOptions options = {});
// Registers the copies under the device addresses `binding` gives their tensors (`order` is recorded in the
// receipt). Throws std::invalid_argument when the binding has no resident tensor for a planned matrix.
[[nodiscard]] std::shared_ptr<const ManifestResidency> bind_manifest_pack(
    std::shared_ptr<ManifestUpload> upload, const ModelRuntimeBinding& binding,
    rot_lut_manifest::UploadOrder order = rot_lut_manifest::UploadOrder::before_model);
// Both, against an existing binding (the tensors are checked before the pack is read).
[[nodiscard]] std::shared_ptr<const ManifestResidency> load_manifest_pack(const rot_lut_manifest::Plan& plan,
                                                                          const ModelRuntimeBinding& binding,
                                                                          UploadOptions options = {});

}  // namespace strix::hip_rot_lut
