#pragma once
// A planned rot-lut pack (strix/rot_lut_manifest_plan.hpp) made resident on the HIP device against the runtime
// binding of a GGUF model: every planned matrix is checked (payload digest, header, row scales), uploaded and
// registered under the device address of the tensor it replaces (strix/hip_rot_lut_binding.hpp). The stored tensors
// stay resident: prompt rows and every site the pack evaluation does not serve read them.
// One call for every manifest-based engine; the family supplies only the Classifier of its plan.
// Home: shared (HIP backend binding).
#include "strix/hip_rot_lut_binding.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/rot_lut_manifest_plan.hpp"
#include "strix/uma_owner_inventory.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace strix::hip_rot_lut {

class ManifestResidency {
public:
    std::shared_ptr<const Residency> residency;
    std::string tag, content_identity, plan_receipt;
    std::uint64_t matrices = 0, device_bytes = 0;
    double seconds = 0.0;

    // The device copies as owner views (category "rot_lut_pack") pinned by `owner`, which must be this object.
    [[nodiscard]] UmaOwnerInventory owner_inventory(std::shared_ptr<const ManifestResidency> owner) const;
    // `  "rot_lut_pack":{...},\n`: the plan receipt plus the resident matrices, their device bytes and the upload time.
    [[nodiscard]] std::string receipt_json() const;
};

// Throws std::invalid_argument when the binding has no resident tensor for a planned matrix or a pack entry fails
// its checks, std::runtime_error on a HIP failure. The pack file is read here (every planned payload is verified).
[[nodiscard]] std::shared_ptr<const ManifestResidency> load_manifest_pack(const rot_lut_manifest::Plan& plan,
                                                                          const ModelRuntimeBinding& binding);

}  // namespace strix::hip_rot_lut
