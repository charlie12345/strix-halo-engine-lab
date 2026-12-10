#include "strix/hip_rot_lut_manifest_binding.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::hip_rot_lut {

UmaOwnerInventory ManifestResidency::owner_inventory(std::shared_ptr<const ManifestResidency> owner) const {
    if (owner.get() != this) throw std::invalid_argument("rot-lut pack inventory requires its actual owner");
    std::vector<UmaOwnerView> views;
    if (residency)
        for (const auto& copy : residency->copies()) {
            UmaOwnerView view;
            view.view_identity = next_uma_owner_view_identity();
            view.backing = {0x524f544c55545047ULL, next_uma_owner_view_identity(), 1U};
            view.category = "rot_lut_pack";
            view.allocation_bytes = view.view_bytes = copy.bytes;
            view.allocation_pin = owner;
            view.address_space = UmaAddressSpace::device;
            view.address = reinterpret_cast<std::uintptr_t>(copy.device);
            views.push_back(std::move(view));
        }
    return build_uma_owner_inventory(views);
}

std::string ManifestResidency::receipt_json() const {
    return "  \"rot_lut_pack\":{\"plan\":" + plan_receipt + ",\"resident_matrices\":" + std::to_string(matrices) +
           ",\"resident_bytes\":" + std::to_string(device_bytes) + ",\"upload_seconds\":" + std::to_string(seconds) + "},\n";
}

std::shared_ptr<const ManifestResidency> load_manifest_pack(const rot_lut_manifest::Plan& plan,
                                                            const ModelRuntimeBinding& binding) {
    if (!plan.active()) throw std::invalid_argument("rot-lut pack: no planned pack to load");
    const auto begin = std::chrono::steady_clock::now();
    std::vector<BindTarget> targets;
    targets.reserve(plan.binding.matrices.size());
    for (const auto& bound : plan.binding.matrices) {
        const auto& name = plan.model.matrices.at(bound.model_index).name;
        const auto* runtime = find_runtime_tensor_binding(binding, plan.model.tensor_index.at(bound.model_index));
        if (!runtime || !runtime->address)
            throw std::invalid_argument("rot-lut pack: " + name + " has no resident tensor in this model binding");
        BindTarget target;
        target.original = reinterpret_cast<const void*>(runtime->address);
        target.site = bound.site;
        target.experts.resize(bound.entries.size());
        for (std::size_t e = 0; e < bound.entries.size(); ++e)
            if (const auto status = weight::rot_lut::bind_matrix(*plan.pack, bound.entries[e], target.experts[e]); !status)
                throw std::invalid_argument("rot-lut pack: " + bound.entries[e] + ": " + status.detail);
        targets.push_back(std::move(target));
    }
    auto owner = std::make_shared<ManifestResidency>();
    owner->residency = Residency::load(targets, plan.summary.tag);
    // The file read above is the file whose identity the plan quoted.
    if (const auto status = plan.pack->verify_identity(); !status)
        throw std::invalid_argument("rot-lut pack changed during upload: " + status.detail);
    owner->tag = plan.summary.tag;
    owner->content_identity = plan.content_identity;
    owner->plan_receipt = plan.receipt;
    owner->matrices = targets.size();
    owner->device_bytes = owner->residency->device_bytes();
    owner->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    return owner;
}

}  // namespace strix::hip_rot_lut
