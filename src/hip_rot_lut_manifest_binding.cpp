#include "strix/hip_rot_lut_manifest_binding.hpp"

#include <chrono>
#include <span>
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
           ",\"resident_bytes\":" + std::to_string(device_bytes) + ",\"stored_resident_bytes\":" +
           std::to_string(stored_bytes) + ",\"stored_released_bytes\":0,\"pack_file_bytes\":" +
           std::to_string(pack_file_bytes) + ",\"page_cache_released_bytes\":" +
           std::to_string(page_cache_released_bytes) + ",\"page_cache_release_kind\":\"drop_hint\",\"upload_order\":\"" +
           std::string(rot_lut_manifest::upload_order_name(order)) +
           "\",\"upload_seconds\":" + std::to_string(seconds) + "},\n";
}

namespace {

// The runtime tensor each planned matrix replaces, in plan order.
std::vector<const RuntimeTensorBinding*> planned_tensors(std::span<const std::uint32_t> tensor_index,
                                                         std::span<const std::string> names,
                                                         const ModelRuntimeBinding& binding) {
    std::vector<const RuntimeTensorBinding*> out;
    out.reserve(tensor_index.size());
    for (std::size_t i = 0; i < tensor_index.size(); ++i) {
        const auto* runtime = find_runtime_tensor_binding(binding, tensor_index[i]);
        if (!runtime || !runtime->address)
            throw std::invalid_argument("rot-lut pack: " + names[i] + " has no resident tensor in this model binding");
        out.push_back(runtime);
    }
    return out;
}

std::shared_ptr<ManifestUpload> describe(const rot_lut_manifest::Plan& plan) {
    if (!plan.active()) throw std::invalid_argument("rot-lut pack: no planned pack to load");
    auto upload = std::make_shared<ManifestUpload>();
    upload->tensor_index.reserve(plan.binding.matrices.size());
    upload->names.reserve(plan.binding.matrices.size());
    for (const auto& bound : plan.binding.matrices) {
        upload->tensor_index.push_back(plan.model.tensor_index.at(bound.model_index));
        upload->names.push_back(plan.model.matrices.at(bound.model_index).name);
    }
    upload->tag = plan.summary.tag;
    upload->content_identity = plan.content_identity;
    upload->plan_receipt = plan.receipt;
    return upload;
}

void upload_into(ManifestUpload& upload, const rot_lut_manifest::Plan& plan, UploadOptions options) {
    const auto begin = std::chrono::steady_clock::now();
    const auto& matrices = plan.binding.matrices;
    // Verify the whole-file digest before uploading, without dropping the pages it warms. Per-entry digests do not
    // cover the header and alignment gaps. Releasing matrices before a closing whole-file scan forces a cold reread.
    // This pass may cache the full pack; the upload below hints each matrix away as its device copy grows.
    if (const auto status = plan.pack->verify_identity(false); !status)
        throw std::invalid_argument("rot-lut pack changed before upload: " + status.detail);
    const auto target = [&](std::size_t i) {
        const auto& bound = matrices[i];
        BindTarget out;
        out.site = bound.site;
        out.experts.resize(bound.entries.size());
        for (std::size_t e = 0; e < bound.entries.size(); ++e)
            if (const auto status = weight::rot_lut::bind_matrix(*plan.pack, bound.entries[e], out.experts[e]); !status)
                throw std::invalid_argument("rot-lut pack: " + bound.entries[e] + ": " + status.detail);
        return out;
    };
    const auto done = [&](std::size_t i) {
        if (!options.release_page_cache) return;
        for (const auto& entry : matrices[i].entries) (void)plan.pack->release_tensor(entry);
    };
    upload.residency = Residency::upload(matrices.size(), target, done, plan.summary.tag);
    upload.pack_file_bytes = plan.pack->file_bytes();
    // The header, the alignment gaps and whatever an earlier scan of the file left (profile resolution, admission).
    if (options.release_page_cache) upload.page_cache_released_bytes = plan.pack->release_file();
    upload.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

}  // namespace

std::shared_ptr<ManifestUpload> upload_manifest_pack(const rot_lut_manifest::Plan& plan, UploadOptions options) {
    auto upload = describe(plan);
    upload_into(*upload, plan, options);
    return upload;
}

std::shared_ptr<const ManifestResidency> bind_manifest_pack(std::shared_ptr<ManifestUpload> upload,
                                                            const ModelRuntimeBinding& binding,
                                                            rot_lut_manifest::UploadOrder order) {
    if (!upload || !upload->residency) throw std::invalid_argument("rot-lut pack: no uploaded pack to bind");
    const auto begin = std::chrono::steady_clock::now();
    const auto tensors = planned_tensors(upload->tensor_index, upload->names, binding);
    std::vector<const void*> originals;
    originals.reserve(tensors.size());
    auto owner = std::make_shared<ManifestResidency>();
    for (const auto* runtime : tensors) {
        originals.push_back(reinterpret_cast<const void*>(runtime->address));
        owner->stored_bytes += runtime->bytes;
    }
    upload->residency->bind(originals);
    owner->residency = std::move(upload->residency);
    owner->tag = upload->tag;
    owner->content_identity = upload->content_identity;
    owner->plan_receipt = upload->plan_receipt;
    owner->matrices = originals.size();
    owner->device_bytes = owner->residency->device_bytes();
    owner->pack_file_bytes = upload->pack_file_bytes;
    owner->page_cache_released_bytes = upload->page_cache_released_bytes;
    owner->order = order;
    owner->seconds = upload->seconds + std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    return owner;
}

std::shared_ptr<const ManifestResidency> load_manifest_pack(const rot_lut_manifest::Plan& plan,
                                                            const ModelRuntimeBinding& binding, UploadOptions options) {
    auto upload = describe(plan);
    (void)planned_tensors(upload->tensor_index, upload->names, binding);  // refuse before the pack is read
    upload_into(*upload, plan, options);
    return bind_manifest_pack(std::move(upload), binding, rot_lut_manifest::UploadOrder::after_model);
}

}  // namespace strix::hip_rot_lut
