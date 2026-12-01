#pragma once

#include "inkling2_mini_forward_backend.hpp"
#include "core/weight_slice_loader.hpp"
#include "strix/profile/decline.hpp"

#if defined(__HIPCC__)
#include "core/hip_weight_uploader.hpp"
#else
#include "cuda/core/weight_uploader.hpp"
#endif

#include <chrono>
#include <filesystem>
#include <optional>

namespace strix::inkling2 {

// The resident upload of the Mini text weights into `storage` (plan.bytes() long) and the views bound over it: the one
// the decoder runs, shared with the operand-class fixture so that nothing in it is a second copy. On CUDA the staged
// attention tensors are then certified (the declaration the attention linears read) through the shared bounded scan:
// in chunks, no host copy of a whole tensor; no scan scratch leaves the certificate empty (three planes) and the load
// complete. The HIP load path is unchanged.
[[nodiscard]] inline MiniResidentWeights upload_mini_resident_weights(const MiniResidentWeightPlan& plan,
                                                                      std::span<std::uint8_t> storage,
                                                                      [[maybe_unused]] mini_gpu::Stream stream,
                                                                      std::span<const std::uint8_t> cold = {},
                                                                      [[maybe_unused]] bool packed_attention = false) {
#if defined(__HIPCC__)
    core::HipWeightUploader uploader;
#else
    strix::cuda::core::WeightUploader uploader;
#endif
    core::WeightSliceLoader loader(uploader, {});
    auto weights = MiniResidentWeights::bind(plan, storage, {}, cold);
    loader.load_resident(plan.slices(), storage);
#if !defined(__HIPCC__)
    core::Bf16StagedScan scan;
    if (!packed_attention) weights.certify_attention(scan, [&](std::span<const std::uint16_t> staged, std::span<std::uint16_t> host) {
        mini_gpu::copy(host.data(), staged.data(), staged.size_bytes(), mini_gpu::device_to_host, stream);
        mini_gpu::synchronize(stream);
    });
#endif
    return weights;
}
class MiniResidentWeightStorage {
public:
    explicit MiniResidentWeightStorage(const MiniResidentWeightPlan& plan)
        : weight_plan_(plan), weight_storage_(plan.bytes()), narrow_storage_(plan.narrow_bytes()),
          cold_storage_(plan.cold_bytes()) {}

    [[nodiscard]] static MiniResidentWeightPlan read_plan(const std::string& path, weight::RoleStorage storage,
                                                          const MiniLowBitRows& lowbit, bool narrow_experts,
                                                          bool sp3_experts, unsigned cold_layers,
                                                          MiniTensorWeights tensor_formats,
                                                          weight::microscaled::Nvfp4ScaleSearch narrow_policy,
                                                          const std::filesystem::path& affine_dir) {
        if ((tensor_formats.attention() && (storage.attention != weight::kBf16WeightStorage ||
                                            storage.gate != weight::kBf16WeightStorage)) ||
            (tensor_formats.head != lowprec::TensorWeight::bf16 && storage.head != weight::kBf16WeightStorage))
            throw std::invalid_argument("tensor formats require BF16 source storage for the selected roles");
#if !defined(__HIPCC__)
        if (sp3_experts || !affine_dir.empty()) throw std::invalid_argument("Inkling 2 Mini: SP3/affine4 expert decode requires HIP");
#else
        if (!affine_dir.empty() && !lowprec::supports_moe_projection(mini_integer::device_caps(),
                {weight::microscaled::MatrixFormat::affine4, lowprec::MoeProjectionBody::packed_bf16}))
            throw std::invalid_argument("Inkling 2 Mini: affine4 expert decode requires an RDNA WMMA device");
#endif
        MiniTextWeights source;
        const auto status = source.open(path);
        if (!status) throw std::runtime_error(status.detail);
        const auto* pack = lowbit.admitted.get();
        auto plan = MiniResidentWeightPlan::make(source, storage, MiniForwardBackend::resident_row_pitch_rule(),
                                                 narrow_experts, pack, lowbit.decode_only,
                                                 narrow_policy, sp3_experts, cold_layers,
                                                 mini_replaced_tensor_weights(tensor_formats), affine_dir);
        if (pack) {
            std::cerr << "strix-lowbit-pack/v2 calibrated identity " << hex_prefix(pack->identity(), 32U)
                      << " matrices " << plan.prepacked() << '/' << pack->entries().size();
            if (lowbit.decode_only) std::cerr << " image bf16+lowbit decode widths 1,8,16 (prefill bf16)";
            std::cerr << '\n';
        }
        return plan;
    }

private:
    [[nodiscard]] static std::string hex_prefix(const weight::Digest256& digest, std::size_t bytes = 8U) {
        std::string out;
        for (std::size_t i = 0; i < bytes && i < digest.bytes.size(); ++i) {
            out += "0123456789abcdef"[digest.bytes[i] >> 4U];
            out += "0123456789abcdef"[digest.bytes[i] & 15U];
        }
        return out;
    }

public:
    void load_cold_experts([[maybe_unused]] mini_gpu::Stream stream, unsigned layer) {
#if !defined(__HIPCC__)
        const auto& plan = weight_plan_.cold_layer(layer);
        if (!plan || cold_loaded_ == layer) return;
        // All previous visits have finished reading the shared expert arena.
        mini_gpu::synchronize(stream);
        cold_loaded_.reset();
        cuda::core::WeightUploader uploader;
        core::WeightSliceLoader loader(uploader, {});
        loader.load_resident(*plan, cold_storage_.span());
        cold_loaded_ = layer;
#else
        static_cast<void>(layer);
#endif
    }

    [[nodiscard]] MiniResidentWeights upload(mini_gpu::Stream stream, bool controller_one_plane, [[maybe_unused]] const MiniLowBitRows& lowbit,
                                                     bool packed_attention) {
        auto weights = upload_mini_resident_weights(weight_plan_, weight_storage_.span(), stream, cold_storage_.span(), packed_attention);
#if defined(__HIPCC__)
        static_cast<void>(controller_one_plane);
        const bool ladder_candidate = lowbit.timing && std::ranges::any_of(kMiniProfile.ladder, [](const auto& row) {
            return row.lever == weight::kLowBitFoldedScaleLever.name &&
                   row.value == weight::kLowBitFoldedScaleLever.target;
        });
        if (lowbit.arithmetic == core::LowBitArithmetic::f16_folded_scale || ladder_candidate) {
            weights.certify_folded_scale([&](std::span<const std::uint8_t> staged, std::span<std::uint8_t> host) {
                mini_gpu::copy(host.data(), staged.data(), staged.size_bytes(), mini_gpu::device_to_host, stream);
                mini_gpu::synchronize(stream);
            }, [](unsigned layer, unsigned role, std::string_view reason) {
                const auto site = layer == kPhysicalLayers ? "head" : "layer=" + std::to_string(layer) +
                    " projection=" + std::to_string(role);
                profile::record_decline({std::string(weight::kLowBitFoldedScaleLever.name), "f16_folded_scale",
                    "f16_group_scale", profile::DeclineOrigin::load, site, std::string(reason)}, std::cerr);
                std::cerr << "strix-lowbit-folded-scale/v1 " << site << " declined: " << reason << "; f16_group_scale\n";
            });
        }
#else
        // CUDA certifies the staged controller weights rather than re-reading the checkpoint.
        if (controller_one_plane)
            weights.certify_controller([&](std::span<const std::uint16_t> staged, std::span<std::uint16_t> host) {
                mini_gpu::copy(host.data(), staged.data(), staged.size_bytes(), mini_gpu::device_to_host, stream);
                mini_gpu::synchronize(stream);
            });
#endif
        if (weight_plan_.narrow_experts()) upload_narrow_experts(stream, weights);
        if (weight_plan_.sp3_experts()) upload_sp3_experts(stream, weights);
        if (weight_plan_.affine_experts()) upload_affine_experts(stream, weights);
        return weights;
    }

private:
    // Narrow expert image: each MXFP8 slab of the checkpoint is transcoded to NVFP4 on the host (shared
    // weight/formats/microscaled_encode.hpp), copied into narrow_storage_ and bound; the receipt line states the
    // transcode error against the checkpoint values and its cost.
    void upload_narrow_experts(mini_gpu::Stream stream, MiniResidentWeights& weights) {
        namespace ms = weight::microscaled;
        const auto start = std::chrono::steady_clock::now();
        const char* cache = envcfg::text("STRIX_MOE_EXPERTS_NVFP4_CACHE_DIR");
        const std::filesystem::path cache_dir = cache ? cache : "";
        ms::PackError total;
        unsigned slabs = 0;
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            if (!MiniResidentWeightPlan::narrowed(layer)) continue;
            for (const auto projection : {MiniExpertProjection::gate_up, MiniExpertProjection::down}) {
                ms::Nvfp4Slab slab;
                if (const auto status = weight_plan_.stage_narrow_cached(layer, projection, slab, cache_dir);
                    !status)
                    throw std::runtime_error("Inkling 2 Mini: narrow expert transcode: " + status.detail);
                const auto range = weight_plan_.narrow_range(layer, projection);
                auto* codes = narrow_storage_.data() + range.codes;
                auto* scales = narrow_storage_.data() + range.scales;
                mini_gpu::copy(codes, slab.codes.data(), slab.codes.size(), mini_gpu::host_to_device, stream);
                mini_gpu::copy(scales, slab.scales.data(), slab.scales.size(), mini_gpu::host_to_device, stream);
                mini_gpu::synchronize(stream);  // the host bytes end with this scope
                weights.attach_narrow(layer, projection, slab, {codes, slab.codes.size()}, {scales, slab.scales.size()});
                total.sse += slab.error.sse;
                total.energy += slab.error.energy;
                total.max_abs = std::max(total.max_abs, slab.error.max_abs);
                ++slabs;
            }
        }
        const auto ms_elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "strix-experts-nvfp4 slabs " << slabs << " relative_rms " << total.relative() << " max_abs "
                  << total.max_abs << " bytes " << weight_plan_.narrow_bytes() << " pack " << weight_plan_.narrow_pack_identity() << " transcode_ms " << ms_elapsed << '\n';
    }

    void upload_affine_experts(mini_gpu::Stream stream, MiniResidentWeights& weights) {
        namespace ms = weight::microscaled;
        unsigned slabs = 0U;
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            if (!MiniResidentWeightPlan::narrowed(layer)) continue;
            for (const auto projection : {MiniExpertProjection::gate_up, MiniExpertProjection::down}) {
                ms::Affine4Slab slab;
                if (const auto status = weight_plan_.stage_affine(layer, projection, slab); !status)
                    throw std::runtime_error("Inkling 2 Mini: affine4 expert bank: " + status.detail);
                const auto range = weight_plan_.narrow_range(layer, projection);
                auto* codes = narrow_storage_.data() + range.codes;
                auto* aux = narrow_storage_.data() + range.scales;
                mini_gpu::copy(codes, slab.codes.data(), slab.codes.size(), mini_gpu::host_to_device, stream);
                mini_gpu::copy(aux, slab.aux.data(), slab.aux.size(), mini_gpu::host_to_device, stream);
                mini_gpu::synchronize(stream);
                weights.attach_affine(layer, projection, weight_plan_.affine_layout(layer, projection),
                                       {codes, slab.codes.size()}, {aux, slab.aux.size()});
                ++slabs;
            }
        }
        std::cerr << "strix-experts-affine4 slabs " << slabs << " bytes " << weight_plan_.narrow_bytes()
                  << " pack " << ms::kAffine4PackedIdentity << '\n';
    }

    void upload_sp3_experts(mini_gpu::Stream stream, MiniResidentWeights& weights) {
        namespace sp = moe_core::grouped_strixpack;
        const auto start = std::chrono::steady_clock::now();
        unsigned sites = 0U;
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            for (const auto projection : {MiniExpertProjection::gate_up, MiniExpertProjection::down}) {
                const auto& source = weight_plan_.expert_slab(layer, projection);
                const auto slab = sp::repack_sp3_site(source);
                auto resident = narrow_storage_.span().subspan(weight_plan_.narrow_range(layer, projection).codes,
                                                                slab.site.bytes);
                mini_gpu::copy(resident.data(), slab.bytes.data(), slab.bytes.size(), mini_gpu::host_to_device,
                               stream);
                mini_gpu::synchronize(stream);
                weights.attach_sp3(layer, projection, slab.site, slab.bases, resident);
                ++sites;
            }
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "strix-experts-sp3/v1 sites " << sites << " bytes " << weight_plan_.narrow_bytes()
                  << " transcode_ms " << elapsed << '\n';
    }

    const MiniResidentWeightPlan& weight_plan_;
    mini_gpu::Buffer<std::uint8_t> weight_storage_, narrow_storage_, cold_storage_;
    std::optional<unsigned> cold_loaded_;
};

}  // namespace strix::inkling2
