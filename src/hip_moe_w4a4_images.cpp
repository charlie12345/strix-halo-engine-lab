// Loader of the integer W4A4 g64 expert images (contract: moe_core/grouped_iu4_g64.hpp; admission:
// strix/moe_w4a4_images.hpp). Setup only: each admitted layer's stored gate / up / down tensors are dequantised on the
// host from the mapped file (strix::ggml_dequant, the format's reference arithmetic), requantised per expert by
// grouped_iu4_g64::build_matrix and uploaded to one device allocation per matrix. The stored tensors stay resident and
// remain the source of every other path.
#include "strix/hip_model_residency.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/hip_check.hpp"
#include "strix/moe_w4a4_images.hpp"
#include "moe_core/grouped_iu4_g64.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strix {
namespace {
namespace i4 = moe_core::grouped_iu4_g64;

struct DeviceMatrix {
    std::shared_ptr<void> owner;
    const std::uint8_t* codes = nullptr;
    const std::uint16_t* scales = nullptr;
};

// One stored tensor ([K, N, experts], rows of K values) -> device image (experts x codes, then experts x scales).
DeviceMatrix build_device_matrix(const std::byte* source, std::uint32_t type, unsigned k, unsigned n, unsigned experts,
                                 i4::Activation activation, lowprec::a4::WeightRule rule) {
    const std::size_t codes = i4::code_bytes(k, n), scales = i4::scale_count(k, n);
    const std::size_t code_region = i4::align256(std::size_t{experts} * codes), bytes = code_region + std::size_t{experts} * scales * 2U;
    const std::size_t row_bytes = ggml_dequant::row_bytes(type, k);
    std::vector<std::uint8_t> host(bytes, 0);
    std::atomic<unsigned> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    const auto work = [&] {
        try {
            for (unsigned e = next.fetch_add(1U); e < experts; e = next.fetch_add(1U)) {
                const std::byte* rows = source + std::size_t{e} * n * row_bytes;
                const auto row = [&](unsigned c, float* out) {
                    ggml_dequant::dequantize_row(type, std::span<const std::byte>(rows + std::size_t{c} * row_bytes, row_bytes),
                                                 std::span<float>(out, k));
                };
                i4::build_matrix(row, k, n, activation, rule, host.data() + std::size_t{e} * codes,
                                 reinterpret_cast<std::uint16_t*>(host.data() + code_region) + std::size_t{e} * scales);
            }
        } catch (...) {
            const std::lock_guard lock(failure_mutex);
            if (!failure) failure = std::current_exception();
            next.store(experts);
        }
    };
    const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1U, 16U);
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    if (failure) std::rethrow_exception(failure);
    void* device = nullptr;
    hip_check(hipMalloc(&device, bytes), "W4A4 expert image allocation");
    std::shared_ptr<void> owner(device, [](void* p) { (void)hipFree(p); });
    hip_check(hipMemcpy(device, host.data(), bytes, hipMemcpyHostToDevice), "W4A4 expert image upload");
    const auto* base = static_cast<const std::uint8_t*>(device);
    return {std::move(owner), base, reinterpret_cast<const std::uint16_t*>(base + code_region)};
}
}  // namespace

void HipModelResidency::prepare_moe_w4a4(const MappedModelFile& mapped, const ModelManifest& manifest,
                                         moe_core::expert_gemm::W4a4Arm arm, bool activation_given,
                                         moe_core::expert_gemm::W4a4Activation requested) {
    if (binding_.moe_w4a4) throw std::logic_error("W4A4 expert images already installed");
    if (binding_.model_content_identity != mapped.content_identity())
        throw std::invalid_argument("W4A4 expert images: model hash differs");
    mapped.validate_unchanged();
    const auto started = std::chrono::steady_clock::now();
    const auto plan = moe_w4a4::plan(manifest, {arm, activation_given, requested});
    const auto activation = plan.recipe.activation;
    auto model = std::make_shared<i4::Model>();
    model->activation = activation;
    model->weight = plan.recipe.weight;
    model->arm = arm;
    const auto* file = reinterpret_cast<const std::byte*>(mapped.base_address());
    for (const auto& layer : plan.layers) {
        const std::uint32_t index[3] = {layer.gate, layer.up, layer.down};
        const RuntimeTensorBinding* runtime[3]{};
        bool resident = true;
        for (unsigned m = 0; m < 3U; ++m) {
            const auto& t = manifest.tensors[index[m]];
            runtime[m] = find_runtime_tensor_binding(binding_, index[m]);
            resident = resident && runtime[m] && runtime[m]->address && runtime[m]->bytes == t.byte_size &&
                       t.absolute_offset <= mapped.bytes() && t.byte_size <= mapped.bytes() - t.absolute_offset;
        }
        if (!resident) continue;  // the launcher finds no image of this layer and keeps its incumbent kernels
        const bool full = layer.mode == i4::LayerMode::full;
        i4::Model::Layer out{runtime[0]->address, runtime[1]->address, runtime[2]->address,
                             {{}, {}, layer.experts, layer.hidden, layer.intermediate, activation, full}};
        for (unsigned m = 0; m < (full ? 3U : 2U); ++m) {
            const auto& t = manifest.tensors[index[m]];
            const unsigned k = m == 2U ? layer.intermediate : layer.hidden, n = m == 2U ? layer.hidden : layer.intermediate;
            auto matrix = build_device_matrix(file + t.absolute_offset, t.ggml_type, k, n, layer.experts, activation,
                                              plan.recipe.weight);
            out.image.codes[m] = matrix.codes;
            out.image.scales[m] = matrix.scales;
            model->owners.push_back(std::move(matrix.owner));
        }
        model->bytes += i4::layer_bytes(layer.hidden, layer.intermediate, layer.experts, layer.mode);
        model->layers.push_back(out);
    }
    mapped.validate_unchanged();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const auto recipe = lowprec::a4::identity(i4::effective(plan.recipe));
    std::fprintf(stderr, "MoE W4A4 expert images: arm %s, %zu layers (%u kept on their incumbent kernels by the a4_policy), "
                         "%.2f GiB, recipe %s (%s)%s, built in %.1f s\n",
                 std::string(i4::word(arm)).c_str(), model->layers.size(), plan.policy_layers,
                 static_cast<double>(model->bytes) / (1024.0 * 1024.0 * 1024.0), recipe.data(),
                 std::string(i4::identity(activation)).c_str(),
                 plan.recipe.group_differs ? "; the policy's activation group is not 64: the body runs g64" : "", seconds);
    binding_.moe_w4a4 = std::move(model);
}
}  // namespace strix
