#include "strix/hip_lowbit_iu4_copies.hpp"

#include "core/iu4r.hpp"

#include "strix/model_content_hash.hpp"
#include "core/iu4_onfly.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>

namespace strix::lowbit_iu4 {

std::unique_ptr<ConvertedPack> open_converted_pack(const std::string& pack, const std::string& model_path) {
    if (model_path.empty()) throw std::invalid_argument("converted low-bit weights need the model file path");
    auto out = std::make_unique<ConvertedPack>();
    const auto sha = sha256_file_content(model_path, FileHashPolicy::cached);
    weight::Digest256 checkpoint{};
    checkpoint.bytes = sha.bytes;
    if (const auto s = weight::LowbitPack::open(pack, checkpoint, out->pack); !s)
        throw std::invalid_argument("converted low-bit pack " + pack + ": " + s.detail);
    if (const auto s = weight::PackCheckpoint::open(model_path, out->checkpoint); !s)
        throw std::invalid_argument("converted low-bit pack: model index " + model_path + ": " + s.detail);
    return out;
}

q6p::iu4::Layout copy_layout(const ConvertedPack& converted, const std::string& name, q6p::iu4::Layout requested) {
    const auto* entry = converted.pack.entry(name);
    if (!entry || !entry->coding.coder.starts_with(core::iu4r::kCoderPrefix)) return requested;
    if (requested != q6p::iu4::Layout::tiled && requested != q6p::iu4::Layout::tiled_h256)
        throw std::invalid_argument("converted low-bit pack: " + name + " is coded in the rotated basis (" +
                                    std::string(core::iu4r::kIdentity) + "); its consumer here does not rotate its input");
    return q6p::iu4::Layout::tiled_h256;
}

bool converted_copy(const ConvertedPack& converted, const std::string& name, std::uint32_t n, std::uint32_t k,
                    std::vector<std::uint8_t>& copy, q6p::iu4::Layout layout) {
    const auto* entry = converted.pack.entry(name);
    if (!entry) return false;
    if (copy_layout(converted, name, layout) != layout)
        throw std::invalid_argument("converted low-bit pack: " + name + " is coded in the rotated basis; load it as tiled_h256");
    if (layout == q6p::iu4::Layout::tiled_h256 && !core::iu4r::admits(k))
        throw std::invalid_argument("converted low-bit pack: " + name + ": a rotated copy needs K % 256 == 0");
    const auto* raw = converted.checkpoint.find(name);
    weight::PackMatrixSource source;
    if (!raw || !weight::PackMatrixSource::bind(converted.checkpoint, *raw, source) || source.rows != n || source.columns != k)
        throw std::invalid_argument("converted low-bit pack: " + name + " has no matching Q8_0 source in the model");
    std::optional<weight::Slice> slice;
    if (const auto s = converted.pack.find(name, weight::kQ4G64WeightStorage, source, slice); !s || !slice)
        throw std::invalid_argument("converted low-bit pack: " + name + ": " + (s ? std::string("not strix.q4_g64") : s.detail));
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(slice->range.bytes));
    if (q4.size() != std::size_t{n} * (k / 128U) * 68U)
        throw std::invalid_argument("converted low-bit pack: " + name + ": payload is not N x K/128 q4_g64 superblocks");
    if (const auto s = weight::read_slice(*slice, std::as_writable_bytes(std::span(q4))); !s)
        throw std::invalid_argument("converted low-bit pack: " + name + ": " + s.detail);
    if (layout == q6p::iu4::Layout::q4_g64) copy = std::move(q4);
    else {
        copy.resize(core::onfly::copy_bytes(n, k));
        core::onfly::q4_g64_to_copy(q4.data(), n, k, copy.data());
    }
    return true;
}

void tap_input(const void* original, const void* input, std::uint32_t width, bool bf16, void* raw_stream) {
    if (!q6p::iu4::tap_active()) return;
    const auto id = q6p::iu4::tap_id(original);
    if (id == q6p::iu4::kNoTap) return;
    const auto stream = reinterpret_cast<hipStream_t>(raw_stream);
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone)
        throw std::runtime_error("IU4 calibration tap needs eager execution");
    const auto read = [&](auto& row) {
        if (hipMemcpyAsync(row.data(), input, row.size() * sizeof(row.front()), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            throw std::runtime_error("IU4 calibration tap: input row copy failed");
    };
    std::vector<float> fp32(width);
    if (bf16) {
        std::vector<std::uint16_t> bits(width);
        read(bits);
        for (std::size_t j = 0; j < bits.size(); ++j) fp32[j] = core::onfly::bf16_bits_to_f32(bits[j]);
    } else read(fp32);
    q6p::iu4::tap_append(std::span(&id, 1U), width, fp32.data(), 1U);
}

namespace {
void retire_device_copy(void* device, int allocation_device) noexcept {
    // Snapshots retain the backing through submission. Final retirement fences all
    // streams before release, including launches racing owner destruction/replacement.
    int previous_device = 0;
    if (hipGetDevice(&previous_device) != hipSuccess || hipSetDevice(allocation_device) != hipSuccess) {
        std::fprintf(stderr, "onfly INT4: device selection failed; retaining device allocation\n");
        return;
    }
    if (hipDeviceSynchronize() == hipSuccess) (void)hipFree(device);
    else std::fprintf(stderr, "onfly INT4: completion fence failed; retaining device allocation\n");
    (void)hipSetDevice(previous_device);
}
}  // namespace

std::shared_ptr<void> device_copy_backing(void* device, int allocation_device) {
    return std::shared_ptr<void>(device, [allocation_device](void* p) { retire_device_copy(p, allocation_device); });
}

}  // namespace strix::lowbit_iu4
