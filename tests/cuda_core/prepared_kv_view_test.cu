#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/device/runtime.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
namespace cuda = strix::cuda_core;
namespace device = strix::device::native;
namespace sf = strix::weight::scalar_float;
using Fp8 = strix::attn::kv_grouped_rows::Fp8;

constexpr unsigned kRows = 37U;
constexpr unsigned kDim = 128U;
constexpr unsigned kHeads = 2U;
constexpr unsigned kBias = 16U;
constexpr unsigned kCutoff = 19U;
constexpr unsigned kRing = 16U;

std::vector<float> make_image(std::size_t n, unsigned phase) {
    std::vector<float> image(n);
    for (std::size_t i = 0; i < n; ++i)
        image[i] = std::ldexp(static_cast<float>(static_cast<int>((i * 13U + phase) % 127U) - 63),
                              static_cast<int>((i / 32U) % 5U) - 12);
    return image;
}

std::vector<float> widened_reference(const std::vector<float>& input) {
    constexpr strix::kv::Shape shape{1U, kDim};
    constexpr auto storage = strix::kv::plane_layout(Fp8::form, shape, kRows);
    static_assert(storage.has_value());
    std::vector<std::uint16_t> bf16(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) bf16[i] = sf::bf16_encode(input[i]);
    std::array<std::uint32_t, kRows> positions{};
    std::iota(positions.begin(), positions.end(), 0U);
    std::vector<std::byte> packed(storage->bytes);
    if (!strix::kv::row_codec::pack_rows(Fp8::form, shape, kRows, packed, bf16, positions))
        throw std::runtime_error("could not construct host FP8 reference");
    std::vector<float> result(input.size());
    for (unsigned row = 0; row < kRows; ++row) {
        for (unsigned x = 0; x < kDim; ++x) {
            const auto code = std::to_integer<std::uint8_t>(packed[row * kDim + x]);
            const auto scale = std::to_integer<int>(packed[storage->scale_offset + row * (kDim / Fp8::group) + x / Fp8::group]);
            const auto rounded = sf::bf16_encode(std::ldexp(sf::e4m3(code), scale - 127));
            result[row * kDim + x] = sf::u2f(std::uint32_t{rounded} << 16U);
        }
    }
    return result;
}

void upload(const std::vector<float>& source, const device::Buffer<float>& dest) {
    device::check(cudaMemcpy(dest.data(), source.data(), source.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
}

std::vector<float> run(const std::vector<float>& keys, const std::vector<float>& values,
                       bool fp8, bool mapped, bool wrapped) {
    const unsigned slots = wrapped ? kRing : kRows;
    const unsigned device_slots = mapped ? kCutoff : slots;
    const auto stride = fp8 ? Fp8{kDim}.stride() : kDim * sizeof(std::uint16_t);
    device::Buffer<std::uint8_t> k_cache(device_slots * stride), v_cache(device_slots * stride);
    const auto tail_bytes = mapped ? (slots - device_slots) * stride : 0U;
    device::MappedHostBuffer<std::uint8_t> k_tail(tail_bytes), v_tail(tail_bytes);
    const cuda::PreparedKvTail tail = mapped
        ? cuda::PreparedKvTail{k_tail.span().data(), v_tail.span().data(), device_slots} : cuda::PreparedKvTail{};
    device::Buffer<float> q(kRows * kHeads * kDim), k(keys.size()), v(values.size());
    device::Buffer<float> bias(kRows * kHeads * kBias), sinks(kRows * kHeads), out(q.span().size());
    device::Buffer<unsigned> failure(1U);
    upload(make_image(q.span().size(), 19U), q);
    upload(keys, k);
    upload(values, v);
    upload(make_image(bias.span().size(), 71U), bias);
    upload(make_image(sinks.span().size(), 3U), sinks);
    device::check(cudaMemset(failure.data(), 0, sizeof(unsigned)), "clear failure");
    const cuda::AttentionDims dims{kHeads, 1U, kDim, 0.125F, slots};
    unsigned first = 0U;
    for (const unsigned rows : {11U, 5U, 6U, 9U, 6U}) {
        const auto row = std::size_t{first};
        const cuda::PreparedBf16Flash prepared{bias.data() + row * kHeads * kBias, sinks.data() + row * kHeads,
                                               kBias, wrapped ? 8U : 0U, wrapped};
        const auto* queries = q.data() + row * kHeads * kDim;
        const auto* source_k = k.data() + row * kDim;
        const auto* source_v = v.data() + row * kDim;
        auto* output = out.data() + row * kHeads * kDim;
        cudaError_t status;
        if (fp8) {
            status = cuda::append_attention_prepared_fp8(dims, prepared, queries, source_k, source_v,
                k_cache.data(), v_cache.data(), first, rows, output, nullptr, failure.data(), tail);
        } else if (mapped) {
            status = cuda::append_attention_prepared_bf16_tail(dims, prepared, queries, source_k, source_v,
                k_cache.data(), v_cache.data(), first, rows, output, nullptr, failure.data(), tail);
        } else {
            status = cuda::append_attention_prepared_bf16(dims, prepared, queries, source_k, source_v,
                reinterpret_cast<__nv_bfloat16*>(k_cache.data()), reinterpret_cast<__nv_bfloat16*>(v_cache.data()),
                first, rows, output, nullptr, cuda::FlashPipe::pad2, failure.data());
        }
        device::check(status, "prepared append");
        first += rows;
    }
    unsigned failed = 0U;
    device::check(cudaMemcpy(&failed, failure.data(), sizeof(failed), cudaMemcpyDeviceToHost), "read failure");
    if (failed != 0U) throw std::runtime_error("prepared attention flagged an operand");
    std::vector<float> result(out.span().size());
    device::check(cudaMemcpy(result.data(), out.data(), out.span().size_bytes(), cudaMemcpyDeviceToHost), "read output");
    return result;
}

void same(const std::vector<float>& expected, const std::vector<float>& actual, const char* label) {
    if (expected.size() != actual.size() ||
        std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) != 0)
        throw std::runtime_error(label);
    std::printf("prepared-kv-view: %s PASS\n", label);
}
}  // namespace

int main() try {
    const auto k = make_image(kRows * kDim, 7U);
    const auto v = make_image(kRows * kDim, 31U);
    const auto qk = widened_reference(k);
    const auto qv = widened_reference(v);
    same(run(k, v, false, false, false), run(k, v, false, true, false), "bf16-mapped");
    const auto fp8 = run(k, v, true, false, false);
    same(run(qk, qv, false, false, false), fp8, "fp8-reference");
    same(fp8, run(k, v, true, true, false), "fp8-mapped");
    same(run(qk, qv, false, false, true), run(k, v, true, false, true), "fp8-ring");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "prepared-kv-view: FAIL %s\n", e.what());
    return 1;
}
