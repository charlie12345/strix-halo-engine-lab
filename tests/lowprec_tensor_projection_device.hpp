#pragma once

#include "core/lowprec_resident_projection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace strix::test {

inline void tensor_projection_fixture(lowprec::TensorWeight format, device::native::Stream stream,
                                      bool activation8 = false,
                                      lowprec::TensorSchedule schedule = lowprec::TensorSchedule::incumbent,
                                      unsigned k = 1152U) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    constexpr unsigned n = 71U, pitch = 76U;
    const unsigned m = activation8 ? lp::kTensorW8A8MaxRows + 1U : 65U;
    constexpr float canary = -999.0F, cap = 4.0F;
    const auto weight_for_row = [](unsigned col) {
        return static_cast<float>(static_cast<int>(col % 3U) - 1) *
            static_cast<float>(1U << ((col / 3U) % 3U)) * 0.5F;
    };
    const bool varied = schedule == lp::TensorSchedule::w6_attention_output;
    const auto group_weight = [](unsigned j) {
        return static_cast<float>(static_cast<int>(j % 7U) - 3) * ((j / 32U) % 2U == 0U ? 0.5F : 1.0F);
    };
    float varied_dot = 0.0F;
    if (varied)
        for (unsigned j = 0U; j < k; ++j) varied_dot += group_weight(j) * static_cast<float>(1U + j % 4U);
    const auto weight_for_cell = [&](unsigned col, unsigned j) {
        const auto w = weight_for_row(col);
        if (varied) return w * group_weight(j);
        if (format != lp::TensorWeight::e4m3_row || activation8) return w;
        // E4M3 values 448, -224, 28 and -2^-9 with a power-of-two row scale.
        constexpr std::array values{448.0F, -224.0F, 28.0F, -0.001953125F};
        return (w / 512.0F) * values[j % values.size()];
    };
    std::vector<weight::Byte> source(std::size_t{n} * k * 2U);
    for (unsigned col = 0U; col < n; ++col) {
        for (unsigned j = 0U; j < k; ++j) {
            const auto bits = weight::scalar_float::bf16_encode(weight_for_cell(col, j));
            const auto offset = (std::size_t{col} * k + j) * 2U;
            source[offset] = static_cast<weight::Byte>(bits & 0xffU);
            source[offset + 1U] = static_cast<weight::Byte>(bits >> 8U);
        }
    }
    const weight::Slice slice{weight::memory_source(source), {0U, source.size()}};
    const auto device = rp::Device::current();
    if (!lp::tensor_projection_capability(format, device.caps, k)) return;
    auto image = rp::Image::load(format, device, slice, n, k, stream, activation8, schedule);
    const auto a8 = lp::tensor_w8a8_activation(format, device.caps, k);
    if (image->activation(16U) != lp::TensorActivation::bf16 ||
        image->activation(17U) != (activation8 ? a8 : lp::TensorActivation::bf16))
        throw std::runtime_error("tensor projection selected the wrong activation format");
    if (schedule == lp::TensorSchedule::w6_attention_output) {
        const auto small_splits = k % 128U == 0U ? 4U : 1U;
        if (image->splits(16U) != small_splits || image->splits(17U) != 1U)
            throw std::runtime_error("packed output fixture bound the wrong live split-K plan");
    } else if (k >= 1024U && device.units > 3U && image->splits() <= 1U) {
        throw std::runtime_error("tensor projection fixture did not bind split-K");
    }
    rp::WorkspaceShape shape;
    image->include_workspace(shape, m);
    rp::Workspace work(shape);
    std::vector<float> input(std::size_t{m} * k), output(std::size_t{m} * pitch);
    std::vector<float> raw_output(output.size());
    for (unsigned row = 0U; row < m; ++row) {
        const float base = static_cast<float>(row % 13U) / 2048.0F;
        for (unsigned j = 0U; j < k; ++j)
            input[std::size_t{row} * k + j] = varied ? base * static_cast<float>(1U + j % 4U) :
                activation8 && j % 4U == 1U ? -base * 0.25F : base;
    }
    const gpu::Buffer<float> x(input.size()), y(output.size());
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);
    gpu::synchronize(stream);
    for (const unsigned rows : {1U, 9U, 16U, 17U, 33U, 64U, 65U,
                                lp::kTensorW8A8MaxRows, lp::kTensorW8A8MaxRows + 1U}) {
        if (rows > m) continue;
        for (const auto epilogue : {lp::TensorEpilogue::raw, lp::TensorEpilogue::bf16, lp::TensorEpilogue::bf16_softcap}) {
            std::ranges::fill(output, canary);
            gpu::copy(y.data(), output.data(), output.size() * sizeof(float), gpu::host_to_device, stream);
            gpu::check(image->project(x.data(), rows, y.data(), pitch, epilogue, work, stream, cap),
                       "run tensor projection fixture");
            gpu::copy(output.data(), y.data(), output.size() * sizeof(float), gpu::device_to_host, stream);
            gpu::synchronize(stream);
            for (unsigned row = 0U; row < m; ++row) {
                for (unsigned col = 0U; col < pitch; ++col) {
                    const auto cell = std::size_t{row} * pitch + col;
                    const auto value = output[cell];
                    if (row >= rows || col >= n) {
                        if (value != canary) throw std::runtime_error("tensor projection wrote outside live scores");
                        continue;
                    }
                    if (epilogue != lp::TensorEpilogue::raw) {
                        // The raw pass checks the analytic dot. FP32 rounding of the scales can move
                        // the dot across a BF16 midpoint, so round the actual FP32 result here.
                        namespace scalar = weight::scalar_float;
                        const float rounded = scalar::bf16_round(raw_output[cell]);
                        if (epilogue == lp::TensorEpilogue::bf16) {
                            if (scalar::f2u(value) != scalar::f2u(rounded))
                                throw std::runtime_error("incorrect tensor projection BF16 rounding");
                        } else if (!(std::fabs(value - cap * std::tanh(rounded / cap)) < 1e-5F)) {
                            throw std::runtime_error("incorrect tensor projection softcap");
                        }
                        continue;
                    }
                    const float base = input[std::size_t{row} * k];
                    // RN-even maps -0.25 * 127 to -32. In E4M3, -112 is exact.
                    const float quarter = image->activation(rows) == lp::TensorActivation::int8_row
                        ? -32.0F / 127.0F : -0.25F;
                    const float weight = weight_for_row(col);
                    const float weight_sum = weight_for_cell(col, 0U) + weight_for_cell(col, 1U) +
                                             weight_for_cell(col, 2U) + weight_for_cell(col, 3U);
                    const float expected = activation8 ? base * static_cast<float>(k / 4U) * weight * (3.0F + quarter)
                                         : varied      ? base * varied_dot * weight
                                                       : base * static_cast<float>(k / 4U) * weight_sum;
                    if (!(std::fabs(value - expected) < 1e-5F))
                        throw std::runtime_error("incorrect tensor projection FP32 dot");
                    raw_output[cell] = value;
                }
            }
        }
    }
}

} // namespace strix::test
