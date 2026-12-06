// Multi-axis rotary rows of an image prompt (strix/hip_qwen_rotary_table.hpp QwenMropeRows / ScopedQwenMropeRows).
#include "strix/hip_qwen_rotary_table.hpp"

#include <hip/hip_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>

namespace strix {
namespace {

struct AxisTable {
    std::uint8_t axis[32];
};

// The native angle expression of the QSA rotary sites (qsa_index::native_rope_coefficients), at the row's position on
// the frequency's axis.
__global__ __launch_bounds__(32) void qwen_mrope_rows_kernel(const std::int64_t* positions, AxisTable map, std::uint32_t rotary_dim,
                                                             float theta, float2* cs) {
    const auto row = static_cast<std::uint64_t>(blockIdx.x);
    const auto pair = static_cast<std::uint32_t>(threadIdx.x);
    if (pair >= rotary_dim / 2U) return;
    const auto position = positions[row * 3ULL + map.axis[pair]];
    const float exponent = 2.0F * static_cast<float>(pair) / static_cast<float>(rotary_dim);
    const float angle = static_cast<float>(position) * powf(theta, -exponent);
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    cs[row * 32ULL + pair] = make_float2(cosine, sine);
}

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("qwen mrope rows: ") + what + ": " + hipGetErrorString(e));
}

thread_local const QwenMropeRows* active_rows = nullptr;

}  // namespace

QwenMropeRows::QwenMropeRows(std::span<const std::array<std::int64_t, 3>> positions, const std::array<std::uint8_t, 32>& axis,
                             float theta, std::uint32_t rotary_dim, void* stream) {
    if (positions.empty() || positions.size() > std::numeric_limits<std::uint32_t>::max() / 2U)
        throw std::invalid_argument("qwen mrope rows: row count");
    if (rotary_dim != 64U) throw std::invalid_argument("qwen mrope rows: the table interface holds 32 pairs");
    AxisTable map{};
    for (unsigned j = 0; j < 32U; ++j) {
        if (axis[j] > 2U) throw std::invalid_argument("qwen mrope rows: axis");
        map.axis[j] = axis[j];
    }
    for (const auto& p : positions)
        for (const auto v : p)
            if (v < 0 || v > (std::int64_t{1} << 24)) throw std::invalid_argument("qwen mrope rows: position out of the exact FP32 range");
    rows_ = static_cast<std::uint32_t>(positions.size());
    const auto h = static_cast<hipStream_t>(stream);
    check(hipMalloc(&positions_, positions.size_bytes()), "allocation");
    try {
        check(hipMalloc(&cs_, std::uint64_t{rows_} * 32ULL * sizeof(float2)), "allocation");
        check(hipMemcpyAsync(positions_, positions.data(), positions.size_bytes(), hipMemcpyHostToDevice, h), "upload");
        hipLaunchKernelGGL(qwen_mrope_rows_kernel, dim3(rows_), dim3(32), 0, h, static_cast<const std::int64_t*>(positions_), map,
                           rotary_dim, theta, static_cast<float2*>(cs_));
        check(hipGetLastError(), "launch");
        check(hipStreamSynchronize(h), "synchronize");  // the host span may go away after the constructor
    } catch (...) {
        if (cs_) (void)hipFree(cs_);
        (void)hipFree(positions_);
        throw;
    }
}

QwenMropeRows::~QwenMropeRows() {
    // Readers run on streams the scope's owner drains before the table goes (eager only).
    (void)hipDeviceSynchronize();
    if (cs_) (void)hipFree(cs_);
    if (positions_) (void)hipFree(positions_);
}

ScopedQwenMropeRows::ScopedQwenMropeRows(const QwenMropeRows& rows) {
    if (active_rows != nullptr) throw std::logic_error("qwen mrope rows: nested scope");
    active_rows = &rows;
}
ScopedQwenMropeRows::~ScopedQwenMropeRows() { active_rows = nullptr; }

const QwenMropeRows* active_qwen_mrope_rows() noexcept { return active_rows; }

}  // namespace strix
