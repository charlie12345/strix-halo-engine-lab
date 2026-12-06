// VISIT CUT fixture (sm_120a, no model). Device execution is an operator task: never registered with CTest.
//   identity   attn_core::try_prepared_gqa_window_post_convolution (site conv_window of STRIX_VISIT_CUT: tape store +
//              post convolution + history commit + residual add, ONE launch) against the launches it replaces
//              (tape copy, the post convolution = convolve + commit_prefill, residual_mix::launch_add),
//              byte for byte: tape, history, sum and guard words; rows 2, 3, 4, 8, 64; both add orders, rounded and
//              plain sum, sum in place on the residual, and the convolution-only form (no residual). Inputs carry
//              NaNs of several payloads, infinities and denormals. One PASS / FAIL line per case.
//   cost       the decisive numbers of the persistent visit (STRIX_PERSISTENT_VISIT): microseconds per node of a
//              captured graph of `nodes` empty kernels chained on one stream with the glue grids of a C1 visit, and
//              microseconds per cooperative grid barrier (core::visit_barrier) of a kernel that crosses `barriers`
//              barriers. Prints strix-visit-cost/v1 launch_us=... barrier_us=...; feed those to
//              STRIX_PERSISTENT_VISIT_LAUNCH_US / _BARRIER_US. A launch below 2 us per node closes the persistent part.
// Usage: strix-visit-cut-cuda-fixture [identity|cost] (default: both)
#include "attn_core/prepared_gqa.hpp"
#include "core/residual_mix.hpp"
#include "cuda/core/visit_barrier.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace {

namespace residual = strix::core::residual_mix;
namespace conv = strix::core::causal_conv;
namespace attn = strix::attn_core;
namespace barrier = strix::cuda::core::visit_barrier;

void check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "visit-cut %s: %s\n", operation, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

template <typename T>
class Device {
public:
    explicit Device(std::size_t count) : count_(count) {
        check(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
        check(cudaMemset(ptr_, 0x5A, count_ * sizeof(T)), "guard fill");
    }
    explicit Device(const std::vector<T>& data, std::size_t guard = 0U) : Device(data.size() + guard) {
        check(cudaMemcpy(ptr_, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    ~Device() {
        if (ptr_) (void)cudaFree(ptr_);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    [[nodiscard]] T* data() const { return ptr_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> out(count_);
        check(cudaMemcpy(out.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }

private:
    std::size_t count_;
    T* ptr_ = nullptr;
};

struct Shape {
    static constexpr unsigned kHiddenWidth = 2304U;
    static constexpr unsigned kConvTaps = 4U;
    static constexpr float kLocalConvDivisor = 2.0F;
    static constexpr unsigned kMaxContext = 4096U;
};
constexpr unsigned kGuard = 64U;

std::vector<float> values(std::size_t count, std::uint32_t seed, float scale, bool special) {
    std::vector<float> out(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        out[i] = static_cast<float>(static_cast<int>(state >> 16) - 32768) * (scale / 32768.0F);
        if (!special) continue;
        const auto pick = state % 257U;
        std::uint32_t bits = 0;
        if (pick == 0U) bits = 0x7FC00000U | (state & 0x3FFFFFU);       // quiet NaN, varying payload
        else if (pick == 1U) bits = 0xFFA00001U | (state & 0x1FFF00U);  // negative NaN, another payload
        else if (pick == 2U) bits = 0x7F800000U;                        // +inf
        else if (pick == 3U) bits = 0xFF800000U;                        // -inf
        else if (pick == 4U) bits = state & 0x007FFFFFU;                // denormal
        else if (pick == 5U) bits = 0x80000000U;                        // -0
        else continue;
        std::memcpy(&out[i], &bits, sizeof(bits));
    }
    return out;
}

struct Images {
    std::vector<float> tape, history, sum;
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Case {
    unsigned rows;
    bool residual, in_place, convolution_first, round_sum, taped;
};

Images arm(bool fused, const Case& c, cudaStream_t stream) {
    const auto elements = std::size_t{c.rows} * Shape::kHiddenWidth;
    const auto history_elements = std::size_t{Shape::kConvTaps - 1U} * Shape::kHiddenWidth;
    const Device<float> input(values(elements, 11U + c.rows, 3.0F, true));
    const Device<float> weights(values(std::size_t{Shape::kConvTaps} * Shape::kHiddenWidth, 23U, 1.0F, false));
    const Device<float> history(values(history_elements, 31U, 3.0F, true), kGuard);
    const Device<float> carry(values(elements, 47U, 3.0F, true), kGuard);
    const Device<float> tape(elements + kGuard), separate(elements + kGuard), scratch(elements + kGuard);
    float* const sum = c.residual && c.in_place ? carry.data() : separate.data();
    const std::span<const float> in(input.data(), elements);
    const std::span<float> hist(history.data(), history_elements);
    const std::span<float> taped = c.taped ? std::span<float>(tape.data(), elements) : std::span<float>{};
    const std::span<const float> res = c.residual ? std::span<const float>(carry.data(), elements)
                                                  : std::span<const float>{};
    if (fused) {
        const auto status = attn::try_prepared_gqa_window_post_convolution<Shape>(
            true, weights.data(), in, hist, taped, res, std::span<float>(sum, elements), c.convolution_first,
            c.round_sum, stream);
        if (!status) {
            std::fprintf(stderr, "visit-cut window not admitted\n");
            std::exit(EXIT_FAILURE);
        }
        check(*status, "window launch");
    } else {
        if (c.taped)
            check(cudaMemcpyAsync(tape.data(), input.data(), elements * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                  "tape copy");
        float* const convolved = c.residual ? scratch.data() : sum;
        // The body of PreparedGqaRowsDevice::convolve under enqueue_prepared_gqa_post_convolution (rounded store,
        // ordered operations): convolve + commit_prefill at two or more rows.
        check(conv::launch_with_store<attn::kPreparedGqaPostConvolutionRound, false, conv::OrderedOps>(
                  attn::prepared_gqa_post_convolution_plan<Shape>(),
                  {c.rows, input.data(), weights.data(), nullptr, history.data(), convolved}, stream),
              "post convolution");
        if (c.residual)
            check(residual::launch_add(residual::ordered_add(convolved, carry.data(), sum, elements,
                                                             c.convolution_first, c.round_sum), stream), "add");
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    Images out{tape.download(), history.download(), {}};
    out.sum = c.residual && c.in_place ? carry.download() : separate.download();
    return out;
}

int identity(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {2U, 3U, 4U, 8U, 64U}) {
        for (unsigned form = 0; form < 10U; ++form) {
            Case c{rows, form != 0U && form != 9U, (form & 1U) != 0U && form != 9U, form >= 5U, (form % 3U) == 0U,
                   form != 9U};
            if (form == 9U) c = {rows, false, false, false, false, false};  // convolution only, no tape
            const auto split = arm(false, c, stream), fused = arm(true, c, stream);
            const bool ok = same(split.tape, fused.tape) && same(split.history, fused.history) &&
                            same(split.sum, fused.sum);
            std::printf("visit-cut conv_window rows=%u residual=%d in_place=%d conv_first=%d round=%d taped=%d %s\n",
                        rows, c.residual, c.in_place, c.convolution_first, c.round_sum, c.taped, ok ? "PASS" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }
    return failures;
}

__global__ void empty_kernel() {}

__global__ void barrier_kernel(barrier::Words words, unsigned crossings) {
    for (unsigned phase = 0; phase < crossings; ++phase) barrier::cross(words, phase);
}

int cost(cudaStream_t stream) {
    using Clock = std::chrono::steady_clock;
    constexpr unsigned kNodes = 1700U, kReplays = 200U, kBarriers = 1024U;
    // Grids of the glue nodes of a C1 visit: channel blocks x rows of 256 threads (convolution, add, norm, readout).
    const dim3 grids[]{dim3(9U, 4U), dim3(36U, 1U), dim3(1U, 4U), dim3(4U, 1U)};
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (unsigned node = 0; node < kNodes; ++node)
        empty_kernel<<<grids[node % 4U], 256U, 0, stream>>>();
    check(cudaStreamEndCapture(stream, &graph), "end capture");
    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (unsigned warm = 0; warm < 8U; ++warm) check(cudaGraphLaunch(exec, stream), "warm graph");
    check(cudaStreamSynchronize(stream), "synchronize");
    const auto graph_start = Clock::now();
    for (unsigned replay = 0; replay < kReplays; ++replay) check(cudaGraphLaunch(exec, stream), "graph launch");
    check(cudaStreamSynchronize(stream), "synchronize");
    const double graph_us = std::chrono::duration<double, std::micro>(Clock::now() - graph_start).count();
    check(cudaGraphExecDestroy(exec), "destroy exec");
    check(cudaGraphDestroy(graph), "destroy graph");
    const double launch_us = graph_us / (double{kReplays} * kNodes);

    // One block per row group of the largest glue grid, all resident together (the barrier's precondition).
    constexpr unsigned kBlocks = 36U, kThreads = 256U;
    const Device<unsigned> words(std::vector<unsigned>(barrier::word_count(kBarriers), 0U));
    const barrier::Words bound{words.data(), kBlocks};
    const auto run = [&](unsigned crossings) {
        check(cudaMemsetAsync(words.data(), 0, barrier::word_count(kBarriers) * sizeof(unsigned), stream), "clear");
        check(cudaStreamSynchronize(stream), "synchronize");
        const auto start = Clock::now();
        for (unsigned replay = 0; replay < 8U; ++replay) {
            check(cudaMemsetAsync(words.data(), 0, barrier::word_count(kBarriers) * sizeof(unsigned), stream), "clear");
            barrier_kernel<<<kBlocks, kThreads, 0, stream>>>(bound, crossings);
        }
        check(cudaGetLastError(), "barrier launch");
        check(cudaStreamSynchronize(stream), "synchronize");
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 8.0;
    };
    (void)run(kBarriers);
    const double with = run(kBarriers), without = run(0U);
    const double barrier_us = (with - without) / kBarriers;
    std::printf("strix-visit-cost/v1 nodes=%u replays=%u launch_us=%.3f barriers=%u blocks=%u barrier_us=%.3f "
                "persistent=%s\n", kNodes, kReplays, launch_us, kBarriers, kBlocks, barrier_us,
                launch_us >= 2.0 && launch_us > barrier_us ? "candidate" : "closed");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "all";
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "stream");
    int failures = 0;
    if (mode == "all" || mode == "identity") failures += identity(stream);
    if (mode == "all" || mode == "cost") failures += cost(stream);
    check(cudaStreamDestroy(stream), "stream destroy");
    std::printf("visit-cut fixture: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
