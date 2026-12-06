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
//   tails      the tail sites against the launches they replace, byte for byte (rows 2, 3, 4, 8; operands with NaNs
//              of several payloads, infinities and denormals):
//              attention_tail  cuda_core::dense_bf16_mma3_rows_gated_tail vs gate (Bf16SigmoidProduct on the FP32
//                              rows and on their BF16 image), the BF16
//                              MMA3 rows projection (enqueue_bf16_dense_rows), Bf16Round, tape copy, post convolution,
//                              residual add: projection rows, tape, history and sum;
//              moe_tail        moe_core::grouped_rows::combine_window vs combine, tape copy, post convolution, add;
//              persistent      dense_bf16_mma3_rows_gated_tail_read_norm (tail, grid barrier, read + norm) vs the tail
//                              launch and try_launch_residual_read_norm: every image of both, eagerly twice and as a
//                              captured graph replayed three times (the barrier words return to zero by themselves).
//                              "not resident" (the device cannot hold the grid) is reported and is not a failure.
// Usage: strix-visit-cut-cuda-fixture [identity|tails|cost] (default: all)
#include "attn_core/prepared_gqa.hpp"
#include "core/residual_mix.hpp"
#include "core/row_transforms.hpp"
#include "cuda/core/dense/bf16_rows.hpp"
#include "cuda/core/dense/bf16_rows_tail.hpp"
#include "cuda/core/mix_cuda_read_norm.cuh"
#include "cuda/core/visit_barrier.cuh"
#include "moe_core/grouped_rows.hpp"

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

// ---- tail sites -------------------------------------------------------------------------------------------------
constexpr unsigned kIn = 3072U, kOut = Shape::kHiddenWidth, kTopK = 4U;

std::vector<std::uint16_t> bf16_weights(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> out(count);
    std::uint32_t state = seed;
    for (auto& w : out) {
        state = state * 1664525U + 1013904223U;
        const float value = static_cast<float>(static_cast<int>(state >> 16) - 32768) / 262144.0F;
        w = strix::weight::scalar_float::bf16_encode(value);
    }
    return out;
}

struct TailImages {
    std::vector<float> rows, tape, history, sum, raw, normalized;
};

bool same(const TailImages& a, const TailImages& b) {
    return same(a.rows, b.rows) && same(a.tape, b.tape) && same(a.history, b.history) && same(a.sum, b.sum) &&
           same(a.raw, b.raw) && same(a.normalized, b.normalized);
}

// The split chain of a window tail after its producer stored `produced`: tape copy, post convolution, residual add.
void split_window(const Case& c, const float* produced, const float* weights, float* history, float* tape,
                  float* scratch, const float* carry, float* sum, cudaStream_t stream) {
    const auto elements = std::size_t{c.rows} * kOut;
    if (c.taped)
        check(cudaMemcpyAsync(tape, produced, elements * sizeof(float), cudaMemcpyDeviceToDevice, stream), "tape copy");
    float* const convolved = c.residual ? scratch : sum;
    check(conv::launch_with_store<attn::kPreparedGqaPostConvolutionRound, false, conv::OrderedOps>(
              attn::prepared_gqa_post_convolution_plan<Shape>(), {c.rows, produced, weights, nullptr, history, convolved},
              stream), "post convolution");
    if (c.residual)
        check(residual::launch_add(residual::ordered_add(convolved, carry, sum, elements, c.convolution_first,
                                                         c.round_sum), stream), "add");
}

enum class Arm { split, fused, persistent, persistent_graph };

// attention_tail (and, for the persistent arms, the read + norm of the rows it stores against one previous block).
// `image`: the gate reads the BF16 image of the attended rows (Bf16SigmoidProductFromImage) instead of the FP32 rows.
TailImages attention_arm(Arm arm, const Case& c, cudaStream_t stream, bool with_read, bool* resident = nullptr,
                         bool image = false) {
    namespace rows_core = strix::cuda_core;
    namespace prep = strix::core::row_transforms;
    const auto in_elements = std::size_t{c.rows} * kIn, elements = std::size_t{c.rows} * kOut;
    const auto history_elements = std::size_t{Shape::kConvTaps - 1U} * kOut;
    const Device<std::uint16_t> weight(bf16_weights(std::size_t{kOut} * kIn, 3U));
    const auto attended_host = values(in_elements, 59U + c.rows, 2.0F, true);
    std::vector<std::uint16_t> image_host(in_elements);
    for (std::size_t i = 0; i < in_elements; ++i)
        image_host[i] = strix::weight::scalar_float::bf16_encode(attended_host[i]);
    const Device<float> attended(attended_host);
    const Device<std::uint16_t> attended_image(image_host);
    const Device<float> logits(values(in_elements, 61U, 6.0F, true));
    const Device<float> lag(values(std::size_t{Shape::kConvTaps} * kOut, 23U, 1.0F, false));
    const Device<float> history(values(history_elements, 31U, 3.0F, true), kGuard);
    const Device<float> carry(values(elements, 47U, 3.0F, true), kGuard);
    const Device<float> block(values(elements, 53U, 1.0F, false));
    const Device<float> queries(values(kOut, 67U, 1.0F, false));
    const Device<std::uint16_t> gain(bf16_weights(kOut, 5U));
    const Device<float> gated(in_elements + kGuard), output(elements + kGuard), tape(elements + kGuard),
        separate(elements + kGuard), scratch(elements + kGuard), raw(elements + kGuard), normalized(elements + kGuard);
    const Device<unsigned> barrier(std::vector<unsigned>(2U, 0U));
    float* const sum = c.residual && c.in_place ? carry.data() : separate.data();
    const rows_core::Bf16GatedTailRows site{
        weight.data(), kIn, kOut, c.rows, image ? nullptr : attended.data(), logits.data(), output.data(),
        attn::prepared_gqa_post_convolution_plan<Shape>(), lag.data(), history.data(), c.taped ? tape.data() : nullptr,
        sum, c.residual ? carry.data() : nullptr, c.convolution_first, c.round_sum,
        attn::kPreparedGqaPostConvolutionRound, image ? attended_image.data() : nullptr};
    const auto read_norm = [&](rows_core::Bf16TailReadNorm* phase) {
        const std::span<const float> previous[]{{block.data(), elements}};
        const std::span<float> raws[]{{raw.data(), elements}}, norms[]{{normalized.data(), elements}};
        const std::uint16_t* const gains[]{gain.data()};
        if (phase) {
            phase->barrier = barrier.data();
            if (!residual::bind_residual_read_norm(phase->transition, previous, {sum, elements},
                                                   {queries.data(), kOut}, raws, norms, gains, kOut, 1e-6F, 1e-6F,
                                                   c.rows)) {
                std::fprintf(stderr, "visit-cut read + norm does not bind\n");
                std::exit(EXIT_FAILURE);
            }
            return;
        }
        const auto status = residual::try_launch_residual_read_norm(previous, {sum, elements}, {queries.data(), kOut},
                                                                    raws, norms, gains, kOut, 1e-6F, 1e-6F, stream,
                                                                    c.rows);
        if (!status) {
            std::fprintf(stderr, "visit-cut read + norm not admitted\n");
            std::exit(EXIT_FAILURE);
        }
        check(*status, "read + norm");
    };
    if (arm == Arm::split) {
        if (image)
            check(prep::elements(in_elements, prep::Bf16SigmoidProductFromImage{attended_image.data(), logits.data(),
                                                                                gated.data()}, stream), "gate");
        else
            check(prep::elements(in_elements, prep::Bf16SigmoidProduct{attended.data(), logits.data(), gated.data()},
                                 stream), "gate");
        const strix::core::Bf16RowProjection projection[]{{weight.data(), kOut, output.data()}};
        check(rows_core::enqueue_bf16_dense_rows(gated.data(), kIn, c.rows, projection, stream,
                                                 rows_core::DenseArith::mma3, nullptr), "projection");
        check(prep::elements(elements, prep::Bf16Round{output.data()}, stream), "round");
        split_window(c, output.data(), lag.data(), history.data(), tape.data(), scratch.data(), carry.data(), sum, stream);
        if (with_read) read_norm(nullptr);
    } else if (arm == Arm::fused) {
        check(rows_core::dense_bf16_mma3_rows_gated_tail(site, stream), "tail launch");
        if (with_read) read_norm(nullptr);
    } else {
        rows_core::Bf16TailReadNorm phase{};
        read_norm(&phase);
        const auto launch = [&] { return rows_core::dense_bf16_mma3_rows_gated_tail_read_norm(site, phase, stream); };
        if (arm == Arm::persistent) {
            const auto status = launch();
            if (status == cudaErrorNotSupported) {
                if (resident) *resident = false;
                return {};
            }
            check(status, "persistent launch");
        } else {
            // A second identical launch would convolve the committed history: capture one launch and replay it on
            // restored operands instead (the words of the barrier are left as the first replay returned them).
            const Device<float> history0(history.download()), carry0(carry.download());
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
            const auto status = launch();
            check(cudaStreamEndCapture(stream, &graph), "end capture");
            if (status == cudaErrorNotSupported) {
                if (graph) check(cudaGraphDestroy(graph), "destroy graph");
                if (resident) *resident = false;
                return {};
            }
            check(status, "persistent capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            for (unsigned replay = 0; replay < 3U; ++replay) {
                check(cudaMemcpyAsync(history.data(), history0.data(), (history_elements + kGuard) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream), "restore history");
                check(cudaMemcpyAsync(carry.data(), carry0.data(), (elements + kGuard) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream), "restore residual");
                check(cudaGraphLaunch(exec, stream), "replay");
            }
            check(cudaStreamSynchronize(stream), "synchronize");
            check(cudaGraphExecDestroy(exec), "destroy exec");
            check(cudaGraphDestroy(graph), "destroy graph");
        }
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    TailImages out{output.download(), tape.download(), history.download(), {}, raw.download(), normalized.download()};
    out.sum = c.residual && c.in_place ? carry.download() : separate.download();
    if (arm != Arm::split && arm != Arm::fused) {
        const auto words = barrier.download();
        if (words[0] != 0U || words[1] != 0U) {
            std::fprintf(stderr, "visit-cut barrier words not cleared: %u %u\n", words[0], words[1]);
            out.sum.clear();  // reported as a mismatch
        }
    }
    return out;
}

TailImages moe_arm(bool fused, const Case& c, cudaStream_t stream) {
    namespace grouped = strix::moe_core::grouped_rows;
    const auto elements = std::size_t{c.rows} * kOut, assignments = std::size_t{c.rows} * kTopK;
    const auto history_elements = std::size_t{Shape::kConvTaps - 1U} * kOut;
    std::vector<std::uint32_t> map(assignments);
    for (std::size_t i = 0; i < assignments; ++i) map[i] = static_cast<std::uint32_t>((i * 7U + 3U) % assignments);
    const Device<float> down(values(assignments * kOut, 71U + c.rows, 2.0F, true));
    const Device<float> route(values(assignments, 73U, 1.0F, true));
    const Device<std::uint32_t> combine_rows(map);
    const Device<float> lag(values(std::size_t{Shape::kConvTaps} * kOut, 23U, 1.0F, false));
    const Device<float> history(values(history_elements, 31U, 3.0F, true), kGuard);
    const Device<float> carry(values(elements, 47U, 3.0F, true), kGuard);
    const Device<float> output(elements + kGuard), tape(elements + kGuard), separate(elements + kGuard),
        scratch(elements + kGuard);
    float* const sum = c.residual && c.in_place ? carry.data() : separate.data();
    const grouped::CombineArgs args{down.data(), kOut, combine_rows.data(), route.data(), c.rows, kTopK, kOut,
                                    output.data(), kOut, nullptr};
    if (fused) {
        const grouped::CombineWindowTail tail{attn::prepared_gqa_post_convolution_plan<Shape>(), lag.data(),
                                              history.data(), c.taped ? tape.data() : nullptr, sum,
                                              c.residual ? carry.data() : nullptr, c.convolution_first, c.round_sum,
                                              attn::kPreparedGqaPostConvolutionRound};
        check(grouped::combine_window(args, tail, stream), "combine window");
    } else {
        check(grouped::combine(args, stream), "combine");
        split_window(c, output.data(), lag.data(), history.data(), tape.data(), scratch.data(), carry.data(), sum, stream);
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    TailImages out{output.download(), tape.download(), history.download(), {}, {}, {}};
    out.sum = c.residual && c.in_place ? carry.download() : separate.download();
    return out;
}

int tails(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {2U, 3U, 4U, 8U}) {
        for (unsigned form = 0; form < 10U; ++form) {
            Case c{rows, form != 0U && form != 9U, (form & 1U) != 0U && form != 9U, form >= 5U, (form % 3U) == 0U,
                   form != 9U};
            if (form == 9U) c = {rows, false, false, false, false, false};
            const bool attention = same(attention_arm(Arm::split, c, stream, false),
                                        attention_arm(Arm::fused, c, stream, false)) &&
                                   same(attention_arm(Arm::split, c, stream, false, nullptr, true),
                                        attention_arm(Arm::fused, c, stream, false, nullptr, true));
            const bool moe = same(moe_arm(false, c, stream), moe_arm(true, c, stream));
            std::printf("visit-cut tails rows=%u residual=%d in_place=%d conv_first=%d round=%d taped=%d "
                        "attention_tail=%s moe_tail=%s\n", rows, c.residual, c.in_place, c.convolution_first,
                        c.round_sum, c.taped, attention ? "PASS" : "FAIL", moe ? "PASS" : "FAIL");
            failures += (attention ? 0 : 1) + (moe ? 0 : 1);
        }
        // The persistent kernel binds the form of an add visit: convolution + residual, unrounded sum.
        for (const bool taped : {false, true}) {
            const Case c{rows, true, false, true, false, taped};
            const auto split = attention_arm(Arm::split, c, stream, true);
            bool resident = true;
            const auto eager = attention_arm(Arm::persistent, c, stream, true, &resident);
            if (!resident) {
                std::printf("visit-cut persistent rows=%u taped=%d not resident (two launches stay)\n", rows, taped);
                continue;
            }
            const bool again = same(split, attention_arm(Arm::persistent, c, stream, true));
            const bool graph = same(split, attention_arm(Arm::persistent_graph, c, stream, true));
            const bool ok = same(split, eager) && again && graph;
            std::printf("visit-cut persistent rows=%u taped=%d eager=%d again=%d graph_x3=%d %s\n", rows, taped,
                        same(split, eager), again, graph, ok ? "PASS" : "FAIL");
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
    if (mode == "all" || mode == "tails") failures += tails(stream);
    if (mode == "all" || mode == "cost") failures += cost(stream);
    check(cudaStreamDestroy(stream), "stream destroy");
    std::printf("visit-cut fixture: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
