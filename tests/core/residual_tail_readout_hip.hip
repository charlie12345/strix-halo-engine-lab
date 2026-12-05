// Residual tail readout, HIP body: a dense_linear::tail_kernel launch whose tail is residual_mix::ReadoutTail stores
// (1) the projection rows and the inner tail's stores of the incumbent tail_kernel launch and (2) in its last block
// the readout bits of the incumbent residual_mix::launch_mix that would run next (one row, paired-bank register
// schedule), with the current bank being the inner tail's store of the same launch. Cases: the bound decode shape
// (width 2304, 2..8 banks, one query), several queries, odd widths, the register width limit, non-finite values, and
// graph replays (the block counter returns to zero). No model. Prints "residual tail readout hip: PASS".
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunneeded-internal-declaration"
#include "core/residual_mix.hpp"
#pragma clang diagnostic pop
#include "core/dense_linear.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace mix = strix::core::residual_mix;
namespace dl = strix::core::dense_linear;

bool ok(hipError_t status) { return status == hipSuccess; }

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    if (!ok(hipMalloc(&device, host.size() * sizeof(T)))) return nullptr;
    if (!ok(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice))) return nullptr;
    return device;
}

template <class T>
std::vector<T> download(const T* device, std::size_t count) {
    std::vector<T> host(count);
    (void)hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost);
    return host;
}

// Inner store tail: current[o] = v + addend[o] (unrounded), the shape of the attention tail's residual add.
struct AddTail {
    struct Staged {
        float addend;
    };
    const float* addend;
    float* current;
    __device__ Staged stage(unsigned, unsigned o) const { return {addend[o]}; }
    __device__ void finish(const Staged& s, unsigned, unsigned o, float v) const { current[o] = __fadd_rn(v, s.addend); }
};

struct Case {
    const char* name;
    unsigned width;
    unsigned inputs;
    unsigned banks;  // previous banks + the current one
    unsigned queries;
    bool specials;
    unsigned replays;  // 0: plain launches; n: n graph replays
};

std::size_t mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return bad;
}

std::uint16_t bf16(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    return static_cast<std::uint16_t>(bits >> 16U);
}

bool run(const Case& test, std::mt19937& random) {
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    const unsigned width = test.width, inputs = test.inputs;
    std::vector<std::uint16_t> weights(std::size_t{width} * inputs);
    for (auto& w : weights) w = bf16(value(random) * 0.05F);
    std::vector<float> x(inputs), addend(width), queries(std::size_t{test.queries} * width);
    for (auto& v : x) v = value(random);
    for (auto& v : addend) v = value(random) * 4.0F;
    for (auto& v : queries) v = value(random);
    std::vector<std::vector<float>> previous(test.banks - 1U, std::vector<float>(width));
    for (auto& bank : previous)
        for (auto& v : bank) v = value(random) * 3.0F;
    if (test.specials) {
        const std::uint32_t bits[] = {0x7F800000U, 0x7FC00000U, 0x80000000U, 0x00000001U};
        for (std::size_t i = 3; i < previous.front().size(); i += 517U)
            std::memcpy(&previous.front()[i], &bits[random() % 4U], sizeof(float));
    }

    auto* d_w = upload(weights);
    auto* d_x = upload(x);
    auto* d_add = upload(addend);
    auto* d_q = upload(queries);
    std::vector<float*> d_prev;
    for (const auto& bank : previous) d_prev.push_back(upload(bank));
    float *proj_a{}, *proj_b{}, *cur_a{}, *cur_b{};
    std::vector<float*> out_a(test.queries), out_b(test.queries);
    unsigned* counter{};
    bool good = ok(hipMalloc(&proj_a, width * sizeof(float))) && ok(hipMalloc(&proj_b, width * sizeof(float))) &&
                ok(hipMalloc(&cur_a, width * sizeof(float))) && ok(hipMalloc(&cur_b, width * sizeof(float))) &&
                ok(hipMalloc(&counter, sizeof(unsigned))) && ok(hipMemset(counter, 0, sizeof(unsigned)));
    for (unsigned q = 0; q < test.queries; ++q)
        good = good && ok(hipMalloc(&out_a[q], width * sizeof(float))) && ok(hipMalloc(&out_b[q], width * sizeof(float))) &&
               ok(hipMemset(out_b[q], 0xFF, width * sizeof(float)));
    if (!good || !d_w || !d_x || !d_add || !d_q) {
        std::printf("residual tail readout hip %s: FAIL (allocation)\n", test.name);
        return false;
    }
    const dl::View view{reinterpret_cast<const std::uint8_t*>(d_w), inputs, width, std::size_t{inputs} * 2U};
    auto bind = [&](float* current, const std::vector<float*>& outs) {
        mix::MixArgs args{};
        for (unsigned b = 0; b + 1U < test.banks; ++b) args.banks[b] = d_prev[b];
        args.banks[test.banks - 1U] = current;
        args.bank_count = test.banks;
        args.queries = d_q;
        for (unsigned q = 0; q < test.queries; ++q) args.output[q] = outs[q];
        args.rows = 1U;
        args.width = width;
        args.query_count = test.queries;
        args.epsilon = 1e-6F;
        args.normalized = false;
        return args;
    };
    // Incumbent: tail launch, then the readout launch.
    const auto incumbent = bind(cur_a, out_a);
    good = ok(dl::enqueue_tight_row_tail<strix::core::weight_decode::Format::bf16>(view, d_x, proj_a, AddTail{d_add, cur_a},
                                                                             nullptr)) &&
           ok(mix::launch_mix(incumbent, nullptr)) && ok(hipDeviceSynchronize());
    // Fused: one launch.
    const auto fused_args = bind(cur_b, out_b);
    if (!mix::tail_readout_admits(fused_args)) {
        std::printf("residual tail readout hip %s: FAIL (not admitted)\n", test.name);
        return false;
    }
    const mix::ReadoutTail<AddTail> tail{AddTail{d_add, cur_b}, fused_args, counter};
    if (test.replays == 0U) {
        for (unsigned r = 0; r < 3U && good; ++r)
            good = ok(dl::enqueue_tight_row_tail<strix::core::weight_decode::Format::bf16>(view, d_x, proj_b, tail, nullptr));
        good = good && ok(hipDeviceSynchronize());
    } else {
        hipStream_t stream{};
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        good = good && ok(hipStreamCreate(&stream)) &&
               ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal)) &&
               ok(dl::enqueue_tight_row_tail<strix::core::weight_decode::Format::bf16>(view, d_x, proj_b, tail, stream)) &&
               ok(hipStreamEndCapture(stream, &graph)) && ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (unsigned r = 0; r < test.replays && good; ++r) good = ok(hipGraphLaunch(exec, stream));
        good = good && ok(hipStreamSynchronize(stream));
        if (exec) (void)hipGraphExecDestroy(exec);
        if (graph) (void)hipGraphDestroy(graph);
        if (stream) (void)hipStreamDestroy(stream);
    }
    if (!good) {
        std::printf("residual tail readout hip %s: FAIL (launch)\n", test.name);
        return false;
    }
    std::size_t bad = mismatches(download(proj_a, width), download(proj_b, width)) +
                      mismatches(download(cur_a, width), download(cur_b, width));
    for (unsigned q = 0; q < test.queries; ++q) bad += mismatches(download(out_a[q], width), download(out_b[q], width));
    const auto count = download(counter, 1U).front();
    std::printf("residual tail readout hip %s: %s (mismatches %zu, counter %u)\n", test.name,
                bad == 0U && count == 0U ? "ok" : "FAIL", bad, count);
    for (auto* p : {proj_a, proj_b, cur_a, cur_b, d_x, d_add, d_q}) (void)hipFree(p);
    for (auto* p : d_prev) (void)hipFree(p);
    for (unsigned q = 0; q < test.queries; ++q) (void)hipFree(out_a[q]), (void)hipFree(out_b[q]);
    (void)hipFree(d_w);
    (void)hipFree(counter);
    return bad == 0U && count == 0U;
}

}  // namespace

int main() {
    std::mt19937 random(20261205U);
    const Case cases[] = {
        {"decode-w2304-b2", 2304, 4096, 2, 1, false, 0},
        {"decode-w2304-b5", 2304, 4096, 5, 1, false, 0},
        {"decode-w2304-b8", 2304, 4096, 8, 1, false, 0},
        {"w2304-b4-q3", 2304, 4096, 4, 3, false, 0},
        {"odd-w1001-b3", 1001, 512, 3, 2, false, 0},
        {"regwidth-w4096-b6", 4096, 256, 6, 1, false, 0},
        {"specials-w2304-b4", 2304, 1024, 4, 1, true, 0},
        {"graph-w2304-b7-x5", 2304, 4096, 7, 1, false, 5},
    };
    bool pass = true;
    for (const auto& test : cases) pass = run(test, random) && pass;
    std::printf("residual tail readout hip: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
