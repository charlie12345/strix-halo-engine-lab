#include "cuda/core/lowprec/kv_q_pack.cuh"
#include "cuda/core/lowprec/kv_q_read.cuh"
#include "strix/cuda_core/attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace kv = strix::kv;
namespace lp = strix::lowprec;
namespace read = strix::cuda::core::lowprec::kv_q_read;
namespace pack = strix::cuda::core::lowprec::kv_q_pack;

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void check(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

template <class T>
class Managed {
public:
    explicit Managed(std::size_t count) { check(cudaMallocManaged(&data, count * sizeof(T))); }
    ~Managed() { check(cudaFree(data)); }
    Managed(const Managed&) = delete;
    Managed& operator=(const Managed&) = delete;
    T* data = nullptr;
};

void fixture(kv::Form form, unsigned dims, unsigned heads, bool native, cudaStream_t stream) {
    constexpr unsigned rows = 258U, lanes = 2U;
    const auto slab = *strix::session::resident_kv_slab_layout(form, {1U, dims}, 128U, 3U);
    Managed<std::byte> physical(static_cast<std::size_t>(slab.bytes));
    Managed<std::uint32_t> pages(3U);
    Managed<std::uint64_t> generations(lanes);
    Managed<unsigned> failed(1U);
    Managed<std::uint16_t> keys(std::size_t{rows} * dims), values(std::size_t{rows} * dims);
    Managed<float> q(std::size_t{heads} * dims), o(std::size_t{lanes} * heads * dims), sinks(heads);
    Managed<pack::Lane> append(lanes);
    Managed<lp::kv_q::Lane> requests(lanes);

    std::fill_n(physical.data, static_cast<std::size_t>(slab.bytes), std::byte{0xa5U});
    std::fill_n(keys.data, std::size_t{rows} * dims, std::uint16_t{0x3f80U});  // one
    std::fill_n(values.data, std::size_t{rows} * dims, std::uint16_t{0x4000U}); // two
    std::fill_n(q.data, std::size_t{heads} * dims, 0.0F);
    std::fill_n(sinks.data, heads, 0.0F);
    std::fill_n(o.data, std::size_t{lanes} * heads * dims, -99.0F);
    pages.data[0] = 1U;
    pages.data[1] = 0U;
    pages.data[2] = 2U;
    generations.data[0] = 7U;
    generations.data[1] = 8U;
    const auto head_bytes = std::size_t{dims} * sizeof(float);
    lp::KvQReadArgs args{};
    args.q = {q.data, nullptr, nullptr, nullptr, heads * head_bytes, head_bytes};
    args.output = {o.data, heads * head_bytes, head_bytes};
    args.query_heads = heads;
    args.query_rows = 1U;
    args.kv_rows = rows;
    args.query_position = rows - 1U;
    slab.bind_read(args, physical.data, pages.data, 0U, 3U);
    append.data[0] = {keys.data, values.data, args.selection, 0U, 7U, rows, false};
    append.data[1] = {};
    requests.data[0] = {args, {{}, {sinks.data, heads}}, 7U};
    requests.data[1] = requests.data[0];
    requests.data[1].read.output.data = o.data + std::size_t{heads} * dims;

    const auto op = kv::operand(form);
    const bool int8 = form == kv::Form::int8_token;
    const auto accumulation = int8 ? lp::Accumulate::i32_then_fp32 : lp::Accumulate::fp32;
    const lp::KvQReadContract contract{{lp::Format::fp32}, op, op, accumulation,
                                      lp::Rounding::nearest_even_saturate, lp::Format::fp32};
    const auto matrix = int8 ? lp::MatrixClass::int8 :
        form == kv::Form::nvfp4_g16_row ? lp::MatrixClass::nvfp4 : lp::MatrixClass::fp8_e4m3;
    lp::Candidate<lp::KvQReadContract> candidate{};
    candidate.contract = contract;
    candidate.matrix = matrix;
    candidate.minimum_tier = lp::Tier::fast;
    const lp::Resolution<lp::KvQReadContract> resolution{
        candidate, native ? lp::Body::native : lp::Body::dequant_bf16};
    read::ReadProgram reader;
    const auto prepared = read::ReadProgram::prepare(resolution, {lanes, 1U, heads, 1U, dims, dims, rows},
                                                     true, reader);
    if (native && prepared == cudaErrorNotSupported) return;
    check(prepared);
    require(reader.bind_lane(requests.data[0]) && reader.bind_lane(requests.data[1]), "invalid read lane");
    Managed<float> partials(reader.workspace_bytes() / sizeof(float));
    pack::PackProgram writer;
    require(pack::PackProgram::prepare(slab, lanes, rows, writer), "invalid pack shape");
    check(writer.enqueue(append.data, generations.data, physical.data, failed.data, stream));
    check(cudaStreamSynchronize(stream));
    require(*failed.data == 0U, "device pack refused");

    std::vector<std::uint32_t> destinations(rows);
    for (unsigned row = 0; row < rows; ++row)
        destinations[row] = pages.data[row / slab.page_rows] * slab.page_rows + row % slab.page_rows;
    std::vector<std::byte> expected(static_cast<std::size_t>(slab.bytes), std::byte{0xa5U});
    require(kv::row_codec::pack_rows(form, slab.plane.shape, slab.plane.rows, expected,
                                    {keys.data, std::size_t{rows} * dims}, destinations), "host pack keys");
    require(kv::row_codec::pack_rows(form, slab.plane.shape, slab.plane.rows,
                                    std::span(expected).subspan(static_cast<std::size_t>(slab.value_offset)),
                                    {values.data, std::size_t{rows} * dims}, destinations), "host pack values");
    require(std::memcmp(physical.data, expected.data(), expected.size()) == 0, "physical bytes differ");

    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(reader.enqueue(requests.data, generations.data, partials.data, reader.workspace_bytes(), stream, failed.data));
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable{};
    check(cudaGraphInstantiate(&executable, graph, 0U));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    for (unsigned i = 0; i < heads * dims; ++i)
        require(std::fabs(o.data[i] - 2.0F * rows / (rows + 1U)) < 0.025F &&
                o.data[heads * dims + i] == -99.0F, "split, sink or generation mismatch");

    requests.data[0].read.window = 1U;
    pages.data[2] = UINT32_MAX;
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(o.data[0] == 0.0F, "captured reader ignored page update");
    pages.data[2] = 2U;
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(std::fabs(o.data[0] - 1.0F) < 0.025F, "window or one-sink result");

    constexpr unsigned prompt_rows = 17U;
    const auto prompt_elements = std::size_t{prompt_rows} * heads * dims;
    Managed<float> prompt_q(prompt_elements), prompt_out(prompt_elements * lanes), prompt_sinks(prompt_rows * heads);
    std::fill_n(prompt_q.data, prompt_elements, 0.0F);
    std::fill_n(prompt_out.data, prompt_elements * lanes, -99.0F);
    std::fill_n(prompt_sinks.data, prompt_rows * heads, 0.0F);
    read::ReadProgram prompt;
    check(read::ReadProgram::prepare(resolution, {lanes, prompt_rows, heads, 1U, dims, dims, rows}, false, prompt));
    for (unsigned i = 0; i < lanes; ++i) {
        auto prompt_args = args;
        prompt_args.query_rows = i == 0U ? prompt_rows : 3U;
        prompt_args.query_position = rows - prompt_args.query_rows;
        prompt_args.q.data = prompt_q.data;
        prompt_args.output.data = prompt_out.data + i * prompt_elements;
        requests.data[i] = {prompt_args, {{}, {prompt_sinks.data, heads}}, generations.data[i]};
        require(prompt.bind_lane(requests.data[i]), "invalid prompt lane");
    }
    check(prompt.enqueue(requests.data, generations.data, nullptr, 0U, stream, failed.data));
    check(cudaStreamSynchronize(stream));
    require(std::fabs(prompt_out.data[16U * heads * dims] - 2.0F * rows / (rows + 1U)) < 0.025F &&
            std::fabs(prompt_out.data[prompt_elements] - 2.0F * (rows - 2U) / (rows - 1U)) < 0.025F &&
            prompt_out.data[prompt_elements + 3U * heads * dims] == -99.0F, "ragged prompt tile crossed lane");

    values.data[std::size_t{rows} * dims - 1U] = 0x7fc0U;
    check(writer.enqueue(append.data, generations.data, physical.data, failed.data, stream));
    check(cudaStreamSynchronize(stream));
    require(*failed.data != 0U && std::memcmp(physical.data, expected.data(), expected.size()) == 0,
            "failed value pack changed slab");
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
}

void bf16_position_parity(cudaStream_t stream, bool wide) {
    namespace core = strix::cuda_core;
    constexpr core::AttentionDims dims{3U, 1U, 128U, 0.125F, 768U};
    constexpr unsigned start = 256U, pages_count = dims.max_positions / 128U;
    const unsigned rows = wide ? 641U : 258U, chunk = rows - start, window = wide ? 0U : 64U;
    const auto slab = *strix::session::resident_kv_slab_layout(kv::Form::bf16, {dims.kv_heads, dims.head_dim},
                                                             128U, pages_count);
    Managed<std::byte> physical(static_cast<std::size_t>(slab.bytes));
    Managed<std::uint32_t> pages(pages_count), position(1U);
    Managed<std::uint64_t> generation(1U);
    Managed<pack::Lane> append(1U);
    Managed<lp::kv_q::Lane> request(1U);
    Managed<unsigned> failure(1U);
    Managed<float> keys(rows * dims.head_dim), values(rows * dims.head_dim);
    Managed<__nv_bfloat16> legacy_k(dims.max_positions * dims.head_dim), legacy_v(dims.max_positions * dims.head_dim);
    const auto outputs = chunk * dims.heads * dims.head_dim;
    Managed<float> q(outputs), old_output(outputs), paged_output(outputs), sinks(chunk * dims.heads);
    for (unsigned i = 0; i < rows * dims.head_dim; ++i) {
        keys.data[i] = static_cast<float>(static_cast<int>(i % 97U) - 48) * 0.004F;
        values.data[i] = static_cast<float>(static_cast<int>(i % 69U) - 31) * 0.03F;
    }
    for (unsigned i = 0; i < outputs; ++i)
        q.data[i] = static_cast<float>(static_cast<int>(i % 47U) - 22) * 0.016F;
    std::fill_n(sinks.data, chunk * dims.heads, -0.5F);
    for (unsigned i = 0; i < pages_count; ++i) pages.data[i] = (i + 2U) % pages_count;
    *generation.data = 1U;
    *position.data = start;
    lp::KvQReadArgs args{};
    constexpr auto head_bytes = std::size_t{dims.head_dim} * sizeof(float);
    args.q = {q.data, nullptr, nullptr, nullptr, dims.heads * head_bytes, head_bytes, 0U, 0U, sizeof(float)};
    args.output = {paged_output.data, dims.heads * head_bytes, head_bytes};
    args.query_heads = dims.heads;
    args.query_rows = chunk;
    args.query_position = start;
    args.kv_position = window == 0U ? 0U : start - window + 1U;
    args.kv_rows = rows - args.kv_position;
    args.window = window;
    args.softmax_scale = dims.scale;
    slab.bind_read(args, physical.data, pages.data, 0U, pages_count);
    *request.data = {args, {{}, {sinks.data, dims.heads}}, 1U};
    *append.data = {keys.data, values.data, args.selection, 0U, 1U, rows, true};
    pack::PackProgram writer;
    require(pack::PackProgram::prepare(slab, 1U, rows, writer), "BF16 pack shape");
    check(writer.enqueue(append.data, generation.data, physical.data, failure.data, stream));
    check(core::kv_store_prepared_bf16(dims, keys.data, values.data, legacy_k.data, legacy_v.data, 0U, rows, false,
                                        stream));
    const core::PreparedBf16Flash policy{nullptr, sinks.data, 0U, window, false};
    core::PreparedPagedBf16Prefill prefill;
    check(core::PreparedPagedBf16Prefill::prepare(dims, 1U, chunk, core::FlashPipe::pad2, prefill));
    check(prefill.enqueue(request.data, generation.data, stream, failure.data));
    check(core::attention_prefill_prepared_bf16(dims, policy, q.data, legacy_k.data, legacy_v.data, start, chunk,
                                                  old_output.data, stream));
    check(cudaStreamSynchronize(stream));
    require(*failure.data == 0U && std::memcmp(paged_output.data, old_output.data, outputs * sizeof(float)) == 0,
            "BF16 paged prefill changed output bits");

    if (wide) {
        std::printf("BF16 paged prefill four-stage %d longest-first %d\n",
                    static_cast<int>(prefill.four_stage()), static_cast<int>(prefill.longest_first()));
        return;
    }
    request.data->read.query_rows = 1U;
    const auto split_bytes = core::paged_bf16_split_workspace_bytes(dims, 1U);
    const auto old_bytes = core::decode_split_workspace_bytes(dims, window);
    Managed<std::byte> split(split_bytes), old_split(old_bytes);
    check(core::attention_decode_paged_split_bf16(dims, 1U, request.data, generation.data, split.data, split_bytes,
                                                   stream, failure.data));
    check(core::decode_split_workspace_init(old_split.data, dims, window, stream));
    check(core::attention_decode_prepared_split_bf16(dims, policy, q.data, legacy_k.data, legacy_v.data, position.data,
                                                       old_output.data, old_split.data, old_bytes, stream));
    check(cudaStreamSynchronize(stream));
    require(std::memcmp(paged_output.data, old_output.data, dims.heads * head_bytes) == 0,
            "BF16 paged split changed output bits");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    if (device.major < 8) return 77;
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const bool native : {false, true}) {
        fixture(kv::Form::int8_token, 128U, 3U, native, stream);
        fixture(kv::Form::e4m3_e8m0_g32, 128U, 3U, native, stream);
        fixture(kv::Form::nvfp4_g16_row, 256U, 6U, native, stream);
    }
    bf16_position_parity(stream, false);
    bf16_position_parity(stream, true);
    check(cudaStreamDestroy(stream));
}
