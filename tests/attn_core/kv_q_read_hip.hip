#include "attn_core/kv_q_read.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "kv_q_read_cases.hpp"
#include "paged_kv_store_fixture.hpp"

#include <array>

namespace {
namespace lp = strix::lowprec;

struct Runtime {
    static void check(hipError_t status) {
        if (status == hipSuccess) return;
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(2);
    }

    template <class T>
    static T* allocate(std::size_t count) {
        void* data = nullptr;
        check(hipMallocManaged(&data, count * sizeof(T)));
        return static_cast<T*>(data);
    }

    static void free(void* data) { check(hipFree(data)); }
    static void synchronize() { check(hipDeviceSynchronize()); }
    static void enqueue(const lp::KvQReadArgs& args, const lp::Resolution<lp::KvQReadContract>& plan) {
        check(strix::attn_core::kv_q_read::enqueue(args, plan, nullptr));
    }
};

struct PreparedPolicy : strix::attn_core::dense::PreparedBf16Policy<128U, 2U, true, true> {
    static constexpr float kScaleLog2 = 0.125F * 1.4426950408889634F;
};

bool prepared_row_pages(strix::kv::Form form, bool bench, unsigned slots = 512U, unsigned window = 257U) {
    namespace dense = strix::attn_core::dense;
    namespace grouped = strix::attn::kv_grouped_rows;
    constexpr unsigned width = 256U, heads = 2U, extent = 24U, decode_rows = 64U;
    constexpr unsigned rows_per_prefill = 128U;
    const auto block_rows = grouped::page_rows_for(form);
    const unsigned first = slots - 1U, blocks = 1U + first / block_rows;
    using strix::attn_core::PreparedGqaAttentionRows;
    const auto stride = grouped::stride(form, 128U, 128U);
    const auto plane_bytes = stride * block_rows;
    kv_q_cases::Buffer<Runtime, std::uint8_t> batch_storage(2U * blocks * plane_bytes), solo_storage(2U * blocks * plane_bytes);
    kv_q_cases::Buffer<Runtime, std::uintptr_t> batch_table(blocks), solo_table(blocks);
    for (unsigned block = 0U; block < blocks; ++block) {
        batch_table[block] = reinterpret_cast<std::uintptr_t>(batch_storage.get() + 2U * (blocks - 1U - block) * plane_bytes);
        solo_table[block] = reinterpret_cast<std::uintptr_t>(solo_storage.get() + 2U * block * plane_bytes);
    }
    const grouped::Pages batch_pages{batch_table.get(), 0U, plane_bytes, {}, block_rows},
        solo_pages{solo_table.get(), 0U, plane_bytes, {}, block_rows};
    kv_q_cases::Buffer<Runtime, float> q(rows_per_prefill * width), k(rows_per_prefill * 128U), v(rows_per_prefill * 128U),
        bias(rows_per_prefill * heads * extent), sink(rows_per_prefill * heads),
        a(rows_per_prefill * width), b(rows_per_prefill * width);
    kv_q_cases::Buffer<Runtime, std::uint16_t> legacy_k(slots * 128U), legacy_v(slots * 128U), zero(128U);
    const auto workspace_size = 8U * dense::lane_workspace_floats(heads, 128U);
    kv_q_cases::Buffer<Runtime, float> scratch(workspace_size);
    const std::span<float> workspace(scratch.get(), workspace_size);
    kv_q_cases::Buffer<Runtime, unsigned> failure(1U);
    failure.get()[0] = 0U;
    std::fill_n(zero.get(), 128U, std::uint16_t{0});
    const auto fill = [](float* data, unsigned count, unsigned period, float scale) {
        for (unsigned i = 0; i < count; ++i)
            data[i] = static_cast<float>(static_cast<int>(i % period) - static_cast<int>(period / 2U)) * scale;
    };
    fill(q.get(), rows_per_prefill * width, 43U, 0.03125F);
    fill(k.get(), rows_per_prefill * 128U, 31U, 0.0625F);
    fill(v.get(), rows_per_prefill * 128U, 39U, 0.03125F);
    fill(bias.get(), rows_per_prefill * heads * extent, 17U, 0.0078125F);
    fill(sink.get(), rows_per_prefill * heads, 5U, 0.015625F);
    const dense::PreparedBf16Cache cache{legacy_k.get(), legacy_v.get(), zero.get(), slots, true};
    const auto image = [&](unsigned pos, unsigned count, unsigned row, float* out) {
        return PreparedGqaAttentionRows{q.get() + row * width, k.get() + row * 128U, v.get() + row * 128U,
            bias.get() + row * heads * extent, sink.get() + row * heads, out + row * width, pos, count};
    };
    const auto append = [&](const PreparedGqaAttentionRows& in, grouped::Pages pages) {
        Runtime::check(dense::append_prepared_paged_rows<PreparedPolicy>(1U, window, extent, in, cache, pages,
            form, failure.get(), nullptr, workspace, dense::small_row_key_splits(in.first_position, in.count, window)));
    };
    const auto reference = [&](const PreparedGqaAttentionRows& in) {
        if (form == strix::kv::Form::bf16) {
            Runtime::check(dense::append_prepared_bf16<PreparedPolicy>(1U, window, extent, in, cache,
                failure.get(), nullptr, workspace, dense::small_row_key_splits(in.first_position, in.count, window)));
        } else {
            append(in, solo_pages);
        }
    };
    unsigned bound = 0U;
    while (bound < first) {
        const auto count = std::min({rows_per_prefill, first - bound, slots - window + 1U});
        append(image(bound, count, 0U, a.get()), batch_pages);
        reference(image(bound, count, 0U, b.get()));
        Runtime::synchronize();
        if (*failure.get() != 0U || std::memcmp(a.get(), b.get(), count * width * sizeof(float)) != 0) return false;
        bound += count;
    }
    std::array<grouped::Lane, decode_rows> lanes{};
    for (unsigned row = 0U; row < decode_rows; ++row) lanes[row] = {batch_pages, first + row};
    const auto batch = [&] {
        Runtime::check(dense::append_prepared_paged_lanes<PreparedPolicy>(1U, window, extent,
            image(0U, decode_rows, 0U, a.get()), cache, lanes, form, failure.get(), nullptr, workspace));
    };
    batch();
    for (unsigned row = 0U; row < decode_rows; ++row)
        reference(image(first + row, 1U, row, b.get()));
    Runtime::synchronize();
    if (*failure.get() != 0U || std::memcmp(a.get(), b.get(), decode_rows * width * sizeof(float)) != 0) return false;
    if (!bench && slots == 512U && form != strix::kv::Form::e4m3_e8m0_g32) {
        kv_q_cases::Buffer<Runtime, unsigned> descriptor(9U);
        auto* const pos = descriptor.get();
        auto* const slot = pos + 3U;
        auto* const writes = slot + 3U;
        slot[0] = slot[1] = 0U;
        writes[0] = writes[1] = strix::state::kLaneWrites;
        pos[2] = slot[2] = UINT32_MAX;
        writes[2] = 0U;
        kv_q_cases::Buffer<Runtime, strix::state::SlotEntry> entry(2U);
        entry.get()[0] = {reinterpret_cast<std::uintptr_t>(batch_table.get()), 0U, 0U, blocks, 0U};
        entry.get()[1] = {reinterpret_cast<std::uintptr_t>(solo_table.get()), 0U, 0U, blocks, 0U};
        const dense::PreparedPagedStepLanes step{{pos, slot, writes, entry.get(), 1U, 2U, 3U},
            {0U, 0U}, batch_pages, slots, true};
        const auto copy_slot = [&](unsigned index) {
            for (const bool value : {false, true})
                std::memcpy(solo_pages.row(index, value, stride), batch_pages.row(index, value, stride), stride);
        };
        for (unsigned index = 0U; index < slots; ++index) copy_slot(index);
        bool identical = true;
        for (const bool cohort : {false, true}) {
            hipStream_t stream{};
            hipGraph_t graph{};
            hipGraphExec_t executable{};
            Runtime::check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            Runtime::check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            const unsigned count = cohort ? 2U : 1U;
            const auto prepared = image(first, cohort ? 3U : 1U, 0U, a.get());
            if (cohort) {
                Runtime::check(dense::append_prepared_paged_step_lanes<PreparedPolicy>(1U, window, extent,
                    prepared, step, form, zero.get(), failure.get(), stream, workspace));
            } else {
                Runtime::check(dense::append_prepared_paged_rows<PreparedPolicy, true>(1U, window, extent,
                    prepared, cache, batch_pages, form, failure.get(), stream, workspace,
                    dense::lane_key_splits(first, window), pos));
            }
            Runtime::check(hipStreamEndCapture(stream, &graph));
            Runtime::check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0U));
            for (unsigned repeat = 0U; repeat < 2U; ++repeat) {
                const unsigned at = first + repeat * grouped::page_rows;
                pos[0] = at;
                pos[1] = at + 1U;
                slot[0] = slot[1] = cohort ? repeat : 0U;
                const auto eager_pages = slot[0] == 0U ? solo_pages : batch_pages;
                std::fill_n(a.get() + 2U * width, width, -99.0F);
                Runtime::check(hipGraphLaunch(executable, stream));
                Runtime::check(hipStreamSynchronize(stream));
                for (unsigned row = 0U; row < count; ++row)
                    append(image(at + row, 1U, row, b.get()), eager_pages);
                Runtime::synchronize();
                identical = identical && *failure.get() == 0U &&
                    std::memcmp(a.get(), b.get(), count * width * sizeof(float)) == 0;
                if (cohort)
                    identical = identical && std::all_of(a.get() + 2U * width, a.get() + 3U * width,
                                                         [](float value) { return value == 0.0F; });
                for (unsigned row = 0U; row < slots; ++row)
                    for (const bool value : {false, true})
                        identical = identical && std::memcmp(batch_pages.row(row, value, stride),
                            solo_pages.row(row, value, stride), stride) == 0;
            }
            Runtime::check(hipGraphExecDestroy(executable));
            Runtime::check(hipGraphDestroy(graph));
            Runtime::check(hipStreamDestroy(stream));
        }
        if (!identical) return false;
        std::puts("prepared paged single-row and cohort graphs replay at new positions and slots OK");
    }
    const auto name = strix::kv::name(form);
    std::printf("prepared paged %.*s prefill and %u-row ring wrap OK\n",
                static_cast<int>(name.size()), name.data(), decode_rows);
    if (bench) {
        constexpr unsigned repeats = 32U;
        hipEvent_t start{}, stop{};
        Runtime::check(hipEventCreate(&start));
        Runtime::check(hipEventCreate(&stop));
        const auto measure = [&](auto run) {
            run();
            Runtime::check(hipEventRecord(start, nullptr));
            for (unsigned i = 0U; i < repeats; ++i) run();
            Runtime::check(hipEventRecord(stop, nullptr));
            Runtime::check(hipEventSynchronize(stop));
            float ms = 0.0F;
            Runtime::check(hipEventElapsedTime(&ms, start, stop));
            return static_cast<double>(ms) * 1000.0 / repeats;
        };
        std::printf("prepared paged %.*s: %.3f us / %u rows, window %u\n",
                    static_cast<int>(name.size()), name.data(), measure(batch), decode_rows, window);
        if (form == strix::kv::Form::bf16) {
            std::array<dense::PreparedBf16Lane, 16U> linear{};
            for (unsigned i = 0U; i < linear.size(); ++i)
                linear[i] = {cache.keys, cache.values, first + i, slots, 1U};
            for (const unsigned rows : {1U, 8U, 16U}) {
                const auto paged_run = [&] {
                    Runtime::check(dense::append_prepared_paged_lanes<PreparedPolicy, true>(1U, window, extent,
                        image(0U, rows, 0U, a.get()), cache, std::span(lanes).first(rows), form,
                        failure.get(), nullptr, workspace));
                };
                const auto linear_run = [&] {
                    Runtime::check(dense::append_prepared_bf16_lanes<PreparedPolicy>(1U, window, extent,
                        image(0U, rows, 0U, b.get()), std::span(linear).first(rows), zero.get(),
                        failure.get(), nullptr, workspace));
                };
                const auto la = measure(linear_run), pa = measure(paged_run);
                const auto pb = measure(paged_run), lb = measure(linear_run);
                std::printf("prepared BF16 %u rows, window %u: linear %.3f/%.3f us, paged %.3f/%.3f us\n",
                            rows, window, la, lb, pa, pb);
            }
        }
        Runtime::check(hipEventDestroy(start));
        Runtime::check(hipEventDestroy(stop));
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
    hipDeviceProp_t props{};
    Runtime::check(hipGetDeviceProperties(&props, 0));
    const auto caps = lp::capabilities(lp::device_for_gfx(props.gcnArchName));
    const bool native = strix::attn_core::kv_q_read::supports_native(caps, lp::MatrixClass::iu8) &&
                        props.warpSize == 32;
    if (argc == 2 && std::strcmp(argv[1], "--bench-int8") == 0) {
        if (!native) return 77;
        kv_q_cases::benchmark_token_int8<Runtime>(lp::MatrixClass::iu8);
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--paged-store") == 0)
        return props.warpSize != 32 ? 77 : (paged_store_fixture::run<Runtime>() ? 0 : 1);
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench-prepared-paged") == 0;
    if (bench && !native) return 77;
    if (native) {
        using strix::kv::Form;
        if (!bench && !paged_store_fixture::run<Runtime>()) return 1;
        for (const auto form : {Form::bf16, Form::e4m3_e8m0_g32, Form::int8_token, Form::int4_g16,
                                Form::nvfp4_g16_row, Form::nvfp4_g16_paged}) {
            if (!prepared_row_pages(form, bench)) {
                std::fprintf(stderr, "prepared page fixture differs for %s\n", strix::kv::name(form).data());
                return 1;
            }
        }
        if (!prepared_row_pages(Form::bf16, false, 509U)) {
            std::fputs("prepared BF16 pages differ at an unaligned ring wrap\n", stderr);
            return 1;
        }
        for (const auto form : {Form::int4_g16, Form::nvfp4_g16_paged}) {
            if (!prepared_row_pages(form, false, 1085U, 1022U)) {
                std::fprintf(stderr, "prepared pages differ at split ring wrap for %s\n", strix::kv::name(form).data());
                return 1;
            }
        }
    }
    const bool pass =
        kv_q_cases::exercise<Runtime>(lp::kv_q::fp16, lp::MatrixClass::fp16, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::int8_token, lp::MatrixClass::iu8, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::int8_g16, lp::MatrixClass::iu8, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::int4_g16, lp::MatrixClass::iu4, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::fp8_token, lp::MatrixClass::fp8_e4m3, false) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::nvfp4, lp::MatrixClass::nvfp4, false);
    return pass ? 0 : 1;
}
