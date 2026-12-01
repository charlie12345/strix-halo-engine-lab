#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2/inkling2_mini_moe_hip.hpp"
#include "mini_moe_device_fixture.hpp"

#include <cstdlib>
#include <utility>
#include <iostream>

namespace {

struct Hip {
    using MoeBackend = strix::inkling2::MiniHipMoeBackend;
    using Stream = hipStream_t;
    // A forwarding call keeps the launcher's defaulted trailing arguments (a function pointer would drop them).
    static hipError_t enqueue_resident(auto&&... args) {
        return strix::inkling2::enqueue_mini_hip_resident_moe(std::forward<decltype(args)>(args)...);
    }

    static void require(hipError_t status) {
        if (status == hipSuccess) return;
        std::cerr << hipGetErrorString(status) << '\n';
        std::exit(1);
    }
    static void* allocate(std::size_t bytes) {
        void* memory = nullptr;
        require(hipMallocManaged(&memory, bytes));
        return memory;
    }
    static Stream create_stream() {
        Stream stream{};
        require(hipStreamCreate(&stream));
        return stream;
    }
    static void sync(Stream stream) { require(hipStreamSynchronize(stream)); }
    static void destroy_stream(Stream stream) { require(hipStreamDestroy(stream)); }
    static void release(void* memory) { require(hipFree(memory)); }
};

}  // namespace

int main() {
    namespace fixture = strix::tests::mini_moe;
    constexpr auto format = strix::weight::microscaled::MatrixFormat::sp3;
    constexpr unsigned columns = strix::moe_core::microscaled_r1::detail::kGateColumns;
    const auto stream = Hip::create_stream();
    const bool sp3 = fixture::run_r1_dot<Hip, format, float, columns, 2U>(stream, fixture::kHiddenWidth) &&
                     fixture::run_r1_dot<Hip, format, std::uint16_t, 1U, 1U>(stream, fixture::kExpertWidth);
    constexpr auto affine4 = strix::weight::microscaled::MatrixFormat::affine4;
    const bool affine = fixture::run_r1_dot<Hip, affine4, float, columns, 2U>(stream, fixture::kHiddenWidth) &&
                        fixture::run_r1_dot<Hip, affine4, std::uint16_t, 1U, 1U>(stream, fixture::kExpertWidth);
    Hip::destroy_stream(stream);
    std::cout << "SP3 R1 gate_up/down " << (sp3 ? "PASS" : "FAIL") << '\n';
    std::cout << "Affine4 R1 gate_up/down " << (affine ? "PASS" : "FAIL") << '\n';
    return sp3 && affine ? fixture::verify<Hip>() : 1;
}
