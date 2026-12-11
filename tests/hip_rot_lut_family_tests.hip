// HIP fixture of the device half of the model-family rot-lut binding (strix/hip_rot_lut_family.hpp), no model: a
// synthetic pack (rot_lut_family_fixture.cpp, host coder) is bound through the family contract and uploaded.
//   upload     only the stage classes the family consumes are resident; a declined class has no view
//   experts    BANK#EXPERT entries resolve by bank and index; a wrong row count or index has no view
//   decode     project_rows == pack_a8 + integer of the shared launcher called directly, bit for bit (M = 1, 3, 17)
//   prefill    project_prefill == pack_f16 + tile_f16 of the shared launcher called directly, bit for bit
//   contract   an empty view, zero rows, more than 64 decode rows or a null pointer return hipErrorInvalidValue
// The launcher's own arithmetic is qualified by its parity suite (hip_rot_lut_g32_parity_tests.hip); this fixture
// checks that the family hook adds nothing to it. Prints one PASS / FAIL line; exit 0 only on PASS.
#include "rot_lut_family_fixture.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_rot_lut_family.hpp"
#include "strix/hip_rot_lut_launcher.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace fam = strix::weight::rot_lut::family;
namespace dev = strix::hip_rot_lut;
using strix::hip_check;

int g_failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

template <class T> struct Mirror {
    T* device = nullptr;
    std::vector<T> host;
    explicit Mirror(std::size_t n) : host(n) {
        hip_check(hipMalloc(&device, std::max<std::size_t>(1U, n) * sizeof(T)), "hipMalloc");
    }
    Mirror(const Mirror&) = delete;
    Mirror& operator=(const Mirror&) = delete;
    ~Mirror() { static_cast<void>(hipFree(device)); }
    void up() { hip_check(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload"); }
    void down() { hip_check(hipMemcpy(host.data(), device, host.size() * sizeof(T), hipMemcpyDeviceToHost), "download"); }
};

// The decode and prefill calls of one matrix through the family hook against the shared launcher called directly.
void check_matrix(const dev::MatrixView& view, const char* what) {
    check(view.rows != 0U, what);
    if (view.rows == 0U) return;
    const unsigned width = view.columns;
    for (const unsigned rows : {1U, 3U, 17U}) {
        Mirror<float> input(std::size_t{rows} * width);
        std::mt19937 rng(rows * 131U + width);
        std::normal_distribution<float> dist(0.0F, 1.0F);
        for (auto& x : input.host) x = dist(rng);
        input.up();
        Mirror<std::uint32_t> codes(dev::a8_code_words(rows, width)), codes_direct(dev::a8_code_words(rows, width));
        Mirror<float> scales(dev::a8_scales(rows, width)), scales_direct(dev::a8_scales(rows, width));
        Mirror<float> out(std::size_t{rows} * view.rows), direct(std::size_t{rows} * view.rows);
        hip_check(dev::family::project_rows(view, input.device, rows, {codes.device, scales.device}, out.device, nullptr),
            "project_rows");
        hip_check(dev::pack_a8(input.device, rows, width, codes_direct.device, scales_direct.device, nullptr), "pack_a8");
        hip_check(dev::integer(view, codes_direct.device, scales_direct.device, rows, direct.device, nullptr), "integer");
        hip_check(hipDeviceSynchronize(), "synchronize");
        out.down();
        direct.down();
        check(std::memcmp(out.host.data(), direct.host.data(), out.host.size() * sizeof(float)) == 0,
            "project_rows == pack_a8 + integer, bit for bit");

        Mirror<std::uint16_t> packed(std::size_t{rows} * width), packed_direct(std::size_t{rows} * width);
        hip_check(dev::family::project_prefill(view, input.device, rows, packed.device, out.device, nullptr), "project_prefill");
        hip_check(dev::pack_f16(input.device, rows, width, packed_direct.device, nullptr), "pack_f16");
        hip_check(dev::tile_f16(view, packed_direct.device, rows, direct.device, nullptr), "tile_f16");
        hip_check(hipDeviceSynchronize(), "synchronize");
        out.down();
        direct.down();
        check(std::memcmp(out.host.data(), direct.host.data(), out.host.size() * sizeof(float)) == 0,
            "project_prefill == pack_f16 + tile_f16, bit for bit");
    }
}

void run(const std::string& dir) {
    const auto path = dir + "/family.pack";
    const auto fixture = strix::test::rot_lut_family::write_fixture_pack(path);
    const auto checkpoint = fixture.checkpoint;
    fam::Request request;
    request.family = "device-fixture";
    request.pack = path;
    request.tier = strix::profile::Name::fast;
    // The head and the routed experts have a stage form; the dense class is bound and declined.
    request.stage_forms = fam::stage_bit(fam::Stage::head) | fam::stage_bit(fam::Stage::moe);
    request.classify = [](std::string_view tensor) -> std::optional<fam::Stage> {
        if (tensor == "head.weight") return fam::Stage::head;
        if (tensor == "layer.0.up.weight") return fam::Stage::dense;
        if (tensor == "layer.0.bank.weight") return fam::Stage::moe;
        return std::nullopt;
    };
    std::ostringstream log;
    const auto binding = fam::bind_pack(request, checkpoint,
        [&](std::string_view tensor, wei::PackMatrixSource& out) {
            for (const auto& matrix : fixture.matrices)
                if (matrix.name == tensor) {
                    out = matrix.source();
                    return wei::Status{wei::Error::ok, {}};
                }
            return wei::Status{wei::Error::malformed, "no such tensor"};
        }, log);
    check(binding.enabled() && binding.matrices.size() == 4U, "the pack binds");

    check(dev::family::DevicePack::upload(fam::Binding{}).empty(), "a binding that is off uploads nothing");
    const auto pack = dev::family::DevicePack::upload(binding);
    check(pack.entries().size() == 3U && pack.device_bytes() != 0U && pack.tag() == binding.summary.tag,
        "only the consumed stage classes are resident");
    check(pack.view("layer.0.up.weight").rows == 0U, "a declined class has no view");
    check(pack.view("no.such").rows == 0U, "an unknown tensor has no view");
    const auto head_view = pack.view("head.weight");
    check(head_view.rows == 32U && head_view.columns == 256U, "the head view has the matrix geometry");
    const auto e0 = pack.expert("layer.0.bank.weight", 0U, 16U), e1 = pack.expert("layer.0.bank.weight", 1U, 16U);
    check(e0.rows == 16U && e1.rows == 16U && e0.columns == 256U, "expert entries resolve by bank and index");
    check(pack.expert("layer.0.bank.weight", 1U, 8U).rows == 0U, "an expert entry with another row count has no view");
    check(pack.expert("layer.0.bank.weight", 2U, 16U).rows == 0U, "an expert the pack does not hold has no view");

    check_matrix(head_view, "head view");
    check_matrix(e0, "expert 0 view");
    check_matrix(e1, "expert 1 view");

    // Argument contract.
    Mirror<float> input(256U), out(32U);
    Mirror<std::uint32_t> codes(dev::a8_code_words(1U, 256U));
    Mirror<float> scales(dev::a8_scales(1U, 256U));
    Mirror<std::uint16_t> packed(256U);
    const dev::family::DecodeScratch scratch{codes.device, scales.device};
    check(dev::family::project_rows({}, input.device, 1U, scratch, out.device, nullptr) == hipErrorInvalidValue &&
              dev::family::project_rows(head_view, input.device, 0U, scratch, out.device, nullptr) == hipErrorInvalidValue &&
              dev::family::project_rows(head_view, input.device, dev::kMaxRowsInteger + 1U, scratch, out.device, nullptr) ==
                  hipErrorInvalidValue &&
              dev::family::project_rows(head_view, nullptr, 1U, scratch, out.device, nullptr) == hipErrorInvalidValue &&
              dev::family::project_rows(head_view, input.device, 1U, {}, out.device, nullptr) == hipErrorInvalidValue &&
              dev::family::project_rows(head_view, input.device, 1U, scratch, nullptr, nullptr) == hipErrorInvalidValue,
        "project_rows refuses arguments outside its contract");
    check(dev::family::project_prefill({}, input.device, 1U, packed.device, out.device, nullptr) == hipErrorInvalidValue &&
              dev::family::project_prefill(head_view, input.device, 0U, packed.device, out.device, nullptr) == hipErrorInvalidValue &&
              dev::family::project_prefill(head_view, input.device, 1U, nullptr, out.device, nullptr) == hipErrorInvalidValue,
        "project_prefill refuses arguments outside its contract");
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("strix-hip-rot-lut-family-tests-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    try {
        run(dir.string());
    } catch (const std::exception& error) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: exception: %s\n", error.what());
    }
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::printf("%s hip_rot_lut_family_tests failures=%d\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
