#include "strix/env_flags.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/q6p_registry.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace strix::q6p {
namespace {
struct Registry {
    std::shared_mutex mutex;
    std::unordered_map<const void*, Tensor> tensors;
    std::atomic<std::uint64_t> hits{0};
};
Registry& registry() {
    static Registry instance;
    return instance;
}

// Byte offset of block b (of cols / 32) inside a row: chunk start and the block's
// qs, qh and d offsets within that chunk.
struct BlockOffsets {
    std::uint64_t qs, qh, d;
};
BlockOffsets block_offsets(std::uint64_t cols, std::uint64_t b) {
    const std::uint64_t chunk = b / 8U, in = b % 8U, n = cols - 256U * chunk < 256U ? cols - 256U * chunk : 256U;
    const std::uint64_t at = 208U * chunk;
    return {at + 16U * in, at + n / 2U + 8U * in, at + n / 2U + n / 4U + 2U * in};
}
}  // namespace

void register_tensor(const void* original_address, const Tensor& tensor) {
    auto& r = registry();
    const std::unique_lock lock(r.mutex);
    r.tensors[original_address] = tensor;
}

void unregister_tensor(const void* original_address, const unsigned char* copy_address) noexcept {
    auto& r = registry();
    const std::unique_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it != r.tensors.end() && it->second.base == copy_address) r.tensors.erase(it);
}

void clear() noexcept {
    auto& r = registry();
    const std::unique_lock lock(r.mutex);
    r.tensors.clear();
}

const Tensor* find(const void* original_address) noexcept {
    if (!kernels_enabled()) return nullptr;
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it == r.tensors.end()) return nullptr;
    r.hits.fetch_add(1U, std::memory_order_relaxed);
    return &it->second;
}

bool registered(const void* original_address) noexcept {
    if (!kernels_enabled()) return false;
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    return r.tensors.contains(original_address);
}

std::uint64_t hits() noexcept { return registry().hits.load(std::memory_order_relaxed); }

bool kernels_enabled() noexcept {
    static const bool enabled = strix::envcfg::flag("STRIX_Q6P", true);
    return enabled;
}

std::uint64_t registered_count() noexcept {
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    return r.tensors.size();
}

namespace {
std::atomic<bool> derived_admitted{false};
unsigned char derived_identity[32]{};
}  // namespace
void admit_derived_content(const unsigned char (&identity)[32]) noexcept {
    std::memcpy(derived_identity, identity, 32U);
    derived_admitted.store(true, std::memory_order_release);
}
bool derived_content_admitted(const unsigned char* identity) noexcept {
    return derived_admitted.load(std::memory_order_acquire) && std::memcmp(derived_identity, identity, 32U) == 0;
}

bool to_q6p32(const unsigned char* q8, std::uint64_t rows, std::uint64_t cols, unsigned char* out) {
    const std::uint64_t blocks = cols / 32U, row_bytes = blocks * 26U;
    for (std::uint64_t r = 0; r < rows; ++r)
        for (std::uint64_t b = 0; b < blocks; ++b) {
            const unsigned char* block = q8 + (r * blocks + b) * 34U;
            unsigned char c[32];
            for (unsigned e = 0; e < 32U; ++e) {
                const int q = static_cast<signed char>(block[2U + e]);
                if (q < -32 || q > 31) return false;
                c[e] = static_cast<unsigned char>(q + 32);
            }
            const auto o = block_offsets(cols, b);
            unsigned char* row = out + r * row_bytes;
            for (unsigned k = 0; k < 4U; ++k)
                for (unsigned i = 0; i < 4U; ++i)
                    row[o.qs + 4U * k + i] = static_cast<unsigned char>((c[8U * k + i] & 0x0fU) | (c[8U * k + 4U + i] & 0x0fU) << 4U);
            for (unsigned j = 0; j < 2U; ++j)
                for (unsigned i = 0; i < 4U; ++i) {
                    unsigned v = 0;
                    for (unsigned f = 0; f < 4U; ++f) v |= ((c[16U * j + 4U * f + i] >> 4U) & 3U) << (2U * f);
                    row[o.qh + 4U * j + i] = static_cast<unsigned char>(v);
                }
            row[o.d] = block[0];
            row[o.d + 1U] = block[1];
        }
    return true;
}

void to_q8_0(const unsigned char* q6, std::uint64_t rows, std::uint64_t cols, unsigned char* out) {
    const std::uint64_t blocks = cols / 32U, row_bytes = blocks * 26U;
    for (std::uint64_t r = 0; r < rows; ++r)
        for (std::uint64_t b = 0; b < blocks; ++b) {
            const auto o = block_offsets(cols, b);
            const unsigned char* row = q6 + r * row_bytes;
            unsigned char* block = out + (r * blocks + b) * 34U;
            block[0] = row[o.d];
            block[1] = row[o.d + 1U];
            for (unsigned e = 0; e < 32U; ++e) {
                const unsigned k = e / 8U, i = e % 4U, upper = (e % 8U) >= 4U ? 4U : 0U;
                const unsigned lo = (row[o.qs + 4U * k + i] >> upper) & 0x0fU;
                const unsigned hi = (row[o.qh + 4U * (e / 16U) + i] >> (2U * ((e % 16U) / 4U))) & 3U;
                block[2U + e] = static_cast<unsigned char>(static_cast<signed char>(static_cast<int>(lo | hi << 4U) - 32));
            }
        }
}

namespace {
// One Q8_0 block -> one Q8_0 block with codes in [-32, 31] (requantize_q8_0_q6p32's rule).
void requant_block(const unsigned char* in, unsigned char* out, RequantStats& stats) {
    namespace fb = ::strix::numeric::f16_bits;
    std::memcpy(out, in, 34U);
    std::uint16_t bits = 0;
    std::memcpy(&bits, in, 2U);
    const double d = static_cast<double>(fb::f16_bits_to_f32(bits));
    int amax = 0;
    bool fits = true;
    double value[32];
    for (unsigned e = 0; e < 32U; ++e) {
        const int q = static_cast<signed char>(in[2U + e]);
        fits = fits && q >= -32 && q <= 31;
        amax = std::max(amax, q < 0 ? -q : q);
        value[e] = d * q;
        stats.energy += value[e] * value[e];
    }
    ++stats.blocks;
    if (fits) {
        ++stats.exact_blocks;
        return;
    }
    double best = 0.0;
    bool found = false;
    signed char codes[32]{};
    for (const double k : requant_steps) {
        const std::uint16_t s = fb::f32_to_f16_bits(static_cast<float>(d * amax / k));
        const double ds = static_cast<double>(fb::f16_bits_to_f32(s));
        if (ds == 0.0 || !std::isfinite(ds)) continue;
        double error = 0.0;
        signed char trial[32];
        for (unsigned e = 0; e < 32U; ++e) {
            const long c = std::clamp(std::lround(value[e] / ds), -32L, 31L);
            trial[e] = static_cast<signed char>(c);
            const double diff = value[e] - ds * static_cast<double>(c);
            error += diff * diff;
        }
        if (!found || error < best) {
            found = true;
            best = error;
            std::memcpy(codes, trial, 32U);
            std::memcpy(out, &s, 2U);
        }
    }
    if (!found) {  // zero (or non-finite) scale: the values are d * 0 whatever the codes; keep the scale, zero codes
        for (unsigned e = 0; e < 32U; ++e) best += value[e] * value[e];
    }
    std::memcpy(out + 2U, codes, 32U);
    stats.error += best;
}
}  // namespace

RequantStats requantize_q8_0_q6p32(const unsigned char* q8, std::uint64_t rows, std::uint64_t cols, unsigned char* out,
                                   unsigned threads) {
    if (cols % 32U != 0U) throw std::invalid_argument("q6p requantize: width is not a multiple of 32");
    constexpr std::uint64_t kChunk = 64U;  // rows per work item; statistics are summed in chunk order
    const std::uint64_t blocks = cols / 32U, chunks = (rows + kChunk - 1U) / kChunk;
    std::vector<RequantStats> parts(chunks);
    std::atomic<std::uint64_t> next{0};
    std::atomic<bool> ok{true};
    const auto work = [&] {
        std::vector<unsigned char> local(kChunk * blocks * 34U);
        for (std::uint64_t c = next++; c < chunks; c = next++) {
            const std::uint64_t r0 = c * kChunk, n = std::min(kChunk, rows - r0);
            for (std::uint64_t i = 0; i < n * blocks; ++i)
                requant_block(q8 + (r0 * blocks + i) * 34U, local.data() + i * 34U, parts[c]);
            if (!to_q6p32(local.data(), n, cols, out + r0 * blocks * 26U)) ok = false;
        }
    };
    if (threads == 0U) threads = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    threads = static_cast<unsigned>(std::min<std::uint64_t>(threads, std::max<std::uint64_t>(chunks, 1U)));
    if (threads <= 1U) work();
    else {
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t) pool.emplace_back(work);
        for (auto& t : pool) t.join();
    }
    if (!ok) throw std::logic_error("q6p requantize: a requantized code left [-32, 31]");
    RequantStats total;
    for (const auto& p : parts) {
        total.blocks += p.blocks;
        total.exact_blocks += p.exact_blocks;
        total.error += p.error;
        total.energy += p.energy;
    }
    return total;
}

namespace iu4 {
namespace {
struct Registry {
    std::shared_mutex mutex;
    std::unordered_map<const void*, std::shared_ptr<const Tensor>> tensors;
    std::atomic<std::uint64_t> count{0}, hits{0};
};
Registry& registry() {
    static Registry instance;
    return instance;
}
}  // namespace
void register_tensor(const void* original_address, const Tensor& tensor) {
    if (!tensor.backing) throw std::invalid_argument("onfly INT4 registration requires a backing lease");
    auto snapshot = std::make_shared<const Tensor>(tensor);
    auto& r = registry();
    {
        const std::unique_lock lock(r.mutex);
        r.tensors[original_address].swap(snapshot);
        r.count.store(r.tensors.size(), std::memory_order_release);
    } // Release retired backing outside the registry lock.
}
void unregister_tensor(const void* original_address, const unsigned char* copy_address) noexcept {
    std::shared_ptr<const Tensor> retired;
    auto& r = registry();
    const std::unique_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it != r.tensors.end() && it->second->base == copy_address) {
        retired = std::move(it->second);
        r.tensors.erase(it);
    }
    r.count.store(r.tensors.size(), std::memory_order_release);
}
std::shared_ptr<const Tensor> find(const void* original_address) noexcept {
    auto& r = registry();
    if (!r.count.load(std::memory_order_acquire)) return nullptr;
    const std::shared_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it == r.tensors.end()) return nullptr;
    r.hits.fetch_add(1U, std::memory_order_relaxed);
    return it->second;
}
std::uint64_t count() noexcept { return registry().count.load(std::memory_order_acquire); }
std::uint64_t hits() noexcept { return registry().hits.load(std::memory_order_relaxed); }

namespace {
struct Tap {
    std::mutex mutex;
    std::atomic<bool> active{false};
    std::string dir;
    std::unordered_map<const void*, std::uint32_t> ids;
    std::map<std::uint32_t, std::FILE*> files;
    std::FILE* index = nullptr;
    std::FILE* sites = nullptr;
};
Tap& tap() {
    static Tap instance;
    return instance;
}
std::FILE* open_or_throw(const std::string& path, const char* mode) {
    std::FILE* f = std::fopen(path.c_str(), mode);
    if (!f) throw std::runtime_error("IU4 calibration tap: cannot open " + path);
    return f;
}
}  // namespace
void tap_open(const std::string& dir) {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    if (t.active.load()) throw std::invalid_argument("IU4 calibration tap already open");
    std::filesystem::create_directories(dir);
    if (std::filesystem::exists(std::filesystem::path(dir) / "index.tsv"))
        throw std::invalid_argument("IU4 calibration tap: " + dir + " already holds a capture (use a new directory)");
    t.dir = dir;
    t.index = open_or_throw(dir + "/index.tsv", "w");
    t.sites = open_or_throw(dir + "/sites.tsv", "w");
    t.active.store(true, std::memory_order_release);
}
bool tap_active() noexcept { return tap().active.load(std::memory_order_acquire); }
std::uint32_t tap_name(const void* original_address, std::string_view name, std::uint32_t outputs, std::uint32_t inputs) {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    if (!t.active.load()) return kNoTap;
    const auto id = static_cast<std::uint32_t>(t.ids.size());
    if (!t.ids.emplace(original_address, id).second) return t.ids.at(original_address);
    std::fprintf(t.index, "%u\t%.*s\t%u\t%u\n", id, static_cast<int>(name.size()), name.data(), outputs, inputs);
    std::fflush(t.index);
    return id;
}
std::uint32_t tap_id(const void* original_address) noexcept {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    const auto it = t.ids.find(original_address);
    return it == t.ids.end() ? kNoTap : it->second;
}
void tap_append(std::span<const std::uint32_t> segment_ids, std::uint32_t width, const float* rows, std::uint32_t count) {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    if (!t.active.load() || segment_ids.empty()) return;
    auto& file = t.files[segment_ids.front()];
    if (!file) {
        file = open_or_throw(t.dir + "/in-" + std::to_string(segment_ids.front()) + ".f32", "wb");
        std::fprintf(t.sites, "%u", segment_ids.front());
        for (const auto id : segment_ids.subspan(1)) std::fprintf(t.sites, "\t%u", id);
        std::fprintf(t.sites, "\t# width %u\n", width);
        std::fflush(t.sites);
    }
    if (std::fwrite(rows, sizeof(float) * width, count, file) != count)
        throw std::runtime_error("IU4 calibration tap: short write in " + t.dir);
}
}  // namespace iu4

}  // namespace strix::q6p
