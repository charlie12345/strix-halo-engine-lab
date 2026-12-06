#pragma once

#include "strix/ple_discard_safety.hpp"

#include <cstdint>
#include <span>

namespace strix {

class MappedModelFile;
struct ManifestTensor;
struct ModelManifest;
struct RuntimeTensorBinding;

inline constexpr char ple_paged_switch[] = "STRIX_PLE_PAGED";
inline constexpr unsigned ple_paged_max_readers = 64U;

[[nodiscard]] bool ple_paged_from(const char* value);
[[nodiscard]] bool ple_paged_enabled();
[[nodiscard]] const ManifestTensor& paged_ple_table(const ModelManifest& manifest);
struct PagedPleInterior { std::uint64_t offset, bytes; };
[[nodiscard]] PagedPleInterior paged_ple_interior(const ManifestTensor& table,
    std::uint64_t file_bytes, std::uint64_t page);

// Keep the checked GGUF mapping as the source, make its unregistered table
// interior random-access, and advise away the pages read by the model hash.
// The return value counts advised bytes. The kernel can retain clean pages.
[[nodiscard]] std::uint64_t prepare_paged_ple_table(const MappedModelFile& file,
    const ManifestTensor& table, const RuntimeTensorBinding& binding,
    std::span<const ple_reclaim::RegisteredBacking> registered);

}  // namespace strix
