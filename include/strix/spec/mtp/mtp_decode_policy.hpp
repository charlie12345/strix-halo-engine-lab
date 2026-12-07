#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::spec {

struct MtpDecodePolicy {
    std::optional<float> confidence_cut;
    std::uint32_t proposal_vocabulary_rows = 0;
    bool proposal_q4_0 = false;
    bool group_by_depth = false;
    bool require_width_identity = false;
};

// The declaration belongs to a particular model. A zero lane count means
// the request's serving regime is unknown at startup.
[[nodiscard]] MtpDecodePolicy mtp_decode_policy(std::string_view declaration, std::string_view device,
    std::uint32_t lanes, bool greedy, bool requested);

// The built-in declaration for the loaded model, or empty for an unbound model.
[[nodiscard]] std::string_view mtp_decode_declaration(std::string_view model) noexcept;

// Compatibility for callers that explicitly bind the Flash Next declaration.
[[nodiscard]] MtpDecodePolicy flash_mtp_decode_policy(std::string_view device, std::uint32_t lanes,
    bool greedy, bool requested);

// Copies at most cap distinct, in-range proposal IDs in ranking order.
// The returned IDs are a map into the target vocabulary, not a replacement for it.
[[nodiscard]] std::vector<std::uint32_t> mtp_proposal_vocabulary(std::span<const std::uint32_t> ranked,
    std::uint32_t vocabulary, std::uint32_t cap);

inline constexpr std::string_view mtp_verify_proof_schema = "strix-mtp-verify-width-v1";
using MtpVerifyWidthProof = std::array<std::string, 2>;  // widths 4 and 8, independently

[[nodiscard]] MtpVerifyWidthProof read_mtp_verify_width_proof(const char* path);
[[nodiscard]] bool mtp_verify_width_admitted(std::uint32_t rows, std::string_view identity,
    const MtpVerifyWidthProof& proof) noexcept;

}  // namespace strix::spec
