#pragma once
#include "strix/qwen_prefill_pair.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/pair/handshake.hpp"
#include "strix/pair/prefill_frame_plan.hpp"
#include "strix/levers.hpp"
#include "../src/xport/pair_device_link.hpp"
#include "qwen_pair_control.hpp"
#include <cstdlib>
#include "strix/levers.hpp"

namespace strix::qwen_pp {
// Qwen's pair link: the shared pair::DeviceLink (control on the host transport, seam pieces one way on the device
// route with device CRC) opened from this engine's transport setting.
class PairTransport final : public pair::DeviceLink {
public:
    static std::unique_ptr<dist::Transport> open_control(unsigned rank) { return open(rank, nullptr, true).host; }
    explicit PairTransport(unsigned rank, const char* transport = nullptr) : pair::DeviceLink(rank, 0x51575050ULL /* "QWPP" */, open(rank, transport), "qwen-pair") {}
    // A link the deployment handshake already opened (it exchanged measured
    // facts and plan IDs on it): keep using it, host path only.
    explicit PairTransport(std::unique_ptr<dist::Transport> link) : pair::DeviceLink(std::move(link), "qwen-pair") {}
    void agree_prefill(unsigned rank, PairGeometry geometry, pair::StageCut cut,
                       const pair::PrefillFramePlan& frames, std::span<const std::uint32_t> tokens,
                       const ModelContentIdentity& model, std::uint64_t state_layout, std::uint64_t execution,
                       std::uint64_t kernels, std::uint64_t drafter = 0U) {
        pair::PairHello hello;
        hello.protocol = 0x51575046U; // QWPF, fixed native tiles
        hello.rank = rank;
        hello.model_sha256 = model.bytes;
        hello.profile = kernels;
        hello.route = execution;
        constexpr std::string_view fields[] = {"stage cut", "layer count", "seam row bytes", "frame count",
            "frame plan", "prompt IDs", "state layout", "drafter binding"};
        hello.contract = {cut.wire(), geometry.layers, geometry.seam.row_bytes(), frames.units, frames.identity,
            token_hash(tokens), state_layout, drafter};
        (void)pair::exchange_hello(hello, [&](auto out, auto in) { exchange_control(out, in); }, fields);
    }
private:
    static dist::OpenedTransport open(unsigned rank, const char* transport, bool host_only = false) {
        dist::OpenTransportOptions options;
        options.usb.rank = rank;
        options.spellings = {"usb4auto", "usb4gpu", "usb4-auto", false, false, false};
        const char* value = transport ? transport : ::strix::levers::raw("STRIX_QWEN_PF_PIPE_TRANSPORT");
        // Unset on a USB4 pair: the striped host path (usb4auto), the route of the two-node device receipt and the
        // default the deployment and resident bindings already resolve; --transport usb4gpu selects the device exchange.
        std::string spec = value ? value : "usb4auto";
        if (host_only && spec == "usb4gpu") spec = "usb4auto";
        if (spec == "tcp") {
            const char* peer = ::strix::levers::raw("STRIX_QWEN_PF_PIPE_PEER");
            if (rank == 1U && !peer) throw std::invalid_argument("pair prefill TCP rank 1 requires --peer HOST (port 29872)");
            spec = rank == 0U ? "tcp-listen:29872" : "tcp-connect:" + std::string(peer) + ":29872";
            options.spellings.tcp = true;
            options.usb.timeout = std::chrono::milliseconds(120000);
        }
        return dist::open_transport(spec, options);
    }
};
inline std::unique_ptr<dist::Transport> open_pair_control(unsigned rank) { return PairTransport::open_control(rank); }
} // namespace strix::qwen_pp
