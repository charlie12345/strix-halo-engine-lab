#pragma once

#include "strix/dist/transport.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/lockstep.hpp"

namespace strix::pair::layers {

// Layer-split payloads inside a replicated cohort call. The cohort protocol
// already establishes the row order and geometry. Transfers preserve every
// input byte and reuse the layer pipeline's bounded, verified bulk framing.
class CohortLayers {
public:
    explicit CohortLayers(dist::Transport& transport)
        : transport_(transport), link_(link_of(transport)) {}

    void send(std::span<const std::byte> bytes) {
        if (transport_.verifies_delivery()) {
            send_chunked(link_, bytes);
            return;
        }
        const std::uint64_t header[5] = {kMagic, ++message_, bytes.size(), checksum(bytes), 0};
        (void)send_verified(link_, header, bytes, link_chunk_bytes);
    }

    void receive(std::span<std::byte> bytes) {
        if (transport_.verifies_delivery()) {
            receive_chunked(link_, bytes);
            return;
        }
        const auto message = ++message_;
        std::uint64_t header[5]{};
        (void)receive_verified(link_, header, staging_, kMagic, checksum, link_chunk_bytes, "cohort layer seam",
                               [&](const auto& h) {
                                   if (h[1] != message || h[2] != bytes.size())
                                       throw ProtocolError("cohort layer seam: unexpected round or size");
                               });
        std::ranges::copy(staging_, bytes.begin());
    }

    // The first stage exports the residual. The final stage returns the
    // packed picks, and sends raw logits only when the scheduler asks.
    template <class Forward, class Export, class Import>
    void forward(bool head, std::span<float> hidden, std::span<std::uint32_t> picks,
                 Forward&& run, Export&& save, Import&& load) {
        if (!head) {
            run();
            save(hidden.data());
            send(std::as_bytes(hidden));
            receive(std::as_writable_bytes(picks));
        } else {
            receive(std::as_writable_bytes(hidden));
            load(hidden.data());
            run();
            send(std::as_bytes(picks));
        }
    }

    template <class Read>
    void read_scores(bool head, std::span<float> scores, Read&& read) {
        if (head) {
            read();
            send(std::as_bytes(scores));
        } else {
            receive(std::as_writable_bytes(scores));
        }
    }

private:
    static constexpr std::uint64_t kMagic = 0x434f484f52544c59ULL;
    static std::uint32_t checksum(std::span<const std::byte> bytes) {
        SeamCrc crc;
        crc.update(bytes);
        return crc.value();
    }

    dist::Transport& transport_;
    Link link_;
    std::uint64_t message_ = 0;
    std::vector<std::byte> staging_;
};

}  // namespace strix::pair::layers
