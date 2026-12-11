#pragma once
// Which path the seam pieces of a pair link took, by the communicator's route table (dist::Route).
//
// A device link (pair::DeviceLink) hands every piece above its eager size to dist::Communicator::transfer(), and the
// route table then decides the path: the host transport, the device exchange, or a host head with a device tail. The
// device exchange counts only its own share, so a table that sends a size class over the host leaves those counters at
// zero although every piece was delivered. This record names the path of each routed piece, so the link receipt states
// where the bytes went instead of leaving zero device counters to be read as a link that never engaged.
#include "strix/dist/communicator.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace strix::pair {

// The path of a routed piece of `bytes` under `routes` (an empty table: the host path).
[[nodiscard]] constexpr dist::RoutePath piece_route(std::span<const dist::Route> routes, std::size_t bytes) noexcept {
    return routes.empty() ? dist::RoutePath::host : dist::route_path(routes[dist::route_index(routes, bytes)]);
}

// Pieces and bytes per path. A link may route both directions from two pipe workers, so the counters are atomic.
class PieceRouteCounts {
public:
    void add(dist::RoutePath path, std::size_t bytes) noexcept {
        const auto at = static_cast<std::size_t>(path);
        pieces_[at].fetch_add(1U, std::memory_order_relaxed);
        bytes_[at].fetch_add(bytes, std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t pieces(dist::RoutePath path) const noexcept {
        return pieces_[static_cast<std::size_t>(path)].load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t bytes(dist::RoutePath path) const noexcept {
        return bytes_[static_cast<std::size_t>(path)].load(std::memory_order_relaxed);
    }
    // "host-route-pieces=N host-route-bytes=B gpu-route-pieces=N gpu-route-bytes=B mix-route-pieces=N mix-route-bytes=B"
    [[nodiscard]] std::string text() const {
        std::string out;
        for (const auto path : {dist::RoutePath::host, dist::RoutePath::device, dist::RoutePath::mixed}) {
            const std::string name = dist::route_path_name(path);
            if (!out.empty()) out += ' ';
            out += name + "-route-pieces=" + std::to_string(pieces(path)) + ' ' + name + "-route-bytes=" + std::to_string(bytes(path));
        }
        return out;
    }

private:
    std::array<std::atomic<std::uint64_t>, 3> pieces_{}, bytes_{};
};

}  // namespace strix::pair
