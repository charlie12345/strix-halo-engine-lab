// Route-table path of pair seam pieces (include/strix/pair/piece_routes.hpp, dist::route_index): the link receipt names
// the path each routed piece took, so a table that sends full seam pieces over the host is read as that choice.
#include "strix/pair/piece_routes.hpp"
#include "strix/pair/pipe.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}
}  // namespace

int main() {
    using namespace strix;
    using dist::Route;
    using dist::RoutePath;
    constexpr std::size_t piece = pair::seam_piece_bytes;
    // The default table of a link with host streams and a 16 MiB host capacity (Communicator::configure_routes,
    // "table"): eager sizes on the host, two rings up to 1 MiB, the host path up to the capacity, mixed beyond it.
    const std::vector<Route> table{{65536U, false, 0U, 0U}, {1048576U, true, 2U, 0U}, {piece, false, 0U, 0U}, {SIZE_MAX, true, 4U, 35U}};
    check(dist::route_index(table, 1U) == 0U && dist::route_index(table, 65536U) == 0U, "eager sizes take the first row");
    check(dist::route_index(table, 65537U) == 1U && dist::route_index(table, 1048576U) == 1U, "the device band is inclusive");
    check(dist::route_index(table, 1048577U) == 2U && dist::route_index(table, piece) == 2U, "a full seam piece is in the host band");
    check(dist::route_index(table, piece + 1U) == 3U, "sizes above the host capacity take the last row");
    check(pair::piece_route(table, piece) == RoutePath::host, "a full 16 MiB seam piece takes the host route under the default table");
    check(pair::piece_route(table, 131072U) == RoutePath::device, "a 128 KiB tail piece takes the device route");
    check(pair::piece_route(table, piece + 64U) == RoutePath::mixed, "above the host capacity the route is mixed");
    // The last row covers every size even when its bound is finite; an empty table is the host path.
    const std::vector<Route> bounded{{4096U, false, 0U, 0U}, {8192U, true, 1U, 0U}};
    check(dist::route_index(bounded, std::size_t{1} << 20U) == 1U, "the last row covers larger sizes");
    check(pair::piece_route({}, piece) == RoutePath::host, "no table: host path");
    // A table of device streams only moves the full piece on the rings.
    const std::vector<Route> device_only{{32768U, true, 1U, 0U}, {262144U, true, 2U, 0U}, {SIZE_MAX, true, 4U, 0U}};
    check(pair::piece_route(device_only, piece) == RoutePath::device, "device-only table moves the full piece on the rings");
    static_assert(dist::route_path(Route{1U, false, 0U, 0U}) == RoutePath::host);
    static_assert(dist::route_path(Route{1U, true, 2U, 0U}) == RoutePath::device);
    static_assert(dist::route_path(Route{1U, true, 2U, 35U}) == RoutePath::mixed);

    // A frame of 4,096 rows at 20,496 bytes per row: five full pieces and a tail of exactly the eager size, which the
    // link leaves to the pipe's own send. A frame of 8,192 rows has ten full pieces and a 128 KiB tail on the rings.
    pair::PieceRouteCounts counts;
    constexpr std::size_t eager = 65536U;
    for (const std::size_t rows : {std::size_t{4096U}, std::size_t{8192U}}) {
        const std::size_t frame = rows * 20496U;
        for (std::size_t offset = 0; offset < frame; offset += piece) {
            const auto bytes = frame - offset < piece ? frame - offset : piece;
            if (bytes > eager) counts.add(pair::piece_route(table, bytes), bytes);
        }
    }
    check(counts.pieces(RoutePath::host) == 15U && counts.bytes(RoutePath::host) == 15U * piece, "full pieces counted on the host route");
    check(counts.pieces(RoutePath::device) == 1U && counts.bytes(RoutePath::device) == 131072U, "only the 128 KiB tail is on the rings");
    check(counts.pieces(RoutePath::mixed) == 0U, "no mixed piece");
    check(counts.text() == "host-route-pieces=15 host-route-bytes=251658240 gpu-route-pieces=1 gpu-route-bytes=131072 "
                           "mix-route-pieces=0 mix-route-bytes=0", "receipt text");
    std::puts("pair piece routes: ok");
    return 0;
}
