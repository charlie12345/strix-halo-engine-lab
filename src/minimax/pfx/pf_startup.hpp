#pragma once

#include "minimax/pfx/pf_exchange.hpp"
#include "minimax/xfer/minimax_traits.hpp"
#include "strix/env_flags.hpp"

#include <memory>
#include <string_view>

namespace strix::minimax::pfx {

struct Startup {
    std::unique_ptr<Exchanger> exchanger;
    bool enabled = false;
};

inline Startup open(dist::Transport& transport, std::uint32_t rank, unsigned rows,
                    bool load_by_default, bool enable_by_default) {
    const char* requested = envcfg::text("STRIX_MM_PFX");
    const std::string_view mode = requested ? requested : "";
    if (requested ? mode == "off" : !load_by_default) return {};
    Options options;
    options.rank = rank;
    options.capacity = xfer::MmSchedule::row_bytes(rows);
    options.from_env();
    return {std::make_unique<Exchanger>(transport, options), requested ? mode == "on" : enable_by_default};
}

}  // namespace strix::minimax::pfx
