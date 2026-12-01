#pragma once

#include "strix/serve/forward_graphs.hpp"

namespace strix::serve {

[[nodiscard]] inline bool pair_forward_graph_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_PAIR_FORWARD_GRAPH", true, EnvFlagMatch::exact);
    return enabled && forward_graphs_enabled();
}

#if defined(__HIPCC__) || defined(__CUDACC__)

// The transport owns its replay metadata and the progress lifetime. Recording
// can fail locally and fall back only before the graph is submitted. Prepare
// publishes the replay inputs, then Submit releases the wire jobs after the
// native runtime has accepted the graph.
template <class Key, class Round, std::size_t Capacity>
class PairForwardGraph {
public:
    template <class Record, class Prepare, class Submit>
    bool try_run(const Key& key, device::native::Stream stream, Record&& record, Prepare&& prepare, Submit&& submit) {
        auto* programs = programs_.programs(key);
        if (!programs) return false;
        auto& round = programs->metadata;
        if (!programs_.try_launch(*programs, 0U, stream, [&] { record(round); }, [&] { return prepare(round); }))
            return false;
        submit(round);
        return true;
    }

    [[nodiscard]] bool capturing() const noexcept { return programs_.capturing(); }
    [[nodiscard]] unsigned instantiations() const noexcept { return programs_.instantiations(); }
    [[nodiscard]] std::uint64_t runs() const noexcept { return programs_.runs(); }
    void clear() noexcept { programs_.clear(); }

private:
    ForwardGraphs<Key, Capacity, Round> programs_;
};

#endif

}  // namespace strix::serve
