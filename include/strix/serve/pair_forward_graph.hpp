#pragma once

#include "strix/serve/forward_graphs.hpp"

namespace strix::serve {

[[nodiscard]] inline bool pair_forward_graph_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_PAIR_FORWARD_GRAPH", true, EnvFlagMatch::exact);
    return enabled && forward_graphs_enabled();
}

template <class Wire>
struct PairForwardRound {
    Wire wire;
    std::uint64_t producer_publications = 0;
};

struct PairForwardStep {
    unsigned rows;
    unsigned layers;
    bool verify;
    bool defer_checks;
};

struct PairForwardState {
    float*& residual;
    float*& other_residual;
    unsigned& layer;
    std::uint64_t& producer_publications;
};

namespace pair_forward_detail {

template <class Recording>
struct Restore {
    PairForwardState state;
    Recording& recording;
    float* residual = state.residual;
    float* other_residual = state.other_residual;
    unsigned layer = state.layer;
    std::uint64_t publications = state.producer_publications;

    ~Restore() {
        recording(false);
        state.residual = residual;
        state.other_residual = other_residual;
        state.layer = layer;
        state.producer_publications = publications;
    }
};

}  // namespace pair_forward_detail

// The engine supplies admission of its resources, model-specific key fields
// and enqueue bodies. The driver owns the lifetime of a wire recording and
// restores the host cursor when native graph recording executes the bodies.
template <class Graph, class Exchange, class Stream, class Ready, class BindKey, class Recording,
          class Enqueue, class Head>
bool run_pair_forward(Graph& graph, Exchange& exchange, Stream stream, const ForwardGraphDiagnostics& diagnostics,
                      PairForwardStep step, PairForwardState state, const DecodeGraphStats& stats,
                      Ready&& ready, BindKey&& bind_key, Recording&& recording, Enqueue&& enqueue, Head&& head) {
    if (!capture_eligible(diagnostics) || (!step.verify && !step.defer_checks) || !ready()) return false;
    const auto phase = exchange.forward_replay_phase(stream);
    if (!phase) return false;
    typename Graph::KeyType key{};
    if (!bind_key(key, *phase)) return false;

    const unsigned reductions = 2U * step.layers;
    const unsigned messages = reductions * exchange.reduction_messages(step.rows) + 1U;
    const auto captures = graph.instantiations();
    bool prepared = false;
    bool ran = false;
    try {
        ran = graph.try_run(key, stream, [&](auto& round) {
            const pair_forward_detail::Restore<Recording> restore{state, recording};
            recording(true);
            exchange.record_forward(round.wire, messages, [&] {
                enqueue();
                head();
            });
            round.producer_publications = state.producer_publications - restore.publications;
        }, [&](const auto& round) {
            prepared = exchange.prepare_forward(round.wire, messages);
            return prepared;
        }, [&](const auto& round) {
            exchange.submit_forward(round.wire, reductions);
            state.producer_publications += round.producer_publications;
        });
    } catch (...) {
        if (prepared) exchange.fail_forward();
        throw;
    }
    if (!ran) return false;
    state.layer = step.layers - 1U;
    stats.pair_capture(step.verify, step.rows, messages, captures, graph.instantiations(), graph.runs());
    return true;
}

#if defined(__HIPCC__) || defined(__CUDACC__)

// The transport owns its replay metadata and the progress lifetime. Recording
// can fail locally and fall back only before the graph is submitted. Prepare
// publishes the replay inputs, then Submit releases the wire jobs after the
// native runtime has accepted the graph.
template <class Key, class Round, std::size_t Capacity>
class PairForwardGraph {
public:
    using KeyType = Key;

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
