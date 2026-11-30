#pragma once

#include "strix/exec/width_graph_lru.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)

#include "strix/device/runtime.hpp"
#include "strix/exec/graph_submission.hpp"

#include <memory>
#include <new>

#if defined(__HIPCC__)
#define STRIX_KEYED_GRAPH_RT(name) hip##name
#else
#define STRIX_KEYED_GRAPH_RT(name) cuda##name
#endif

namespace strix::exec {

template <class Work>
bool record_width_graph(device::native::Stream stream, bool& capturing, Work& work,
                        STRIX_KEYED_GRAPH_RT(GraphExec_t)& executable, std::size_t& nodes) {
    const auto graph = device::native::record_step_graph(stream, capturing, work);
    if (!graph) return false;
    std::size_t count = 0U;
    const bool installed = device::native::inspect_raw_step_graph(graph, count) &&
        device::native::instantiate_step_graph(&executable, graph) == STRIX_KEYED_GRAPH_RT(Success);
    (void)STRIX_KEYED_GRAPH_RT(GraphDestroy)(graph);
    if (!installed) {
        if (executable) (void)STRIX_KEYED_GRAPH_RT(GraphExecDestroy)(executable);
        executable = nullptr;
        return false;
    }
    nodes = count;
    return true;
}

// Stages that share one shape are evicted together. A failed recording stays
// eager until its shape is evicted or cleared. Entries own graph executables,
// while captured operands live in the serial owner's existing workspace.
template <class Key, std::size_t Capacity>
class KeyedWidthGraphs {
    struct Stage {
        STRIX_KEYED_GRAPH_RT(GraphExec_t) executable{};
        std::size_t nodes = 0U;
        bool failed = false;

        void discard() noexcept {
            if (executable) (void)STRIX_KEYED_GRAPH_RT(GraphExecDestroy)(executable);
            executable = nullptr;
            nodes = 0U;
        }
        ~Stage() { discard(); }
    };

public:
    using Stream = device::native::Stream;

    struct Programs {
        std::unique_ptr<Stage[]> stages;
    };

    explicit KeyedWidthGraphs(std::size_t stages = 1U) : stages_(stages) {}
    KeyedWidthGraphs(const KeyedWidthGraphs&) = delete;
    KeyedWidthGraphs& operator=(const KeyedWidthGraphs&) = delete;

    [[nodiscard]] Programs* programs(const Key& key) {
        auto& result = cache_.touch(key);
        if (!result.stages) result.stages.reset(new (std::nothrow) Stage[stages_]);
        return result.stages ? &result : nullptr;
    }

    template <class Work, class Publish>
    bool try_launch(Programs& programs, std::size_t stage, Stream stream, Work&& work, Publish&& publish) {
        auto& program = programs.stages[stage];
        if (program.failed) return false;
        const bool ran = submit_graph(program.executable == nullptr, [&] {
            if (!record_width_graph(stream, capturing_, work, program.executable, program.nodes)) return false;
            ++instantiations_;
            return true;
        }, publish, [&] {
            device::native::check(STRIX_KEYED_GRAPH_RT(GraphLaunch)(program.executable, stream), "launch keyed width graph");
        }, [&] {
            program.discard();
            program.failed = true;
        });
        if (ran) ++runs_;
        else (void)STRIX_KEYED_GRAPH_RT(GetLastError)();
        return ran;
    }

    template <class Work>
    bool try_launch(Programs& programs, std::size_t stage, Stream stream, Work&& work) {
        return try_launch(programs, stage, stream, work, [] { return true; });
    }

    template <class Predicate>
    [[nodiscard]] std::size_t nodes(Predicate matches) const noexcept {
        const auto* programs = cache_.most_recent_if(matches);
        return programs && programs->stages ? programs->stages[0].nodes : 0U;
    }

    [[nodiscard]] bool capturing() const noexcept { return capturing_; }
    [[nodiscard]] unsigned instantiations() const noexcept { return instantiations_; }
    [[nodiscard]] std::uint64_t runs() const noexcept { return runs_; }
    void clear() noexcept { cache_.clear(); }

private:
    WidthGraphLru<Key, Programs, Capacity> cache_;
    std::size_t stages_;
    bool capturing_ = false;
    unsigned instantiations_ = 0U;
    std::uint64_t runs_ = 0U;
};

}  // namespace strix::exec

#undef STRIX_KEYED_GRAPH_RT
#endif
