#pragma once

#include "strix/env_flags.hpp"

#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace strix::serve {

[[nodiscard]] inline bool decode_advance_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_DECODE_ADVANCE", true, EnvFlagMatch::exact);
    return enabled;
}

// The scheduler lends one allocation-free host continuation to a synchronous
// verify. A backend may invoke it once after submitting work, just before it
// needs the result. Neither the continuation nor its binding escapes verify.
class DecodeOverlap {
public:
    using Forward = std::function<void()>;

    template <class Prepare>
    explicit DecodeOverlap(Prepare& prepare, bool advance_greedy = false) noexcept
        : advance_greedy_(advance_greedy), context_(std::addressof(prepare)), prepare_([](void* context) noexcept {
              (*static_cast<Prepare*>(context))();
          }) {
        static_assert(std::is_nothrow_invocable_v<Prepare&>);
    }

    DecodeOverlap(const DecodeOverlap&) = delete;
    DecodeOverlap& operator=(const DecodeOverlap&) = delete;

    void prepare_next() noexcept {
        if (const auto prepare = std::exchange(prepare_, nullptr)) prepare(context_);
    }

    [[nodiscard]] bool prepared() const noexcept { return prepare_ == nullptr; }
    [[nodiscard]] bool advances_greedy() const noexcept { return advance_greedy_; }

    void bind(DecodeOverlap*& active, const Forward& forward) {
        if (active) throw std::logic_error("decode overlap: an invocation is already active");
        struct Reset {
            DecodeOverlap*& active;
            ~Reset() { active = nullptr; }
        } reset{active};
        active = this;
        forward();
    }

private:
    bool advance_greedy_;
    void* context_;
    void (*prepare_)(void*) noexcept;
};

}  // namespace strix::serve
