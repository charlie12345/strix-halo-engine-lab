#pragma once

#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace strix::serve {

// The scheduler lends one allocation-free host continuation to a synchronous
// verify. A backend may invoke it once after submitting work, just before it
// needs the result. Neither the continuation nor its binding escapes verify.
class DecodeOverlap {
public:
    using Forward = std::function<void()>;

    template <class Prepare>
    explicit DecodeOverlap(Prepare& prepare) noexcept
        : context_(std::addressof(prepare)), prepare_([](void* context) noexcept {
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
    void* context_;
    void (*prepare_)(void*) noexcept;
};

}  // namespace strix::serve
