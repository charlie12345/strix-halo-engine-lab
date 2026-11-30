#pragma once

// Optional extension to the linked Trellis archive. Both functions are in
// the same object as its WMMA launcher, which the ordinary GEMM path pulls in.
extern "C" int strix_trellis_set_wmma_tile(int config) noexcept __attribute__((weak));
extern "C" int strix_trellis_last_wmma_tile() noexcept __attribute__((weak));

namespace strix::core::trellis_tile {

inline bool wmma_override_available() noexcept {
    return strix_trellis_set_wmma_tile && strix_trellis_last_wmma_tile;
}

class WmmaTileScope {
public:
    explicit WmmaTileScope(int config) noexcept : active_(config >= 0 && wmma_override_available()) {
        if (active_) saved_ = strix_trellis_set_wmma_tile(config);
    }
    ~WmmaTileScope() {
        if (active_) (void)strix_trellis_set_wmma_tile(saved_);
    }
    WmmaTileScope(const WmmaTileScope&) = delete;
    WmmaTileScope& operator=(const WmmaTileScope&) = delete;
    [[nodiscard]] int applied() const noexcept { return active_ ? strix_trellis_last_wmma_tile() : -1; }
private:
    bool active_;
    int saved_ = -1;
};

} // namespace strix::core::trellis_tile
