#pragma once

#include "strix/session/host_cache_lease.hpp"

namespace strix::deepseek41 {

class PrefixHostLease : public ::strix::session::HostCacheLease {
public:
    explicit PrefixHostLease(std::uint64_t requested_mb, const std::filesystem::path& root = {})
        : HostCacheLease(requested_mb, root.empty() ? default_root() : root, 16U) {}

private:
    static std::filesystem::path default_root() {
#if defined(__unix__)
        return std::filesystem::path("/tmp") / ("strix-ds41-cache-" + std::to_string(::getuid()));
#else
        return {};
#endif
    }
};

}  // namespace strix::deepseek41
