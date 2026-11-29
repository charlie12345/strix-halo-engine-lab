#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#if defined(__unix__)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strix::session {

// Nonblocking, process-owned ceiling reservations. Kernel locks are released on crash.
// Instances that use the same root share a ceiling. Each lock reserves 64 MiB of the ceiling without allocating memory.
class HostCacheLease {
public:
    HostCacheLease(std::uint64_t requested_mb, const std::filesystem::path& root, unsigned slots) {
#if defined(__unix__)
        std::error_code ec;
        if (::mkdir(root.c_str(), 0700) != 0 && !std::filesystem::is_directory(root, ec)) return;
        struct stat st{};
        if (::lstat(root.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != ::getuid() || (st.st_mode & 0077) != 0) return;
        const auto grant = std::min(requested_mb, std::uint64_t{slots} * 64U);
        const auto count = (grant + 63U) / 64U;
        fds_.reserve(static_cast<std::size_t>(count));
        for (unsigned i = 0; i < slots && fds_.size() < count; ++i) {
            const auto file = root / ("host-" + std::to_string(i));
            const int fd = ::open(file.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (fd < 0) continue;
            if (::flock(fd, LOCK_EX | LOCK_NB) == 0) fds_.push_back(fd);
            else ::close(fd);
        }
        // Refuse rather than vary a service's capacity with a partial reservation.
        if (fds_.size() != count) release();
        else budget_mb_ = grant;
#else
        (void)root;
        (void)slots;
        (void)requested_mb;  // unsupported reservation mechanism: retention fails closed
#endif
    }
    ~HostCacheLease() { release(); }
    HostCacheLease(const HostCacheLease&) = delete;
    HostCacheLease& operator=(const HostCacheLease&) = delete;
    [[nodiscard]] std::uint64_t budget_mb() const noexcept { return budget_mb_; }

private:
    void release() {
#if defined(__unix__)
        for (const auto fd : fds_) ::close(fd);
#endif
        fds_.clear();
        budget_mb_ = 0;
    }
    std::vector<int> fds_;
    std::uint64_t budget_mb_ = 0;
};

}  // namespace strix::session
