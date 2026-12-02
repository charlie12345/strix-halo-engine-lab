#pragma once

#include "strix/env_flags.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <map>
#include <mutex>
#include <shared_mutex>
#include <utility>

namespace strix::cuda_core::flash_smem {

namespace detail {

inline bool current_context_id(unsigned long long& id) {
#if CUDART_VERSION >= 12050
    // Resolve through cudart to keep the runtime-only link contract.
    static const auto get_id = []() -> decltype(&cuCtxGetId) {
        void* entry = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuCtxGetId", &entry, 12000U, cudaEnableDefault) != cudaSuccess)
            return nullptr;
        return reinterpret_cast<decltype(&cuCtxGetId)>(entry);
    }();
    return get_id && get_id(nullptr, &id) == CUDA_SUCCESS;
#else
    (void)id;
    return false;
#endif
}

struct Ceilings {
    std::shared_mutex mutex;
    std::map<std::pair<unsigned long long, const void*>, int> entries;
};

inline Ceilings& ceilings() {
    static Ceilings cache;
    return cache;
}

inline bool cache_enabled() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_FLASH_SMEM_CACHE", true, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace detail

inline cudaError_t set_ceiling(const void* kernel, int bytes) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

// Each symbol has one ceiling for its lifetime in a CUDA context. Context
// IDs also distinguish a primary context destroyed and recreated by reset.
template <class Kernel, class Setup>
cudaError_t context_ceiling(Kernel kernel, Setup setup, int& bytes) {
    unsigned long long context = 0;
    if (!detail::current_context_id(context)) return setup(bytes);

    auto& cache = detail::ceilings();
    const auto key = std::pair{context, reinterpret_cast<const void*>(kernel)};
    {
        const std::shared_lock lock(cache.mutex);
        const auto found = cache.entries.find(key);
        if (found != cache.entries.end()) {
            bytes = found->second;
            return cudaSuccess;
        }
    }

    const std::lock_guard lock(cache.mutex);
    if (const auto found = cache.entries.find(key); found != cache.entries.end()) {
        bytes = found->second;
        return cudaSuccess;
    }
    const auto status = setup(bytes);
    if (status == cudaSuccess) cache.entries.emplace(key, bytes);
    return status;
}

// Leave space for the 1 KiB per CTA that CUDA reserves on newer images.
// At the 48 KiB boundary keep the same explicit ceiling as above it.
// Explicit program preparation also validates the image before enqueue.
template <int Bytes, class Kernel>
cudaError_t reserve(Kernel kernel, bool validate = false) {
    const auto symbol = reinterpret_cast<const void*>(kernel);
    if (!detail::cache_enabled()) return set_ceiling(symbol, Bytes);
    if constexpr (Bytes <= 47 * 1024)
        if (!validate) return cudaSuccess;
    int ceiling = 0;
    return context_ceiling(kernel, [symbol](int& size) {
        size = Bytes;
        return set_ceiling(symbol, size);
    }, ceiling);
}

}  // namespace strix::cuda_core::flash_smem
