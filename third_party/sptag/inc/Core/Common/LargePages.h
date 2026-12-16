#pragma once

#include <cstddef>
#include <cstdint>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace SPTAG::COMMON {
// Only advise whole, interior 2 MiB regions. This leaves allocator bookkeeping
// and neighboring allocations alone. Ordinary pages are always a valid fallback.
inline void AdviseLargePages(void* data, std::size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr std::uintptr_t page = 2U << 20;
    if (bytes < page * 4)
        return;
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    const auto start = (address + page - 1) & ~(page - 1);
    const auto end = (address + bytes) & ~(page - 1);
    if (end > start)
        (void)madvise(reinterpret_cast<void*>(start), end - start, MADV_HUGEPAGE);
#else
    (void)data;
    (void)bytes;
#endif
}
}  // namespace SPTAG::COMMON
