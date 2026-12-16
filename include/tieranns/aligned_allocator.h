#pragma once

#include <cstdlib>
#include <limits>
#include <new>

#include "inc/Core/Common/LargePages.h"

namespace tieranns {
// PQ rows that divide a cache line must not straddle two lines because the
// allocator added an unaligned header. No file format or code order changes.
template <class T, std::size_t Alignment>
class AlignedAllocator {
   public:
    using value_type = T;
    template <class U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };
    AlignedAllocator() = default;
    template <class U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) {}
    T* allocate(std::size_t count) {
        static_assert(Alignment >= alignof(T) && Alignment >= sizeof(void*) &&
                      (Alignment & (Alignment - 1)) == 0);
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_array_new_length();
        void* pointer = nullptr;
        if (posix_memalign(&pointer, Alignment, count * sizeof(T)))
            throw std::bad_alloc();
        SPTAG::COMMON::AdviseLargePages(pointer, count * sizeof(T));
        return static_cast<T*>(pointer);
    }
    void deallocate(T* pointer, std::size_t) { std::free(pointer); }
};
template <class T, class U, std::size_t A>
bool operator==(const AlignedAllocator<T, A>&, const AlignedAllocator<U, A>&) {
    return true;
}
template <class T, class U, std::size_t A>
bool operator!=(const AlignedAllocator<T, A>&, const AlignedAllocator<U, A>&) {
    return false;
}
}  // namespace tieranns
