#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tieranns/packed_ids.h"

namespace tieranns {
class HeadBitmap;

// Low words plus wrap positions retain exact 64-bit offsets. Each serialized
// list has an int32 length, so one list can cross at most one 2^32 boundary.
class PostingOffsets {
   public:
    void reserve(std::size_t count) { low_.reserve(count); }
    void append(std::uint64_t offset) {
        if ((low_.empty() && offset != 0) || offset < last_ ||
            offset - last_ > std::numeric_limits<std::uint32_t>::max() ||
            low_.size() > std::numeric_limits<std::uint32_t>::max())
            throw std::runtime_error("invalid posting prefix offset");
        if ((offset >> 32) != (last_ >> 32))
            wraps_.push_back(static_cast<std::uint32_t>(low_.size()));
        low_.push_back(static_cast<std::uint32_t>(offset));
        last_ = offset;
    }
    std::uint64_t operator[](std::size_t index) const {
        std::uint64_t high = 0;
        if (wraps_.size() == 1)
            high = index >= wraps_[0];
        else if (!wraps_.empty())
            high = std::upper_bound(wraps_.begin(), wraps_.end(), index) - wraps_.begin();
        return (high << 32) | low_[index];
    }
    void prefetch(std::size_t head) const { __builtin_prefetch(low_.data() + head); }
    std::size_t length(std::size_t index) const {
        return static_cast<std::uint32_t>(low_[index + 1] - low_[index]);
    }
    std::size_t storage_bytes() const { return low_.capacity() * 4 + wraps_.capacity() * 4; }

   private:
    std::vector<std::uint32_t, AlignedAllocator<std::uint32_t, 64>> low_, wraps_;
    std::uint64_t last_ = 0;
};

// Immutable CSR storage preserves the serialized order without per-list
// allocations. Compact offsets still address more than 2^32 replicated IDs.
class PostingLists {
   public:
    struct View {
        const std::int32_t* first;
        const std::int32_t* last;
        const std::int32_t* begin() const { return first; }
        const std::int32_t* end() const { return last; }
        std::size_t size() const { return last - first; }
        bool empty() const { return first == last; }
    };
    PostingLists(const std::filesystem::path& path, std::int32_t heads, std::int32_t vectors,
                 const HeadBitmap* check_heads = nullptr, int threads = 1);
    bool references_heads() const { return references_heads_; }
    // Offsets count IDs, not bytes. Views refer to the caller's scratch
    // and stay valid until that worker selects its next set of lists.
    struct Range {
        std::uint64_t first;
        std::size_t count;
    };
    void prefetch(std::int32_t head) const { offsets_.prefetch(head); }
    Range locate(std::int32_t head) const {
        const auto first = offsets_[head];
        const auto* source = ids_.data() + (first * ids_.bits()) / 32;
        __builtin_prefetch(source);
        __builtin_prefetch(source + 16);
        return {first, offsets_.length(head)};
    }
    void unpack(const std::vector<Range>& ranges, std::vector<std::int32_t>& scratch,
                std::vector<View>& views) const;
    std::size_t offset_storage_bytes() const { return offsets_.storage_bytes(); }
    std::size_t id_storage_bytes() const { return ids_.bytes(); }
    unsigned bits_per_id() const { return ids_.bits(); }

   private:
    PostingOffsets offsets_;
    PackedIds ids_;
    bool references_heads_ = false;
};
}  // namespace tieranns
