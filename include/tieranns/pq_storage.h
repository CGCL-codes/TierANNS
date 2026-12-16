#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "tieranns/aligned_allocator.h"
#include "tieranns/head_ids.h"

namespace tieranns {
// Only needed during loading. Older indexes can include Head IDs in postings.
class HeadBitmap {
   public:
    HeadBitmap(const HeadIdMap& heads, std::int32_t vectors);
    bool unique() const { return unique_; }
    bool contains(std::uint32_t id) const { return (bits_[id >> 6] >> (id & 63)) & 1; }

   private:
    std::vector<std::uint64_t, AlignedAllocator<std::uint64_t, 64>> bits_;
    std::uint32_t vectors_;
    bool unique_ = true;
};

// Keep the prefix in place. Each tail ID maps to one Head slot via the already
// resident Head map. Only used after proving that postings contain no Heads.
class PqStorage {
   public:
    void load(const std::filesystem::path& path, std::int32_t vectors, std::int32_t width,
              const HeadIdMap& heads, const HeadBitmap* excluded);
    const std::uint8_t* data() const { return codes_.data(); }
    std::size_t bytes() const { return codes_.size(); }
    std::int32_t rows() const { return rows_; }
    // Discard uploaded rows while keeping the suffix and the compact row mapping in place.
    void release_prefix(std::size_t bytes);
    // Return physical PQ rows. Candidates, pruning, ties and I/O use global IDs.
    const std::int32_t* resolve(const std::vector<std::int32_t>& ids, const HeadIdMap& heads,
                                std::vector<std::int32_t>& scratch) const;

   private:
    std::int32_t rows_ = 0;
    bool compact_ = false;
    std::vector<std::uint8_t, AlignedAllocator<std::uint8_t, 64>> codes_;
};
}  // namespace tieranns
