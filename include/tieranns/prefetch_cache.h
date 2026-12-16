#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "tieranns/reordered_index.h"

namespace tieranns {

struct PrefetchUsage {
    std::size_t unused_requests = 0, unused_bytes = 0, deferred_blocks = 0;
};

// Per-query, bounded and append-only. It caches whole eligible owner blocks,
// allowing a later candidate in an already fetched block to reuse its data.
class PrefetchCache {
   public:
    void reset(std::size_t maximum_bytes, std::size_t maximum_reads);
    // True when this owner still needs submission, including a prior pending offer.
    bool offer(std::int32_t id, SsdReader& reader, const ReorderedIndex* reordered);
    bool flush(SsdReader& reader);
    DiskReadStats finish(SsdReader& reader);
    // Final owner lookup is independent of completion order. Several eligible
    // owners may share one merged read token.
    std::size_t token_for_owner(std::int32_t owner) const;
    const AlignedRead& token_range(std::size_t token) const { return token_ranges_.at(token); }
    void mark_used(std::size_t token);
    std::vector<CachedBlock>& views(SsdReader& reader);
    PrefetchUsage usage();
    bool started() const { return started_; }
    std::size_t pending_reads() const { return pending_.size(); }
    std::size_t submissions() const { return submissions_; }
    DiskReadStats queued_stats() const { return {token_ranges_.size(), queued_bytes_}; }

   private:
    struct Entry {
        std::int32_t key;
        AlignedRead range;
        std::size_t token = SsdReader::kUnavailable;
    };
    std::vector<Entry> entries_;
    std::vector<std::uint32_t> lookup_, pending_;
    std::vector<AlignedRead> token_ranges_;
    std::vector<CachedBlock> views_;
    std::vector<std::uint8_t> used_;
    std::size_t maximum_bytes_ = 0, maximum_reads_ = 0, deferred_ = 0;
    std::size_t queued_bytes_ = 0;
    std::size_t submissions_ = 0;
    bool started_ = false;
    std::size_t find_slot(std::int32_t key) const;
};

}  // namespace tieranns
