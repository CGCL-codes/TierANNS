#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "tieranns/ssd_reader.h"

namespace tieranns {

class PrefetchCache;

struct ReorderedBlock {
    std::int32_t owner = -1;
    AlignedRead range;
};

// Data remain valid until the supplying reader is reused. Sorted by owner.
struct CachedBlock {
    std::int32_t owner;
    AlignedRead range;
    const std::uint8_t* data;
    bool used = false;
};

struct ReorderedReadWorkspace {
    struct Target {
        std::int32_t owner, id;
        std::size_t position;
    };
    struct Group {
        std::int32_t owner;
        std::size_t begin, end;
    };
    // Index the eligible owners of each completed read, then the candidate
    // positions belonging to each owner. All links are local to this query.
    struct StreamGroup {
        std::int32_t owner, next_group, first_target;
    };
    std::vector<StreamGroup> stream_groups;
    std::vector<std::int32_t> first_group, next_target;
    std::vector<Target> targets;
    std::vector<Group> groups;
    std::vector<AlignedRead> ranges;
    std::vector<AlignedRead> group_ranges;
    std::vector<std::size_t> read_order;
    struct Request {
        std::size_t begin, end;
    };
    std::vector<Request> requests;
    std::vector<std::uint8_t> found, raw_vectors;
    std::vector<std::int32_t> fallback_ids;
    std::vector<std::size_t> fallback_positions;
    std::unique_ptr<SsdReader> raw_reader;
};

struct ReorderedReadStats {
    DiskReadStats disk;
    std::size_t fallback_vectors = 0;
};

// Reads the source project's uncompressed SPTAGFusionIndex.bin format.
// Metadata is packed in memory; each worker provides its own AIO reader/cache.
class ReorderedIndex {
   public:
    ReorderedIndex(const std::filesystem::path& path, std::int32_t vectors, std::int32_t heads,
                   std::int32_t dimensions, std::size_t element_bytes);
    ~ReorderedIndex();
    ReorderedIndex(const ReorderedIndex&) = delete;
    ReorderedIndex& operator=(const ReorderedIndex&) = delete;

    // Only the first required_count IDs cause reads. Additional IDs in an
    // already requested block can be scored without another SSD request.
    // Missing required IDs fall back to their raw vectors; missing optional
    // IDs remain found=false and must not be returned with approximate scores.
    ReorderedReadStats read_vectors(const std::vector<std::int32_t>& ids,
                                    std::size_t required_count, SsdReader& reader,
                                    const std::filesystem::path& raw_vectors,
                                    std::vector<std::uint8_t>& output,
                                    ReorderedReadWorkspace& workspace) const;
    void submit_vectors(const std::vector<std::int32_t>& ids, std::size_t required_count,
                        SsdReader& reader, std::vector<std::uint8_t>& output,
                        ReorderedReadWorkspace& workspace,
                        std::vector<CachedBlock>* cache = nullptr) const;
    ReorderedReadStats complete_vectors(const std::vector<std::int32_t>& ids,
                                        std::size_t required_count, SsdReader& reader,
                                        const std::filesystem::path& raw_vectors,
                                        std::vector<std::uint8_t>& output,
                                        ReorderedReadWorkspace& workspace) const;
    // Return false before consuming the stream if a required block was
    // deferred. The caller then uses submit_vectors with the partial cache.
    bool visit_prefetched(const std::vector<std::int32_t>& ids, std::size_t required_count,
                          SsdReader& reader, PrefetchCache& cache,
                          ReorderedReadWorkspace& workspace, DiskReadStats& reads,
                          const SsdReader::StreamVisitor& on_vector) const;
    ReorderedReadStats read_missing(const std::vector<std::int32_t>& ids,
                                    std::size_t required_count, SsdReader& reader,
                                    const std::filesystem::path& raw_vectors,
                                    ReorderedReadWorkspace& workspace,
                                    const SsdReader::StreamVisitor& on_vector) const;
    std::uint64_t stored_vectors() const;
    std::size_t metadata_bytes() const;
    std::int32_t owner_for_vector(std::int32_t id) const;
    ReorderedBlock block_for_owner(std::int32_t owner, std::size_t alignment) const;
    ReorderedBlock block_for_vector(std::int32_t id, std::size_t alignment) const;

   private:
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace tieranns
