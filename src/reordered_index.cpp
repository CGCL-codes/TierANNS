#include "tieranns/reordered_index.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include "tieranns/packed_ids.h"
#include "tieranns/prefetch_cache.h"

namespace tieranns {
namespace {
constexpr std::uint64_t kPageSize = 4096;
template <class T>
T load(const std::uint8_t* bytes) {
    T value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}
void require(bool condition, const char* error) {
    if (!condition)
        throw std::runtime_error(error);
}
}  // namespace

struct ReorderedIndex::State {
    std::size_t vector_bytes = 0, record_bytes = 0;
    std::int32_t vectors = 0, heads = 0;
    std::uint64_t data_offset = 0, stored_count = 0;
    // The serialized start uses a nonnegative int32 page and 12 offset
    // bits. Store the remaining 21 bits as a count, escaping very long lists.
    static constexpr unsigned kStartBits = 43;
    static constexpr std::uint64_t kStartMask = (1ULL << kStartBits) - 1;
    static constexpr std::uint64_t kEscape = (1ULL << (64 - kStartBits)) - 1;
    struct Span {
        std::uint64_t start;
        std::uint32_t count;
    };
    std::vector<std::uint64_t, AlignedAllocator<std::uint64_t, 64>> spans;
    std::vector<Span> overflow;
    PackedIds owners;
    struct List {
        AlignedRead read;
        std::size_t offset;
        std::uint32_t count;
    };
    void add_span(Span span) {
        if (span.count >= kEscape) {
            spans.push_back((kEscape << kStartBits) | overflow.size());
            overflow.push_back(span);
        } else {
            spans.push_back((std::uint64_t(span.count) << kStartBits) | span.start);
        }
    }
    List read_list(std::int32_t id, std::size_t alignment) const {
        const auto packed = spans[id];
        Span span{packed & kStartMask, static_cast<std::uint32_t>(packed >> kStartBits)};
        if (span.count == kEscape)
            span = overflow[span.start];
        if (!span.count)
            return {};
        const auto first = data_offset + span.start;
        const auto aligned = first / alignment * alignment;
        const auto offset = first - aligned;
        const auto bytes = offset + std::uint64_t(span.count) * record_bytes;
        return {{aligned, (bytes + alignment - 1) / alignment * alignment, 0}, offset, span.count};
    }
    std::int32_t owner(std::int32_t id) const { return static_cast<std::int32_t>(owners[id]) - 1; }
    void decode(const ReorderedReadWorkspace& w, const ReorderedReadWorkspace::Group& group,
                const std::uint8_t* buffer, std::size_t alignment,
                std::vector<std::uint8_t>& output, std::vector<std::uint8_t>& found) const {
        const auto block = read_list(group.owner, alignment);
        for (std::size_t record = 0; record < block.count; ++record) {
            const auto* entry = buffer + block.offset + record * record_bytes;
            const auto id = load<std::int32_t>(entry);
            require(id >= 0 && id < vectors, "invalid vector ID inside reordered block");
            if (group.end == group.begin + 1) {
                const auto& target = w.targets[group.begin];
                if (target.id == id) {
                    std::memcpy(output.data() + target.position * vector_bytes, entry + 4,
                                vector_bytes);
                    found[target.position] = 1;
                }
                continue;
            }
            auto target = std::lower_bound(
                w.targets.begin() + group.begin, w.targets.begin() + group.end, id,
                [](const auto& item, std::int32_t value) { return item.id < value; });
            for (; target != w.targets.begin() + group.end && target->id == id; ++target) {
                std::memcpy(output.data() + target->position * vector_bytes, entry + 4,
                            vector_bytes);
                found[target->position] = 1;
            }
        }
    }
};

ReorderedIndex::ReorderedIndex(const std::filesystem::path& path, std::int32_t vectors,
                               std::int32_t heads, std::int32_t dimensions,
                               std::size_t element_bytes)
    : state_(std::make_unique<State>()) {
    auto& s = *state_;
    require(sysconf(_SC_PAGESIZE) == kPageSize, "reordered format requires 4096-byte system pages");
    std::ifstream input(path, std::ios::binary);
    require(input.is_open(), "cannot open reordered index");
    const auto file_bytes = std::filesystem::file_size(path);
    std::array<std::int32_t, 4> header{};
    require(bool(input.read(reinterpret_cast<char*>(header.data()), sizeof(header))),
            "short reordered index header");
    require(header[0] == heads && header[1] == vectors && header[2] == dimensions && heads > 0 &&
                vectors > 0 && dimensions > 0 && header[3] > 0,
            "reordered index counts or dimension mismatch");
    s.heads = heads;
    s.vectors = vectors;
    s.vector_bytes = static_cast<std::size_t>(dimensions) * element_bytes;
    s.record_bytes = 4 + s.vector_bytes;
    const auto metadata_size = 16 + std::uint64_t(heads) * 12 + std::uint64_t(vectors) * 4;
    s.data_offset = std::uint64_t(header[3]) * kPageSize;
    require(s.data_offset == (metadata_size + kPageSize - 1) / kPageSize * kPageSize &&
                s.data_offset <= file_bytes && file_bytes % kPageSize == 0,
            "unsupported or corrupt reordered index metadata layout");
    // Validate while converting bounded chunks. No second full metadata
    // image, and no later page faults into the SSD-backed header.
    constexpr std::size_t kChunk = 1U << 18;
    std::vector<std::uint8_t> chunk(std::min<std::size_t>(kChunk, std::max(heads, vectors)) * 12);
    s.spans.reserve(heads);
    for (std::size_t begin = 0; begin < std::size_t(heads); begin += kChunk) {
        const auto count = std::min(kChunk, heads - begin);
        require(bool(input.read(reinterpret_cast<char*>(chunk.data()), count * 12)),
                "short reordered block table");
        for (std::size_t i = 0; i < count; ++i) {
            const auto* entry = chunk.data() + i * 12;
            const auto page = load<std::int32_t>(entry);
            const auto offset = load<std::uint16_t>(entry + 4);
            const auto length = load<std::int32_t>(entry + 6);
            const auto pages = load<std::uint16_t>(entry + 10);
            require(page >= 0 && length >= 0, "negative reordered block metadata");
            require(offset < kPageSize && length <= vectors,
                    "invalid reordered block offset or count");
            const auto start = std::uint64_t(page) * kPageSize;
            const auto bytes = std::uint64_t(pages) * kPageSize;
            if (length) {
                require(bytes && offset + std::uint64_t(length) * s.record_bytes <= bytes &&
                            s.data_offset + start <= file_bytes &&
                            bytes <= file_bytes - (s.data_offset + start),
                        "reordered block exceeds its page or file bounds");
            } else {
                require(!bytes, "empty reordered block has pages");
            }
            s.add_span({start + offset, static_cast<std::uint32_t>(length)});
            s.stored_count += length;
        }
    }
    require(s.stored_count <= static_cast<std::uint64_t>(vectors),
            "reordered index stores too many vectors");
    // Encode the -1 sentinel as zero. All real owners are shifted by one.
    s.owners.reset(vectors, heads);
    for (std::size_t begin = 0; begin < std::size_t(vectors); begin += kChunk) {
        const auto count = std::min(kChunk, vectors - begin);
        require(bool(input.read(reinterpret_cast<char*>(chunk.data()), count * 4)),
                "short reordered owner table");
        for (std::size_t i = 0; i < count; ++i) {
            const auto owner = load<std::int32_t>(chunk.data() + i * 4);
            require(owner >= -1 && owner < heads,
                    "reordered vector mapping contains an invalid block ID");
            s.owners.append(owner + 1);
        }
    }
}
std::size_t ReorderedIndex::metadata_bytes() const {
    return state_->spans.capacity() * 8 + state_->overflow.capacity() * sizeof(State::Span) +
           state_->owners.bytes();
}
ReorderedIndex::~ReorderedIndex() = default;
std::uint64_t ReorderedIndex::stored_vectors() const {
    return state_->stored_count;
}

std::int32_t ReorderedIndex::owner_for_vector(std::int32_t id) const {
    const auto& s = *state_;
    require(id >= 0 && id < s.vectors, "prefetch vector ID out of range");
    return s.owner(id);
}
ReorderedBlock ReorderedIndex::block_for_owner(std::int32_t owner, std::size_t alignment) const {
    const auto& s = *state_;
    if (owner < 0)
        return {};
    require(owner < s.heads, "prefetch owner ID out of range");
    const auto block = s.read_list(owner, alignment);
    if (!block.count)
        return {};
    return {owner, block.read};
}
ReorderedBlock ReorderedIndex::block_for_vector(std::int32_t id, std::size_t alignment) const {
    return block_for_owner(owner_for_vector(id), alignment);
}

ReorderedReadStats ReorderedIndex::read_vectors(const std::vector<std::int32_t>& ids,
                                                std::size_t required_count, SsdReader& reader,
                                                const std::filesystem::path& raw_vectors,
                                                std::vector<std::uint8_t>& output,
                                                ReorderedReadWorkspace& w) const {
    submit_vectors(ids, required_count, reader, output, w);
    return complete_vectors(ids, required_count, reader, raw_vectors, output, w);
}

bool ReorderedIndex::visit_prefetched(const std::vector<std::int32_t>& ids,
                                      std::size_t required_count, SsdReader& reader,
                                      PrefetchCache& cache, ReorderedReadWorkspace& w,
                                      DiskReadStats& reads,
                                      const SsdReader::StreamVisitor& on_vector) const {
    const auto& s = *state_;
    require(required_count <= ids.size() && ids.size() <= INT32_MAX, "invalid streamed candidates");
    if (!cache.started() || cache.pending_reads())
        return false;
    w.first_group.assign(cache.queued_stats().requests, -1);
    w.next_target.resize(ids.size());
    w.stream_groups.clear();
    w.stream_groups.reserve(required_count);
    // Required targets form the prefix. A speculative read by itself never
    // qualifies an owner, even when it shares a token with an eligible owner.
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto owner = owner_for_vector(ids[i]);
        if (owner < 0)
            continue;
        const auto token = cache.token_for_owner(owner);
        if (token == SsdReader::kUnavailable) {
            if (i < required_count && s.read_list(owner, reader.read_alignment()).count)
                return false;
            continue;
        }
        auto& first = w.first_group[token];
        auto group = first;
        while (group >= 0 && w.stream_groups[group].owner != owner)
            group = w.stream_groups[group].next_group;
        if (group < 0) {
            if (i >= required_count)
                continue;
            group = static_cast<std::int32_t>(w.stream_groups.size());
            w.stream_groups.push_back({owner, first, -1});
            first = group;
        }
        auto& head = w.stream_groups[group].first_target;
        w.next_target[i] = head;
        head = static_cast<std::int32_t>(i);
    }
    w.found.assign(ids.size(), 0);
    const auto alignment = reader.read_alignment();
    const auto consume = [&](std::size_t token, const std::uint8_t* data) {
        const auto first = w.first_group.at(token);
        if (first < 0)
            return;
        cache.mark_used(token);
        const auto& range = cache.token_range(token);
        for (auto g = first; g >= 0; g = w.stream_groups[g].next_group) {
            const auto& group = w.stream_groups[g];
            const auto list = s.read_list(group.owner, alignment);
            const auto delta = list.read.offset - range.offset;
            require(list.read.offset >= range.offset && delta <= range.bytes &&
                        list.read.bytes <= range.bytes - delta,
                    "invalid streamed block coverage");
            const auto* entry = data + delta + list.offset;
            for (std::size_t j = 0; j < list.count; ++j, entry += s.record_bytes) {
                const auto id = load<std::int32_t>(entry);
                require(id >= 0 && id < s.vectors, "invalid vector ID inside reordered block");
                for (auto pos = group.first_target; pos >= 0; pos = w.next_target[pos]) {
                    if (ids[pos] == id) {
                        on_vector(pos, entry + 4);
                        w.found[pos] = 1;
                    }
                }
            }
        }
    };
    reads = reader.finish_stream(std::cref(consume));
    return true;
}

void ReorderedIndex::submit_vectors(const std::vector<std::int32_t>& ids,
                                    std::size_t required_count, SsdReader& reader,
                                    std::vector<std::uint8_t>& output, ReorderedReadWorkspace& w,
                                    std::vector<CachedBlock>* cache) const {
    const auto& s = *state_;
    require(required_count <= ids.size(), "invalid reordered required candidate count");
    output.resize(ids.size() * s.vector_bytes);
    w.found.assign(ids.size(), 0);
    w.targets.clear();
    w.groups.clear();
    w.ranges.clear();
    w.group_ranges.clear();
    w.requests.clear();
    for (std::size_t position = 0; position < ids.size(); ++position) {
        const auto id = ids[position];
        require(id >= 0 && id < s.vectors, "reordered candidate ID out of range");
        const auto owner = s.owner(id);
        if (owner >= 0)
            w.targets.push_back({owner, id, position});
    }
    std::sort(w.targets.begin(), w.targets.end(), [](const auto& a, const auto& b) {
        return a.owner < b.owner || (a.owner == b.owner && a.id < b.id);
    });
    for (std::size_t begin = 0; begin < w.targets.size();) {
        std::size_t end = begin;
        bool needed = false;
        while (end < w.targets.size() && w.targets[end].owner == w.targets[begin].owner) {
            needed |= w.targets[end].position < required_count;
            ++end;
        }
        if (!needed) {
            begin = end;
            continue;
        }
        const auto list = s.read_list(w.targets[begin].owner, reader.read_alignment());
        if (list.count) {
            auto cached =
                cache ? std::lower_bound(
                            cache->begin(), cache->end(), w.targets[begin].owner,
                            [](const auto& entry, auto owner) { return entry.owner < owner; })
                      : std::vector<CachedBlock>::iterator{};
            if (cache && cached != cache->end() && cached->owner == w.targets[begin].owner) {
                require(cached->range.offset <= list.read.offset &&
                            list.read.offset - cached->range.offset <= cached->range.bytes &&
                            list.read.bytes <=
                                cached->range.bytes - (list.read.offset - cached->range.offset),
                        "cached reordered block does not cover its records");
                s.decode(w, {w.targets[begin].owner, begin, end},
                         cached->data + list.read.offset - cached->range.offset,
                         reader.read_alignment(), output, w.found);
                cached->used = true;
            } else {
                w.groups.push_back({w.targets[begin].owner, begin, end});
                w.group_ranges.push_back(list.read);
            }
        }
        begin = end;
    }
    w.read_order.resize(w.groups.size());
    std::iota(w.read_order.begin(), w.read_order.end(), 0);
    std::sort(w.read_order.begin(), w.read_order.end(),
              [&](auto a, auto b) { return w.group_ranges[a].offset < w.group_ranges[b].offset; });
    constexpr std::size_t kMaximumMergedBytes = 1 << 20;
    for (std::size_t position = 0; position < w.read_order.size(); ++position) {
        const auto range = w.group_ranges[w.read_order[position]];
        const auto end = range.offset + range.bytes;
        if (!w.ranges.empty() && range.offset <= w.ranges.back().offset + w.ranges.back().bytes &&
            std::max(end, w.ranges.back().offset + w.ranges.back().bytes) -
                    w.ranges.back().offset <=
                kMaximumMergedBytes) {
            w.ranges.back().bytes = std::max(end, w.ranges.back().offset + w.ranges.back().bytes) -
                                    w.ranges.back().offset;
            w.requests.back().end = position + 1;
        } else {
            w.ranges.push_back(range);
            w.requests.push_back({position, position + 1});
        }
    }
    reader.submit_ranges(w.ranges);
}

ReorderedReadStats ReorderedIndex::complete_vectors(const std::vector<std::int32_t>& ids,
                                                    std::size_t required_count, SsdReader& reader,
                                                    const std::filesystem::path& raw_vectors,
                                                    std::vector<std::uint8_t>& output,
                                                    ReorderedReadWorkspace& w) const {
    const auto& s = *state_;
    ReorderedReadStats stats;
    stats.disk =
        reader.complete_ranges([&](std::size_t request, const std::uint8_t* buffer, std::size_t) {
            for (auto position = w.requests[request].begin; position < w.requests[request].end;
                 ++position) {
                const auto& group = w.groups[w.read_order[position]];
                const auto list = s.read_list(group.owner, reader.read_alignment());
                const auto* group_buffer = buffer + (list.read.offset - w.ranges[request].offset);
                s.decode(w, group, group_buffer, reader.read_alignment(), output, w.found);
            }
        });
    const auto missing = read_missing(ids, required_count, reader, raw_vectors, w,
                                      [&](std::size_t position, const std::uint8_t* data) {
                                          std::memcpy(output.data() + position * s.vector_bytes,
                                                      data, s.vector_bytes);
                                      });
    stats.disk.requests += missing.disk.requests;
    stats.disk.bytes += missing.disk.bytes;
    stats.fallback_vectors = missing.fallback_vectors;
    return stats;
}

ReorderedReadStats ReorderedIndex::read_missing(const std::vector<std::int32_t>& ids,
                                                std::size_t required_count, SsdReader& reader,
                                                const std::filesystem::path& raw_vectors,
                                                ReorderedReadWorkspace& w,
                                                const SsdReader::StreamVisitor& on_vector) const {
    const auto& s = *state_;
    ReorderedReadStats stats;
    require(required_count <= ids.size() && w.found.size() == ids.size(), "invalid fallback set");
    w.fallback_ids.clear();
    w.fallback_positions.clear();
    for (std::size_t position = 0; position < required_count; ++position) {
        if (!w.found[position]) {
            w.fallback_ids.push_back(ids[position]);
            w.fallback_positions.push_back(position);
        }
    }
    if (!w.fallback_ids.empty()) {
        if (!w.raw_reader)
            w.raw_reader =
                std::make_unique<SsdReader>(raw_vectors, s.vector_bytes,
                                            std::max<std::size_t>(1, ids.size()), reader.backend());
        const auto fallback = w.raw_reader->read(w.fallback_ids, w.raw_vectors);
        stats.disk.requests += fallback.requests;
        stats.disk.bytes += fallback.bytes;
        stats.fallback_vectors = w.fallback_ids.size();
        for (std::size_t i = 0; i < w.fallback_ids.size(); ++i) {
            const auto position = w.fallback_positions[i];
            on_vector(position, w.raw_vectors.data() + i * s.vector_bytes);
            w.found[position] = 1;
        }
    }
    return stats;
}
}  // namespace tieranns
