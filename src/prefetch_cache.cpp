#include "tieranns/prefetch_cache.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tieranns {
namespace {
constexpr auto kEmpty = std::numeric_limits<std::uint32_t>::max();
constexpr auto kPending = SsdReader::kUnavailable - 1;
}  // namespace
std::size_t PrefetchCache::find_slot(std::int32_t key) const {
    const auto mask = lookup_.size() - 1;
    auto slot = (std::uint32_t(key) * 2654435761U) & mask;
    while (lookup_[slot] != kEmpty && entries_[lookup_[slot]].key != key)
        slot = (slot + 1) & mask;
    return slot;
}

void PrefetchCache::reset(std::size_t maximum_bytes, std::size_t maximum_reads) {
    maximum_bytes_ = maximum_bytes;
    maximum_reads_ = maximum_reads;
    entries_.clear();
    entries_.reserve(maximum_reads);
    if (maximum_reads >= kEmpty)
        throw std::length_error("prefetch owner limit is too large");
    std::size_t capacity = 1;
    while (capacity < maximum_reads * 2)
        capacity *= 2;
    lookup_.assign(capacity, kEmpty);
    pending_.clear();
    pending_.reserve(maximum_reads);
    token_ranges_.clear();
    views_.clear();
    used_.clear();
    started_ = false;
    deferred_ = 0;
    queued_bytes_ = 0;
    submissions_ = 0;
}

bool PrefetchCache::offer(std::int32_t id, SsdReader& reader, const ReorderedIndex* reordered) {
    const auto owner = reordered ? reordered->owner_for_vector(id) : id;
    if (owner < 0)
        return false;
    const auto slot = find_slot(owner);
    if (lookup_[slot] != kEmpty) {
        auto& entry = entries_[lookup_[slot]];
        if (entry.token == SsdReader::kUnavailable) {
            pending_.push_back(lookup_[slot]);
            entry.token = kPending;
        }
        return entry.token >= kPending;
    }
    const auto block = reordered ? reordered->block_for_owner(owner, reader.read_alignment())
                                 : ReorderedBlock{id, reader.vector_range(id)};
    if (!block.range.bytes)
        return false;
    if (entries_.size() >= maximum_reads_ || block.range.bytes > maximum_bytes_) {
        ++deferred_;
        return false;
    }
    lookup_[slot] = static_cast<std::uint32_t>(entries_.size());
    pending_.push_back(lookup_[slot]);
    entries_.push_back({block.owner, block.range, kPending});
    return true;
}

bool PrefetchCache::flush(SsdReader& reader) {
    if (pending_.empty())
        return false;
    const bool initial = !started_;
    const auto previous_reads = token_ranges_.size();
    if (initial) {
        reader.begin_stream(maximum_bytes_, maximum_reads_);
        started_ = true;
    }
    std::sort(pending_.begin(), pending_.end(),
              [&](auto a, auto b) { return entries_[a].range.offset < entries_[b].range.offset; });
    for (std::size_t begin = 0; begin < pending_.size();) {
        auto range = entries_[pending_[begin]].range;
        auto required_end =
            range.offset + (range.minimum_bytes ? range.minimum_bytes : range.bytes);
        auto end = begin + 1;
        for (; end < pending_.size(); ++end) {
            const auto next = entries_[pending_[end]].range;
            const auto merged_end = std::max(range.offset + range.bytes, next.offset + next.bytes);
            if (next.offset > range.offset + range.bytes || merged_end - range.offset > (1U << 20))
                break;
            range.bytes = merged_end - range.offset;
            required_end = std::max(
                required_end, next.offset + (next.minimum_bytes ? next.minimum_bytes : next.bytes));
        }
        range.minimum_bytes = required_end - range.offset;
        // Check coverage once per merged range, rather than once per offer.
        auto token = SsdReader::kUnavailable;
        for (std::size_t i = 0; i < token_ranges_.size(); ++i) {
            const auto& prior = token_ranges_[i];
            if (prior.offset <= range.offset && range.offset - prior.offset <= prior.bytes &&
                range.bytes <= prior.bytes - (range.offset - prior.offset)) {
                token = i;
                range = prior;
                break;
            }
        }
        const bool reused = token != SsdReader::kUnavailable;
        if (!reused)
            token = reader.try_stream_read(range);
        if (!reused && token != SsdReader::kUnavailable) {
            if (token != token_ranges_.size())
                throw std::runtime_error("invalid prefetch token sequence");
            token_ranges_.push_back(range);
            queued_bytes_ += range.bytes;
        }
        for (auto i = begin; i < end; ++i) {
            auto& entry = entries_[pending_[i]];
            if (token == SsdReader::kUnavailable) {
                entry.token = SsdReader::kUnavailable;
                ++deferred_;
            } else {
                entry.range = range;
                entry.token = token;
            }
        }
        begin = end;
    }
    pending_.clear();
    reader.flush_stream();
    submissions_ += token_ranges_.size() > previous_reads;
    return initial;
}

DiskReadStats PrefetchCache::finish(SsdReader& reader) {
    if (!started_)
        return {};
    return reader.finish_stream();
}

std::vector<CachedBlock>& PrefetchCache::views(SsdReader& reader) {
    views_.clear();
    for (const auto& entry : entries_)
        if (entry.token < kPending)
            views_.push_back({entry.key, entry.range, reader.stream_data(entry.token), false});
    std::sort(views_.begin(), views_.end(),
              [](const auto& a, const auto& b) { return a.owner < b.owner; });
    return views_;
}

std::size_t PrefetchCache::token_for_owner(std::int32_t owner) const {
    if (lookup_.empty())
        return SsdReader::kUnavailable;
    const auto slot = lookup_[find_slot(owner)];
    if (slot == kEmpty || entries_[slot].token >= kPending)
        return SsdReader::kUnavailable;
    return entries_[slot].token;
}

void PrefetchCache::mark_used(std::size_t token) {
    if (used_.empty())
        used_.assign(token_ranges_.size(), 0);
    used_.at(token) = 1;
}

PrefetchUsage PrefetchCache::usage() {
    if (used_.empty() || !views_.empty())
        used_.assign(token_ranges_.size(), 0);
    for (const auto& view : views_)
        if (view.used)
            used_[entries_[lookup_[find_slot(view.owner)]].token] = 1;
    PrefetchUsage result;
    result.deferred_blocks = deferred_;
    for (std::size_t i = 0; i < used_.size(); ++i)
        if (!used_[i]) {
            ++result.unused_requests;
            result.unused_bytes += token_ranges_[i].bytes;
        }
    return result;
}
}  // namespace tieranns
