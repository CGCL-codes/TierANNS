#include "inc/Core/Common/PackedHeadGraph.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "inc/Core/Common/LargePages.h"

namespace SPTAG::COMMON {

bool PackedHeadGraph::Pack(const std::int32_t* graph, std::int32_t rows, int width, int threads,
                           Layout layout) {
    if (!graph || rows <= 0 || width != 32 || threads < 1 || Active())
        return false;
    // Store id + 1, reserving zero for -1. A special BKT marker is not padding.
    const unsigned bits = 32 - __builtin_clz(static_cast<unsigned>(rows));
    if (bits > 30)
        return false;
    const auto count = std::size_t(rows);
    std::unique_ptr<std::uint32_t[]> offsets;
    if (layout != Layout::Fixed) {
        offsets.reset(new std::uint32_t[count + 1]);
        AdviseLargePages(offsets.get(), (count + 1) * 4);
    }
    std::uint64_t edges = 0;
    int unsupported = 0, invalid = 0;
    std::size_t marker_count = 0;
#pragma omp parallel for num_threads(threads) if(rows >= 65536) reduction(+:edges,marker_count) reduction(|:unsupported,invalid)
    for (std::size_t i = 0; i < count; ++i) {
        const auto* row = graph + i * 32;
        unsigned degree = 0;
        for (unsigned j = 0; j < 32; ++j) {
            const auto id = row[j];
            invalid |= id >= rows;
            unsupported |= (id < -1 && j != 31) || (id >= 0 && j != degree);
            marker_count += id < -1;
            degree += id >= 0;
        }
        if (offsets)
            offsets[i] = degree;
        edges += degree;
    }
    if (invalid)
        throw std::runtime_error("Head graph neighbor is out of range");
    if (unsupported)
        return false;

    const auto padded_words = count * bits;
    const auto trimmed_words = (edges * bits + 31) / 32;
    const bool trim = layout != Layout::Fixed &&
                      edges <= std::numeric_limits<std::uint32_t>::max() &&
                      (layout == Layout::Trimmed || trimmed_words + count + 1 < padded_words);
    if (trim) {
        std::uint32_t offset = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto degree = offsets[i];
            offsets[i] = offset;
            offset += degree;
        }
        offsets[count] = offset;
    } else {
        offsets.reset();
    }

    // Unaligned SIMD loads may read past a short final row. Only its live
    // lanes are kept. The zero guard also covers an empty row at the end.
    const auto words = (trim ? trimmed_words : padded_words) + 32;
    if (words + (trim ? count + 1 : 0) + 2ULL * marker_count >= count * 32)
        return false;
    if (marker_count) {
        markers_.reserve(marker_count);
        for (std::size_t i = 0; i < count; ++i)
            if (graph[32 * i + 31] < -1) {
                markers_.emplace_back(i, graph[32 * i + 31]);
                mask_[(i >> 6) & 3] |= 1ULL << (i & 63);
            }
    }
    auto packed = std::unique_ptr<std::uint32_t[]>(new std::uint32_t[words]);
    AdviseLargePages(packed.get(), words * 4);
    std::memset(packed.get(), 0, words * 4);
    constexpr std::size_t block = 8192;
#pragma omp parallel for num_threads(threads) if (rows >= 65536)
    for (std::size_t start = 0; start < count; start += block) {
        const auto end = std::min(start + block, count);
        const auto first = trim ? std::uint64_t(offsets[start]) : std::uint64_t(start) * 32;
        const auto bit = first * bits;
        auto* dst = packed.get() + bit / 32;
        unsigned used = bit & 31;
        bool shared = used != 0;
        std::uint64_t pending = 0;
        for (std::size_t i = start; i < end; ++i) {
            const auto n = trim ? offsets[i + 1] - offsets[i] : 32u;
            const auto* row = graph + i * 32;
            for (unsigned j = 0; j < n; ++j) {
                pending |= std::uint64_t(std::max(row[j], -1) + 1) << used;
                used += bits;
                if (used >= 32) {
                    // Only the partial words between worker blocks overlap.
                    if (shared) {
                        __atomic_fetch_or(dst, static_cast<std::uint32_t>(pending),
                                          __ATOMIC_RELAXED);
                        shared = false;
                    } else {
                        *dst = static_cast<std::uint32_t>(pending);
                    }
                    ++dst;
                    used -= 32;
                    pending >>= 32;
                }
            }
        }
        if (used)
            __atomic_fetch_or(dst, static_cast<std::uint32_t>(pending), __ATOMIC_RELAXED);
    }
    bytes_ = words * 4 + (trim ? (count + 1) * 4 : 0);
    bytes_ += markers_.capacity() * sizeof(Marker);
    bits_ = bits;
    edges_ = edges;
    offsets_ = std::move(offsets);
    data_ = std::move(packed);
    return true;
}
}  // namespace SPTAG::COMMON
