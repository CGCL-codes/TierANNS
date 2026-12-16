#include "tieranns/pq_storage.h"

#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace tieranns {
HeadBitmap::HeadBitmap(const HeadIdMap& heads, std::int32_t vectors) : vectors_(vectors) {
    if (vectors <= 0 || heads.size() > vectors_)
        throw std::invalid_argument("bad vector count for Head bitmap");
    bits_.resize((std::size_t(vectors) + 63) / 64);
    for (std::size_t i = 0; i < heads.size(); ++i) {
        const auto id = static_cast<std::uint32_t>(heads[i]);
        if (id >= vectors_)
            throw std::invalid_argument("Head ID outside base matrix");
        unique_ &= !contains(id);
        bits_[id >> 6] |= std::uint64_t(1) << (id & 63);
    }
}

namespace {
// Tail positions [rows,N) correspond one-to-one to entries of the Head map.
// A destination in the tail is itself a Head, so its outgoing edge is free.
// Injectivity makes paths from non-Heads disjoint and prevents a cycle.
// No inverse map, per-query hash, or extra table indexed by global ID.
inline std::int32_t destination(std::int32_t id, std::int32_t rows, const HeadIdMap& heads) {
    while (id >= rows)
        id = heads[id - rows];
    return id;
}

__attribute__((target("avx512f"))) void resolve_avx512(const std::int32_t* ids, std::size_t n,
                                                       std::int32_t rows, const HeadIdMap& heads,
                                                       std::int32_t* out) {
    const auto limit = _mm512_set1_epi32(rows);
    // Compact only the positions that need a Head lookup. Issue the first
    // random reads ahead of time instead of waiting for each row in turn.
    constexpr std::size_t batch = 512;
    alignas(64) std::int32_t pending[batch];
    const auto lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    while (n) {
        const auto count = std::min(n, batch);
        std::size_t moved = 0;
        std::size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const auto block = _mm512_loadu_si512(ids + i);
            _mm512_storeu_si512(out + i, block);
            const auto mask = _mm512_cmpge_epi32_mask(block, limit);
            _mm512_mask_compressstoreu_epi32(pending + moved, mask,
                                             _mm512_add_epi32(lanes, _mm512_set1_epi32(i)));
            moved += __builtin_popcount(mask);
        }
        for (; i < count; ++i) {
            out[i] = ids[i];
            if (ids[i] >= rows)
                pending[moved++] = i;
        }
        for (std::size_t k = 0; k < moved; ++k)
            heads.prefetch(ids[pending[k]] - rows);
        for (std::size_t k = 0; k < moved; ++k) {
            const auto pos = pending[k];
            out[pos] = destination(ids[pos], rows, heads);
        }
        ids += count;
        out += count;
        n -= count;
    }
}
}  // namespace

void PqStorage::load(const std::filesystem::path& path, std::int32_t vectors, std::int32_t width,
                     const HeadIdMap& heads, const HeadBitmap* excluded) {
    std::int32_t shape[2];
    std::ifstream input(path, std::ios::binary);
    if (vectors <= 0 || width <= 0 || !input.read(reinterpret_cast<char*>(shape), 8) ||
        shape[0] != vectors || shape[1] != width ||
        std::filesystem::file_size(path) != 8 + std::uint64_t(vectors) * width)
        throw std::runtime_error("invalid PQ matrix");
    compact_ = excluded && excluded->unique() && heads.size() > 0;
    rows_ = vectors - (compact_ ? static_cast<std::int32_t>(heads.size()) : 0);
    decltype(codes_)().swap(codes_);
    codes_.resize(std::size_t(rows_) * width);
    if (!codes_.empty() && !input.read(reinterpret_cast<char*>(codes_.data()), codes_.size()))
        throw std::runtime_error("short PQ prefix");
    if (!compact_ || !rows_)
        return;
    // Bounded sequential I/O, never allocate an N-row staging copy.
    auto chunk = std::min<std::size_t>(heads.size(), std::max<std::size_t>(1, (4U << 20) / width));
    std::vector<std::uint8_t> buffer(chunk * width);
    for (std::size_t first = rows_; first < std::size_t(vectors); first += chunk) {
        const auto count = std::min<std::size_t>(chunk, vectors - first);
        if (!input.read(reinterpret_cast<char*>(buffer.data()), count * width))
            throw std::runtime_error("short PQ tail");
        for (std::size_t i = 0; i < count; ++i) {
            const auto id = static_cast<std::int32_t>(first + i);
            if (excluded->contains(id))
                continue;
            const auto row = destination(id, rows_, heads);
            std::memcpy(codes_.data() + std::size_t(row) * width, buffer.data() + i * width, width);
        }
    }
}

void PqStorage::release_prefix(std::size_t bytes) {
    if (bytes > codes_.size())
        throw std::out_of_range("PQ prefix exceeds matrix size");
    if (bytes == codes_.size()) {
        decltype(codes_)().swap(codes_);
        return;
    }
    // Drop only complete pages. The first page can contain allocator metadata,
    // and the last page can contain rows still needed by the host.
    const auto page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0)
        return;
    const auto base = reinterpret_cast<std::uintptr_t>(codes_.data());
    const auto first = (base + page - 1) / page * page;
    const auto end = (base + bytes) / page * page;
    if (first < end)
        ::madvise(reinterpret_cast<void*>(first), end - first, MADV_DONTNEED);
}

const std::int32_t* PqStorage::resolve(const std::vector<std::int32_t>& ids, const HeadIdMap& heads,
                                       std::vector<std::int32_t>& scratch) const {
    if (!compact_ || ids.empty())
        return ids.data();
    if (scratch.size() < ids.size())
        scratch.resize(ids.size());
    if (__builtin_cpu_supports("avx512f"))
        resolve_avx512(ids.data(), ids.size(), rows_, heads, scratch.data());
    else
        for (std::size_t i = 0; i < ids.size(); ++i)
            scratch[i] = destination(ids[i], rows_, heads);
    return scratch.data();
}
}  // namespace tieranns
