#include "tieranns/posting_lists.h"

#include <immintrin.h>

#include <fstream>
#include <stdexcept>

#include "tieranns/pq_storage.h"

namespace tieranns {
PostingLists::PostingLists(const std::filesystem::path& path, std::int32_t heads,
                           std::int32_t vectors, const HeadBitmap* check_heads, int threads) {
    std::ifstream input(path, std::ios::binary);
    std::int32_t header[2]{};
    if (heads <= 0 || vectors <= 0 ||
        !input.read(reinterpret_cast<char*>(header), sizeof(header)) || header[0] != heads ||
        header[1] != vectors)
        throw std::runtime_error("posting header mismatch");
    std::vector<std::int32_t> counts(heads);
    if (!input.read(reinterpret_cast<char*>(counts.data()), counts.size() * sizeof(counts[0])))
        throw std::runtime_error("short posting counts");
    std::uint64_t elements = 0;
    for (auto count : counts) {
        if (count < 0 || count > vectors)
            throw std::runtime_error("invalid posting length");
        elements += count;
    }
    if (std::filesystem::file_size(path) != 8 + counts.size() * 4 + elements * 4)
        throw std::runtime_error("posting file size mismatch");
    offsets_.reserve(static_cast<std::size_t>(heads) + 1);
    offsets_.append(0);
    std::uint64_t offset = 0;
    for (auto count : counts) {
        offset += count;
        offsets_.append(offset);
    }
    std::vector<std::int32_t>().swap(counts);
    // Pack the whole stream, including list boundaries, without holding a
    // second index. The last SIMD load can read 16 extra words at the tail.
    ids_.reset(elements, vectors - 1);
    std::vector<std::int32_t> chunk(std::min<std::uint64_t>(1 << 20, elements));
    for (std::uint64_t first = 0; first < elements; first += chunk.size()) {
        const auto count = std::min<std::uint64_t>(chunk.size(), elements - first);
        if (!input.read(reinterpret_cast<char*>(chunk.data()), count * sizeof(chunk[0])))
            throw std::runtime_error("short posting IDs");
        // Check Head membership while packing, without a second scan of the index.
        const auto* mask = references_heads_ ? nullptr : check_heads;
        references_heads_ |= ids_.append_chunk(
            chunk.data(), count, threads, [mask](auto id) { return mask && mask->contains(id); });
    }
}

namespace {
__attribute__((target("avx512f"))) void unpack_avx512(
    const std::uint32_t* words, unsigned bits, const std::vector<PostingLists::Range>& ranges,
    std::int32_t* out, PostingLists::View* views) {
    const auto starts =
        _mm512_mullo_epi32(_mm512_set1_epi32(bits),
                           _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    const auto mask = _mm512_set1_epi32((1U << bits) - 1);
    for (const auto& list : ranges) {
        *views++ = {out, out + list.count};
        auto position = list.first * bits;
        for (std::size_t i = 0; i < list.count; i += 16, position += 16 * bits) {
            // A group of 16 IDs spans at most 17 words, even at 31 bits.
            const auto* source = words + position / 32;
            const auto at = _mm512_add_epi32(starts, _mm512_set1_epi32(position & 31));
            const auto index = _mm512_srli_epi32(at, 5);
            const auto shift = _mm512_and_si512(at, _mm512_set1_epi32(31));
            const auto lo = _mm512_permutexvar_epi32(index, _mm512_loadu_si512(source));
            const auto hi = _mm512_permutexvar_epi32(index, _mm512_loadu_si512(source + 1));
            const auto merged = _mm512_or_si512(
                _mm512_srlv_epi32(lo, shift),
                _mm512_sllv_epi32(hi, _mm512_sub_epi32(_mm512_set1_epi32(32), shift)));
            // The next list overwrites any extra lanes. Scratch has a guard tail.
            _mm512_storeu_si512(out + i, _mm512_and_si512(merged, mask));
        }
        out += list.count;
    }
}
}  // namespace

void PostingLists::unpack(const std::vector<Range>& ranges, std::vector<std::int32_t>& scratch,
                          std::vector<View>& views) const {
    std::size_t total = 16;
    for (const auto& list : ranges)
        total += list.count;
    if (scratch.size() < total)
        scratch.resize(total);
    views.resize(ranges.size());
    auto* out = scratch.data();
    if (__builtin_cpu_supports("avx512f"))
        return unpack_avx512(ids_.data(), ids_.bits(), ranges, out, views.data());
    auto* view = views.data();
    for (const auto& list : ranges) {
        *view++ = {out, out + list.count};
        for (std::size_t i = 0; i < list.count; ++i)
            *out++ = ids_[list.first + i];
    }
}
}  // namespace tieranns
