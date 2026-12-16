#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace SPTAG::COMMON {

// TierANNS serving only. A full 32-neighbor row occupies exactly 'bits' words.
// When many rows have trailing -1 slots, offsets can address only live edges.
class PackedHeadGraph {
   public:
    enum class Layout { Fixed, Trimmed, Auto };
    bool Pack(const std::int32_t* graph, std::int32_t rows, int width, int threads,
              Layout layout = Layout::Auto);
    bool Active() const { return data_ != nullptr; }
    bool Trimmed() const { return offsets_ != nullptr; }
    unsigned Bits() const { return bits_; }
    std::size_t Bytes() const { return bytes_; }
    std::uint64_t Edges() const { return edges_; }

    // Warm the offset first. Once the current row is decoded the predicted
    // next offset usually has arrived, so the data fetch can overlap L2 work.
    void PrefetchOffset(std::uint32_t row) const {
        if (offsets_)
            __builtin_prefetch(offsets_.get() + row);
    }
    void PrefetchRow(std::uint32_t row) const {
        const auto* words = Locate(row).words;
        __builtin_prefetch(words);
        __builtin_prefetch(words + 16);
        __builtin_prefetch(words + 16 + bits_ / 2);
    }

    void Decode(std::uint32_t row, std::int32_t* out) const {
        const auto at = Locate(row);
        if (__builtin_cpu_supports("avx512f"))
            DecodeSimd(at, out);
        else
            DecodeScalar(at, out);
        RestoreMarker(row, out);
    }
    void DecodeScalar(std::uint32_t row, std::int32_t* out) const {
        DecodeScalar(Locate(row), out);
        RestoreMarker(row, out);
    }

   private:
    using Marker = std::pair<std::uint32_t, std::int32_t>;
    std::vector<Marker> markers_;
    std::uint64_t mask_[4]{};
    void RestoreMarker(std::uint32_t row, std::int32_t* out) const {
        if (markers_.empty() || !(mask_[(row >> 6) & 3] & (1ULL << (row & 63))))
            return;
        auto it = std::lower_bound(markers_.begin(), markers_.end(), row,
                                   [](const Marker& a, std::uint32_t b) { return a.first < b; });
        if (it != markers_.end() && it->first == row)
            out[31] = it->second;
    }
    struct Position {
        const std::uint32_t* words;
        unsigned shift, count;
    };
    Position Locate(std::uint32_t row) const {
        if (!offsets_)
            return {data_.get() + std::size_t(row) * bits_, 0, 32};
        const auto first = offsets_[row];
        const auto bit = std::uint64_t(first) * bits_;
        return {data_.get() + bit / 32, static_cast<unsigned>(bit & 31), offsets_[row + 1] - first};
    }
    void DecodeScalar(Position at, std::int32_t* out) const {
        const auto mask = (1u << bits_) - 1;
        for (unsigned i = 0; i < at.count; ++i) {
            const unsigned pos = at.shift + i * bits_;
            const auto* p = at.words + pos / 32;
            const auto value = ((std::uint64_t(p[1]) << 32 | p[0]) >> (pos & 31)) & mask;
            out[i] = static_cast<std::int32_t>(value) - 1;
        }
        for (unsigned i = at.count; i < 32; ++i)
            out[i] = -1;
    }
    __attribute__((target("avx512f"))) void DecodeSimd(Position at, std::int32_t* out) const {
        const auto lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const auto starts = _mm512_mullo_epi32(lanes, _mm512_set1_epi32(bits_));
        const auto mask = _mm512_set1_epi32((1u << bits_) - 1);
        const auto ones = _mm512_set1_epi32(1);
        for (unsigned i = 0; i < 32; i += 16) {
            const auto bit = at.shift + i * bits_;
            const auto* src = at.words + bit / 32;
            const auto pos = _mm512_add_epi32(starts, _mm512_set1_epi32(bit & 31));
            const auto index = _mm512_srli_epi32(pos, 5);
            const auto shift = _mm512_and_si512(pos, _mm512_set1_epi32(31));
            const auto lo = _mm512_permutexvar_epi32(index, _mm512_loadu_si512(src));
            const auto hi = _mm512_permutexvar_epi32(index, _mm512_loadu_si512(src + 1));
            const auto merged = _mm512_or_si512(
                _mm512_srlv_epi32(lo, shift),
                _mm512_sllv_epi32(hi, _mm512_sub_epi32(_mm512_set1_epi32(32), shift)));
            const auto valid =
                _mm512_cmplt_epi32_mask(lanes, _mm512_set1_epi32(int(at.count) - int(i)));
            const auto ids = _mm512_maskz_and_epi32(valid, mask, merged);
            _mm512_storeu_si512(out + i, _mm512_sub_epi32(ids, ones));
        }
    }

    std::unique_ptr<std::uint32_t[]> data_, offsets_;
    std::size_t bytes_ = 0;
    std::uint64_t edges_ = 0;
    unsigned bits_ = 0;
};

}  // namespace SPTAG::COMMON
