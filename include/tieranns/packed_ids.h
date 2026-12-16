#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tieranns/aligned_allocator.h"

namespace tieranns {
// Sequential writer and random reader for validated unsigned indexes. A
// separate final guard allows unaligned SIMD reads at the end of a list.
class PackedIds {
   public:
    void reset(std::uint64_t count, std::uint32_t max_id) {
        if (max_id > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("packed ID exceeds 31 bits");
        bits_ = 1;
        while ((1U << bits_) <= max_id)
            ++bits_;
        if (count > (std::numeric_limits<std::uint64_t>::max() - 31) / bits_)
            throw std::length_error("packed index too large");
        words_.assign((count * bits_ + 31) / 32 + 17, 0);
        word_ = used_ = partial_ = 0;
        remaining_ = count;
        max_id_ = max_id;
    }
    void append(std::uint32_t id) {
        if (!remaining_ || id > max_id_)
            throw std::out_of_range("invalid packed ID or index length");
        --remaining_;
        partial_ |= std::uint64_t(id) << used_;
        used_ += bits_;
        if (used_ >= 32) {
            words_[word_++] = static_cast<std::uint32_t>(partial_);
            partial_ >>= 32;
            used_ -= 32;
        }
        if (!remaining_)
            words_[word_] = static_cast<std::uint32_t>(partial_);
    }
    // Each group of 32 IDs ends on a word boundary for every bit width.
    // Threads can write disjoint spans while testing a read-only predicate
    // on valid IDs. Only the last chunk can end with a partial word.
    template <class Predicate>
    bool append_chunk(const std::int32_t* ids, std::size_t count, int threads, Predicate match) {
        if (used_ || count > remaining_ || (count != remaining_ && count % 32) || threads < 1)
            throw std::invalid_argument("misaligned packed ID chunk");
        const unsigned bits = bits_;
        const auto max_id = max_id_;
        auto* words = words_.data() + word_;
        constexpr std::size_t block = 8192;
        int invalid = 0, matched = 0;
#pragma omp parallel for num_threads(threads) if (threads > 1 && count >= 65536) \
    reduction(|                                                                  \
              : invalid, matched)
        for (std::size_t first = 0; first < count; first += block) {
            auto* out = words + (first / 32) * bits;
            const auto end = std::min(first + block, count);
            std::uint64_t pending = 0;
            unsigned used = 0;
            for (auto i = first; i < end; ++i) {
                const auto id = static_cast<std::uint32_t>(ids[i]);
                if (id > max_id) {
                    invalid = 1;
                    break;
                }
                matched |= match(id);
                pending |= std::uint64_t(id) << used;
                used += bits;
                if (used >= 32) {
                    *out++ = static_cast<std::uint32_t>(pending);
                    pending >>= 32;
                    used -= 32;
                }
            }
            if (used)
                *out = static_cast<std::uint32_t>(pending);
        }
        if (invalid)
            throw std::runtime_error("posting contains out-of-range vector ID");
        word_ += (count * bits + 31) / 32;
        remaining_ -= count;
        return matched != 0;
    }
    std::uint32_t operator[](std::uint64_t index) const {
        const auto position = index * bits_;
        const auto* p = data() + position / 32;
        const auto pair = p[0] | (std::uint64_t(p[1]) << 32);
        return (pair >> (position & 31)) & ((1U << bits_) - 1);
    }
    const std::uint32_t* data() const {
        return words_.data();
    }
    unsigned bits() const {
        return bits_;
    }
    std::size_t bytes() const {
        return words_.capacity() * sizeof(std::uint32_t);
    }

   private:
    std::vector<std::uint32_t, AlignedAllocator<std::uint32_t, 64>> words_;
    std::uint64_t word_ = 0, partial_ = 0, remaining_ = 0;
    std::uint32_t max_id_ = 0;
    unsigned bits_ = 1, used_ = 0;
};
}  // namespace tieranns
