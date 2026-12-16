#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tieranns {
// Exact per-query state in reusable contiguous storage. Epochs replace table
// clears; flags combine seen, accepted and Head membership in one lookup.
class CandidateSet {
   public:
    struct Observation {
        bool duplicate;
        bool accepted;
        bool exact_head;
    };
    void reset(std::size_t maximum_entries) {
        if (maximum_entries > std::numeric_limits<std::size_t>::max() / 4)
            throw std::length_error("candidate table is too large");
        std::size_t capacity = 16;
        while (capacity < maximum_entries * 2)
            capacity *= 2;
        if (capacity > keys_.size()) {
            keys_.resize(capacity);
            states_.assign(capacity, 0);
            epoch_ = 8;
        } else {
            epoch_ = static_cast<std::uint8_t>(epoch_ + 8);
            if (epoch_ == 0) {
                std::fill(states_.begin(), states_.end(), 0);
                epoch_ = 8;
            }
        }
        // A previous large query may have grown storage. Restrict this query's
        // hot range to its own bound instead of probing the entire allocation.
        mask_ = capacity - 1;
    }
    void mark_head(std::int32_t id) { slot(id) |= kHead; }
    // After the probe, an unpruned tail needs only first occurrence
    // membership. Every previous non-Head occurrence was already retained.
    bool accept_first(std::int32_t id) {
        auto& entry = slot(id);
        if (entry & (kSeen | kHead))
            return false;
        entry |= kSeen | kAccepted;
        return true;
    }
    Observation observe(std::int32_t id, bool require_duplicate) {
        auto& entry = slot(id);
        const auto flags = entry & 7;
        const bool duplicate = flags & kSeen;
        const bool accept = !(flags & (kAccepted | kHead)) && (!require_duplicate || duplicate);
        entry |= kSeen | (accept ? kAccepted : 0);
        return {duplicate, accept, bool(flags & kHead)};
    }

   private:
    static constexpr std::uint8_t kSeen = 1, kAccepted = 2, kHead = 4;
    std::vector<std::uint32_t> keys_;
    std::vector<std::uint8_t> states_;
    std::size_t mask_ = 0;
    std::uint8_t epoch_ = 0;
    std::uint8_t& slot(std::int32_t id) {
        const auto key = static_cast<std::uint32_t>(id);
        std::size_t index = (key * 0x9e3779b9U) & mask_;
        for (;;) {
            auto& entry = states_[index];
            if ((entry & 0xf8U) != epoch_) {
                entry = epoch_;
                keys_[index] = key;
                return entry;
            }
            if (keys_[index] == key)
                return entry;
            index = (index + 1) & mask_;
        }
    }
};
}  // namespace tieranns
