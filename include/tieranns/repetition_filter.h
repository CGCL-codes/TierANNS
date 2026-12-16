#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace tieranns {
// A bucket seen once proves its ID occurs once globally. Collisions only
// create possible repeats; the exact candidate table confirms those IDs.
class RepetitionFilter {
   public:
    static constexpr std::size_t kBuckets = 1U << 16;
    void clear() {
        once_.fill(0);
        repeated_.fill(0);
    }
    void add(std::int32_t id) {
        const auto h = hash(id);
        const auto bit = std::uint64_t(1) << (h & 63);
        const auto word = h >> 6;
        repeated_[word] |= once_[word] & bit;
        once_[word] |= bit;
    }
    bool might_repeat(std::int32_t id) const {
        const auto h = hash(id);
        return (repeated_[h >> 6] >> (h & 63)) & 1;
    }

   private:
    alignas(64) std::array<std::uint64_t, kBuckets / 64> once_{};
    alignas(64) std::array<std::uint64_t, kBuckets / 64> repeated_{};
    static std::uint32_t hash(std::int32_t id) {
        const auto mixed = static_cast<std::uint32_t>(id) * 0x9e3779b9U;
        return (mixed ^ (mixed >> 16)) & (kBuckets - 1);
    }
};
}  // namespace tieranns
