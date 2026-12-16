#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace tieranns {
// Precompute the prefix lengths once per index. A query selects a row using
// the duplicate fraction in the first ten posting lists.
class PruningTable {
   public:
    static constexpr std::size_t probe_lists = 10;
    static constexpr std::size_t minimum_ids = 128;
    struct Decision {
        std::size_t prefix;
        float weight;
    };

    explicit PruningTable(std::size_t heads)
        : prefixes_{prefix(heads, .50), prefix(heads, .28), prefix(heads, .15)} {}

    Decision select(double ratio, std::size_t ids, std::size_t lists) const {
        if (ids < minimum_ids || ratio < .020)
            return {lists, 1.f};
        const unsigned bin = ratio < .030 ? 0 : ratio < .045 ? 1 : 2;
        if (prefixes_[bin] >= lists)
            return {lists, 1.f};
        return {prefixes_[bin], bin < 2 ? .99f : 1.f};
    }

   private:
    static std::size_t prefix(std::size_t heads, double fraction) {
        return std::max(probe_lists, static_cast<std::size_t>(std::nearbyint(heads * fraction)));
    }
    std::array<std::size_t, 3> prefixes_;
};
}  // namespace tieranns
