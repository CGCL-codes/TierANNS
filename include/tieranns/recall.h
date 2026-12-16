#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tieranns/config.h"

namespace tieranns {

struct RecallMetrics {
    double recall = std::numeric_limits<double>::quiet_NaN();
    double id_recall = std::numeric_limits<double>::quiet_NaN();
    double perfect_query_fraction = std::numeric_limits<double>::quiet_NaN();
};

// Keep the entire equivalence class at rank K. A boundary match can fill
// one of its slots, never the slot of a missing strictly closer neighbor.
class RecallEvaluator {
   public:
    template <class T>
    RecallEvaluator(const DatasetConfig& data, const std::vector<T>& queries, std::size_t k);

    template <class Neighbor>
    RecallMetrics evaluate(const std::vector<std::vector<Neighbor>>& results) const {
        if (rows_.empty())
            return {};
        if (results.size() != rows_.size())
            throw std::runtime_error("recall query count mismatch");
        std::size_t hits = 0, id_hits = 0, perfect = 0;
        for (std::size_t q = 0; q < results.size(); ++q) {
            const auto& result = results[q];
            if (result.size() != k_)
                throw std::runtime_error("recall result width mismatch");
            const auto& row = rows_[q];
            const auto first = ids_.begin() + row.offset;
            const auto end = first + row.count;
            std::size_t closer = 0, tied = 0;
            for (auto it = result.begin(); it != result.end(); ++it) {
                if (it->id < 0 || it->id >= base_count_ || !std::isfinite(it->distance))
                    throw std::runtime_error("invalid neighbor in recall evaluation");
                if (std::any_of(result.begin(), it, [&](const auto& n) { return n.id == it->id; }))
                    throw std::runtime_error("duplicate result ID in recall evaluation");
                const auto match = std::find(first, end, it->id);
                id_hits += match < first + k_;
                if (match < first + row.closer)
                    ++closer;
                else if (match != end || it->distance == row.open_cutoff)
                    ++tied;
            }
            const auto credit = closer + std::min(tied, k_ - row.closer);
            hits += credit;
            perfect += credit == k_;
        }
        const double queries = results.size();
        return {hits / (queries * k_), id_hits / (queries * k_), perfect / queries};
    }

   private:
    struct Row {
        std::size_t offset, count, closer;
        // If the truth ends in a tie, equally good IDs may lie outside the file.
        float open_cutoff = std::numeric_limits<float>::quiet_NaN();
    };
    std::vector<Row> rows_;
    std::vector<std::int32_t> ids_;
    std::size_t k_;
    std::int32_t base_count_ = 0;
};
}  // namespace tieranns
