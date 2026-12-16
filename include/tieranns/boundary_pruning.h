#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "tieranns/candidate_set.h"
#include "tieranns/posting_lists.h"
#include "tieranns/pruning_table.h"
#include "tieranns/repetition_filter.h"

namespace tieranns {

struct BoundaryPruningStats {
    std::size_t probe_lists = 0, probe_ids = 0, probe_duplicates = 0;
    std::size_t scanned_ids = 0, unique_candidates = 0, probe_candidates = 0;
    bool applied = false;
    std::size_t selected_lists = 0, protected_lists = 0;
    bool lookup_used = false;
    bool prefilter_used = false;
    std::size_t avoided_hash_lookups = 0;
    float boundary_weight = 1;
    double duplicate_ratio() const {
        return probe_ids ? static_cast<double>(probe_duplicates) / probe_ids : 0;
    }
};

// One reusable Seen table also records accepted IDs and Head membership.
// Even a rejected first occurrence is recorded, so later lists can admit it
// as a boundary candidate. Each accepted non-Head ID is scored only once.
class BoundaryPruner {
   public:
    void reset(std::size_t maximum_entries) {
        seen_.reset(maximum_entries);
        head_ids_.clear();
    }
    void mark_head(std::int32_t id) {
        seen_.mark_head(id);
        head_ids_.push_back(id);
    }
    bool possibly_repeated(std::int32_t id) const { return repetitions_.might_repeat(id); }

    BoundaryPruningStats filter(const std::vector<PostingLists::View>& lists,
                                const PruningTable& table, std::vector<std::int32_t>& output) {
        output.clear();
        BoundaryPruningStats stats;
        stats.selected_lists = lists.size();
        stats.probe_lists = std::min(PruningTable::probe_lists, lists.size());
        scan<false, true>(lists, 0, stats.probe_lists, stats, output);
        stats.probe_ids = stats.scanned_ids;
        stats.probe_candidates = output.size();
        stats.lookup_used = stats.probe_ids >= PruningTable::minimum_ids;
        const auto decision = table.select(stats.duplicate_ratio(), stats.probe_ids, lists.size());
        stats.protected_lists = decision.prefix;
        stats.applied = stats.protected_lists < lists.size();
        if (!stats.applied) {
            for (auto list = stats.probe_lists; list < lists.size(); ++list) {
                stats.scanned_ids += lists[list].size();
                for (auto id : lists[list])
                    if (seen_.accept_first(id))
                        output.push_back(id);
            }
            stats.unique_candidates = output.size();
            return stats;
        }
        stats.boundary_weight = decision.weight;
        std::size_t total = stats.probe_ids;
        for (auto list = stats.probe_lists; list < lists.size(); ++list)
            total += lists[list].size();
        stats.prefilter_used = total >= 1024 && total <= RepetitionFilter::kBuckets / 4;
        if (stats.prefilter_used) {
            repetitions_.clear();
            // Head IDs must never bypass membership checks on a singleton
            // posting occurrence. A seed makes each such ID a possible repeat.
            for (auto id : head_ids_)
                repetitions_.add(id);
            for (const auto& list : lists) {
                for (auto id : list)
                    repetitions_.add(id);
            }
            scan_sparse<false>(lists, stats.probe_lists, stats.protected_lists, stats, output);
            scan_sparse<true>(lists, stats.protected_lists, lists.size(), stats, output);
        } else {
            scan<false, false>(lists, stats.probe_lists, stats.protected_lists, stats, output);
            scan<true, false>(lists, stats.protected_lists, lists.size(), stats, output);
        }
        return stats;
    }

   private:
    CandidateSet seen_;
    RepetitionFilter repetitions_;
    std::vector<std::int32_t> head_ids_;
    template <bool RequireDuplicate>
    void scan_sparse(const std::vector<PostingLists::View>& lists, std::size_t begin,
                     std::size_t end, BoundaryPruningStats& stats,
                     std::vector<std::int32_t>& output) {
        for (auto list = begin; list < end; ++list) {
            stats.scanned_ids += lists[list].size();
            for (auto id : lists[list]) {
                if (!repetitions_.might_repeat(id)) {
                    ++stats.avoided_hash_lookups;
                    ++stats.unique_candidates;
                    if constexpr (!RequireDuplicate)
                        output.push_back(id);
                    continue;
                }
                const auto observed = seen_.observe(id, RequireDuplicate);
                stats.unique_candidates += !observed.duplicate && !observed.exact_head;
                if (observed.accepted)
                    output.push_back(id);
            }
        }
    }
    template <bool RequireDuplicate, bool Probe>
    void scan(const std::vector<PostingLists::View>& lists, std::size_t begin, std::size_t end,
              BoundaryPruningStats& stats, std::vector<std::int32_t>& output) {
        for (auto list = begin; list < end; ++list) {
            stats.scanned_ids += lists[list].size();
            for (auto id : lists[list]) {
                const auto observed = seen_.observe(id, RequireDuplicate);
                if constexpr (Probe)
                    stats.probe_duplicates += observed.duplicate;
                stats.unique_candidates += !observed.duplicate && !observed.exact_head;
                if (observed.accepted)
                    output.push_back(id);
            }
        }
    }
};

}  // namespace tieranns
