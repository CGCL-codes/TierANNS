#include "tieranns/boundary_pruning.h"

#include <random>
#include <stdexcept>
#include <unordered_set>

namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("boundary pruning disagrees with the reference");
}
}  // namespace

int main() {
    const tieranns::PruningTable sift(319), deep(304);
    check(sift.select(.10, 127, 319).prefix == 319);
    check(sift.select(.019, 200, 319).prefix == 319);
    check(sift.select(.020, 200, 319).prefix == 160);
    check(sift.select(.030, 200, 319).prefix == 89);
    check(sift.select(.045, 200, 319).prefix == 48);
    check(deep.select(.02, 200, 304).prefix == 152);
    check(deep.select(.03, 200, 304).prefix == 85);
    check(deep.select(.05, 200, 304).prefix == 46);
    check(deep.select(.03, 200, 304).weight == .99f);
    check(deep.select(.03, 200, 40).weight == 1.f);

    // Cross-check both the prefilter and the direct hash path, including
    // duplicates whose first and second occurrences are both in the tail.
    std::mt19937 rng(42);
    tieranns::BoundaryPruner pruner;
    bool sparse = false, direct = false;
    for (int trial = 0; trial < 300; ++trial) {
        const int heads = 10 + rng() % 128;
        const tieranns::PruningTable table(heads);
        std::vector<std::vector<int>> lists(heads);
        std::vector<tieranns::PostingLists::View> views;
        std::size_t total = 0;
        const unsigned limit = trial % 2 ? 19 : 70;
        const unsigned domain = 100 + rng() % 3500;
        for (auto& list : lists) {
            list.resize(1 + rng() % limit);
            for (auto& id : list)
                id = rng() % domain;
            views.push_back({list.data(), list.data() + list.size()});
            total += list.size();
        }
        pruner.reset(total + 1);
        pruner.mark_head(7);
        std::vector<int> actual, expected;
        const auto stats = pruner.filter(views, table, actual);
        sparse |= stats.prefilter_used;
        direct |= stats.applied && !stats.prefilter_used;
        std::unordered_set<int> seen, accepted{7};
        std::size_t probe = 0, prefix = heads;
        for (int i = 0; i < heads; ++i) {
            if (i == 10) {
                const auto duplicates = probe - seen.size();
                check(stats.probe_ids == probe && stats.probe_duplicates == duplicates);
                prefix = table.select(double(duplicates) / probe, probe, heads).prefix;
            }
            for (int id : lists[i]) {
                probe += i < 10;
                const bool repeated = !seen.insert(id).second;
                if ((std::size_t(i) < prefix || repeated) && accepted.insert(id).second)
                    expected.push_back(id);
            }
        }
        check(stats.lookup_used == (probe >= tieranns::PruningTable::minimum_ids));
        check(stats.applied == (prefix < std::size_t(heads)));
        check(actual == expected && stats.scanned_ids == total && stats.protected_lists == prefix);
        check(stats.unique_candidates == seen.size() - seen.count(7));
    }
    check(sparse && direct);
}
