#include "tieranns/pq_storage.h"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "tieranns/posting_lists.h"
#include "tieranns/pq.h"

namespace {
using namespace tieranns;
using Id = std::int32_t;
using Ids = std::vector<Id>;
void require(bool condition) {
    if (!condition)
        throw std::runtime_error("PQ storage invariant failed");
}
void write(std::ofstream& output, Id id) {
    output.write(reinterpret_cast<const char*>(&id), sizeof(id));
}
void check(const std::filesystem::path& file, Id n, Id width, const Ids& heads,
           bool legacy = false) {
    HeadIdMap map(heads);
    HeadBitmap bitmap(map, n);
    Ids ids;
    for (Id i = 0; i < n; ++i)
        if (legacy || std::find(heads.begin(), heads.end(), i) == heads.end())
            ids.push_back(i);
    {
        std::ofstream out(file, std::ios::binary);
        write(out, heads.size());
        write(out, n);
        for (std::size_t i = 0; i < heads.size(); ++i)
            write(out, i ? 0 : ids.size());
        for (auto id : ids)
            write(out, id);
    }
    PostingLists lists(file, heads.size(), n, &bitmap, 2);
    require(lists.references_heads() == legacy);
    if (!ids.empty()) {
        std::mt19937 rng(n);
        std::shuffle(ids.begin(), ids.end(), rng);
        const auto original = ids.size();
        while (ids.size() < 1047)
            ids.push_back(ids[ids.size() % original]);
    }
    std::mt19937 rng(42);
    std::vector<std::uint8_t> codes(n * width);
    for (auto& c : codes)
        c = rng();
    {
        std::ofstream out(file, std::ios::binary);
        write(out, n);
        write(out, width);
        out.write(reinterpret_cast<const char*>(codes.data()), codes.size());
    }
    PqStorage storage;
    storage.load(file, n, width, map, lists.references_heads() ? nullptr : &bitmap);
    Ids sorted = heads;
    std::sort(sorted.begin(), sorted.end());
    const bool compact =
        !legacy && std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
    require(storage.rows() == n - (compact ? static_cast<Id>(heads.size()) : 0));
    require(storage.bytes() == static_cast<std::size_t>(storage.rows() * width));
    Ids scratch;
    const auto* rows = storage.resolve(ids, map, scratch);
    std::vector<bool> visited(storage.rows());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        require(0 <= rows[i] && rows[i] < storage.rows());
        visited[rows[i]] = true;
        require(std::equal(codes.data() + ids[i] * width, codes.data() + (ids[i] + 1) * width,
                           storage.data() + rows[i] * width));
    }
    if (compact)
        require(std::find(visited.begin(), visited.end(), false) == visited.end());
    // The physical row must never leak into heap IDs or the I/O scheduler.
    std::vector<float> adc(256 * width);
    for (auto& d : adc)
        d = rng() % 900;
    for (bool quantized : {false, true}) {
        PqDistanceTable table(adc, quantized);
        using Results = std::vector<std::pair<Id, float>>;
        auto emit = [](void* state, const Id* ids, const float* scores, std::size_t n) {
            auto& output = *static_cast<Results*>(state);
            for (std::size_t i = 0; i < n; ++i)
                output.emplace_back(ids[i], scores[i]);
        };
        Results before, after;
        table.scan_candidates(codes.data(), ids, emit, &before);
        table.scan_candidates(storage.data(), ids, emit, &after, rows);
        require(before.size() == ids.size() && before == after);
    }
    if (storage.rows() > 1) {
        auto start = std::size_t(storage.rows() / 2) * width;
        std::vector<std::uint8_t> suffix(storage.data() + start, storage.data() + storage.bytes());
        storage.release_prefix(start);
        require(std::equal(suffix.begin(), suffix.end(), storage.data() + start));
    }
    auto row_count = storage.rows();
    storage.release_prefix(storage.bytes());
    require(storage.bytes() == 0 && storage.rows() == row_count);
    Ids resolved;
    const auto* mapped = storage.resolve(ids, map, resolved);
    for (std::size_t i = 0; i < ids.size(); ++i)
        require(rows[i] == mapped[i]);
}
}  // namespace
int main() {
    // Match a Head outside the first parallel slice. Preserve ordering and the
    // unaligned tail across independently encoded chunks and all bit widths.
    constexpr std::size_t first = 65536;
    Ids stream(2 * first + 13);
    for (unsigned bits = 1; bits <= 31; ++bits) {
        const auto limit = (1U << bits) - 1;
        for (std::size_t i = 0; i < stream.size(); ++i)
            stream[i] = (i * 127U) % limit;
        stream[first * 2 - 42] = limit;
        tieranns::PackedIds packed;
        packed.reset(stream.size(), limit);
        const auto match = [limit](std::uint32_t id) { return id == limit; };
        require(!packed.append_chunk(stream.data(), first, 2, match));
        require(packed.append_chunk(stream.data() + first, stream.size() - first, 2, match));
        for (std::size_t i = 0; i < stream.size(); ++i)
            require(packed[i] == static_cast<std::uint32_t>(stream[i]));
    }
    const auto file =
        std::filesystem::current_path() / ("pq-storage-test-" + std::to_string(getpid()) + ".bin");
    check(file, 10, 25, {0, 2, 6, 8});
    check(file, 10, 32, {0, 2, 6, 8});             // multi-step relocation
    check(file, 10, 16, {9, 2, 4, 8, 0, 1});       // unsorted
    check(file, 10, 7, {9, 2, 4, 8, 0, 1}, true);  // legacy postings include a Head
    check(file, 10, 16, {1, 1, 4, 8});             // duplicate head IDs
    check(file, 10, 48, {7, 8, 9});                // cycles consisting solely of Heads
    check(file, 4, 32, {0, 1, 2, 3});              // no non-Heads
    Ids sparse(48);
    std::iota(sparse.begin(), sparse.end(), 0);
    sparse.back() = 499;
    check(file, 500, 64, sparse);
    std::mt19937 rng(13);
    Ids ids(2048);
    std::iota(ids.begin(), ids.end(), 0);
    for (int count : {1, 128, 512, 1024, 2011}) {
        std::shuffle(ids.begin(), ids.end(), rng);
        Ids subset(ids.begin(), ids.begin() + count);
        check(file, ids.size(), 32, subset);
        std::sort(subset.begin(), subset.end());
        check(file, ids.size(), 32, subset);
    }
    std::filesystem::remove(file);
}
