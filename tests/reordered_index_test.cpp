#include "tieranns/reordered_index.h"

#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "tieranns/config.h"
#include "tieranns/prefetch_cache.h"

namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class T>
void put(std::vector<std::uint8_t>& bytes, std::size_t offset, T value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}
void save(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    check(bool(out), "fixture write failed");
}
}  // namespace
int main(int argc, char** argv) {
    try {
        const auto io_backend =
            argc > 1 ? tieranns::parse_ssd_backend(argv[1]) : tieranns::SsdBackend::Automatic;
        const auto root =
            std::filesystem::current_path() / ("reordered_fixture_" + std::to_string(getpid()));
        std::filesystem::create_directory(root);
        struct Cleanup {
            std::filesystem::path path;
            ~Cleanup() {
                std::error_code error;
                std::filesystem::remove_all(path, error);
            }
        } cleanup{root};
        {
            tieranns::Config config;
            config.dataset.index_directory = root / "index";
            config.dataset.reordered_index = root / "index/custom.bin";
            config.dataset.base_vectors = root / "raw.bin";
            config.dataset.pq_codes = root / "pq.bin";
            config.dataset.pq_codebook = root / "codebook.bin";
            config.dataset.pq_bytes = 32;
            config.build.build_reordered_index = true;
            config.search.enable_reorder_index = false;
            config.search.rerank_candidates = 75;
            config.save(root / "config.ini");
            const auto reloaded = tieranns::Config::load(root / "config.ini");
            check(reloaded.build.build_reordered_index && !reloaded.search.enable_reorder_index &&
                      reloaded.dataset.reordered_index == config.dataset.reordered_index &&
                      reloaded.dataset.pq_bytes == 32 && reloaded.search.rerank_candidates == 75,
                  "reordered config must survive serialization");
        }
        constexpr int count = 100, dimension = 128;
        std::vector<std::uint8_t> raw(8 + count * dimension);
        put(raw, 0, std::int32_t(count));
        put(raw, 4, std::int32_t(dimension));
        for (int id = 0; id < count; ++id)
            for (int col = 0; col < dimension; ++col)
                raw[8 + id * dimension + col] = (id * 7 + col * 3 + id * col) % 256;
        save(root / "raw.bin", raw);
        std::vector<std::uint8_t> fusion(5 * 4096);
        put(fusion, 0, std::int32_t(3));
        put(fusion, 4, std::int32_t(count));
        put(fusion, 8, std::int32_t(dimension));
        put(fusion, 12, std::int32_t(1));
        auto list = [&](int id, int page, int offset, int elements, int pages) {
            const auto start = 16 + id * 12;
            put(fusion, start, std::int32_t(page));
            put(fusion, start + 4, std::uint16_t(offset));
            put(fusion, start + 6, std::int32_t(elements));
            put(fusion, start + 10, std::uint16_t(pages));
        };
        list(0, 0, 3500, 40, 3);
        list(1, 0, 0, 3, 1);
        list(2, 2, 1024, 7, 1);
        for (int id = 0; id < count; ++id)
            put(fusion, 16 + 36 + id * 4, std::int32_t(-1));
        auto record = [&](int id, int owner, std::size_t offset) {
            put(fusion, 16 + 36 + id * 4, std::int32_t(owner));
            put(fusion, 4096 + offset, std::int32_t(id));
            std::memcpy(fusion.data() + 4096 + offset + 4, raw.data() + 8 + id * dimension,
                        dimension);
        };
        for (int id = 0; id < 40; ++id)
            record(id, 0, 3500 + id * 132);
        for (int id = 40; id < 43; ++id)
            record(id, 1, (id - 40) * 132);
        for (int id = 43; id < 50; ++id)
            record(id, 2, 2 * 4096 + 1024 + (id - 43) * 132);
        // An old cut layout may retain a mapping but omit the actual record.
        put(fusion, 16 + 36 + 51 * 4, std::int32_t(0));
        save(root / "fusion.bin", fusion);
        {
            const auto path = root / "layout.ini";
            const auto write_config = [&](const char* filename, const char* settings) {
                std::ofstream config(path);
                config << "[dataset]\nbase_vectors=raw.bin\npq_codes=pq.bin\n"
                          "pq_codebook=codebook.bin\nindex_directory=index\nreordered_index="
                       << filename << "\n[build]\nbuild_reordered_index=true\n[search]\n"
                       << settings;
            };
            write_config("", "");
            check(!tieranns::Config::load(path).search.enable_reorder_index,
                  "raw-only search must ignore build flags");
            check(tieranns::Config::load(path, true).search.enable_reorder_index,
                  "build-search must use the planned Fusion layout");
            write_config("", "enable_reorder_index=true\n");
            check(tieranns::Config::load(path).search.enable_reorder_index,
                  "explicit Fusion search must not silently switch to raw");
            std::filesystem::create_directories(root / "index");
            save(root / "index/SPTAGFusionIndex.bin", fusion);
            write_config("", "");
            const auto defaults = tieranns::Config::load(path).search;
            check(defaults.enable_reorder_index,
                  "an available Fusion file should select reordered reads by default");
            write_config("missing.bin", "");
            check(!tieranns::Config::load(path).search.enable_reorder_index,
                  "a custom path must take precedence over the standard filename");
            write_config("fusion.bin", "");
            check(tieranns::Config::load(path).search.enable_reorder_index,
                  "custom Fusion file not detected");
            write_config("fusion.bin", "enable_reorder_index=false\n");
            check(!tieranns::Config::load(path).search.enable_reorder_index &&
                      !tieranns::Config::load(path, true).search.enable_reorder_index,
                  "explicit raw search must override the available and planned layouts");
        }
        tieranns::ReorderedIndex index(root / "fusion.bin", count, 3, dimension, 1);
        check(index.stored_vectors() == 50, "stored vector count mismatch");
        tieranns::SsdReader reader(root / "fusion.bin", 1, 2, io_backend);
        tieranns::ReorderedReadWorkspace workspace;
        std::vector<std::uint8_t> output;
        const std::vector<std::int32_t> ids{50, 0, 39, 40, 41, 43};
        {
            tieranns::PrefetchCache cache;
            cache.reset(32768, 8);
            check(cache.offer(0, reader, &index) && cache.offer(39, reader, &index) &&
                      cache.pending_reads() == 1 && cache.submissions() == 0,
                  "pending owners must deduplicate before their first submission");
            cache.flush(reader);
            check(!cache.offer(39, reader, &index) && cache.pending_reads() == 0 &&
                      cache.submissions() == 1,
                  "flush must account for exactly one I/O submission");
            cache.offer(43, reader, &index);  // Fetched, but its final owner is ineligible.
            cache.offer(0, reader, &index);   // Must not issue the same block twice.
            cache.flush(reader);
            const auto prefetched = cache.finish(reader);
            check(prefetched.requests == 2, "prefetch must deduplicate owners across batches");
            auto& cached = cache.views(reader);
            const std::vector<std::int32_t> final_ids{51, 0, 39, 40, 41, 43};
            index.submit_vectors(final_ids, 4, reader, output, workspace, &cached);
            const auto usage = cache.usage();
            const auto remainder =
                index.complete_vectors(final_ids, 4, reader, root / "raw.bin", output, workspace);
            check(workspace.found == std::vector<std::uint8_t>({1, 1, 1, 1, 1, 0}),
                  "prefetch must preserve final owner eligibility and cut-record fallback");
            check(remainder.disk.requests == 2 && remainder.fallback_vectors == 1 &&
                      usage.unused_requests == 1,
                  "cached blocks must avoid rereads and count an evicted owner as unused");
            for (std::size_t i = 0; i < 5; ++i)
                check(std::memcmp(output.data() + i * dimension,
                                  raw.data() + 8 + final_ids[i] * dimension, dimension) == 0,
                      "cached and final vectors must match the original bytes");
        }
        // Owner 2 shares a merged read with owner 0. Only a required ID
        // may qualify it, regardless of whether its bytes have arrived.
        for (std::size_t required : {4, 5}) {
            tieranns::PrefetchCache cache;
            cache.reset(32768, 8);
            for (int id : {0, 43, 40})
                cache.offer(id, reader, &index);
            cache.flush(reader);
            check(cache.token_for_owner(0) == cache.token_for_owner(2),
                  "fixture must exercise a merged token");
            const std::vector<std::int32_t> final_ids{51, 0, 39, 40, 43, 41, 43, 50};
            std::vector<int> visits(final_ids.size());
            tieranns::DiskReadStats reads;
            const auto consume = [&](std::size_t pos, const std::uint8_t* data) {
                check(pos < final_ids.size() && ++visits[pos] == 1, "incorrect candidate position");
                check(
                    std::memcmp(data, raw.data() + 8 + final_ids[pos] * dimension, dimension) == 0,
                    "incremental scoring received incorrect bytes");
            };
            check(index.visit_prefetched(final_ids, required, reader, cache, workspace, reads,
                                         consume),
                  "fully cached final set must be consumed incrementally");
            check(reads.requests == cache.queued_stats().requests &&
                      cache.usage().unused_requests == 0,
                  "merged block should be consumed exactly once");
            check(visits[0] == 0, "cut record must wait for raw fallback");
            const auto missing = index.read_missing(final_ids, required, reader, root / "raw.bin",
                                                    workspace, consume);
            check(missing.fallback_vectors == 1 && missing.disk.requests == 1,
                  "cut fallback mismatch");
            const int eligible = required == 5;
            check(visits == std::vector<int>({1, 1, 1, 1, eligible, 1, eligible, 0}),
                  "incorrect optional or duplicate owner eligibility");
        }
        {
            tieranns::PrefetchCache cache;
            cache.reset(32768, 1);
            cache.offer(0, reader, &index);
            cache.flush(reader);
            check(!cache.offer(40, reader, &index), "second owner must be deferred");
            tieranns::DiskReadStats reads;
            bool visited = false;
            check(!index.visit_prefetched(
                      ids, 4, reader, cache, workspace, reads,
                      [&](std::size_t, const std::uint8_t*) { visited = true; }) &&
                      !visited,
                  "partial cache must stay intact for the ordinary missed-block path");
            cache.finish(reader);
            auto& cached = cache.views(reader);
            index.submit_vectors(ids, 4, reader, output, workspace, &cached);
            const auto remainder =
                index.complete_vectors(ids, 4, reader, root / "raw.bin", output, workspace);
            check(remainder.disk.requests == 2 && cache.usage().unused_requests == 0 &&
                      workspace.found == std::vector<std::uint8_t>({1, 1, 1, 1, 1, 0}),
                  "bounded cache must reuse the streamed block and recover remaining IDs");
        }
        {
            // All these owner IDs collide in the small direct-address hash.
            // Insert out of order, then account usage after views are sorted.
            tieranns::SsdReader raw_reader(root / "raw.bin", dimension, 8, io_backend);
            tieranns::PrefetchCache cache;
            cache.reset(32768, 8);
            for (int id : {64, 0, 32, 16, 48})
                check(cache.offer(id, raw_reader, nullptr), "colliding owner was lost");
            check(cache.pending_reads() == 5, "owner collisions must preserve pending reads");
            cache.flush(raw_reader);
            const auto stats = cache.finish(raw_reader);
            auto& views = cache.views(raw_reader);
            check(stats.requests >= 1 && stats.requests <= 5 && views.size() == 5,
                  "colliding owners must each retain a readable cache entry");
            for (auto& view : views) {
                const auto offset = 8 + view.owner * dimension - view.range.offset;
                check(std::memcmp(view.data + offset, raw.data() + 8 + view.owner * dimension,
                                  dimension) == 0,
                      "hash lookup or sorted view changed the cached vector");
            }
            check(cache.usage().unused_requests == stats.requests,
                  "unconsumed merged reads must all count as unused");
            for (auto& view : views)
                view.used = view.owner == 16;
            check(cache.usage().unused_requests == stats.requests - 1,
                  "usage must follow tokens after owner sorting");
            cache.reset(4096, 8);
            cache.offer(0, raw_reader, nullptr);
            cache.offer(64, raw_reader, nullptr);
            cache.flush(raw_reader);
            cache.finish(raw_reader);
            auto& bounded = cache.views(raw_reader);
            for (const auto& view : bounded)
                check(view.data != nullptr,
                      "deferred cache entries must not expose invalid tokens");
        }
        for (int iteration = 0; iteration < 3; ++iteration) {
            const auto stats =
                index.read_vectors(ids, 4, reader, root / "raw.bin", output, workspace);
            check(stats.disk.requests == (reader.read_alignment() == 512 ? 3 : 2) &&
                      stats.fallback_vectors == 1,
                  "requests must merge by block and fall back only for required missing IDs");
            // Two Fusion spans (6144 + 512) and one raw-vector fallback (512).
            const auto expected_bytes = reader.read_alignment() == 512 ? 7168 : 16384;
            check(stats.disk.bytes == static_cast<std::size_t>(expected_bytes),
                  "trimmed reads must cover all records without page padding");
            check(workspace.found == std::vector<std::uint8_t>({1, 1, 1, 1, 1, 0}),
                  "optional candidates in requested blocks must be returned without extra reads");
            for (std::size_t i = 0; i < ids.size(); ++i)
                if (workspace.found[i])
                    check(std::memcmp(output.data() + i * dimension,
                                      raw.data() + 8 + ids[i] * dimension, dimension) == 0,
                          "reordered read returned wrong original vector bytes");
        }
        const auto merged =
            index.read_vectors({0, 43}, 2, reader, root / "raw.bin", output, workspace);
        check(merged.disk.requests == 1 &&
                  merged.disk.bytes == (reader.read_alignment() == 512 ? 7168 : 12288),
              "adjacent or overlapping ranges must coalesce without read amplification");
        check(std::memcmp(output.data(), raw.data() + 8, dimension) == 0 &&
                  std::memcmp(output.data() + dimension, raw.data() + 8 + 43 * dimension,
                              dimension) == 0,
              "merged reads must decode each owner's records at the correct offset");
        const auto missing =
            index.read_vectors({51}, 1, reader, root / "raw.bin", output, workspace);
        check(missing.disk.requests == 2 && missing.fallback_vectors == 1 && workspace.found[0],
              "mapped-but-absent vector must be fetched from the raw file");
        check(std::memcmp(output.data(), raw.data() + 8 + 51 * dimension, dimension) == 0,
              "raw fallback mismatch");
        const auto none =
            index.read_vectors({0, 40, 43}, 0, reader, root / "raw.bin", output, workspace);
        check(none.disk.requests == 0 &&
                  std::count(workspace.found.begin(), workspace.found.end(), 1) == 0,
              "unrequested optional blocks must not trigger reads");
        bool rejected = false;
        try {
            tieranns::ReorderedIndex wrong(root / "fusion.bin", count, 3, 127, 1);
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "incompatible reordered header must be rejected");
        for (std::int32_t invalid_owner : {-2, 3}) {
            auto invalid = fusion;
            put(invalid, 16 + 36, invalid_owner);
            save(root / "invalid.bin", invalid);
            rejected = false;
            try {
                tieranns::ReorderedIndex wrong(root / "invalid.bin", count, 3, dimension, 1);
            } catch (const std::exception&) {
                rejected = true;
            }
            check(rejected, "invalid owner must be rejected before bit packing");
        }
        {
            // A valid 1D block with more than 21 count bits. No data reads
            // are needed to check the overflow descriptor or sentinel values.
            constexpr std::int32_t length = 1 << 21;
            constexpr std::int32_t start = (16 + 12 + length * 4 + 4095) / 4096;
            constexpr std::uint16_t pages = length * 5 / 4096;
            std::vector<std::uint8_t> header(start * 4096);
            put(header, 0, std::int32_t(1));
            put(header, 4, length);
            put(header, 8, std::int32_t(1));
            put(header, 12, start);
            put(header, 22, length);
            put(header, 26, pages);
            save(root / "large.bin", header);
            std::filesystem::resize_file(root / "large.bin", (start + pages) * 4096);
            tieranns::ReorderedIndex large(root / "large.bin", length, 1, 1, 1);
            const auto block = large.block_for_vector(length - 1, 512);
            check(large.stored_vectors() == length && block.owner == 0 &&
                      block.range.offset == start * 4096 && block.range.bytes == pages * 4096,
                  "large block count must round-trip through the overflow descriptor");
        }
        fusion[16 + 10] = 0;
        save(root / "invalid.bin", fusion);
        rejected = false;
        try {
            tieranns::ReorderedIndex wrong(root / "invalid.bin", count, 3, dimension, 1);
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "out-of-bounds reordered blocks must be rejected");
        std::cout << "Tested SSD backend=" << reader.backend_name()
                  << " fixed_buffers=" << reader.uses_registered_buffers() << '\n';
        std::cout << "Reordered grouping, extra candidates, fallback, buffer growth, reuse and "
                     "corruption checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
