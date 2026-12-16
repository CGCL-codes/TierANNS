#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

#include "tieranns/aligned_allocator.h"
#include "tieranns/candidate_set.h"
#include "tieranns/config.h"
#include "tieranns/head_ids.h"
#include "tieranns/posting_lists.h"
#include "tieranns/pq.h"
#include "tieranns/pq_overlap.h"
#include "tieranns/ssd_reader.h"

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
int main(int argc, char** argv) {
    try {
        const auto io_backend =
            argc > 1 ? tieranns::parse_ssd_backend(argv[1]) : tieranns::SsdBackend::Automatic;
        std::mt19937 random(42);
        std::uniform_real_distribution<float> value(10, 1000);
        {
            tieranns::HeapStabilityWindow window;
            require(!window.observe(32, 32) && !window.observe(0, 32) && !window.observe(0, 32) &&
                        !window.observe(0, 32),
                    "three quiet batches must not trigger stability");
            require(window.observe(0, 32) && window.transition_batch() == 5,
                    "four quiet complete batches must trigger stability");
            require(!window.observe(3, 32) && window.stable(),
                    "later heap updates must not restart the unstable stage");
            window.reset();
            window.observe(0, 32);
            window.observe(0, 32);
            window.observe(0, 32);
            require(!window.observe(0, 1) && !window.stable(),
                    "a partial tail is not a complete stability batch");
        }
        {
            tieranns::PostingOffsets offsets;
            const std::vector<std::uint64_t> expected{
                0, 0, (1ULL << 32) - 3, (1ULL << 32) + 5, (2ULL << 32) - 6, (2ULL << 32) + 11};
            for (auto offset : expected)
                offsets.append(offset);
            for (std::size_t i = 0; i < expected.size(); ++i) {
                require(offsets[i] == expected[i],
                        "posting offset high word lost at wrap boundary");
                if (i + 1 < expected.size())
                    require(offsets.length(i) == expected[i + 1] - expected[i],
                            "posting length lost across wrap");
            }
            tieranns::PostingOffsets many;
            many.reserve(3001);
            std::vector<std::uint64_t> prefix{0};
            many.append(0);
            for (int i = 0; i < 3000; ++i) {
                prefix.push_back(prefix.back() + random() % 1000000000);
                many.append(prefix.back());
            }
            for (std::size_t i = 0; i < prefix.size(); ++i)
                require(many[i] == prefix[i],
                        "posting prefix failed after multiple high-word wraps");
            require(many.storage_bytes() < prefix.size() * 8,
                    "compact prefix must reduce offset storage");
            bool rejected = false;
            try {
                offsets.append(expected.back() - 1);
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected, "non-monotonic posting prefix must fail");
        }
        tieranns::CandidateSet candidate_set;
        for (std::size_t rerank : {std::size_t(1), std::size_t(2), std::size_t(3), std::size_t(20),
                                   std::size_t(64), std::size_t(71), std::size_t(72),
                                   std::size_t(75), std::size_t(128), std::size_t(512)}) {
            for (std::size_t total :
                 {std::size_t(0), std::size_t(1), std::size_t(17), std::size_t(1000)}) {
                const auto base = rerank / 2;
                tieranns::ProgressPrefetchBudget budget(rerank, total);
                std::size_t previous = base;
                for (std::size_t done = 0; done <= total; ++done) {
                    const auto limit = budget.limit(done);
                    require(limit >= previous && limit <= rerank,
                            "progress prefetch budget must grow monotonically within bounds");
                    if (total) {
                        const auto expected =
                            base + (rerank - base) * done * done / (total * total);
                        require(limit == expected,
                                "progress prefetch budget differs from the quadratic rule");
                    } else
                        require(limit == base, "an empty PQ scan must retain its initial budget");
                    previous = limit;
                }
                if (total)
                    require(budget.limit(total + 1) == rerank,
                            "completed scans must clamp to the final rerank budget");
            }
        }
        {
            struct Scored {
                float distance;
                int id;
                bool operator<(const Scored& other) const {
                    return distance < other.distance ||
                           (distance == other.distance && id < other.id);
                }
            };
            // An approximately correct admission range must not be confused
            // with a max-heap array position. Check several query geometries.
            for (std::size_t final : {1U, 2U, 3U, 56U, 72U, 128U}) {
                std::vector<Scored> heap;
                for (int i = 0; i < 1000; ++i)
                    tieranns::bounded_heap_insert(heap, std::max<std::size_t>(150, final),
                                                  Scored{float(random() % 10000), i});
                const auto threshold = tieranns::approximate_heap_threshold(heap, final / 2);
                const auto admitted = std::count_if(
                    heap.begin(), heap.end(),
                    [&](const auto& candidate) { return candidate.distance < threshold; });
                require(admitted <= final / 2 + 8,
                        "approximate threshold admitted far too many retained candidates");
                require(std::is_heap(heap.begin(), heap.end()),
                        "threshold estimation must preserve the retained heap");
            }
        }
        for (int query = 0; query < 100; ++query) {
            candidate_set.reset(query % 2 ? 4096 : 1024);
            std::unordered_set<int> heads, seen, accepted;
            for (int i = 0; i < 23; ++i) {
                const int id = i == 0 ? 0 : (i == 1 ? 2147483647 : random() % 1024);
                heads.insert(id);
                candidate_set.mark_head(id);
            }
            for (int i = 0; i < 3000; ++i) {
                const int id = i % 17 == 0 ? 2147483647 : random() % 1024;
                const bool prune = i >= 1000;
                const bool duplicate = !seen.insert(id).second;
                const bool keep =
                    (!prune || duplicate) && !heads.count(id) && accepted.insert(id).second;
                const auto actual = candidate_set.observe(id, prune);
                require(actual.duplicate == duplicate && actual.accepted == keep &&
                            actual.exact_head == bool(heads.count(id)),
                        "reusable candidate state differs from exact reference sets");
            }
        }
        for (int dimension : {1, 16, 17, 25, 32, 33, 48, 64}) {
            std::vector<float> table(dimension * 256);
            for (float& item : table)
                item = value(random);
            tieranns::PqDistanceTable quantized(table, true), exact(table, false);
            const auto range = std::minmax_element(table.begin(), table.end());
            const float scale = (*range.second - *range.first) / 65535.0f;
            const float offset = *range.first * dimension;
            const double inverse = 65535.0 / (double(*range.second) - *range.first);
            for (int trial = 0; trial < 100; ++trial) {
                std::vector<std::uint8_t> code(dimension);
                for (auto& byte : code)
                    byte = random() % 256;
                float expected = 0;
                for (int sub = 0; sub < dimension; ++sub)
                    expected += table[sub * 256 + code[sub]];
                require(std::abs(exact.distance(code.data()) - expected) < 0.001,
                        "float ADC differs from scalar reference");
                require(std::abs(quantized.distance(code.data()) - expected) < dimension * 0.016,
                        "quantized ADC exceeds one-bin-per-subvector error bound");
                std::uint64_t bins = 0;
                for (int sub = 0; sub < dimension; ++sub)
                    bins += static_cast<std::uint16_t>(std::clamp(
                        (table[sub * 256 + code[sub]] - *range.first) * inverse, 0.0, 65535.0));
                require(
                    quantized.distance(code.data()) == static_cast<float>(bins) * scale + offset,
                    "SIMD quantization must match independent scalar bins bit for bit");
            }
        }
        for (float invalid :
             {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::quiet_NaN(), -1.0f}) {
            std::vector<float> table(256, 1.0f);
            table[255] = invalid;
            bool rejected = false;
            try {
                const tieranns::PqDistanceTable bad(table, true);
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected, "SIMD ADC validation must reject non-finite and negative values");
        }
        {
            std::vector<float> table(256, 1.0f);
            std::vector<std::uint8_t> code(1, 0);
            tieranns::PqDistanceTable compact;
            compact.reset(table, true, false);
            require(compact.distance(code.data()) == 1.0f,
                    "quantized-only serving lost its ADC values");
            bool rejected = false;
            try {
                compact.reference_distance(code.data());
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected, "a discarded ADC reference must fail explicitly");
            compact.reset(table, false, false);
            require(compact.reference_distance(code.data()) == 1.0f,
                    "float ADC must retain its exact table");
        }
        for (std::size_t subvectors : {1, 16, 32, 64}) {
            std::vector<std::uint8_t> query(subvectors * 4 + 1), centers(subvectors * 1024 + 1);
            for (auto& byte : query)
                byte = random() % 256;
            for (auto& byte : centers)
                byte = random() % 256;
            // Deliberately unaligned input; include the maximal squared distance.
            std::fill_n(query.data() + 1, 4, 0);
            std::fill_n(centers.data() + 1, 4, 255);
            std::vector<float> adc;
            tieranns::build_adc_u8x4(query.data() + 1, centers.data() + 1, subvectors, adc);
            require(adc.size() == subvectors * 256 && adc[0] == 4 * 255 * 255,
                    "uint8 ADC size or maximal distance mismatch");
            for (std::size_t sub = 0; sub < subvectors; ++sub)
                for (std::size_t center = 0; center < 256; ++center) {
                    std::uint32_t expected = 0;
                    for (std::size_t col = 0; col < 4; ++col) {
                        const int delta = int(query[1 + sub * 4 + col]) -
                                          centers[1 + (sub * 256 + center) * 4 + col];
                        expected += delta * delta;
                    }
                    require(adc[sub * 256 + center] == expected,
                            "vectorized ADC must equal exact integer L2");
                }
        }
        for (int dimension : {1, 16, 17, 25, 32, 33, 48, 64}) {
            std::vector<float> table(dimension * 256);
            for (float& item : table)
                item = value(random);
            const tieranns::PqDistanceTable quantized(table, true);
            std::vector<std::uint8_t> code_matrix(65 * dimension);
            for (auto& byte : code_matrix)
                byte = random() % 256;
            std::vector<std::int32_t> candidate_ids;
            for (int count : {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65}) {
                candidate_ids.clear();
                for (int i = count - 1; i >= 0; --i)
                    candidate_ids.push_back(i);
                struct ScanResults {
                    std::vector<float> scores;
                    std::vector<std::int32_t> ids;
                } scanned;
                quantized.scan_candidates(
                    code_matrix.data(), candidate_ids,
                    [](void* opaque, const std::int32_t* ids, const float* scores,
                       std::size_t count) {
                        auto& result = *static_cast<ScanResults*>(opaque);
                        require(count > 0 && count <= 32, "PQ callback batch has an invalid size");
                        result.ids.insert(result.ids.end(), ids, ids + count);
                        result.scores.insert(result.scores.end(), scores, scores + count);
                    },
                    &scanned);
                require(scanned.ids == candidate_ids,
                        "streaming PQ scan must preserve candidate order");
                for (std::size_t i = 0; i < candidate_ids.size(); ++i)
                    require(scanned.scores[i] == quantized.distance(code_matrix.data() +
                                                                    candidate_ids[i] * dimension),
                            "SIMD candidate distances must equal the scalar quantized reference "
                            "for every tail");
            }
        }
        const std::vector<float> constant_table(32 * 256, 7);
        const std::vector<std::uint8_t> code(32, 255);
        require(tieranns::PqDistanceTable(constant_table, true).distance(code.data()) == 224,
                "constant table must not divide by zero");
        // Check a vector crossing a page, a repeated page request and the last
        // vector in a non-page-aligned file. Kernel short reads at EOF are valid
        // only when the entire requested vector is present.
        const auto fixture =
            std::filesystem::current_path() / ("ssd_fixture_" + std::to_string(getpid()) + ".bin");
        struct RemoveFixture {
            std::filesystem::path path;
            ~RemoveFixture() {
                std::error_code error;
                std::filesystem::remove(path, error);
            }
        } remove_fixture{fixture};
        std::vector<std::uint8_t> raw(65 * 128);
        for (std::size_t i = 0; i < raw.size(); ++i)
            raw[i] = static_cast<std::uint8_t>(i * 13 + i / 128);
        {
            std::ofstream output(fixture, std::ios::binary);
            const std::int32_t header[] = {65, 128};
            output.write(reinterpret_cast<const char*>(header), sizeof(header));
            output.write(reinterpret_cast<const char*>(raw.data()), raw.size());
        }
        {
            tieranns::SsdReader reader(fixture, 128, 2, io_backend);
            const std::vector<std::int32_t> ids{0, 31, 31, 64};
            std::vector<std::uint8_t> actual;
            for (int batch = 0; batch < 10; ++batch) {
                const auto stats = reader.read(ids, actual);
                require(stats.requests == ids.size(), "SSD request count mismatch");
                for (std::size_t i = 0; i < ids.size(); ++i)
                    for (std::size_t byte = 0; byte < 128; ++byte)
                        require(actual[i * 128 + byte] == raw[ids[i] * 128 + byte],
                                "SSD returned wrong vector bytes across reused batches");
            }
            std::cout << "Tested SSD backend=" << reader.backend_name()
                      << " fixed_buffers=" << reader.uses_registered_buffers() << '\n';
        }
        bool short_read_rejected = false;
        {
            const auto large = std::filesystem::path(fixture.string() + ".large");
            RemoveFixture cleanup{large};
            std::vector<std::uint8_t> data(256U << 10);
            for (auto& byte : data)
                byte = random();
            {
                std::ofstream output(large, std::ios::binary);
                output.write(reinterpret_cast<const char*>(data.data()), data.size());
            }
            tieranns::SsdReader reader(large, 128, 4, io_backend);
            reader.begin_stream(512U << 10, 4);
            require(reader.registered_buffer_bytes() <= (128U << 10),
                    "stream registration must not pin the full arena");
            const auto first = reader.try_stream_read({0, 128U << 10, 0});
            const auto second = reader.try_stream_read({128U << 10, 4096, 0});
            reader.flush_stream();
            require(
                reader.finish_stream().requests == 2 &&
                    std::memcmp(reader.stream_data(first), data.data(), 128U << 10) == 0 &&
                    std::memcmp(reader.stream_data(second), data.data() + (128U << 10), 4096) == 0,
                "mixed registered and ordinary streamed reads must return exact bytes");
            reader.read_ranges(
                {{0, 128U << 10, 0}, {128U << 10, 4096, 0}},
                [&](std::size_t position, const std::uint8_t* bytes, std::size_t size) {
                    const auto offset = position == 0 ? 0 : 128U << 10;
                    require(std::memcmp(bytes, data.data() + offset, size) == 0,
                            "ordinary batches must safely cross a registered prefix");
                });
            reader.begin_stream(2U << 20, 4);
            const auto crossing = reader.try_stream_read({0, data.size(), 0});
            reader.flush_stream();
            require(reader.finish_stream().requests == 1 &&
                        reader.registered_buffer_bytes() <= (128U << 10) &&
                        std::memcmp(reader.stream_data(crossing), data.data(), data.size()) == 0,
                    "arena growth and a read crossing the fixed prefix must fall back safely");
        }
        {
            tieranns::SsdReader reader(fixture, 128, 2, io_backend);
            for (int query = 0; query < 3; ++query) {
                reader.begin_stream(16384, 4);
                const auto first = reader.try_stream_read(reader.vector_range(0));
                const auto last = reader.try_stream_read(reader.vector_range(64));
                require(first == 0 && last == 1 &&
                            reader.try_stream_read(reader.vector_range(31)) ==
                                tieranns::SsdReader::kUnavailable,
                        "prefetch enqueue must be bounded and nonblocking when the queue is full");
                reader.flush_stream();
                const auto ready_deadline =
                    std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (!reader.stream_ready() && std::chrono::steady_clock::now() < ready_deadline)
                    std::this_thread::yield();
                require(reader.stream_ready(), "ready polling must harvest completed reads");
                int visits[2]{};
                const auto stats =
                    reader.finish_stream([&](std::size_t token, const std::uint8_t* data) {
                        require(token < 2 && ++visits[token] == 1, "polled token delivered twice");
                        const auto id = token == first ? 0 : 64;
                        require(std::memcmp(data + 8, raw.data() + id * 128, 128) == 0,
                                "polled read yielded incorrect data");
                    });
                require(visits[0] == 1 && visits[1] == 1, "lost an already polled read");
                require(stats.requests == 2 && stats.bytes == 2 * reader.read_alignment(),
                        "streamed request accounting is wrong");
                require(
                    std::memcmp(reader.stream_data(first) + 8, raw.data(), 128) == 0 &&
                        std::memcmp(reader.stream_data(last) + 8, raw.data() + 64 * 128, 128) == 0,
                    "streamed results lost their arena addresses or EOF bytes");
                std::vector<std::uint8_t> output;
                reader.read({31}, output);
                require(std::memcmp(output.data(), raw.data() + 31 * 128, 128) == 0,
                        "a reader must remain reusable between streamed and ordinary reads");
            }
            reader.begin_stream(4096, 1);
            require(reader.try_stream_read({0, 8192, 0}) == tieranns::SsdReader::kUnavailable,
                    "prefetch must enforce its byte budget without blocking");
            require(reader.finish_stream().requests == 0, "an empty stream must finish cleanly");
            reader.begin_stream(32768, 4);
            reader.try_stream_read(reader.vector_range(0));
            reader.try_stream_read(reader.vector_range(31));
            reader.flush_stream();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            std::size_t token = tieranns::SsdReader::kUnavailable;
            while (token == tieranns::SsdReader::kUnavailable &&
                   std::chrono::steady_clock::now() < deadline)
                token = reader.try_stream_read(reader.vector_range(64));
            require(token == 2, "completed streaming slots must make room for later appends");
            reader.flush_stream();
            int visits[3]{};
            const auto recycled =
                reader.finish_stream([&](std::size_t completed, const std::uint8_t*) {
                    require(completed < 3 && ++visits[completed] == 1,
                            "recycled token delivered twice");
                });
            require(visits[0] == 1 && visits[1] == 1 && visits[2] == 1,
                    "early and late completions must each be delivered once");
            require(recycled.requests == 3 &&
                        std::memcmp(reader.stream_data(token) + 8, raw.data() + 64 * 128, 128) == 0,
                    "streaming request metadata must remain valid after recycling queue capacity");
        }
        {
            bool rejected = false;
            tieranns::SsdReader reader(fixture, 128, 2, io_backend);
            reader.begin_stream(8192, 2);
            reader.try_stream_read({8192, 4096, 0});
            reader.flush_stream();
            bool delivered = false;
            try {
                reader.finish_stream([&](std::size_t, const std::uint8_t*) { delivered = true; });
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected && !delivered, "short reads must fail before invoking the visitor");
        }
        {
            tieranns::SsdReader reader(fixture, 128, 2, io_backend);
            reader.begin_stream(16384, 2);
            reader.try_stream_read(reader.vector_range(0));
            reader.try_stream_read(reader.vector_range(64));
            reader.flush_stream();
            int visits = 0;
            bool rejected = false;
            try {
                reader.finish_stream([&](std::size_t, const std::uint8_t*) {
                    ++visits;
                    throw std::logic_error("decoder error");
                });
            } catch (const std::logic_error&) {
                rejected = true;
            }
            require(rejected && visits == 1, "visitor errors must stop delivery and drain I/O");
        }
        try {
            tieranns::SsdReader reader(fixture, 128, 2, io_backend);
            std::vector<std::uint8_t> output;
            reader.read({65}, output);
        } catch (const std::exception&) {
            short_read_rejected = true;
        }
        require(short_read_rejected, "SSD incomplete vector must fail");
        {
            tieranns::SsdReader first(fixture, 128, 2, io_backend),
                second(fixture, 128, 2, io_backend);
            require(first.buffer_capacity_bytes() == 0 && second.buffer_capacity_bytes() == 0,
                    "unused SSD contexts must not allocate data buffers");
            std::vector<std::uint8_t> expected(8 + raw.size());
            const std::int32_t header[] = {65, 128};
            std::memcpy(expected.data(), header, 8);
            std::memcpy(expected.data() + 8, raw.data(), raw.size());
            const std::vector<tieranns::AlignedRead> ranges{
                {0, 4096, 0}, {4096, 4096, 0}, {8192, 4096, 136}};
            first.submit_ranges(ranges);
            second.submit_ranges({{0, 8192, 0}});
            bool busy_rejected = false;
            try {
                first.submit_ranges({});
            } catch (const std::exception&) {
                busy_rejected = true;
            }
            require(busy_rejected, "a reader must not overwrite a pending batch");
            second.complete_ranges([&](std::size_t index, const std::uint8_t* bytes,
                                       std::size_t size) {
                require(
                    index == 0 && size == 8192 && std::memcmp(bytes, expected.data(), size) == 0,
                    "independent asynchronous readers must retain separate buffers");
            });
            std::vector<bool> seen(3);
            const auto stats = first.complete_ranges(
                [&](std::size_t index, const std::uint8_t* bytes, std::size_t size) {
                    require(index < ranges.size() && !seen[index],
                            "asynchronous event index mismatch");
                    seen[index] = true;
                    const auto valid = std::min(size, expected.size() - ranges[index].offset);
                    require(std::memcmp(bytes, expected.data() + ranges[index].offset, valid) == 0,
                            "asynchronous chunk or EOF bytes mismatch");
                });
            require(stats.requests == 3 && stats.bytes == 12288 &&
                        std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }),
                    "asynchronous chunk accounting mismatch");
            require(first.buffer_capacity_bytes() == 8192 && second.buffer_capacity_bytes() == 8192,
                    "SSD arena capacity must follow the largest concurrent chunk, not the sum of "
                    "slot maxima");
            first.submit_ranges({});
            require(first.complete_ranges([](std::size_t, const std::uint8_t*, std::size_t) {
                             throw std::runtime_error("empty batch produced a completion");
                         }).requests == 0,
                    "empty asynchronous batch must be reusable");
        }
        {
            tieranns::SsdReader reader(fixture, 128, 2, io_backend);
            reader.submit_ranges({{0, 4096, 0}, {4096, 4096, 0}});
            bool callback_rejected = false;
            try {
                reader.complete_ranges([](std::size_t, const std::uint8_t*, std::size_t) {
                    throw std::runtime_error("decoder failure");
                });
            } catch (const std::exception&) {
                callback_rejected = true;
            }
            require(callback_rejected, "decoder failure must propagate");
            bool failed_context_rejected = false;
            try {
                reader.submit_ranges({{0, 4096, 0}});
            } catch (const std::exception&) {
                failed_context_rejected = true;
            }
            require(failed_context_rejected, "a failed reader must reject further submissions");
        }
        std::vector<std::uint8_t, tieranns::AlignedAllocator<std::uint8_t, 64>> aligned(65);
        require(reinterpret_cast<std::uintptr_t>(aligned.data()) % 64 == 0,
                "PQ storage must be cache-line aligned");
        const auto save_postings = [&](const std::vector<std::int32_t>& data) {
            std::ofstream output(fixture, std::ios::binary | std::ios::trunc);
            output.write(reinterpret_cast<const char*>(data.data()), data.size() * 4);
        };
        save_postings({3, 100, 4, 0, 3, 8, 3, 8, 0, 99, 20, 1});
        {
            const tieranns::PostingLists packed(fixture, 3, 100);
            std::vector<std::int32_t> scratch;
            std::vector<tieranns::PostingLists::View> lists;
            packed.unpack({packed.locate(0), packed.locate(1), packed.locate(2)}, scratch, lists);
            require(std::vector<std::int32_t>(lists[0].begin(), lists[0].end()) ==
                            std::vector<std::int32_t>({8, 3, 8, 0}) &&
                        lists[1].empty() && lists[2].size() == 3 && *lists[2].begin() == 99,
                    "CSR postings must preserve IDs, duplicates, ordering and empty lists");
        }
        for (const auto& invalid : std::vector<std::vector<std::int32_t>>{{3, 100, 0, -1, 0},
                                                                          {3, 100, 1, 0, 0},
                                                                          {3, 100, 1, 0, 0, 100},
                                                                          {3, 100, 0, 0, 0, 0},
                                                                          {4, 100, 0, 0, 0, 0}}) {
            save_postings(invalid);
            bool invalid_rejected = false;
            try {
                const tieranns::PostingLists lists(fixture, 3, 100);
            } catch (const std::exception&) {
                invalid_rejected = true;
            }
            require(invalid_rejected, "corrupt CSR postings must be rejected");
        }
        save_postings({3, 100, 0, 0, 0});
        require(tieranns::PostingLists(fixture, 3, 100).locate(2).count == 0,
                "all-empty CSR postings must remain valid");
        for (unsigned bits = 1; bits <= 31; ++bits) {
            const int limit = bits == 31 ? INT32_MAX : static_cast<int>(1U << bits);
            std::vector<std::int32_t> records{65, limit};
            int total_ids = 0;
            for (int i = 0; i <= 64; ++i)
                records.push_back(std::min(i, limit));
            for (int i = 0; i <= 64; ++i)
                total_ids += records[2 + i];
            for (int i = 0; i < total_ids; ++i)
                records.push_back(i % 5 == 0 ? limit - 1 : int(random() % limit));
            tieranns::PackedIds scalar_ids;
            scalar_ids.reset(total_ids, limit - 1);
            for (int i = 0; i < total_ids; ++i)
                scalar_ids.append(records[67 + i]);
            for (int i = total_ids - 1; i >= 0; --i)
                require(scalar_ids[i] == std::uint32_t(records[67 + i]),
                        "packed scalar lookup lost high bits");
            save_postings(records);
            const tieranns::PostingLists packed(fixture, 65, limit);
            std::vector<std::int32_t> scratch;
            std::vector<tieranns::PostingLists::View> views;
            std::vector<tieranns::PostingLists::Range> ranges;
            for (int i = 64; i >= 0; --i)
                ranges.push_back(packed.locate(i));
            packed.unpack(ranges, scratch, views);
            require(packed.bits_per_id() == bits && views.size() == ranges.size(),
                    "invalid packed posting size");
            for (int i = 0; i <= 64; ++i) {
                const auto view = views[64 - i];
                require(view.size() == std::size_t(records[i + 2]) &&
                            std::equal(view.begin(), view.end(),
                                       records.begin() + 67 + ranges[64 - i].first),
                        "posting unpack lost an ID across a word boundary");
            }
        }
        {
            const auto save_ids = [&](const std::vector<std::uint64_t>& ids) {
                std::ofstream output(fixture, std::ios::binary | std::ios::trunc);
                output.write(reinterpret_cast<const char*>(ids.data()), ids.size() * 8);
            };
            save_ids({0, 99, 50});
            require(
                tieranns::load_head_ids(fixture, 3, 100) == std::vector<std::int32_t>({0, 99, 50}),
                "narrow Head IDs must preserve source order and values");
            for (const auto& ids : std::vector<std::vector<std::uint64_t>>{
                     {0, 100, 50}, {0, 1ULL << 32, 50}, {0, 99}}) {
                save_ids(ids);
                bool rejected = false;
                try {
                    tieranns::load_head_ids(fixture, 3, 100);
                } catch (const std::exception&) {
                    rejected = true;
                }
                require(rejected, "Head ID narrowing must reject invalid size or high bits");
            }
        }
        {
            for (bool dense : {false, true}) {
                std::vector<std::int32_t> ids;
                for (int i = 0; i < 4099; ++i)
                    ids.push_back(i * (dense ? 7 : 300) + (i >= 2049 ? 1000 : 0));
                const tieranns::HeadIdMap map(ids);
                require(map.size() == ids.size(), "Head map size must be preserved");
                require(map.storage_bytes() <= ids.size() * 4, "Head map must not expand");
                if (dense)
                    require(map.storage_bytes() < ids.size() * 2, "dense Head map must compress");
                for (std::size_t i = 0; i < ids.size(); ++i)
                    require(map[i] == ids[i], "Head map block decode must remain exact");
                std::reverse(ids.begin(), ids.end());
                const tieranns::HeadIdMap reversed(ids);
                for (std::size_t i = 0; i < ids.size(); ++i)
                    require(reversed[i] == ids[i],
                            "unordered Head maps must preserve source order");
            }
            std::vector<std::int32_t> high;
            for (int i = 0; i < 65; ++i)
                high.push_back(2147483583 + i);
            const tieranns::HeadIdMap map(high);
            for (std::size_t i = 0; i < high.size(); ++i)
                require(map[i] == high[i], "large Head IDs must preserve their high bits");
            bool rejected = false;
            try {
                const tieranns::HeadIdMap invalid({1, -1});
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected, "negative Head IDs must be rejected");
        }
        tieranns::Config config;
        config.dataset.base_vectors = "base.bin";
        config.dataset.pq_codes = "codes.bin";
        config.dataset.pq_codebook = "codebook.bin";
        config.dataset.index_directory = "index";
        require(config.search.head_graph_layout == "compact", "default Head graph layout");
        for (const auto* layout : {"fixed", "compact", "dense"}) {
            config.search.head_graph_layout = layout;
            config.validate();
        }
        config.search.head_graph_layout = "unknown";
        bool invalid_layout = false;
        try {
            config.validate();
        } catch (const std::exception&) {
            invalid_layout = true;
        }
        require(invalid_layout, "invalid Head graph layout must be rejected");
        config.search.head_graph_layout = "compact";
        config.search.threads = 0;
        bool rejected = false;
        try {
            config.validate();
        } catch (const std::exception&) {
            rejected = true;
        }
        require(rejected, "zero search threads must be rejected");
        std::cout
            << "PQ numerical reference, SSD boundary/error handling and config validation passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
