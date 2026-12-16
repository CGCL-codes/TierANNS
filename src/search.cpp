#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <type_traits>

#include "inc/Core/BKT/Index.h"
#include "inc/Core/Common/PQQuantizer.h"
#include "inc/Core/Common/QueryResultSet.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Helper/VectorSetReader.h"
#include "tieranns/aligned_allocator.h"
#include "tieranns/boundary_pruning.h"
#include "tieranns/head_ids.h"
#include "tieranns/matrix_io.h"
#include "tieranns/pipeline.h"
#include "tieranns/posting_lists.h"
#include "tieranns/pq.h"
#include "tieranns/pq_overlap.h"
#include "tieranns/pq_storage.h"
#include "tieranns/prefetch_cache.h"
#include "tieranns/recall.h"
#include "tieranns/reordered_index.h"
#include "tieranns/ssd_reader.h"

#ifdef TIERANNS_HAVE_CUDA
#include "cuda_pq.h"
#endif

namespace tieranns {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kPrefetchCacheBytes = 2 * 1024 * 1024;

double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}
template <class T, class Allocator = std::allocator<T>>
std::vector<T, Allocator> read_matrix(const std::filesystem::path& path, int limit,
                                      int expected_dimension) {
    const auto header = read_header(path, sizeof(T));
    if (header.dimension != expected_dimension)
        throw std::runtime_error("matrix dimension mismatch: " + path.string());
    const auto count = std::min(header.count, limit);
    std::vector<T, Allocator> data(static_cast<std::size_t>(count) * header.dimension);
    std::ifstream input(path, std::ios::binary);
    input.seekg(8);
    if (!input.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(T)))
        throw std::runtime_error("short matrix read");
    return data;
}
struct Neighbor {
    float distance;
    std::int32_t id;
    bool exact = false, prefetched = false;
    bool operator<(const Neighbor& other) const {
        return distance < other.distance || (distance == other.distance && id < other.id);
    }
};
std::vector<int> available_cpus() {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed))
        throw std::runtime_error("cannot read available CPU affinity");
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &allowed))
            cpus.push_back(cpu);
    if (cpus.empty())
        throw std::runtime_error("no query CPUs available");
    return cpus;
}
void pin_worker(int cpu) {
    cpu_set_t selected;
    CPU_ZERO(&selected);
    CPU_SET(cpu, &selected);
    if (pthread_setaffinity_np(pthread_self(), sizeof(selected), &selected))
        throw std::runtime_error("cannot pin query worker");
}
template <class T>
struct WorkerScratch {
    SPTAG::COMMON::QueryResultSet<T> heads;
    BoundaryPruner boundary_pruner;
    PqDistanceTable distance_table;
    std::vector<float> adc_table;
    std::vector<PostingLists::View> selected_lists;
    std::vector<PostingLists::Range> ranges;
    std::vector<std::int32_t> unpacked;
    std::vector<int> selected_ids;
    WorkerScratch(const Config& config, int pq_dimension)
        : heads(nullptr, config.search.head_candidates), adc_table(pq_dimension * 256) {
        selected_lists.reserve(config.search.head_candidates);
        ranges.reserve(config.search.head_candidates);
    }
};

template <class T>
struct QueryWorkspace {
    SsdReader reader;
    std::vector<int> disk_ids;
    std::vector<std::uint32_t> disk_positions;
    std::vector<std::uint8_t> disk_vectors;
    std::vector<Neighbor> heap;
    ReorderedReadWorkspace reordered;
    PrefetchCache prefetch;
    HeapStabilityWindow stability;
    const T* query = nullptr;
    Clock::time_point start_time, pq_end_time, io_start_time;
    std::size_t required_count = 0;
    std::size_t heap_limit;
    std::size_t fetch_limit;
    explicit QueryWorkspace(const Config& config)
        : reader(config.search.enable_reorder_index ? reordered_index_path(config)
                                                    : config.dataset.base_vectors,
                 config.search.enable_reorder_index ? 1 : config.dataset.dimension * sizeof(T),
                 config.search.rerank_candidates, parse_ssd_backend(config.search.io_backend)),
          heap_limit(config.search.enable_reorder_index ? config.search.head_candidates
                                                        : config.search.rerank_candidates),
          fetch_limit(config.search.rerank_candidates / 2) {
        disk_ids.reserve(heap_limit);
        if (config.search.enable_reorder_index)
            disk_positions.reserve(heap_limit);
        else
            disk_vectors.reserve(heap_limit * config.dataset.dimension * sizeof(T));
        heap.reserve(heap_limit);
    }
    bool add(Neighbor neighbor) { return bounded_heap_insert(heap, heap_limit, neighbor); }
};
struct QueryMetrics {
    BoundaryPruningStats pruning;
    double head_ms = 0, pq_ms = 0, rerank_ms = 0, total_ms = 0;
    std::size_t scanned_ids = 0, scored_ids = 0, disk_requests = 0, disk_bytes = 0,
                raw_fallbacks = 0;
    double adc_ms = 0, candidate_ms = 0, score_ms = 0, io_ms = 0;
    double io_wait_ms = 0;
    std::size_t pq_batches = 0, heap_updates = 0, stable_batch = 0, prefetch_requests = 0,
                prefetch_bytes = 0, unused_prefetch_requests = 0, unused_prefetch_bytes = 0,
                prefetch_cache_hits = 0, prefetch_deferred = 0;
    std::size_t early_prefetch_requests = 0, early_prefetch_bytes = 0;
    double stable_progress = 0;
    std::size_t first_prefetch_candidates = 0, max_prefetch_candidates = 0, prefetch_expansions = 0;
    std::size_t prefetch_submissions = 0;
    std::size_t prefetch_threshold_refreshes = 0;
};
struct BatchResult {
    std::vector<std::vector<Neighbor>> neighbors;
    std::vector<QueryMetrics> queries;
    double seconds = 0;
};

template <class T>
class SearchEngine {
   public:
    SearchEngine(const Config& config, bool use_gpu)
        : config_(config),
          pruning_table_(config.search.head_candidates),
          base_header_(read_header(config.dataset.base_vectors, sizeof(T))),
          pq_header_(read_header(config.dataset.pq_codes, 1)) {
#ifndef TIERANNS_HAVE_CUDA
        if (use_gpu)
            throw std::runtime_error("GPU search requires a build with -DTIERANNS_CUDA=ON");
#endif
        validate_pq_inputs<T>(config.dataset, base_header_, pq_header_);
        const auto manifest =
            Config::load_index_dataset(config.dataset.index_directory / "tieranns.ini");
        if (manifest.value_type != config.dataset.value_type ||
            manifest.dimension != config.dataset.dimension ||
            manifest.base_vectors != config.dataset.base_vectors ||
            manifest.pq_codes != config.dataset.pq_codes ||
            manifest.pq_codebook != config.dataset.pq_codebook)
            throw std::runtime_error("dataset differs from the index build manifest");
        auto codebook_file = SPTAG::f_createIO();
        if (!codebook_file->Initialize(config.dataset.pq_codebook.c_str(),
                                       std::ios::binary | std::ios::in))
            throw std::runtime_error("cannot open PQ codebook");
        quantizer_ = SPTAG::COMMON::IQuantizer::LoadIQuantizer(codebook_file);
        if (!quantizer_ || quantizer_->GetQuantizerType() != SPTAG::QuantizerType::PQQuantizer ||
            quantizer_->GetReconstructType() != SPTAG::GetEnumValueType<T>() ||
            quantizer_->ReconstructDim() != base_header_.dimension ||
            quantizer_->GetNumSubvectors() != pq_header_.dimension)
            throw std::runtime_error("PQ codebook type or dimension mismatch");
        quantizer_->SetEnableADC(true);
        if (static_cast<std::size_t>(quantizer_->QuantizeSize()) !=
            static_cast<std::size_t>(pq_header_.dimension) * 256 * sizeof(float))
            throw std::runtime_error("PQ codebook must use 256 centers per subvector");
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            auto* pq = dynamic_cast<SPTAG::COMMON::PQQuantizer<std::uint8_t>*>(quantizer_.get());
            if (pq && pq->GetDimPerSubvector() == 4)
                adc_u8x4_codebooks_ = pq->GetCodebooks();
        }
        // One extra loader can overlap independent, immutable files on large
        // indexes. Join it before starting the next pair or exposing the engine.
        const auto load_policy =
            config.search.threads > 1 &&
                    std::uint64_t(pq_header_.count) * pq_header_.dimension >= (64U << 20)
                ? std::launch::async | std::launch::deferred
                : std::launch::deferred;
        const auto map_path = config.dataset.index_directory / "SPTAGHeadVectorIDs.bin";
        const auto map_bytes = std::filesystem::file_size(map_path);
        if (!map_bytes || map_bytes % 8 || map_bytes / 8 > std::uint64_t(base_header_.count))
            throw std::runtime_error("invalid Head ID map size");
        const auto head_count = static_cast<std::int32_t>(map_bytes / 8);
        head_ids_ = HeadIdMap(load_head_ids(map_path, head_count, base_header_.count));
        auto excluded = std::make_unique<HeadBitmap>(head_ids_, base_header_.count);
        auto postings = std::async(load_policy, [&] {
            return std::make_unique<PostingLists>(config.dataset.index_directory / "postings.bin",
                                                  head_count, base_header_.count, excluded.get(),
                                                  std::min(config.search.threads, 12));
        });
        if (SPTAG::VectorIndex::LoadIndex((config.dataset.index_directory / "HeadIndex").string(),
                                          head_) != SPTAG::ErrorCode::Success)
            throw std::runtime_error("cannot load HeadIndex");
        if (head_->GetVectorValueType() != SPTAG::GetEnumValueType<T>() ||
            head_->GetFeatureDim() != base_header_.dimension || head_->m_pQuantizer)
            throw std::runtime_error("HeadIndex type mismatch; raw L2 head vectors are required");
        if (head_->GetNumSamples() != head_count)
            throw std::runtime_error("Head ID map and HeadIndex size mismatch");
        if (head_->GetNumSamples() < config.search.head_candidates)
            throw std::runtime_error("head_candidates exceeds head count");
        head_->SetParameter("NumberOfThreads", std::to_string(config.search.threads));
        head_->SetParameter("MaxCheck", std::to_string(config.search.max_checks));
        head_->SetParameter("HashTableExponent", "4");
        if (head_->UpdateIndex() != SPTAG::ErrorCode::Success)
            throw std::runtime_error("cannot configure head search");
        auto* bkt = dynamic_cast<SPTAG::BKT::Index<T>*>(head_.get());
        if (bkt && config.search.head_graph_layout != "dense") {
            using Layout = SPTAG::COMMON::PackedHeadGraph::Layout;
            const auto layout =
                config.search.head_graph_layout == "compact" ? Layout::Auto : Layout::Fixed;
            const auto& graph = bkt->CompactForSearch(std::min(config.search.threads, 12), layout);
            if (graph.Active()) {
                const auto dense = std::uint64_t(head_count) * 32 * sizeof(std::int32_t);
                std::cout << "Head graph layout=" << (graph.Trimmed() ? "trimmed" : "fixed")
                          << " bits=" << graph.Bits() << " edges=" << graph.Edges()
                          << " bytes=" << graph.Bytes() << " saved_bytes=" << dense - graph.Bytes()
                          << '\n';
            } else {
                std::cout << "Head graph layout=dense\n";
            }
        } else {
            std::cout << "Head graph layout=dense\n";
        }
        if constexpr (std::is_same_v<T, float>) {
            if (config.search.fp16_heads) {
                if (!bkt || !SPTAG::COMMON::HalfHeadRows::supported())
                    throw std::runtime_error(
                        "FP16 Head routing requires BKT and AVX-512F, AVX2, FMA and F16C");
                const auto bytes = bkt->HalfHeadsForSearch(std::min(config.search.threads, 12));
                std::cout << "FP16 Head routing rows=" << head_count << " bytes=" << bytes << '\n';
            }
        }
        postings_ = postings.get();
        auto codes = std::async(load_policy, [&] {
            pq_codes_.load(config.dataset.pq_codes, pq_header_.count, pq_header_.dimension,
                           head_ids_, postings_->references_heads() ? nullptr : excluded.get());
        });
        if (config.search.enable_reorder_index) {
            std::cout << "Loading reordered block metadata: " << reordered_index_path(config)
                      << '\n';
            reordered_index_ = std::make_unique<ReorderedIndex>(
                reordered_index_path(config), base_header_.count, head_->GetNumSamples(),
                base_header_.dimension, sizeof(T));
            std::cout << "Loaded reordered metadata; stored vectors="
                      << reordered_index_->stored_vectors()
                      << " metadata_bytes=" << reordered_index_->metadata_bytes() << '\n';
        }
        codes.get();
        excluded.reset();
        std::cout << "Resident PQ rows=" << pq_codes_.rows() << " bytes=" << pq_codes_.bytes()
                  << " saved_bytes="
                  << std::uint64_t(pq_header_.count) * pq_header_.dimension - pq_codes_.bytes()
                  << " posted_heads=" << postings_->references_heads() << '\n';
        std::cout << "Index bookkeeping bytes: head_ids=" << head_ids_.storage_bytes()
                  << " posting_offsets=" << postings_->offset_storage_bytes()
                  << " posting_ids=" << postings_->id_storage_bytes()
                  << " bits_per_id=" << postings_->bits_per_id() << '\n';
#ifdef TIERANNS_HAVE_CUDA
        if (use_gpu) {
            auto* pq = dynamic_cast<SPTAG::COMMON::PQQuantizer<T>*>(quantizer_.get());
            if (!pq)
                throw std::runtime_error("CUDA requires a matching PQ codebook");
            gpu_ = std::make_unique<CudaPq>(
                config.dataset.value_type, base_header_.dimension, pq_header_.dimension,
                config.search.pq_distance == "quantized", pq->GetCodebooks(), pq_codes_.data(),
                pq_codes_.rows(), config.search.threads);
            pq_codes_.release_prefix(gpu_->resident_rows() * pq_header_.dimension);
            std::cout << "CUDA PQ device_rows=" << gpu_->resident_rows()
                      << " host_rows=" << pq_codes_.rows() - gpu_->resident_rows() << '\n';
        }
#endif
        cpu_ids_ = available_cpus();
        for (int worker = 0; worker < config_.search.threads; ++worker) {
            worker_scratch_.push_back(
                std::make_unique<WorkerScratch<T>>(config_, pq_header_.dimension));
            query_workspaces_.push_back(std::make_unique<QueryWorkspace<T>>(config_));
        }
    }

    BatchResult run(const std::vector<T>& query_vectors) const {
        const auto count = query_vectors.size() / base_header_.dimension;
        BatchResult batch;
        batch.neighbors.resize(count, std::vector<Neighbor>(config_.search.neighbors));
        batch.queries.resize(count);
        std::vector<std::thread> workers;
        workers.reserve(config_.search.threads);
        std::atomic<std::size_t> next_query{0};
        std::atomic<bool> failed{false};
        std::exception_ptr failure;
        std::mutex failure_mutex;
        // Include thread creation, scheduling and all query/I/O work. Reusable
        // index resources (including AIO contexts) were prepared before timing.
        const auto start = Clock::now();
        try {
            for (int worker = 0; worker < config_.search.threads; ++worker) {
                workers.emplace_back([&, worker] {
                    try {
                        pin_worker(cpu_ids_[worker % cpu_ids_.size()]);
                        auto& scratch = *worker_scratch_[worker];
                        auto& workspace = *query_workspaces_[worker];
                        while (!failed.load(std::memory_order_relaxed)) {
                            const auto query = next_query.fetch_add(1, std::memory_order_relaxed);
                            if (query >= count)
                                break;
                            prepare_query(query_vectors.data() + query * base_header_.dimension,
                                          scratch, workspace, batch.queries[query], worker);
                            rerank_query(workspace, batch.neighbors[query], batch.queries[query]);
                        }
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lock(failure_mutex);
                        if (!failure)
                            failure = std::current_exception();
                    }
                });
            }
        } catch (...) {
            failed.store(true);
            for (auto& worker : workers)
                worker.join();
            throw;
        }
        for (auto& worker : workers)
            worker.join();
        batch.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (failure)
            std::rethrow_exception(failure);
        return batch;
    }
    const char* pq_backend_name() const {
#ifdef TIERANNS_HAVE_CUDA
        if (gpu_)
            return "cuda";
#endif
        return "cpu";
    }
    const char* io_backend_name() const { return query_workspaces_.front()->reader.backend_name(); }
    std::size_t registered_io_slots() const {
        std::size_t count = 0;
        for (const auto& workspace : query_workspaces_)
            count += workspace->reader.uses_registered_buffers();
        return count;
    }
    std::size_t registered_io_bytes() const {
        std::size_t bytes = 0;
        for (const auto& workspace : query_workspaces_)
            bytes += workspace->reader.registered_buffer_bytes();
        return bytes;
    }
    std::size_t io_buffer_bytes() const {
        std::size_t bytes = 0;
        for (const auto& workspace : query_workspaces_)
            bytes += workspace->reader.buffer_capacity_bytes();
        return bytes;
    }

   private:
    void prepare_query(const T* query, WorkerScratch<T>& scratch, QueryWorkspace<T>& workspace,
                       QueryMetrics& metrics, [[maybe_unused]] int worker) const {
        const auto start = Clock::now();
        workspace.start_time = start;
#ifdef TIERANNS_HAVE_CUDA
        if (gpu_)
            gpu_->begin_query(worker, query);
#endif
        auto& heads = scratch.heads;
        heads.SetTarget(query, nullptr);
        heads.Reset();
        if (head_->SearchIndex(heads) != SPTAG::ErrorCode::Success)
            throw std::runtime_error("head search failed");
        const auto head_end = Clock::now();
        for (int i = 0; i < heads.GetResultNum(); ++i)
            if (heads.GetResult(i)->VID >= 0)
                postings_->prefetch(heads.GetResult(i)->VID);
#ifdef TIERANNS_HAVE_CUDA
        if (!gpu_)
#endif
        {
            auto& adc_table = scratch.adc_table;
            if (adc_u8x4_codebooks_)
                build_adc_u8x4(reinterpret_cast<const std::uint8_t*>(query), adc_u8x4_codebooks_,
                               pq_header_.dimension, adc_table);
            else
                quantizer_->QuantizeVector(query, reinterpret_cast<std::uint8_t*>(adc_table.data()));
            scratch.distance_table.reset(adc_table, config_.search.pq_distance == "quantized", false);
        }
        const auto adc_end = Clock::now();
        auto& selected_lists = scratch.selected_lists;
        auto& selected_ids = scratch.selected_ids;
        auto& candidates = workspace.heap;
        scratch.ranges.clear();
        selected_ids.clear();
        candidates.clear();
        workspace.fetch_limit = config_.search.rerank_candidates / 2;
        workspace.stability.reset();
        workspace.prefetch.reset(kPrefetchCacheBytes,
                                 std::size_t(config_.search.rerank_candidates) * 2);
        workspace.io_start_time = {};
        std::size_t maximum_entries = heads.GetResultNum();
        const float list_distance_limit =
            heads.GetResult(0)->Dist * config_.search.max_distance_ratio;
        for (int i = 0; i < heads.GetResultNum(); ++i) {
            const auto* head = heads.GetResult(i);
            if (head->VID < 0)
                continue;
            if (list_distance_limit > 0.1f && head->Dist > list_distance_limit)
                continue;
            const auto posting = postings_->locate(head->VID);
            // Empty lists still occupy their rank in the top-l probe.
            scratch.ranges.push_back(posting);
            maximum_entries += posting.count;
        }
        maximum_entries = std::min(maximum_entries, static_cast<std::size_t>(base_header_.count));
        scratch.boundary_pruner.reset(maximum_entries);
        selected_ids.reserve(maximum_entries);
        for (int i = 0; i < heads.GetResultNum(); ++i) {
            const auto* head = heads.GetResult(i);
            if (head->VID < 0)
                continue;
            const int global_id = head_ids_[head->VID];
            scratch.boundary_pruner.mark_head(global_id);
            // Half-precision routing scores need exact FP32 reranking from SSD.
            workspace.add({head->Dist, global_id, !config_.search.fp16_heads});
        }
        postings_->unpack(scratch.ranges, scratch.unpacked, selected_lists);
        const auto pruning =
            scratch.boundary_pruner.filter(selected_lists, pruning_table_, selected_ids);
        const auto candidate_end = Clock::now();
        std::size_t heap_updates = 0;
        auto score_end = candidate_end;
        struct Context {
            QueryWorkspace<T>& workspace;
            const ReorderedIndex* index;
            std::size_t& updates;
            ProgressPrefetchBudget budget;
            std::size_t total, processed = 0;
            double stable_progress = 0;
            std::size_t first_budget = 0, max_budget = 0, expansions = 0;
            const BoundaryPruner* boundaries = nullptr;
            float boundary_weight = 1;
            std::size_t rerank = 0, checkpoint = 4, batches_since_submit = 0;
            float gate = 0;
            std::size_t gate_updates = 0, gate_interval = 2;
            std::size_t gate_refreshes = 0;
            bool gate_ready = false;
        } context{workspace, reordered_index_.get(), heap_updates,
                  ProgressPrefetchBudget(config_.search.rerank_candidates, selected_ids.size()),
                  selected_ids.size()};
        context.rerank = config_.search.rerank_candidates;
        context.gate_interval = std::clamp<std::size_t>(context.rerank / 8, 2, 8);
        if (pruning.prefilter_used) {
            context.boundaries = &scratch.boundary_pruner;
            context.boundary_weight = pruning.boundary_weight;
        }
        // After pruning the list views are dead. Use their scratch for PQ addresses.
        const auto* pq_rows = pq_codes_.resolve(selected_ids, head_ids_, scratch.unpacked);
        const auto consume =
            [](void* opaque, const std::int32_t* ids, const float* distances, std::size_t count) {
                auto& c = *static_cast<Context*>(opaque);
                auto& w = c.workspace;
                std::array<Neighbor, 32> updated;
                std::size_t updates = 0;
                for (std::size_t i = 0; i < count; ++i) {
                    const float distance =
                        c.boundary_weight < 1 && c.boundaries->possibly_repeated(ids[i])
                            ? distances[i] * c.boundary_weight
                            : distances[i];
                    if (w.add({distance, ids[i], false}))
                        updated[updates++] = {distance, ids[i], false};
                }
                c.processed += count;
                if (c.rerank < 2) {
                    c.updates += updates;
                    return;
                }
                // The approximate threshold only schedules reads. Recompute
                // after enough admissions to change its rank materially.
                if (!c.gate_ready || c.gate_updates >= c.gate_interval) {
                    c.gate = approximate_heap_threshold(w.heap, w.fetch_limit);
                    ++c.gate_refreshes;
                    c.gate_updates = 0;
                    c.gate_ready = true;
                }
                auto gate = c.gate;
                std::size_t admitted = 0;
                for (std::size_t i = 0; i < updates; ++i)
                    admitted += w.fetch_limit && updated[i].distance < gate;
                c.updates += admitted;
                c.gate_updates += admitted;
                const auto transition = w.stability.observe(admitted, count);
                if (transition)
                    c.stable_progress = c.budget.progress(c.processed);
                // On long lists an early stable window still leaves plenty of
                // time for displacement. Let the heap settle before spending I/O.
                if (!w.stability.stable() || c.processed == c.total ||
                    c.processed < c.total * 3 / 8)
                    return;
                // Spend growth checks on useful progress changes. Only the
                // final checkpoint widens to the full rerank budget.
                const std::size_t checkpoint =
                    (c.processed >= c.total * 3 / 4) + (c.processed >= c.total * 15 / 16);
                const bool refresh = checkpoint != c.checkpoint;
                if (refresh) {
                    const auto target = c.budget.limit(checkpoint == 2 ? c.total : c.processed);
                    if (target > w.fetch_limit)
                        ++c.expansions;
                    w.fetch_limit = target;
                    c.checkpoint = checkpoint;
                    gate = approximate_heap_threshold(w.heap, target);
                    ++c.gate_refreshes;
                    c.gate = gate;
                    c.gate_updates = 0;
                    if (!c.first_budget)
                        c.first_budget = target;
                    c.max_budget = std::max(c.max_budget, target);
                    for (auto i = w.heap.rbegin(); i != w.heap.rend(); ++i)
                        if (target && !i->exact && !i->prefetched && i->distance < gate) {
                            w.prefetch.offer(i->id, w.reader, c.index);
                            i->prefetched = true;
                        }
                } else {
                    for (std::size_t i = 0; i < updates; ++i)
                        if (w.fetch_limit && updated[i].distance < gate)
                            w.prefetch.offer(updated[i].id, w.reader, c.index);
                }
                ++c.batches_since_submit;
                // A small time-in-batches bound keeps sparse updates moving;
                // one successful insertion no longer forces a system call.
                if (w.prefetch.pending_reads() && (refresh || w.prefetch.pending_reads() >= 16 ||
                                                   c.batches_since_submit >= 128)) {
                    const auto submitted_at = Clock::now();
                    if (w.prefetch.flush(w.reader))
                        w.io_start_time = submitted_at;
                    c.batches_since_submit = 0;
                }
            };
#ifdef TIERANNS_HAVE_CUDA
        if (gpu_)
            gpu_->scan(worker, pq_rows, selected_ids, consume, &context);
        else
#endif
            scratch.distance_table.scan_candidates(pq_codes_.data(), selected_ids, consume,
                                                   &context, pq_rows);
        score_end = Clock::now();
        const auto pq_end = Clock::now();
        auto& disk_ids = workspace.disk_ids;
        disk_ids.clear();
        workspace.disk_positions.clear();
        const auto budget = static_cast<std::size_t>(config_.search.rerank_candidates);
        // Only membership in the required prefix matters. Keep the same
        // distance/ID tie break and leave optional candidates unordered.
        if (reordered_index_ && budget < candidates.size())
            std::nth_element(candidates.begin(), candidates.begin() + budget, candidates.end());
        std::size_t required_count = 0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const auto& candidate = candidates[i];
            if (!candidate.exact) {
                disk_ids.push_back(candidate.id);
                if (reordered_index_)
                    workspace.disk_positions.push_back(static_cast<std::uint32_t>(i));
                if (i < budget)
                    ++required_count;
            }
        }
        workspace.query = query;
        workspace.pq_end_time = pq_end;
        if (workspace.io_start_time == Clock::time_point{})
            workspace.io_start_time = Clock::now();
        workspace.required_count = required_count;
        const auto early_io = workspace.prefetch.queued_stats();
        if (workspace.prefetch.started() || workspace.prefetch.pending_reads()) {
            // PQ has finished: submit all remaining required candidates now.
            for (std::size_t i = 0; i < required_count; ++i)
                workspace.prefetch.offer(disk_ids[i], workspace.reader, reordered_index_.get());
            workspace.prefetch.flush(workspace.reader);
        }
        metrics = {};
        metrics.head_ms = milliseconds(start, head_end);
        metrics.pq_ms = milliseconds(head_end, pq_end);
        metrics.pruning = pruning;
        metrics.scanned_ids = pruning.scanned_ids;
        metrics.scored_ids = selected_ids.size();
        metrics.adc_ms = milliseconds(head_end, adc_end);
        metrics.candidate_ms = milliseconds(adc_end, candidate_end);
        metrics.score_ms = milliseconds(candidate_end, score_end);
        metrics.pq_batches = workspace.stability.batches();
        metrics.heap_updates = heap_updates;
        metrics.stable_batch = workspace.stability.transition_batch();
        metrics.early_prefetch_requests = early_io.requests;
        metrics.early_prefetch_bytes = early_io.bytes;
        metrics.stable_progress = context.stable_progress;
        metrics.first_prefetch_candidates = context.first_budget;
        metrics.max_prefetch_candidates = context.max_budget;
        metrics.prefetch_expansions = context.expansions;
        metrics.prefetch_threshold_refreshes = context.gate_refreshes;
    }

    void rerank_query(QueryWorkspace<T>& workspace, std::vector<Neighbor>& output,
                      QueryMetrics& metrics) const {
        const auto* query = workspace.query;
        auto& candidates = workspace.heap;
        const auto& disk_ids = workspace.disk_ids;
        auto& disk_vectors = workspace.disk_vectors;
        DiskReadStats disk_stats;
        std::size_t raw_fallbacks = 0;
        const auto wait_start = Clock::now();
        DiskReadStats prefetched;
        bool streamed = false;
        const auto distance = SPTAG::COMMON::DistanceCalcSelector<T>(SPTAG::DistCalcMethod::L2);
        if (reordered_index_ && workspace.prefetch.started()) {
            // The final heap stays in place until the last completion. Neither
            // I/O order nor speculative reads can change its membership.
            const auto score = [&](std::size_t position, const std::uint8_t* data) {
                auto& candidate = candidates[workspace.disk_positions[position]];
                if constexpr (alignof(T) > 1) {
                    if (reinterpret_cast<std::uintptr_t>(data) % alignof(T)) {
                        disk_vectors.resize(base_header_.dimension * sizeof(T));
                        std::memcpy(disk_vectors.data(), data, disk_vectors.size());
                        data = disk_vectors.data();
                    }
                }
                candidate.distance =
                    distance(query, reinterpret_cast<const T*>(data), base_header_.dimension);
                candidate.exact = true;
            };
            streamed = reordered_index_->visit_prefetched(
                disk_ids, workspace.required_count, workspace.reader, workspace.prefetch,
                workspace.reordered, prefetched, std::cref(score));
            if (streamed) {
                const auto& found = workspace.reordered.found;
                metrics.prefetch_cache_hits = std::count(found.begin(), found.end(), 1);
                const auto missing = reordered_index_->read_missing(
                    disk_ids, workspace.required_count, workspace.reader,
                    config_.dataset.base_vectors, workspace.reordered, std::cref(score));
                disk_stats = missing.disk;
                raw_fallbacks = missing.fallback_vectors;
            }
        }
        if (!streamed) {
            prefetched = workspace.prefetch.finish(workspace.reader);
            auto& cached = workspace.prefetch.views(workspace.reader);
            if (reordered_index_) {
                reordered_index_->submit_vectors(disk_ids, workspace.required_count,
                                                 workspace.reader, disk_vectors,
                                                 workspace.reordered, &cached);
                metrics.prefetch_cache_hits = std::count(workspace.reordered.found.begin(),
                                                         workspace.reordered.found.end(), 1);
                const auto stats = reordered_index_->complete_vectors(
                    disk_ids, workspace.required_count, workspace.reader,
                    config_.dataset.base_vectors, disk_vectors, workspace.reordered);
                disk_stats = stats.disk;
                raw_fallbacks = stats.fallback_vectors;
            } else {
                const auto vector_bytes = std::size_t(base_header_.dimension) * sizeof(T);
                disk_vectors.resize(disk_ids.size() * vector_bytes);
                auto& missing = workspace.reordered.fallback_ids;
                auto& positions = workspace.reordered.fallback_positions;
                missing.clear();
                positions.clear();
                for (std::size_t i = 0; i < disk_ids.size(); ++i) {
                    auto entry = std::lower_bound(
                        cached.begin(), cached.end(), disk_ids[i],
                        [](const auto& block, auto id) { return block.owner < id; });
                    if (entry != cached.end() && entry->owner == disk_ids[i]) {
                        const auto offset =
                            8 + std::uint64_t(disk_ids[i]) * vector_bytes - entry->range.offset;
                        std::memcpy(disk_vectors.data() + i * vector_bytes, entry->data + offset,
                                    vector_bytes);
                        entry->used = true;
                        ++metrics.prefetch_cache_hits;
                    } else {
                        missing.push_back(disk_ids[i]);
                        positions.push_back(i);
                    }
                }
                if (!missing.empty()) {
                    disk_stats = workspace.reader.read(missing, workspace.reordered.raw_vectors);
                    for (std::size_t i = 0; i < missing.size(); ++i)
                        std::memcpy(disk_vectors.data() + positions[i] * vector_bytes,
                                    workspace.reordered.raw_vectors.data() + i * vector_bytes,
                                    vector_bytes);
                }
            }
        }
        {
            const auto usage = workspace.prefetch.usage();
            metrics.prefetch_requests = prefetched.requests;
            metrics.prefetch_bytes = prefetched.bytes;
            metrics.unused_prefetch_requests = usage.unused_requests;
            metrics.unused_prefetch_bytes = usage.unused_bytes;
            metrics.prefetch_deferred = usage.deferred_blocks;
            metrics.prefetch_submissions = workspace.prefetch.submissions();
            disk_stats.requests += prefetched.requests;
            disk_stats.bytes += prefetched.bytes;
        }
        const auto io_end = Clock::now();
        if (!streamed) {
            std::size_t disk_index = 0;
            for (auto& candidate : candidates) {
                if (candidate.exact)
                    continue;
                const auto position = disk_index++;
                if (reordered_index_ && !workspace.reordered.found[position])
                    continue;
                const auto* vector = reinterpret_cast<const T*>(
                    disk_vectors.data() + position * base_header_.dimension * sizeof(T));
                candidate.distance = distance(query, vector, base_header_.dimension);
                candidate.exact = true;
            }
        }
        if (reordered_index_)
            candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                            [](const auto& candidate) { return !candidate.exact; }),
                             candidates.end());
        const auto k = static_cast<std::size_t>(config_.search.neighbors);
        if (candidates.size() < k)
            throw std::runtime_error("not enough search candidates");
        std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end());
        std::copy_n(candidates.begin(), k, output.begin());
        const auto end = Clock::now();
        metrics.rerank_ms = milliseconds(workspace.pq_end_time, end);
        metrics.total_ms = milliseconds(workspace.start_time, end);
        metrics.disk_requests = disk_stats.requests;
        metrics.disk_bytes = disk_stats.bytes;
        metrics.raw_fallbacks = raw_fallbacks;
        metrics.io_ms = milliseconds(workspace.io_start_time, io_end);
        metrics.io_wait_ms = milliseconds(wait_start, io_end);
    }
    const Config& config_;
    PruningTable pruning_table_;
    MatrixHeader base_header_, pq_header_;
    std::shared_ptr<SPTAG::VectorIndex> head_;
    std::shared_ptr<SPTAG::COMMON::IQuantizer> quantizer_;
    const std::uint8_t* adc_u8x4_codebooks_ = nullptr;
    PqStorage pq_codes_;
#ifdef TIERANNS_HAVE_CUDA
    std::unique_ptr<CudaPq> gpu_;
#endif
    std::unique_ptr<PostingLists> postings_;
    HeadIdMap head_ids_;
    std::unique_ptr<ReorderedIndex> reordered_index_;
    std::vector<int> cpu_ids_;
    std::vector<std::unique_ptr<WorkerScratch<T>>> worker_scratch_;
    std::vector<std::unique_ptr<QueryWorkspace<T>>> query_workspaces_;
};

double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    return values[std::min(values.size() - 1, static_cast<std::size_t>(fraction * values.size()))];
}
void save_results(const std::filesystem::path& path, const BatchResult& batch, int neighbors) {
    if (path.empty())
        return;
    std::ofstream output(path, std::ios::binary);
    const MatrixHeader header{static_cast<std::int32_t>(batch.neighbors.size()), neighbors};
    output.write(reinterpret_cast<const char*>(&header), sizeof(header));
    for (const auto& query : batch.neighbors)
        for (const auto& neighbor : query) {
            output.write(reinterpret_cast<const char*>(&neighbor.id), 4);
            output.write(reinterpret_cast<const char*>(&neighbor.distance), 4);
        }
    if (!output)
        throw std::runtime_error("cannot save search results: " + path.string());
}
template <class T>
void search_batches(const SearchEngine<T>& engine, const Config& config) {
    const auto& options = config.search;
    const auto queries =
        read_matrix<T>(config.dataset.queries, options.query_limit, config.dataset.dimension);
    std::vector<T> warmup_queries;
    if (options.warmup_limit > 0)
        warmup_queries =
            read_matrix<T>(config.dataset.warmup_queries.empty() ? config.dataset.queries
                                                                 : config.dataset.warmup_queries,
                           options.warmup_limit, config.dataset.dimension);
    const RecallEvaluator evaluator(config.dataset, queries, options.neighbors);
    std::ofstream metrics;
    if (!options.metrics_file.empty()) {
        metrics.open(options.metrics_file);
        if (!metrics)
            throw std::runtime_error("cannot write metrics file");
        metrics
            << "iteration,queries,seconds,qps,recall,mean_ms,p50_ms,p95_ms,p99_ms,head_ms,pq_ms,"
               "rerank_ms,mean_scanned_ids,mean_scored_ids,mean_disk_requests,mean_disk_bytes,mean_"
               "raw_fallbacks,adc_ms,candidate_ms,score_ms,io_ms,io_wait_ms,"
               "io_backend,registered_io_slots,io_buffer_bytes,"
               "stable_query_fraction,mean_pq_batches,mean_heap_updates,mean_stable_batch,"
               "mean_prefetch_requests,mean_prefetch_bytes,mean_unused_prefetch_requests,"
               "mean_unused_prefetch_bytes,mean_prefetch_cache_hits,mean_prefetch_deferred,"
               "initial_prefetch_candidates,"
               "mean_early_prefetch_requests,mean_early_prefetch_bytes,"
               "mean_stable_progress,mean_first_prefetch_candidates,"
               "mean_max_prefetch_candidates,mean_prefetch_expansions,"
               "pruned_query_fraction,mean_probe_lists,mean_probe_ids,mean_probe_duplicates,"
               "mean_boundary_ratio,mean_unique_candidates,mean_pruned_candidates,"
               "mean_probe_candidates,mean_protected_lists,pruning_lookup_fraction,"
               "repetition_prefilter_fraction,mean_avoided_hash_lookups,mean_prefetch_threshold_"
               "refreshes,mean_prefetch_"
               "submissions,registered_io_buffer_bytes,id_recall,perfect_query_fraction,pq_backend\n";
    }
    for (int iteration = 1; iteration <= options.iterations; ++iteration) {
        if (!warmup_queries.empty()) {
            const auto warmup = engine.run(warmup_queries);
            std::cout << "Warmup iteration=" << iteration
                      << " completed=" << warmup.neighbors.size() << '\n';
        }
        const auto batch = engine.run(queries);
        double prefetch_submissions = 0;
        double threshold_refreshes = 0;
        std::vector<double> latency;
        double head_ms = 0, pq_ms = 0, rerank_ms = 0, scanned = 0, scored = 0, requests = 0,
               bytes = 0, raw_fallbacks = 0;
        double adc_ms = 0, candidate_ms = 0, score_ms = 0, io_ms = 0;
        double io_wait_ms = 0;
        std::array<double, 12> overlap{};
        std::array<double, 4> progress{};
        std::array<double, 12> pruning{};
        for (const auto& query : batch.queries) {
            latency.push_back(query.total_ms);
            head_ms += query.head_ms;
            pq_ms += query.pq_ms;
            rerank_ms += query.rerank_ms;
            scanned += query.scanned_ids;
            scored += query.scored_ids;
            requests += query.disk_requests;
            bytes += query.disk_bytes;
            raw_fallbacks += query.raw_fallbacks;
            adc_ms += query.adc_ms;
            candidate_ms += query.candidate_ms;
            score_ms += query.score_ms;
            io_ms += query.io_ms;
            io_wait_ms += query.io_wait_ms;
            overlap[0] += query.stable_batch != 0;
            overlap[1] += query.pq_batches;
            overlap[2] += query.heap_updates;
            overlap[3] += query.stable_batch;
            overlap[4] += query.prefetch_requests;
            overlap[5] += query.prefetch_bytes;
            overlap[6] += query.unused_prefetch_requests;
            overlap[7] += query.unused_prefetch_bytes;
            overlap[8] += query.prefetch_cache_hits;
            overlap[9] += query.prefetch_deferred;
            overlap[10] += query.early_prefetch_requests;
            overlap[11] += query.early_prefetch_bytes;
            progress[0] += query.stable_progress;
            progress[1] += query.first_prefetch_candidates;
            progress[2] += query.max_prefetch_candidates;
            progress[3] += query.prefetch_expansions;
            prefetch_submissions += query.prefetch_submissions;
            threshold_refreshes += query.prefetch_threshold_refreshes;
            pruning[0] += query.pruning.applied;
            pruning[1] += query.pruning.probe_lists;
            pruning[2] += query.pruning.probe_ids;
            pruning[3] += query.pruning.probe_duplicates;
            pruning[4] += query.pruning.duplicate_ratio();
            pruning[5] += query.pruning.unique_candidates;
            pruning[6] += query.pruning.unique_candidates - query.scored_ids;
            pruning[7] += query.pruning.probe_candidates;
            pruning[8] += query.pruning.protected_lists;
            pruning[9] += query.pruning.lookup_used;
            pruning[10] += query.pruning.prefilter_used;
            pruning[11] += query.pruning.avoided_hash_lookups;
        }
        const auto scores = evaluator.evaluate(batch.neighbors);
        const double recall = scores.recall;
        const double count = batch.neighbors.size();
        const double mean = std::accumulate(latency.begin(), latency.end(), 0.0) / count;
        const double p50 = percentile(latency, 0.50), p95 = percentile(latency, 0.95),
                     p99 = percentile(latency, 0.99);
        std::cout << std::fixed << std::setprecision(6) << "Search iteration=" << iteration
                  << " queries=" << batch.neighbors.size() << " seconds=" << batch.seconds
                  << " qps=" << count / batch.seconds << " recall@" << options.neighbors << '='
                  << recall << " mean_ms=" << mean << " p99_ms=" << p99
                  << " mean_disk_requests=" << requests / count
                  << " mean_raw_fallbacks=" << raw_fallbacks / count
                  << " pq_backend=" << engine.pq_backend_name()
                  << " io_backend=" << engine.io_backend_name()
                  << " registered_io_slots=" << engine.registered_io_slots()
                  << " stable_query_fraction=" << overlap[0] / count
                  << " mean_prefetch_requests=" << overlap[4] / count
                  << " mean_unused_prefetch_requests=" << overlap[6] / count << " id_recall@"
                  << options.neighbors << '=' << scores.id_recall
                  << " perfect_query_fraction=" << scores.perfect_query_fraction << '\n';
        if (metrics)
            metrics << std::setprecision(12) << iteration << ',' << batch.neighbors.size() << ','
                    << batch.seconds << ',' << count / batch.seconds << ',' << recall << ',' << mean
                    << ',' << p50 << ',' << p95 << ',' << p99 << ',' << head_ms / count << ','
                    << pq_ms / count << ',' << rerank_ms / count << ',' << scanned / count << ','
                    << scored / count << ',' << requests / count << ',' << bytes / count << ','
                    << raw_fallbacks / count << ',' << adc_ms / count << ',' << candidate_ms / count
                    << ',' << score_ms / count << ',' << io_ms / count << ',' << io_wait_ms / count
                    << ',' << engine.io_backend_name() << ',' << engine.registered_io_slots() << ','
                    << engine.io_buffer_bytes() << ',' << overlap[0] / count << ','
                    << overlap[1] / count << ',' << overlap[2] / count << ','
                    << (overlap[0] ? overlap[3] / overlap[0] : 0) << ',' << overlap[4] / count
                    << ',' << overlap[5] / count << ',' << overlap[6] / count << ','
                    << overlap[7] / count << ',' << overlap[8] / count << ',' << overlap[9] / count
                    << ',' << options.rerank_candidates / 2 << ',' << overlap[10] / count << ','
                    << overlap[11] / count << ',' << (overlap[0] ? progress[0] / overlap[0] : 0)
                    << ',' << (overlap[0] ? progress[1] / overlap[0] : 0) << ','
                    << (overlap[0] ? progress[2] / overlap[0] : 0) << ',' << progress[3] / count
                    << ',' << pruning[0] / count << ',' << pruning[1] / count << ','
                    << pruning[2] / count << ',' << pruning[3] / count << ',' << pruning[4] / count
                    << ',' << pruning[5] / count << ',' << pruning[6] / count << ','
                    << pruning[7] / count << ',' << pruning[8] / count << ',' << pruning[9] / count
                    << ',' << pruning[10] / count << ',' << pruning[11] / count << ','
                    << threshold_refreshes / count << ',' << prefetch_submissions / count << ','
                    << engine.registered_io_bytes() << ',' << scores.id_recall << ','
                    << scores.perfect_query_fraction << ',' << engine.pq_backend_name() << '\n';
        save_results(options.results_file, batch, options.neighbors);
    }
}

template <class T>
void search_typed(const Config& config, bool use_gpu) {
    const SearchEngine<T> engine(config, use_gpu);
    search_batches(engine, config);
}

}  // namespace
void search_index(const Config& config, bool use_gpu) {
    config.validate();
    if (config.dataset.value_type == "uint8")
        search_typed<std::uint8_t>(config, use_gpu);
    else if (config.dataset.value_type == "int8")
        search_typed<std::int8_t>(config, use_gpu);
    else
        search_typed<float>(config, use_gpu);
}

}  // namespace tieranns
