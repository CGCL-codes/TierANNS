#include "tieranns/recall.h"

#include <fstream>
#include <type_traits>

#include "inc/Core/Common/DistanceUtils.h"
#include "tieranns/matrix_io.h"

namespace tieranns {
template <class T>
RecallEvaluator::RecallEvaluator(const DatasetConfig& data, const std::vector<T>& queries,
                                 std::size_t k)
    : k_(k) {
    if (data.ground_truth.empty())
        return;
    const auto truth = read_header(data.ground_truth, sizeof(std::int32_t), true);
    const auto base = read_header(data.base_vectors, sizeof(T));
    base_count_ = base.count;
    if (base.dimension != data.dimension || queries.size() % base.dimension)
        throw std::runtime_error("recall dimension mismatch");
    const auto n = queries.size() / base.dimension;
    const auto width = static_cast<std::size_t>(truth.dimension);
    if (!k || k > width || n > static_cast<std::size_t>(truth.count))
        throw std::runtime_error("ground truth has too few queries or neighbors");

    // The optional distances follow all ID rows, even when query_limit
    // requests only a prefix of the file.
    const auto offset =
        sizeof(MatrixHeader) + std::uint64_t(truth.count) * width * sizeof(std::int32_t);
    std::ifstream ids(data.ground_truth, std::ios::binary);
    ids.seekg(sizeof(MatrixHeader));
    std::ifstream distances;
    const bool has_distances = std::filesystem::file_size(data.ground_truth) > offset;
    if (has_distances) {
        distances.open(data.ground_truth, std::ios::binary);
        distances.seekg(offset);
    }
    std::ifstream vectors;
    std::vector<T> vector(base.dimension);
    const auto l2 = SPTAG::COMMON::DistanceCalcSelector<T>(SPTAG::DistCalcMethod::L2);
    std::vector<std::int32_t> labels(width);
    std::vector<float> d(width);
    rows_.reserve(n);
    ids_.reserve(n * k);
    for (std::size_t q = 0; q < n; ++q) {
        if (!ids.read(reinterpret_cast<char*>(labels.data()), width * sizeof(labels[0])))
            throw std::runtime_error("short ground truth ID matrix");
        for (auto id : labels)
            if (id < 0 || id >= base.count)
                throw std::runtime_error("ground truth has invalid IDs");
        const auto exact = [&](std::size_t rank) {
            if (!vectors.is_open())
                vectors.open(data.base_vectors, std::ios::binary);
            const auto bytes = base.dimension * sizeof(T);
            vectors.seekg(sizeof(MatrixHeader) + std::uint64_t(labels[rank]) * bytes);
            if (!vectors.read(reinterpret_cast<char*>(vector.data()), bytes))
                throw std::runtime_error("cannot read ground truth vector");
            return l2(queries.data() + q * base.dimension, vector.data(), base.dimension);
        };
        Row row{ids_.size(), k, k - 1};
        if (has_distances) {
            if (!distances.read(reinterpret_cast<char*>(d.data()), width * sizeof(float)))
                throw std::runtime_error("short ground truth distance matrix");
            if (!std::is_sorted(d.begin(), d.end()) ||
                !std::all_of(d.begin(), d.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("expected finite sorted ground truth distances");
            const auto cutoff = d[k - 1];
            while (row.closer && d[row.closer - 1] == cutoff)
                --row.closer;
            while (row.count < width && d[row.count] == cutoff)
                ++row.count;
            // Match listed IDs using the reference ordering. For an incomplete
            // FP32 tie group, compare unlisted IDs in the reranker's arithmetic.
            if (row.count == width)
                row.open_cutoff = std::is_floating_point_v<T> ? exact(k - 1) : cutoff;
        } else {
            // For ID-only truth, recover just the cutoff and the tied suffix
            // of the first K. Final neighbor distances are exact squared L2.
            row.open_cutoff = exact(k - 1);
            while (row.closer && exact(row.closer - 1) == row.open_cutoff)
                --row.closer;
        }
        ids_.insert(ids_.end(), labels.begin(), labels.begin() + row.count);
        std::sort(labels.begin(), labels.end());
        if (std::adjacent_find(labels.begin(), labels.end()) != labels.end())
            throw std::runtime_error("duplicate ID in ground truth row");
        rows_.push_back(row);
    }
}

template RecallEvaluator::RecallEvaluator(const DatasetConfig&, const std::vector<std::int8_t>&,
                                          std::size_t);
template RecallEvaluator::RecallEvaluator(const DatasetConfig&, const std::vector<std::uint8_t>&,
                                          std::size_t);
template RecallEvaluator::RecallEvaluator(const DatasetConfig&, const std::vector<float>&,
                                          std::size_t);
}  // namespace tieranns
