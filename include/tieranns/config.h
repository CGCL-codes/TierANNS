#pragma once

#include <filesystem>
#include <string>

namespace tieranns {

struct DatasetConfig {
    std::string value_type = "uint8";
    int dimension = 128;
    int pq_bytes = 0;  // Zero infers the code width from the matrix.
    std::filesystem::path base_vectors;
    std::filesystem::path pq_codes;
    std::filesystem::path pq_codebook;
    std::filesystem::path queries;
    std::filesystem::path warmup_queries;
    std::filesystem::path ground_truth;
    std::filesystem::path index_directory;
    // Empty selects index_directory/SPTAGFusionIndex.bin.
    std::filesystem::path reordered_index;
};

struct BuildConfig {
    bool select_head = true;
    bool build_head = true;
    bool build_postings = true;
    bool build_reordered_index = false;
    int threads = 32;
    double head_ratio = 0.01;
    int replicas = 8;
    int head_candidates = 64;
    int max_checks = 16324;
    int neighborhood_size = 32;
    int partition_trees = 32;
    int refinement_iterations = 3;
    int random_seed = 42;
};

struct SearchConfig {
    int threads = 64;
    int head_candidates = 125;
    int rerank_candidates = 72;
    int neighbors = 10;
    int max_checks = 1024;
    float max_distance_ratio = 8.0f;
    int query_limit = 10000;
    int warmup_limit = 10000;
    int iterations = 3;
    bool enable_reorder_index = false;
    bool fp16_heads = false;
    std::string head_graph_layout = "compact";
    std::string io_backend = "auto";
    std::string pq_distance = "quantized";
    std::filesystem::path results_file;
    std::filesystem::path metrics_file;
};

struct Config {
    DatasetConfig dataset;
    BuildConfig build;
    SearchConfig search;
    // A build may create the Fusion file after parsing the INI.
    static Config load(const std::filesystem::path& path, bool for_build = false);
    // Stored search parameters never control a loaded index. Read only the
    // dataset identity so existing sealed SSD manifests remain usable.
    static DatasetConfig load_index_dataset(const std::filesystem::path& path);
    void save(const std::filesystem::path& path) const;
    void validate() const;
};

std::filesystem::path reordered_index_path(const Config& config);

}  // namespace tieranns
