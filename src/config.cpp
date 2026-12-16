#include "tieranns/config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace tieranns {
namespace {
using Ini = std::map<std::string, std::map<std::string, std::string>>;

std::string trim(std::string value) {
    const auto start = value.find_first_not_of(" \t\r\n");
    return start == std::string::npos
               ? ""
               : value.substr(start, value.find_last_not_of(" \t\r\n") - start + 1);
}
std::string lower(std::string value) {
    for (char& c : value)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value;
}
Ini read_ini(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("cannot open config: " + path.string());
    Ini ini;
    std::string line, section;
    int line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        line = trim(line);
        if (line.empty() || line[0] == ';' || line[0] == '#')
            continue;
        if (line.front() == '[' && line.back() == ']') {
            section = lower(trim(line.substr(1, line.size() - 2)));
            if (section.empty() || ini.count(section))
                throw std::runtime_error("duplicate or empty section at line " +
                                         std::to_string(line_number));
            ini[section];
        } else {
            const auto equals = line.find('=');
            if (section.empty() || equals == std::string::npos)
                throw std::runtime_error("invalid config line " + std::to_string(line_number));
            auto key = lower(trim(line.substr(0, equals)));
            if (key.empty() || !ini[section].emplace(key, trim(line.substr(equals + 1))).second)
                throw std::runtime_error("duplicate or empty key at line " +
                                         std::to_string(line_number));
        }
    }
    return ini;
}
template <class T>
T parse(const std::string& value) {
    T result{};
    std::istringstream input(value);
    if (!(input >> result))
        throw std::runtime_error("invalid config value: " + value);
    input >> std::ws;
    if (!input.eof())
        throw std::runtime_error("invalid config value: " + value);
    return result;
}
template <>
bool parse<bool>(const std::string& value) {
    auto text = lower(value);
    if (text == "true" || text == "1")
        return true;
    if (text == "false" || text == "0")
        return false;
    throw std::runtime_error("expected true or false: " + value);
}
template <>
std::string parse<std::string>(const std::string& value) {
    return value;
}
template <class T>
T get(const Ini& ini, const std::string& section, const std::string& key, T fallback) {
    auto group = ini.find(section);
    if (group == ini.end())
        return fallback;
    auto entry = group->second.find(key);
    return entry == group->second.end() ? fallback : parse<T>(entry->second);
}
std::filesystem::path get_path(const Ini& ini, const std::string& section, const std::string& key,
                               const std::filesystem::path& config_path) {
    std::filesystem::path result = get<std::string>(ini, section, key, "");
    if (result.empty())
        return result;
    return std::filesystem::absolute(result.is_absolute() ? result
                                                          : config_path.parent_path() / result)
        .lexically_normal();
}
DatasetConfig read_dataset(const Ini& ini, const std::filesystem::path& path) {
    DatasetConfig d;
    d.value_type = lower(get(ini, "dataset", "value_type", d.value_type));
    d.pq_bytes = get(ini, "dataset", "pq_bytes", d.pq_bytes);
    d.dimension = get(ini, "dataset", "dimension", d.dimension);
#define DATA_PATH(name) d.name = get_path(ini, "dataset", #name, path)
    DATA_PATH(base_vectors);
    DATA_PATH(pq_codes);
    DATA_PATH(pq_codebook);
    DATA_PATH(queries);
    DATA_PATH(warmup_queries);
    DATA_PATH(ground_truth);
    DATA_PATH(index_directory);
    DATA_PATH(reordered_index);
#undef DATA_PATH
    return d;
}
void require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}
}  // namespace

Config Config::load(const std::filesystem::path& path, bool for_build) {
    const auto ini = read_ini(path);
    const std::map<std::string, std::set<std::string>> allowed = {
        {"dataset",
         {"value_type", "dimension", "pq_bytes", "base_vectors", "pq_codes", "pq_codebook",
          "queries", "warmup_queries", "ground_truth", "index_directory", "reordered_index"}},
        {"build",
         {"select_head", "build_head", "build_postings", "build_reordered_index", "threads",
          "head_ratio", "replicas", "head_candidates", "max_checks", "neighborhood_size",
          "partition_trees", "refinement_iterations", "random_seed"}},
        {"search",
         {"threads", "head_candidates", "rerank_candidates", "neighbors", "max_checks",
          "max_distance_ratio", "query_limit", "warmup_limit", "iterations", "pq_distance",
          "results_file", "metrics_file", "enable_reorder_index", "head_graph_layout", "fp16_heads",
          "io_backend"}}};
    for (const auto& [section, entries] : ini) {
        require(allowed.count(section), "unknown config section: " + section);
        for (const auto& [key, value] : entries) {
            (void)value;
            require(allowed.at(section).count(key), "unknown config key: " + section + "." + key);
        }
    }
    Config config;
    config.dataset = read_dataset(ini, path);
#define BUILD(name) config.build.name = get(ini, "build", #name, config.build.name)
    BUILD(select_head);
    BUILD(build_head);
    BUILD(build_postings);
    BUILD(build_reordered_index);
    BUILD(threads);
    BUILD(head_ratio);
    BUILD(replicas);
    BUILD(head_candidates);
    BUILD(max_checks);
    BUILD(neighborhood_size);
    BUILD(partition_trees);
    BUILD(refinement_iterations);
    BUILD(random_seed);
#undef BUILD
#define SEARCH(name) config.search.name = get(ini, "search", #name, config.search.name)
    SEARCH(threads);
    SEARCH(head_candidates);
    SEARCH(rerank_candidates);
    SEARCH(neighbors);
    SEARCH(max_checks);
    SEARCH(max_distance_ratio);
    SEARCH(query_limit);
    SEARCH(warmup_limit);
    SEARCH(iterations);
    // Resolve the layout once, before initializing worker state.
    // An explicit choice is authoritative, even when the file is missing.
    const auto search = ini.find("search");
    if (search != ini.end() && search->second.count("enable_reorder_index")) {
        SEARCH(enable_reorder_index);
    } else {
        config.search.enable_reorder_index =
            (for_build && config.build.build_reordered_index) ||
            std::filesystem::is_regular_file(reordered_index_path(config));
    }
    SEARCH(head_graph_layout);
    SEARCH(fp16_heads);
    SEARCH(io_backend);
    SEARCH(pq_distance);
#undef SEARCH
    config.search.results_file = get_path(ini, "search", "results_file", path);
    config.search.metrics_file = get_path(ini, "search", "metrics_file", path);
    config.validate();
    return config;
}

DatasetConfig Config::load_index_dataset(const std::filesystem::path& path) {
    return read_dataset(read_ini(path), path);
}

void Config::validate() const {
    require(dataset.value_type == "uint8" || dataset.value_type == "int8" ||
                dataset.value_type == "float32",
            "value_type must be uint8, int8 or float32");
    require(dataset.dimension > 0, "dimension must be positive");
    require(
        dataset.pq_bytes >= 0 && (!dataset.pq_bytes || dataset.dimension % dataset.pq_bytes == 0),
        "pq_bytes must divide the vector dimension");
    require(!dataset.base_vectors.empty() && !dataset.pq_codes.empty() &&
                !dataset.pq_codebook.empty() && !dataset.index_directory.empty(),
            "base_vectors, pq_codes, pq_codebook and index_directory are required");
    require(build.threads > 0 && build.threads <= 1024, "build.threads must be in [1, 1024]");
    require(std::isfinite(build.head_ratio) && build.head_ratio > 0 && build.head_ratio < 1,
            "head_ratio must be in (0, 1)");
    require(build.replicas > 0 && build.head_candidates >= build.replicas &&
                build.max_checks >= build.head_candidates,
            "build requires max_checks >= head_candidates >= replicas > 0");
    require(build.neighborhood_size > 0 && build.partition_trees > 0 &&
                build.refinement_iterations >= 0 && build.random_seed >= 0,
            "invalid graph build parameters");
    require(search.threads > 0 && search.threads <= 1024, "search.threads must be in [1, 1024]");
    require(!search.fp16_heads || (dataset.value_type == "float32" && dataset.dimension == 96 &&
                                   !search.enable_reorder_index),
            "fp16_heads requires 96-dimensional float32 vectors and raw SSD reads");
    require(search.head_graph_layout == "fixed" || search.head_graph_layout == "compact" ||
                search.head_graph_layout == "dense",
            "head_graph_layout must be fixed, compact or dense");
    require(search.io_backend == "auto" || search.io_backend == "native_aio" ||
                search.io_backend == "io_uring",
            "io_backend must be auto, native_aio or io_uring");
    require(search.head_candidates >= search.rerank_candidates &&
                search.rerank_candidates >= search.neighbors && search.neighbors > 0,
            "search requires head_candidates >= rerank_candidates >= neighbors > 0");
    require(search.max_checks >= search.head_candidates && search.query_limit > 0 &&
                search.warmup_limit >= 0 && search.iterations > 0,
            "invalid search counts");
    require(std::isfinite(search.max_distance_ratio) && search.max_distance_ratio > 0,
            "invalid search distance ratio");
    require(search.pq_distance == "quantized" || search.pq_distance == "float",
            "pq_distance must be quantized or float");
    const auto absolute = [](const std::filesystem::path& path) {
        return std::filesystem::absolute(path).lexically_normal();
    };
    const std::filesystem::path inputs[] = {dataset.base_vectors,
                                            dataset.pq_codes,
                                            dataset.pq_codebook,
                                            dataset.queries,
                                            dataset.warmup_queries,
                                            dataset.ground_truth,
                                            dataset.index_directory / "tieranns.ini",
                                            dataset.index_directory / "postings.bin",
                                            reordered_index_path(*this),
                                            dataset.index_directory / "SPTAGHeadVectorIDs.bin"};
    for (const auto& output : {search.results_file, search.metrics_file}) {
        if (output.empty())
            continue;
        for (const auto& input : inputs)
            if (!input.empty())
                require(absolute(output) != absolute(input),
                        "output path aliases an input file: " + output.string());
    }
    require(search.results_file.empty() || search.metrics_file.empty() ||
                absolute(search.results_file) != absolute(search.metrics_file),
            "results_file and metrics_file must differ");
}

void Config::save(const std::filesystem::path& path) const {
    validate();
    require(!std::filesystem::exists(path), "refusing to overwrite config: " + path.string());
    std::ofstream out(path);
    require(bool(out), "cannot write config: " + path.string());
    out << std::boolalpha << std::setprecision(9) << "[dataset]\n";
#define DATA(name) out << #name "=" << dataset.name << '\n'
    DATA(value_type);
    DATA(dimension);
    DATA(pq_bytes);
#undef DATA
#define DATA(name) out << #name "=" << dataset.name.string() << '\n'
    DATA(base_vectors);
    DATA(pq_codes);
    DATA(pq_codebook);
    DATA(queries);
    DATA(warmup_queries);
    DATA(ground_truth);
    DATA(index_directory);
    DATA(reordered_index);
#undef DATA
    out << "\n[build]\n";
#define BUILD(name) out << #name "=" << build.name << '\n'
    BUILD(select_head);
    BUILD(build_head);
    BUILD(build_postings);
    BUILD(build_reordered_index);
    BUILD(threads);
    BUILD(head_ratio);
    BUILD(replicas);
    BUILD(head_candidates);
    BUILD(max_checks);
    BUILD(neighborhood_size);
    BUILD(partition_trees);
    BUILD(refinement_iterations);
    BUILD(random_seed);
#undef BUILD
    out << "\n[search]\n";
#define SEARCH(name) out << #name "=" << search.name << '\n'
    SEARCH(threads);
    SEARCH(head_candidates);
    SEARCH(rerank_candidates);
    SEARCH(neighbors);
    SEARCH(max_checks);
    SEARCH(max_distance_ratio);
    SEARCH(query_limit);
    SEARCH(warmup_limit);
    SEARCH(iterations);
    SEARCH(enable_reorder_index);
    SEARCH(head_graph_layout);
    SEARCH(fp16_heads);
    SEARCH(io_backend);
    SEARCH(pq_distance);
#undef SEARCH
    out << "results_file=" << search.results_file.string()
        << "\nmetrics_file=" << search.metrics_file.string() << '\n';
    require(bool(out), "failed writing config");
}

std::filesystem::path reordered_index_path(const Config& config) {
    return config.dataset.reordered_index.empty()
               ? config.dataset.index_directory / "SPTAGFusionIndex.bin"
               : config.dataset.reordered_index;
}
}  // namespace tieranns
