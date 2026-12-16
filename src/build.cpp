#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "inc/Core/Common/SIMDUtils.h"
#include "inc/Core/SPANN/ExtraFullGraphSearcher.h"
#include "inc/Core/SPANN/Index.h"
#include "pq_builder.h"
#include "tieranns/pipeline.h"

namespace tieranns {
namespace {
template <class T>
void build_reordered_typed(const Config& config,
                           std::shared_ptr<SPTAG::VectorIndex> head = nullptr) {
    const auto destination = reordered_index_path(config);
    if (std::filesystem::exists(destination) || std::filesystem::is_symlink(destination))
        throw std::runtime_error("refusing to overwrite reordered index: " + destination.string());
    if (!head &&
        SPTAG::VectorIndex::LoadIndex((config.dataset.index_directory / "HeadIndex").string(),
                                      head) != SPTAG::ErrorCode::Success)
        throw std::runtime_error("cannot load existing HeadIndex for reordered build");
    if (head->GetVectorValueType() != SPTAG::GetEnumValueType<T>() ||
        head->GetFeatureDim() != config.dataset.dimension)
        throw std::runtime_error("reordered build HeadIndex type/dimension mismatch");
    head->SetParameter("NumberOfThreads", std::to_string(config.build.threads));
    head->SetParameter("MaxCheck", std::to_string(config.build.max_checks));
    if (head->UpdateIndex() != SPTAG::ErrorCode::Success)
        throw std::runtime_error("cannot prepare reordered build head search");
    auto reader_options = std::make_shared<SPTAG::Helper::ReaderOptions>(
        SPTAG::GetEnumValueType<T>(), config.dataset.dimension, SPTAG::VectorFileType::DEFAULT);
    auto reader = SPTAG::Helper::VectorSetReader::CreateInstance(reader_options);
    if (reader->LoadFile(config.dataset.base_vectors.string()) != SPTAG::ErrorCode::Success)
        throw std::runtime_error("cannot open base vectors for reordered build");
    SPTAG::SPANN::Options options;
    options.m_indexDirectory = config.dataset.index_directory.string();
    options.m_tmpdir = destination.parent_path().string();
    options.m_iSSDNumberOfThreads = config.build.threads;
    options.m_internalResultNum = config.build.head_candidates;
    options.m_maxCheck = config.build.max_checks;
    options.m_distCalcMethod = SPTAG::DistCalcMethod::L2;
    options.m_valueType = SPTAG::GetEnumValueType<T>();
    options.m_dim = config.dataset.dimension;
    // One owner per non-Head vector, independent of replicated ANN postings.
    options.m_postingPageLimit = 0;
    std::filesystem::create_directories(destination.parent_path());
    omp_set_num_threads(config.build.threads);
    std::srand(config.build.random_seed);
    SPTAG::SPANN::ExtraFullGraphSearcher<T> writer;
    if (!writer.BuildIndexFusion(reader, head, options, destination.string()))
        throw std::runtime_error("reordered index build failed");
    std::cout << "Built reordered index: " << destination << '\n';
}

template <class T>
void build_typed(const Config& config) {
    const auto& data = config.dataset;
    const auto& build = config.build;
    if (std::filesystem::exists(data.index_directory / "tieranns.ini"))
        throw std::runtime_error("index already exists; choose a new index_directory");
    if (build.build_reordered_index && (std::filesystem::exists(reordered_index_path(config)) ||
                                        std::filesystem::is_symlink(reordered_index_path(config))))
        throw std::runtime_error("refusing to overwrite existing reordered index");
    std::filesystem::create_directories(data.index_directory);
    prepare_pq<T>(config);
    SPTAG::SPANN::Index<T> index;
    auto set = [&](const char* section, const char* name, const std::string& value) {
        if (index.SetParameter(name, value.c_str(), section) != SPTAG::ErrorCode::Success)
            throw std::runtime_error(std::string("backend rejected parameter: ") + name);
    };
    const auto boolean = [](bool value) { return value ? "true" : "false"; };
    set("Base", "ValueType", SPTAG::Helper::Convert::ConvertToString(SPTAG::GetEnumValueType<T>()));
    set("Base", "DistCalcMethod", "L2");
    set("Base", "IndexAlgoType", "BKT");
    set("Base", "Dim", std::to_string(data.dimension));
    set("Base", "VectorPath", data.base_vectors.string());
    set("Base", "VectorType", "DEFAULT");
    set("Base", "IndexDirectory", data.index_directory.string());
    set("Base", "PostingListIndex", "postings.bin");
    set("SelectHead", "isExecute", boolean(build.select_head));
    set("SelectHead", "Ratio", std::to_string(build.head_ratio));
    set("SelectHead", "TreeNumber", "1");
    set("SelectHead", "BKTKmeansK", "32");
    set("SelectHead", "BKTLeafSize", "8");
    set("SelectHead", "SamplesNumber", "1000");
    set("SelectHead", "SelectThreshold", "0");
    set("SelectHead", "SplitFactor", "0");
    set("SelectHead", "SplitThreshold", "0");
    set("SelectHead", "NumberOfThreads", std::to_string(build.threads));
    set("BuildHead", "isExecute", boolean(build.build_head));
    set("BuildHead", "NumberOfThreads", std::to_string(build.threads));
    set("BuildHead", "NeighborhoodSize", std::to_string(build.neighborhood_size));
    set("BuildHead", "TPTNumber", std::to_string(build.partition_trees));
    set("BuildHead", "TPTLeafSize", "2000");
    set("BuildHead", "MaxCheck", std::to_string(build.max_checks));
    set("BuildHead", "MaxCheckForRefineGraph", std::to_string(build.max_checks));
    set("BuildHead", "RefineIterations", std::to_string(build.refinement_iterations));
    // Enter the backend's SSD stage to load head IDs even for a partial build.
    set("BuildSSDIndex", "isExecute", "true");
    set("BuildSSDIndex", "BuildSsdIndex", boolean(build.build_postings));
    set("BuildSSDIndex", "NumberOfThreads", std::to_string(build.threads));
    set("BuildSSDIndex", "MaxCheck", std::to_string(build.max_checks));
    set("BuildSSDIndex", "InternalResultNum", std::to_string(build.head_candidates));
    set("BuildSSDIndex", "ReplicaCount", std::to_string(build.replicas));
    set("BuildSSDIndex", "PostingPageLimit", "0");
    set("BuildSSDIndex", "TmpDir", data.index_directory.string());
    set("BuildSSDIndex", "EnableGPU", "false");
    set("BuildSSDIndex", "EnableReorderIndex", "false");
    // Each query worker creates its own AIO context at search time.
    set("BuildSSDIndex", "ResultNum", "0");
    std::srand(build.random_seed);
    if (index.BuildIndex() != SPTAG::ErrorCode::Success)
        throw std::runtime_error("index build failed");
    if (!std::filesystem::is_regular_file(data.index_directory / "postings.bin"))
        throw std::runtime_error(
            "postings.bin missing; enable build_postings or supply a completed postings stage");
    if (build.build_reordered_index)
        build_reordered_typed<T>(config, index.GetMemoryIndex());
    config.save(data.index_directory / "tieranns.ini");
    std::cout << "Built index: " << data.index_directory << '\n';
}
}  // namespace

void build_reordered_index(const Config& config) {
    config.validate();
    if (config.dataset.value_type == "uint8")
        build_reordered_typed<std::uint8_t>(config);
    else if (config.dataset.value_type == "int8")
        build_reordered_typed<std::int8_t>(config);
    else
        build_reordered_typed<float>(config);
}

void build_index(const Config& config) {
    config.validate();
    if (!config.build.select_head && !config.build.build_head && !config.build.build_postings) {
        if (config.build.build_reordered_index) {
            build_reordered_index(config);
            return;
        }
        throw std::runtime_error(
            "build requires at least one enabled build stage; use search to load an existing "
            "index");
    }
    if (config.dataset.value_type == "uint8")
        build_typed<std::uint8_t>(config);
    else if (config.dataset.value_type == "int8")
        build_typed<std::int8_t>(config);
    else
        build_typed<float>(config);
}
}  // namespace tieranns
