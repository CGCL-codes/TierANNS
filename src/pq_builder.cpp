#include "pq_builder.h"

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <vector>

#include "pq_trainer.h"
#include "tieranns/matrix_io.h"

namespace tieranns {
namespace {
void train_pq(const Config& config) {
    const auto& data = config.dataset;
    if (data.pq_bytes == 0)
        throw std::runtime_error("set dataset.pq_bytes to train a new PQ codebook");
    if (data.pq_codes == data.pq_codebook)
        throw std::runtime_error("pq_codes and pq_codebook must be different files");
    for (const auto& path :
         {data.queries, data.ground_truth, data.warmup_queries,
          data.index_directory / "postings.bin", data.index_directory / "tieranns.ini",
          data.index_directory / "SPTAGHeadVectorIDs.bin",
          data.index_directory / "SPTAGHeadVectors.bin", reordered_index_path(config)}) {
        if (data.pq_codes == path || data.pq_codebook == path)
            throw std::runtime_error("PQ output conflicts with another dataset file: " +
                                     path.string());
    }
    std::cout << "Training PQ (" << data.pq_bytes << " bytes per vector, " << config.build.threads
              << " threads)" << std::endl;
    // Pass resolved paths as separate arguments, never as shell or Python source.
    std::vector<std::string> args{"python3",
                                  "-c",
                                  pq_trainer,
                                  "--dataset",
                                  data.base_vectors.string(),
                                  data.pq_codes.string(),
                                  data.pq_codebook.string(),
                                  data.value_type,
                                  std::to_string(data.dimension),
                                  std::to_string(data.pq_bytes),
                                  std::to_string(config.build.random_seed),
                                  "--threads",
                                  std::to_string(config.build.threads)};
    std::vector<char*> argv;
    for (auto& arg : args)
        argv.push_back(arg.data());
    argv.push_back(nullptr);

    pid_t child;
    const int error = posix_spawnp(&child, argv[0], nullptr, nullptr, argv.data(), environ);
    if (error)
        throw std::system_error(error, std::generic_category(),
                                "PQ training requires python3 on PATH");
    int status;
    while (waitpid(child, &status, 0) == -1) {
        if (errno != EINTR)
            throw std::system_error(errno, std::generic_category(), "waiting for PQ training");
    }
    if (WIFSIGNALED(status))
        throw std::runtime_error("PQ training terminated by signal " +
                                 std::to_string(WTERMSIG(status)));
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("PQ training failed, see trainer output above");
}
}  // namespace

template <class T>
void prepare_pq(const Config& config) {
    const auto& data = config.dataset;
    const auto base = read_header(data.base_vectors, sizeof(T));
    if (base.dimension != data.dimension)
        throw std::runtime_error("base dimension differs from dataset.dimension");
    const auto present = [](const std::filesystem::path& path) {
        if (std::filesystem::is_regular_file(path))
            return true;
        if (std::filesystem::exists(path) || std::filesystem::is_symlink(path))
            throw std::runtime_error("expected a regular PQ file: " + path.string());
        return false;
    };
    const bool codes = present(data.pq_codes);
    const bool book = present(data.pq_codebook);
    if (codes != book)
        throw std::runtime_error("incomplete PQ pair, missing " +
                                 (codes ? data.pq_codebook : data.pq_codes).string() +
                                 ". Supply both files or choose two unused output paths");
    if (!codes)
        train_pq(config);
    validate_pq_inputs<T>(data, base, read_header(data.pq_codes, 1));
    std::cout << (codes ? "Reusing" : "Generated") << " PQ files: " << data.pq_codes << " and "
              << data.pq_codebook << std::endl;
}

template void prepare_pq<std::uint8_t>(const Config&);
template void prepare_pq<std::int8_t>(const Config&);
template void prepare_pq<float>(const Config&);
}  // namespace tieranns
