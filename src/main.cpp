#include <exception>
#include <iostream>
#include <string>

#include "tieranns/pipeline.h"
#ifdef TIERANNS_HAVE_CUDA
#include "cuda_pq.h"
#endif

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout
                << "TierANNS: CPU head index + PQ + SSD exact reranking\n"
                   "  tieranns build CONFIG.ini                 Train or reuse PQ and build the "
                   "index\n"
                   "  tieranns search CONFIG.ini [--gpu]        Search an existing index\n"
                   "  tieranns build-search CONFIG.ini [--gpu]  Build and search the index\n"
                   "  tieranns build-reorder CONFIG.ini         Add the reordered SSD layout\n"
                   "  --gpu  Run PQ filtering on CUDA (requires -DTIERANNS_CUDA=ON)\n";
            return 0;
        }
        if (argc != 3 && argc != 4)
            throw std::runtime_error("usage: tieranns COMMAND CONFIG.ini [--gpu]");
        const std::string command = argv[1];
        if (command != "build" && command != "search" && command != "build-search" &&
            command != "build-reorder")
            throw std::runtime_error("unknown command: " + command);
        const bool use_gpu = argc == 4;
        if (use_gpu &&
            (std::string(argv[3]) != "--gpu" || (command != "search" && command != "build-search")))
            throw std::runtime_error("expected --gpu after a search or build-search configuration");
#ifdef TIERANNS_HAVE_CUDA
        if (use_gpu)
            tieranns::CudaPq::check_device();
#else
        if (use_gpu)
            throw std::runtime_error("--gpu requires a build with -DTIERANNS_CUDA=ON");
#endif
        const auto config = tieranns::Config::load(argv[2], command != "search");
        if (command == "build-reorder") {
            tieranns::build_reordered_index(config);
            return 0;
        }
        if (command != "search")
            tieranns::build_index(config);
        if (command != "build")
            tieranns::search_index(config, use_gpu);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TierANNS error: " << error.what() << '\n';
        return 1;
    }
}
