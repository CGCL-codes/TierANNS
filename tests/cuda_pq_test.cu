#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "cuda_pq.h"
#include "tieranns/pq.h"

namespace {
struct Results {
    std::vector<int> ids;
    std::vector<float> distances;
    static void collect(void* state, const int* ids, const float* values, std::size_t size) {
        auto& out = *static_cast<Results*>(state);
        if (!size || size > 32 || out.ids.size() % 32)
            throw std::runtime_error("invalid PQ batch boundary");
        out.ids.insert(out.ids.end(), ids, ids + size);
        out.distances.insert(out.distances.end(), values, values + size);
    }
};

template <class T>
void compare(const char* type, int width, int dim, bool packed, std::size_t limit) {
    constexpr int rows = 20503;
    std::mt19937 rng(17);
    std::vector<T> query(width * dim), book(width * dim * 256);
    auto sample = [&] {
        if constexpr (std::is_same_v<T, float>)
            return static_cast<T>(int(rng() % 1000) * 0.0017f);
        else
            return static_cast<T>(rng() % 256);
    };
    std::generate(query.begin(), query.end(), sample);
    std::generate(book.begin(), book.end(), sample);
    std::vector<std::uint8_t> codes(rows * width);
    std::generate(codes.begin(), codes.end(), [&] { return rng() % 256; });
    std::vector<int> physical(rows), ids(rows);
    for (int i = 0; i < rows; ++i) {
        physical[i] = rows - 1 - i;
        ids[i] = 2 * i + 1;
    }
    std::shuffle(physical.begin(), physical.end(), rng);

    tieranns::CudaPq gpu(type, width * dim, width, packed, book.data(), codes.data(), rows, 2,
                         limit);
    if (gpu.resident_rows() > limit / width)
        throw std::runtime_error("exceeded residency limit");
    std::vector<float> table(256 * width);
    for (int n : {0, 1, 31, 32, 33, 8192, 8193, rows}) {
        std::generate(query.begin(), query.end(), sample);
        for (int i = 0; i < 256 * width; ++i) {
            float sum = 0;
            for (int j = 0; j < dim; ++j) {
                const float v = float(query[(i / 256) * dim + j]) - float(book[i * dim + j]);
                sum += v * v;
            }
            table[i] = sum;
        }
        const std::vector<int> selected(ids.begin(), ids.begin() + n);
        Results cpu, result;
        gpu.begin_query(n % 2, query.data());
        tieranns::PqDistanceTable(table, packed)
            .scan_candidates(codes.data(), selected, Results::collect, &cpu, physical.data());
        gpu.scan(n % 2, physical.data(), selected, Results::collect, &result);
        if (result.ids != selected || cpu.distances != result.distances)
            throw std::runtime_error(std::string(type) + " PQ mismatch at count " +
                                     std::to_string(n));
    }
}
}  // namespace

int main() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0))
        return 77;
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        return 1;
    }
    try {
        for (bool packed : {true, false}) {
            compare<std::uint8_t>("uint8", 32, 4, packed, SIZE_MAX);
            compare<std::int8_t>("int8", 25, 4, packed, 0);
            compare<float>("float32", 48, 2, packed, 9001 * 48);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
