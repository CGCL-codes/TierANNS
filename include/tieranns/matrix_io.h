#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>

#include "inc/Core/Common.h"
#include "tieranns/config.h"

namespace tieranns {
struct MatrixHeader {
    std::int32_t count;
    std::int32_t dimension;
};
inline MatrixHeader read_header(const std::filesystem::path& path, std::size_t element_bytes,
                                bool allow_truth_distances = false) {
    MatrixHeader header{};
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(&header), sizeof(header)) || header.count <= 0 ||
        header.dimension <= 0)
        throw std::runtime_error("invalid binary matrix: " + path.string());
    const auto expected_bytes =
        8 + static_cast<std::uint64_t>(header.count) * header.dimension * element_bytes;
    const auto file_bytes = std::filesystem::file_size(path);
    const auto truth_bytes = 8 + static_cast<std::uint64_t>(header.count) * header.dimension *
                                     (element_bytes + sizeof(float));
    if (file_bytes != expected_bytes && !(allow_truth_distances && file_bytes == truth_bytes))
        throw std::runtime_error("binary matrix size mismatch: " + path.string());
    return header;
}

// Validate the shape and codebook before allocating the graph or loading PQ rows.
template <class T>
void validate_pq_inputs(const DatasetConfig& data, MatrixHeader base, MatrixHeader codes) {
    if (base.dimension != data.dimension || base.count != codes.count ||
        (data.pq_bytes && data.pq_bytes != codes.dimension) || base.dimension % codes.dimension)
        throw std::runtime_error("base / PQ matrix mismatch");
    std::ifstream book(data.pq_codebook, std::ios::binary);
    SPTAG::QuantizerType type{};
    SPTAG::VectorValueType scalar{};
    std::int32_t shape[3]{};
    if (!book.read(reinterpret_cast<char*>(&type), sizeof(type)) ||
        !book.read(reinterpret_cast<char*>(&scalar), sizeof(scalar)) ||
        !book.read(reinterpret_cast<char*>(shape), sizeof(shape)) ||
        type != SPTAG::QuantizerType::PQQuantizer || scalar != SPTAG::GetEnumValueType<T>() ||
        shape[0] != codes.dimension || shape[1] != 256 ||
        shape[2] != base.dimension / codes.dimension ||
        std::filesystem::file_size(data.pq_codebook) !=
            14 + std::uint64_t(base.dimension) * 256 * sizeof(T))
        throw std::runtime_error("PQ codebook type, shape or size mismatch: " +
                                 data.pq_codebook.string());
}
}  // namespace tieranns
