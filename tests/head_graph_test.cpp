#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "inc/Core/Common/PackedHeadGraph.h"

namespace {
using Graph = SPTAG::COMMON::PackedHeadGraph;
using Layout = Graph::Layout;
using Id = std::int32_t;

void require(bool yes, const char* message) {
    if (!yes)
        throw std::runtime_error(message);
}
void compare(const Id* source, Id rows, Layout layout, int threads) {
    Graph graph;
    require(graph.Pack(source, rows, 32, threads, layout), "valid matrix not packed");
    int mismatch = 0;
    std::uint64_t edges = 0;
#pragma omp parallel for num_threads(threads) reduction(| : mismatch) reduction(+ : edges)
    for (std::int64_t i = 0; i < rows; ++i) {
        alignas(64) Id simd[32], scalar[32];
        const auto* row = source + i * 32;
        graph.Decode(i, simd);
        graph.DecodeScalar(i, scalar);
        mismatch |= std::memcmp(row, simd, sizeof(simd)) != 0;
        mismatch |= std::memcmp(row, scalar, sizeof(scalar)) != 0;
        for (int j = 0; j < 32; ++j)
            edges += row[j] >= 0;
    }
    require(!mismatch, "decoded row differs");
    require(edges == graph.Edges(), "edge count differs");
    if (layout != Layout::Auto)
        require(graph.Trimmed() == (layout == Layout::Trimmed), "wrong layout");
    std::cout << "layout=" << (graph.Trimmed() ? "trimmed" : "fixed") << " rows=" << rows
              << " slots=" << std::uint64_t(rows) * 32 << " edges=" << edges
              << " bits=" << graph.Bits() << " bytes=" << graph.Bytes()
              << " scalar_and_simd_mismatches=0" << std::endl;
}
void verify_file(const char* path) {
    std::ifstream file(path, std::ios::binary);
    Id rows, k;
    require(file.read(reinterpret_cast<char*>(&rows), 4) &&
                file.read(reinterpret_cast<char*>(&k), 4) && rows > 0 && k == 32,
            "invalid graph header");
    const auto entries = std::size_t(rows) * 32;
    auto source = std::unique_ptr<Id[]>(new Id[entries]);
    require(file.read(reinterpret_cast<char*>(source.get()), entries * 4) && file.peek() == EOF,
            "wrong graph size");
    for (auto layout : {Layout::Fixed, Layout::Trimmed})
        compare(source.get(), rows, layout, 16);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        for (int i = 1; i < argc; ++i)
            verify_file(argv[i]);
        return 0;
    }
    std::mt19937 rng(42);
    for (Id n :
         {31, 32, 33, 63, 64, 127, 128, 255, 256, 1023, 1024, 4097, 8193, 65535, 65536, 132007}) {
        std::vector<Id> source(std::size_t(n) * 32, -1);
        for (int r = 0; r < n - 1; ++r) {
            int degree = r % 33;
            if (n > 65536 && r >= 8192 && r < 16384)
                degree = 0;
            for (int i = 0; i < degree; ++i)
                source[std::size_t(r) * 32 + i] = (i == 0 ? n - 1 : (i == 1 ? 0 : rng() % n));
        }
        for (auto mode : {Layout::Fixed, Layout::Trimmed, Layout::Auto})
            compare(source.data(), n, mode, 4);
    }
    std::vector<Id> rows(1024 * 32, 0);
    Graph full;
    require(full.Pack(rows.data(), 1024, 32, 1) && !full.Trimmed(), "dense layout choice");
    for (int i = 0; i < 1024; ++i)
        rows[32 * i + 31] = -1;
    Graph almost_full;
    require(almost_full.Pack(rows.data(), 1024, 32, 1) && !almost_full.Trimmed(),
            "offsets cost more than removing one slot");
    require(almost_full.Bytes() == 1024 * 11 * 4 + 128, "unexpected fixed-size overhead");
    std::fill(rows.begin(), rows.end(), -1);
    Graph empty;
    require(empty.Pack(rows.data(), 1024, 32, 1) && empty.Trimmed(), "empty layout choice");
    Graph skipped;
    for (auto mode : {Layout::Fixed, Layout::Trimmed, Layout::Auto})
        require(!skipped.Pack(rows.data(), 1, 32, 1, mode), "tiny graph would grow");
    require(!skipped.Pack(rows.data(), 1024, 16, 1), "wrong width");
    rows[31] = -35;
    rows[256 * 32 + 31] = -2;
    rows[1023 * 32 + 31] = -65000;
    for (auto mode : {Layout::Fixed, Layout::Trimmed, Layout::Auto})
        compare(rows.data(), 1024, mode, 2);
    rows[30] = -35;
    require(!skipped.Pack(rows.data(), 1024, 32, 1), "interior marker lost");
    rows[30] = -1;
    rows[31] = 0;
    require(!skipped.Pack(rows.data(), 1024, 32, 1), "hole before neighbor lost");
    rows[31] = 1024;
    bool invalid = false;
    try {
        skipped.Pack(rows.data(), 1024, 32, 1);
    } catch (const std::runtime_error&) {
        invalid = true;
    }
    require(invalid && !skipped.Active(), "out of range neighbor");
}
