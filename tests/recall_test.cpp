#include "tieranns/recall.h"

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {
struct Neighbor {
    int id;
    float distance;
};
using Results = std::vector<std::vector<Neighbor>>;
using tieranns::RecallEvaluator;

void check(bool condition) {
    if (!condition)
        throw std::runtime_error("unexpected recall");
}

template <class T>
void write_matrix(const std::filesystem::path& file, int rows, const std::vector<T>& values,
                  const std::vector<float>& distances = {}) {
    const std::int32_t header[] = {rows, static_cast<std::int32_t>(values.size() / rows)};
    std::ofstream stream(file, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(header), sizeof(header));
    stream.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    if (!distances.empty())
        stream.write(reinterpret_cast<const char*>(distances.data()),
                     distances.size() * sizeof(float));
    check(bool(stream));
}
template <class F>
void expect_error(F test) {
    try {
        test();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("expected invalid recall input to fail");
}

template <class T>
void integer_cases(const tieranns::DatasetConfig& data) {
    write_matrix<T>(data.base_vectors, 6, {0, 1, 1, 1, 1, 2});
    const std::vector<T> query{0};
    // Evaluate one query from a two-row file to exercise the distance offset.
    write_matrix<int>(data.ground_truth, 2, {0, 1, 2, 3, 4, 5, 5, 1, 2, 3, 4, 0},
                      {0, 1, 1, 1, 1, 4, 0, 1, 1, 1, 1, 4});
    const RecallEvaluator eval(data, query, 3);
    const auto alternate = eval.evaluate(Results{{{0, 0}, {3, 1}, {4, 1}}});
    check(alternate.recall == 1 && alternate.id_recall == 1. / 3 &&
          alternate.perfect_query_fraction == 1);
    const auto missed = eval.evaluate(Results{{{1, 1}, {2, 1}, {3, 1}}});
    check(missed.recall == 2. / 3 && missed.perfect_query_fraction == 0);
    const auto worse = eval.evaluate(Results{{{0, 0}, {3, 1}, {5, 4}}});
    check(worse.recall == 2. / 3);
    expect_error([&] { eval.evaluate(Results{{{0, 0}, {1, 1}, {1, 1}}}); });
    expect_error([&] { eval.evaluate(Results{{{0, 0}, {1, 1}, {6, 1}}}); });

    // Both a truncated distance matrix and ID-only input must admit unlisted ties.
    for (bool with_distances : {true, false}) {
        write_matrix<int>(data.ground_truth, 1, {0, 1, 2},
                          with_distances ? std::vector<float>{0, 1, 1} : std::vector<float>{});
        const RecallEvaluator partial(data, query, 3);
        check(partial.evaluate(Results{{{0, 0}, {3, 1}, {4, 1}}}).recall == 1);
        check(partial.evaluate(Results{{{1, 1}, {2, 1}, {4, 1}}}).recall == 2. / 3);
    }
    write_matrix<int>(data.ground_truth, 1, {0, 1, 2}, {0, 2, 1});
    expect_error([&] { RecallEvaluator unsorted(data, query, 2); });
    write_matrix<int>(data.ground_truth, 1, {0, 1, 1}, {0, 1, 1});
    expect_error([&] { RecallEvaluator repeated(data, query, 2); });

    // Two different vectors, 0 and 2, are equally far from 1.
    write_matrix<T>(data.base_vectors, 2, {0, 2});
    write_matrix<int>(data.ground_truth, 1, {0}, {1});
    const RecallEvaluator opposite(data, std::vector<T>{1}, 1);
    const auto tied = opposite.evaluate(Results{{{1, 1}}});
    check(tied.recall == 1 && tied.id_recall == 0);
}

void float_cases(const tieranns::DatasetConfig& data) {
    write_matrix<float>(data.base_vectors, 4, {0, 0, 0, 0.0001f});
    // Some dot-product based reference files store a small negative value for zero L2.
    write_matrix<int>(data.ground_truth, 2, {0, 1, 0, 1}, {-1e-7f, -1e-7f, 1e-7f, 1e-7f});
    const RecallEvaluator truncated(data, std::vector<float>{0, 0}, 1);
    const auto scores = truncated.evaluate(Results{{{2, 0}}, {{3, 1e-8f}}});
    check(scores.recall == .5 && scores.id_recall == 0 && scores.perfect_query_fraction == .5);
    write_matrix<int>(data.ground_truth, 1, {0, 1, 2, 3}, {0, 0, 0, 1e-8f});
    const RecallEvaluator complete(data, std::vector<float>{0}, 2);
    check(complete.evaluate(Results{{{2, 0}, {3, 1e-8f}}}).recall == .5);
    write_matrix<int>(data.ground_truth, 1, {0, 1});
    const RecallEvaluator ids_only(data, std::vector<float>{0}, 2);
    check(ids_only.evaluate(Results{{{0, 0}, {2, 0}}}).recall == 1);
}
}  // namespace

int main() {
    const auto root =
        std::filesystem::current_path() / ("recall_fixture_" + std::to_string(getpid()));
    check(std::filesystem::create_directory(root));
    struct Cleanup {
        std::filesystem::path root;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(root, error);
        }
    } cleanup{root};
    tieranns::DatasetConfig data;
    data.dimension = 1;
    const auto off = RecallEvaluator(data, std::vector<float>{0}, 1).evaluate(Results{});
    check(std::isnan(off.recall) && std::isnan(off.id_recall) &&
          std::isnan(off.perfect_query_fraction));
    data.base_vectors = root / "base.bin";
    data.ground_truth = root / "truth.bin";
    integer_cases<std::uint8_t>(data);
    integer_cases<std::int8_t>(data);
    float_cases(data);
}
