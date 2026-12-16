#include <cmath>
#include <iostream>
#include <limits>
#include <random>

#include "inc/Core/BKT/Index.h"

__attribute__((target("f16c"))) int run_test() {
    using SPTAG::COMMON::Dataset;
    using SPTAG::COMMON::HalfHeadRows;
    constexpr int n = 1001;
    Dataset<float> rows(n, 96, 1024, n);
    std::mt19937 gen(48);
    std::uniform_real_distribution<float> value(-0.4f, 0.4f);
    float query[96];
    for (auto& x : query)
        x = value(gen);
    std::vector<float> ref(n * 96);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 96; ++j)
            rows[i][j] = ref[i * 96 + j] = value(gen);
    HalfHeadRows half;
    for (float x : {65536.f, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
        rows[n - 1][95] = x;
        try {
            half.convert(rows, 2);
            throw std::runtime_error("conversion unexpectedly succeeded");
        } catch (const std::range_error&) {
            if (!rows.HasOwnedBaseOnly() || half.R())
                return 1;
        }
    }
    rows[n - 1][95] = ref.back();
    half.convert(rows, 2);
    if (half.R() != n || half.bytes() != n * 192 || rows.HasOwnedBaseOnly())
        return 2;
    double largest = 0;
    for (int i = 0; i < n; ++i) {
        half.PrefetchRow(i);
        double sum = 0;
        for (int j = 0; j < 96; ++j) {
            const auto expected = _cvtss_sh(ref[i * 96 + j], _MM_FROUND_TO_NEAREST_INT);
            if (half[i][j] != expected)
                return 3;
            const double d = double(query[j]) - _cvtsh_ss(expected);
            sum += d * d;
        }
        const auto got = HalfHeadRows::SquaredL2{}(query, half[i], 96);
        const double relative = std::abs(got - sum) / sum;
        if (!(relative < 1e-6))
            return 4;
        if (relative > largest)
            largest = relative;
    }
    std::cout << "FP16 row conversion, invalid input and release OK. Rows " << n
              << ", max relative error vs scalar L2 over half rows " << largest << '\n';
    return 0;
}
int main() {
    if (!SPTAG::COMMON::HalfHeadRows::supported())
        return 77;
    return run_test();
}
