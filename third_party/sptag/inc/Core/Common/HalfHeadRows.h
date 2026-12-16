#pragma once

#include <immintrin.h>

#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>

#include "inc/Core/Common/Dataset.h"

namespace SPTAG::COMMON {
// Immutable routing rows for 96-dimensional float vectors. The query, distance sum,
// PQ table and raw vectors used for the final ranking remain FP32.
class HalfHeadRows {
    static constexpr int width = 96;
    struct DeleteRows {
        void operator()(std::uint16_t* p) const noexcept {
            ::operator delete (p, std::align_val_t{64});
        }
    };
    std::unique_ptr<std::uint16_t, DeleteRows> values_;
    SizeType count_ = 0;

    __attribute__((target("avx512f,avx2,f16c"))) static int encode(const float* from,
                                                                   std::uint16_t* to) {
        const auto src = _mm512_loadu_ps(from);
        const auto invalid =
            _mm512_cmp_ps_mask(_mm512_abs_ps(src), _mm512_set1_ps(65504.f), _CMP_NLE_UQ);
        const auto half = _mm512_cvtps_ph(src, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_store_si256(reinterpret_cast<__m256i*>(to), half);
        return invalid;
    }

   public:
    SizeType R() const { return count_; }
    DimensionType C() const { return width; }
    std::size_t bytes() const { return std::size_t(count_) * width * sizeof(std::uint16_t); }

    static bool supported() {
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
    }

    void convert(Dataset<float>& input, int workers) {
        if (!supported() || workers < 1 || values_ || !input.HasOwnedBaseOnly() || input.R() <= 0 ||
            input.C() != width)
            throw std::invalid_argument("Expected a dense FP32 DEEP Head matrix");
        const auto n = input.R();
        const std::size_t size = std::size_t(n) * width * sizeof(std::uint16_t);
        decltype(values_) output(
            static_cast<std::uint16_t*>(::operator new (size, std::align_val_t{64})));
        AdviseLargePages(output.get(), size);
        const auto* from = input.At(0);
        auto* to = output.get();
        int invalid = 0;
#pragma omp parallel for schedule(static) num_threads(workers) reduction(| : invalid)
        for (SizeType i = 0; i < n; ++i) {
            for (int j = 0; j < width; j += 16) {
                const std::size_t at = std::size_t(i) * width + j;
                invalid |= encode(from + at, to + at);
            }
        }
        if (invalid)
            throw std::range_error("Nonfinite or out-of-range FP16 coordinates");
        values_ = std::move(output);
        count_ = n;
        input.ReleaseOwnedBase();
    }

    const std::uint16_t* operator[](SizeType id) const {
        if (static_cast<unsigned>(id) >= static_cast<unsigned>(count_))
            throw std::out_of_range("Head ID outside FP16 matrix");
        return values_.get() + std::size_t(id) * width;
    }
    void PrefetchRow(SizeType id) const {
        const auto* p = reinterpret_cast<const char*>((*this)[id]);
        _mm_prefetch(p, _MM_HINT_T0);
        _mm_prefetch(p + 64, _MM_HINT_T0);
        _mm_prefetch(p + 128, _MM_HINT_T0);
    }
    struct SquaredL2 {
        __attribute__((target("avx512f,avx2,f16c,fma"))) static inline __m512 delta(
            const float* query, const std::uint16_t* row) {
            const auto h = _mm256_load_si256(reinterpret_cast<const __m256i*>(row));
            return _mm512_sub_ps(_mm512_loadu_ps(query), _mm512_cvtph_ps(h));
        }
        __attribute__((target("avx512f,avx2,f16c,fma"))) float operator()(const float* query,
                                                                          const std::uint16_t* row,
                                                                          DimensionType) const {
            const auto x0 = delta(query, row);
            const auto x1 = delta(query + 16, row + 16);
            const auto x2 = delta(query + 32, row + 32);
            const auto x3 = delta(query + 48, row + 48);
            const auto x4 = delta(query + 64, row + 64);
            const auto x5 = delta(query + 80, row + 80);
            const auto a = _mm512_fmadd_ps(x3, x3, _mm512_mul_ps(x0, x0));
            const auto b = _mm512_fmadd_ps(x4, x4, _mm512_mul_ps(x1, x1));
            const auto c = _mm512_fmadd_ps(x5, x5, _mm512_mul_ps(x2, x2));
            return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), c));
        }
    };
};
}  // namespace SPTAG::COMMON
