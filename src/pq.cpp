#include "tieranns/pq.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace tieranns {
namespace {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"))) std::pair<float, float> validated_range_avx512(
    const float* table, std::size_t count) {
    auto minimum = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    auto maximum = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const auto zero = _mm512_setzero_ps();
    const auto limit = _mm512_set1_ps(std::numeric_limits<float>::max());
    __mmask16 invalid = 0;
    for (std::size_t i = 0; i < count; i += 16) {
        const auto value = _mm512_loadu_ps(table + i);
        invalid |= _mm512_cmp_ps_mask(value, zero, _CMP_NGE_UQ) |
                   _mm512_cmp_ps_mask(value, limit, _CMP_NLE_UQ);
        minimum = _mm512_min_ps(minimum, value);
        maximum = _mm512_max_ps(maximum, value);
    }
    if (invalid)
        throw std::runtime_error("ADC table contains an invalid L2 distance");
    return {_mm512_reduce_min_ps(minimum), _mm512_reduce_max_ps(maximum)};
}
__attribute__((target("avx512f,avx2,sse4.1"))) void quantize_avx512(const float* table,
                                                                    std::size_t count,
                                                                    float minimum,
                                                                    double inverse_scale,
                                                                    std::uint16_t* output) {
    const auto min_ps = _mm256_set1_ps(minimum);
    const auto inverse = _mm512_set1_pd(inverse_scale);
    const auto zero = _mm512_setzero_pd();
    const auto limit = _mm512_set1_pd(65535.0);
    for (std::size_t i = 0; i < count; i += 8) {
        // Preserve the original float subtraction and double multiplication,
        // then truncate. This keeps all quantization bins bit-exact.
        const auto delta = _mm256_sub_ps(_mm256_loadu_ps(table + i), min_ps);
        auto scaled = _mm512_mul_pd(_mm512_cvtps_pd(delta), inverse);
        scaled = _mm512_max_pd(zero, _mm512_min_pd(limit, scaled));
        const auto values = _mm512_cvttpd_epi32(scaled);
        const auto packed =
            _mm_packus_epi32(_mm256_castsi256_si128(values), _mm256_extracti128_si256(values, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + i), packed);
    }
}
#endif
std::pair<float, float> validated_range(const std::vector<float>& table) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx512f"))
        return validated_range_avx512(table.data(), table.size());
#endif
    for (float value : table)
        if (!std::isfinite(value) || value < 0)
            throw std::runtime_error("ADC table contains an invalid L2 distance");
    const auto range = std::minmax_element(table.begin(), table.end());
    return {*range.first, *range.second};
}
}  // namespace

PqDistanceTable::PqDistanceTable(const std::vector<float>& adc_table, bool quantize) {
    reset(adc_table, quantize);
}
void PqDistanceTable::reset(const std::vector<float>& adc_table, bool quantize,
                            bool retain_reference) {
    if (adc_table.empty() || adc_table.size() % 256)
        throw std::runtime_error("ADC table must have 256 entries per subvector");
    const auto [minimum, maximum] = validated_range(adc_table);
    subvector_count_ = adc_table.size() / 256;
    if (retain_reference || !quantize)
        float_table_.assign(adc_table.begin(), adc_table.end());
    else if (!float_table_.empty())
        std::vector<float>().swap(float_table_);
    if (!quantize) {
        quantized_table_.clear();
        return;
    }
    scale_ = (maximum - minimum) / 65535.0f;
    offset_ = minimum * subvector_count_;
    quantized_table_.resize(adc_table.size());
    if (scale_ == 0)
        std::fill(quantized_table_.begin(), quantized_table_.end(), 0);
    if (scale_ > 0) {
        const double inverse_scale = 65535.0 / (static_cast<double>(maximum) - minimum);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2") &&
            __builtin_cpu_supports("sse4.1")) {
            quantize_avx512(adc_table.data(), adc_table.size(), minimum, inverse_scale,
                            quantized_table_.data());
            return;
        }
#endif
        for (std::size_t i = 0; i < adc_table.size(); ++i)
            quantized_table_[i] = static_cast<std::uint16_t>(
                std::clamp((adc_table[i] - minimum) * inverse_scale, 0.0, 65535.0));
    }
}
float PqDistanceTable::reference_distance(const std::uint8_t* code) const {
    if (float_table_.size() != subvector_count_ * 256)
        throw std::logic_error("floating ADC reference was not retained");
    float sum = 0;
    for (std::size_t i = 0; i < subvector_count_; ++i)
        sum += float_table_[i * 256 + code[i]];
    return sum;
}
float PqDistanceTable::distance(const std::uint8_t* code) const {
    if (quantized_table_.empty())
        return reference_distance(code);
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < subvector_count_; ++i)
        sum += quantized_table_[i * 256 + code[i]];
    return static_cast<float>(sum) * scale_ + offset_;
}

namespace {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"))) void adc_u8x4_avx512(const std::uint8_t* query,
                                                        const std::uint8_t* codebooks,
                                                        std::size_t subvectors, float* output) {
    const auto mask = _mm512_set1_epi32(255);
    for (std::size_t sub = 0; sub < subvectors; ++sub) {
        const auto q0 = _mm512_set1_epi32(query[sub * 4]);
        const auto q1 = _mm512_set1_epi32(query[sub * 4 + 1]);
        const auto q2 = _mm512_set1_epi32(query[sub * 4 + 2]);
        const auto q3 = _mm512_set1_epi32(query[sub * 4 + 3]);
        for (std::size_t center = 0; center < 256; center += 16) {
            const auto packed = _mm512_loadu_si512(codebooks + (sub * 256 + center) * 4);
            const auto d0 = _mm512_sub_epi32(_mm512_and_si512(packed, mask), q0);
            const auto d1 =
                _mm512_sub_epi32(_mm512_and_si512(_mm512_srli_epi32(packed, 8), mask), q1);
            const auto d2 =
                _mm512_sub_epi32(_mm512_and_si512(_mm512_srli_epi32(packed, 16), mask), q2);
            const auto d3 = _mm512_sub_epi32(_mm512_srli_epi32(packed, 24), q3);
            const auto sum = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_mullo_epi32(d0, d0), _mm512_mullo_epi32(d1, d1)),
                _mm512_add_epi32(_mm512_mullo_epi32(d2, d2), _mm512_mullo_epi32(d3, d3)));
            _mm512_storeu_ps(output + sub * 256 + center, _mm512_cvtepi32_ps(sum));
        }
    }
}

// Each row supplies 16 bytes. Gather four rows directly into four 128-bit
// lanes, then transpose pairs of bytes across the 32 candidates in registers.
template <int Width>
__attribute__((target("avx512f"), always_inline)) inline __m512i load_four(
    const std::uint8_t* codes, const std::int32_t* ids) {
    const auto lane = [&](int i) {
        return _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(codes + static_cast<std::size_t>(ids[i]) * Width));
    };
    auto rows = _mm512_castsi128_si512(lane(0));
    rows = _mm512_inserti32x4(rows, lane(1), 1);
    rows = _mm512_inserti32x4(rows, lane(2), 2);
    return _mm512_inserti32x4(rows, lane(3), 3);
}

__attribute__((target("avx512f"), always_inline)) inline void transpose_lanes(__m512i a, __m512i b,
                                                                              __m512i c, __m512i d,
                                                                              __m512i* out) {
    const auto ab02 = _mm512_shuffle_i32x4(a, b, 0x88);
    const auto ab13 = _mm512_shuffle_i32x4(a, b, 0xdd);
    const auto cd02 = _mm512_shuffle_i32x4(c, d, 0x88);
    const auto cd13 = _mm512_shuffle_i32x4(c, d, 0xdd);
    out[0] = _mm512_shuffle_i32x4(ab02, cd02, 0x88);
    out[1] = _mm512_shuffle_i32x4(ab13, cd13, 0x88);
    out[2] = _mm512_shuffle_i32x4(ab02, cd02, 0xdd);
    out[3] = _mm512_shuffle_i32x4(ab13, cd13, 0xdd);
}

template <int Width>
__attribute__((target("avx512f,avx512bw,avx512dq"))) void score_avx512(
    const std::uint8_t* codes, const std::int32_t* ids, std::size_t count,
    const std::uint16_t* table, float scale, float offset, PqDistanceTable::BatchConsumer consume,
    void* context, const std::int32_t* global_ids) {
    alignas(64) std::int32_t tail[32];
    alignas(64) float batch_output[32];
    alignas(64) static constexpr std::uint16_t low_order[32] = {
        0, 8,  16, 24, 32, 40, 48, 56, 1, 9,  17, 25, 33, 41, 49, 57,
        2, 10, 18, 26, 34, 42, 50, 58, 3, 11, 19, 27, 35, 43, 51, 59};
    alignas(64) static constexpr std::uint16_t high_order[32] = {
        4, 12, 20, 28, 36, 44, 52, 60, 5, 13, 21, 29, 37, 45, 53, 61,
        6, 14, 22, 30, 38, 46, 54, 62, 7, 15, 23, 31, 39, 47, 55, 63};
    const auto low_permutation = _mm512_load_si512(low_order);
    const auto high_permutation = _mm512_load_si512(high_order);
    const auto scale_vector = _mm512_set1_ps(scale);
    const auto offset_vector = _mm512_set1_ps(offset);
    constexpr std::size_t prefetch_distance = 64;
    for (std::size_t row = 0; row < std::min(count, prefetch_distance); ++row)
        _mm_prefetch(
            reinterpret_cast<const char*>(codes + static_cast<std::size_t>(ids[row]) * Width),
            _MM_HINT_T0);
    for (std::size_t begin = 0; begin < count; begin += 32) {
        const auto lanes = std::min<std::size_t>(32, count - begin);
        for (auto row = begin + prefetch_distance;
             row < std::min(count, begin + prefetch_distance + 32); ++row)
            _mm_prefetch(
                reinterpret_cast<const char*>(codes + static_cast<std::size_t>(ids[row]) * Width),
                _MM_HINT_T0);
        const auto* batch_ids = ids + begin;
        if (lanes < 32) {
            std::copy_n(batch_ids, lanes, tail);
            std::fill(tail + lanes, tail + 32, batch_ids[0]);
            batch_ids = tail;
        }
        __m512i even = _mm512_setzero_si512(), odd = _mm512_setzero_si512();
        for (int block = 0; block < Width; block += 16) {
            // For a partial block, end the load exactly at the row boundary.
            // PQ25 reads bytes 0..15 and 9..24 and scores each column once.
            const int start = std::min(block, Width - 16);
            __m512i lo[4], hi[4], transposed[8];
            for (int group = 0; group < 4; ++group) {
                const auto a = load_four<Width>(codes + start, batch_ids + group * 8);
                const auto b = load_four<Width>(codes + start, batch_ids + group * 8 + 4);
                lo[group] = _mm512_permutex2var_epi16(a, low_permutation, b);
                hi[group] = _mm512_permutex2var_epi16(a, high_permutation, b);
            }
            transpose_lanes(lo[0], lo[1], lo[2], lo[3], transposed);
            transpose_lanes(hi[0], hi[1], hi[2], hi[3], transposed + 4);
            for (int subvector = block - start; subvector < 16; ++subvector) {
                auto indices = transposed[subvector / 2];
                if (subvector & 1)
                    indices = _mm512_srli_epi16(indices, 8);
                const auto bit6 = _mm512_test_epi16_mask(indices, _mm512_set1_epi16(64));
                const auto bit7 = _mm512_test_epi16_mask(indices, _mm512_set1_epi16(128));
                const auto* row = table + (start + subvector) * 256;
                const auto part0 = _mm512_permutex2var_epi16(_mm512_loadu_si512(row), indices,
                                                             _mm512_loadu_si512(row + 32));
                const auto part1 = _mm512_permutex2var_epi16(_mm512_loadu_si512(row + 64), indices,
                                                             _mm512_loadu_si512(row + 96));
                const auto part2 = _mm512_permutex2var_epi16(_mm512_loadu_si512(row + 128), indices,
                                                             _mm512_loadu_si512(row + 160));
                const auto part3 = _mm512_permutex2var_epi16(_mm512_loadu_si512(row + 192), indices,
                                                             _mm512_loadu_si512(row + 224));
                const auto values =
                    _mm512_mask_blend_epi16(bit7, _mm512_mask_blend_epi16(bit6, part0, part1),
                                            _mm512_mask_blend_epi16(bit6, part2, part3));
                even = _mm512_add_epi32(even, _mm512_and_si512(values, _mm512_set1_epi32(65535)));
                odd = _mm512_add_epi32(odd, _mm512_srli_epi32(values, 16));
            }
        }
        // Restore original candidate order once after all table lookups.
        const auto order =
            _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const auto lower_sum = _mm512_permutex2var_epi32(even, order, odd);
        const auto upper_sum =
            _mm512_permutex2var_epi32(even, _mm512_add_epi32(order, _mm512_set1_epi32(8)), odd);
        const auto lower = _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(lower_sum), scale_vector),
                                         offset_vector);
        const auto upper = _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(upper_sum), scale_vector),
                                         offset_vector);
        const auto lower_lanes = std::min<std::size_t>(lanes, 16);
        auto* destination = batch_output;
        _mm512_mask_storeu_ps(destination, static_cast<__mmask16>((1U << lower_lanes) - 1), lower);
        if (lanes > 16)
            _mm512_mask_storeu_ps(destination + 16,
                                  static_cast<__mmask16>((1U << (lanes - 16)) - 1), upper);
        consume(context, global_ids + begin, batch_output, lanes);
    }
}
#endif
}  // namespace

void build_adc_u8x4(const std::uint8_t* query, const std::uint8_t* codebooks,
                    std::size_t subvector_count, std::vector<float>& output) {
    output.resize(subvector_count * 256);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx512f")) {
        adc_u8x4_avx512(query, codebooks, subvector_count, output.data());
        return;
    }
#endif
    for (std::size_t sub = 0; sub < subvector_count; ++sub)
        for (std::size_t center = 0; center < 256; ++center) {
            std::uint32_t sum = 0;
            for (std::size_t coordinate = 0; coordinate < 4; ++coordinate) {
                const int delta = int(query[sub * 4 + coordinate]) -
                                  codebooks[(sub * 256 + center) * 4 + coordinate];
                sum += delta * delta;
            }
            output[sub * 256 + center] = static_cast<float>(sum);
        }
}

void PqDistanceTable::scan_candidates(const std::uint8_t* codes,
                                      const std::vector<std::int32_t>& ids, BatchConsumer consume,
                                      void* context, const std::int32_t* rows) const {
    if (!rows)
        rows = ids.data();
    if (!consume)
        throw std::invalid_argument("PQ scan needs a batch consumer");
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!quantized_table_.empty() && __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq")) {
        switch (subvector_count_) {
#define SCAN_WIDTH(width)                                                                      \
    case width:                                                                                \
        score_avx512<width>(codes, rows, ids.size(), quantized_table_.data(), scale_, offset_, \
                            consume, context, ids.data());                                     \
        return;
            SCAN_WIDTH(16)
            SCAN_WIDTH(25)
            SCAN_WIDTH(32)
            SCAN_WIDTH(48)
            SCAN_WIDTH(64)
#undef SCAN_WIDTH
            default:
                break;
        }
    }
#endif
    alignas(64) float output[32];
    for (std::size_t begin = 0; begin < ids.size(); begin += 32) {
        const auto count = std::min<std::size_t>(32, ids.size() - begin);
        for (std::size_t lane = 0; lane < count; ++lane)
            output[lane] =
                distance(codes + static_cast<std::size_t>(rows[begin + lane]) * subvector_count_);
        consume(context, ids.data() + begin, output, count);
    }
}
}  // namespace tieranns
