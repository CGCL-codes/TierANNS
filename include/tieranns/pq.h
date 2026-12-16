#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tieranns {

// Exact integer L2 ADC for 256 uint8 centers with four dimensions each.
void build_adc_u8x4(const std::uint8_t* query, const std::uint8_t* codebooks,
                    std::size_t subvector_count, std::vector<float>& output);

// Quantize one query's ADC table to 16 bits and restore the summed minimum offset.
class PqDistanceTable {
   public:
    using BatchConsumer = void (*)(void*, const std::int32_t*, const float*, std::size_t);
    PqDistanceTable() = default;
    PqDistanceTable(const std::vector<float>& adc_table, bool quantize);
    // Serving may discard the floating reference after quantization. Public
    // callers retain it by default; float ADC always retains its input values.
    void reset(const std::vector<float>& adc_table, bool quantize, bool retain_reference = true);
    float distance(const std::uint8_t* code) const;
    float reference_distance(const std::uint8_t* code) const;
    // Emits consecutive batches of 32 scores (plus a tail) during SIMD scanning.
    // The callback may issue I/O while the rest of this scan is still pending.
    // Optional rows index the compact matrix. Consumers always see global IDs.
    void scan_candidates(const std::uint8_t* codes, const std::vector<std::int32_t>& ids,
                         BatchConsumer consume, void* context,
                         const std::int32_t* rows = nullptr) const;
    std::size_t subvector_count() const { return subvector_count_; }

   private:
    std::size_t subvector_count_ = 0;
    std::vector<float> float_table_;
    std::vector<std::uint16_t> quantized_table_;
    float scale_ = 0;
    float offset_ = 0;
};

}  // namespace tieranns
