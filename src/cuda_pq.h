#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tieranns/pq.h"

namespace tieranns {

// One shared code matrix and codebook. Each worker owns an independent stream.
// Candidate IDs are global. Only physical rows cross the device boundary.
class CudaPq {
   public:
    static void check_device();
    // The caller owns the host suffix starting at resident_rows() for the lifetime of CudaPq.
    CudaPq(const std::string& type, int dimension, int width, bool quantized, const void* codebook,
           const std::uint8_t* codes, std::size_t rows, int workers,
           std::size_t device_limit = SIZE_MAX);
    ~CudaPq();
    std::size_t resident_rows() const;
    // Launch table construction before traversing the CPU navigation graph.
    void begin_query(int worker, const void* query);
    // Deliver the same ordered batches as the SIMD backend to the prefetch policy.
    void scan(int worker, const std::int32_t* rows, const std::vector<std::int32_t>& ids,
              PqDistanceTable::BatchConsumer consume, void* context);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tieranns
