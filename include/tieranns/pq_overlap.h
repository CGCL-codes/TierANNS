#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tieranns {

// Complete 32-vector batches without an eligible update mark stability.
// Once stable, later updates cause reads rather than restarting the delay.
class HeapStabilityWindow {
   public:
    void reset() { *this = {}; }
    bool observe(std::size_t updates, std::size_t batch_size) {
        ++batches_;
        if (stable_ || batch_size != 32)
            return false;
        quiet_batches_ = updates ? 0 : quiet_batches_ + 1;
        if (quiet_batches_ == 4) {
            stable_ = true;
            transition_batch_ = batches_;
            return true;
        }
        return false;
    }
    bool stable() const { return stable_; }
    std::size_t batches() const { return batches_; }
    std::size_t transition_batch() const { return transition_batch_; }

   private:
    std::size_t batches_ = 0, transition_batch_ = 0;
    std::uint8_t quiet_batches_ = 0;
    bool stable_ = false;
};

// Total scored candidates are known before scanning. Cache the reciprocal so
// each batch only needs multiplications to apply base + floor((final-base)*p^2).
class ProgressPrefetchBudget {
   public:
    ProgressPrefetchBudget(std::size_t final, std::size_t total)
        : base_(final / 2),
          final_(final),
          total_(total),
          inverse_total_(total ? 1.0 / static_cast<double>(total) : 0) {}
    std::size_t limit(std::size_t processed) const {
        if (!total_)
            return base_;
        if (processed >= total_)
            return final_;
        const auto progress = static_cast<double>(processed) * inverse_total_;
        return base_ + std::min(final_ - base_,
                                static_cast<std::size_t>((final_ - base_) * progress * progress));
    }
    double progress(std::size_t processed) const {
        return std::min(1.0, static_cast<double>(processed) * inverse_total_);
    }

   private:
    std::size_t base_, final_, total_;
    double inverse_total_;
};

template <class Value>
bool bounded_heap_insert(std::vector<Value>& heap, std::size_t limit, Value value) {
    if (heap.size() < limit) {
        heap.push_back(value);
        std::push_heap(heap.begin(), heap.end());
        return true;
    }
    if (heap.empty() || !(value < heap.front()))
        return false;
    std::size_t parent = 0;
    for (std::size_t child = 1; child < heap.size(); child = parent * 2 + 1) {
        if (child + 1 < heap.size() && heap[child] < heap[child + 1])
            ++child;
        if (!(value < heap[child]))
            break;
        heap[parent] = heap[child];
        parent = child;
    }
    heap[parent] = value;
    return true;
}

// Estimate a rank threshold from a small distance histogram. The heap is
// never copied, reordered, or supplemented by a second candidate heap.
// Interpolation within one bin deliberately permits approximate eligibility.
template <class Value>
float approximate_heap_threshold(const std::vector<Value>& heap, std::size_t budget) {
    if (heap.empty())
        throw std::invalid_argument("empty candidate heap");
    const float maximum = heap.front().distance;
    float minimum = maximum;
    for (const auto& candidate : heap)
        minimum = std::min(minimum, candidate.distance);
    if (!(maximum > minimum))
        return minimum;
    constexpr std::size_t kBins = 128;
    std::array<std::uint32_t, kBins> histogram{};
    const float width = (maximum - minimum) / kBins;
    const float scale = kBins / (maximum - minimum);
    for (const auto& candidate : heap) {
        const auto bin =
            std::min(kBins - 1, static_cast<std::size_t>((candidate.distance - minimum) * scale));
        ++histogram[bin];
    }
    const auto rank = std::min(heap.size(), std::max<std::size_t>(1, budget));
    std::size_t before = 0;
    for (std::size_t bin = 0; bin < kBins; ++bin) {
        if (before + histogram[bin] >= rank) {
            const float fraction = static_cast<float>(rank - before) / histogram[bin];
            return minimum + width * (static_cast<float>(bin) + fraction);
        }
        before += histogram[bin];
    }
    return maximum;
}

}  // namespace tieranns
