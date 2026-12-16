#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace tieranns {

enum class SsdBackend { Automatic, NativeAio, IoUring };
SsdBackend parse_ssd_backend(const std::string& name);

struct DiskReadStats {
    std::size_t requests = 0;
    std::size_t bytes = 0;
};
struct AlignedRead {
    std::uint64_t offset = 0;
    std::size_t bytes = 0;
    // Zero requires the complete range. Raw-vector EOF reads may specify less.
    std::size_t minimum_bytes = 0;
};

// One native AIO or io_uring context per query slot. Buffers and contexts have RAII
// lifetime. Each batch completes before the caller reuses its result storage.
class SsdReader {
   public:
    SsdReader(const std::filesystem::path& path, std::size_t vector_bytes, std::size_t queue_depth,
              SsdBackend backend = SsdBackend::Automatic);
    ~SsdReader();
    std::size_t read_alignment() const;
    std::size_t buffer_capacity_bytes() const;
    SsdBackend backend() const;
    const char* backend_name() const;
    bool uses_registered_buffers() const;
    std::size_t registered_buffer_bytes() const;
    AlignedRead vector_range(std::int32_t id) const;
    // Bounded append-only query prefetching. Arena addresses stay fixed until
    // finish_stream(). A small io_uring prefix may be registered; the remainder
    // of the address-space cap is touched only for queued reads.
    static constexpr std::size_t kUnavailable = std::numeric_limits<std::size_t>::max();
    void begin_stream(std::size_t maximum_bytes, std::size_t maximum_reads);
    std::size_t try_stream_read(const AlignedRead& range);
    void flush_stream();
    // Harvest only already available completions; never wait for SSD data.
    // A ready stream still needs finish_stream() before exposing its bytes.
    bool stream_ready();
    // Deliver each validated read once, including completions already polled.
    // The callback may consume its data immediately, but cannot reenter this reader.
    using StreamVisitor = std::function<void(std::size_t, const std::uint8_t*)>;
    DiskReadStats finish_stream(const StreamVisitor& on_complete = {});
    const std::uint8_t* stream_data(std::size_t token) const;
    SsdReader(const SsdReader&) = delete;
    SsdReader& operator=(const SsdReader&) = delete;
    DiskReadStats read(const std::vector<std::int32_t>& ids, std::vector<std::uint8_t>& output);
    // A worker may compute another query between submission and completion.
    // Each reader owns one in-flight batch; ranges are copied into reusable storage.
    void submit_ranges(const std::vector<AlignedRead>& ranges);
    DiskReadStats complete_ranges(
        const std::function<void(std::size_t, const std::uint8_t*, std::size_t)>& on_complete);
    // The callback's buffer is valid until the slot is reused by the next chunk.
    DiskReadStats read_ranges(
        const std::vector<AlignedRead>& ranges,
        const std::function<void(std::size_t, const std::uint8_t*, std::size_t)>& on_complete);

   private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace tieranns
