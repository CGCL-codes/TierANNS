#include "tieranns/ssd_reader.h"

#include <fcntl.h>
#include <linux/aio_abi.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#ifdef TIERANNS_HAVE_IO_URING
#include <liburing.h>
#endif

namespace tieranns {
namespace {
std::runtime_error io_error(const char* operation) {
    return std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}
struct FreeBuffer {
    void operator()(void* pointer) const { std::free(pointer); }
};
}  // namespace
SsdBackend parse_ssd_backend(const std::string& name) {
    if (name == "auto")
        return SsdBackend::Automatic;
    if (name == "native_aio")
        return SsdBackend::NativeAio;
    if (name == "io_uring")
        return SsdBackend::IoUring;
    throw std::runtime_error("unknown SSD I/O backend: " + name);
}
struct SsdReader::State {
    int file = -1;
    aio_context_t context = 0;
    std::size_t vector_bytes, page_size, queue_depth;
    std::size_t read_alignment = 4096, memory_alignment = 4096;
    std::unique_ptr<void, FreeBuffer> buffer;
    std::size_t buffer_bytes = 0;
    std::vector<struct iocb> requests;
    std::vector<struct iocb*> request_pointers;
    std::vector<struct io_event> events;
    std::vector<AlignedRead> raw_ranges;
    std::vector<AlignedRead> active_ranges;
    DiskReadStats stats;
    std::size_t begin = 0, count = 0, submitted = 0, completed = 0;
    bool active = false;
    bool streaming = false, stream_finished = false;
    std::size_t stream_limit_bytes = 0, stream_limit_reads = 0, stream_used_bytes = 0,
                stream_prepared = 0;
    std::vector<std::uint8_t> stream_done;
    SsdBackend backend = SsdBackend::NativeAio;
#ifdef TIERANNS_HAVE_IO_URING
    io_uring ring{};
    bool ring_ready = false, files_registered = false, buffers_registered = false,
         uring_queued = false;
    std::size_t registered_bytes = 0;
    bool stream_registration_attempted = false;
    bool fixed_range(std::uint64_t address, std::size_t bytes) const {
        const auto start = reinterpret_cast<std::uint64_t>(buffer.get());
        return buffers_registered && address >= start && address - start <= registered_bytes &&
               bytes <= registered_bytes - (address - start);
    }
#endif
    bool available() const {
#ifdef TIERANNS_HAVE_IO_URING
        if (ring_ready)
            return true;
#endif
        return context != 0;
    }
    void prepare_chunk() {
        count = std::min(queue_depth, active_ranges.size() - begin);
        submitted = completed = 0;
#ifdef TIERANNS_HAVE_IO_URING
        uring_queued = false;
#endif
        std::size_t needed = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& range = active_ranges[begin + i];
            if (!range.bytes || range.offset % read_alignment || range.bytes % read_alignment ||
                range.minimum_bytes > range.bytes)
                throw std::runtime_error("invalid aligned SSD read range");
            if (range.bytes > std::numeric_limits<std::size_t>::max() - memory_alignment ||
                needed > std::numeric_limits<std::size_t>::max() - range.bytes - memory_alignment)
                throw std::length_error("SSD read batch is too large");
            needed += (range.bytes + memory_alignment - 1) / memory_alignment * memory_alignment;
        }
        if (needed > buffer_bytes) {
            if (needed > std::numeric_limits<std::size_t>::max() - page_size)
                throw std::length_error("SSD buffer is too large");
            const auto capacity = (needed + page_size - 1) / page_size * page_size;
            void* allocation = nullptr;
            const int error = posix_memalign(&allocation, memory_alignment, capacity);
            if (error)
                throw std::runtime_error("posix_memalign: " + std::string(std::strerror(error)));
            std::unique_ptr<void, FreeBuffer> next(allocation);
#ifdef TIERANNS_HAVE_IO_URING
            if (buffers_registered) {
                const int result = io_uring_unregister_buffers(&ring);
                if (result < 0)
                    throw std::runtime_error("cannot unregister idle SSD buffer: " +
                                             std::string(std::strerror(-result)));
                buffers_registered = false;
                registered_bytes = 0;
            }
#endif
            buffer = std::move(next);
            buffer_bytes = capacity;
#ifdef TIERANNS_HAVE_IO_URING
            if (ring_ready) {
                const iovec area{buffer.get(), buffer_bytes};
                buffers_registered = io_uring_register_buffers(&ring, &area, 1) == 0;
                registered_bytes = buffers_registered ? buffer_bytes : 0;
                stream_registration_attempted = false;
            }
#endif
        }
        std::size_t buffer_offset = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& range = active_ranges[begin + i];
            requests[i].aio_buf = reinterpret_cast<std::uint64_t>(buffer.get()) + buffer_offset;
            requests[i].aio_nbytes = range.bytes;
            requests[i].aio_offset = range.offset;
            stats.bytes += range.bytes;
            buffer_offset +=
                (range.bytes + memory_alignment - 1) / memory_alignment * memory_alignment;
        }
    }
    void submit_pending() {
#ifdef TIERANNS_HAVE_IO_URING
        if (ring_ready) {
            if (!uring_queued) {
                for (std::size_t i = 0; i < count; ++i) {
                    auto* sqe = io_uring_get_sqe(&ring);
                    if (!sqe)
                        throw std::runtime_error("SSD submission ring is full");
                    const auto& range = active_ranges[begin + i];
                    if (range.bytes > std::numeric_limits<unsigned>::max())
                        throw std::length_error("SSD range exceeds io_uring request length");
                    const auto descriptor = files_registered ? 0 : file;
                    auto* address = reinterpret_cast<void*>(requests[i].aio_buf);
                    if (fixed_range(requests[i].aio_buf, range.bytes))
                        io_uring_prep_read_fixed(sqe, descriptor, address,
                                                 static_cast<unsigned>(range.bytes), range.offset,
                                                 0);
                    else
                        io_uring_prep_read(sqe, descriptor, address,
                                           static_cast<unsigned>(range.bytes), range.offset);
                    if (files_registered)
                        sqe->flags |= IOSQE_FIXED_FILE;
                    sqe->user_data = i;
                }
                uring_queued = true;
            }
            while (submitted < count) {
                const auto result = io_uring_submit(&ring);
                if (result > 0)
                    submitted += result;
                else if (result == -EINTR)
                    continue;
                else if (result < 0 && result != -EAGAIN)
                    throw std::runtime_error("io_uring_submit: " +
                                             std::string(std::strerror(-result)));
                else if (submitted == completed)
                    throw std::runtime_error("io_uring_submit made no progress");
                else
                    break;
            }
            return;
        }
#endif
        while (submitted < count) {
            const long result = syscall(__NR_io_submit, context, count - submitted,
                                        request_pointers.data() + submitted);
            if (result > 0)
                submitted += result;
            else if (result < 0 && errno == EINTR)
                continue;
            else if (result < 0 && errno != EAGAIN)
                throw io_error("io_submit");
            else if (submitted == completed)
                throw std::runtime_error("io_submit made no progress");
            else
                break;
        }
    }
    void fail() {
        if (context)
            syscall(__NR_io_destroy, context);
        context = 0;
#ifdef TIERANNS_HAVE_IO_URING
        if (ring_ready) {
            // Drain every submitted request before the arena can be freed,
            // including after a decoder exception. Unsubmitted SQEs are discarded.
            while (completed < submitted) {
                io_uring_cqe* cqe = nullptr;
                const auto result = io_uring_wait_cqe(&ring, &cqe);
                if (result == -EINTR)
                    continue;
                if (result < 0)
                    break;
                ++completed;
                io_uring_cqe_seen(&ring, cqe);
            }
            io_uring_queue_exit(&ring);
            ring_ready = buffers_registered = files_registered = false;
        }
#endif
        active = false;
        streaming = stream_finished = false;
    }
    bool harvest_stream(bool wait, const StreamVisitor* visitor = nullptr) {
        if (completed == submitted)
            return false;
        const auto accept = [&](std::size_t index, std::int64_t bytes) {
            ++completed;
            if (index >= count || stream_done[index])
                throw std::runtime_error("invalid streamed SSD completion");
            stream_done[index] = 1;
            const auto& range = active_ranges[index];
            const auto required = range.minimum_bytes ? range.minimum_bytes : range.bytes;
            if (bytes < 0 || static_cast<std::uint64_t>(bytes) < required)
                throw std::runtime_error("streamed SSD read failed or was short");
            if (visitor)
                (*visitor)(index, reinterpret_cast<const std::uint8_t*>(requests[index].aio_buf));
        };
#ifdef TIERANNS_HAVE_IO_URING
        if (ring_ready) {
            io_uring_cqe* cqe = nullptr;
            int result;
            do {
                result = wait ? io_uring_wait_cqe(&ring, &cqe) : io_uring_peek_cqe(&ring, &cqe);
            } while (result == -EINTR);
            if (result == -EAGAIN && !wait)
                return false;
            if (result < 0)
                throw std::runtime_error("streamed SSD completion: " +
                                         std::string(std::strerror(-result)));
            const auto index = static_cast<std::size_t>(cqe->user_data);
            const auto bytes = cqe->res;
            io_uring_cqe_seen(&ring, cqe);
            accept(index, bytes);
            return true;
        }
#endif
        long received;
        do {
            received = syscall(__NR_io_getevents, context, wait ? 1 : 0, submitted - completed,
                               events.data(), nullptr);
        } while (received < 0 && errno == EINTR);
        if (received < 0)
            throw io_error("streamed io_getevents");
        for (long i = 0; i < received; ++i)
            accept(static_cast<std::size_t>(events[i].data),
                   events[i].res2 ? -1 : static_cast<std::int64_t>(events[i].res));
        return received != 0;
    }
    void flush_stream_pending() {
#ifdef TIERANNS_HAVE_IO_URING
        if (ring_ready) {
            for (; stream_prepared < count; ++stream_prepared) {
                auto* sqe = io_uring_get_sqe(&ring);
                if (!sqe)
                    throw std::runtime_error("streamed SSD submission ring is full");
                const auto& request = requests[stream_prepared];
                if (fixed_range(request.aio_buf, request.aio_nbytes))
                    io_uring_prep_read_fixed(
                        sqe, files_registered ? 0 : file, reinterpret_cast<void*>(request.aio_buf),
                        static_cast<unsigned>(request.aio_nbytes), request.aio_offset, 0);
                else
                    io_uring_prep_read(
                        sqe, files_registered ? 0 : file, reinterpret_cast<void*>(request.aio_buf),
                        static_cast<unsigned>(request.aio_nbytes), request.aio_offset);
                if (files_registered)
                    sqe->flags |= IOSQE_FIXED_FILE;
                sqe->user_data = stream_prepared;
            }
            while (submitted < count) {
                const auto result = io_uring_submit(&ring);
                if (result > 0)
                    submitted += result;
                else if (result == -EINTR)
                    continue;
                else if (result == -EAGAIN && submitted > completed)
                    break;
                else
                    throw std::runtime_error("streamed io_uring_submit made no progress");
            }
            return;
        }
#endif
        while (submitted < count) {
            const auto result = syscall(__NR_io_submit, context, count - submitted,
                                        request_pointers.data() + submitted);
            if (result > 0)
                submitted += result;
            else if (result < 0 && errno == EINTR)
                continue;
            else if (result < 0 && errno == EAGAIN && submitted > completed)
                break;
            else
                throw io_error("streamed io_submit");
        }
    }
    State(std::size_t bytes, std::size_t depth)
        : vector_bytes(bytes),
          page_size(sysconf(_SC_PAGESIZE)),
          queue_depth(depth),
          requests(depth),
          request_pointers(depth),
          events(depth) {
    }
    ~State() {
        fail();
        if (file >= 0)
            close(file);
    }
};

SsdReader::SsdReader(const std::filesystem::path& path, std::size_t vector_bytes,
                     std::size_t queue_depth, SsdBackend backend)
    : state_(std::make_unique<State>(vector_bytes, queue_depth)) {
    auto& s = *state_;
    if (!vector_bytes || !queue_depth)
        throw std::runtime_error("invalid SSD reader dimensions");
    s.file = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (s.file < 0)
        throw io_error("open O_DIRECT vectors");
#ifdef TIERANNS_HAVE_IO_URING
    if (backend != SsdBackend::NativeAio) {
        const int result = io_uring_queue_init(static_cast<unsigned>(queue_depth), &s.ring, 0);
        if (result == 0) {
            s.ring_ready = true;
            s.backend = SsdBackend::IoUring;
            s.files_registered = io_uring_register_files(&s.ring, &s.file, 1) == 0;
        } else if (backend == SsdBackend::IoUring)
            throw std::runtime_error("io_uring setup: " + std::string(std::strerror(-result)));
    }
#else
    if (backend == SsdBackend::IoUring)
        throw std::runtime_error("TierANNS was built without liburing");
#endif
    if (s.backend == SsdBackend::NativeAio && syscall(__NR_io_setup, queue_depth, &s.context) < 0)
        throw io_error("io_setup");
    for (std::size_t i = 0; i < queue_depth; ++i) {
        auto& request = s.requests[i];
        request.aio_data = i;
        request.aio_lio_opcode = IOCB_CMD_PREAD;
        request.aio_fildes = s.file;
        s.request_pointers[i] = &request;
    }
    // File-system block size is not the direct-I/O transfer alignment. Probe
    // length, offset and buffer address separately, outside timing.
    // Unsupported files retain the page-aligned path. This also works on older
    // libc/kernel headers without STATX_DIOALIGN.
    s.read_alignment = s.page_size;
    s.memory_alignment = s.page_size;
    struct stat status {};
    if (fstat(s.file, &status) == 0 && status.st_size >= 1024) {
        void* allocation = nullptr;
        const auto error =
            posix_memalign(&allocation, s.page_size, std::max<std::size_t>(1024, s.page_size));
        if (error)
            throw std::runtime_error("cannot allocate direct-I/O probe");
        const std::unique_ptr<void, FreeBuffer> probe_buffer(allocation);
        const auto probe = [&](void* address, off_t offset) {
            ssize_t result;
            do {
                result = pread(s.file, address, 512, offset);
            } while (result < 0 && errno == EINTR);
            if (result < 0 && errno != EINVAL && errno != EOPNOTSUPP)
                throw io_error("probe direct-I/O alignment");
            return result == 512;
        };
        if (probe(allocation, 0) && probe(allocation, 512)) {
            s.read_alignment = 512;
            if (probe(static_cast<std::uint8_t*>(allocation) + 512, 0))
                s.memory_alignment = 512;
        }
    }
}
SsdReader::~SsdReader() = default;
std::size_t SsdReader::read_alignment() const {
    return state_->read_alignment;
}
std::size_t SsdReader::buffer_capacity_bytes() const {
    return state_->buffer_bytes;
}
SsdBackend SsdReader::backend() const {
    return state_->backend;
}
const char* SsdReader::backend_name() const {
    return state_->backend == SsdBackend::IoUring ? "io_uring" : "native_aio";
}
bool SsdReader::uses_registered_buffers() const {
#ifdef TIERANNS_HAVE_IO_URING
    return state_->buffers_registered;
#else
    return false;
#endif
}
std::size_t SsdReader::registered_buffer_bytes() const {
#ifdef TIERANNS_HAVE_IO_URING
    return state_->buffers_registered ? state_->registered_bytes : 0;
#else
    return 0;
#endif
}

AlignedRead SsdReader::vector_range(std::int32_t id) const {
    const auto& s = *state_;
    if (id < 0)
        throw std::runtime_error("negative SSD vector ID");
    const std::uint64_t offset = 8 + static_cast<std::uint64_t>(id) * s.vector_bytes;
    const auto aligned = offset / s.read_alignment * s.read_alignment;
    const auto minimum = offset - aligned + s.vector_bytes;
    return {aligned, (minimum + s.read_alignment - 1) / s.read_alignment * s.read_alignment,
            minimum};
}

void SsdReader::begin_stream(std::size_t maximum_bytes, std::size_t maximum_reads) {
    auto& s = *state_;
    if (!s.available() || s.active || !maximum_reads || maximum_bytes < s.memory_alignment)
        throw std::runtime_error("invalid streamed SSD reader state or limits");
    if (maximum_bytes > s.buffer_bytes) {
        void* allocation = nullptr;
        const int error = posix_memalign(&allocation, s.memory_alignment, maximum_bytes);
        if (error)
            throw std::runtime_error("cannot allocate streamed SSD arena");
        std::unique_ptr<void, FreeBuffer> next(allocation);
#ifdef TIERANNS_HAVE_IO_URING
        if (s.buffers_registered) {
            const auto result = io_uring_unregister_buffers(&s.ring);
            if (result < 0)
                throw std::runtime_error("cannot unregister idle stream arena");
            s.buffers_registered = false;
            s.registered_bytes = 0;
        }
        s.stream_registration_attempted = false;
#endif
        s.buffer = std::move(next);
        s.buffer_bytes = maximum_bytes;
    }
#ifdef TIERANNS_HAVE_IO_URING
    // Register only a small reusable prefix, never the whole 2 MiB cap.
    // Later addresses transparently use ordinary direct reads.
    const auto prefix = std::min<std::size_t>(maximum_bytes, 128U << 10);
    if (s.buffers_registered && s.registered_bytes > prefix) {
        const auto result = io_uring_unregister_buffers(&s.ring);
        if (result < 0)
            throw std::runtime_error("cannot shrink idle stream registration");
        s.buffers_registered = false;
        s.registered_bytes = 0;
        s.stream_registration_attempted = false;
    }
    if (s.ring_ready && !s.buffers_registered && !s.stream_registration_attempted) {
        s.stream_registration_attempted = true;
        for (auto bytes = prefix; bytes >= 4096; bytes /= 2) {
            const iovec area{s.buffer.get(), bytes};
            if (io_uring_register_buffers(&s.ring, &area, 1) == 0) {
                s.buffers_registered = true;
                s.registered_bytes = bytes;
                break;
            }
        }
    }
#endif
    s.requests.resize(std::max(s.queue_depth, maximum_reads));
    s.request_pointers.resize(s.requests.size());
    for (std::size_t i = 0; i < s.requests.size(); ++i)
        s.request_pointers[i] = &s.requests[i];
    s.active_ranges.clear();
    s.active_ranges.reserve(maximum_reads);
    s.stream_done.clear();
    s.stream_done.reserve(maximum_reads);
    s.count = s.submitted = s.completed = s.stream_prepared = s.stream_used_bytes = 0;
    s.stats = {};
    s.stream_limit_bytes = maximum_bytes;
    s.stream_limit_reads = maximum_reads;
    s.streaming = s.active = true;
    s.stream_finished = false;
}

std::size_t SsdReader::try_stream_read(const AlignedRead& range) {
    auto& s = *state_;
    if (!s.active || !s.streaming)
        throw std::runtime_error("SSD stream is not active");
    try {
        if (!range.bytes || range.offset % s.read_alignment || range.bytes % s.read_alignment ||
            range.minimum_bytes > range.bytes || range.bytes > std::numeric_limits<unsigned>::max())
            throw std::runtime_error("invalid streamed SSD range");
        const auto padded =
            (range.bytes + s.memory_alignment - 1) / s.memory_alignment * s.memory_alignment;
        if (s.count == s.stream_limit_reads || padded > s.stream_limit_bytes - s.stream_used_bytes)
            return kUnavailable;
        while (s.count - s.completed >= s.queue_depth && s.harvest_stream(false)) {
        }
        if (s.count - s.completed >= s.queue_depth)
            return kUnavailable;
        const auto token = s.count++;
        auto& request = s.requests[token];
        request = {};
        request.aio_data = token;
        request.aio_lio_opcode = IOCB_CMD_PREAD;
        request.aio_fildes = s.file;
        request.aio_buf = reinterpret_cast<std::uint64_t>(s.buffer.get()) + s.stream_used_bytes;
        request.aio_nbytes = range.bytes;
        request.aio_offset = range.offset;
        s.active_ranges.push_back(range);
        s.stream_done.push_back(0);
        s.stream_used_bytes += padded;
        s.stats.bytes += range.bytes;
        return token;
    } catch (...) {
        s.fail();
        throw;
    }
}

void SsdReader::flush_stream() {
    auto& s = *state_;
    if (!s.active || !s.streaming)
        throw std::runtime_error("SSD stream is not active");
    try {
        s.flush_stream_pending();
    } catch (...) {
        s.fail();
        throw;
    }
}

bool SsdReader::stream_ready() {
    auto& s = *state_;
    if (!s.active)
        return true;
    if (!s.streaming)
        throw std::runtime_error("SSD reader has an ordinary batch, not a stream");
    try {
        if (s.submitted < s.count)
            s.flush_stream_pending();
        while (s.harvest_stream(false)) {
        }
        return s.completed == s.count;
    } catch (...) {
        s.fail();
        throw;
    }
}

DiskReadStats SsdReader::finish_stream(const StreamVisitor& on_complete) {
    auto& s = *state_;
    if (!s.active || !s.streaming)
        throw std::runtime_error("SSD stream is not active");
    try {
        // Queue pressure and cooperative polling can retire reads before the
        // final candidate set is known. Their arena offsets stay valid.
        if (on_complete && s.completed) {
            for (std::size_t i = 0; i < s.count; ++i)
                if (s.stream_done[i])
                    on_complete(i, reinterpret_cast<const std::uint8_t*>(s.requests[i].aio_buf));
        }
        while (s.completed < s.count) {
            if (s.submitted < s.count)
                s.flush_stream_pending();
            s.harvest_stream(true, on_complete ? &on_complete : nullptr);
        }
    } catch (...) {
        s.fail();
        throw;
    }
    s.stats.requests = s.count;
    s.active = s.streaming = false;
    s.stream_finished = true;
    return s.stats;
}

const std::uint8_t* SsdReader::stream_data(std::size_t token) const {
    const auto& s = *state_;
    if (!s.stream_finished || token >= s.count || !s.stream_done[token])
        throw std::runtime_error("streamed SSD data is not complete");
    return reinterpret_cast<const std::uint8_t*>(s.requests[token].aio_buf);
}

DiskReadStats SsdReader::read(const std::vector<std::int32_t>& ids,
                              std::vector<std::uint8_t>& output) {
    auto& s = *state_;
    output.resize(ids.size() * s.vector_bytes);
    s.raw_ranges.resize(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        s.raw_ranges[i] = vector_range(ids[i]);
    }
    return read_ranges(
        s.raw_ranges, [&s, &output](std::size_t index, const std::uint8_t* data, std::size_t) {
            const auto offset = s.raw_ranges[index].minimum_bytes - s.vector_bytes;
            std::memcpy(output.data() + index * s.vector_bytes, data + offset, s.vector_bytes);
        });
}

DiskReadStats SsdReader::read_ranges(
    const std::vector<AlignedRead>& ranges,
    const std::function<void(std::size_t, const std::uint8_t*, std::size_t)>& on_complete) {
    submit_ranges(ranges);
    return complete_ranges(on_complete);
}

void SsdReader::submit_ranges(const std::vector<AlignedRead>& ranges) {
    auto& s = *state_;
    if (!s.available())
        throw std::runtime_error("SSD reader context is unavailable after I/O failure");
    if (s.active)
        throw std::runtime_error("SSD reader already has an in-flight batch");
    s.stream_finished = false;
    s.active_ranges.assign(ranges.begin(), ranges.end());
    s.begin = 0;
    s.stats = {};
    s.active = true;
    try {
        s.prepare_chunk();
        s.submit_pending();
    } catch (...) {
        s.fail();
        throw;
    }
}

DiskReadStats SsdReader::complete_ranges(
    const std::function<void(std::size_t, const std::uint8_t*, std::size_t)>& on_complete) {
    auto& s = *state_;
    if (!s.active)
        throw std::runtime_error("SSD reader has no in-flight batch");
    if (s.streaming)
        throw std::runtime_error("use finish_stream for a streamed SSD batch");
    try {
        while (s.begin < s.active_ranges.size()) {
            while (s.completed < s.count) {
                s.submit_pending();
#ifdef TIERANNS_HAVE_IO_URING
                if (s.ring_ready) {
                    io_uring_cqe* cqe = nullptr;
                    const int result = io_uring_wait_cqe(&s.ring, &cqe);
                    if (result == -EINTR)
                        continue;
                    if (result < 0)
                        throw std::runtime_error("io_uring_wait_cqe: " +
                                                 std::string(std::strerror(-result)));
                    const auto index = static_cast<std::size_t>(cqe->user_data);
                    const auto bytes = cqe->res;
                    io_uring_cqe_seen(&s.ring, cqe);
                    ++s.completed;
                    if (index >= s.count)
                        throw std::runtime_error("invalid SSD completion index");
                    const auto& range = s.active_ranges[s.begin + index];
                    const auto required = range.minimum_bytes ? range.minimum_bytes : range.bytes;
                    if (bytes < 0 || static_cast<std::uint64_t>(bytes) < required)
                        throw std::runtime_error(
                            "SSD read failed or did not contain the full vector");
                    on_complete(s.begin + index,
                                reinterpret_cast<const std::uint8_t*>(s.requests[index].aio_buf),
                                bytes);
                    continue;
                }
#endif
                const auto pending = s.submitted - s.completed;
                const long received = syscall(__NR_io_getevents, s.context, pending, pending,
                                              s.events.data(), nullptr);
                if (received < 0) {
                    if (errno == EINTR)
                        continue;
                    throw io_error("io_getevents");
                }
                for (long i = 0; i < received; ++i) {
                    const auto& event = s.events[i];
                    const auto index = static_cast<std::size_t>(event.data);
                    if (index >= s.count)
                        throw std::runtime_error("invalid SSD completion index");
                    const auto& range = s.active_ranges[s.begin + index];
                    const auto required = range.minimum_bytes ? range.minimum_bytes : range.bytes;
                    if (event.res < 0 || event.res2 != 0 ||
                        static_cast<std::uint64_t>(event.res) < required)
                        throw std::runtime_error(
                            "SSD read failed or did not contain the full vector");
                    on_complete(s.begin + index,
                                reinterpret_cast<const std::uint8_t*>(s.requests[index].aio_buf),
                                event.res);
                }
                s.completed += received;
            }
            s.stats.requests += s.completed;
            s.begin += s.count;
            if (s.begin < s.active_ranges.size()) {
                s.prepare_chunk();
                s.submit_pending();
            }
        }
    } catch (...) {
        s.fail();
        throw;
    }
    s.active = false;
    return s.stats;
}
}  // namespace tieranns
