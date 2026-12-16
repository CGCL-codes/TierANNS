#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "cuda_pq.h"

namespace tieranns {
namespace {
constexpr int kTile = 8192;
constexpr int kThreads = 256;
constexpr int kWarp = 32;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <class T, bool Host = false>
class Buffer {
   public:
    explicit Buffer(std::size_t count) {
        if (!count)
            return;
        if constexpr (Host)
            check(cudaMallocHost(&ptr_, count * sizeof(T)), "allocate pinned PQ buffer");
        else
            check(cudaMalloc(&ptr_, count * sizeof(T)), "allocate CUDA PQ buffer");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (ptr_) {
            if constexpr (Host)
                cudaFreeHost(ptr_);
            else
                cudaFree(ptr_);
        }
    }
    T* get() const { return ptr_; }

   private:
    T* ptr_ = nullptr;
};

struct Scale {
    float step, offset;
};

// The table and its quantization parameters belong to a single query.
// Distances are nonnegative. Use the CPU's float subtraction, double scale
// and truncation so the same candidates qualify for the reranking heap.
template <class T>
__global__ void build_table(const T* query, const T* book, int width, int dim, float* table,
                            std::uint16_t* packed, Scale* scale) {
    const int lane = threadIdx.x;
    float lo = CUDART_INF_F, hi = 0;
    for (int s = 0; s < width; ++s) {
        const int entry = s * 256 + lane;
        float sum = 0;
        for (int j = 0; j < dim; ++j) {
            const float delta = float(query[s * dim + j]) - float(book[entry * dim + j]);
            sum += delta * delta;
        }
        table[entry] = sum;
        lo = fminf(lo, sum);
        hi = isfinite(sum) ? fmaxf(hi, sum) : CUDART_INF_F;
    }
    __shared__ float lower[256], upper[256];
    lower[lane] = lo;
    upper[lane] = hi;
    for (int stride = 128; stride; stride /= 2) {
        __syncthreads();
        if (lane < stride) {
            lower[lane] = fminf(lower[lane], lower[lane + stride]);
            upper[lane] = fmaxf(upper[lane], upper[lane + stride]);
        }
    }
    __syncthreads();
    lo = lower[0];
    hi = upper[0];
    const float step = (hi - lo) / 65535.f;
    if (!lane)
        *scale = {isfinite(hi) ? step : -1.f, lo * width};
    if (!packed || !isfinite(hi))
        return;
    const double inv = step > 0 ? 65535.0 / (double(hi) - lo) : 0;
    for (int s = 0; s < width; ++s) {
        const int i = s * 256 + lane;
        packed[i] = static_cast<std::uint16_t>(fmin(65535.0, (table[i] - lo) * inv));
    }
}

// Nonnegative rows address the resident matrix. Negative values encode
// offsets in the small per-tile buffer for codes that did not fit on device.
__device__ const std::uint8_t* lookup_row(const std::uint8_t* codes, const int* rows, int count,
                                          int i, int width) {
    const int r = rows[i];
    if (r >= 0)
        return codes + std::size_t(r) * width;
    return reinterpret_cast<const std::uint8_t*>(rows + count) + std::size_t(~r) * width;
}

__global__ void score_packed(const std::uint8_t* codes, const int* rows, int count, int width,
                             const std::uint16_t* table, const Scale* scale, float* out) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp;
    if (i >= count)
        return;
    const int lane = threadIdx.x % kWarp;
    const auto* code = lookup_row(codes, rows, count, i, width);
    unsigned sum = 0;
    for (int j = lane; j < width; j += kWarp)
        sum += table[j * 256 + code[j]];
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane)
        out[i] = scale->step < 0 ? -1.f : float(sum) * scale->step + scale->offset;
}

__global__ void score_float(const std::uint8_t* codes, const int* rows, int count, int width,
                            const float* table, const Scale* scale, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto* code = lookup_row(codes, rows, count, i, width);
    // Keep the CPU reference's accumulation order in floating-point mode.
    float sum = 0;
    for (int j = 0; j < width; ++j)
        sum += table[j * 256 + code[j]];
    out[i] = scale->step < 0 ? -1.f : sum;
}

struct Tile {
    explicit Tile(std::size_t bytes) : host(bytes), device(bytes), scores(kTile), output(kTile) {
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "create PQ event");
    }
    ~Tile() { cudaEventDestroy(done); }
    Buffer<std::uint8_t, true> host;
    Buffer<std::uint8_t> device;
    Buffer<float> scores;
    Buffer<float, true> output;
    cudaEvent_t done{};
    std::size_t first = 0;
    int count = 0;
};

struct Worker {
    Worker(std::size_t query_bytes, int width, bool quantized, std::size_t tile_bytes)
        : host_query(query_bytes),
          query(query_bytes),
          table(width * 256),
          packed(quantized ? width * 256 : 0),
          scale(1),
          tiles{Tile(tile_bytes), Tile(tile_bytes)} {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create PQ stream");
    }
    ~Worker() {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
    Buffer<std::uint8_t, true> host_query;
    Buffer<std::uint8_t> query;
    Buffer<float> table;
    Buffer<std::uint16_t> packed;
    Buffer<Scale> scale;
    std::array<Tile, 2> tiles;
    cudaStream_t stream{};
};

template <class T>
void launch_table(Worker& w, const std::uint8_t* book, int width, int dim) {
    build_table<<<1, 256, 0, w.stream>>>(reinterpret_cast<const T*>(w.query.get()),
                                         reinterpret_cast<const T*>(book), width, dim,
                                         w.table.get(), w.packed.get(), w.scale.get());
}

using TableLauncher = void (*)(Worker&, const std::uint8_t*, int, int);
}  // namespace

struct CudaPq::Impl {
    int width, dim;
    std::size_t query_bytes, resident, row_count;
    TableLauncher launch;
    Buffer<std::uint8_t> book;
    std::unique_ptr<Buffer<std::uint8_t>> codes;
    const std::uint8_t* overflow = nullptr;
    std::vector<std::unique_ptr<Worker>> workers;

    Impl(const std::string& type, int dimension, int width, bool quantized, const void* centroids,
         const std::uint8_t* matrix, std::size_t rows, int threads, std::size_t limit)
        : width(width),
          dim(dimension / width),
          query_bytes(std::size_t(dimension) * (type == "float32" ? 4 : 1)),
          row_count(rows),
          launch(type == "uint8"  ? launch_table<std::uint8_t>
                 : type == "int8" ? launch_table<std::int8_t>
                                  : launch_table<float>),
          book(query_bytes * 256) {
        check(cudaMemcpy(book.get(), centroids, query_bytes * 256, cudaMemcpyHostToDevice),
              "upload PQ codebook");
        std::size_t free, total;
        check(cudaMemGetInfo(&free, &total), "inspect available GPU memory");
        const auto reserve =
            (std::size_t(512) << 20) +
            std::size_t(threads) *
                (2 * kTile * (sizeof(int) + sizeof(float) + width) + width * 256 * 6 + query_bytes);
        const auto available = std::min(limit, free > reserve ? free - reserve : 0);
        resident = std::min(rows, available / width);
        codes = std::make_unique<Buffer<std::uint8_t>>(resident * width);
        if (resident)
            check(cudaMemcpy(codes->get(), matrix, resident * width, cudaMemcpyHostToDevice),
                  "upload PQ matrix");
        if (resident < rows)
            overflow = matrix + resident * width;
        const auto tile_bytes = kTile * (sizeof(int) + (resident < rows ? width : 0));
        for (int i = 0; i < threads; ++i)
            workers.push_back(std::make_unique<Worker>(query_bytes, width, quantized, tile_bytes));
    }

    void submit(Worker& w, Tile& t, const int* rows, std::size_t first, int count) {
        t.first = first;
        t.count = count;
        auto* indices = reinterpret_cast<int*>(t.host.get());
        auto* extra = t.host.get() + count * sizeof(int);
        int missing = 0;
        if (!overflow) {
            std::memcpy(indices, rows, count * sizeof(int));
        } else {
            for (int i = 0; i < count; ++i) {
                // Bring both ends of a potentially unaligned host code into cache.
                constexpr int lookahead = 32;
                if (i + lookahead < count) {
                    const auto next = std::size_t(rows[i + lookahead]);
                    if (next >= resident && next < row_count) {
                        const auto* code = overflow + (next - resident) * width;
                        __builtin_prefetch(code, 0, 1);
                        __builtin_prefetch(code + width - 1, 0, 1);
                    }
                }
                const auto row = std::size_t(rows[i]);
                if (row < resident) {
                    indices[i] = rows[i];
                } else if (row < row_count) {
                    indices[i] = ~missing;
                    std::memcpy(extra + std::size_t(missing++) * width,
                                overflow + (row - resident) * width, width);
                } else {
                    throw std::out_of_range("invalid physical PQ row");
                }
            }
        }
        check(cudaMemcpyAsync(t.device.get(), t.host.get(),
                              count * sizeof(int) + std::size_t(missing) * width,
                              cudaMemcpyHostToDevice, w.stream),
              "upload PQ rows");
        const auto* input = reinterpret_cast<const int*>(t.device.get());
        if (w.packed.get()) {
            const int blocks = (count * kWarp + kThreads - 1) / kThreads;
            score_packed<<<blocks, kThreads, 0, w.stream>>>(
                codes->get(), input, count, width, w.packed.get(), w.scale.get(), t.scores.get());
        } else {
            score_float<<<(count + kThreads - 1) / kThreads, kThreads, 0, w.stream>>>(
                codes->get(), input, count, width, w.table.get(), w.scale.get(), t.scores.get());
        }
        check(cudaGetLastError(), "launch CUDA PQ scan");
        check(cudaMemcpyAsync(t.output.get(), t.scores.get(), count * sizeof(float),
                              cudaMemcpyDeviceToHost, w.stream),
              "download PQ scores");
        check(cudaEventRecord(t.done, w.stream), "record PQ completion");
    }
};

void CudaPq::check_device() {
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "detect CUDA devices");
    if (!devices)
        throw std::runtime_error("--gpu requires a visible CUDA device");
}

CudaPq::CudaPq(const std::string& type, int dimension, int width, bool quantized, const void* book,
               const std::uint8_t* codes, std::size_t rows, int workers, std::size_t limit) {
    if ((type != "uint8" && type != "int8" && type != "float32") || width <= 0 || width > 65535 ||
        dimension <= 0 || dimension % width || !book || (rows && !codes) || workers < 1)
        throw std::invalid_argument("invalid CUDA PQ matrix");
    impl_ = std::make_unique<Impl>(type, dimension, width, quantized, book, codes, rows, workers,
                                   limit);
}

CudaPq::~CudaPq() = default;
std::size_t CudaPq::resident_rows() const {
    return impl_->resident;
}

void CudaPq::begin_query(int worker, const void* query) {
    auto& w = *impl_->workers.at(worker);
    std::memcpy(w.host_query.get(), query, impl_->query_bytes);
    check(cudaMemcpyAsync(w.query.get(), w.host_query.get(), impl_->query_bytes,
                          cudaMemcpyHostToDevice, w.stream),
          "upload PQ query");
    impl_->launch(w, impl_->book.get(), impl_->width, impl_->dim);
    check(cudaGetLastError(), "launch CUDA distance table");
}

void CudaPq::scan(int worker, const std::int32_t* rows, const std::vector<std::int32_t>& ids,
                  PqDistanceTable::BatchConsumer consume, void* context) {
    auto& w = *impl_->workers.at(worker);
    if (ids.empty()) {
        check(cudaStreamSynchronize(w.stream), "finish empty query");
        return;
    }
    auto deliver = [&](Tile& t) {
        check(cudaEventSynchronize(t.done), "complete CUDA PQ scan");
        if (t.output.get()[0] < 0)
            throw std::runtime_error("ADC table contains an invalid L2 distance");
        for (int i = 0; i < t.count; i += 32)
            consume(context, ids.data() + t.first + i, t.output.get() + i,
                    std::min(32, t.count - i));
    };
    // Pipeline the next tile with the CPU heap, prefetch and SSD work on the previous tile.
    std::size_t queued = 0, retired = 0;
    for (std::size_t first = 0; first < ids.size(); first += kTile) {
        if (queued - retired == w.tiles.size())
            deliver(w.tiles[retired++ % w.tiles.size()]);
        const auto n = std::min<std::size_t>(kTile, ids.size() - first);
        impl_->submit(w, w.tiles[queued++ % w.tiles.size()], rows + first, first, int(n));
    }
    while (retired != queued)
        deliver(w.tiles[retired++ % w.tiles.size()]);
}
}  // namespace tieranns
