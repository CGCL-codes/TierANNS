#include "tieranns/head_ids.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace tieranns {
HeadIdMap::HeadIdMap(std::vector<std::int32_t> ids) : count_(ids.size()) {
    if (ids.empty())
        return;
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        std::any_of(ids.begin(), ids.end(), [](auto id) { return id < 0; }))
        throw std::runtime_error("invalid Head ID map");
    if (!std::is_sorted(ids.begin(), ids.end())) {
        raw_ = std::move(ids);
        return;
    }
    const auto block_count = (ids.size() + 15) / 16;
    std::size_t sparse = 0;
    for (std::size_t begin = 0; begin < ids.size(); begin += 16)
        sparse += ids[std::min(begin + 15, ids.size() - 1)] - ids[begin] > 255;
    if (block_count * sizeof(Block) + sparse * 16 * sizeof(std::int32_t) >= ids.size() * 4) {
        raw_ = std::move(ids);
        return;
    }
    blocks_.resize(block_count);
    overflow_.reserve(sparse * 16);
    for (std::size_t begin = 0; begin < ids.size(); begin += 16) {
        auto& block = blocks_[begin / 16];
        const auto end = std::min(begin + 16, ids.size());
        if (ids[end - 1] - ids[begin] <= 255) {
            block.base = static_cast<std::uint32_t>(ids[begin]);
            for (std::size_t i = begin; i < end; ++i)
                block.offsets[i - begin] = static_cast<std::uint8_t>(ids[i] - ids[begin]);
        } else {
            block.base = 0x80000000U | static_cast<std::uint32_t>(overflow_.size());
            overflow_.insert(overflow_.end(), ids.begin() + begin, ids.begin() + end);
            overflow_.resize(overflow_.size() + 16 - (end - begin));
        }
    }
}

std::vector<std::int32_t> load_head_ids(const std::filesystem::path& path, std::int32_t head_count,
                                        std::int32_t vector_count) {
    if (head_count <= 0 || vector_count <= 0 ||
        std::filesystem::file_size(path) != std::uint64_t(head_count) * 8)
        throw std::runtime_error("head ID map size mismatch");
    std::ifstream input(path, std::ios::binary);
    std::vector<std::int32_t> ids(head_count);
    std::array<std::uint64_t, 16384> chunk;
    for (std::size_t begin = 0; begin < ids.size(); begin += chunk.size()) {
        const auto count = std::min(chunk.size(), ids.size() - begin);
        if (!input.read(reinterpret_cast<char*>(chunk.data()), count * 8))
            throw std::runtime_error("short head ID map read");
        for (std::size_t i = 0; i < count; ++i) {
            if (chunk[i] >= static_cast<std::uint64_t>(vector_count))
                throw std::runtime_error("head ID out of range");
            ids[begin + i] = static_cast<std::int32_t>(chunk[i]);
        }
    }
    return ids;
}
}  // namespace tieranns
