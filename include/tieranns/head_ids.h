#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace tieranns {
// The source map stores uint64 IDs; validated search IDs fit signed int32.
std::vector<std::int32_t> load_head_ids(const std::filesystem::path& path, std::int32_t head_count,
                                        std::int32_t vector_count);

// Sorted dense IDs use one base and 16 byte offsets per block. Sparse blocks
// escape to exact int32 values; unordered or incompressible maps stay int32.
class HeadIdMap {
   public:
    HeadIdMap() = default;
    explicit HeadIdMap(std::vector<std::int32_t> ids);
    std::int32_t operator[](std::size_t index) const {
        if (!raw_.empty())
            return raw_[index];
        const auto& block = blocks_[index / 16];
        const auto lane = index % 16;
        if (block.base & 0x80000000U)
            return overflow_[(block.base & 0x7fffffffU) + lane];
        return static_cast<std::int32_t>(block.base + block.offsets[lane]);
    }
    void prefetch(std::size_t index) const {
        if (!raw_.empty())
            __builtin_prefetch(raw_.data() + index);
        else
            __builtin_prefetch(blocks_.data() + index / 16);
    }
    std::size_t size() const { return count_; }
    std::size_t storage_bytes() const {
        return blocks_.capacity() * sizeof(Block) +
               (raw_.capacity() + overflow_.capacity()) * sizeof(std::int32_t);
    }

   private:
    struct Block {
        std::uint32_t base;
        std::uint8_t offsets[16];
    };
    static_assert(sizeof(Block) == 20);
    std::vector<Block> blocks_;
    std::vector<std::int32_t> raw_, overflow_;
    std::size_t count_ = 0;
};
}  // namespace tieranns
