#pragma once
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace conduit::detail {
    struct sampler_key_hash {
        uint64_t operator()(std::span<const uint32_t> key) const noexcept {
            uint64_t h = 14695981039346656037ull;
            for (uint32_t id : key)
                h = (h ^ id) * 1099511628211ull;
            return h;
        }
    };

    // Ordered sampler handles identify a descriptor table. The caller owns
    // synchronization and the descriptor heap; indices stay live until the
    // final (possibly deferred) reference is released.
    template<class Hash = sampler_key_hash> class sampler_table_cache {
    public:
        template<class Allocate>
        int acquire(std::span<const uint32_t> key, uint32_t& offset, Allocate&& allocate) {
            if (last_ >= 0) {
                auto& table = tables_[last_];
                if (std::ranges::equal(table.key, key)) {
                    ++table.refs;
                    offset = table.offset;
                    return last_;
                }
            }
            const uint64_t hash = Hash{}(key);
            const auto [first, end] = active_.equal_range(hash);
            for (auto it = first; it != end; ++it) {
                auto& table = tables_[it->second];
                if (!std::ranges::equal(table.key, key)) continue;
                ++table.refs;
                offset = table.offset;
                last_ = it->second;
                return last_;
            }
            if (!allocate(offset)) return -1;
            int index;
            if (free_.empty()) {
                index = static_cast<int>(tables_.size());
                tables_.emplace_back();
            } else {
                index = free_.back();
                free_.pop_back();
            }
            auto& table = tables_[index];
            table.offset = offset;
            table.refs = 1;
            table.hash = hash;
            table.key.assign(key.begin(), key.end());
            active_.emplace(hash, index);
            last_ = index;
            return index;
        }

        template<class Release>
        void release(int index, Release&& release) {
            if (index < 0) return;
            assert(static_cast<size_t>(index) < tables_.size() && tables_[index].refs > 0);
            auto& table = tables_[index];
            if (--table.refs) return;
            if (last_ == index) last_ = -1;
            release(table.offset, static_cast<uint32_t>(table.key.size()));
            const auto [first, end] = active_.equal_range(table.hash);
            for (auto it = first; it != end; ++it) {
                if (it->second != index) continue;
                active_.erase(it);
                break;
            }
            table.key.clear();
            free_.push_back(index);
        }

    private:
        struct table_record {
            uint32_t offset = 0, refs = 0;
            uint64_t hash = 0;
            std::vector<uint32_t> key;
        };
        std::vector<table_record> tables_;
        std::vector<int> free_;
        std::unordered_multimap<uint64_t, int> active_;
        int last_ = -1;
    };
}
