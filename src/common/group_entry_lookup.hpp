#pragma once
#include <conduit/types.hpp>
#include <array>
#include <cstdint>
#include <span>

namespace conduit::detail {
    // Most shaders use low binding numbers. Keep the index inline, preserving
    // the first array-index-zero match used by the legacy backend scan.
    class group_entry_lookup {
    public:
        void assign(std::span<const bind_group_entry> entries) {
            index_.fill(missing);
            indexed_ = entries.size() < missing;
            if (!indexed_)
                return;
            for (size_t i = 0; i < entries.size(); ++i) {
                const auto& e = entries[i];
                if (e.array_index == 0 && e.binding < index_.size() && index_[e.binding] == missing)
                    index_[e.binding] = static_cast<uint16_t>(i);
            }
        }
        const bind_group_entry* find(std::span<const bind_group_entry> entries, uint32_t binding) const {
            if (indexed_ && binding < index_.size()) {
                const auto i = index_[binding];
                return i == missing ? nullptr : &entries[i];
            }
            for (const auto& e : entries)
                if (e.binding == binding && e.array_index == 0)
                    return &e;
            return nullptr;
        }
    private:
        static constexpr uint16_t missing = 0xffff;
        std::array<uint16_t, 32> index_{};
        bool indexed_ = false;
    };
}
