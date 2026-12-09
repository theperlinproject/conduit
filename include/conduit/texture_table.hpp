#pragma once
#include <conduit/device.hpp>
#include <limits>
#include <vector>

namespace conduit {
    // Fixed-size shader-indexed table. Slot zero and unoccupied slots resolve to
    // a real fallback texture, so no backend requires null or partially-bound
    // descriptors. A published bind group is immutable. The caller keeps it and
    // its textures alive until the last command list using them has been
    // submitted (native backends defer GPU retirement). IDs are table-local.
    class sampled_texture_table {
    public:
        struct id {
            uint32_t index = 0;
            uint64_t generation = 0;
            explicit operator bool() const { return generation != 0; }
            bool operator==(const id&) const = default;
        };

        sampled_texture_table() = default;
        sampled_texture_table(const sampled_texture_table&) = delete;
        sampled_texture_table& operator=(const sampled_texture_table&) = delete;

        static bool supported(const device_caps& caps, uint32_t count) {
            return count && count <= 65536 && (caps.features.bindless || caps.features.nonuniform_sampled_textures) &&
                   count <= caps.limits.max_sampled_textures_per_stage;
        }

        bool init(uint32_t count, texture_handle fallback, texture_dim dim = texture_dim::tex2d) {
            if (!count || count > 65536 || !fallback || !slots_.empty())
                return false;
            fallback_ = fallback;
            dim_ = dim;
            slots_.resize(count);
            entries_.resize(count);
            free_.reserve(count - 1);
            for (uint32_t i = count; i-- > 1;)
                free_.push_back(i);
            for (auto& entry : entries_)
                entry = fallback;
            return true;
        }

        id insert(texture_handle texture) {
            if (!texture || free_.empty() || generation_ == (std::numeric_limits<uint64_t>::max)())
                return {};
            const uint32_t i = free_.back();
            free_.pop_back();
            slots_[i] = ++generation_;
            entries_[i] = texture;
            ++revision_;
            return {i, generation_};
        }
        bool contains(id key) const {
            return key.index > 0 && key.index < slots_.size() && key.generation && slots_[key.index] == key.generation;
        }
        bool replace(id key, texture_handle texture) {
            if (!contains(key) || !texture)
                return false;
            if (entries_[key.index] != texture) {
                entries_[key.index] = texture;
                ++revision_;
            }
            return true;
        }
        bool erase(id key) {
            if (!contains(key))
                return false;
            slots_[key.index] = 0;
            entries_[key.index] = fallback_;
            free_.push_back(key.index);
            ++revision_;
            return true;
        }
        uint32_t shader_index(id key) const { return contains(key) ? key.index : 0; }
        uint32_t capacity() const { return static_cast<uint32_t>(entries_.size()); }
        uint64_t revision() const { return revision_; }
        bind_layout_entry layout_entry(uint32_t binding, shader_stage stages) const {
            return {binding, binding_type::sampled_texture, stages, capacity(), dim_};
        }
        // Snapshot only; no descriptor is modified after a group is created.
        // Additional bindings (samplers, constants, outputs) are supplied by
        // the caller. All entries are validated before native allocation.
        bool append_entries(device& dev, uint32_t binding, std::vector<bind_group_entry>& out) const {
            if (entries_.empty())
                return false;
            texture_handle last{};
            bool fallback_validated = false;
            for (auto h : entries_) {
                if ((fallback_validated && h == fallback_) || (last && h == last)) continue;
                const auto* desc = dev.get_desc(h);
                if (!desc || !has(desc->usage, texture_usage::sampled) || desc->dim != dim_ || desc->samples != 1)
                    return false;
                last = h;
                fallback_validated |= h == fallback_;
            }
            out.reserve(out.size() + entries_.size());
            for (uint32_t i = 0; i < entries_.size(); ++i) {
                bind_group_entry entry{};
                entry.binding = binding;
                entry.array_index = i;
                entry.texture.texture = entries_[i];
                entry.texture.view_dim = dim_;
                out.push_back(entry);
            }
            return true;
        }

    private:
        texture_handle fallback_;
        texture_dim dim_ = texture_dim::tex2d;
        std::vector<uint64_t> slots_;
        std::vector<texture_handle> entries_;
        std::vector<uint32_t> free_;
        uint64_t generation_ = 0;
        uint64_t revision_ = 0;
    };
}
