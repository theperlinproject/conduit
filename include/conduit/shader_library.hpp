#pragma once
#include <conduit/types.hpp>

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>

namespace conduit {
    enum class shader_target : uint8_t { spirv, dxil, hlsl, msl, wgsl, count };

    struct uniform_member {
        std::string name;
        uint32_t offset = 0;
        uint32_t bytes = 0;
        uint32_t elements = 1;
    };

    // texture n is bound at set 1 binding 2n and its sampler at binding 2n + 1
    struct texture_slot {
        std::string name;
        uint32_t slot = 0;
        bool array = false;
        bool unfilterable = false;
    };

    struct program_info {
        std::string name;
        uint32_t uniform_bytes = 0;
        std::vector<uniform_member> uniforms;

        const uniform_member* find_uniform(std::string_view member) const {
            for (const uniform_member& u : uniforms)
                if (u.name == member)
                    return &u;
            return nullptr;
        }
    };

    class shader_library {
    public:
        bool load(std::span<const uint8_t> pack, std::string* error = nullptr);

        const std::vector<program_info>& programs() const { return programs_; }
        const std::vector<texture_slot>& texture_slots() const { return slots_; }
        const texture_slot* find_texture(std::string_view name) const;
        const program_info* find(std::string_view name) const;
        std::span<const uint8_t> code(const program_info& program, shader_stage stage, shader_target target) const {
            const auto offset = reinterpret_cast<uintptr_t>(&program) - reinterpret_cast<uintptr_t>(programs_.data());
            const auto t = static_cast<size_t>(target);
            if (offset >= programs_.size() * sizeof(program_info) || offset % sizeof(program_info) || t >= targets)
                return {};
            size_t row;
            switch (stage) {
            case shader_stage::vertex:
                row = 0;
                break;
            case shader_stage::fragment:
                row = targets;
                break;
            case shader_stage::compute:
                row = 2 * targets;
                break;
            default:
                return {};
            }
            const auto& b = blobs_[offset / sizeof(program_info)][row + t];
            return b.bytes ? data_.subspan(b.offset, b.bytes) : std::span<const uint8_t>{};
        }

        static shader_target target_for(api api);
        static shader_format format_for(shader_target target);
        static const char* entry_for(shader_stage stage, shader_target target);

    private:
        struct blob {
            uint32_t offset = 0;
            uint32_t bytes = 0;
        };
        struct name_hash {
            using is_transparent = void;
            size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
        };
        using name_index = std::unordered_map<std::string, size_t, name_hash, std::equal_to<>>;
        name_index slot_index_, program_index_;
        std::span<const uint8_t> data_;
        std::vector<program_info> programs_;
        std::vector<texture_slot> slots_;
        static constexpr size_t targets = static_cast<size_t>(shader_target::count);
        using stage_table = std::array<blob, 3 * targets>;
        std::vector<stage_table> blobs_;
    };
}
