#pragma once
#include <conduit/types.hpp>
#include <cstdint>

namespace conduit::detail {
    // Only cache exact, complete storage ranges. Dynamic uniform offsets,
    // suballocations, CPU heaps and unusual raw/structured tails stay on
    // the existing descriptor creation path.
    constexpr bool cacheable_default_buffer(const buffer_desc& desc) noexcept {
        const uint64_t stride = desc.stride ? desc.stride : 4u;
        return desc.memory == memory_class::gpu_only && has(desc.usage, buffer_usage::storage) &&
               stride % 4 == 0 && stride <= 2048 &&
               desc.size >= stride && desc.size % stride == 0 &&
               desc.size / stride <= (1ull << 27);
    }
    constexpr bool default_buffer_view(const buffer_desc& desc, const buffer_binding& binding) noexcept {
        return cacheable_default_buffer(desc) && binding.offset == 0 &&
               (!binding.size || binding.size == desc.size);
    }
}
