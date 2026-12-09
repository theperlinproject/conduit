#pragma once
#include <conduit/types.hpp>
#include "common/util.hpp"

namespace conduit::detail {
    // The default CPU descriptor has the texture's native dimension, format,
    // all mips and layers. Custom, stencil and multisample views stay separate.
    inline bool cacheable_default_texture(const texture_desc& desc) noexcept {
        return desc.samples == 1 && has(desc.usage, texture_usage::sampled) &&
               (desc.dim == texture_dim::tex2d || desc.dim == texture_dim::tex2d_array);
    }
    inline bool default_texture_view(const texture_desc& desc, const texture_binding& binding,
                                     texture_dim dim, const subresource_range& range) noexcept {
        return cacheable_default_texture(desc) && dim == desc.dim && !binding.stencil &&
               binding.format == format::unknown && range.base_mip == 0 && range.base_layer == 0 &&
               range.mip_count == (std::max)(1u, desc.mips) && range.layer_count == layer_count_of(desc);
    }
}
