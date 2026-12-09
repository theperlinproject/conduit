#include "common/default_texture_view.hpp"
#include <cstdio>
using namespace conduit;
using namespace conduit::detail;
int main() {
    unsigned checks = 0;
    for (auto dim : {texture_dim::tex2d, texture_dim::tex2d_array, texture_dim::cube, texture_dim::tex3d})
        for (unsigned samples : {1u, 4u})
            for (auto usage : {texture_usage::sampled, texture_usage::color_target, texture_usage::sampled | texture_usage::color_target})
                for (unsigned mips : {1u, 5u})
                    for (unsigned layers : {1u, 4u}) {
                        texture_desc d{};
                        d.dim = dim; d.samples = samples; d.usage = usage; d.mips = mips; d.depth_or_layers = layers;
                        const bool eligible = samples == 1 && has(usage, texture_usage::sampled) &&
                            (dim == texture_dim::tex2d || dim == texture_dim::tex2d_array);
                        if (cacheable_default_texture(d) != eligible) return 1;
                        for (auto view : {texture_dim::tex2d, texture_dim::tex2d_array, texture_dim::cube, texture_dim::tex3d})
                            for (bool stencil : {false, true})
                                for (auto fmt : {format::unknown, format::rgba8_unorm})
                                    for (unsigned base : {0u, 1u})
                                        for (unsigned count : {0u, 1u, 3u}) {
                                            texture_binding b{};
                                            b.view_dim = view; b.stencil = stencil; b.format = fmt;
                                            b.range = {base, count, base, count};
                                            const auto r = resolve_range(b.range, d);
                                            const bool expected = eligible && view == dim && !stencil && fmt == format::unknown &&
                                                r.base_mip == 0 && r.base_layer == 0 && r.mip_count == mips &&
                                                r.layer_count == (dim == texture_dim::tex2d_array ? layers : 1u);
                                            if (default_texture_view(d, b, view, r) != expected) return 2;
                                            ++checks;
                                        }
                    }
    std::printf("%u descriptor-view eligibility comparisons passed\n", checks);
}
