#include <conduit/render_profile.hpp>
#include <conduit/vendor.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace conduit::vendor {
#if defined(CONDUIT_HAS_STREAMLINE) && CONDUIT_HAS_STREAMLINE
    std::unique_ptr<session> make_streamline_session(api api, const session_request& request, vendor_hooks& hooks,
                                                     std::string* log);
#endif

    std::unique_ptr<session> session::begin(conduit::api api, const session_request& request, vendor_hooks& hooks,
                                            std::string* log) {
        // the interposer wraps every dxgi and vulkan entry point once loaded: not worth it for nothing
        if (!request.upscaler && !request.frame_generation && !request.low_latency) {
            if (log)
                *log += "no vendor feature requested; ";
            return nullptr;
        }
#if defined(CONDUIT_HAS_STREAMLINE) && CONDUIT_HAS_STREAMLINE
        vendor_hooks candidate = hooks;
        auto result = make_streamline_session(api, request, candidate, log);
        if (result) hooks = std::move(candidate);
        return result;
#else
        (void)api;
        (void)request;
        (void)hooks;
        if (log)
            *log += "vendor sdks are not built into this binary; ";
        return nullptr;
#endif
    }

    bool frame_generator::configure_for_swapchain(const swapchain& chain, frame_gen_config cfg) {
        if (cfg.multiplier <= 1) return suspend();
        if (!chain.vendor_interposed() || !chain.external_frame_pacing() || chain.is_hdr() ||
            chain.width() == 0 || chain.height() == 0 || chain.image_count() < 2 ||
            (cfg.width && cfg.width != chain.width()) || (cfg.height && cfg.height != chain.height()) ||
            (cfg.back_buffers && cfg.back_buffers != chain.image_count())) {
            suspend();
            return false;
        }
        cfg.width = chain.width(); cfg.height = chain.height(); cfg.back_buffers = chain.image_count();
        cfg.vsync = chain.get_present_mode() == present_mode::fifo;
        return configure(cfg);
    }

    const char* validate_frame_gen_inputs(const device& dev, const frame_gen_config& cfg,
                                          const hudless_inputs& in) {
        if (cfg.multiplier < 2 || cfg.back_buffers < 2 || !cfg.width || !cfg.height)
            return "frame generation is not configured";
        if (!in.dense_motion) return "dense camera and object motion required";
        if (!in.depth || !in.motion || !in.hudless) return "missing frame generation input";
        if (in.depth == in.motion || in.depth == in.hudless || in.motion == in.hudless ||
            (in.ui_alpha && (in.ui_alpha == in.depth || in.ui_alpha == in.motion || in.ui_alpha == in.hudless)) ||
            (in.ui_color_alpha && (in.ui_color_alpha == in.depth || in.ui_color_alpha == in.motion ||
                                   in.ui_color_alpha == in.hudless))) return "aliased frame generation inputs";
        auto valid = [&](texture_handle h, state s) -> const texture_desc* {
            const auto* d = dev.get_desc(h);
            if (!d || d->dim != texture_dim::tex2d || d->samples != 1 || d->depth_or_layers != 1 ||
                !d->width || !d->height || !has(d->usage, texture_usage::sampled) ||
                !has(s, state::shader_read_other) || is_write_state(s)) return nullptr;
            return d;
        };
        auto* d = valid(in.depth, in.depth_state);
        auto* m = valid(in.motion, in.motion_state);
        auto* h = valid(in.hudless, in.hudless_state);
        if (!d || !m || !h) return "invalid input descriptor or shader-read state";
        if (!(is_depth_format(d->format) || d->format == format::r32_float || d->format == format::r16_float))
            return "unsupported depth format";
        if (m->format != format::rg16_float && m->format != format::rg32_float)
            return "motion vectors must be signed floating point RG";
        if (d->width != m->width || d->height != m->height ||
            (!cfg.dynamic_resolution && ((cfg.motion_width && m->width != cfg.motion_width) ||
                                         (cfg.motion_height && m->height != cfg.motion_height))))
            return "depth and motion extents do not match";
        auto color = [](format f) {
            return f == format::rgba8_unorm || f == format::bgra8_unorm || f == format::rgba8_srgb ||
                   f == format::bgra8_srgb || f == format::rgba16_float || f == format::rgba32_float ||
                   f == format::rgb10a2_unorm;
        };
        if (h->width != cfg.width || h->height != cfg.height || !color(h->format))
            return "HUD-less color must match the output extent";
        if (in.ui_alpha && in.ui_color_alpha) return "choose exactly one UI input representation";
        if (cfg.ui_recomposition && !in.ui_alpha && !in.ui_color_alpha) return "UI recomposition requires UI data";
        if (in.ui_alpha) {
            auto* u = valid(in.ui_alpha, in.ui_alpha_state);
            if (!u || u->width != cfg.width || u->height != cfg.height ||
                (u->format != format::r8_unorm && u->format != format::r16_float && u->format != format::r32_float))
                return "invalid UI alpha";
        }
        if (in.ui_color_alpha) {
            auto* u = valid(in.ui_color_alpha, in.ui_color_alpha_state);
            if (!u || u->width != cfg.width || u->height != cfg.height || !color(u->format) ||
                u->format == format::rgb10a2_unorm) return "invalid UI color and alpha";
        }
        const auto& c = in.camera;
        if (!(std::isfinite(c.near_plane) && std::isfinite(c.far_plane) && c.near_plane > 0 &&
              c.far_plane > c.near_plane && std::isfinite(c.fov_y) && c.fov_y > 0 && c.fov_y < 3.141593f &&
              std::isfinite(c.aspect) && c.aspect > 0 && std::isfinite(in.jitter_x) && std::isfinite(in.jitter_y) &&
              std::isfinite(in.motion_scale_x) && in.motion_scale_x != 0 && std::isfinite(in.motion_scale_y) &&
              in.motion_scale_y != 0 && std::isfinite(in.invalid_motion_value))) return "invalid camera or motion constants";
        for (const auto* mat : {&c.view_to_clip, &c.clip_to_view, &c.clip_to_prev_clip, &c.prev_clip_to_clip})
            for (float v : mat->m) if (!std::isfinite(v)) return "nonfinite camera matrix";
        for (const auto* v : {&c.position, &c.up, &c.right, &c.forward})
            for (float x : *v) if (!std::isfinite(x)) return "nonfinite camera vector";
        return nullptr;
    }

    float scale_of(vendor::quality quality) {
        switch (quality) {
        case vendor::quality::native:
            return 1.0f;
        case vendor::quality::ultra_quality:
            return 1.0f / 1.3f;
        case vendor::quality::quality:
            return 1.0f / 1.5f;
        case vendor::quality::balanced:
            return 1.0f / 1.72f;
        case vendor::quality::performance:
            return 0.5f;
        case vendor::quality::ultra_performance:
            return 1.0f / 3.0f;
        }
        return 1.0f;
    }

    quality quality_for(float render_scale) {
        for (const vendor::quality q : {quality::ultra_performance, quality::performance, quality::balanced,
                                        quality::quality, quality::ultra_quality})
            if (scale_of(q) + 0.005f >= render_scale)
                return q;
        return quality::native;
    }

    session_request request_for(const render_profile& profile) {
        session_request r;
        const bool nvidia =
            !profile.fallbacks.empty() && profile.fallbacks.front().adapter.vendor_id == vendor_id::nvidia;
        const bool served = nvidia && (profile.api == api::d3d12 || profile.api == api::vulkan);
        r.upscaler = served && std::find(profile.upscalers.begin(), profile.upscalers.end(), conduit::upscaler::dlss) !=
                                   profile.upscalers.end();
        r.frame_generation = served && profile.api == api::d3d12 && profile.frame_generation;
        // reflex costs nothing when idle and is what makes generated frames bearable
        r.low_latency = served && (r.frame_generation || profile.workload == workload::low_latency || r.upscaler);
        return r;
    }

    const char* quality_name(vendor::quality quality) {
        switch (quality) {
        case vendor::quality::native:
            return "native";
        case vendor::quality::ultra_quality:
            return "ultra quality";
        case vendor::quality::quality:
            return "quality";
        case vendor::quality::balanced:
            return "balanced";
        case vendor::quality::performance:
            return "performance";
        case vendor::quality::ultra_performance:
            return "ultra performance";
        }
        return "native";
    }

    void render_size_for(vendor::quality quality, uint32_t output_width, uint32_t output_height, uint32_t& width,
                         uint32_t& height) {
        const float s = scale_of(quality);
        auto even = [](float v) { return (std::max)(2u, (static_cast<uint32_t>(std::ceil(v)) + 1u) & ~1u); };
        width = even(static_cast<float>(output_width) * s);
        height = even(static_cast<float>(output_height) * s);
        width = (std::min)(width, (std::max)(2u, (output_width + 1u) & ~1u));
        height = (std::min)(height, (std::max)(2u, (output_height + 1u) & ~1u));
    }

    uint32_t jitter_phases(uint32_t render_width, uint32_t output_width) {
        const float ratio = static_cast<float>(output_width) / static_cast<float>(std::max(1u, render_width));
        return (std::max)(8u, static_cast<uint32_t>(std::ceil(8.0f * ratio * ratio)));
    }

    namespace {
        float halton(uint32_t index, uint32_t base) {
            float f = 1.0f, r = 0.0f;
            while (index > 0) {
                f /= static_cast<float>(base);
                r += f * static_cast<float>(index % base);
                index /= base;
            }
            return r;
        }
    }

    std::array<float, 2> jitter_for(uint64_t frame, uint32_t render_width, uint32_t output_width) {
        const uint32_t phases = jitter_phases(render_width, output_width);
        const uint32_t i = static_cast<uint32_t>(frame % phases) + 1;
        return {halton(i, 2) - 0.5f, halton(i, 3) - 0.5f};
    }
}
