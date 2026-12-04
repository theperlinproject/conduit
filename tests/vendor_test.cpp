#include <conduit/render_profile.hpp>
#include <conduit/vendor.hpp>

#include <cmath>
#include <cstdio>
#include <set>
#include <limits>

using namespace conduit;
using namespace conduit::vendor;

static int g_failed = 0;
#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                                       \
            g_failed++;                                                                                                \
        }                                                                                                              \
    } while (0)

// Test without the NVIDIA SDK using real Null-backend resource descriptors.
struct test_chain final : swapchain {
    bool proxy = true, external = true, hdr = false;
    bool acquire(image&) override { return false; }
    void present() override {}
    bool resize(uint32_t, uint32_t) override { return false; }
    void set_present_mode(present_mode) override {}
    format get_format() const override { return format::bgra8_unorm; }
    uint32_t width() const override { return 1920; }
    uint32_t height() const override { return 1080; }
    present_mode get_present_mode() const override { return present_mode::fifo; }
    uint32_t image_count() const override { return 3; }
    bool external_frame_pacing() const override { return external; }
    bool vendor_interposed() const override { return proxy; }
    bool is_hdr() const override { return hdr; }
};
struct test_generator final : frame_generator {
    frame_gen_config config;
    unsigned suspended = 0;
    bool set_multiplier(uint32_t, uint32_t, uint32_t, uint32_t) override { return false; }
    bool configure(const frame_gen_config& c) override { config = c; return true; }
    bool tag(command_list&, const hudless_inputs&) override { return false; }
    bool suspend() override { ++suspended; config = {}; return true; }
    frame_gen_state state() override { return {}; }
};
static void test_frame_generation_contract() {
    test_chain chain;
    test_generator fg;
    frame_gen_config cfg;
    cfg.multiplier = 3;
    cfg.motion_width = 1280; cfg.motion_height = 720;
    cfg.ui_recomposition = true;
    CHECK(fg.configure_for_swapchain(chain, cfg));
    CHECK(fg.config.width == 1920 && fg.config.height == 1080 && fg.config.back_buffers == 3 && fg.config.vsync);
    cfg = fg.config;
    chain.proxy = false; CHECK(!fg.configure_for_swapchain(chain, cfg));
    chain.proxy = true; chain.external = false; CHECK(!fg.configure_for_swapchain(chain, cfg));
    chain.external = true; chain.hdr = true; CHECK(!fg.configure_for_swapchain(chain, cfg));
    chain.hdr = false;
    auto wrong = cfg; wrong.width = 1921;
    CHECK(!fg.configure_for_swapchain(chain, wrong));
    CHECK(fg.suspended == 4);
    CHECK(fg.configure_for_swapchain(chain, cfg));
    auto inst = create_instance(api::none);
    CHECK(inst != nullptr);
    if (!inst) return;
    auto dev = inst->create_device({});
    CHECK(dev != nullptr);
    if (!dev) return;
    auto tex = [&](format f, uint32_t w, uint32_t h) {
        texture_desc td; td.format = f; td.width = w; td.height = h; td.usage = texture_usage::sampled;
        return dev->create_texture(td);
    };
    hudless_inputs in;
    in.depth = tex(format::r32_float, 1280, 720);
    in.motion = tex(format::rg16_float, 1280, 720);
    in.hudless = tex(format::rgba8_unorm, 1920, 1080);
    in.ui_alpha = tex(format::r8_unorm, 1920, 1080);
    CHECK(in.depth && in.motion && in.hudless && in.ui_alpha);
    CHECK(validate_frame_gen_inputs(*dev, cfg, in) != nullptr); // camera-only not accepted
    in.dense_motion = true;
    CHECK(validate_frame_gen_inputs(*dev, cfg, in) == nullptr);
    auto bad = in; bad.motion = in.depth;
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    bad = in; bad.motion = tex(format::rgba8_unorm, 1280, 720);
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    bad = in; bad.motion = tex(format::rg16_float, 640, 360);
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    bad = in; bad.ui_alpha = {};
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    bad.ui_color_alpha = tex(format::rgba8_unorm, 1920, 1080);
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) == nullptr);
    bad.ui_alpha = in.ui_alpha;
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    bad = in; bad.hudless_state = state::shader_write;
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    bad = in; bad.camera.clip_to_view.m[0] = std::numeric_limits<float>::infinity();
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    bad = in; bad.motion_scale_x = 0;
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    bad = in; bad.ui_alpha = tex(format::r8_unorm, 1280, 720);
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
    auto dyn = cfg; dyn.dynamic_resolution = true;
    bad = in; bad.motion = tex(format::rg16_float, 960, 540); bad.depth = tex(format::r32_float, 960, 540);
    CHECK(validate_frame_gen_inputs(*dev, dyn, bad) == nullptr);
    CHECK(validate_frame_gen_inputs(*dev, cfg, bad) != nullptr);
}

int main() {
    test_frame_generation_contract();
    uint32_t w = 0, h = 0;
    render_size_for(quality::native, 1920, 1080, w, h);
    CHECK(w == 1920 && h == 1080);
    render_size_for(quality::quality, 2560, 1440, w, h);
    CHECK(w == 1708 && h == 960);
    render_size_for(quality::performance, 3840, 2160, w, h);
    CHECK(w == 1920 && h == 1080);
    render_size_for(quality::ultra_performance, 1921, 1081, w, h);
    CHECK(w % 2 == 0 && h % 2 == 0 && w >= 641 && w <= 646);
    render_size_for(quality::quality, 1, 1, w, h);
    CHECK(w == 2 && h == 2);
    for (quality q : {quality::native, quality::ultra_quality, quality::quality, quality::balanced,
                      quality::performance, quality::ultra_performance}) {
        render_size_for(q, 1280, 720, w, h);
        CHECK(w <= 1280 && h <= 720 && w >= 2 && h >= 2);
        CHECK(scale_of(q) > 0.0f && scale_of(q) <= 1.0f);
    }

    CHECK(jitter_phases(1920, 1920) == 8);
    CHECK(jitter_phases(960, 1920) == 32);
    std::set<std::pair<int, int>> seen;
    const uint32_t phases = jitter_phases(1280, 1920);
    for (uint32_t i = 0; i < phases; i++) {
        const auto j = jitter_for(i, 1280, 1920);
        CHECK(j[0] >= -0.5f && j[0] < 0.5f && j[1] >= -0.5f && j[1] < 0.5f);
        seen.insert({static_cast<int>(std::floor((j[0] + 0.5f) * 8)), static_cast<int>(std::floor((j[1] + 0.5f) * 8))});
        const auto again = jitter_for(i + phases, 1280, 1920);
        CHECK(again[0] == j[0] && again[1] == j[1]);
    }
    CHECK(seen.size() >= phases / 2);

    vendor_hooks hooks;
    std::string log;
    auto session = vendor::session::begin(api::vulkan, {}, hooks, &log);
    CHECK(session == nullptr);
    CHECK(!log.empty());

    CHECK(quality_for(1.0f) == quality::native);
    CHECK(quality_for(0.75f) == quality::ultra_quality);
    CHECK(quality_for(0.667f) == quality::quality);
    CHECK(quality_for(0.55f) == quality::balanced);
    CHECK(quality_for(0.5f) == quality::performance);
    CHECK(quality_for(0.2f) == quality::ultra_performance);
    for (float s = 0.3f; s <= 1.0f; s += 0.05f)
        CHECK(scale_of(quality_for(s)) + 0.005f >= s);

    // a session is only worth starting where the sdk serves the gpu
    render_profile p;
    p.api = api::d3d12;
    p.fallbacks.emplace_back();
    p.fallbacks[0].adapter.vendor_id = vendor_id::nvidia;
    p.upscalers = {conduit::upscaler::dlss, conduit::upscaler::native};
    p.frame_generation = true;
    session_request r = request_for(p);
    CHECK(r.upscaler && r.frame_generation && r.low_latency);
    p.frame_generation = false;
    p.workload = workload::low_latency;
    r = request_for(p);
    CHECK(r.upscaler && !r.frame_generation && r.low_latency);
    p.fallbacks[0].adapter.vendor_id = vendor_id::amd;
    r = request_for(p);
    CHECK(!r.upscaler && !r.frame_generation && !r.low_latency);
    log.clear();
    CHECK(vendor::session::begin(api::d3d12, r, hooks, &log) == nullptr);
    CHECK(log.contains("no vendor feature"));
    p.fallbacks[0].adapter.vendor_id = vendor_id::nvidia;
    p.api = api::d3d11;
    r = request_for(p);
    CHECK(!r.upscaler && !r.low_latency);

    if (g_failed) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    std::puts("vendor_test ok");
    return 0;
}
