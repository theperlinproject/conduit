#pragma once
#include <conduit/device.hpp>

namespace conduit {
    // Starting points only. Callers still check feature support, safe mode,
    // user overrides and measured CPU/GPU crossovers before dispatch.
    struct indirect_policy {
        uint32_t terrain_cpu = 256;
        uint32_t entity_cpu = 512;
        uint32_t tile_records = 4096;
        uint32_t split_records = 512;
        bool fuse_depth = false;
    };

    constexpr indirect_policy choose_indirect_policy(const adapter_info& a) noexcept {
        if (a.api != api::d3d12 && a.api != api::vulkan)
            return {};
        if (a.type == adapter_type::integrated ||
            (a.type == adapter_type::discrete && a.dedicated_vram && a.dedicated_vram <= (2ull << 30)))
            return {512, 1024, 4096, 1536, false};
        if (a.type != adapter_type::discrete || a.dedicated_vram < (4ull << 30))
            return {};
        const bool large = a.dedicated_vram >= (8ull << 30);
        switch (a.vendor_id) {
        case vendor_id::amd:
            return large ? indirect_policy{128, 256, 1024, 384, true}
                         : indirect_policy{224, 448, 2048, 768, true};
        case vendor_id::nvidia:
            return large ? indirect_policy{128, 256, 2048, 512, true}
                         : indirect_policy{224, 448, 3072, 768, true};
        case vendor_id::intel:
            return large ? indirect_policy{192, 384, 2048, 768, true}
                         : indirect_policy{256, 512, 4096, 1024, true};
        default:
            return {};
        }
    }
}
