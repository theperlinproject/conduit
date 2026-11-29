#pragma once
#include <algorithm>
#include <cstdint>
#include <string_view>
#include <string>
#include <cctype>

namespace conduit::detail {
    inline bool software_renderer_name(std::string_view name) {
        std::string lower(name);
        for (char& c : lower)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (std::string_view s : {"llvmpipe", "lavapipe", "softpipe", "swiftshader", "microsoft basic render",
                                  "software rasterizer", "software rasteriser", "swrast", "warp"})
            if (lower.find(s) != std::string::npos) return true;
        return false;
    }
    constexpr uint32_t pipeline_worker_count(uint32_t logical, uint32_t fast, bool constrained,
                                             uint32_t requested = 0) {
        if (requested) return std::clamp(requested, 1u, 16u);
        logical = (std::max)(logical, 1u);
        fast = fast ? (std::min)(fast, logical) : logical;
        const uint32_t usable = (std::min)(logical, fast);
        if (constrained || usable <= 4) return 1;
        return std::clamp(usable / 4, 1u, 4u);
    }
}
