#pragma once
#include <conduit/types.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace conduit::webgpu {
    // An invalid viewport or scissor invalidates the entire WebGPU command
    // encoder, not just its draw. Skip empty draws and keep bounds in range.
    inline bool clip_viewport(viewport& v, uint32_t width, uint32_t height) {
        if (!width || !height || !std::isfinite(v.x) || !std::isfinite(v.y) ||
            !std::isfinite(v.width) || !std::isfinite(v.height) ||
            !std::isfinite(v.min_depth) || !std::isfinite(v.max_depth) ||
            v.width <= 0 || v.height <= 0 || v.min_depth < 0 || v.max_depth > 1 || v.min_depth > v.max_depth)
            return false;
        const float right = (std::min)(v.x + v.width, static_cast<float>(width));
        const float bottom = (std::min)(v.y + v.height, static_cast<float>(height));
        v.x = (std::max)(0.0f, v.x);
        v.y = (std::max)(0.0f, v.y);
        v.width = right - v.x;
        v.height = bottom - v.y;
        return v.width > 0 && v.height > 0;
    }
    inline bool clip_scissor(rect& r, uint32_t width, uint32_t height) {
        const int64_t left = (std::max)(int64_t{0}, int64_t{r.x});
        const int64_t top = (std::max)(int64_t{0}, int64_t{r.y});
        const int64_t right = (std::min)(int64_t{width}, int64_t{r.x} + r.width);
        const int64_t bottom = (std::min)(int64_t{height}, int64_t{r.y} + r.height);
        if (right <= left || bottom <= top) return false;
        r.x = static_cast<int32_t>(left); r.y = static_cast<int32_t>(top);
        r.width = static_cast<uint32_t>(right - left); r.height = static_cast<uint32_t>(bottom - top);
        return true;
    }
}
