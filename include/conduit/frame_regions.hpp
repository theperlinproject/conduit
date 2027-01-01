#pragma once
#include <conduit/types.hpp>
#include <algorithm>

namespace conduit {
    // Keep a derivative quad and its neighboring samples on the same device.
    constexpr uint32_t split_row(uint32_t height) {
        return (height / 2) & ~63u;
    }

    constexpr rect clip_rows(rect r, uint32_t first, uint32_t last) {
        const int64_t y = std::clamp<int64_t>(r.y, first, last);
        const int64_t end = std::clamp<int64_t>(int64_t{r.y} + r.height, first, last);
        return {r.x, static_cast<int32_t>(y), r.width, static_cast<uint32_t>(end - y)};
    }
}
