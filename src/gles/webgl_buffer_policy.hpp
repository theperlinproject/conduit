#pragma once
#include <conduit/types.hpp>
namespace conduit::gles {
    constexpr bool element_array(buffer_usage usage) {
        return has(usage, buffer_usage::index);
    }
    constexpr bool valid_webgl_buffer_usage(buffer_usage usage) {
        return !element_array(usage) || !has(usage, buffer_usage::vertex | buffer_usage::uniform |
                                                buffer_usage::storage | buffer_usage::indirect);
    }
    constexpr bool same_webgl_buffer_type(buffer_usage a, buffer_usage b) {
        return element_array(a) == element_array(b);
    }
}
