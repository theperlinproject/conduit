#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace conduit::detail {
    // Stage push constants without reissuing an identical value. Invalidation
    // remains the backend's responsibility: a dirty flag is never cleared here.
    inline bool update_push_bytes(void* storage, uint32_t capacity, uint32_t& used, bool& dirty,
                                  const void* source, uint32_t bytes, uint32_t offset) {
        if (offset > capacity || bytes > capacity - offset || (bytes && !source))
            return false;
        const uint32_t end = offset + bytes;
        auto* dest = static_cast<uint8_t*>(storage) + offset;
        if (bytes && end <= used && std::memcmp(dest, source, bytes) == 0)
            return true;
        if (bytes)
            std::memcpy(dest, source, bytes);
        used = (std::max)(used, end);
        dirty = true;
        return true;
    }

    // Cache only a successful validation at an unchanged validator version.
    // Failed checks and concurrent version changes are never cached.
    template <class Handle> struct validation_stamp {
        Handle handle{};
        uint64_t version = 0;
        template <class Validator, class Check>
        void validate(Handle next, Validator& validator, Check&& check) {
            const uint64_t before = validator.version();
            if (handle == next && version == before && version != 0)
                return;
            handle = next;
            version = 0;
            if (check() && validator.version() == before)
                version = before;
        }
    };
}
