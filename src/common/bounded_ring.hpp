#pragma once
#include <atomic>
#include <cstdint>

namespace conduit::detail {
    inline bool reserve_bounded(std::atomic<uint32_t>& used, uint32_t capacity,
                                uint32_t count, uint32_t& offset) noexcept {
        uint32_t at = used.load(std::memory_order_relaxed);
        do {
            if (at > capacity || count > capacity - at) return false;
        } while (!used.compare_exchange_weak(at, at + count, std::memory_order_relaxed));
        offset = at;
        return true;
    }
}
