#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace conduit::detail {
    template<class Handle, std::size_t Capacity = 32>
    class descriptor_copy_batch {
    public:
        static_assert(Capacity > 0);
        template<class Flush>
        void push(uint32_t at, Handle src, Flush&& sink) {
            if (count && (count == Capacity || uint64_t{first} + count != at)) flush(sink);
            if (!count) first = at;
            sources[count++] = src;
        }
        template<class Flush>
        void flush(Flush&& sink) {
            if (!count) return;
            sink(first, std::span<const Handle>(sources.data(), count));
            count = 0;
        }
    private:
        std::array<Handle, Capacity> sources{};
        uint32_t first = 0;
        std::size_t count = 0;
    };
}
