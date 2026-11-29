#pragma once
#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace conduit::detail {
    // Reuses storage for fully overwritten scratch data. Oversized one-off requests
    // are released at scope exit; no scratch is shared with asynchronous consumers.
    template<class T, size_t RetainBytes = 16u << 20> class reusable_scratch {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_default_constructible_v<T>);
        std::unique_ptr<T[]> cached_;
        size_t capacity_ = 0;
    public:
        struct lease {
            std::unique_ptr<T[]> temporary;
            std::span<T> storage;
            T* data() const { return storage.data(); }
            size_t size() const { return storage.size(); }
        };
        lease acquire(size_t count) {
            constexpr size_t limit = RetainBytes / sizeof(T);
            if (count > limit) {
                std::unique_ptr<T[]> temp(new T[count]);
                auto* data = temp.get();
                return {std::move(temp), {data, count}};
            }
            if (capacity_ < count) {
                const size_t next = std::min(limit, std::max(count, capacity_ * 2));
                cached_.reset(new T[next]);
                capacity_ = next;
            }
            return {{}, {cached_.get(), count}};
        }
        size_t retained_bytes() const { return capacity_ * sizeof(T); }
    };
}
