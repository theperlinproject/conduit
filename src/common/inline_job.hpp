#pragma once
#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace conduit::detail {
    // Move-only, allocation-free for ordinary command and upload captures.
    // Large, over-aligned or potentially throwing moves use a heap fallback.
    class inline_job {
    public:
        inline_job() noexcept = default;
        template<class F> requires (!std::is_same_v<std::decay_t<F>, inline_job>)
        explicit inline_job(F&& f) {
            using T = std::decay_t<F>;
            if constexpr (sizeof(T) <= storage_size && alignof(T) <= alignof(std::max_align_t) &&
                          std::is_nothrow_move_constructible_v<T>) {
                std::construct_at(reinterpret_cast<T*>(storage_), std::forward<F>(f));
                ops_ = &local_ops<T>;
            } else {
                std::construct_at(reinterpret_cast<T**>(storage_), new T(std::forward<F>(f)));
                ops_ = &heap_ops<T>;
            }
        }
        inline_job(const inline_job&) = delete;
        inline_job& operator=(const inline_job&) = delete;
        inline_job(inline_job&& other) noexcept { move_from(other); }
        inline_job& operator=(inline_job&& other) noexcept {
            if (this != &other) { reset(); move_from(other); }
            return *this;
        }
        ~inline_job() { reset(); }
        explicit operator bool() const noexcept { return ops_ != nullptr; }
        void operator()() { ops_->invoke(storage_); }
        void reset() noexcept {
            if (ops_) { ops_->destroy(storage_); ops_ = nullptr; }
        }
    private:
        static constexpr size_t storage_size = 64;
        struct operations {
            void (*invoke)(void*);
            void (*destroy)(void*) noexcept;
            void (*move)(void*, void*) noexcept;
        };
        template<class T> static T* local(void* p) noexcept { return std::launder(reinterpret_cast<T*>(p)); }
        template<class T> static T*& heap(void* p) noexcept { return *std::launder(reinterpret_cast<T**>(p)); }
        template<class T> static constexpr operations local_ops{
            [](void* p) { (*local<T>(p))(); },
            [](void* p) noexcept { std::destroy_at(local<T>(p)); },
            [](void* dst, void* src) noexcept {
                std::construct_at(reinterpret_cast<T*>(dst), std::move(*local<T>(src)));
                std::destroy_at(local<T>(src));
            }
        };
        template<class T> static constexpr operations heap_ops{
            [](void* p) { (*heap<T>(p))(); },
            [](void* p) noexcept { delete heap<T>(p); },
            [](void* dst, void* src) noexcept { std::construct_at(reinterpret_cast<T**>(dst), heap<T>(src)); }
        };
        void move_from(inline_job& other) noexcept {
            if ((ops_ = std::exchange(other.ops_, nullptr)))
                ops_->move(storage_, other.storage_);
        }
        alignas(std::max_align_t) std::byte storage_[storage_size];
        const operations* ops_ = nullptr;
    };
}
