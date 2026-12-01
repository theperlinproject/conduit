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
                ops_ = local_ops<T>();
            } else {
                std::construct_at(reinterpret_cast<T**>(storage_), new T(std::forward<F>(f)));
                ops_ = heap_ops<T>();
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
            using invoke_fn = void (*)(void*);
            using destroy_fn = void (*)(void*) noexcept;
            using move_fn = void (*)(void*, void*) noexcept;

            constexpr operations(invoke_fn i, destroy_fn d, move_fn m) noexcept
                : invoke(i), destroy(d), move(m) {}

            invoke_fn invoke;
            destroy_fn destroy;
            move_fn move;
        };
        template<class T> static T* local(void* p) noexcept { return std::launder(reinterpret_cast<T*>(p)); }
        template<class T> static T*& heap(void* p) noexcept { return *std::launder(reinterpret_cast<T**>(p)); }
        template<class T> static void invoke_local(void* p) { (*local<T>(p))(); }
        template<class T> static void destroy_local(void* p) noexcept { std::destroy_at(local<T>(p)); }
        template<class T> static void move_local(void* dst, void* src) noexcept {
            std::construct_at(reinterpret_cast<T*>(dst), std::move(*local<T>(src)));
            std::destroy_at(local<T>(src));
        }
        template<class T> static void invoke_heap(void* p) { (*heap<T>(p))(); }
        template<class T> static void destroy_heap(void* p) noexcept { delete heap<T>(p); }
        template<class T> static void move_heap(void* dst, void* src) noexcept {
            std::construct_at(reinterpret_cast<T**>(dst), heap<T>(src));
        }
        // Explicit constant initialization via named thunks avoids MSVC's
        // C4268 diagnostic for constexpr aggregate variable templates with
        // lambda initializers. No per-job allocation or initialization guard.
        template<class T> static const operations* local_ops() noexcept {
            static constexpr operations table(&invoke_local<T>, &destroy_local<T>, &move_local<T>);
            return &table;
        }
        template<class T> static const operations* heap_ops() noexcept {
            static constexpr operations table(&invoke_heap<T>, &destroy_heap<T>, &move_heap<T>);
            return &table;
        }
        void move_from(inline_job& other) noexcept {
            if ((ops_ = std::exchange(other.ops_, nullptr)))
                ops_->move(storage_, other.storage_);
        }
        alignas(std::max_align_t) std::byte storage_[storage_size];
        const operations* ops_ = nullptr;
    };
}
