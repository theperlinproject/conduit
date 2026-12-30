#pragma once
#include <conduit/types.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <stdexcept>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <type_traits>
#include <vector>

namespace conduit {
    // slots live in pages that never move, each twice the size of the one before: get() is lock free, alloc and
    // free take a mutex
    template <class Tag, class T> class handle_pool {
    public:
        using h = handle<Tag>;

        handle_pool() {
            for (auto& page : pages_)
                page.store(nullptr, std::memory_order_relaxed);
        }
        ~handle_pool() {
            for (auto& page : pages_)
                delete[] page.load(std::memory_order_relaxed);
        }
        handle_pool(const handle_pool&) = delete;
        handle_pool& operator=(const handle_pool&) = delete;

        h alloc(T value) {
            std::lock_guard lock(mutex_);
            uint32_t index;
            if (!free_list_.empty()) {
                index = free_list_.back();
                free_list_.pop_back();
            } else {
                if (next_ >= max_slots)
                    throw std::length_error("conduit handle pool exhausted");
                index = next_;
                const place at = place_of(index);
                if (!pages_[at.page].load(std::memory_order_relaxed))
                    pages_[at.page].store(new handle_pool::slot[size_of(at.page)], std::memory_order_release);
                ++next_;
            }
            handle_pool::slot& slot = slot_at(index);
            slot.value = std::move(value);
            const uint32_t generation = slot.status.load(std::memory_order_relaxed) & generation_mask;
            slot.status.store(alive_bit | generation, std::memory_order_release);
            live_++;
            return h{(generation << 24) | (index + 1)};
        }

        T* get(h handle) const {
            auto* entry = lookup(handle);
            return entry ? &entry->value : nullptr;
        }

        bool free(h handle, T* out = nullptr) {
            std::lock_guard lock(mutex_);
            auto* entry = lookup(handle);
            if (!entry)
                return false;
            if (out)
                *out = std::move(entry->value);
            release_slot(handle, *entry);
            return true;
        }

        // Capture only the cleanup data while locked. Heap and sampler operations
        // belong outside the pool lock. Bound each hold for concurrent recorders.
        template <class Capture> uint32_t free_many(std::span<const h> handles, Capture capture) {
            uint32_t count = 0;
            while (!handles.empty()) {
                const auto batch = handles.first((std::min)(size_t{64}, handles.size()));
                std::lock_guard lock(mutex_);
                for (h handle : batch) {
                    if (auto* entry = lookup(handle)) {
                        capture(std::as_const(entry->value));
                        release_slot(handle, *entry);
                        ++count;
                    }
                }
                handles = handles.subspan(batch.size());
            }
            return count;
        }

        uint32_t free_many(std::span<const h> handles) {
            return free_many(handles, [](const T&) {});
        }

        template <class Next> uint32_t free_chain(h head, Next next) {
            uint32_t count = 0;
            while (head) {
                std::lock_guard lock(mutex_);
                for (unsigned i = 0; i < 64 && head; ++i) {
                    auto* entry = lookup(head);
                    if (!entry)
                        return count;
                    const h successor = next(std::as_const(entry->value));
                    release_slot(head, *entry);
                    head = successor;
                    ++count;
                }
            }
            return count;
        }

        uint32_t live() const {
            std::lock_guard lock(mutex_);
            return live_;
        }

        template <class Fn> void for_each(Fn&& fn) const {
            std::lock_guard lock(mutex_);
            for (uint32_t base = 0, p = 0; base < next_; base += size_of(p++)) {
                slot* page = pages_[p].load(std::memory_order_relaxed);
                const uint32_t count = (std::min)(next_ - base, size_of(p));
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t status = page[i].status.load(std::memory_order_relaxed);
                    if (status & alive_bit)
                        fn(h{((status & generation_mask) << 24) | (base + i + 1)}, page[i].value);
                }
            }
        }

    private:
        static constexpr uint32_t first_page = 64;
        static constexpr uint32_t max_slots = 0xFFFFFF; // what the index bits of a handle can name
        static constexpr uint32_t max_pages = std::bit_width((max_slots - 1 + first_page) / first_page);

        struct place {
            uint32_t page, offset;
        };
        static constexpr uint32_t size_of(uint32_t page) { return first_page << page; }
        static constexpr place place_of(uint32_t index) {
            const uint32_t at = index + first_page;
            const int zeros = std::countl_zero(at);
            return {static_cast<uint32_t>(std::countl_zero(first_page) - zeros), at ^ (0x80000000u >> zeros)};
        }

        static constexpr uint32_t generation_mask = 0xffu;
        static constexpr uint32_t alive_bit = 0x100u;
        struct slot {
            T value{};
            std::atomic<uint32_t> status{1};
        };

        slot& slot_at(uint32_t index) const {
            const place at = place_of(index);
            return pages_[at.page].load(std::memory_order_relaxed)[at.offset];
        }

        slot* lookup(h handle) const {
            if (!handle.index())
                return nullptr;
            const place at = place_of(handle.index() - 1);
            handle_pool::slot* page = pages_[at.page].load(std::memory_order_acquire);
            if (!page)
                return nullptr;
            handle_pool::slot& slot = page[at.offset];
            if (slot.status.load(std::memory_order_acquire) != (alive_bit | handle.generation()))
                return nullptr;
            return &slot;
        }

        // Caller holds mutex_ and has checked this generation.
        void release_slot(h handle, slot& entry) {
            // The next allocation replaces the complete value before publishing
            // the new generation. Only owning records need destruction here.
            if constexpr (!std::is_trivially_copyable_v<T> || !std::is_trivially_default_constructible_v<T>)
                entry.value = T{};
            entry.status.store((handle.generation() + 1) & generation_mask, std::memory_order_release);
            free_list_.push_back(handle.index() - 1);
            --live_;
        }

        mutable std::mutex mutex_;
        std::atomic<slot*> pages_[max_pages];
        std::vector<uint32_t> free_list_;
        uint32_t next_ = 0;
        uint32_t live_ = 0;
    };
}
