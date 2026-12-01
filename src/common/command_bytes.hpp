#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace conduit::detail {
    // Private byte-packed stream. Reserve once per command; never zero spare bytes.
    // Copy support is required by the GL worker's std::function wrapper. Normal
    // submission moves the backing allocation into the job.
    class command_bytes {
    public:
        command_bytes() = default;
        command_bytes(const command_bytes& other) {
            if (other.size_) {
                data_.reset(new uint8_t[other.size_]);
                std::memcpy(data_.get(), other.data(), other.size_);
                size_ = capacity_ = other.size_;
            }
        }
        command_bytes& operator=(const command_bytes& other) {
            if (this != &other) {
                command_bytes copy(other);
                swap(copy);
            }
            return *this;
        }
        command_bytes(command_bytes&& other) noexcept { swap(other); }
        command_bytes& operator=(command_bytes&& other) noexcept {
            if (this != &other) {
                command_bytes moved(std::move(other));
                swap(moved);
            }
            return *this;
        }
        void swap(command_bytes& other) noexcept {
            data_.swap(other.data_);
            std::swap(size_, other.size_);
            std::swap(capacity_, other.capacity_);
        }
        void clear() noexcept { size_ = 0; }
        size_t size() const noexcept { return size_; }
        size_t capacity() const noexcept { return capacity_; }
        const uint8_t* data() const noexcept { return data_.get(); }
        template <class Header, class Payload>
        void append(const Header& header, const Payload& payload, const void* extra = nullptr, size_t bytes = 0) {
            static_assert(std::is_trivially_copyable_v<Header> && std::is_trivially_copyable_v<Payload>);
            constexpr size_t fixed = sizeof(Header) + sizeof(Payload);
            constexpr size_t max = (std::numeric_limits<size_t>::max)();
            if (bytes > max - fixed || size_ > max - fixed - bytes)
                throw std::length_error("conduit command stream too large");
            const size_t next = size_ + fixed + bytes;
            if (next > capacity_)
                grow(next);
            uint8_t* dst = data_.get() + size_;
            std::memcpy(dst, &header, sizeof(Header));
            std::memcpy(dst + sizeof(Header), &payload, sizeof(Payload));
            if (bytes)
                std::memcpy(dst + fixed, extra, bytes);
            size_ = next;
        }
        // Caller verifies the last record type/size. Copy avoids unaligned typed pointers.
        template <class Payload, class Mutator> bool patch_tail(Mutator&& mutate) {
            static_assert(std::is_trivially_copyable_v<Payload>);
            if (size_ < sizeof(Payload))
                return false;
            Payload value;
            uint8_t* tail = data_.get() + size_ - sizeof(Payload);
            std::memcpy(&value, tail, sizeof(Payload));
            if (!mutate(value))
                return false;
            std::memcpy(tail, &value, sizeof(Payload));
            return true;
        }
    private:
        void grow(size_t required) {
            constexpr size_t max = (std::numeric_limits<size_t>::max)();
            const size_t geometric = capacity_ <= max / 2 ? capacity_ * 2 : max;
            const size_t next = (std::max)(required, (std::max)(size_t{4096}, geometric));
            std::unique_ptr<uint8_t[]> replacement(new uint8_t[next]);
            if (size_)
                std::memcpy(replacement.get(), data_.get(), size_);
            data_.swap(replacement);
            capacity_ = next;
        }
        std::unique_ptr<uint8_t[]> data_;
        size_t size_ = 0, capacity_ = 0;
    };
}
