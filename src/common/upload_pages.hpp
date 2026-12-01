#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace conduit::detail {
    // A transient upload may remain bound across many draws. Never replace a
    // page's backing store once any range from it has been used in this stream.
    // Between streams, appending is safe; wrapping requires a fresh/orphaned store.
    class upload_pages {
    public:
        struct allocation {
            size_t page;
            uint64_t offset, capacity;
            bool reset_store;
        };
        explicit upload_pages(uint64_t minimum_page = 1u << 20) : minimum_(minimum_page) {}
        void begin_stream() noexcept {
            if (++epoch_ == 0) {
                for (auto& p : pages_)
                    p.epoch = 0;
                epoch_ = 1;
            }
        }
        allocation allocate(uint64_t bytes, uint64_t alignment) {
            if (!alignment || !bytes)
                throw std::invalid_argument("invalid transient upload size or alignment");
            if (!pages_.empty()) {
                auto& p = pages_[current_];
                const uint64_t rem = pos_ % alignment;
                const uint64_t pad = rem ? alignment - rem : 0;
                if (pos_ <= p.capacity && pad <= p.capacity - pos_ && bytes <= p.capacity - pos_ - pad) {
                    const uint64_t at = pos_ + pad;
                    pos_ = at + bytes;
                    p.epoch = epoch_;
                    return {current_, at, p.capacity, false};
                }
            }
            // Prefer an idle page large enough for the request. The second
            // choice is the largest idle page, grown only when necessary.
            size_t fit = pages_.size(), grow = pages_.size();
            for (size_t i = 0; i < pages_.size(); ++i) {
                const auto& p = pages_[i];
                if (p.epoch == epoch_)
                    continue;
                if (p.capacity >= bytes && (fit == pages_.size() || p.capacity < pages_[fit].capacity))
                    fit = i;
                if (grow == pages_.size() || p.capacity > pages_[grow].capacity)
                    grow = i;
            }
            current_ = fit != pages_.size() ? fit : grow;
            if (current_ == pages_.size())
                pages_.push_back({0, 0});
            auto& p = pages_[current_];
            p.capacity = (std::max)(p.capacity, (std::max)(minimum_, bytes));
            p.epoch = epoch_;
            pos_ = bytes;
            return {current_, 0, p.capacity, true};
        }
        size_t page_count() const noexcept { return pages_.size(); }
    private:
        struct page { uint64_t capacity, epoch; };
        std::vector<page> pages_;
        uint64_t minimum_, epoch_ = 1, pos_ = 0;
        size_t current_ = 0;
    };
}
