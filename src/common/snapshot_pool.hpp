#pragma once
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace conduit::detail {
    // Immutable CPU snapshots are required by deferred uploads. Recycle their
    // allocation only when the queued consumer has released its last reference.
    class snapshot_pool {
    public:
        struct snapshot {
            std::unique_ptr<uint8_t[]> bytes;
            size_t length = 0, capacity = 0;
            const uint8_t* data() const { return bytes.get(); }
            size_t size() const { return length; }
        };
    private:
        struct state {
            std::mutex mutex;
            std::vector<std::unique_ptr<snapshot>> idle;
            size_t retained = 0;
            const size_t budget, slots;
            state(size_t budget, size_t slots) : budget(budget), slots(slots) { idle.reserve(slots); }
        };
        std::shared_ptr<state> state_;
    public:
        struct recycler {
            std::weak_ptr<state> weak;
            void operator()(const snapshot* ptr) const noexcept {
                std::unique_ptr<snapshot> owned(const_cast<snapshot*>(ptr));
                if (auto s = weak.lock()) {
                    std::lock_guard lock(s->mutex);
                    if (s->slots == 0 || owned->capacity > s->budget)
                        return;
                    // A pool full of small buffers should not permanently miss on larger uploads.
                    // Prefer retaining a larger reusable allocation; drop smaller idle ones only
                    // when necessary, never an upload still in use.
                    while (!s->idle.empty() && (s->idle.size() >= s->slots ||
                           owned->capacity > s->budget - s->retained)) {
                        auto smallest = std::min_element(s->idle.begin(), s->idle.end(),
                            [](const auto& a, const auto& b) { return a->capacity < b->capacity; });
                        if ((*smallest)->capacity >= owned->capacity)
                            return;
                        s->retained -= (*smallest)->capacity;
                        if (smallest != s->idle.end() - 1)
                            *smallest = std::move(s->idle.back());
                        s->idle.pop_back();
                    }
                    s->retained += owned->capacity;
                    s->idle.push_back(std::move(owned));
                }
            }
        };
        using lease = std::unique_ptr<const snapshot, recycler>;
        explicit snapshot_pool(size_t budget = 32u << 20, size_t slots = 8)
            : state_(std::make_shared<state>(budget, slots)) {}
        lease copy_unique(const uint8_t* source, size_t length) {
            std::unique_ptr<snapshot> out;
            {
                std::lock_guard lock(state_->mutex);
                size_t best = state_->idle.size();
                for (size_t i = 0; i < state_->idle.size(); ++i) {
                    const size_t cap = state_->idle[i]->capacity;
                    if (cap >= length && (best == state_->idle.size() || cap < state_->idle[best]->capacity)) best = i;
                }
                if (best != state_->idle.size()) {
                    out = std::move(state_->idle[best]);
                    state_->retained -= out->capacity;
                    if (best + 1 != state_->idle.size()) state_->idle[best] = std::move(state_->idle.back());
                    state_->idle.pop_back();
                }
            }
            if (!out) {
                out = std::make_unique<snapshot>();
                // Size classes avoid a reallocation for small changes in upload size.
                // Large one-off requests are exact-sized and never inflate a small pool.
                const size_t capacity = length <= (1u << 20) && length <= state_->budget
                    ? std::min(state_->budget, std::bit_ceil(std::max(size_t{256}, length))) : length;
                out->bytes.reset(new uint8_t[capacity]);
                out->capacity = capacity;
            }
            out->length = length;
            if (length) std::memcpy(out->bytes.get(), source, length);
            return lease(out.release(), recycler{state_});
        }
        // Compatibility for callers that really need shared ownership. The GLES
        // queue has one consumer and uses the allocation-free unique lease.
        std::shared_ptr<const snapshot> copy(const uint8_t* source, size_t length) {
            return std::shared_ptr<const snapshot>(copy_unique(source, length));
        }
    };
}
