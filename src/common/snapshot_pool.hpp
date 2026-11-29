#pragma once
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
        explicit snapshot_pool(size_t budget = 32u << 20, size_t slots = 8)
            : state_(std::make_shared<state>(budget, slots)) {}
        std::shared_ptr<const snapshot> copy(const uint8_t* source, size_t length) {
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
                out->bytes.reset(new uint8_t[length]);
                out->capacity = length;
            }
            out->length = length;
            if (length) std::memcpy(out->bytes.get(), source, length);
            return std::shared_ptr<const snapshot>(out.release(), [weak = std::weak_ptr<state>(state_)](const snapshot* ptr) noexcept {
                std::unique_ptr<snapshot> owned(const_cast<snapshot*>(ptr));
                if (auto s = weak.lock()) {
                    std::lock_guard lock(s->mutex);
                    if (s->idle.size() < s->slots && owned->capacity <= s->budget - s->retained) {
                        s->retained += owned->capacity;
                        s->idle.push_back(std::move(owned));
                    }
                }
            });
        }
    };
}
