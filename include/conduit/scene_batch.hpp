#pragma once

#include <conduit/submission.hpp>
#include <array>

namespace conduit {
    // Jobs borrow immutable inputs until record returns. Schedule expensive
    // lists first but always expose them in the order supplied by the caller.
    class scene_batch {
    public:
        static constexpr size_t capacity = 12;

        bool add(recording_job job, size_t cost) noexcept {
            if (!job.record || count == capacity)
                return false;
            size_t pos = count;
            while (pos && costs[pos - 1] < cost) {
                costs[pos] = costs[pos - 1];
                jobs[pos] = jobs[pos - 1];
                indices[pos] = indices[pos - 1];
                --pos;
            }
            jobs[pos] = job;
            costs[pos] = cost;
            indices[pos] = count++;
            return true;
        }

        // Empty on any allocation failure. The owner retains responsibility
        // for barriers, interleaved serial work and a single ordered submit.
        template<class Dispatch>
        std::span<command_list* const> record(Dispatch&& dispatch) {
            if (!count)
                return {};
            const auto lists = dispatch(std::span<const recording_job>(jobs).first(count));
            if (lists.size() != count)
                return {};
            for (size_t i = 0; i < count; ++i) {
                if (!lists[i])
                    return {};
                ordered[indices[i]] = lists[i];
            }
            return std::span(ordered).first(count);
        }

    private:
        size_t count = 0;
        std::array<recording_job, capacity> jobs{};
        std::array<size_t, capacity> costs{}, indices{};
        std::array<command_list*, capacity> ordered{};
    };
}
