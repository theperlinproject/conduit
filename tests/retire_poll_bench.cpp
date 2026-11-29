#include "common/retire_queue.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>
using namespace conduit;
int main() {
    retire_queue queue;
    constexpr uint32_t batches = 12000, polls = 5000;
    uint32_t released = 0;
    for (uint32_t i = 1; i <= batches; ++i) {
        queue_serials serial{};
        serial[0] = i;
        queue.push(serial, [&] { ++released; });
    }
    queue_serials stalled{};
    queue.collect(stalled);
    std::vector<double> times;
    for (int trial = 0; trial < 5; ++trial) {
        const auto begin = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < polls; ++i) queue.collect(stalled);
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    }
    if (released != 0 || queue.pending() != batches) return 1;
    // New work with identical completion values must invalidate the poll cache.
    queue.push(stalled, [&] { ++released; });
    queue.collect(stalled);
    if (released != 1 || queue.pending() != batches) return 2;
    queue.defer([&] { ++released; });
    queue.seal(stalled);
    queue.collect(stalled);
    if (released != 2) return 3;
    queue.flush_all();
    if (released != batches + 2 || queue.pending() != 0) return 4;
    std::sort(times.begin(),times.end());
    std::printf("%u outstanding batches, %u unchanged polls, median %.4f ms (5 trials), all %u callbacks released exactly once\n",batches,polls,times[2],released);
}
