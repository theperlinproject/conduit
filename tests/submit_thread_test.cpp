#include "common/submit_thread.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <vector>

namespace {
    int failures = 0;
    void check(bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "failed: %s\n", what);
            failures++;
        }
    }
}

int main() {
    conduit::detail::submit_thread queue;
    queue.flush();
    check(!queue.running(), "a queue without a thread has nothing to wait for");

    queue.start();
    check(queue.running(), "started");
    std::vector<int> order; // only the worker writes, and flush makes it visible here
    for (int round = 0; round < 50; ++round) {
        for (int i = 0; i < 20; ++i)
            queue.post([&order, n = round * 20 + i] { order.push_back(n); });
        queue.flush();
        check(order.size() == static_cast<size_t>(round + 1) * 20, "flush waits for every job before it");
    }
    bool sorted = true;
    for (size_t i = 0; i < order.size(); ++i)
        sorted &= order[i] == static_cast<int>(i);
    check(sorted, "jobs run in the order they were posted");

    const auto held = std::make_shared<int>(1);
    std::atomic<bool> nested{false};
    queue.post([&, held] {
        queue.flush(); // a job may reach code that flushes
        nested = true;
    });
    queue.flush();
    check(nested, "a flush inside a job returns");
    check(held.use_count() == 1, "a finished job holds nothing");

    std::atomic<int> late{0};
    for (int i = 0; i < 100; ++i)
        queue.post([&] { late++; });
    queue.stop();
    check(late == 100, "stopping runs what was posted");
    check(!queue.running(), "stopped");
    queue.start();
    queue.post([&] { late++; });
    queue.flush();
    check(late == 101, "it can start again");
    return failures ? 1 : 0;
}
