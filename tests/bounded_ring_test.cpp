#include "common/bounded_ring.hpp"
#include "common/command_state.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
int main() {
    using conduit::detail::reserve_bounded;
    std::atomic<uint32_t> used{0}; uint32_t at = 99;
    CHECK(reserve_bounded(used, 10, 7, at) && at == 0);
    CHECK(!reserve_bounded(used, 10, 4, at) && at == 0 && used == 7);
    CHECK(reserve_bounded(used, 10, 3, at) && at == 7 && used == 10);
    CHECK(!reserve_bounded(used, 10, UINT32_MAX, at) && used == 10);
    used = UINT32_MAX - 1;
    CHECK(!reserve_bounded(used, UINT32_MAX, 2, at));
    CHECK(reserve_bounded(used, UINT32_MAX, 1, at) && at == UINT32_MAX - 1);
    CHECK(!reserve_bounded(used, UINT32_MAX, 1, at) && used == UINT32_MAX);
    used = 0;
    constexpr uint32_t capacity = 200000;
    std::array<std::thread, 8> threads;
    std::array<std::vector<std::pair<uint32_t,uint32_t>>, 8> ranges;
    for (unsigned t = 0; t < threads.size(); ++t) threads[t] = std::thread([&, t] {
        std::mt19937 rng(123 + t);
        for (unsigned i = 0; i < 40000; ++i) {
            uint32_t n = rng() % 12 + 1, offset;
            if (reserve_bounded(used, capacity, n, offset)) ranges[t].emplace_back(offset, n);
        }
    });
    for (auto& t : threads) t.join();
    std::vector<std::pair<uint32_t,uint32_t>> ordered;
    for (auto& v : ranges) ordered.insert(ordered.end(), v.begin(), v.end());
    std::sort(ordered.begin(), ordered.end());
    uint32_t end = 0;
    for (auto [start, count] : ordered) { CHECK(start == end); end += count; }
    CHECK(end == used && used == capacity);
    std::printf("320000 concurrent reservations; %zu successful, no overlaps or lost capacity\n", ordered.size());
    std::mt19937 rng(9371);
    for (uint32_t i = 0; i < 100000; ++i) {
        const uint32_t mask = i == 0 ? UINT32_MAX : i == 1 ? 0x80000000u : rng();
        uint32_t seen = 0, last = 0;
        conduit::detail::for_each_dirty_run(mask, [&](uint32_t first, uint32_t count) {
            CHECK(first >= last && count && first + count <= 32);
            if (seen) CHECK(first > last);
            for (uint32_t j = first; j < first + count; ++j) { CHECK(!(seen & (1u << j))); seen |= 1u << j; }
            last = first + count;
        });
        CHECK(seen == mask);
    }
    std::puts("100000 exact contiguous dirty-mask comparisons passed");
}
