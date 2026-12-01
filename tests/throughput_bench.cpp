#include "common/counters.hpp"
#include "common/snapshot_pool.hpp"
#include "gles/gl_thread.hpp"
#include <conduit/types.hpp>
#ifndef CONDUIT_PRIOR_PASS
#include "common/group_entry_lookup.hpp"
#endif
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <vector>

// Count ordinary allocations on the producer only, not the driver/worker.
// This is a standalone CPU benchmark; it does not override the library allocator.
namespace { thread_local bool tracking = false; thread_local size_t allocations = 0; }
void* operator new(size_t n) {
    if (tracking) ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }

using namespace conduit;
using clock_type = std::chrono::steady_clock;
static double millis(clock_type::time_point t) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t).count();
}
int main() {
    constexpr size_t upload_count = 200000;
    detail::snapshot_pool pool;
    std::array<uint8_t, 4096> data{};
    uint64_t checksum = 0;
    { auto warm = pool.copy(data.data(), data.size()); }
    auto t = clock_type::now();
    allocations = 0; tracking = true;
    for (size_t i = 0; i < upload_count; ++i) {
        data[0] = static_cast<uint8_t>(i);
#ifdef CONDUIT_PRIOR_PASS
        auto copy = pool.copy(data.data(), 1024 + i % 3073);
#else
        auto copy = pool.copy_unique(data.data(), 1024 + i % 3073);
#endif
        checksum += copy->data()[0] + copy->size();
    }
    tracking = false;
    std::printf("snapshot_ms %.3f allocations %zu checksum %llu\n", millis(t), allocations,
                static_cast<unsigned long long>(checksum));
    gles::gl_thread worker;
    worker.start();
    uint64_t sum = 0;
    const auto enqueue = [&](size_t count) {
        for (size_t i = 0; i < count; ++i) {
            std::array<uint64_t, 4> payload{i, i+1, i+2, i+3};
            worker.post([payload, &sum] { sum += payload[0] + payload[3]; });
        }
        worker.call([] {});
    };
    for (int i = 0; i < 4; ++i) enqueue(4096);
    sum = 0;
    t = clock_type::now(); allocations = 0; tracking = true;
    for (int i = 0; i < 40; ++i) enqueue(4096);
    tracking = false;
    std::printf("worker_ms %.3f allocations %zu checksum %llu\n", millis(t), allocations,
                static_cast<unsigned long long>(sum));
    worker.stop();
    std::vector<bind_group_entry> entries(32);
    std::vector<uint32_t> queries(5000000);
    std::mt19937 rng(421);
    for (size_t i = 0; i < entries.size(); ++i) { entries[i].binding = static_cast<uint32_t>(i); entries[i].buffer.offset = i+1; }
    for (auto& q : queries) q = rng() % 40;
#ifndef CONDUIT_PRIOR_PASS
    detail::group_entry_lookup lookup; lookup.assign(entries);
#endif
    checksum = 0; t = clock_type::now();
    for (uint32_t q : queries) {
#ifdef CONDUIT_PRIOR_PASS
        const bind_group_entry* e = nullptr;
        for (const auto& candidate : entries) if (candidate.binding == q && !candidate.array_index) { e = &candidate; break; }
#else
        const auto* e = lookup.find(entries, q);
#endif
        if (e) checksum += e->buffer.offset;
    }
    std::printf("descriptor_ms %.3f checksum %llu\n", millis(t), static_cast<unsigned long long>(checksum));
    device_counters counters;
    std::array<list_counters, 32> lists;
    for (auto& c : lists) c = {rng()%100, rng()%100, rng()%100, rng()%100, rng()%100, rng()%100};
    t = clock_type::now();
    for (int i = 0; i < 100000; ++i) {
#ifdef CONDUIT_PRIOR_PASS
        for (const auto& c : lists) counters.add(c);
#else
        list_counters total;
        for (const auto& c : lists) total += c;
        counters.add(total);
#endif
        counters.count_submit();
    }
    std::printf("counter_ms %.3f checksum %llu\n", millis(t),
                static_cast<unsigned long long>(counters.draws.load() + counters.dispatches.load() +
                counters.indirect.load() + counters.barriers.load() + counters.pipeline_binds.load() +
                counters.group_binds.load() + counters.submits.load()));
}
