#ifdef NDEBUG
#undef NDEBUG
#endif
#include "common/counters.hpp"
#include "common/group_entry_lookup.hpp"
#include "common/inline_job.hpp"
#include "common/retire_queue.hpp"
#include "common/snapshot_pool.hpp"
#include "common/upload_pages.hpp"
#include "gles/gl_thread.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace conduit;
using namespace conduit::detail;

namespace {
    void jobs_and_uploads() {
        unsigned called = 0;
        inline_job small([p = std::make_unique<unsigned>(7), &called] { called += *p; });
        inline_job moved(std::move(small));
        assert(!small && moved);
        moved();
        moved.reset();
        assert(called == 7 && !moved);
        struct alignas(128) large_capture {
            std::array<unsigned, 256> data{};
            unsigned* out;
            void operator()() { *out += data[255]; }
        };
        large_capture large{};
        large.data[255] = 9; large.out = &called;
        moved = inline_job(large);
        inline_job heap(std::move(moved));
        heap(); heap.reset();
        assert(called == 16);
        struct throwing_move {
            unsigned* count;
            explicit throwing_move(unsigned* p) : count(p) {}
            throwing_move(const throwing_move&) = default;
            throwing_move(throwing_move&& o) noexcept(false) : count(o.count) {}
            void operator()() { ++*count; }
        };
        inline_job non_nothrow(throwing_move{&called});
        moved = std::move(non_nothrow); moved(); moved.reset();
        assert(called == 17);

        snapshot_pool pool(8192, 2);
        std::array<uint8_t, 4096> input{};
        auto first = pool.copy_unique(input.data(), 17);
        auto second = pool.copy_unique(input.data(), 33);
        first.reset(); second.reset();
        auto bigger = pool.copy_unique(input.data(), 1500);
        auto* address = bigger->data();
        assert(bigger->capacity == 2048);
        bigger.reset();
        auto reused = pool.copy_unique(input.data(), 1900);
        assert(reused->data() == address && reused->size() == 1900);
        reused.reset();
        gles::gl_thread worker;
        worker.start();
        // Exercise real ownership transfers, source mutation after queueing,
        // multiple producer threads, and large-capture fallback jobs.
        std::array<unsigned, 4> seen{};
        std::array<std::thread, 4> producers;
        for (unsigned t = 0; t < producers.size(); ++t) {
            producers[t] = std::thread([&, t] {
                std::array<uint8_t, 256> src{};
                for (unsigned i = 0; i < 5000; ++i) {
                    src.fill(static_cast<uint8_t>(i));
                    auto snapshot = pool.copy_unique(src.data(), src.size());
                    worker.post([&, t, i, snapshot = std::move(snapshot)] {
                        assert(seen[t]++ == i);
                        for (size_t j = 0; j < snapshot->size(); ++j)
                            assert(snapshot->data()[j] == static_cast<uint8_t>(i));
                    });
                    src.fill(255);
                }
            });
        }
        for (auto& p : producers) p.join();
        worker.call([&] { for (auto n : seen) assert(n == 5000); });
        try { worker.call([]() -> void { throw std::runtime_error("test"); }); assert(false); }
        catch (const std::runtime_error&) {}
        worker.stop();
        worker.start();
        assert(worker.call([] { return std::make_unique<int>(42); }) != nullptr);
        worker.stop();
        snapshot_pool::lease late;
        { snapshot_pool dying; late = dying.copy_unique(input.data(), input.size()); }
        assert(late->size() == input.size()); late.reset();
        std::puts("20,000 queued move-only uploads, fallback captures, pool growth, late release and worker restart passed");
    }
    void pages() {
        upload_pages planner(1024);
        std::mt19937 rng(8127);
        std::vector<uint64_t> capacities;
        for (unsigned frame = 0; frame < 600; ++frame) {
            planner.begin_stream();
            std::vector<uint64_t> used(capacities.size(), 0);
            const unsigned count = 30 + rng() % 150;
            for (unsigned i = 0; i < count; ++i) {
                const uint64_t bytes = 1 + rng() % 2300, align = 1ull << (rng() % 9);
                auto range = planner.allocate(bytes, align);
                if (range.page >= capacities.size()) {
                    assert(range.page == capacities.size() && range.reset_store);
                    capacities.push_back(0); used.push_back(0);
                }
                if (range.reset_store) {
                    assert(!used[range.page]); // no earlier range in this stream is invalidated
                    capacities[range.page] = range.capacity;
                }
                assert(range.capacity == capacities[range.page]);
                assert(range.offset % align == 0 && range.offset >= used[range.page]);
                assert(range.offset + bytes <= range.capacity);
                used[range.page] = range.offset + bytes;
            }
        }
        // No new pages when the same steady workload is repeated after warmup.
        upload_pages steady(1024);
        for (unsigned frame = 0; frame < 50; ++frame) {
            steady.begin_stream();
            for (unsigned i = 0; i < 100; ++i) steady.allocate(128, 256);
        }
        const size_t warm = steady.page_count();
        for (unsigned frame = 0; frame < 100; ++frame) {
            steady.begin_stream();
            for (unsigned i = 0; i < 100; ++i) steady.allocate(128, 256);
        }
        assert(steady.page_count() == warm);
        std::puts("Randomized multi-page uniform allocations preserve every live range; steady streams reuse pages");
    }
    void lookup_and_poll() {
        std::mt19937 rng(45);
        std::vector<bind_group_entry> entries;
        group_entry_lookup lookup;
        for (unsigned n = 0; n < 1500; ++n) {
            entries.resize(rng() % 90);
            for (auto& e : entries) { e.binding = rng() % 50; e.array_index = rng() % 3; }
            lookup.assign(entries);
            for (uint32_t binding = 0; binding < 55; ++binding) {
                const bind_group_entry* expected = nullptr;
                for (const auto& e : entries) if (e.binding == binding && !e.array_index) { expected = &e; break; }
                assert(lookup.find(entries, binding) == expected);
            }
        }
        retire_queue retirement;
        unsigned polls = 0, released = 0;
        const auto query = [&] { ++polls; return queue_serials{10, 10, 10}; };
        for (int i = 0; i < 10000; ++i) retirement.collect_if_pending(query);
        assert(!polls);
        retirement.defer([&] { ++released; });
        retirement.collect_if_pending(query);
        assert(!polls && !released);
        retirement.seal({5, 2, 7});
        retirement.collect_if_pending(query);
        assert(polls == 1 && released == 1);
        retirement.collect_if_pending(query);
        assert(polls == 1);
        list_counters a{1, 2, 3, 4, 5, 6}, b{6, 5, 4, 3, 2, 1};
        a += b;
        device_counters counters;
        counters.add(a);
        assert(counters.draws == 7 && counters.dispatches == 7 && counters.indirect == 7 &&
            counters.barriers == 7 && counters.pipeline_binds == 7 && counters.group_binds == 7);
        std::puts("82,500 descriptor lookups, sealed-only fence polls and batched counters passed");
    }
}
int main() { jobs_and_uploads(); pages(); lookup_and_poll(); }
