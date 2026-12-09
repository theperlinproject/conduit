#include "common/sampler_table_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
struct collision_hash {
    uint64_t operator()(std::span<const uint32_t>) const { return 7; }
};
template<class Hash>
void compare(unsigned iterations, unsigned keyCount) {
    conduit::detail::sampler_table_cache<Hash> cache;
    struct reference { int index; uint32_t offset, refs; };
    std::map<std::vector<uint32_t>, reference> expected;
    std::map<uint32_t, uint32_t> allocated;
    std::vector<std::vector<uint32_t>> live;
    uint32_t next = 0;
    unsigned creates = 0, destroys = 0;
    std::mt19937 rng(482372);
    for (unsigned i = 0; i < iterations; ++i) {
        if (!live.empty() && rng() % 2 == 0) {
            const size_t at = rng() % live.size();
            const auto key = live[at];
            auto ref = expected.find(key);
            CHECK(ref != expected.end());
            const bool last = ref->second.refs == 1;
            bool freed = false;
            cache.release(ref->second.index, [&](uint32_t offset, uint32_t count) {
                CHECK(last && !freed && offset == ref->second.offset && count == key.size());
                CHECK(allocated.erase(offset) == 1);
                freed = true; ++destroys;
            });
            CHECK(last == freed);
            if (--ref->second.refs == 0) expected.erase(ref);
            if (at != live.size() - 1) live[at] = std::move(live.back());
            live.pop_back();
        } else {
            const uint32_t k = rng() % keyCount;
            std::vector<uint32_t> key{k % 5, k / 5};
            if (k & 1) key.push_back(k);
            auto ref = expected.find(key);
            const bool hit = ref != expected.end();
            const bool fail = !hit && i % 17 == 0;
            bool created = false;
            uint32_t offset = 0;
            const int index = cache.acquire(key, offset, [&](uint32_t& at) {
                CHECK(!hit && !created);
                if (fail) return false;
                created = true; ++creates;
                at = next; next += static_cast<uint32_t>(key.size());
                CHECK(allocated.emplace(at, key.size()).second);
                return true;
            });
            if (fail) { CHECK(index == -1 && !created); continue; }
            CHECK(index >= 0);
            if (hit) {
                CHECK(!created && ref->second.index == index && ref->second.offset == offset);
                ++ref->second.refs;
            } else {
                CHECK(created);
                expected.emplace(key, reference{index, offset, 1});
            }
            live.push_back(std::move(key));
        }
        CHECK(allocated.size() == expected.size());
    }
    for (const auto& [key, ref] : expected) {
        for (uint32_t i = 0; i < ref.refs; ++i) {
            cache.release(ref.index, [&](uint32_t offset, uint32_t count) {
                CHECK(i + 1 == ref.refs && count == key.size());
                CHECK(allocated.erase(offset) == 1); ++destroys;
            });
        }
    }
    CHECK(allocated.empty() && creates == destroys);
    cache.release(-1, [](uint32_t, uint32_t) { std::abort(); });
    std::printf("%u operations, %u descriptor allocations and releases\n", iterations, creates);
}
int main() {
    compare<conduit::detail::sampler_key_hash>(100000, 1024);
    compare<collision_hash>(20000, 64);
}
