#include "common/command_state.hpp"
#include "common/subresource_states.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

int main() {
    std::mt19937 rng(123954u);
    using conduit::detail::subresource_states;
    for (unsigned size : {1u, 2u, 17u, 128u, 1024u, 4096u}) {
        subresource_states<unsigned> states;
        states.assign(size, 0);
        std::vector<unsigned> expected(size, 0);
        for (int step = 0; step < 20000; ++step) {
            unsigned value = rng() % 7;
            if (rng() % 7 == 0) {
                states.assign(size, value);
                std::fill(expected.begin(), expected.end(), value);
            } else {
                unsigned i = rng() % size;
                states.set(i, value);
                expected[i] = value;
            }
            const bool uniform = std::all_of(expected.begin(), expected.end(), [&](auto v) { return v == expected[0]; });
            const auto actual = states.uniform();
            CHECK(actual.has_value() == uniform);
            if (actual) CHECK(*actual == expected[0]);
            for (unsigned i = 0; i < size; ++i) CHECK(states.get(i) == expected[i]);
            if (step % 17 == 0) {
                const unsigned target = rng() % 7;
                size_t next = 0;
                states.for_each_not(target, [&](size_t at, unsigned before) {
                    while (next < expected.size() && expected[next] == target) ++next;
                    CHECK(next < expected.size() && at == next && before == expected[next]);
                    ++next;
                });
                while (next < expected.size() && expected[next] == target) ++next;
                CHECK(next == expected.size());
                CHECK(states.is_uniform(target) == (uniform && expected[0] == target));
            }
        }
        // Resolve-style restore of a previously mixed texture.
        for (unsigned i = 0; i < size; ++i) states.set(i, i % 3);
        states.assign(size, 5);
        for (unsigned i = 0; i < size; ++i) states.set(i, i % 3);
        for (unsigned i = 0; i < size; ++i) CHECK(states.get(i) == i % 3);
        for (unsigned i = 0; i < size; ++i) states.set(i, 4);
        CHECK(states.uniform() == 4);
    }
    // Sparse divergent mips in a large atlas: exact ordered native barriers.
    subresource_states<unsigned> atlas;
    constexpr unsigned atlasSize = 32768;
    atlas.assign(atlasSize, 0);
    for (unsigned i : {0u, 63u, 64u, 105u, 2048u, atlasSize - 1}) atlas.set(i, 2);
    atlas.set(105, 0);
    const std::vector<size_t> changed{0, 63, 64, 2048, atlasSize - 1};
    std::vector<size_t> found;
    atlas.for_each_not(0, [&](size_t i, unsigned before) { CHECK(before == 2); found.push_back(i); });
    CHECK(found == changed);
    atlas.assign(atlasSize, 0);
    CHECK(atlas.is_uniform(0));
    atlas.for_each_not(0, [&](size_t, unsigned) { CHECK(false); });

    // Replay commands can contain unaligned offsets. Model queued descriptor
    // updates, pipeline-layout changes, and native-state invalidation, with
    // multiple updates before a draw. Static bindings must never be skipped
    // when the whole set is dirty.
    using conduit::detail::group_update;
    std::array<uint32_t, 8> staged{}, expectedOffsets{};
    uint32_t stagedCount = 0, expectedCount = 0, group = 0, nativeGroup = 0;
    uint32_t layout = 0, nativeLayout = 0;
    std::array<uint32_t, 8> nativeOffsets{};
    uint32_t nativeCount = 0;
    bool dirty = true, full = true;
    uint64_t oldVisits = 0, newVisits = 0;
    constexpr unsigned staticBindings = 12, dynamicBindings = 2;
    bool oldDirty = true;
    for (unsigned i = 0; i < 100000; ++i) {
        if (i % 127 == 0) { ++layout; dirty = full = oldDirty = true; }
        if (i % 211 == 0) { nativeGroup = ~0u; dirty = full = oldDirty = true; }
        const uint32_t nextGroup = i % 17 == 0 ? rng() % 5 : group;
        uint32_t n = expectedCount;
        auto wanted = expectedOffsets;
        if (i % 5 == 0) n = rng() % 12;
        if (i % 3 == 0) wanted[rng() % wanted.size()] = rng();
        std::array<uint8_t, 1 + 8 * sizeof(uint32_t)> bytes{};
        const uint32_t clamped = std::min(n, 8u);
        std::memcpy(bytes.data() + 1, wanted.data(), clamped * sizeof(uint32_t));
        const bool changedGroup = group != nextGroup;
        const bool changedOffsets = expectedCount != clamped ||
            !std::equal(wanted.begin(), wanted.begin() + clamped, expectedOffsets.begin());
        const auto update = conduit::detail::update_group_offsets(changedGroup, staged, stagedCount, bytes.data() + 1, n);
        CHECK(update == (changedGroup ? group_update::full : changedOffsets ? group_update::dynamic : group_update::none));
        expectedCount = clamped;
        std::copy_n(wanted.begin(), clamped, expectedOffsets.begin());
        CHECK(stagedCount == expectedCount && std::equal(staged.begin(), staged.begin() + stagedCount, expectedOffsets.begin()));
        group = nextGroup;
        dirty |= update != group_update::none;
        full |= update == group_update::full;
        oldDirty = true; // old replayer visited every binding for every set command
        if (i % 7 == 0) continue;
        if (oldDirty) oldVisits += staticBindings + dynamicBindings;
        if (dirty) {
            if (full) { nativeGroup = group; nativeLayout = layout; }
            nativeOffsets = staged;
            nativeCount = stagedCount;
            newVisits += full ? staticBindings + dynamicBindings : dynamicBindings;
        }
        CHECK(nativeGroup == group && nativeLayout == layout && nativeCount == expectedCount);
        CHECK(std::equal(nativeOffsets.begin(), nativeOffsets.begin() + nativeCount, expectedOffsets.begin()));
        dirty = full = oldDirty = false;
    }
    CHECK(newVisits < oldVisits);
    std::printf("100000 GLES binding replay comparisons: %llu -> %llu simulated binding visits\n",
                static_cast<unsigned long long>(oldVisits), static_cast<unsigned long long>(newVisits));
    // The graphics/compute root spaces survive switching bind points and
    // render pass boundaries, but native invalidation clears both.
    conduit::detail::native_binding_cache<uint32_t, uint32_t> bindings;
    uint32_t actualPso = 0;
    std::array<uint32_t, 2> actualRoots{};
    unsigned oldRootBinds = 0, newRootBinds = 0;
    uint32_t oldRoot = 0;
    bool oldCompute = false;
    for (unsigned i = 0; i < 100000; ++i) {
        if (i % 97 == 0) {
            bindings.reset(); actualPso = 0; actualRoots = {}; oldRoot = 0;
        }
        const bool compute = (i % 11) < 3;
        const uint32_t root = 1 + uint32_t((i / 113) % 3) + unsigned(compute) * 4;
        const uint32_t pso = root * 10 + 1 + uint32_t(i / 9 % 5);
        const bool bindPso = bindings.update_pipeline(pso);
        CHECK(bindPso == (actualPso != pso));
        if (bindPso) actualPso = pso;
        if (bindings.update_root(compute, root)) { actualRoots[compute] = root; ++newRootBinds; }
        if (oldRoot != root || oldCompute != compute) { ++oldRootBinds; oldRoot = root; oldCompute = compute; }
        CHECK(actualPso == pso && actualRoots[compute] == root);
    }
    CHECK(newRootBinds < oldRootBinds);
    std::printf("100000 graphics/compute state comparisons: %u -> %u simulated root bindings\n", oldRootBinds, newRootBinds);
    conduit::detail::root_constant_cache<32> cache;
    std::array<uint32_t, 32> wanted{}, native{};
    unsigned long long fullWords = 0, sentWords = 0;
    for (unsigned step = 0; step < 100000; ++step) {
        const unsigned count = (step / 1000 % 2) ? 12 : 32;
        if (step % 91 == 0) { cache.reset(); native.fill(0xdeadbeef); }
        if (step % 5) wanted[rng() % count] = rng();
        const auto r = cache.update(std::span(wanted).first(count));
        CHECK(r.first <= count && r.count <= count - r.first);
        std::copy_n(wanted.begin() + r.first, r.count, native.begin() + r.first);
        CHECK(std::equal(wanted.begin(), wanted.begin() + count, native.begin()));
        fullWords += count; sentWords += r.count;
    }
    CHECK(sentWords < fullWords);
    std::printf("120000 randomized texture state updates; 100000 root updates: %llu -> %llu DWORDs\n", fullWords, sentWords);
}
