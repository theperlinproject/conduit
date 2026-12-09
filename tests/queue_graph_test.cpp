#include <conduit/conduit.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>

using namespace conduit;
static unsigned errors = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++errors; } } while (false)

static void dependencies() {
    queue_graph graph;
    std::mt19937 random(452);
    constexpr size_t n = 48;
    for (unsigned trial = 0; trial < 3000; ++trial) {
        std::array<std::array<queue_resource_use, 3>, n> uses{};
        std::array<queue_graph_node, n> nodes{};
        for (size_t i = 0; i < n; ++i) {
            for (auto& u : uses[i]) u = {1 + random() % 16, random() % 3 ? queue_access::read : queue_access::write};
            nodes[i].queue = static_cast<queue_type>(random() % queue_count);
            nodes[i].uses = uses[i];
        }
        CHECK(graph.compile(nodes));
        const auto steps = graph.steps();
        // Verify transitive closure covers every conflicting access, including
        // repeated resource uses and same-queue FIFO, not just immediate edges.
        std::array<uint64_t, n> ancestors{};
        std::array<size_t, queue_count> prior{}; prior.fill(no_queue_node);
        for (size_t i = 0; i < n; ++i) {
            const auto add = [&](size_t p) { if (p != no_queue_node) ancestors[i] |= ancestors[p] | (uint64_t{1} << p); };
            const auto q = static_cast<size_t>(nodes[i].queue);
            add(prior[q]); prior[q] = i;
            for (size_t p : steps[i].waits) {
                if (p != no_queue_node) CHECK(p < i && steps[p].signal);
                add(p);
            }
            for (size_t j = 0; j < i; ++j)
                for (const auto& a : uses[j]) for (const auto& b : uses[i])
                    if (a.resource == b.resource && (a.access == queue_access::write || b.access == queue_access::write))
                        CHECK(ancestors[i] & (uint64_t{1} << j));
        }
    }
    // Copy -> compute -> graphics already orders the copy against graphics.
    const queue_resource_use a[] = {{1, queue_access::write}};
    const queue_resource_use ab[] = {{1, queue_access::read}, {2, queue_access::write}};
    const queue_resource_use read[] = {{1, queue_access::read}, {2, queue_access::read}};
    const queue_graph_node chain[] = {{queue_type::copy, {}, a}, {queue_type::compute, {}, ab},
                                      {queue_type::graphics, {}, read}, {queue_type::graphics, {}, read}};
    CHECK(graph.compile(chain));
    CHECK(graph.steps()[1].waits[static_cast<size_t>(queue_type::copy)] == 0);
    CHECK(graph.steps()[2].waits[static_cast<size_t>(queue_type::compute)] == 1);
    CHECK(graph.steps()[2].waits[static_cast<size_t>(queue_type::copy)] == no_queue_node);
    for (auto w : graph.steps()[3].waits) CHECK(w == no_queue_node);
    size_t future = 1;
    std::array<queue_graph_node, 2> invalid{};
    invalid[0].after = std::span(&future, 1);
    CHECK(!graph.compile(invalid) && graph.steps().empty());
}

static void execution() {
    auto inst = create_instance(api::none);
    auto dev = inst->create_device({});
    CHECK(bool(dev)); if (!dev) return;
    buffer_desc desc{}; desc.size = 64; desc.usage = buffer_usage::copy_src | buffer_usage::copy_dst;
    desc.memory = memory_class::gpu_only; desc.cross_queue = true;
    const auto a = dev->create_buffer(desc), b = dev->create_buffer(desc);
    desc.memory = memory_class::readback;
    const auto out = dev->create_buffer(desc);
    std::array<fence_op, queue_count> timelines{};
    for (auto& t : timelines) t.fence = dev->create_fence();
    queue_graph graph;
    for (unsigned frame = 1; frame <= 12; ++frame) {
        dev->begin_frame();
        std::array<command_list*, 5> lists{};
        lists[0] = dev->acquire_command_list(queue_type::copy);
        lists[1] = dev->acquire_command_list(queue_type::graphics);
        lists[2] = dev->acquire_command_list(queue_type::compute);
        lists[3] = dev->acquire_command_list(queue_type::graphics);
        lists[4] = dev->acquire_command_list(queue_type::graphics);
        lists[0]->fill_buffer(a, 0, 64, frame);
        lists[2]->copy_buffer(b, 0, a, 0, 64);
        lists[3]->copy_buffer(out, 0, b, 0, 32);
        lists[4]->copy_buffer(out, 32, b, 32, 32);
        const queue_resource_use fill[] = {{queue_resource(a), queue_access::write}};
        const queue_resource_use compute[] = {{queue_resource(a), queue_access::read}, {queue_resource(b), queue_access::write}};
        const queue_resource_use read[] = {{queue_resource(b), queue_access::read}, {queue_resource(out), queue_access::write}};
        const queue_graph_node nodes[] = {
            {queue_type::copy, {&lists[0], 1}, fill, {}, false},
            {queue_type::graphics, {&lists[1], 1}, {}, {}, false},
            {queue_type::compute, {&lists[2], 1}, compute, {}, false},
            {queue_type::graphics, {&lists[3], 1}, read, {}, false},
            {queue_type::graphics, {&lists[4], 1}, read, {}, false}};
        const auto before = dev->stats().submits;
        auto missing = timelines; missing[2].fence = {};
        CHECK(!graph.submit(*dev, nodes, missing) && dev->stats().submits == before);
        CHECK(graph.submit(*dev, nodes, timelines));
        CHECK(dev->stats().submits - before == 4); // last two graphics nodes fuse
        auto* data = dev->map(out); CHECK(data != nullptr);
        if (data) for (unsigned i = 0; i < 64; i += 4) {
            uint32_t value; std::memcpy(&value, data + i, 4); CHECK(value == frame);
        }
        dev->end_frame();
    }
    dev->wait_idle();
    CHECK(dev->debug_report().empty());
    for (auto t : timelines) dev->destroy(t.fence);
    dev->destroy(a); dev->destroy(b); dev->destroy(out);
}
int main() { dependencies(); execution(); return errors ? 1 : 0; }
