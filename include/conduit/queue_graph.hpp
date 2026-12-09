#pragma once
#include <conduit/device.hpp>
#include <limits>
#include <unordered_map>

namespace conduit {
    // Whole-resource hazards. Ownership/layout changes count as writes. The
    // scheduler infers fence dependencies, NOT native resource barriers.
    enum class queue_access : uint8_t { read, write };
    struct queue_resource_use { uint64_t resource = 0; queue_access access = queue_access::read; };
    constexpr uint64_t queue_resource(buffer_handle h) { return h.value; }
    constexpr uint64_t queue_resource(texture_handle h) { return h ? (uint64_t{1} << 32) | h.value : 0; }
    struct queue_graph_node {
        queue_type queue = queue_type::graphics;
        std::span<command_list* const> lists;
        std::span<const queue_resource_use> uses;
        std::span<const size_t> after; // explicit dependencies on earlier nodes
        bool wait_for_swapchain = false;
    };
    inline constexpr size_t no_queue_node = (std::numeric_limits<size_t>::max)();
    struct queue_graph_step {
        std::array<size_t, queue_count> waits;
        bool signal = false;
    };
    // Reusable planner for pre-recorded jobs in topological order. Preserves
    // per-queue FIFO, merges compatible adjacent submits, and needs no CPU wait.
    // The caller owns native barriers, lifetimes, external dependencies, and
    // graphics fallback recording when dedicated queues are unavailable.
    class queue_graph {
    public:
        bool compile(std::span<const queue_graph_node> nodes);
        std::span<const queue_graph_step> steps() const { return steps_; }
        // Each fence has exactly one producer queue; value is last enqueued
        // value. A cross-queue producer requires a fence. Each provided active
        // timeline also signals its last node, for external lifetime tracking.
        // Invalid input is rejected before the first submit.
        bool submit(device& dev, std::span<const queue_graph_node> nodes,
                    std::array<fence_op, queue_count>& timelines);
    private:
        struct history {
            size_t writer = no_queue_node;
            std::array<size_t, queue_count> readers{no_queue_node, no_queue_node, no_queue_node};
        };
        std::unordered_map<uint64_t, history> history_;
        std::vector<queue_graph_step> steps_;
        std::vector<std::array<size_t, queue_count>> ancestry_;
        std::vector<uint64_t> values_;
        std::vector<command_list*> lists_;
    };
}
