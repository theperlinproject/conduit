#pragma once
#include <conduit/device.hpp>
#include <limits>

namespace conduit {
    // Whole-resource hazards. Ownership/layout changes count as writes. The
    // scheduler infers fence dependencies, NOT native resource barriers.
    enum class queue_access : uint8_t { read, write };
    struct queue_resource_use {
        uint64_t resource = 0;
        queue_access access = queue_access::read;
    };
    constexpr uint64_t queue_resource(buffer_handle h) {
        return h.value;
    }
    constexpr uint64_t queue_resource(texture_handle h) {
        return h ? (uint64_t{1} << 32) | h.value : 0;
    }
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
        std::span<const queue_graph_step> steps() const { return schedule_; }
        // Each fence has exactly one producer queue; value is last enqueued
        // value. A cross-queue producer requires a fence. Each provided active
        // timeline also signals its last node, for external lifetime tracking.
        // Invalid input is rejected before the first submit.
        bool submit(device& dev, std::span<const queue_graph_node> nodes, std::array<fence_op, queue_count>& timelines);

    private:
        struct cached_node {
            size_t uses, after;
            queue_type queue;
            bool swapchain;
        };
        // submit() may promote at most one signal per lane.
        std::array<size_t, queue_count> promoted_{};
        size_t promoted_count_ = 0;
        unsigned retry_ = 0;
        bool serial_ = false;
        std::vector<cached_node> topology_;
        std::vector<queue_resource_use> uses_;
        std::vector<size_t> edges_;
        bool compile_mixed(std::span<const queue_graph_node> nodes);
        bool matches(std::span<const queue_graph_node> nodes) const;
        void remember(std::span<const queue_graph_node> nodes);
        struct history {
            size_t writer = 0;
            std::array<size_t, queue_count> readers{};
        };
        struct overflow_slot {
            uint64_t key = 0;
            size_t generation = 0;
            history state;
        };
        history& overflow(uint64_t resource);
        std::vector<overflow_slot> overflow_history_, direct_;
        size_t generation_ = 0, occupied_ = 0;
        std::vector<queue_graph_step> schedule_;
        std::vector<std::array<size_t, queue_count>> ancestry_;
        std::vector<uint64_t> signal_values_;
        std::vector<command_list*> command_scratch_;
    };
}
