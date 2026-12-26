#pragma once
#include <conduit/device.hpp>

#include <filesystem>
#include <limits>

namespace conduit {
    // A run of indexed commands in a single buffer. Zero stride means tightly packed.
    struct indexed_draw_range {
        buffer_handle args;
        uint64_t offset = 0;
        uint32_t count = 0;
        uint32_t stride = sizeof(draw_indexed_indirect_command);
    };

    constexpr uint32_t indexed_draw_stride(uint32_t stride) {
        return stride ? stride : sizeof(draw_indexed_indirect_command);
    }

    constexpr bool valid_indexed_draw_range(const buffer_desc& buffer, const indexed_draw_range& range) {
        const uint32_t stride = indexed_draw_stride(range.stride);
        constexpr uint64_t bytes = sizeof(draw_indexed_indirect_command);
        if (!range.args || !range.count || !has(buffer.usage, buffer_usage::indirect) || stride < bytes || stride % 4 ||
            range.offset % 4 || range.offset > buffer.size || buffer.size - range.offset < bytes)
            return false;
        return static_cast<uint64_t>(range.count - 1) <= (buffer.size - range.offset - bytes) / stride;
    }

    // Merge only physically contiguous runs. Callers must keep pipeline, bindings, mesh and dynamic state identical;
    // shaders must not depend on draw ID restarting at each original API call.
    constexpr bool merge_indexed_draw_ranges(indexed_draw_range& first, const indexed_draw_range& next,
                                             uint32_t limit = (std::numeric_limits<uint32_t>::max)()) {
        const uint32_t stride = indexed_draw_stride(first.stride);
        if (!first.args || first.args != next.args || !first.count || !next.count ||
            stride != indexed_draw_stride(next.stride) || stride < sizeof(draw_indexed_indirect_command) ||
            stride % 4 || first.offset % 4 || next.offset % 4 || first.count > limit ||
            next.count > limit - first.count ||
            static_cast<uint64_t>(first.count) > ((std::numeric_limits<uint64_t>::max)() - first.offset) / stride ||
            first.offset + static_cast<uint64_t>(first.count) * stride != next.offset)
            return false;
        first.count += next.count;
        first.stride = stride;
        return true;
    }

    class indirect_draw_batch {
    public:
        void clear() { ranges_.clear(); }
        bool add(const indexed_draw_range& range);
        std::span<const indexed_draw_range> ranges() const { return ranges_; }
        // All ranges are validated before any draw is recorded. The graphics state must already be bound.
        bool record(device& dev, command_list& list) const;

    private:
        std::vector<indexed_draw_range> ranges_;
    };

    enum class gpu_draw_mode : uint8_t { fixed_slots, compact_count };
    struct gpu_cull_job {
        indexed_draw_range draws;
        buffer_handle count_buffer;
        uint64_t count_offset = 0;
        state args_before = state::undefined;
        state count_before = state::undefined;
        gpu_draw_mode mode = gpu_draw_mode::fixed_slots;
        uint32_t groups_x = 1, groups_y = 1, groups_z = 1;
    };
    // Compute pipeline and descriptors must already be bound. Outside rendering,
    // on graphics or supported compute queue; caller ensures resource ownership
    // and dependencies before and after a compute-queue job.
    // Fixed-slot shader must write EVERY slot, with zero index/instance count for culled draws.
    // Compact shader atomically increments count and must bounds-check writes against draws.count.
    // Compact mode clears the count before dispatch. Neither mode performs CPU readback.
    bool record_gpu_cull(device& dev, command_list& list, const gpu_cull_job& job);
    // Inside rendering with graphics pipeline, index/vertex buffers and descriptors bound.
    bool record_gpu_draws(device& dev, command_list& list, const gpu_cull_job& job);

    struct buffer_upload {
        buffer_handle dst;
        uint64_t dst_offset = 0;
        buffer_handle src;
        uint64_t src_offset = 0;
        uint64_t bytes = 0;
        state after = state::vertex_buffer;
    };
    // Explicit staging lifetime: caller keeps source/destination buffers and fence alive until acquisition is submitted,
    // and must not overwrite staging bytes until the fence completes. Only fresh, never-used GPU destinations.
    // Each upload source must be unused by another queue or created cross_queue when using a dedicated queue.
    class buffer_upload_batch {
    public:
        buffer_upload_batch() = default;
        buffer_upload_batch(const buffer_upload_batch&) = delete;
        buffer_upload_batch& operator=(const buffer_upload_batch&) = delete;
        bool add(const buffer_upload& upload);
        void clear(); // after acquire, or before submit
        bool submit(device& dev, fence_op completion, bool prefer_copy_queue = true);
        // For a dedicated copy queue: enqueue graphics-side wait and ownership acquisition. No CPU wait.
        // Call before consuming destinations on graphics. For the graphics fallback this is a no-op.
        bool acquire(device& dev);
        bool uses_copy_queue() const { return dedicated_; }
        size_t copy_count() const { return copies_.size(); }
        size_t recorded_copy_count() const { return recorded_copies_; }
        bool pending() const { return pending_; }

    private:
        std::vector<buffer_upload> copies_;
        std::vector<buffer_barrier> before_, after_;
        std::vector<size_t> order_;
        size_t recorded_copies_ = 0;
        fence_op completion_{};
        device* owner_ = nullptr;
        bool pending_ = false, dedicated_ = false, sorted_ = true;
    };

    // A two-timeline frame dependency chain. Each timeline has one producer.
    // Compute waits for the last graphics submission in the chain; the next
    // graphics submission waits for compute. All shared resources must be
    // queue-compatible or have explicit ownership/state handoffs. All accesses
    // must be ordered by this chain. No inferred barriers or CPU waits.
    // Use on the submission thread; shutdown requires an idle device.
    class frame_compute_chain {
    public:
        frame_compute_chain() = default;
        frame_compute_chain(const frame_compute_chain&) = delete;
        frame_compute_chain& operator=(const frame_compute_chain&) = delete;
        bool init(device& dev);
        void shutdown();
        bool enabled() const { return owner_ != nullptr; }
        bool ready() const;
        bool pending() const { return pending_; }
        bool submit_compute(command_list& list);
        // Accepts one additional dependency, such as a dedicated copy batch.
        // Always submits the graphics list, even if the chain is disabled.
        void submit_graphics(device& dev, command_list& list, fence_op extra = {}, bool wait_for_swapchain = true);
        void submit_graphics(device& dev, std::span<command_list* const> lists, fence_op extra = {},
                             bool wait_for_swapchain = true);
        // Explicit independent graphics work. Neither waits on nor replaces the
        // pending compute result; the final join is still mandatory. Caller owns
        // resource dependency analysis, including any swapchain usage.
        bool submit_independent_graphics(device& dev, std::span<command_list* const> lists, fence_op extra = {},
                                         bool wait_for_swapchain = true);
        // Release the shared terrain resources at the last consumer, before
        // graphics-only postprocessing. The next submit_graphics is the tail;
        // it does not move the compute dependency to the end of that tail.
        bool submit_graphics_release(device& dev, std::span<command_list* const> lists, fence_op extra = {},
                                     bool wait_for_swapchain = true);

    private:
        device* owner_ = nullptr;
        fence_handle graphics_, compute_;
        uint64_t graphics_value_ = 0, compute_value_ = 0;
        bool pending_ = false, released_ = false;
    };

    // Explicit fusion contract: these callbacks only record draw commands, do not end/begin rendering,
    // issue barriers, timestamp pass boundaries, read attachments, or depend on a native encoder reset.
    // Every callback binds all state it requires. Fusion is opt-in on each following pass.
    struct render_pass_job {
        rendering_desc desc;
        void (*record)(command_list&, void*) = nullptr;
        void* context = nullptr;
        bool fuse_with_previous = false;
    };
    bool can_fuse_render_passes(const rendering_desc& first, const rendering_desc& next);
    // Records consecutive compatible passes in one encoder, preserving initial load and final store operations.
    // Returns actual pass count. Non-compatible jobs remain separate, with no reordering.
    size_t record_render_passes(command_list& list, std::span<const render_pass_job> jobs);

    struct recording_job {
        void (*record)(command_list&, void*) noexcept = nullptr;
        void* context = nullptr;
    };
    // Persistent CPU workers; creates command lists on their recording thread and returns in input order.
    // Explicit opt-in to parallel recording: callers must use independent resources, disable order-sensitive
    // state validation, and not change frame slot, resources or the device until record() returns.
    // Non-threaded/browser backends and small batches record serially. Caller submits returned lists in order.
    class parallel_recorder {
    public:
        explicit parallel_recorder(uint32_t workers = 0);
        ~parallel_recorder();
        parallel_recorder(const parallel_recorder&) = delete;
        parallel_recorder& operator=(const parallel_recorder&) = delete;
        // A null entry means allocation failed. Do not submit a partial dependent workload.
        std::span<command_list* const> record(device& dev, queue_type queue, std::span<const recording_job> jobs,
                                              bool independent = false);
        uint32_t workers() const;

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
    };

    // Portable wrapper around the backend's own cache format. Driver/adapter and application key must match.
    // Load before create_device, pass bytes in device_options::pipeline_cache_data; save after warmup.
    // Bounded, checksummed, rejects truncated/incompatible files. File APIs are for native persistent filesystems.
    std::vector<uint8_t> load_pipeline_cache(const std::filesystem::path& path, const adapter_info& adapter,
                                             std::string_view application_key);
    bool save_pipeline_cache_blob(const std::filesystem::path& path, const adapter_info& adapter,
                                  std::string_view application_key, std::span<const uint8_t> data);
    bool save_pipeline_cache(const std::filesystem::path& path, device& dev, std::string_view application_key);
}
