#pragma once
#include <conduit/device.hpp>
#include "common/command_state.hpp"
#include "common/counters.hpp"
#include "common/binding_lookup.hpp"
#include "common/handle_pool.hpp"
#include "common/retire_queue.hpp"
#include "common/state_validator.hpp"
#include "common/submit_thread.hpp"
#include "common/util.hpp"

#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace conduit::vk {
    struct instance_state {
        VkInstance instance = VK_NULL_HANDLE;
        VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
        uint32_t api_version = VK_API_VERSION_1_1;
        bool validation = false;
        bool debug_utils = false;
        bool surface = false;
        bool color_space_ext = false;
        bool surface_caps2 = false;
        std::vector<std::string> enabled_extensions;
        std::mutex message_mutex;
        std::vector<std::string> messages;
        size_t error_count = 0;
        ~instance_state();
    };

    struct physical_info {
        VkPhysicalDevice device = VK_NULL_HANDLE;
        VkPhysicalDeviceProperties props{};
        std::vector<std::string> extensions;
        bool has(const char* name) const;
    };

    struct buffer_rec {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation alloc = nullptr;
        buffer_desc desc;
        std::string name;
        uint8_t* mapped = nullptr;
        VkDeviceAddress address = 0;
        bool coherent = true;
    };

    struct texture_rec {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation alloc = nullptr;
        texture_desc desc;
        std::string name;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageUsageFlags usage = 0;
        VkImageCreateFlags create_flags = 0;
        uint32_t layers = 1;
        bool external = false;
        std::unordered_map<uint64_t, VkImageView> views;
        // the full view of its own type and format, made with the texture, so bind groups take it without the lock
        VkImageView default_view = VK_NULL_HANDLE;
    };

    struct sampler_rec {
        VkSampler sampler = VK_NULL_HANDLE;
        sampler_desc desc;
    };

    // shared with the pipeline jobs still compiling from it, so destroying the shader or layout never waits for
    // the compile queue; a pipeline keeps its layout too, since binding sets with it needs the layout alive
    template <class T> using shared_vk = std::shared_ptr<const T>;

    struct shader_rec {
        shared_vk<VkShaderModule> module;
        shader_stage stage = shader_stage::vertex;
        std::string entry;
    };

    struct bind_layout_rec {
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        std::vector<bind_layout_entry> entries;
        binding_lookup lookup;
        uint32_t dynamic_count = 0;
    };

    struct bind_group_rec {
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        bind_layout_handle layout;
        bool per_frame = false;
        uint32_t dynamic_count = 0;
        std::vector<state_validator::bound_resource> bound;
    };

    struct pipeline_layout_rec {
        VkPipelineLayout layout = VK_NULL_HANDLE;
        shared_vk<VkPipelineLayout> owner;
        VkShaderStageFlags push_stages = 0;
        uint32_t push_bytes = 0;
        std::array<bind_layout_handle, max_bind_groups> sets{};
    };

    // a graphics pipeline compiled on the device's compile threads; the first bind waits a few ms, after that
    // draws with it are skipped until it is ready: a missing object for a frame instead of a hitch
    struct pipeline_build {
        std::atomic<int> state{0};
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::string error;
        std::atomic<bool> waited{false}, reported{false};
        std::mutex mutex;
        std::condition_variable done;
        bool wait_for(uint64_t timeout_ns);
    };

    struct pipeline_rec {
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::shared_ptr<pipeline_build> build;
        VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
        pipeline_layout_handle layout_handle;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        shared_vk<VkPipelineLayout> layout_owner;
        VkShaderStageFlags push_stages = 0;
        uint32_t push_bytes = 0;
        uint32_t color_count = 0;
        std::array<format, max_color_targets> color_formats{};
        format depth_format = format::unknown;
        uint32_t stream_count = 0;
        bool compute = false;
    };

    struct query_rec {
        VkQueryPool pool = VK_NULL_HANDLE;
        uint32_t count = 0;
    };

    // a VkFence that goes back to the device's pool once nothing waits on it any more
    struct pooled_fence {
        VkFence fence = VK_NULL_HANDLE;
    };

    // a monotonically increasing counter the gpu signals. With VK_KHR_timeline_semaphore (core in 1.2) it is a
    // timeline semaphore; on Vulkan 1.1 drivers without it, it is emulated with one VkFence per submission, and
    // gpu-side waits become cpu waits on those fences
    struct timeline {
        VkSemaphore semaphore = VK_NULL_HANDLE;
        std::mutex mutex;
        std::condition_variable changed;
        uint64_t done = 0;
        uint64_t submitted = 0;
        struct pending {
            uint64_t value = 0;
            std::shared_ptr<pooled_fence> fence;
        };
        std::vector<pending> inflight;
    };

    struct fence_rec {
        std::shared_ptr<vk::timeline> timeline;
    };

    struct queue_info {
        VkQueue queue = VK_NULL_HANDLE;
        uint32_t family = 0;
        std::mutex* mutex = nullptr;
        std::shared_ptr<vk::timeline> timeline;
        std::atomic<uint64_t> serial{0};
        bool shared = false;
    };

    struct timeline_op {
        timeline* target = nullptr;
        uint64_t value = 0;
    };

    // everything that decides whether two render passes can be swapped for one another or not
    struct render_pass_key {
        uint32_t color_count = 0;
        std::array<VkFormat, max_color_targets> color_format{};
        std::array<uint8_t, max_color_targets> color_load{}, color_store{}, color_resolve{};
        VkFormat depth_format = VK_FORMAT_UNDEFINED;
        bool depth_stencil = false;
        uint8_t depth_load = 0, depth_store = 0;
        bool depth_read_only = false;
        uint32_t samples = 1;
        bool operator==(const render_pass_key&) const = default;
    };

    class device;

    class cmd_list final : public command_list {
    public:
        cmd_list(vk::device& device, queue_type queue, VkCommandPool pool, VkCommandBuffer cmd)
            : device_(device), queue_(queue), pool_(pool), cmd_(cmd) {}

        queue_type queue() const override { return queue_; }
        void begin();
        void end();
        VkCommandBuffer cmd() const { return cmd_; }
        VkCommandPool pool() const { return pool_; }

        void barrier(std::span<const texture_barrier> textures, std::span<const buffer_barrier> buffers) override;
        void uav_barrier(buffer_handle buffer) override;
        void uav_barrier(texture_handle texture) override;
        void uav_barriers(std::span<const texture_handle> textures, std::span<const buffer_handle> buffers) override;
        void copy_buffer(buffer_handle dst, uint64_t dst_offset, buffer_handle src, uint64_t src_offset,
                         uint64_t size) override;
        void copy_buffer_regions(buffer_handle dst, buffer_handle src, std::span<const buffer_region> ranges) override;
        void copy_buffer_to_texture(texture_handle dst, buffer_handle src,
                                    std::span<const buffer_texture_copy> regions) override;
        void copy_texture_to_buffer(buffer_handle dst, texture_handle src,
                                    std::span<const buffer_texture_copy> regions) override;
        void copy_texture(texture_handle dst, texture_handle src, std::span<const texture_copy> regions) override;
        bool generate_mips(texture_handle texture) override;
        bool generate_sampled_mips(texture_handle texture, state initial) override;
        bool generate_sampled_mip_batch(std::span<const texture_handle> textures,
                                        std::span<const state> initial) override;
        void fill_buffer(buffer_handle dst, uint64_t offset, uint64_t size, uint32_t value) override;
        void resolve_texture(texture_handle dst, texture_handle src) override;
        void begin_rendering(const rendering_desc& desc) override;
        void end_rendering() override;
        void set_pipeline(pipeline_handle pipeline) override;
        void set_bind_group(uint32_t set, bind_group_handle group, std::span<const uint32_t> dynamic_offsets) override;
        void push_constants(const void* data, uint32_t bytes, uint32_t offset) override;
        void set_viewport(const viewport& viewport) override;
        void set_scissor(const rect& rect) override;
        void set_vertex_buffer(uint32_t slot, buffer_handle buffer, uint64_t offset) override;
        void set_index_buffer(buffer_handle buffer, index_type type, uint64_t offset) override;
        void set_stencil_reference(uint32_t value) override;
        void draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                  uint32_t first_instance) override;
        void draw_indexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
                          uint32_t first_instance) override;
        void draw_indexed_indirect(buffer_handle args, uint64_t offset, uint32_t max_draws, uint32_t stride) override;
        void draw_indexed_indirect_count(buffer_handle args, uint64_t offset, buffer_handle count_buffer,
                                         uint64_t count_offset, uint32_t max_draws, uint32_t stride) override;
        void dispatch(uint32_t x, uint32_t y, uint32_t z) override;
        void dispatch_indirect(buffer_handle args, uint64_t offset) override;
        void write_timestamp(query_set_handle set, uint32_t index) override;
        void resolve_queries(query_set_handle set, uint32_t first, uint32_t count, buffer_handle dst,
                             uint64_t dst_offset) override;
        void begin_debug_label(const char* name, uint32_t rgba) override;
        void end_debug_label() override;
        void* native_handle() override {
            flush_vertex_bindings();
            return cmd_;
        }
        void invalidate_bound_state() override;

        int open_labels() const { return open_labels_; }
        const list_counters& counters() const { return counters_; }

    private:
        void record_barriers(std::span<const texture_barrier> textures, std::span<const buffer_barrier> buffers,
                             uint32_t blit_levels);
        bool record_mips(texture_handle texture, state initial, state final);
        void flush_bindings();
        void flush_draw_bindings();
        void fail(const std::string& message);

        device& device_;

        int open_labels_ = 0;
        list_counters counters_;
        VkImageMemoryBarrier2 storage_dependency(const texture_rec& texture) const;
        std::vector<VkImageMemoryBarrier2> barrier_images_;
        std::vector<VkBufferMemoryBarrier2> barrier_buffers_;
        queue_type queue_;
        VkCommandPool pool_;
        VkCommandBuffer cmd_;

        pipeline_rec pipeline_;
        bool have_pipeline_ = false;
        bool pipeline_pending_ = false;
        bool in_rendering_ = false;
        bool split_pass_ = false;
        uint32_t split_row_ = 0;
        void emit_scissor();
        void peer_dependency();
        std::array<bind_group_handle, max_bind_groups> groups_{};
        std::array<std::array<uint32_t, max_dynamic_offsets>, max_bind_groups> dynamic_offsets_{};
        std::array<uint32_t, max_bind_groups> dynamic_counts_{};
        std::array<uint64_t, max_bind_groups> group_epochs_{};
        std::array<detail::validation_stamp<bind_group_handle>, max_bind_groups> validated_groups_{};
        // the native set behind each bound group and which sets the bound layout uses, taken when they are
        // bound so a draw never looks a group or layout up again
        std::array<VkDescriptorSet, max_bind_groups> native_sets_{};
        uint32_t layout_sets_ = 0xFu;
        uint32_t dirty_sets_ = 0;
        std::array<uint32_t, max_push_constant_bytes / 4> push_{};
        detail::root_constant_cache<max_push_constant_bytes / 4> sent_push_;
        bool push_dirty_ = false;
        uint32_t push_used_ = 0;
        std::array<format, max_color_targets> color_formats_{};
        uint32_t color_count_ = 0;
        format depth_format_ = format::unknown;
        pipeline_handle pipeline_handle_;
        bool have_index_ = false;
        uint32_t vertex_mask_ = 0;
        uint32_t vertex_dirty_ = 0;
        void flush_vertex_bindings();
        uint32_t target_width_ = 0, target_height_ = 0;
        bool invalid_ = false;
        VkViewport viewport_{};
        VkRect2D scissor_{};
        bool have_viewport_ = false, have_scissor_ = false;
        std::array<VkBuffer, max_vertex_streams> vbuffers_{};
        std::array<VkDeviceSize, max_vertex_streams> voffsets_{};
        VkBuffer ibuffer_ = VK_NULL_HANDLE;
        // Handles of the last vertex / index bindings, for the redundant-binding fast path.
        std::array<buffer_handle, max_vertex_streams> vhandles_{};
        buffer_handle ihandle_{};
        index_type ihandle_type_ = index_type::u16;
        std::array<uint64_t, max_vertex_streams> vepochs_{};
        uint64_t iepoch_ = 0;
        VkDeviceSize ioffset_ = 0;
        uint64_t index_capacity_ = 0;
        VkIndexType itype_ = VK_INDEX_TYPE_UINT32;
        uint32_t stencil_ref_ = 0;
        bool have_stencil_ref_ = false;
    };

    // each list has its own command pool: a list acquired on one thread may be recorded on another, and two lists
    // recorded at the same time must not share the pool vulkan makes them synchronize on. per-frame bind groups
    // come from the creating thread's own descriptor pools, so making them takes no device lock
    struct thread_pools {
        struct per_queue {
            std::vector<std::unique_ptr<cmd_list>> lists;
            size_t used = 0;
        };
        struct frame_descriptors {
            std::vector<VkDescriptorPool> pools;
            size_t used = 0, touched = 0;
            std::vector<bind_group_handle> groups;
        };
        std::vector<std::array<per_queue, queue_count>> slots;
        std::vector<frame_descriptors> descriptors;
    };

    class swapchain;

    class device final : public conduit::device {
    public:
        device(std::shared_ptr<instance_state> inst, const physical_info& phys, const adapter_info& adapter,
               const device_options& options);
        ~device() override;
        bool init(std::string& error);

        api get_api() const override { return api::vulkan; }
        const device_caps& caps() const override { return caps_; }
        native_handles native() const override;
        native_texture native_of(texture_handle texture, state state) override;

        buffer_handle create_buffer(const buffer_desc& desc) override;
        texture_handle create_texture(const texture_desc& desc) override;
        sampler_handle create_sampler(const sampler_desc& desc) override;
        shader_handle create_shader(const shader_desc& desc) override;
        bind_layout_handle create_bind_layout(const bind_layout_desc& desc) override;
        bind_group_handle create_bind_group(const bind_group_desc& desc) override;
        pipeline_layout_handle create_pipeline_layout(const pipeline_layout_desc& desc) override;
        pipeline_handle create_graphics_pipeline(const graphics_pipeline_desc& desc) override;
        pipeline_handle create_compute_pipeline(const compute_pipeline_desc& desc) override;
        pipeline_status get_pipeline_status(pipeline_handle h) const override;
        query_set_handle create_query_set(const query_set_desc& desc) override;

        void destroy(buffer_handle h) override;
        void destroy(texture_handle h) override;
        void destroy(sampler_handle h) override;
        void destroy(shader_handle h) override;
        void destroy(bind_layout_handle h) override;
        void destroy(bind_group_handle h) override;
        void destroy(pipeline_layout_handle h) override;
        void destroy(pipeline_handle h) override;
        void destroy(query_set_handle h) override;
        void destroy(fence_handle h) override;

        const buffer_desc* get_desc(buffer_handle h) const override;
        const texture_desc* get_desc(texture_handle h) const override;

        uint8_t* map(buffer_handle buffer) override;
        void flush(buffer_handle buffer, uint64_t offset, uint64_t size) override;
        void invalidate(buffer_handle buffer, uint64_t offset, uint64_t size) override;
        uint64_t gpu_address(buffer_handle buffer) const override;

        fence_handle create_fence(uint64_t initial_value) override;
        uint64_t fence_value(fence_handle fence) override;
        bool wait_fence(fence_handle fence, uint64_t value, uint64_t timeout_ns) override;
        void signal_fence(fence_handle fence, uint64_t value) override;

        command_list* acquire_command_list(queue_type queue) override;
        void submit(queue_type queue, const submit_desc& desc) override;
        bool set_submit_thread(bool enabled) override;
        std::unique_ptr<conduit::swapchain> create_swapchain(const swapchain_desc& desc) override;

        std::optional<bool> next_frame_ready() override;
        void begin_frame() override;
        bool lost() const override { return lost_.load(std::memory_order_relaxed); }
        void end_frame() override;
        uint64_t frame_number() const override { return frame_; }
        uint32_t frame_slot() const override { return slot_; }
        void wait_idle() override;

        memory_budget query_memory_budget() override;
        device_stats stats() const override;
        std::vector<uint8_t> serialize_pipeline_cache() override;
        std::string debug_report() override;
        float timestamp_period_ns() const override { return caps_.limits.timestamp_period_ns; }

        VkFormat format_to_vk(format f) const;
        VkImageView view(texture_rec& tex, const subresource_range& range, texture_dim dim, format format,
                         bool stencil);
        VkImageView attachment_view(texture_handle h, uint32_t mip, uint32_t layer);
        texture_handle wrap_swapchain_image(VkImage image, const texture_desc& desc, VkFormat format);
        void destroy_wrapped(texture_handle h);
        void name_object(VkObjectType type, uint64_t handle, const char* name);
        void retire(std::function<void()> fn);
        void report_error(const std::string& message);
        queue_serials completed(const queue_serials* submitted = nullptr);
        void set_pending_acquire(VkSemaphore s) { pending_acquire_ = s; }
        // Submits the wait of the last acquire and signals render_done, then runs the present after it.
        void submit_present(VkSemaphore render_done, std::function<void()> present);
        detail::submit_thread& submissions() { return submissions_; }
        // The driver allows no submission from another thread during this wait.
        VkResult wait_device() {
            submissions_.flush();
            return fn_.vkDeviceWaitIdle(device_);
        }

        // paths that depend on what the driver has. Vulkan 1.3 (or the KHR extensions on 1.2) takes the first
        // branch of each; Vulkan 1.1 drivers get render passes, classic barriers and fence emulation instead
        bool has_dynamic_rendering() const { return dynamic_rendering_; }
        bool has_sync2() const { return sync2_; }
        bool has_timeline_semaphores() const { return timeline_native_; }
        void pipeline_barrier(VkCommandBuffer cmd, const VkDependencyInfo& info);
        void write_timestamp(VkCommandBuffer cmd, VkQueryPool pool, uint32_t index);
        VkRenderPass render_pass(const render_pass_key& key);
        VkFramebuffer make_framebuffer(VkRenderPass pass, const VkImageView* views, uint32_t count, uint32_t width,
                                       uint32_t height);
        VkQueue present_queue() const { return queues_[0].queue; }
        VkPipeline ready_pipeline(const pipeline_rec& p);
        std::mutex* present_mutex() const { return queues_[0].mutex; }

    private:
        VolkDeviceTable fn_{};
        VkDevice device_ = VK_NULL_HANDLE;
        VkPhysicalDevice physical_ = VK_NULL_HANDLE;
        bool linked_ = false;
        VmaAllocator allocator_ = nullptr;
        std::shared_ptr<instance_state> inst_;
        physical_info phys_;
        device_caps caps_;
        device_options options_;
        state_validator validator_;
        bool use_validator_ = false;

        bool dynamic_rendering_ext_ = false;
        bool dynamic_rendering_ = false;
        bool sync2_ = false;
        bool timeline_native_ = false;
        bool host_query_reset_ = false;
        bool depth_clip_enable_ = false;
        bool swapchain_ext_ = false;
        bool d24_supported_ = true;
        VkPhysicalDeviceMemoryProperties mem_props_{};

        handle_pool<buffer_tag, buffer_rec> buffers_;
        handle_pool<texture_tag, texture_rec> textures_;
        handle_pool<sampler_tag, sampler_rec> samplers_;
        handle_pool<shader_tag, shader_rec> shaders_;
        handle_pool<bind_layout_tag, bind_layout_rec> bind_layouts_;
        handle_pool<bind_group_tag, bind_group_rec> bind_groups_;
        handle_pool<pipeline_layout_tag, pipeline_layout_rec> pipeline_layouts_;
        handle_pool<pipeline_tag, pipeline_rec> pipelines_;
        handle_pool<query_set_tag, query_rec> queries_;
        handle_pool<fence_tag, fence_rec> fences_;

        std::array<queue_info, queue_count> queues_;
        mutable device_stats stats_;
        device_counters counters_;
        std::atomic<int64_t> buffer_bytes_{0}, texture_bytes_{0};
        std::atomic<int32_t> live_buffers_{0}, live_textures_{0}, live_pipelines_{0}, live_groups_{0};
        // Bumped whenever a buffer is destroyed: a command list may skip re-validating a buffer
        // binding identical to its last one only while no buffer was destroyed since.
        std::atomic<uint64_t> buffer_epoch_{0};
        std::atomic<uint64_t> group_epoch_{0};

        friend class cmd_list;
        friend class swapchain;

        bool pick_queues(std::string& error);
        thread_pools& pools_for_this_thread();
        void reset_slot(uint32_t s);
        VkDescriptorPool new_descriptor_pool(bool freeable);
        VkDescriptorSet allocate_set(VkDescriptorSetLayout layout, thread_pools::frame_descriptors* frame,
                                     VkDescriptorPool& pool_out);
        void fill_caps(const adapter_info& adapter);

        std::shared_ptr<timeline> make_timeline(uint64_t initial);
        void release_timeline(std::shared_ptr<timeline>& t);
        uint64_t timeline_value(timeline& t);
        bool timeline_wait(timeline& t, uint64_t value, uint64_t timeout_ns);
        void timeline_signal(timeline& t, uint64_t value);
        void poll_timeline(timeline& t);
        std::shared_ptr<pooled_fence> acquire_fence();
        VkResult queue_submit(queue_info& q, std::span<const VkCommandBuffer> cmds, std::span<const timeline_op> waits,
                              std::span<const timeline_op> signals, VkSemaphore binary_wait, VkSemaphore binary_signal,
                              uint64_t reserved_serial = 0);
        void queue_later(queue_info& q, std::vector<VkCommandBuffer> cmds,
                         std::vector<std::pair<std::shared_ptr<timeline>, uint64_t>> waits,
                         std::vector<std::pair<std::shared_ptr<timeline>, uint64_t>> signals, VkSemaphore binary_wait,
                         VkSemaphore binary_signal, std::function<void()> after);

        std::mutex fence_pool_mutex_;
        std::vector<VkFence> free_fences_;
        std::vector<VkFence> all_fences_;

        std::mutex render_pass_mutex_;
        std::vector<std::pair<render_pass_key, VkRenderPass>> render_passes_;
        std::mutex framebuffer_mutex_;
        std::vector<std::vector<VkFramebuffer>> slot_framebuffers_;
        // render-pass targets repeat every frame: their framebuffers are kept instead of made per pass
        struct cached_framebuffer {
            VkRenderPass pass = VK_NULL_HANDLE;
            std::array<VkImageView, max_color_targets + 1> views{};
            uint32_t count = 0, width = 0, height = 0;
            VkFramebuffer framebuffer = VK_NULL_HANDLE;
            uint64_t used = 0;
        };
        std::vector<cached_framebuffer> framebuffer_cache_;
        // drops every kept framebuffer that uses one of these views, before the views go away
        void forget_framebuffers(const std::vector<VkImageView>& views);

        std::mutex view_mutex_;
        std::mutex sampler_mutex_;
        std::vector<std::pair<sampler_desc, sampler_handle>> sampler_cache_;
        std::array<std::mutex, 3> queue_mutexes_;
        VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
        std::vector<VkDeviceQueueCreateInfo> queue_create_infos_;
        std::array<float, 8> queue_priorities_{};
        std::array<uint32_t, queue_count> queue_index_{};
        VkDescriptorSetLayout empty_set_layout_ = VK_NULL_HANDLE;
        VkImageView make_view(texture_rec& tex, const subresource_range& range, VkImageViewType type, VkFormat format,
                              VkImageAspectFlags aspect);

        std::mutex descriptor_mutex_;
        std::vector<VkDescriptorPool> persistent_pools_;
        size_t persistent_current_ = 0;

        std::mutex pools_mutex_;
        std::unordered_map<std::thread::id, std::unique_ptr<thread_pools>> thread_pools_;
        // tells a thread's cached pools apart from those of an earlier device at the same address
        const uint64_t instance_id_ = next_instance_id();
        static uint64_t next_instance_id() {
            static std::atomic<uint64_t> next{1};
            return next.fetch_add(1, std::memory_order_relaxed);
        }

        struct pipeline_job;
        void run_pipeline_job(pipeline_job& job);
        void compile_worker();
        std::mutex compile_mutex_;
        std::condition_variable compile_wake_;
        std::deque<std::shared_ptr<pipeline_job>> compile_queue_;
        std::vector<std::thread> compile_threads_;
        bool compile_stop_ = false;
        std::atomic<uint64_t> pipelines_pending_{0};

        retire_queue retire_;
        bool in_frame_ = false;
        uint64_t frame_ = 0;
        uint32_t slot_ = 0;
        std::vector<queue_serials> slot_serials_;
        // Lower bounds proved on the frame thread for this device's monotonic queues.
        queue_serials frame_completed_{};
        std::atomic<VkSemaphore> pending_acquire_{VK_NULL_HANDLE};
        std::atomic<bool> lost_{false};
        detail::submit_thread submissions_;
    };

    std::unique_ptr<instance> create_instance(const instance_options& options);
    std::unique_ptr<conduit::swapchain> make_swapchain(device& device, const swapchain_desc& desc);
}
