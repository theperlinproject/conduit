#pragma once
#include <conduit/device.hpp>
#include "d3d12/mip_views.hpp"
#include "common/submit_thread.hpp"
#include "common/command_state.hpp"
#include "common/binding_lookup.hpp"
#include "common/counters.hpp"
#include "common/handle_pool.hpp"
#include "common/retire_queue.hpp"
#include "common/sampler_table_cache.hpp"
#include "common/state_validator.hpp"
#include "common/subresource_states.hpp"
#include "common/util.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_6.h>
#include <directx/d3d12.h>

#if __has_include(<winrt/base.h>)
#define WINRT_LEAN_AND_MEAN
#include <winrt/base.h>
#else
#include "d3d12/winrt_shim.hpp"
#endif

#include "D3D12MemAlloc.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace conduit::d3d12 {
    struct library {
        HMODULE d3d12 = nullptr;
        HMODULE dxgi = nullptr;
        PFN_D3D12_CREATE_DEVICE create_device = nullptr;
        PFN_D3D12_GET_DEBUG_INTERFACE get_debug_interface = nullptr;
        PFN_D3D12_SERIALIZE_VERSIONED_ROOT_SIGNATURE serialize_root_signature = nullptr;
        HRESULT(WINAPI* create_factory2)(UINT, REFIID, void**) = nullptr;
    };

    bool mip_compiler_available();
    bool mip_format_supported(format fmt, format_use use);

    struct instance_state {
        library lib;
        winrt::com_ptr<IDXGIFactory4> factory;
        bool validation = false;
        bool tearing = false;
        std::mutex message_mutex;
        std::vector<std::string> messages;
        size_t error_count = 0;
    };

    class cpu_descriptor_pool {
    public:
        bool init(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t capacity);
        uint32_t alloc();
        void free(uint32_t index);
        D3D12_CPU_DESCRIPTOR_HANDLE handle(uint32_t index) const {
            return {cpu_start_.ptr + static_cast<SIZE_T>(index) * increment_};
        }

        bool contiguous(std::span<const D3D12_CPU_DESCRIPTOR_HANDLE> handles) const {
            if (handles.empty() || !increment_ || handles.front().ptr < cpu_start_.ptr)
                return false;
            const auto offset = handles.front().ptr - cpu_start_.ptr;
            if (offset % increment_ || handles.size() > capacity_ || offset / increment_ > capacity_ - handles.size())
                return false;
            for (size_t i = 1; i < handles.size(); ++i)
                if (handles[i].ptr != handles.front().ptr + i * increment_)
                    return false;
            return true;
        }

    private:
        winrt::com_ptr<ID3D12DescriptorHeap> heap_;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu_start_{};
        uint32_t increment_ = 0;
        uint32_t capacity_ = 0;
        uint32_t next_ = 0;
        std::vector<uint32_t> free_list_;
        std::mutex mutex_;
    };

    class range_heap {
    public:
        bool init(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t capacity);
        bool alloc(uint32_t count, uint32_t& offset);
        void free(uint32_t offset, uint32_t count);
        D3D12_CPU_DESCRIPTOR_HANDLE cpu(uint32_t index) const {
            return {cpu_start_.ptr + static_cast<SIZE_T>(index) * increment_};
        }
        D3D12_GPU_DESCRIPTOR_HANDLE gpu(uint32_t index) const {
            return {gpu_start_.ptr + static_cast<UINT64>(index) * increment_};
        }
        ID3D12DescriptorHeap* heap() const { return heap_.get(); }
        uint32_t used() const { return used_; }

    private:
        winrt::com_ptr<ID3D12DescriptorHeap> heap_;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu_start_{};
        D3D12_GPU_DESCRIPTOR_HANDLE gpu_start_{};
        uint32_t increment_ = 0;
        uint32_t used_ = 0;
        std::vector<std::pair<uint32_t, uint32_t>> free_ranges_;
        std::mutex mutex_;
    };

    struct buffer_rec {
        winrt::com_ptr<ID3D12Resource> resource;
        winrt::com_ptr<D3D12MA::Allocation> alloc;
        buffer_desc desc;
        std::string name;
        uint8_t* mapped = nullptr;
        D3D12_GPU_VIRTUAL_ADDRESS address = 0;
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
        bool uav = false;
        uint32_t default_srv = UINT32_MAX, default_uav = UINT32_MAX;
    };

    struct view_set {
        // Published after descriptor creation. Moves occur only outside command recording.
        alignas(std::atomic_ref<SIZE_T>::required_alignment) SIZE_T base_rtv = 0;
        alignas(std::atomic_ref<SIZE_T>::required_alignment) SIZE_T base_dsv = 0;
        std::unordered_map<uint64_t, uint32_t> rtv;
        std::unordered_map<uint64_t, uint32_t> dsv;
    };

    struct texture_rec {
        winrt::com_ptr<ID3D12Resource> resource;
        winrt::com_ptr<D3D12MA::Allocation> alloc;
        texture_desc desc;
        std::string name;
        DXGI_FORMAT resource_format = DXGI_FORMAT_UNKNOWN;
        DXGI_FORMAT view_format = DXGI_FORMAT_UNKNOWN;
        DXGI_FORMAT dsv_format = DXGI_FORMAT_UNKNOWN;
        uint32_t planes = 1;
        uint32_t default_srv = UINT32_MAX;
        uint32_t mip_offset = mip_views::invalid;
        uint32_t mips = 1;
        uint32_t layers = 1;
        bool external = false;
        bool simultaneous = false;
        detail::subresource_states<D3D12_RESOURCE_STATES> states;
        view_set views;
    };

    struct sampler_rec {
        sampler_desc desc;
    };

    struct shader_rec {
        // shared with queued pipeline builds, which may outlive the shader
        std::shared_ptr<const std::vector<uint8_t>> code;
        shader_stage stage = shader_stage::vertex;
    };

    struct bind_layout_rec {
        std::vector<bind_layout_entry> entries;
        binding_lookup lookup;
        std::vector<uint32_t> table_offset;
        uint32_t table_count = 0;
        uint32_t sampler_count = 0;
        uint32_t dynamic_count = 0;
        std::vector<uint32_t> dynamic_bindings;
        std::vector<uint32_t> dynamic_slot;
    };

    struct bind_group_rec {
        bind_layout_handle layout;
        uint32_t table_offset = 0;
        uint32_t table_count = 0;
        int sampler_table = -1;
        uint32_t sampler_offset = 0;
        bool per_frame = false;
        bool ring = false; // descriptors from the frame slot's ring, released with the slot instead of freed
        uint32_t dynamic_count = 0;
        std::array<D3D12_GPU_VIRTUAL_ADDRESS, max_dynamic_offsets> dynamic_base{};
        std::vector<state_validator::bound_resource> bound;
    };

    // the root parameter each set lands in (-1: none); every pipeline keeps a copy so binding never looks the
    // layout up and a layout destroyed while a list is recording cannot leave it reading a reused slot
    struct root_params {
        int push = -1;
        uint32_t push_bytes = 0;
        uint32_t set_mask = 0;
        std::array<int, max_bind_groups> table{};
        std::array<int, max_bind_groups> samplers{};
        std::array<std::array<int, max_dynamic_offsets>, max_bind_groups> dynamic{};
    };

    struct pipeline_layout_rec {
        winrt::com_ptr<ID3D12RootSignature> root_signature;
        uint64_t hash = 0;
        root_params params;
    };

    // a graphics pso built on the device's compile threads: the first bind waits a few ms, after that draws with
    // it are skipped until it is ready, so a new material shows a frame late instead of hitching the frame
    struct pipeline_build {
        std::atomic<int> state{0};
        winrt::com_ptr<ID3D12PipelineState> pso;
        std::string error;
        std::atomic<bool> waited{false}, reported{false};
        std::mutex mutex;
        std::condition_variable done;
        bool wait_for(uint64_t timeout_ns);
    };

    struct pipeline_rec {
        winrt::com_ptr<ID3D12PipelineState> pso;
        std::shared_ptr<pipeline_build> build;
        winrt::com_ptr<ID3D12RootSignature> root_signature;
        pipeline_layout_handle layout_handle;
        bool compute = false;
        D3D12_PRIMITIVE_TOPOLOGY topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        std::array<uint32_t, max_vertex_streams> strides{};
        uint32_t stream_count = 0;
        uint32_t color_count = 0;
        std::array<format, max_color_targets> color_formats{};
        format depth_format = format::unknown;
        root_params params;
        // work graphs: no pso, a state object with its program and backing memory instead
        winrt::com_ptr<ID3D12StateObject> graph;
        D3D12_PROGRAM_IDENTIFIER program{};
        winrt::com_ptr<ID3D12Resource> backing;
        D3D12_GPU_VIRTUAL_ADDRESS_RANGE backing_range{};
        std::shared_ptr<std::atomic<bool>> backing_ready;
    };

    struct query_rec {
        winrt::com_ptr<ID3D12QueryHeap> heap;
        uint32_t count = 0;
    };

    struct fence_rec {
        winrt::com_ptr<ID3D12Fence> fence;
    };

    struct queue_info {
        winrt::com_ptr<ID3D12CommandQueue> queue;
        winrt::com_ptr<ID3D12Fence> fence;
        std::atomic<uint64_t> serial{0};
        std::mutex mutex;
    };

    class device;

    class cmd_list final : public command_list {
    public:
        cmd_list(d3d12::device& device, queue_type queue, winrt::com_ptr<ID3D12CommandAllocator> allocator,
                 winrt::com_ptr<ID3D12GraphicsCommandList> list)
            : device_(device), queue_(queue), allocator_(std::move(allocator)), list_(std::move(list)) {}

        queue_type queue() const override { return queue_; }
        void begin();
        void end();
        ID3D12GraphicsCommandList* native() const { return list_.get(); }
        ID3D12CommandAllocator* allocator() const { return allocator_.get(); }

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
        void dispatch_graph(const void* records, uint32_t count, uint32_t stride) override;
        void dispatch_indirect(buffer_handle args, uint64_t offset) override;
        void write_timestamp(query_set_handle set, uint32_t index) override;
        void resolve_queries(query_set_handle set, uint32_t first, uint32_t count, buffer_handle dst,
                             uint64_t dst_offset) override;
        void begin_debug_label(const char* name, uint32_t rgba) override;
        void end_debug_label() override;
        void* native_handle() override { return list_.get(); }
        void invalidate_bound_state() override;

        int open_labels() const { return open_labels_; }
        const list_counters& counters() const { return counters_; }

    private:
        bool record_mips(texture_handle texture, state initial, state final);
        bool record_mip_set(std::span<const texture_handle> textures, std::span<const state> initial, state final);
        void flush_bindings();
        void flush_draw_bindings();
        void fail(const std::string& message);
        void transition(ID3D12Resource* resource, UINT subresource, D3D12_RESOURCE_STATES before,
                        D3D12_RESOURCE_STATES after);

        device& device_;

        int open_labels_ = 0;
        list_counters counters_;
        std::vector<D3D12_RESOURCE_BARRIER> barrier_scratch_;
        queue_type queue_;
        winrt::com_ptr<ID3D12CommandAllocator> allocator_;
        winrt::com_ptr<ID3D12GraphicsCommandList> list_;
        // queried on the first dispatch_graph: the native list lives as long as this object
        winrt::com_ptr<ID3D12GraphicsCommandList10> list10_;
        bool list10_checked_ = false;

        // what the bound pipeline needs while recording, as raw pointers: a destroyed pipeline is released only
        // after the frame's work completes, so they outlive the list, and binding takes no references
        struct bound_pipeline {
            ID3D12PipelineState* pso = nullptr;
            ID3D12RootSignature* root = nullptr;
            ID3D12StateObject* graph = nullptr;
            bool compute = false;
            D3D12_PRIMITIVE_TOPOLOGY topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
            std::array<uint32_t, max_vertex_streams> strides{};
            root_params params;
            D3D12_PROGRAM_IDENTIFIER program{};
            D3D12_GPU_VIRTUAL_ADDRESS_RANGE backing_range{};
            std::atomic<bool>* backing_ready = nullptr;
        };
        bound_pipeline pipeline_;
        bool have_pipeline_ = false;
        pipeline_handle pipeline_handle_{}; // the handle pipeline_ came from, for the same-pipeline early out
        bool pipeline_pending_ = false;
        bool in_rendering_ = false;
        bool pass_broken_ = false;
        std::array<bind_group_handle, max_bind_groups> groups_{};
        std::array<std::array<uint32_t, max_dynamic_offsets>, max_bind_groups> dynamic_offsets_{};
        std::array<uint32_t, max_bind_groups> dynamic_counts_{};
        std::array<uint64_t, max_bind_groups> group_epochs_{};
        std::array<detail::validation_stamp<bind_group_handle>, max_bind_groups> validated_groups_{};
        // dirty_sets_: root arguments to send again; table_dirty_: of those, the ones whose descriptor tables
        // changed too (a new group or root signature). a draw that only moves a dynamic offset sends just its CBV
        uint32_t dirty_sets_ = 0;
        uint32_t table_dirty_ = 0;
        // what a bound group puts in the root signature, taken when it is bound so a draw never looks it up
        struct bound_tables {
            D3D12_GPU_DESCRIPTOR_HANDLE table{};
            D3D12_GPU_DESCRIPTOR_HANDLE samplers{};
            std::array<D3D12_GPU_VIRTUAL_ADDRESS, max_dynamic_offsets> dynamic_base{};
            uint32_t dynamic_count = 0;
        };
        std::array<bound_tables, max_bind_groups> bound_tables_{};
        // the tables last sent per set under the current root signature
        struct sent_tables {
            D3D12_GPU_DESCRIPTOR_HANDLE table{};
            D3D12_GPU_DESCRIPTOR_HANDLE samplers{};
            std::array<D3D12_GPU_VIRTUAL_ADDRESS, max_dynamic_offsets> dynamic{};
            uint32_t dynamic_valid = 0;
        };
        std::array<std::array<sent_tables, max_bind_groups>, 2> sent_tables_{};
        ID3D12CommandSignature* signature(bool dispatch, uint32_t stride);
        ID3D12CommandSignature* dispatch_signature_ = nullptr;
        ID3D12CommandSignature* draw_signature_ = nullptr;
        uint32_t draw_signature_stride_ = 0;
        bool have_stencil_ref_ = false;
        std::array<uint32_t, max_push_constant_bytes / 4> push_{};
        std::array<detail::root_constant_cache<max_push_constant_bytes / 4>, 2> sent_push_;
        uint32_t push_used_ = 0;
        bool push_dirty_ = false;
        std::array<D3D12_VERTEX_BUFFER_VIEW, max_vertex_streams> vbuffers_{};
        uint32_t vertex_mask_ = 0;
        uint32_t vertex_dirty_ = 0;
        bool have_index_ = false;
        D3D12_INDEX_BUFFER_VIEW index_view_{};
        uint32_t index_capacity_ = 0;
        // Handles and offsets of the last vertex / index bindings, for the redundant-binding fast path.
        std::array<buffer_handle, max_vertex_streams> vhandles_{};
        std::array<uint64_t, max_vertex_streams> vhandle_offsets_{}, vepochs_{};
        buffer_handle ihandle_{};
        uint64_t ihandle_offset_ = 0, iepoch_ = 0;
        index_type ihandle_type_ = index_type::u16;
        D3D12_PRIMITIVE_TOPOLOGY topology_ = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
        std::array<format, max_color_targets> color_formats_{};
        uint32_t color_count_ = 0;
        format depth_format_ = format::unknown;
        struct resolve_pair {
            texture_handle src, dst;
        };
        std::vector<resolve_pair> pending_resolves_;
        bool heaps_set_ = false;
        bool recording_ = false;
        bool invalid_ = false;
        uint32_t target_width_ = 0, target_height_ = 0;
        uint32_t stencil_ref_ = 0;
        detail::native_binding_cache<ID3D12PipelineState*, ID3D12RootSignature*> native_bindings_;
        D3D12_VIEWPORT viewport_{};
        D3D12_RECT scissor_{};
        bool have_viewport_ = false, have_scissor_ = false;
        std::vector<std::pair<winrt::com_ptr<ID3D12Resource>, winrt::com_ptr<D3D12MA::Allocation>>> temps_;
        struct fill_pattern {
            winrt::com_ptr<ID3D12Resource> staging;
            winrt::com_ptr<D3D12MA::Allocation> allocation;
            uint64_t size = 0;
            uint32_t value = 0;
        };
        fill_pattern zero_fill_, other_fill_;
    };

    struct thread_pools {
        struct per_queue {
            std::vector<std::unique_ptr<cmd_list>> lists;
            size_t used = 0;
        };
        std::vector<std::array<per_queue, queue_count>> slots;
    };

    class device final : public conduit::device {
    public:
        device(std::shared_ptr<instance_state> inst, winrt::com_ptr<IDXGIAdapter1> adapter, const adapter_info& info,
               const device_options& options);
        ~device() override;
        bool init(std::string& error);
        void adopt(ID3D12Device* device, ID3D12CommandQueue* queue);
        texture_handle import_texture(void* native, const texture_desc& desc) override;

        api get_api() const override { return api::d3d12; }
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
        pipeline_handle create_work_graph(const work_graph_desc& desc) override;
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
        void flush(buffer_handle, uint64_t, uint64_t) override {}
        void invalidate(buffer_handle, uint64_t, uint64_t) override {}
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
        void end_frame() override;
        uint64_t frame_number() const override { return frame_; }
        uint32_t frame_slot() const override { return slot_; }
        void wait_idle() override;

        memory_budget query_memory_budget() override;
        bool lost() const override { return device_ && device_->GetDeviceRemovedReason() != S_OK; }
        device_stats stats() const override;
        ID3D12PipelineState* ready_pipeline(const pipeline_rec& p);
        std::vector<uint8_t> serialize_pipeline_cache() override;
        std::string debug_report() override;
        float timestamp_period_ns() const override { return caps_.limits.timestamp_period_ns; }

        texture_handle wrap_swapchain_image(ID3D12Resource* resource, const texture_desc& desc);
        void destroy_wrapped(texture_handle h);
        D3D12_CPU_DESCRIPTOR_HANDLE render_view(texture_rec& tex, uint32_t mip, uint32_t layer, bool depth,
                                                bool read_only = false);
        ID3D12CommandSignature* signature(bool dispatch, uint32_t stride);
        void retire(std::function<void()> fn);
        void report_error(const std::string& message);
        queue_serials completed(const queue_serials* submitted = nullptr);
        void check_removed(HRESULT hr, const char* what);
        void report_removal_details();
        bool removal_reported_ = false;
        void signal_serial(queue_type q);

        instance_state& instance_info() const { return *inst_; }
        queue_info& direct_queue() { return queues_[0]; }
        uint32_t frames_in_flight() const { return options_.frames_in_flight; }
        detail::submit_thread& submissions() { return submissions_; }

    private:
        // Destroy after all dependent command queues and device references.
        std::shared_ptr<void> registered_device_;
        winrt::com_ptr<ID3D12Device> device_;
        winrt::com_ptr<ID3D12Device4> device4_;
        winrt::com_ptr<IDXGIAdapter1> adapter_;
        winrt::com_ptr<IDXGIAdapter3> adapter3_;
        winrt::com_ptr<D3D12MA::Allocator> allocator_;
        std::shared_ptr<instance_state> inst_;
        device_caps caps_;
        device_options options_;
        state_validator validator_;
        bool use_validator_ = false;
        bool uma_ = false;
        bool gpu_upload_heap_ = false;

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
        device_counters counters_;
        std::atomic<int64_t> buffer_bytes_{0}, texture_bytes_{0};
        std::atomic<int32_t> live_buffers_{0}, live_textures_{0}, live_pipelines_{0}, live_groups_{0};
        // Bumped whenever a buffer is destroyed: a command list may skip re-validating a buffer
        // binding identical to its last one only while no buffer was destroyed since.
        std::atomic<uint64_t> buffer_epoch_{0};
        std::atomic<uint64_t> group_epoch_{0};

        cpu_descriptor_pool rtv_pool_, dsv_pool_, srv_pool_, buffer_view_pool_;
        range_heap resource_heap_, sampler_heap_;
        std::mutex view_mutex_;
        D3D12_CPU_DESCRIPTOR_HANDLE render_view_locked(texture_rec& tex, uint32_t mip, uint32_t layer, bool depth,
                                                       bool read_only);
        mip_views mip_views_;
        std::array<D3D12_CPU_DESCRIPTOR_HANDLE, mip_views::capacity> mip_targets_{};
        uint32_t mip_base_ = 0;
        bool mip_descriptors(texture_rec& texture, uint32_t& base);

        friend class cmd_list;

        thread_pools& pools_for_this_thread();
        void reset_slot(uint32_t s);
        void fill_caps();
        void write_sampler_desc(D3D12_CPU_DESCRIPTOR_HANDLE dst, const sampler_desc& d);
        int acquire_sampler_table(std::span<const uint32_t> key, std::span<const sampler_desc> descs, uint32_t& offset);
        bool ring_alloc(uint32_t slot, uint32_t count, uint32_t& offset);
        void release_sampler_table(int index);

        std::mutex sampler_mutex_;
        std::vector<std::pair<sampler_desc, sampler_handle>> sampler_cache_;
        detail::sampler_table_cache<> sampler_tables_;

        ID3D12PipelineState* mip_pipeline(format fmt);
        std::mutex mip_mutex_;
        winrt::com_ptr<ID3D12RootSignature> mip_root_;
        winrt::com_ptr<ID3DBlob> mip_vs_, mip_color_ps_, mip_depth_ps_;
        std::unordered_map<format, winrt::com_ptr<ID3D12PipelineState>> mip_pipelines_;

        // The signatures map owns this immutable object until device teardown.
        std::atomic<ID3D12CommandSignature*> cached_dispatch_{nullptr};
        std::mutex signature_mutex_;
        std::unordered_map<uint64_t, winrt::com_ptr<ID3D12CommandSignature>> signatures_;

        // CreatePipelineLibrary may retain the supplied memory for its lifetime.
        std::vector<uint8_t> pipeline_library_data_;
        winrt::com_ptr<ID3D12PipelineLibrary> pipeline_library_;
        // the library synchronises itself except for loads of one name from several threads: those take the
        // stripe of their name, so compile threads load different pipelines at once. stores and
        // serialization stay under library_mutex_ so a serialized size cannot change before the copy
        std::mutex library_mutex_;
        struct library_stripe {
            std::mutex mutex;
            std::unordered_set<std::wstring> stored;
        };
        std::array<library_stripe, 8> library_stripes_;
        library_stripe& stripe_for(uint64_t key) { return library_stripes_[key % library_stripes_.size()]; }
        void store_pipeline(uint64_t key, const std::wstring& name, ID3D12PipelineState* pipeline);

        struct pipeline_job;
        void run_pipeline_job(pipeline_job& job);
        void compile_worker();
        void start_compile_threads();
        void stop_compile_threads();
        void drain_pipeline_jobs();
        std::mutex compile_mutex_;
        std::condition_variable compile_wake_, compile_idle_;
        std::deque<std::shared_ptr<pipeline_job>> compile_queue_;
        std::vector<std::thread> compile_threads_;
        uint32_t compile_running_ = 0;
        bool compile_stop_ = false;
        std::atomic<uint64_t> pipelines_pending_{0};

        std::mutex pools_mutex_;
        std::unordered_map<std::thread::id, std::unique_ptr<thread_pools>> thread_pools_;
        static inline std::atomic<uint64_t> next_id_{1};
        const uint64_t id_ = next_id_.fetch_add(1, std::memory_order_relaxed);

        struct frame_groups {
            std::vector<bind_group_handle> groups;
        };
        std::vector<frame_groups> frame_groups_;
        std::mutex frame_group_mutex_;
        // per_frame groups take their descriptors from a fixed region of resource_heap_ per frame slot, bumped
        // without a lock and reset when the slot comes round again (its frame has completed by then)
        static constexpr uint32_t ring_per_slot_ = 16384;
        uint32_t ring_base_ = 0;
        std::array<std::atomic<uint32_t>, 4> ring_used_{};

        retire_queue retire_;
        bool in_frame_ = false;
        uint64_t frame_ = 0;
        uint32_t slot_ = 0;
        std::vector<queue_serials> slot_serials_;
        // Lower bounds proved on the frame thread for this device's monotonic queues.
        queue_serials frame_completed_{};
        winrt::com_ptr<ID3D12InfoQueue> info_queue_;
        detail::submit_thread submissions_;
    };

    std::unique_ptr<conduit::swapchain> make_swapchain(device& device, const swapchain_desc& desc);
}
