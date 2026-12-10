#include <conduit/submission.hpp>
#include <conduit/render_profile.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <numeric>
#include <thread>

namespace conduit {
    bool indirect_draw_batch::add(const indexed_draw_range& input) {
        if (!input.args || !input.count || input.offset % 4 ||
            indexed_draw_stride(input.stride) < sizeof(draw_indexed_indirect_command) || input.stride % 4)
            return false;
        if (!ranges_.empty() && merge_indexed_draw_ranges(ranges_.back(), input))
            return true;
        auto range = input;
        range.stride = indexed_draw_stride(range.stride);
        ranges_.push_back(range);
        return true;
    }

    bool indirect_draw_batch::record(device& dev, command_list& list) const {
        if (!dev.caps().features.indexed_indirect || list.queue() != queue_type::graphics)
            return false;
        for (const auto& range : ranges_) {
            const auto* desc = dev.get_desc(range.args);
            if (!desc || !valid_indexed_draw_range(*desc, range))
                return false;
        }
        for (const auto& range : ranges_)
            list.draw_indexed_indirect(range.args, range.offset, range.count, range.stride);
        return true;
    }

    namespace {
        bool validate_cull(device& dev, command_list& list, const gpu_cull_job& job, bool dispatch) {
            const auto& f = dev.caps().features;
            const auto* args = dev.get_desc(job.draws.args);
            if (!f.compute_dispatch || !f.indexed_indirect ||
                (list.queue() != queue_type::graphics && !(dispatch && list.queue() == queue_type::compute && f.async_compute)) ||
                !args || !has(args->usage, buffer_usage::storage) || args->memory != memory_class::gpu_only ||
                !valid_indexed_draw_range(*args, job.draws) || !job.groups_x || !job.groups_y || !job.groups_z)
                return false;
            if (job.mode == gpu_draw_mode::fixed_slots)
                return true;
            if (job.mode != gpu_draw_mode::compact_count || !f.draw_indirect_count || !f.multi_draw_indirect ||
                job.count_buffer == job.draws.args || job.count_offset % 4 ||
                job.draws.count > dev.caps().limits.max_indirect_draw_count ||
                (dev.get_api() == api::webgpu && indexed_draw_stride(job.draws.stride) != sizeof(draw_indexed_indirect_command)))
                return false;
            const auto* count = dev.get_desc(job.count_buffer);
            return count && count->memory == memory_class::gpu_only && has(count->usage, buffer_usage::storage) &&
                   has(count->usage, buffer_usage::indirect) && has(count->usage, buffer_usage::copy_dst) &&
                   job.count_offset <= count->size && count->size - job.count_offset >= 4;
        }
    }

    bool record_gpu_cull(device& dev, command_list& list, const gpu_cull_job& job) {
        if (!validate_cull(dev, list, job, true))
            return false;
        const bool compact = job.mode == gpu_draw_mode::compact_count;
        const buffer_barrier prepare[] = {{job.draws.args, job.args_before, state::shader_write},
                                          {job.count_buffer, job.count_before, state::copy_dst}};
        list.barrier({}, std::span(prepare, compact ? 2u : 1u));
        if (compact) {
            list.fill_buffer(job.count_buffer, job.count_offset, 4, 0);
            list.barrier(buffer_barrier{job.count_buffer, state::copy_dst, state::shader_write});
        }
        list.dispatch(job.groups_x, job.groups_y, job.groups_z);
        const buffer_barrier ready[] = {{job.draws.args, state::shader_write, state::indirect_argument},
                                        {job.count_buffer, state::shader_write, state::indirect_argument}};
        list.barrier({}, std::span(ready, compact ? 2u : 1u));
        return true;
    }

    bool record_gpu_draws(device& dev, command_list& list, const gpu_cull_job& job) {
        if (!validate_cull(dev, list, job, false))
            return false;
        const auto& r = job.draws;
        const uint32_t stride = indexed_draw_stride(r.stride);
        if (job.mode == gpu_draw_mode::compact_count)
            list.draw_indexed_indirect_count(r.args, r.offset, job.count_buffer, job.count_offset, r.count, stride);
        else
            list.draw_indexed_indirect(r.args, r.offset, r.count, stride);
        return true;
    }

    bool buffer_upload_batch::add(const buffer_upload& input) {
        constexpr state allowed = state::copy_src | state::copy_dst | state::vertex_buffer | state::index_buffer |
                                  state::uniform_buffer | state::indirect_argument | state::shader_read | state::shader_write;
        if (owner_ || pending_ || !input.dst || !input.src || input.dst == input.src || !input.bytes ||
            input.dst_offset % 4 || input.src_offset % 4 || input.bytes % 4 || input.after == state::undefined ||
            (static_cast<uint32_t>(input.after) & ~static_cast<uint32_t>(allowed)) ||
            input.bytes > (std::numeric_limits<uint64_t>::max)() - input.dst_offset ||
            input.bytes > (std::numeric_limits<uint64_t>::max)() - input.src_offset)
            return false;
        // Contiguous ranges from the same staging allocation collapse to one copy command.
        if (!copies_.empty()) {
            auto& last = copies_.back();
            if (last.dst == input.dst && last.src == input.src && last.after == input.after &&
                last.dst_offset + last.bytes == input.dst_offset && last.src_offset + last.bytes == input.src_offset) {
                last.bytes += input.bytes;
                return true;
            }
        }
        copies_.push_back(input);
        return true;
    }

    void buffer_upload_batch::clear() {
        if (pending_)
            return;
        copies_.clear();
        before_.clear();
        after_.clear();
        order_.clear();
        owner_ = nullptr;
        dedicated_ = false;
        completion_ = {};
    }

    bool buffer_upload_batch::submit(device& dev, fence_op completion, bool prefer_copy_queue) {
        if (owner_ || pending_ || copies_.empty() || !completion.fence || !completion.value)
            return false;
        const auto& features = dev.caps().features;
        const bool dedicated = prefer_copy_queue && features.dedicated_copy_queue && features.gpu_queue_waits;
        const queue_type queue = dedicated ? queue_type::copy : queue_type::graphics;
        before_.clear();
        after_.clear();
        order_.resize(copies_.size());
        std::iota(order_.begin(), order_.end(), size_t{0});
        const auto less = [&](size_t a, size_t b) {
            const auto& x = copies_[a];
            const auto& y = copies_[b];
            return x.dst.value < y.dst.value || (x.dst == y.dst && x.dst_offset < y.dst_offset);
        };
        if (!std::is_sorted(order_.begin(), order_.end(), less))
            std::sort(order_.begin(), order_.end(), less);
        const buffer_upload* previous = nullptr;
        for (size_t i : order_) {
            const auto& copy = copies_[i];
            const auto* dst = dev.get_desc(copy.dst);
            const auto* src = dev.get_desc(copy.src);
            if (!dst || !src || dst->memory != memory_class::gpu_only || dst->cross_queue || src->memory != memory_class::upload ||
                !has(dst->usage, buffer_usage::copy_dst) || !has(src->usage, buffer_usage::copy_src) ||
                copy.dst_offset > dst->size || copy.bytes > dst->size - copy.dst_offset ||
                copy.src_offset > src->size || copy.bytes > src->size - copy.src_offset)
                return false;
            if (previous && previous->dst == copy.dst) {
                if (previous->after != copy.after || previous->dst_offset + previous->bytes > copy.dst_offset)
                    return false;
            } else {
                before_.push_back({copy.dst, state::undefined, state::copy_dst, queue, queue});
                after_.push_back({copy.dst, state::copy_dst, copy.after, queue, queue_type::graphics});
            }
            previous = &copy;
        }
        command_list* list = dev.acquire_command_list(queue);
        if (!list)
            return false;
        list->barrier({}, before_);
        for (const auto& copy : copies_)
            list->copy_buffer(copy.dst, copy.dst_offset, copy.src, copy.src_offset, copy.bytes);
        list->barrier({}, after_);
        dev.submit(queue, submit_desc{std::span<command_list* const>(&list, 1), {}, std::span(&completion, 1), false});
        owner_ = &dev;
        completion_ = completion;
        pending_ = dedicated_ = dedicated;
        return true;
    }

    bool buffer_upload_batch::acquire(device& dev) {
        if (owner_ != &dev)
            return false;
        if (!pending_)
            return true;
        command_list* list = dev.acquire_command_list(queue_type::graphics);
        if (!list)
            return false;
        list->barrier({}, after_);
        dev.submit(queue_type::graphics,
                   submit_desc{std::span<command_list* const>(&list, 1), std::span(&completion_, 1), {}, false});
        pending_ = false;
        return true;
    }

    bool frame_compute_chain::init(device& dev) {
        if (owner_) return owner_ == &dev;
        const auto& f = dev.caps().features;
        if (!f.async_compute || !f.compute_dispatch || !f.gpu_queue_waits) return false;
        const auto graphics = dev.create_fence();
        const auto compute = dev.create_fence();
        if (!graphics || !compute) {
            if (graphics) dev.destroy(graphics);
            if (compute) dev.destroy(compute);
            return false;
        }
        owner_ = &dev;
        graphics_ = graphics; compute_ = compute;
        return true;
    }

    void frame_compute_chain::shutdown() {
        if (!owner_) return;
        owner_->destroy(graphics_); owner_->destroy(compute_);
        owner_ = nullptr;
        graphics_ = {}; compute_ = {};
        graphics_value_ = compute_value_ = 0;
        pending_ = released_ = false;
    }

    bool frame_compute_chain::ready() const {
        return owner_ && !pending_ && !released_ && graphics_value_ &&
            graphics_value_ != UINT64_MAX && compute_value_ != UINT64_MAX;
    }

    bool frame_compute_chain::submit_compute(command_list& list) {
        if (!ready() || list.queue() != queue_type::compute) return false;
        const fence_op wait{graphics_, graphics_value_};
        const fence_op signal{compute_, ++compute_value_};
        command_list* cmd = &list;
        owner_->submit(queue_type::compute, {{&cmd, 1}, {&wait, 1}, {&signal, 1}, false});
        pending_ = true;
        return true;
    }

    void frame_compute_chain::submit_graphics(device& dev, command_list& list, fence_op extra,
                                               bool wait_for_swapchain) {
        command_list* cmd = &list;
        submit_graphics(dev, std::span<command_list* const>(&cmd, 1), extra, wait_for_swapchain);
    }

    bool frame_compute_chain::submit_independent_graphics(device& dev, std::span<command_list* const> lists,
                                                           fence_op extra, bool wait_for_swapchain) {
        if (owner_ != &dev || !pending_ || lists.empty() ||
            std::ranges::any_of(lists, [](auto* cmd) { return !cmd || cmd->queue() != queue_type::graphics; })) return false;
        const auto waits = extra.fence && extra.value ? std::span<const fence_op>(&extra, 1) : std::span<const fence_op>{};
        dev.submit(queue_type::graphics, {lists, waits, {}, wait_for_swapchain});
        return true;
    }

    bool frame_compute_chain::submit_graphics_release(device& dev, std::span<command_list* const> lists,
                                                       fence_op extra, bool wait_for_swapchain) {
        if (owner_ != &dev || released_ || graphics_value_ == UINT64_MAX || lists.empty() ||
            std::ranges::any_of(lists, [](auto* cmd) { return !cmd || cmd->queue() != queue_type::graphics; })) return false;
        submit_graphics(dev, lists, extra, wait_for_swapchain);
        released_ = true;
        return true;
    }

    void frame_compute_chain::submit_graphics(device& dev, std::span<command_list* const> lists, fence_op extra,
                                               bool wait_for_swapchain) {
        if (lists.empty() || std::ranges::any_of(lists, [](auto* cmd) { return !cmd || cmd->queue() != queue_type::graphics; })) return;
        std::array<fence_op, 2> waits{};
        size_t count = 0;
        if (extra.fence && extra.value) waits[count++] = extra;
        const bool own = owner_ == &dev;
        if (own && pending_) waits[count++] = {compute_, compute_value_};
        fence_op signal{};
        if (own && !released_ && graphics_value_ != UINT64_MAX) signal = {graphics_, ++graphics_value_};
        dev.submit(queue_type::graphics, {lists, {waits.data(), count},
            signal.fence ? std::span<const fence_op>(&signal, 1) : std::span<const fence_op>{}, wait_for_swapchain});
        if (own) pending_ = released_ = false;
    }

    bool can_fuse_render_passes(const rendering_desc& first, const rendering_desc& next) {
        if (first.color_count != next.color_count || first.color_count > max_color_targets ||
            (!first.color_count && !first.depth.texture))
            return false;
        for (uint32_t i = 0; i < first.color_count; ++i) {
            const auto& a = first.colors[i];
            const auto& b = next.colors[i];
            if (!a.texture || a.texture != b.texture || a.mip != b.mip || a.layer != b.layer || a.resolve || b.resolve ||
                a.store != store_op::store || b.load != load_op::load)
                return false;
        }
        const auto& a = first.depth;
        const auto& b = next.depth;
        return a.texture == b.texture && (!a.texture || (a.mip == b.mip && a.layer == b.layer &&
            a.read_only == b.read_only && a.store == store_op::store && b.load == load_op::load));
    }

    size_t record_render_passes(command_list& list, std::span<const render_pass_job> jobs) {
        if (list.queue() != queue_type::graphics)
            return 0;
        for (const auto& job : jobs)
            if (job.desc.color_count > max_color_targets || (!job.desc.color_count && !job.desc.depth.texture))
                return 0;
        size_t passes = 0;
        for (size_t i = 0; i < jobs.size();) {
            size_t end = i + 1;
            while (end < jobs.size() && jobs[end].fuse_with_previous &&
                   can_fuse_render_passes(jobs[end - 1].desc, jobs[end].desc))
                ++end;
            auto desc = jobs[i].desc;
            const auto& last = jobs[end - 1].desc;
            for (uint32_t color = 0; color < std::min(desc.color_count, max_color_targets); ++color)
                desc.colors[color].store = last.colors[color].store;
            desc.depth.store = last.depth.store;
            list.begin_rendering(desc);
            for (; i < end; ++i)
                if (jobs[i].record)
                    jobs[i].record(list, jobs[i].context);
            list.end_rendering();
            ++passes;
        }
        return passes;
    }

    struct parallel_recorder::impl {
        std::vector<std::thread> pool;
        std::vector<command_list*> lists;
        std::mutex mutex;
        std::array<std::condition_variable, 16> wake;
        std::condition_variable done;
        std::atomic<size_t> next{0};
        std::span<const recording_job> jobs;
        device* dev = nullptr;
        queue_type queue = queue_type::graphics;
        size_t epoch = 0, running = 0, active = 0;
        bool stop = false;

        explicit impl(uint32_t count) {
#ifndef __EMSCRIPTEN__
            if (!count) {
                const auto host = query_system();
                const uint32_t hw = std::max(1u, host.logical_cores ? host.logical_cores : std::thread::hardware_concurrency());
                const uint32_t fast = host.performance_cores ? std::min(host.performance_cores, hw) : hw;
                count = fast > 2 ? std::min(fast - 2, host.mobile() ? 2u : 4u) : 0;
            }
            count = std::min(count, 16u);
            try {
                for (uint32_t i = 0; i < count; ++i)
                    pool.emplace_back([this, i] { worker(i); });
            } catch (...) {
                shutdown();
                throw;
            }
#else
            (void)count;
#endif
        }
        ~impl() { shutdown(); }
        void shutdown() {
            { std::lock_guard lock(mutex); stop = true; }
            for (size_t i = 0; i < pool.size(); ++i) wake[i].notify_one();
            for (auto& thread : pool)
                thread.join();
        }
        void record_one(size_t i) {
            command_list* list = nullptr;
            try {
                list = dev->acquire_command_list(queue);
            } catch (...) {
                // Leave a null entry: the owner decides how to recover without submitting partial work.
            }
            lists[i] = list;
            if (list && jobs[i].record)
                jobs[i].record(*list, jobs[i].context);
        }
        void run() {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) return;
                record_one(i);
            }
        }
        void worker(size_t index) {
            size_t seen = 0;
            for (;;) {
                std::unique_lock lock(mutex);
                wake[index].wait(lock, [&] { return stop || (index < active && seen != epoch); });
                if (stop)
                    return;
                seen = epoch;
                ++running;
                lock.unlock();
                run();
                lock.lock();
                if (--running == 0)
                    done.notify_one();
            }
        }
    };

    parallel_recorder::parallel_recorder(uint32_t workers) : impl_(std::make_unique<impl>(workers)) {}
    parallel_recorder::~parallel_recorder() = default;
    uint32_t parallel_recorder::workers() const { return static_cast<uint32_t>(impl_->pool.size()); }
    std::span<command_list* const> parallel_recorder::record(device& dev, queue_type queue,
                                                            std::span<const recording_job> jobs, bool independent) {
        auto& p = *impl_;
        p.lists.resize(jobs.size());
        p.dev = &dev;
        p.queue = queue;
        p.jobs = jobs;
        const auto backend = dev.get_api();
        const bool parallel = independent && jobs.size() >= 2 && !p.pool.empty() &&
                              (backend == api::vulkan || backend == api::d3d12 || backend == api::none || (backend == api::gles && queue == queue_type::graphics));
        if (!parallel) {
            for (size_t i = 0; i < jobs.size(); ++i) p.record_one(i);
            return p.lists;
        }
        p.next.store(0, std::memory_order_relaxed);
        {
            // The caller records work too. Wake at most one worker per
            // remaining job instead of making the entire pool contend for it.
            const size_t active = std::min(p.pool.size(), jobs.size() - 1);
            { std::lock_guard lock(p.mutex); p.active = active; ++p.epoch; }
            for (size_t i = 0; i < active; ++i) p.wake[i].notify_one();
        }
        p.run();
        {
            std::unique_lock lock(p.mutex);
            // All indices have been claimed. Close admission before waiting:
            // a worker that has not started cannot hold up a completed batch.
            // Workers already recording must finish before jobs/lists are reused.
            p.active = 0;
            p.done.wait(lock, [&] { return p.running == 0; });
        }
        return p.lists;
    }

    namespace {
        constexpr size_t max_cache = 128u * 1024u * 1024u;
        constexpr std::string_view cache_magic = "CDPCACHE1";
        uint64_t digest(std::span<const uint8_t> bytes) {
            uint64_t value = 14695981039346656037ull;
            for (uint8_t b : bytes) {
                value ^= b;
                value *= 1099511628211ull;
            }
            return value;
        }
        void append_u64(std::vector<uint8_t>& out, uint64_t value) {
            for (unsigned i = 0; i < 8; ++i)
                out.push_back(static_cast<uint8_t>(value >> (8 * i)));
        }
        uint64_t read_u64(const uint8_t* bytes) {
            uint64_t v = 0;
            for (unsigned i = 0; i < 8; ++i)
                v |= static_cast<uint64_t>(bytes[i]) << (8 * i);
            return v;
        }
        std::vector<uint8_t> cache_identity(const adapter_info& a, std::string_view key) {
            std::vector<uint8_t> out;
            for (uint64_t v : {static_cast<uint64_t>(a.api), static_cast<uint64_t>(a.vendor_id),
                              static_cast<uint64_t>(a.device_id), a.driver_version, static_cast<uint64_t>(a.api_version)})
                append_u64(out, v);
            for (std::string_view s : {std::string_view(a.name), std::string_view(a.driver_name), key}) {
                append_u64(out, s.size());
                out.insert(out.end(), s.begin(), s.end());
            }
            return out;
        }
    }

    std::vector<uint8_t> load_pipeline_cache(const std::filesystem::path& path, const adapter_info& adapter,
                                             std::string_view application_key) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in)
            return {};
        const auto end = in.tellg();
        const auto identity = cache_identity(adapter, application_key);
        const size_t header = cache_magic.size() + 24;
        if (end < 0 || static_cast<uint64_t>(end) > max_cache || static_cast<uint64_t>(end) < header)
            return {};
        std::vector<uint8_t> data(static_cast<size_t>(end));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size())) ||
            !std::equal(cache_magic.begin(), cache_magic.end(), data.begin()))
            return {};
        const uint8_t* p = data.data() + cache_magic.size();
        const uint64_t id_size = read_u64(p), payload_size = read_u64(p + 8), checksum = read_u64(p + 16);
        if (id_size != identity.size() || id_size > data.size() - header || payload_size != data.size() - header - id_size ||
            !std::equal(identity.begin(), identity.end(), data.begin() + header))
            return {};
        const auto payload = std::span(data).subspan(header + static_cast<size_t>(id_size));
        if (digest(payload) != checksum)
            return {};
        return {payload.begin(), payload.end()};
    }

    bool save_pipeline_cache_blob(const std::filesystem::path& path, const adapter_info& adapter,
                                  std::string_view application_key, std::span<const uint8_t> data) {
        const auto identity = cache_identity(adapter, application_key);
        const size_t header_size = cache_magic.size() + 24;
        if (data.empty() || identity.size() > max_cache - header_size || data.size() > max_cache - header_size - identity.size())
            return false;
        std::vector<uint8_t> header(cache_magic.begin(), cache_magic.end());
        append_u64(header, identity.size());
        append_u64(header, data.size());
        append_u64(header, digest(data));
        header.insert(header.end(), identity.begin(), identity.end());
        // Save from one owner thread/process per cache path. Keep the previous file on an unsuccessful write/rename.
        auto temp = path;
        temp += ".tmp";
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out)
            return false;
        out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        out.close();
        std::error_code error;
        if (out) {
            std::filesystem::rename(temp, path, error);
            if (!error)
                return true;
        }
        std::filesystem::remove(temp, error);
        return false;
    }
    bool save_pipeline_cache(const std::filesystem::path& path, device& dev, std::string_view application_key) {
        if (!dev.caps().features.pipeline_cache_blob)
            return false;
        const auto data = dev.serialize_pipeline_cache();
        return save_pipeline_cache_blob(path, dev.caps().adapter, application_key, data);
    }
}
