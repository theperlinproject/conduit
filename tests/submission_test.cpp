#include <conduit/conduit.hpp>
#include "common/command_bytes.hpp"
#include "common/program_binary_cache.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <thread>

using namespace conduit;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (false)
namespace conduit { std::vector<std::string> null_device_take_errors(device&); }

static buffer_handle make_buffer(device& dev, uint64_t size, buffer_usage usage, memory_class mem = memory_class::gpu_only) {
    buffer_desc d;
    d.size = size;
    d.usage = usage;
    d.memory = mem;
    return dev.create_buffer(d);
}

static void test_ranges() {
    buffer_desc desc;
    desc.size = 20 * 10000;
    desc.usage = buffer_usage::indirect;
    indirect_draw_batch batch;
    for (uint32_t i = 0; i < 10000; ++i)
        CHECK(batch.add({buffer_handle{1}, uint64_t(i) * 20, 1, 0}));
    CHECK(batch.ranges().size() == 1 && batch.ranges()[0].count == 10000);
    CHECK(valid_indexed_draw_range(desc, batch.ranges()[0]));
    CHECK(!valid_indexed_draw_range(desc, {buffer_handle{1}, 4, 10000, 20}));
    CHECK(!valid_indexed_draw_range(desc, {buffer_handle{1}, UINT64_MAX - 3, 1, 20}));
    CHECK(!batch.add({buffer_handle{1}, 0, 2, 12}));
    CHECK(!batch.add({buffer_handle{1}, 1, 1, 20}));
    indexed_draw_range run{buffer_handle{1}, 0, 4, 24};
    CHECK(!merge_indexed_draw_ranges(run, {buffer_handle{1}, 96, 2, 24}, 5));
    CHECK(!merge_indexed_draw_ranges(run, {buffer_handle{2}, 96, 2, 24}));
    CHECK(merge_indexed_draw_ranges(run, {buffer_handle{1}, 96, 2, 24}, 6));
    CHECK(run.count == 6);
    detail::command_bytes stream;
    stream.append(uint32_t{10}, run);
    CHECK(stream.patch_tail<indexed_draw_range>([](auto& r) { r.count = 8; return true; }));
    indexed_draw_range patched;
    std::memcpy(&patched, stream.data() + sizeof(uint32_t), sizeof(patched));
    CHECK(patched.count == 8 && patched.offset == 0);
    CHECK(!stream.patch_tail<indexed_draw_range>([](auto& r) { r.count = 0; return false; }));
    std::memcpy(&patched, stream.data() + sizeof(uint32_t), sizeof(patched));
    CHECK(patched.count == 8);
    std::mt19937 rng(73);
    for (int t = 0; t < 5000; ++t) {
        batch.clear();
        uint64_t off = 0;
        uint32_t expected = 0, total = 0;
        for (int n = 0; n < 64; ++n) {
            const uint32_t count = 1 + rng() % 8;
            if (!n || rng() % 4 == 0) { off += 20; ++expected; }
            CHECK(batch.add({buffer_handle{1}, off, count, 20}));
            off += count * 20;
            total += count;
        }
        CHECK(batch.ranges().size() == expected);
        uint32_t observed = 0;
        for (const auto& r : batch.ranges()) observed += r.count;
        CHECK(observed == total);
    }
}

static void test_uploads(device& dev, bool prefer_copy) {
    auto src = make_buffer(dev, 256, buffer_usage::copy_src, memory_class::upload);
    auto dst = make_buffer(dev, 256, buffer_usage::copy_src | buffer_usage::copy_dst);
    auto dst2 = make_buffer(dev, 256, buffer_usage::copy_src | buffer_usage::copy_dst);
    auto read = make_buffer(dev, 512, buffer_usage::copy_dst, memory_class::readback);
    auto fence = dev.create_fence();
    for (unsigned i = 0; i < 256; ++i) dev.map(src)[i] = static_cast<uint8_t>(i ^ 0xA5);
    dev.flush(src, 0, 256);
    buffer_upload_batch batch;
    CHECK(batch.add({dst, 0, src, 0, 64, state::copy_src}));
    CHECK(batch.add({dst, 64, src, 64, 192, state::copy_src}));
    CHECK(batch.copy_count() == 1);
    CHECK(batch.add({dst2, 0, src, 0, 128, state::copy_src}));
    CHECK(batch.add({dst2, 128, src, 128, 128, state::copy_src}));
    CHECK(batch.copy_count() == 2);
    CHECK(batch.submit(dev, {fence, 1}, prefer_copy));
    CHECK(batch.uses_copy_queue() == prefer_copy);
    CHECK(!batch.add({dst, 0, src, 0, 4, state::copy_src}));
    CHECK(batch.acquire(dev));
    CHECK(!batch.pending());
    auto* cl = dev.acquire_command_list(queue_type::graphics);
    cl->copy_buffer(read, 0, dst, 0, 256);
    cl->copy_buffer(read, 256, dst2, 0, 256);
    dev.submit(queue_type::graphics, cl);
    CHECK(dev.wait_fence(fence, 1));
    CHECK(std::memcmp(dev.map(src), dev.map(read), 256) == 0);
    CHECK(std::memcmp(dev.map(src), dev.map(read) + 256, 256) == 0);
    CHECK(null_device_take_errors(dev).empty());
    batch.clear();
    CHECK(batch.add({dst, 0, src, 0, 128, state::copy_src}));
    CHECK(batch.add({dst, 64, src, 64, 128, state::copy_src}));
    const auto submits = dev.stats().submits;
    CHECK(!batch.submit(dev, {fence, 2}, prefer_copy));
    CHECK(dev.stats().submits == submits);
    batch.clear();
    CHECK(batch.add({dst, 0, src, 0, 260, state::copy_src}));
    CHECK(!batch.submit(dev, {fence, 2}, prefer_copy));
    CHECK(!batch.add({dst, 0, src, 0, 4, state::depth_read}));
    for (auto h : {src, dst, dst2, read}) dev.destroy(h);
    dev.destroy(fence);
    dev.wait_idle();
}

static void test_gpu_cull(device& dev) {
    const uint8_t blob[] = {0, 0, 0, 0};
    shader_desc sd;
    sd.stage = shader_stage::compute;
    sd.code = blob;
    auto shader = dev.create_shader(sd);
    auto layout = dev.create_pipeline_layout({});
    auto pipe = dev.create_compute_pipeline({shader, layout});
    auto args = make_buffer(dev, 20 * 32, buffer_usage::storage | buffer_usage::indirect);
    auto count = make_buffer(dev, 16, buffer_usage::storage | buffer_usage::indirect | buffer_usage::copy_dst);
    auto* cl = dev.acquire_command_list(queue_type::graphics);
    cl->set_pipeline(pipe);
    gpu_cull_job job;
    job.draws = {args, 0, 32, 20};
    job.count_buffer = count;
    job.count_offset = 4;
    job.mode = gpu_draw_mode::compact_count;
    CHECK(record_gpu_cull(dev, *cl, job));
    job.args_before = state::indirect_argument;
    job.mode = gpu_draw_mode::fixed_slots;
    CHECK(record_gpu_cull(dev, *cl, job));
    job.draws.count = 33;
    CHECK(!record_gpu_cull(dev, *cl, job));
    const auto dispatches = dev.stats().dispatches;
    dev.submit(queue_type::graphics, cl);
    CHECK(dev.stats().dispatches == dispatches + 2);
    CHECK(null_device_take_errors(dev).empty());
    dev.destroy(args); dev.destroy(count); dev.destroy(pipe); dev.destroy(layout); dev.destroy(shader);
    dev.wait_idle();
}

static void test_fusion(device& dev) {
    texture_desc td;
    td.width = td.height = 16;
    td.format = format::rgba8_unorm;
    td.usage = texture_usage::color_target;
    auto target = dev.create_texture(td);
    std::array<render_pass_job, 8> jobs;
    int order = 0;
    for (auto& j : jobs) {
        j.desc.color_count = 1;
        j.desc.colors[0].texture = target;
        j.desc.colors[0].load = load_op::load;
        j.fuse_with_previous = true;
        j.context = &order;
        j.record = [](command_list&, void* data) { ++*static_cast<int*>(data); };
    }
    jobs[0].desc.colors[0].load = load_op::clear;
    jobs[7].desc.colors[0].store = store_op::dont_care;
    CHECK(can_fuse_render_passes(jobs[0].desc, jobs[1].desc));
    auto incompatible = jobs[1].desc;
    incompatible.colors[0].resolve = target;
    CHECK(!can_fuse_render_passes(jobs[0].desc, incompatible));
    incompatible = jobs[1].desc;
    incompatible.colors[0].mip = 1;
    CHECK(!can_fuse_render_passes(jobs[0].desc, incompatible));
    jobs[4].desc.colors[0].load = load_op::clear;
    auto* cl = dev.acquire_command_list(queue_type::graphics);
    cl->barrier(texture_barrier{target, state::undefined, state::color_target});
    CHECK(record_render_passes(*cl, jobs) == 2);
    CHECK(order == 8);
    dev.submit(queue_type::graphics, cl);
    CHECK(null_device_take_errors(dev).empty());
    dev.destroy(target);
    dev.wait_idle();
}

static void test_parallel(device& dev) {
    struct context { buffer_handle buffer; uint32_t value; std::atomic<unsigned>* seen; std::thread::id recorder_thread; };
    constexpr size_t n = 128;
    parallel_recorder recorder(4);
    std::array<context, n> ctx;
    std::array<recording_job, n> jobs;
    std::atomic<unsigned> seen{0};
    for (size_t i = 0; i < n; ++i) {
        ctx[i] = {make_buffer(dev, 16, buffer_usage::copy_dst, memory_class::readback), uint32_t(i), &seen};
        jobs[i] = {[](command_list& cl, void* data) noexcept {
            auto& c = *static_cast<context*>(data);
            cl.fill_buffer(c.buffer, 0, 16, c.value);
            c.recorder_thread = std::this_thread::get_id();
            // Ensure work is long enough for the persistent workers to participate in the regression.
            if (c.value % 32 == 0)
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            c.seen->fetch_add(1, std::memory_order_relaxed);
        }, &ctx[i]};
    }
    for (int i = 0; i < 40; ++i) {
        dev.begin_frame();
        const auto lists = recorder.record(dev, queue_type::graphics, jobs, true);
        CHECK(lists.size() == n);
        for (auto* list : lists) CHECK(list != nullptr);
        dev.submit(queue_type::graphics, submit_desc{lists, {}, {}});
        dev.end_frame();
        for (const auto& c : ctx) {
            uint32_t value = UINT32_MAX;
            std::memcpy(&value, dev.map(c.buffer), 4);
            CHECK(value == c.value);
        }
    }
    CHECK(seen == n * 40);
#ifndef __EMSCRIPTEN__
    bool other_thread = false;
    for (const auto& c : ctx)
        other_thread = other_thread || c.recorder_thread != std::this_thread::get_id();
    CHECK(other_thread);
#endif
    // Exercise dormant workers across changing epochs, including empty and serial batches.
    constexpr size_t sizes[] = {0, 1, 2, 128, 3, 0, 16, 2, 1, 128};
    for (unsigned round = 0; round < 100; ++round) {
        const size_t count = sizes[round % std::size(sizes)];
        const bool independent = (round % 3) != 0;
        const auto before = seen.load();
        for (size_t i = 0; i < count; ++i)
            ctx[i].value = uint32_t(128 * round + i);
        dev.begin_frame();
        const auto lists = recorder.record(dev, queue_type::graphics, std::span(jobs).first(count), independent);
        CHECK(lists.size() == count);
        for (auto* list : lists) CHECK(list != nullptr);
        if (!lists.empty()) dev.submit(queue_type::graphics, submit_desc{lists, {}, {}});
        dev.end_frame();
        CHECK(seen.load() == before + count);
        for (size_t i = 0; i < count; ++i) {
            uint32_t value = UINT32_MAX;
            std::memcpy(&value, dev.map(ctx[i].buffer), 4);
            CHECK(value == ctx[i].value);
            if (!independent || count == 1) CHECK(ctx[i].recorder_thread == std::this_thread::get_id());
        }
    }
    // Short batches may finish before a worker wakes. Immediately start
    // another epoch and verify that late workers cannot touch old job data.
    const auto shared = make_buffer(dev, 16, buffer_usage::copy_dst, memory_class::readback);
    std::array<context, 3> shortCtx{};
    std::array<recording_job, 3> shortJobs{};
    for (size_t i = 0; i < shortJobs.size(); ++i) {
        shortCtx[i] = {shared, 0, &seen, {}};
        shortJobs[i] = {[](command_list& cl, void* ptr) noexcept {
            auto& c = *static_cast<context*>(ptr);
            cl.fill_buffer(c.buffer, 0, 16, c.value);
            c.seen->fetch_add(1, std::memory_order_relaxed);
        }, &shortCtx[i]};
    }
    for (uint32_t round = 0; round < 2000; ++round) {
        const size_t count = 2 + round % 2;
        const auto before = seen.load();
        for (size_t i = 0; i < count; ++i)
            shortCtx[i].value = round * 4 + static_cast<uint32_t>(i);
        dev.begin_frame();
        const auto lists = recorder.record(dev, queue_type::graphics, std::span(shortJobs).first(count), true);
        CHECK(lists.size() == count);
        for (auto* list : lists) CHECK(list != nullptr);
        dev.submit(queue_type::graphics, submit_desc{lists, {}, {}});
        dev.end_frame();
        CHECK(seen.load() == before + count);
        uint32_t value = UINT32_MAX;
        std::memcpy(&value, dev.map(shared), 4);
        CHECK(value == shortCtx[count - 1].value);
    }
    dev.destroy(shared);
    CHECK(null_device_take_errors(dev).empty());
    for (const auto& c : ctx) dev.destroy(c.buffer);
    dev.wait_idle();
}

static void test_cache() {
    detail::program_binary_cache cache;
    CHECK(cache.insert("vertex source", {1, {0, 1, 2, 3}}));
    CHECK(cache.insert("compute source", {2, {1, 2, 3, 4, 5}}));
    const auto bytes = cache.encode();
    detail::program_binary_cache loaded;
    CHECK(loaded.decode(bytes));
    CHECK(loaded.find("compute source") && loaded.find("compute source")->format == 2);
    for (size_t i = 0; i < bytes.size(); ++i) CHECK(!loaded.decode(std::span(bytes).first(i)));
    CHECK(loaded.find("vertex source") != nullptr);
    loaded.erase("vertex source");
    CHECK(!loaded.find("vertex source"));
    CHECK(!loaded.insert("", {0, {1}}));
    auto path = std::filesystem::temp_directory_path() /
                ("conduit-submission-cache-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    adapter_info info;
    info.api = api::gles; info.name = "test driver"; info.driver_version = 99;
    CHECK(save_pipeline_cache_blob(path, info, "test-v1", bytes));
    CHECK(load_pipeline_cache(path, info, "test-v1") == bytes);
    CHECK(load_pipeline_cache(path, info, "test-v2").empty());
    auto different = info; different.driver_version++;
    CHECK(load_pipeline_cache(path, different, "test-v1").empty());
    CHECK(save_pipeline_cache_blob(path, info, "test-v1", std::span(bytes).first(4)));
    CHECK(load_pipeline_cache(path, info, "test-v1").size() == 4);
    { std::ofstream f(path, std::ios::binary | std::ios::app); f.put('x'); }
    CHECK(load_pipeline_cache(path, info, "test-v1").empty());
    std::filesystem::remove(path);
}

int main() {
    test_ranges();
    test_cache();
    auto instance = create_instance(api::none);
    auto dev = instance->create_device({});
    test_uploads(*dev, true);
    test_uploads(*dev, false);
    test_gpu_cull(*dev);
    test_fusion(*dev);
    test_parallel(*dev);
    std::printf("submission regressions: %d failures\n", failures);
    return failures ? 1 : 0;
}
