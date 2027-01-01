// A copy from a buffer into a part of a texture, away from its first corner.
#include <conduit/device.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

using namespace conduit;

int main(int argc, char** argv) {
    const bool strict = std::getenv("CONDUIT_REQUIRE_NATIVE_GPU") != nullptr;
    const std::string_view name = argc > 1 ? argv[1] : "d3d11";
    const api which = name == "d3d12"    ? api::d3d12
                      : name == "vulkan" ? api::vulkan
                      : name == "metal"  ? api::metal
                      : name == "gles"   ? api::gles
                                         : api::d3d11;
    instance_options io;
    io.validation = true;
    auto inst = create_instance(which, io);
    if (!inst)
        return strict ? 1 : 77;
    device_options opts;
    opts.validation = true;
    bool found = false;
    for (const auto& a : inst->adapters())
        if (a.usable) {
            opts.adapter_index = a.index;
            found = true;
            break;
        }
    if (!found)
        return strict ? 1 : 77;
    auto dev = inst->create_device(opts);
    if (!dev)
        return strict ? 1 : 77;

    constexpr uint32_t size = 32, part = 8, left = 20, top = 12;
    const uint32_t align = std::max(1u, dev->caps().limits.copy_row_pitch_alignment);
    const uint32_t pitch = (size * 4 + align - 1) / align * align;
    texture_desc td;
    td.width = td.height = size;
    td.format = format::rgba8_unorm;
    td.usage = texture_usage::sampled | texture_usage::copy_src | texture_usage::copy_dst;
    const auto texture = dev->create_texture(td);
    buffer_desc bd;
    bd.size = static_cast<uint64_t>(pitch) * size;
    bd.usage = buffer_usage::copy_src;
    bd.memory = memory_class::upload;
    const auto whole = dev->create_buffer(bd), patch = dev->create_buffer(bd);
    bd.usage = buffer_usage::copy_dst;
    bd.memory = memory_class::readback;
    const auto readback = dev->create_buffer(bd);
    if (!texture || !whole || !patch || !readback || !dev->map(whole) || !dev->map(patch))
        return 2;
    std::fill_n(static_cast<uint8_t*>(dev->map(whole)), bd.size, uint8_t{10});
    // Every texel of the patch is different. What lies behind it must not be read.
    auto* to = static_cast<uint8_t*>(dev->map(patch));
    std::fill_n(to, bd.size, uint8_t{255});
    const auto value = [](uint32_t x, uint32_t y) {
        return static_cast<uint8_t>(100 + y * part + x);
    };
    for (uint32_t y = 0; y < part; y++)
        for (uint32_t x = 0; x < part; x++)
            std::fill_n(to + y * pitch + x * 4, 4, value(x, y));
    dev->flush(whole, 0, bd.size);
    dev->flush(patch, 0, bd.size);

    dev->begin_frame();
    auto* list = dev->acquire_command_list(queue_type::graphics);
    if (!list)
        return 3;
    list->barrier(buffer_barrier{whole, state::undefined, state::copy_src});
    list->barrier(buffer_barrier{patch, state::undefined, state::copy_src});
    list->barrier(texture_barrier{texture, state::undefined, state::copy_dst, {}});
    buffer_texture_copy copy;
    copy.width = copy.height = size;
    copy.buffer_row_pitch = pitch;
    list->copy_buffer_to_texture(texture, whole, std::span<const buffer_texture_copy>(&copy, 1));
    list->barrier(texture_barrier{texture, state::copy_dst, state::copy_dst, {}});
    buffer_texture_copy piece = copy;
    piece.x = left;
    piece.y = top;
    piece.width = piece.height = part;
    list->copy_buffer_to_texture(texture, patch, std::span<const buffer_texture_copy>(&piece, 1));
    list->barrier(texture_barrier{texture, state::copy_dst, state::copy_src, {}});
    list->copy_texture_to_buffer(readback, texture, std::span<const buffer_texture_copy>(&copy, 1));
    dev->submit(queue_type::graphics, list);
    dev->end_frame();
    dev->wait_idle();
    dev->invalidate(readback, 0, bd.size);
    const auto* data = static_cast<const uint8_t*>(dev->map(readback));
    if (!data)
        return 4;
    int wrong = 0;
    for (uint32_t y = 0; y < size; y++)
        for (uint32_t x = 0; x < size; x++) {
            const bool inside = x >= left && x < left + part && y >= top && y < top + part;
            const uint8_t expected = inside ? value(x - left, y - top) : uint8_t{10};
            const uint8_t got = data[y * pitch + x * 4];
            if (got != expected && wrong++ < 5)
                std::fprintf(stderr, "%u,%u is %u instead of %u\n", x, y, got, expected);
        }
    if (wrong) {
        std::fprintf(stderr, "%d texels of a partial copy are wrong\n", wrong);
        return 5;
    }
    std::puts("partial copy readback passed");
}
