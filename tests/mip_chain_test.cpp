#include "common/mip_chain.hpp"
#include "d3d12/mip_views.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>

using namespace conduit;

static void check(bool ok) {
    if (!ok)
        std::abort();
}

static void verify(uint32_t levels, state read, state write, state initial = state::copy_dst,
                   state final = state::copy_dst) {
    std::array<state, 32> states;
    states.fill(initial);
    uint32_t discarded = 0, records = 0, batches = 0, passes = 0;
    detail::record_mip_chain(
        {}, levels, {read, write, initial, final},
        [&](std::span<const texture_barrier> barriers) {
            ++batches;
            records += static_cast<uint32_t>(barriers.size());
            check(!barriers.empty() && barriers.size() <= 2);
            for (const auto& b : barriers) {
                check(b.before != b.after && b.range.base_layer == 0 && b.range.layer_count == 1);
                check(b.src_queue == queue_type::graphics && b.dst_queue == queue_type::graphics);
                const auto end = b.range.base_mip + b.range.mip_count;
                check(end <= levels);
                check(!detail::overwritten_mips(b, 0));
                if (write == state::copy_dst && detail::overwritten_mips(b, levels)) {
                    check(!passes && b.range.base_mip > 0 && end == levels);
                    discarded += b.range.mip_count;
                }
                for (auto i = b.range.base_mip; i < end; ++i) {
                    check(states[i] == b.before);
                    states[i] = b.after;
                }
            }
        },
        [&](uint32_t level) {
            check(level == ++passes && level < levels);
            check(states[level - 1] == read && states[level] == write);
        });
    check(batches == (levels > 1 ? levels : 0));
    if (levels >= 2 && write == state::copy_dst && initial == state::color_target && final == state::shader_read)
        check(records == levels + 2);
    const bool discard = levels > 1 && write == state::copy_dst && initial != state::copy_dst;
    check(discarded == (discard ? levels - 1 : 0));
    check(passes == (levels ? levels - 1 : 0));
    for (unsigned i = 0; i < states.size(); ++i)
        check(states[i] == (levels > 1 && i < levels ? final : initial));
}

static void verify_batch(uint32_t count, uint32_t levels, state read, state write) {
    std::array<texture_handle, detail::mip_batch_limit> handles{};
    std::array<state, detail::mip_batch_limit> initial{};
    constexpr std::array inputs{state::color_target, state::copy_dst, state::shader_read,       state::depth_write,
                                state::shader_write, state::copy_src, state::depth_read_sampled};
    std::array<std::array<state, 32>, detail::mip_batch_limit> states{};
    for (uint32_t i = 0; i < count; ++i) {
        handles[i] = texture_handle{i + 1};
        initial[i] = inputs[i % inputs.size()];
        states[i].fill(initial[i]);
    }
    const auto textures = std::span(handles).first(count);
    const auto before = std::span(initial).first(count);
    check(detail::valid_mip_batch(textures, before));
    check(!detail::valid_mip_batch(textures, before.first(1)));
    uint32_t batches = 0, passes = 0;
    detail::record_sampled_batch(
        textures, before, levels, read, write,
        [&](std::span<const texture_barrier> batch) {
            ++batches;
            check(!batch.empty() && batch.size() <= 2 * count);
            for (const auto& barrier : batch) {
                const auto index = barrier.texture.value - 1;
                check(index < count);
                const auto& range = barrier.range;
                check(range.base_mip + range.mip_count <= levels);
                for (auto i = range.base_mip; i < range.base_mip + range.mip_count; ++i) {
                    check(states[index][i] == barrier.before);
                    states[index][i] = barrier.after;
                }
            }
        },
        [&](uint32_t level) {
            check(level == ++passes);
            for (uint32_t i = 0; i < count; ++i)
                check(states[i][level - 1] == read && states[i][level] == write);
        });
    check(batches == levels && passes == levels - 1);
    for (uint32_t i = 0; i < count; ++i)
        for (uint32_t level = 0; level < levels; ++level)
            check(states[i][level] == state::shader_read);
    handles[1] = handles[0];
    check(!detail::valid_mip_batch(textures, before));
    handles[1] = {};
    check(!detail::valid_mip_batch(textures, before));
}

int main() {
    for (uint32_t n = 2; n <= detail::mip_batch_limit; ++n)
        for (uint32_t levels = 2; levels <= 32; ++levels) {
            verify_batch(n, levels, state::copy_src, state::copy_dst);
            verify_batch(n, levels, state::shader_read, state::color_target);
            verify_batch(n, levels, state::shader_read, state::depth_write);
        }
    using d3d12::mip_views;
    mip_views views;
    check(views.acquire(0) == mip_views::invalid);
    check(views.acquire(mip_views::stride + 1) == mip_views::invalid);
    for (uint32_t i = 0; i < mip_views::capacity; i += mip_views::stride)
        check(views.acquire(mip_views::stride) == i);
    check(views.acquire(1) == mip_views::invalid);
    for (auto offset : {0u, mip_views::stride * 7, mip_views::capacity - mip_views::stride}) {
        views.release(offset);
        check(views.acquire(11) == offset);
        check(views.acquire(1) == mip_views::invalid);
    }
    for (uint32_t levels = 0; levels <= 32; ++levels) {
        verify(levels, state::copy_src, state::copy_dst);
        verify(levels, state::shader_read_fragment, state::color_target);
        verify(levels, state::shader_read_fragment, state::depth_write);
        for (auto initial : {state::copy_dst, state::color_target, state::depth_write, state::shader_read,
                             state::shader_write, state::copy_src, state::depth_read_sampled}) {
            verify(levels, state::copy_src, state::copy_dst, initial, state::shader_read);
            if (initial != state::copy_dst)
                verify(levels, state::copy_src, state::copy_dst, initial, state::copy_dst);
            verify(levels, state::shader_read, state::color_target, initial, state::shader_read);
            verify(levels, state::shader_read, state::depth_write, initial, state::shader_read);
        }
    }
    std::puts("Vulkan blit and D3D12 color/depth mip transitions passed");
}
