#pragma once
#include <conduit/types.hpp>
#include <array>
#include <span>

namespace conduit::detail {
    struct mip_states {
        state read, write;
        state initial = state::copy_dst;
        state final = state::copy_dst;
    };

    // Only the initial destination range is overwritten by the blits. The
    // final transition to copy_dst in a legacy chain must preserve its data.
    constexpr bool overwritten_mips(const texture_barrier& b, uint32_t levels) {
        return levels > 1 && b.after == state::copy_dst && b.range.base_mip == 1 && b.range.mip_count == levels - 1 &&
               b.range.base_layer == 0 && b.range.layer_count == 1;
    }

    // Every output is read by the next pass. The last level is the only
    // subresource still in the write state when the chain finishes.
    template <class Barrier, class Generate>
    void record_mip_chain(texture_handle texture, uint32_t levels, mip_states states, Barrier&& barrier,
                          Generate&& generate) {
        if (levels < 2)
            return;
        std::array<texture_barrier, 2> batch;
        size_t count = 0;
        const auto transition = [&](uint32_t first, uint32_t length, state from, state to) {
            if (from != to)
                batch[count++] = {texture, from, to, {first, length, 0, 1}};
        };
        const auto flush = [&] {
            if (count)
                barrier(std::span<const texture_barrier>(batch.data(), count));
            count = 0;
        };
        for (uint32_t i = 1; i < levels; ++i) {
            transition(i - 1, 1, i == 1 ? states.initial : states.write, states.read);
            // Vulkan can prepare every blit destination with one subresource range.
            if (states.write != state::copy_dst)
                transition(i, 1, states.initial, states.write);
            else if (i == 1)
                transition(1, levels - 1, states.initial, states.write);
            flush();
            generate(i);
        }
        transition(0, levels - 1, states.read, states.final);
        transition(levels - 1, 1, states.write, states.final);
        flush();
    }

    inline constexpr size_t mip_batch_limit = 16;

    inline bool valid_mip_batch(std::span<const texture_handle> textures, std::span<const state> initial) {
        if (textures.size() < 2 || textures.size() > mip_batch_limit || initial.size() != textures.size())
            return false;
        for (size_t i = 0; i < textures.size(); ++i) {
            if (!textures[i])
                return false;
            for (size_t j = 0; j < i; ++j)
                if (textures[i] == textures[j])
                    return false;
        }
        return true;
    }

    // Only adjacent levels of the same chain depend on each other. Record one
    // dependency per level across all images, preserving each image's entry state.
    template <class Barrier, class Generate>
    void record_sampled_batch(std::span<const texture_handle> textures, std::span<const state> initial,
                              uint32_t levels, state read, state write, Barrier&& barrier, Generate&& generate) {
        if (levels < 2 || textures.size() > mip_batch_limit || textures.size() != initial.size())
            return;
        std::array<texture_barrier, 2 * mip_batch_limit> batch;
        size_t used = 0;
        const auto add = [&](texture_handle h, uint32_t first, uint32_t count, state before, state after) {
            if (before != after)
                batch[used++] = {h, before, after, {first, count, 0, 1}};
        };
        const auto flush = [&] {
            if (used)
                barrier(std::span<const texture_barrier>(batch.data(), used));
            used = 0;
        };
        for (uint32_t level = 1; level < levels; ++level) {
            for (size_t i = 0; i < textures.size(); ++i) {
                add(textures[i], level - 1, 1, level == 1 ? initial[i] : write, read);
                if (write != state::copy_dst)
                    add(textures[i], level, 1, initial[i], write);
                else if (level == 1)
                    add(textures[i], 1, levels - 1, initial[i], write);
            }
            flush();
            generate(level);
        }
        for (auto h : textures) {
            add(h, 0, levels - 1, read, state::shader_read);
            add(h, levels - 1, 1, write, state::shader_read);
        }
        flush();
    }
}
