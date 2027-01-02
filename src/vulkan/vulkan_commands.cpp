#include <conduit/frame_regions.hpp>
#include "common/mip_chain.hpp"
#include "vulkan/vulkan_device.hpp"

#include "vulkan/vulkan_convert.hpp"
#include "common/fill_range.hpp"
#include "common/native_buffer_range.hpp"
#include <conduit/submission.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace conduit::vk {
    namespace {
        template <class T, size_t N> class small_array {
        public:
            explicit small_array(size_t capacity) {
                if (capacity > N) {
                    heap_.resize(capacity);
                    data_ = heap_.data();
                }
            }
            void push(const T& value) { data_[size_++] = value; }
            const T* data() const { return data_; }
            size_t size() const { return size_; }

        private:
            T inline_[N];
            std::vector<T> heap_;
            T* data_ = inline_;
            size_t size_ = 0;
        };
    }

    void cmd_list::fail(const std::string& message) {
        device_.report_error(message);
    }

    void cmd_list::begin() {
        pipeline_ = {};
        pipeline_handle_ = {};
        have_pipeline_ = false;
        pipeline_pending_ = false;
        in_rendering_ = false;
        groups_ = {};
        dynamic_offsets_ = {};
        dynamic_counts_ = {};
        validated_groups_ = {};
        native_sets_ = {};
        layout_sets_ = 0xFu;
        dirty_sets_ = 0;
        push_.fill(0);
        sent_push_.reset();
        push_dirty_ = false;
        push_used_ = 0;
        color_formats_.fill(format::unknown);
        color_count_ = 0;
        depth_format_ = format::unknown;
        have_index_ = false;
        index_capacity_ = 0;
        vertex_mask_ = vertex_dirty_ = 0;
        invalid_ = false;
        have_viewport_ = have_scissor_ = false;
        vbuffers_.fill(VK_NULL_HANDLE);
        voffsets_.fill(0);
        ibuffer_ = VK_NULL_HANDLE;
        vhandles_.fill(buffer_handle{});
        ihandle_ = {};
        stencil_ref_ = 0;
        have_stencil_ref_ = false;
        open_labels_ = 0;
        counters_ = {};

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        device_.fn_.vkBeginCommandBuffer(cmd_, &bi);
        split_pass_ = false;
        if (device_.linked_)
            device_.fn_.vkCmdSetDeviceMask(cmd_, 1);
    }

    void cmd_list::end() {
        if (in_rendering_) {
            fail("command list ended inside a rendering pass");
            if (device_.dynamic_rendering_)
                device_.fn_.vkCmdEndRendering(cmd_);
            else
                device_.fn_.vkCmdEndRenderPass(cmd_);
            in_rendering_ = false;
        }
        vertex_dirty_ = 0; // Undrawn staged bindings have no consumers.
        device_.fn_.vkEndCommandBuffer(cmd_);
    }

    void cmd_list::barrier(std::span<const texture_barrier> textures, std::span<const buffer_barrier> buffers) {
        record_barriers(textures, buffers, 0);
    }

    void cmd_list::record_barriers(std::span<const texture_barrier> textures, std::span<const buffer_barrier> buffers,
                                   uint32_t blit_levels) {
        if (in_rendering_)
            fail("barrier recorded inside a rendering pass");
        std::vector<VkImageMemoryBarrier2>& images = barrier_images_;
        std::vector<VkBufferMemoryBarrier2>& bufs = barrier_buffers_;
        images.clear();
        bufs.clear();

        for (const texture_barrier& tb : textures) {
            texture_rec* tex = device_.textures_.get(tb.texture);
            if (!tex) {
                fail("barrier on an unknown texture");
                continue;
            }
            if (device_.use_validator_ && (tb.src_queue == tb.dst_queue || queue_ == tb.src_queue))
                device_.validator_.barrier(tb);
            if (tb.src_queue == tb.dst_queue && tb.before == state::shader_write && tb.after == state::shader_write) {
                auto dependency = storage_dependency(*tex);
                const auto range = resolve_range(tb.range, tex->desc);
                dependency.subresourceRange = {tex->aspect, range.base_mip, range.mip_count, range.base_layer,
                                               range.layer_count};
                images.push_back(dependency);
                continue;
            }
            const bool depth = (tex->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
            const state_use src = use_of(tb.before, queue_, depth, device_.caps_.features.tessellation_shaders,
                                         device_.caps_.features.geometry_shaders);
            const state_use dst = use_of(tb.after, queue_, depth, device_.caps_.features.tessellation_shaders,
                                         device_.caps_.features.geometry_shaders);

            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = src.stages;
            b.srcAccessMask = src.access;
            b.dstStageMask = dst.stages;
            b.dstAccessMask = dst.access;
            // Retain the full dependency on earlier readers and writers, but
            // let the driver discard the previous contents of overwritten levels.
            b.oldLayout = detail::overwritten_mips(tb, blit_levels) ? VK_IMAGE_LAYOUT_UNDEFINED : src.layout;
            b.newLayout = dst.layout;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            const uint32_t src_family = device_.queues_[static_cast<size_t>(tb.src_queue)].family;
            const uint32_t dst_family = device_.queues_[static_cast<size_t>(tb.dst_queue)].family;
            const bool ownership = src_family != dst_family && !tex->desc.cross_queue;
            if (ownership) {
                b.srcQueueFamilyIndex = src_family;
                b.dstQueueFamilyIndex = dst_family;
            }
            if (tb.src_queue != tb.dst_queue) {
                if (queue_ == tb.src_queue) {
                    b.dstStageMask = 0;
                    b.dstAccessMask = 0;
                } else {
                    b.srcStageMask = 0;
                    b.srcAccessMask = 0;
                    // With no queue-family ownership transfer, the release already changed layout.
                    if (!ownership)
                        b.oldLayout = b.newLayout;
                }
            }
            b.image = tex->image;
            const subresource_range r = resolve_range(tb.range, tex->desc);
            b.subresourceRange = {tex->aspect, r.base_mip, r.mip_count, r.base_layer, r.layer_count};
            images.push_back(b);
        }

        for (const buffer_barrier& bb : buffers) {
            buffer_rec* buf = device_.buffers_.get(bb.buffer);
            if (!buf) {
                fail("barrier on an unknown buffer");
                continue;
            }
            if (device_.use_validator_ && (bb.src_queue == bb.dst_queue || queue_ == bb.src_queue))
                device_.validator_.barrier(bb);
            if (buf->desc.memory == memory_class::upload || buf->desc.memory == memory_class::readback)
                continue;
            const state_use src = use_of(bb.before, queue_, false, device_.caps_.features.tessellation_shaders,
                                         device_.caps_.features.geometry_shaders);
            const state_use dst = use_of(bb.after, queue_, false, device_.caps_.features.tessellation_shaders,
                                         device_.caps_.features.geometry_shaders);
            VkBufferMemoryBarrier2 b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            b.srcStageMask = src.stages;
            b.srcAccessMask = src.access;
            b.dstStageMask = dst.stages;
            b.dstAccessMask = dst.access;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            const uint32_t src_family = device_.queues_[static_cast<size_t>(bb.src_queue)].family;
            const uint32_t dst_family = device_.queues_[static_cast<size_t>(bb.dst_queue)].family;
            if (src_family != dst_family && !buf->desc.cross_queue) {
                b.srcQueueFamilyIndex = src_family;
                b.dstQueueFamilyIndex = dst_family;
            }
            // Logical queue handoff even if two queues share a family. A timeline wait supplies
            // the cross-queue dependency; the release/acquire only scopes the local queue access.
            if (bb.src_queue != bb.dst_queue) {
                if (queue_ == bb.src_queue) {
                    b.dstStageMask = 0;
                    b.dstAccessMask = 0;
                } else {
                    b.srcStageMask = 0;
                    b.srcAccessMask = 0;
                }
            }
            b.buffer = buf->buffer;
            b.offset = 0;
            b.size = VK_WHOLE_SIZE;
            bufs.push_back(b);
        }

        if (images.empty() && bufs.empty())
            return;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = static_cast<uint32_t>(images.size());
        di.pImageMemoryBarriers = images.data();
        di.bufferMemoryBarrierCount = static_cast<uint32_t>(bufs.size());
        di.pBufferMemoryBarriers = bufs.data();
        device_.pipeline_barrier(cmd_, di);
        counters_.barriers += images.size() + bufs.size();
    }

    void cmd_list::uav_barriers(std::span<const texture_handle> textures, std::span<const buffer_handle> buffers) {
        // A buffer UAV barrier already covers all shader writes, including images.
        // Image-only passes keep the narrower per-image dependency.
        if (!buffers.empty()) {
            uav_barrier(buffers.front());
            return;
        }
        if (textures.empty())
            return;
        if (textures.size() == 1) {
            uav_barrier(textures.front());
            return;
        }
        auto& batch = barrier_images_;
        batch.clear();
        for (auto handle : textures) {
            if (const auto* tex = device_.textures_.get(handle))
                batch.push_back(storage_dependency(*tex));
        }
        if (batch.empty())
            return;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = static_cast<uint32_t>(batch.size());
        di.pImageMemoryBarriers = batch.data();
        device_.pipeline_barrier(cmd_, di);
        counters_.barriers += batch.size();
    }

    void cmd_list::uav_barrier(buffer_handle) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        const auto shaders =
            shader_stages(device_.caps_.features.tessellation_shaders, device_.caps_.features.geometry_shaders);
        mb.srcStageMask = queue_ == queue_type::graphics ? shaders : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstStageMask = mb.srcStageMask | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        mb.dstAccessMask =
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        device_.pipeline_barrier(cmd_, di);
        counters_.barriers++;
    }

    VkImageMemoryBarrier2 cmd_list::storage_dependency(const texture_rec& texture) const {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        const auto shaders =
            shader_stages(device_.caps_.features.tessellation_shaders, device_.caps_.features.geometry_shaders);
        b.srcStageMask = b.dstStageMask =
            queue_ == queue_type::graphics ? shaders : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = texture.image;
        b.subresourceRange = {texture.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        return b;
    }

    void cmd_list::uav_barrier(texture_handle h) {
        texture_rec* tex = device_.textures_.get(h);
        if (!tex)
            return;
        const auto b = storage_dependency(*tex);
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        device_.pipeline_barrier(cmd_, di);
        counters_.barriers++;
    }

    void cmd_list::copy_buffer(buffer_handle dst, uint64_t dst_offset, buffer_handle src, uint64_t src_offset,
                               uint64_t size) {
        if (!size)
            return;
        buffer_rec* d = device_.buffers_.get(dst);
        buffer_rec* s = device_.buffers_.get(src);
        if (!d || !s || !detail::valid_copy_range(d->desc.size, dst_offset, size) ||
            !detail::valid_copy_range(s->desc.size, src_offset, size) ||
            (dst == src && detail::overlapping_copy_ranges(dst_offset, src_offset, size))) {
            fail("CopyBuffer: unknown buffer or invalid copy range");
            return;
        }
        if (device_.use_validator_) {
            device_.validator_.expect_buffer(src, state::copy_src, "CopyBuffer src");
            device_.validator_.expect_buffer(dst, state::copy_dst, "CopyBuffer dst");
        }
        VkBufferCopy region{src_offset, dst_offset, size};
        device_.fn_.vkCmdCopyBuffer(cmd_, s->buffer, d->buffer, 1, &region);
    }

    void cmd_list::copy_buffer_regions(buffer_handle dst, buffer_handle src, std::span<const buffer_region> ranges) {
        if (dst == src || ranges.empty()) {
            command_list::copy_buffer_regions(dst, src, ranges);
            return;
        }
        buffer_rec* d = device_.buffers_.get(dst);
        buffer_rec* s = device_.buffers_.get(src);
        uint64_t end = 0;
        for (auto [to, from, bytes] : ranges) {
            if (!d || !s || !bytes || to < end || !detail::valid_copy_range(d->desc.size, to, bytes) ||
                !detail::valid_copy_range(s->desc.size, from, bytes)) {
                command_list::copy_buffer_regions(dst, src, ranges);
                return;
            }
            end = to + bytes;
        }
        if (device_.use_validator_) {
            device_.validator_.expect_buffer(src, state::copy_src, "CopyBuffer src");
            device_.validator_.expect_buffer(dst, state::copy_dst, "CopyBuffer dst");
        }
        VkBufferCopy native[64];
        while (!ranges.empty()) {
            const auto n = static_cast<uint32_t>((std::min)(ranges.size(), size_t{64}));
            for (uint32_t i = 0; i < n; ++i)
                native[i] = {ranges[i].src_offset, ranges[i].dst_offset, ranges[i].bytes};
            device_.fn_.vkCmdCopyBuffer(cmd_, s->buffer, d->buffer, n, native);
            ranges = ranges.subspan(n);
        }
    }

    void cmd_list::copy_buffer_to_texture(texture_handle dst, buffer_handle src,
                                          std::span<const buffer_texture_copy> regions) {
        texture_rec* t = device_.textures_.get(dst);
        buffer_rec* b = device_.buffers_.get(src);
        if (!t || !b) {
            fail("CopyBufferToTexture: unknown resource");
            return;
        }
        const format_info& fi = get_format_info(t->desc.format);
        small_array<VkBufferImageCopy, 16> copies(regions.size());
        for (const buffer_texture_copy& r : regions) {
            if (device_.use_validator_) {
                device_.validator_.expect_buffer(src, state::copy_src, "CopyBufferToTexture src");
                device_.validator_.expect_texture(dst, {r.mip, 1, r.layer, 1}, state::copy_dst,
                                                  "CopyBufferToTexture dst");
            }
            VkBufferImageCopy c{};
            c.bufferOffset = r.buffer_offset;
            c.bufferRowLength = r.buffer_row_pitch ? r.buffer_row_pitch / fi.bytes_per_block * fi.block_width : 0;
            c.imageSubresource = {
                static_cast<VkImageAspectFlags>(fi.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT),
                r.mip, r.layer, 1};
            c.imageOffset = {static_cast<int32_t>(r.x), static_cast<int32_t>(r.y), static_cast<int32_t>(r.z)};
            c.imageExtent = {r.width, r.height, r.depth};
            copies.push(c);
        }
        device_.fn_.vkCmdCopyBufferToImage(cmd_, b->buffer, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(copies.size()), copies.data());
    }

    void cmd_list::copy_texture_to_buffer(buffer_handle dst, texture_handle src,
                                          std::span<const buffer_texture_copy> regions) {
        texture_rec* t = device_.textures_.get(src);
        buffer_rec* b = device_.buffers_.get(dst);
        if (!t || !b) {
            fail("CopyTextureToBuffer: unknown resource");
            return;
        }
        const format_info& fi = get_format_info(t->desc.format);
        small_array<VkBufferImageCopy, 16> copies(regions.size());
        for (const buffer_texture_copy& r : regions) {
            if (device_.use_validator_) {
                device_.validator_.expect_buffer(dst, state::copy_dst, "CopyTextureToBuffer dst");
                device_.validator_.expect_texture(src, {r.mip, 1, r.layer, 1}, state::copy_src,
                                                  "CopyTextureToBuffer src");
            }
            VkBufferImageCopy c{};
            c.bufferOffset = r.buffer_offset;
            c.bufferRowLength = r.buffer_row_pitch ? r.buffer_row_pitch / fi.bytes_per_block * fi.block_width : 0;
            c.imageSubresource = {
                static_cast<VkImageAspectFlags>(fi.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT),
                r.mip, r.layer, 1};
            c.imageOffset = {static_cast<int32_t>(r.x), static_cast<int32_t>(r.y), static_cast<int32_t>(r.z)};
            c.imageExtent = {r.width, r.height, r.depth};
            copies.push(c);
        }
        device_.fn_.vkCmdCopyImageToBuffer(cmd_, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b->buffer,
                                           static_cast<uint32_t>(copies.size()), copies.data());
    }

    void cmd_list::copy_texture(texture_handle dst, texture_handle src, std::span<const texture_copy> regions) {
        texture_rec* d = device_.textures_.get(dst);
        texture_rec* s = device_.textures_.get(src);
        if (!d || !s) {
            fail("CopyTexture: unknown texture");
            return;
        }
        small_array<VkImageCopy, 16> copies(regions.size());
        for (const texture_copy& r : regions) {
            if (device_.use_validator_) {
                device_.validator_.expect_texture(src, {r.src_mip, 1, r.src_layer, 1}, state::copy_src,
                                                  "CopyTexture src");
                device_.validator_.expect_texture(dst, {r.dst_mip, 1, r.dst_layer, 1}, state::copy_dst,
                                                  "CopyTexture dst");
            }
            VkImageCopy c{};
            c.srcSubresource = {s->aspect, r.src_mip, r.src_layer, 1};
            c.dstSubresource = {d->aspect, r.dst_mip, r.dst_layer, 1};
            c.srcOffset = {static_cast<int32_t>(r.src_x), static_cast<int32_t>(r.src_y), 0};
            c.dstOffset = {static_cast<int32_t>(r.dst_x), static_cast<int32_t>(r.dst_y), 0};
            c.extent = {r.width, r.height, 1};
            copies.push(c);
        }
        device_.fn_.vkCmdCopyImage(cmd_, s->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d->image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(copies.size()),
                                   copies.data());
    }

    bool cmd_list::generate_mips(texture_handle h) {
        return record_mips(h, state::copy_dst, state::copy_dst);
    }

    bool cmd_list::generate_sampled_mips(texture_handle h, state initial) {
        return record_mips(h, initial, state::shader_read);
    }

    bool cmd_list::generate_sampled_mip_batch(std::span<const texture_handle> textures,
                                              std::span<const state> initial) {
        if (in_rendering_ || queue_ != queue_type::graphics || !detail::valid_mip_batch(textures, initial))
            return false;
        std::array<const texture_rec*, detail::mip_batch_limit> images;
        for (size_t i = 0; i < textures.size(); ++i) {
            const auto* t = device_.textures_.get(textures[i]);
            if (!t || t->desc.samples != 1 || t->desc.dim != texture_dim::tex2d || t->desc.depth_or_layers != 1 ||
                t->desc.mips < 2 || !has(t->desc.usage, texture_usage::copy_src) ||
                !has(t->desc.usage, texture_usage::copy_dst) || !has(t->desc.usage, texture_usage::sampled) ||
                !has(device_.caps_.format_support(t->desc.format), format_use::mip_blit))
                return false;
            if (i && (t->desc.width != images[0]->desc.width || t->desc.height != images[0]->desc.height ||
                      t->desc.mips != images[0]->desc.mips))
                return false;
            for (size_t j = 0; j < i; ++j)
                if (images[j]->image == t->image)
                    return false;
            images[i] = t;
        }
        const auto& desc = images[0]->desc;
        detail::record_sampled_batch(
            textures, initial, desc.mips, state::copy_src, state::copy_dst,
            [&](std::span<const texture_barrier> batch) { record_barriers(batch, {}, desc.mips); },
            [&](uint32_t level) {
                VkImageBlit region{};
                region.srcOffsets[1] = {static_cast<int32_t>(mip_extent(desc.width, level - 1)),
                                        static_cast<int32_t>(mip_extent(desc.height, level - 1)), 1};
                region.dstOffsets[1] = {static_cast<int32_t>(mip_extent(desc.width, level)),
                                        static_cast<int32_t>(mip_extent(desc.height, level)), 1};
                for (size_t i = 0; i < textures.size(); ++i) {
                    const auto* t = images[i];
                    if (device_.use_validator_)
                        device_.validator_.expect_texture(textures[i], {level, 1, 0, 1}, state::copy_dst,
                                                          "GenerateMips dst");
                    region.srcSubresource = {t->aspect, level - 1, 0, 1};
                    region.dstSubresource = {t->aspect, level, 0, 1};
                    const auto filter = t->aspect == VK_IMAGE_ASPECT_COLOR_BIT ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
                    device_.fn_.vkCmdBlitImage(cmd_, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->image,
                                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, filter);
                }
            });
        return true;
    }

    bool cmd_list::record_mips(texture_handle h, state initial, state final) {
        const texture_rec* t = device_.textures_.get(h);
        if (!t || in_rendering_ || queue_ != queue_type::graphics || t->desc.samples != 1 ||
            t->desc.dim != texture_dim::tex2d || t->desc.depth_or_layers != 1 ||
            !has(t->desc.usage, texture_usage::copy_src) || !has(t->desc.usage, texture_usage::copy_dst) ||
            !has(device_.caps_.format_support(t->desc.format), format_use::mip_blit))
            return false;
        if (final == state::shader_read && !has(t->desc.usage, texture_usage::sampled))
            return false;
        if (t->desc.mips <= 1)
            return initial == final;
        const VkFilter filter = t->aspect == VK_IMAGE_ASPECT_COLOR_BIT ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        detail::record_mip_chain(
            h, t->desc.mips, {state::copy_src, state::copy_dst, initial, final},
            [&](std::span<const texture_barrier> transitions) { record_barriers(transitions, {}, t->desc.mips); },
            [&](uint32_t i) {
                if (device_.use_validator_)
                    device_.validator_.expect_texture(h, {i, 1, 0, 1}, state::copy_dst, "GenerateMips dst");
                VkImageBlit region{};
                region.srcSubresource = {t->aspect, i - 1, 0, 1};
                region.dstSubresource = {t->aspect, i, 0, 1};
                region.srcOffsets[1] = {static_cast<int32_t>(std::max(1u, t->desc.width >> (i - 1))),
                                        static_cast<int32_t>(std::max(1u, t->desc.height >> (i - 1))), 1};
                region.dstOffsets[1] = {static_cast<int32_t>(std::max(1u, t->desc.width >> i)),
                                        static_cast<int32_t>(std::max(1u, t->desc.height >> i)), 1};
                device_.fn_.vkCmdBlitImage(cmd_, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->image,
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, filter);
            });
        return true;
    }

    void cmd_list::fill_buffer(buffer_handle dst, uint64_t offset, uint64_t size, uint32_t value) {
        buffer_rec* b = device_.buffers_.get(dst);
        if (!b) {
            fail("FillBuffer: unknown buffer");
            return;
        }
        const auto range = detail::fill_range(b->desc.size, offset, size);
        if (!range || !has(b->desc.usage, buffer_usage::copy_dst)) {
            fail("FillBuffer: invalid range or usage");
            return;
        }
        if (!*range)
            return;
        if (device_.use_validator_)
            device_.validator_.expect_buffer(dst, state::copy_dst, "FillBuffer dst");
        device_.fn_.vkCmdFillBuffer(cmd_, b->buffer, offset, *range, value);
    }

    void cmd_list::resolve_texture(texture_handle dst, texture_handle src) {
        texture_rec* d = device_.textures_.get(dst);
        texture_rec* s = device_.textures_.get(src);
        if (!d || !s) {
            fail("ResolveTexture: unknown texture");
            return;
        }
        if (device_.use_validator_) {
            device_.validator_.expect_texture(src, {}, state::resolve_src, "ResolveTexture src");
            device_.validator_.expect_texture(dst, {}, state::resolve_dst, "ResolveTexture dst");
        }
        VkImageResolve region{};
        region.srcSubresource = {s->aspect, 0, 0, 1};
        region.dstSubresource = {d->aspect, 0, 0, 1};
        region.extent = {s->desc.width, s->desc.height, 1};
        device_.fn_.vkCmdResolveImage(cmd_, s->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d->image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }

    void cmd_list::peer_dependency() {
        VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        memory.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.dependencyFlags = VK_DEPENDENCY_DEVICE_GROUP_BIT;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &memory;
        device_.fn_.vkCmdPipelineBarrier2(cmd_, &dep);
    }

    void cmd_list::begin_rendering(const rendering_desc& desc) {
        if (in_rendering_)
            fail("BeginRendering inside a rendering pass");
        VkRenderingAttachmentInfo colors[max_color_targets]{};
        bool eligible = device_.linked_ && desc.split_frame && desc.color_count == 1;
        VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingAttachmentInfo stencil{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        bool have_depth = false, have_stencil = false;
        VkFormat pass_color_format[max_color_targets]{};
        VkFormat pass_depth_format = VK_FORMAT_UNDEFINED;
        uint32_t pass_samples = 1;
        target_width_ = target_height_ = 0;
        color_count_ = desc.color_count;
        color_formats_.fill(format::unknown);
        depth_format_ = format::unknown;

        auto to_load_op = [](load_op op) {
            return op == load_op::load    ? VK_ATTACHMENT_LOAD_OP_LOAD
                   : op == load_op::clear ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                          : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        };
        auto to_store_op = [](store_op op) {
            return op == store_op::store ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        };

        for (uint32_t i = 0; i < desc.color_count; i++) {
            const color_attachment& a = desc.colors[i];
            texture_rec* t = device_.textures_.get(a.texture);
            if (!t) {
                fail("BeginRendering: unknown colour attachment");
                continue;
            }
            eligible &= !t->external && !a.resolve && t->desc.samples == 1;
            if (!has(t->desc.usage, texture_usage::color_target))
                fail("BeginRendering: '" + t->name + "' lacks ColorTarget usage");
            if (device_.use_validator_)
                device_.validator_.expect_texture(a.texture, {a.mip, 1, a.layer, 1}, state::color_target,
                                                  "BeginRendering colour");
            VkRenderingAttachmentInfo& c = colors[i];
            c.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            c.imageView = device_.attachment_view(a.texture, a.mip, a.layer);
            c.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            c.loadOp = to_load_op(a.load);
            c.storeOp = to_store_op(a.store);
            std::memcpy(c.clearValue.color.float32, a.clear.data(), sizeof(float) * 4);
            if (a.resolve) {
                c.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                c.resolveImageView = device_.attachment_view(a.resolve, 0, 0);
                c.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            color_formats_[i] = t->desc.format;
            pass_color_format[i] = t->format;
            pass_samples = t->desc.samples;
            if (!target_width_) {
                target_width_ = mip_extent(t->desc.width, a.mip);
                target_height_ = mip_extent(t->desc.height, a.mip);
            }
        }

        if (desc.depth.texture) {
            const depth_attachment& a = desc.depth;
            texture_rec* t = device_.textures_.get(a.texture);
            if (!t) {
                fail("BeginRendering: unknown depth attachment");
            } else {
                eligible &= !t->external && t->desc.samples == 1;
                if (!has(t->desc.usage, texture_usage::depth_target))
                    fail("BeginRendering: '" + t->name + "' lacks DepthTarget usage");
                if (device_.use_validator_)
                    device_.validator_.expect_texture(a.texture, {a.mip, 1, a.layer, 1},
                                                      a.read_only ? state::depth_read : state::depth_write,
                                                      "BeginRendering depth");
                VkImageView view = device_.attachment_view(a.texture, a.mip, a.layer);
                depth.imageView = view;
                depth.imageLayout = a.read_only ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                depth.loadOp = a.read_only ? VK_ATTACHMENT_LOAD_OP_LOAD : to_load_op(a.load);
                depth.storeOp = a.read_only ? VK_ATTACHMENT_STORE_OP_STORE : to_store_op(a.store);
                depth.clearValue.depthStencil = {a.clear_depth, a.clear_stencil};
                have_depth = true;
                if (has_stencil(t->desc.format)) {
                    stencil = depth;
                    stencil.clearValue.depthStencil = {a.clear_depth, a.clear_stencil};
                    have_stencil = true;
                }
                depth_format_ = t->desc.format;
                pass_depth_format = t->format;
                pass_samples = t->desc.samples;
                if (!target_width_) {
                    target_width_ = mip_extent(t->desc.width, a.mip);
                    target_height_ = mip_extent(t->desc.height, a.mip);
                }
            }
        }

        if (device_.dynamic_rendering_) {
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {target_width_, target_height_}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = desc.color_count;
            ri.pColorAttachments = colors;
            ri.pDepthAttachment = have_depth ? &depth : nullptr;
            ri.pStencilAttachment = have_stencil ? &stencil : nullptr;
            VkDeviceGroupRenderPassBeginInfo group{VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO};
            VkRect2D areas[2]{};
            if (device_.linked_) {
                group.deviceMask = 1;
                ri.pNext = &group;
                split_pass_ = eligible && target_height_ >= 720 && target_width_ >= 1024;
                if (split_pass_) {
                    split_row_ = split_row(target_height_);
                    areas[0] = {{0, 0}, {target_width_, split_row_}};
                    areas[1] = {{0, static_cast<int32_t>(split_row_)}, {target_width_, target_height_ - split_row_}};
                    group.deviceMask = 3;
                    group.deviceRenderAreaCount = 2;
                    group.pDeviceRenderAreas = areas;
                    device_.fn_.vkCmdSetDeviceMask(cmd_, 3);
                    peer_dependency();
                    have_scissor_ = have_viewport_ = false;
                }
            }
            device_.fn_.vkCmdBeginRendering(cmd_, &ri);
        } else {
            // Vulkan 1.1 without VK_KHR_dynamic_rendering: the same pass as a render pass and a framebuffer
            render_pass_key key;
            key.color_count = desc.color_count;
            key.samples = pass_samples;
            VkImageView views[max_color_targets * 2 + 1];
            VkClearValue clears[max_color_targets * 2 + 1]{};
            uint32_t count = 0;
            for (uint32_t i = 0; i < desc.color_count; i++) {
                key.color_format[i] = pass_color_format[i];
                key.color_load[i] = static_cast<uint8_t>(colors[i].loadOp);
                key.color_store[i] = static_cast<uint8_t>(colors[i].storeOp);
                key.color_resolve[i] = colors[i].resolveImageView != VK_NULL_HANDLE;
                clears[count] = colors[i].clearValue;
                views[count++] = colors[i].imageView;
            }
            for (uint32_t i = 0; i < desc.color_count; i++)
                if (key.color_resolve[i])
                    views[count++] = colors[i].resolveImageView;
            if (have_depth) {
                key.depth_format = pass_depth_format;
                key.depth_stencil = have_stencil;
                key.depth_load = static_cast<uint8_t>(depth.loadOp);
                key.depth_store = static_cast<uint8_t>(depth.storeOp);
                key.depth_read_only = desc.depth.read_only;
                clears[count] = depth.clearValue;
                views[count++] = depth.imageView;
            }
            VkRenderPass pass = device_.render_pass(key);
            VkFramebuffer fb = device_.make_framebuffer(pass, views, count, target_width_, target_height_);
            if (!pass || !fb) {
                fail("BeginRendering: render pass or framebuffer creation failed");
                return;
            }
            VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            bi.renderPass = pass;
            bi.framebuffer = fb;
            bi.renderArea = {{0, 0}, {target_width_, target_height_}};
            bi.clearValueCount = count;
            bi.pClearValues = clears;
            device_.fn_.vkCmdBeginRenderPass(cmd_, &bi, VK_SUBPASS_CONTENTS_INLINE);
        }
        in_rendering_ = true;

        set_viewport({0, 0, static_cast<float>(target_width_), static_cast<float>(target_height_), 0.0f, 1.0f});
        set_scissor({0, 0, target_width_, target_height_});
        // pipelines are only valid inside the pass they were bound in on some drivers: force a rebind
        have_pipeline_ = false;
        // Keep descriptor sets and push constants across rendering boundaries. The
        // next pipeline bind checks layout and bind point before reusing either.
    }

    void cmd_list::end_rendering() {
        if (!in_rendering_) {
            fail("EndRendering without BeginRendering");
            return;
        }
        if (device_.dynamic_rendering_)
            device_.fn_.vkCmdEndRendering(cmd_);
        else
            device_.fn_.vkCmdEndRenderPass(cmd_);
        in_rendering_ = false;
        if (split_pass_) {
            peer_dependency();
            device_.fn_.vkCmdSetDeviceMask(cmd_, 1);
            split_pass_ = false;
            have_scissor_ = false;
        }
    }

    void cmd_list::set_pipeline(pipeline_handle handle) {
        if (have_pipeline_ && !invalid_ && pipeline_handle_ == handle && pipeline_.compute != in_rendering_)
            return;
        pipeline_rec* p = device_.pipelines_.get(handle);
        if (!p || p->compute == in_rendering_) {
            have_pipeline_ = false;
            pipeline_pending_ = false;
            pipeline_handle_ = {};
            fail(!p           ? "SetPipeline: unknown pipeline"
                 : p->compute ? "compute pipeline set inside a rendering pass"
                              : "graphics pipeline set outside a rendering pass");
            return;
        }
        const VkPipeline native = device_.ready_pipeline(*p);
        if (!native) {
            // still compiling (or failed): drop draws until the next pipeline instead of stalling the frame
            have_pipeline_ = false;
            pipeline_pending_ = true;
            pipeline_handle_ = {};
            return;
        }
        pipeline_pending_ = false;
        if (pipeline_.layout != p->layout || pipeline_.bind_point != p->bind_point) {
            for (uint32_t i = 0; i < max_bind_groups; i++)
                if (groups_[i])
                    dirty_sets_ |= 1u << i;
            sent_push_.reset();
            push_dirty_ = push_used_ != 0;
            layout_sets_ = 0xFu;
            if (const pipeline_layout_rec* layout = device_.pipeline_layouts_.get(p->layout_handle)) {
                layout_sets_ = 0;
                for (uint32_t i = 0; i < max_bind_groups; i++)
                    if (layout->sets[i])
                        layout_sets_ |= 1u << i;
            }
        }
        pipeline_.pipeline = native;
        pipeline_.bind_point = p->bind_point;
        pipeline_.layout = p->layout;
        pipeline_.push_stages = p->push_stages;
        pipeline_.push_bytes = p->push_bytes;
        pipeline_.compute = p->compute;
        pipeline_handle_ = handle;
        have_pipeline_ = true;
        if (!invalid_)
            device_.fn_.vkCmdBindPipeline(cmd_, p->bind_point, native);
        counters_.pipeline_binds++;
    }

    void cmd_list::set_bind_group(uint32_t set, bind_group_handle group, std::span<const uint32_t> offsets) {
        // The descriptor table/set is immutable. A repeat bind normally changes only the
        // dynamic offsets. Invalidations keep their dirty bits and still force native rebinding.
        const auto epoch = device_.group_epoch_.load(std::memory_order_relaxed);
        if (set < max_bind_groups && group && groups_[set] == group && !device_.use_validator_ &&
            group_epochs_[set] == epoch && offsets.size() == dynamic_counts_[set]) {
            if (detail::update_dynamic_offsets(dynamic_offsets_[set], offsets)) {
                dirty_sets_ |= 1u << set;
                counters_.group_binds++;
            }
            return;
        }
        bind_group_rec* g = device_.bind_groups_.get(group);
        if (!g || set >= max_bind_groups) {
            fail("SetBindGroup: unknown group or set index");
            return;
        }
        if (offsets.size() != g->dynamic_count || offsets.size() > max_dynamic_offsets) {
            fail("SetBindGroup: expected " + std::to_string(g->dynamic_count) + " dynamic offsets, got " +
                 std::to_string(offsets.size()));
            return;
        }
        group_epochs_[set] = epoch;
        if (device_.use_validator_)
            validated_groups_[set].validate(group, device_.validator_,
                                            [&] { return device_.validator_.expect_all(g->bound, "SetBindGroup"); });
        const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(offsets.size()), max_dynamic_offsets);
        if (groups_[set] == group && dynamic_counts_[set] == count &&
            std::equal(offsets.begin(), offsets.begin() + count, dynamic_offsets_[set].begin()))
            return;
        groups_[set] = group;
        native_sets_[set] = g->set;
        dynamic_counts_[set] = count;
        std::copy_n(offsets.begin(), count, dynamic_offsets_[set].begin());
        dirty_sets_ |= 1u << set;
        counters_.group_binds++;
    }

    void cmd_list::push_constants(const void* data, uint32_t bytes, uint32_t offset) {
        if (!detail::update_push_bytes(push_.data(), max_push_constant_bytes, push_used_, push_dirty_, data, bytes,
                                       offset))
            fail("PushConstants exceed the limit or have no data");
    }

    void cmd_list::set_viewport(const viewport& v) {
        // negative height keeps clip space y-up like d3d, with no change to shaders or winding
        const VkViewport next = {v.x, v.y + v.height, v.width, -v.height, v.min_depth, v.max_depth};
        using viewport_bits = std::array<uint32_t, 6>;
        if (have_viewport_ && !invalid_ &&
            std::bit_cast<viewport_bits>(next) == std::bit_cast<viewport_bits>(viewport_))
            return;
        viewport_ = next;
        have_viewport_ = true;
        device_.fn_.vkCmdSetViewport(cmd_, 0, 1, &viewport_);
    }

    void cmd_list::set_scissor(const rect& r) {
        const VkRect2D next = {{r.x, r.y}, {r.width, r.height}};
        if (have_scissor_ && !invalid_ && std::memcmp(&next, &scissor_, sizeof(next)) == 0)
            return;
        scissor_ = next;
        have_scissor_ = true;
        emit_scissor();
    }

    void cmd_list::emit_scissor() {
        if (!split_pass_) {
            device_.fn_.vkCmdSetScissor(cmd_, 0, 1, &scissor_);
            return;
        }
        const rect input{scissor_.offset.x, scissor_.offset.y, scissor_.extent.width, scissor_.extent.height};
        for (uint32_t i = 0; i < 2; ++i) {
            const auto r = clip_rows(input, i ? split_row_ : 0, i ? target_height_ : split_row_);
            const VkRect2D clipped{{r.x, r.y}, {r.width, r.height}};
            device_.fn_.vkCmdSetDeviceMask(cmd_, 1u << i);
            device_.fn_.vkCmdSetScissor(cmd_, 0, 1, &clipped);
        }
        device_.fn_.vkCmdSetDeviceMask(cmd_, 3);
    }

    void cmd_list::set_vertex_buffer(uint32_t slot, buffer_handle buffer, uint64_t offset) {
        // Re-binding what is bound (the common case across draws): no lookup or validation when no
        // buffer was destroyed since the binding was checked.
        if (!invalid_ && !device_.use_validator_ && slot < max_vertex_streams && buffer && vhandles_[slot] == buffer &&
            voffsets_[slot] == offset && (vertex_mask_ & (1u << slot)) &&
            vepochs_[slot] == device_.buffer_epoch_.load(std::memory_order_relaxed))
            return;
        buffer_rec* b = device_.buffers_.get(buffer);
        if (!b || slot >= max_vertex_streams ||
            !detail::valid_buffer_binding(b->desc, offset, buffer_usage::vertex, 1)) {
            fail("SetVertexBuffer: invalid buffer, offset or slot");
            return;
        }
        if (device_.use_validator_)
            device_.validator_.expect_buffer(buffer, state::vertex_buffer, "SetVertexBuffer");
        vhandles_[slot] = buffer;
        vepochs_[slot] = device_.buffer_epoch_.load(std::memory_order_relaxed);
        if (!invalid_ && vbuffers_[slot] == b->buffer && voffsets_[slot] == offset)
            return;
        vbuffers_[slot] = b->buffer;
        voffsets_[slot] = offset;
        vertex_mask_ |= 1u << slot;
        vertex_dirty_ |= 1u << slot;
    }

    void cmd_list::set_index_buffer(buffer_handle buffer, index_type type, uint64_t offset) {
        if (have_index_ && !invalid_ && !device_.use_validator_ && buffer && ihandle_ == buffer && ioffset_ == offset &&
            ihandle_type_ == type && iepoch_ == device_.buffer_epoch_.load(std::memory_order_relaxed))
            return;
        buffer_rec* b = device_.buffers_.get(buffer);
        const uint32_t element_size = type == index_type::u16 ? 2u : 4u;
        if (!b || !detail::valid_buffer_binding(b->desc, offset, buffer_usage::index, element_size)) {
            have_index_ = false;
            index_capacity_ = 0;
            fail("SetIndexBuffer: invalid buffer or offset");
            return;
        }
        if (device_.use_validator_)
            device_.validator_.expect_buffer(buffer, state::index_buffer, "SetIndexBuffer");
        const VkIndexType kind = type == index_type::u16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
        ihandle_ = buffer;
        ihandle_type_ = type;
        iepoch_ = device_.buffer_epoch_.load(std::memory_order_relaxed);
        if (have_index_ && !invalid_ && ibuffer_ == b->buffer && ioffset_ == offset && itype_ == kind)
            return;
        ibuffer_ = b->buffer;
        ioffset_ = offset;
        itype_ = kind;
        have_index_ = true;
        index_capacity_ = (b->desc.size - offset) >> (kind == VK_INDEX_TYPE_UINT16 ? 1 : 2);
        device_.fn_.vkCmdBindIndexBuffer(cmd_, ibuffer_, offset, itype_);
    }

    void cmd_list::set_stencil_reference(uint32_t value) {
        if (have_stencil_ref_ && !invalid_ && stencil_ref_ == value)
            return;
        stencil_ref_ = value;
        have_stencil_ref_ = true;
        device_.fn_.vkCmdSetStencilReference(cmd_, VK_STENCIL_FACE_FRONT_AND_BACK, value);
    }

    void cmd_list::invalidate_bound_state() {
        invalid_ = true;
        vertex_dirty_ |= vertex_mask_;
        for (uint32_t i = 0; i < max_bind_groups; i++)
            if (groups_[i])
                dirty_sets_ |= 1u << i;
        sent_push_.reset();
        push_dirty_ = push_used_ != 0;
    }

    void cmd_list::flush_vertex_bindings() {
        detail::for_each_dirty_run(vertex_dirty_, [&](uint32_t first, uint32_t count) {
            device_.fn_.vkCmdBindVertexBuffers(cmd_, first, count, &vbuffers_[first], &voffsets_[first]);
        });
        vertex_dirty_ = 0;
    }

    void cmd_list::flush_bindings() {
        if (invalid_) {
            invalid_ = false;
            if (have_pipeline_)
                device_.fn_.vkCmdBindPipeline(cmd_, pipeline_.bind_point, pipeline_.pipeline);
            if (in_rendering_) {
                if (have_viewport_)
                    device_.fn_.vkCmdSetViewport(cmd_, 0, 1, &viewport_);
                if (have_scissor_)
                    emit_scissor();
                device_.fn_.vkCmdSetStencilReference(cmd_, VK_STENCIL_FACE_FRONT_AND_BACK, stencil_ref_);
                vertex_dirty_ |= vertex_mask_;
                if (ibuffer_)
                    device_.fn_.vkCmdBindIndexBuffer(cmd_, ibuffer_, ioffset_, itype_);
            }
        }
        if (!have_pipeline_)
            return;
        if (!pipeline_.compute && vertex_dirty_)
            flush_vertex_bindings();
        if (dirty_sets_) {
            uint32_t dirty = dirty_sets_ & layout_sets_;
            for (uint32_t pending = dirty; pending; pending &= pending - 1) {
                const auto i = static_cast<uint32_t>(std::countr_zero(pending));
                if (!groups_[i] || !native_sets_[i]) {
                    fail("draw with a destroyed or missing bind group at set " + std::to_string(i));
                    dirty &= ~(1u << i);
                }
            }
            if (std::has_single_bit(dirty)) {
                const auto i = static_cast<uint32_t>(std::countr_zero(dirty));
                device_.fn_.vkCmdBindDescriptorSets(cmd_, pipeline_.bind_point, pipeline_.layout, i, 1,
                                                    &native_sets_[i], dynamic_counts_[i], dynamic_offsets_[i].data());
            } else {
                detail::bind_descriptor_runs(dirty, dynamic_counts_, dynamic_offsets_,
                                             [&](uint32_t first, uint32_t count, uint32_t size, const uint32_t* data) {
                                                 device_.fn_.vkCmdBindDescriptorSets(
                                                     cmd_, pipeline_.bind_point, pipeline_.layout, first, count,
                                                     native_sets_.data() + first, size, data);
                                             });
            }
            dirty_sets_ = 0;
        }
        if (push_dirty_ && pipeline_.push_bytes) {
            const auto changed = sent_push_.update(std::span(push_).first(pipeline_.push_bytes / 4));
            if (changed.count)
                device_.fn_.vkCmdPushConstants(cmd_, pipeline_.layout, pipeline_.push_stages, changed.first * 4,
                                               changed.count * 4, push_.data() + changed.first);
            push_dirty_ = false;
        }
    }

    inline void cmd_list::flush_draw_bindings() {
        if (vertex_dirty_ || dirty_sets_ || push_dirty_ || invalid_)
            flush_bindings();
    }

    void cmd_list::draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                        uint32_t first_instance) {
        if (!vertex_count || !instance_count || pipeline_pending_)
            return;
        if (!have_pipeline_ || pipeline_.compute || !in_rendering_) {
            fail("Draw without a pipeline or outside a rendering pass");
            return;
        }
        flush_draw_bindings();
        device_.fn_.vkCmdDraw(cmd_, vertex_count, instance_count, first_vertex, first_instance);
        counters_.draws++;
    }

    void cmd_list::draw_indexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                int32_t vertex_offset, uint32_t first_instance) {
        if (!index_count || !instance_count || pipeline_pending_)
            return;
        if (!have_pipeline_ || pipeline_.compute || !in_rendering_ || !have_index_) {
            fail("DrawIndexed without a pipeline, index buffer or rendering pass");
            return;
        }
        if (static_cast<uint64_t>(first_index) + index_count > index_capacity_) {
            fail("DrawIndexed: index range exceeds buffer");
            return;
        }
        flush_draw_bindings();
        device_.fn_.vkCmdDrawIndexed(cmd_, index_count, instance_count, first_index, vertex_offset, first_instance);
        counters_.draws++;
    }

    void cmd_list::draw_indexed_indirect(buffer_handle args, uint64_t offset, uint32_t max_draws, uint32_t stride) {
        if (!max_draws)
            return;
        stride = indexed_draw_stride(stride);
        if (pipeline_pending_)
            return;
        buffer_rec* a = device_.buffers_.get(args);
        if (!a || !valid_indexed_draw_range(a->desc, {args, offset, max_draws, stride}) || !have_pipeline_ ||
            pipeline_.compute || !in_rendering_ || !have_index_) {
            fail("DrawIndexedIndirect: missing buffer, pipeline, index buffer or rendering pass");
            return;
        }
        if (device_.use_validator_)
            device_.validator_.expect_buffer(args, state::indirect_argument, "DrawIndexedIndirect args");
        flush_draw_bindings();
        // Respect the actual hardware limit, including devices that only support one indirect draw.
        const uint32_t limit = device_.caps_.features.multi_draw_indirect
                                   ? std::max(1u, device_.caps_.limits.max_indirect_draw_count)
                                   : 1u;
        for (uint32_t remaining = max_draws; remaining;) {
            const uint32_t n = std::min(remaining, limit);
            device_.fn_.vkCmdDrawIndexedIndirect(cmd_, a->buffer, offset, n, stride);
            remaining -= n;
            if (remaining)
                offset += static_cast<uint64_t>(n) * stride;
        }
        counters_.draws += max_draws;
        counters_.indirect++;
    }

    void cmd_list::draw_indexed_indirect_count(buffer_handle args, uint64_t offset, buffer_handle count_buffer,
                                               uint64_t count_offset, uint32_t max_draws, uint32_t stride) {
        if (!max_draws)
            return;
        stride = indexed_draw_stride(stride);
        if (pipeline_pending_)
            return;
        buffer_rec* a = device_.buffers_.get(args);
        buffer_rec* c = device_.buffers_.get(count_buffer);
        if (!a || !valid_indexed_draw_range(a->desc, {args, offset, max_draws, stride}) || !c || !have_pipeline_ ||
            pipeline_.compute || !in_rendering_ || !have_index_) {
            fail("DrawIndexedIndirectCount: missing buffer, pipeline, index buffer or rendering pass");
            return;
        }
        // the core 1.2 entry point loads even where the drawIndirectCount feature is off, so ask the feature
        if (!device_.caps_.features.draw_indirect_count) {
            // no count support: run every slot, as the other backends do; the culling pass zeroes the unused ones
            draw_indexed_indirect(args, offset, max_draws, stride);
            return;
        }
        if (max_draws > device_.caps_.limits.max_indirect_draw_count || count_offset % 4 ||
            !has(c->desc.usage, buffer_usage::indirect) || count_offset > c->desc.size ||
            c->desc.size - count_offset < 4) {
            fail("DrawIndexedIndirectCount: invalid count range or device limit");
            return;
        }
        if (device_.use_validator_) {
            device_.validator_.expect_buffer(args, state::indirect_argument, "DrawIndexedIndirectCount args");
            device_.validator_.expect_buffer(count_buffer, state::indirect_argument, "DrawIndexedIndirectCount count");
        }
        flush_draw_bindings();
        device_.fn_.vkCmdDrawIndexedIndirectCount(cmd_, a->buffer, offset, c->buffer, count_offset, max_draws, stride);
        counters_.indirect++;
    }

    void cmd_list::dispatch(uint32_t x, uint32_t y, uint32_t z) {
        if (!x || !y || !z || pipeline_pending_)
            return;
        if (!have_pipeline_ || !pipeline_.compute || in_rendering_) {
            fail("Dispatch without a compute pipeline or inside a rendering pass");
            return;
        }
        flush_bindings();
        device_.fn_.vkCmdDispatch(cmd_, x, y, z);
        counters_.dispatches++;
    }

    void cmd_list::dispatch_indirect(buffer_handle args, uint64_t offset) {
        if (pipeline_pending_)
            return;
        buffer_rec* a = device_.buffers_.get(args);
        if (queue_ == queue_type::copy || !a || !detail::valid_dispatch_arguments(a->desc, offset) || !have_pipeline_ || !pipeline_.compute ||
            in_rendering_) {
            fail("DispatchIndirect: invalid argument buffer or compute pipeline");
            return;
        }
        if (device_.use_validator_)
            device_.validator_.expect_buffer(args, state::indirect_argument, "DispatchIndirect args");
        flush_bindings();
        device_.fn_.vkCmdDispatchIndirect(cmd_, a->buffer, offset);
        counters_.dispatches++;
    }

    void cmd_list::write_timestamp(query_set_handle set, uint32_t index) {
        query_rec* q = device_.queries_.get(set);
        if (!q || index >= q->count) {
            fail("WriteTimestamp: bad query set or index");
            return;
        }
        device_.write_timestamp(cmd_, q->pool, index);
    }

    void cmd_list::resolve_queries(query_set_handle set, uint32_t first, uint32_t count, buffer_handle dst,
                                   uint64_t dst_offset) {
        query_rec* q = device_.queries_.get(set);
        buffer_rec* b = device_.buffers_.get(dst);
        if (!q || !b || first + count > q->count) {
            fail("ResolveQueries: bad query set or buffer");
            return;
        }
        device_.fn_.vkCmdCopyQueryPoolResults(cmd_, q->pool, first, count, b->buffer, dst_offset, sizeof(uint64_t),
                                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        device_.pipeline_barrier(cmd_, di);
        device_.fn_.vkCmdResetQueryPool(cmd_, q->pool, first, count);
    }

    void cmd_list::begin_debug_label(const char* name, uint32_t rgba) {
        open_labels_++;
        if (!device_.inst_->debug_utils || !vkCmdBeginDebugUtilsLabelEXT)
            return;
        VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        label.pLabelName = name;
        label.color[0] = ((rgba >> 24) & 0xFF) / 255.0f;
        label.color[1] = ((rgba >> 16) & 0xFF) / 255.0f;
        label.color[2] = ((rgba >> 8) & 0xFF) / 255.0f;
        label.color[3] = (rgba & 0xFF) / 255.0f;
        vkCmdBeginDebugUtilsLabelEXT(cmd_, &label);
    }

    void cmd_list::end_debug_label() {
        if (--open_labels_ < 0) {
            fail("EndDebugLabel without BeginDebugLabel");
            open_labels_ = 0;
            return;
        }
        if (device_.inst_->debug_utils && vkCmdEndDebugUtilsLabelEXT)
            vkCmdEndDebugUtilsLabelEXT(cmd_);
    }
}
