#include <conduit/submission.hpp>
#include "d3d12/d3d12_device.hpp"

#include "d3d12/d3d12_convert.hpp"
#include "common/native_buffer_range.hpp"
#include "common/fill_range.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace conduit::d3d12 {
    namespace {
        D3D12_RESOURCE_BARRIER make_transition(ID3D12Resource* resource, UINT subresource, D3D12_RESOURCE_STATES before,
                                               D3D12_RESOURCE_STATES after) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = resource;
            b.Transition.Subresource = subresource;
            b.Transition.StateBefore = before;
            b.Transition.StateAfter = after;
            return b;
        }

        D3D12_RESOURCE_BARRIER storage_barrier(ID3D12Resource* resource) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            b.UAV.pResource = resource;
            return b;
        }

        void transition_texture(std::vector<D3D12_RESOURCE_BARRIER>& out, texture_rec& t, const subresource_range& r,
                                D3D12_RESOURCE_STATES after) {
            if (t.simultaneous || t.states.is_uniform(after))
                return;
            const bool whole =
                r.base_mip == 0 && r.mip_count == t.mips && r.base_layer == 0 && r.layer_count == t.layers;
            if (whole) {
                if (const auto before = t.states.uniform()) {
                    if (*before != after) {
                        out.push_back(
                            make_transition(t.resource.get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, *before, after));
                        t.states.assign(t.states.size(), after);
                    }
                    return;
                }
                t.states.for_each_not(after, [&](size_t sub, D3D12_RESOURCE_STATES before) {
                    out.push_back(make_transition(t.resource.get(), static_cast<UINT>(sub), before, after));
                });
                t.states.assign(t.states.size(), after);
                return;
            }
            for (uint32_t plane = 0; plane < t.planes; plane++)
                for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; layer++)
                    for (uint32_t mip = r.base_mip; mip < r.base_mip + r.mip_count; mip++) {
                        const UINT sub = subresource_index(mip, layer, plane, t.mips, t.layers);
                        const auto cur = t.states.get(sub);
                        if (cur == after)
                            continue;
                        out.push_back(make_transition(t.resource.get(), sub, cur, after));
                        t.states.set(sub, after);
                    }
        }

        void transition_buffer(std::vector<D3D12_RESOURCE_BARRIER>& out, buffer_rec& b, D3D12_RESOURCE_STATES after) {
            if (b.state == after)
                return;
            out.push_back(make_transition(b.resource.get(), 0, b.state, after));
            b.state = after;
        }

        subresource_range whole_texture(const texture_rec& t) {
            return {0, t.mips, 0, t.layers};
        }
    }

    void cmd_list::fail(const std::string& message) {
        device_.report_error(message);
    }

    void cmd_list::transition(ID3D12Resource* resource, UINT subresource, D3D12_RESOURCE_STATES before,
                              D3D12_RESOURCE_STATES after) {
        const D3D12_RESOURCE_BARRIER b = make_transition(resource, subresource, before, after);
        list_->ResourceBarrier(1, &b);
    }

    void cmd_list::begin() {
        if (recording_)
            list_->Close();
        temps_.clear();
        list_->Reset(allocator_.get(), nullptr);
        recording_ = true;

        pipeline_ = {};
        have_pipeline_ = false;
        pipeline_pending_ = false;
        in_rendering_ = false;
        groups_ = {};
        dynamic_offsets_ = {};
        dynamic_counts_ = {};
        validated_groups_ = {};
        dirty_sets_ = 0;
        table_dirty_ = 0;
        bound_tables_ = {};
        sent_tables_ = {};
        for (auto& cache : sent_push_)
            cache.reset();
        have_stencil_ref_ = false;
        push_.fill(0);
        push_dirty_ = false;
        push_used_ = 0;
        color_formats_.fill(format::unknown);
        color_count_ = 0;
        depth_format_ = format::unknown;
        have_index_ = false;
        vertex_mask_ = 0;
        vertex_dirty_ = 0;
        vbuffers_ = {};
        index_view_ = {};
        vhandles_ = {};
        ihandle_ = {};
        topology_ = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
        // a reset native list has no viewport or scissor: the redundancy checks must not skip the first set
        have_viewport_ = have_scissor_ = false;
        pipeline_handle_ = {};
        pending_resolves_.clear();
        heaps_set_ = false;
        invalid_ = false;
        native_bindings_.reset();
        have_viewport_ = have_scissor_ = false;
        stencil_ref_ = 0;
        open_labels_ = 0;
        counters_ = {};
    }

    void cmd_list::end() {
        if (!recording_)
            return;
        if (in_rendering_) {
            fail("command list ended inside a rendering pass");
            end_rendering();
        }
        list_->Close();
        recording_ = false;
    }

    void cmd_list::barrier(std::span<const texture_barrier> textures, std::span<const buffer_barrier> buffers) {
        if (in_rendering_)
            fail("barrier recorded inside a rendering pass");
        std::vector<D3D12_RESOURCE_BARRIER>& out = barrier_scratch_;
        out.clear();

        for (const texture_barrier& tb : textures) {
            texture_rec* tex = device_.textures_.get(tb.texture);
            if (!tex) {
                fail("barrier on an unknown texture");
                continue;
            }
            if (device_.use_validator_ && (tb.src_queue == tb.dst_queue || queue_ == tb.src_queue))
                device_.validator_.barrier(tb);
            const bool handoff = tb.src_queue != tb.dst_queue;
            if (!handoff && tb.before == state::shader_write && tb.after == state::shader_write) {
                out.push_back(storage_barrier(tex->resource.get()));
                continue;
            }
            // queue handoff goes through common: the releasing list parks the resource there, the acquiring one moves it on
            const D3D12_RESOURCE_STATES target =
                handoff && queue_ == tb.src_queue ? D3D12_RESOURCE_STATE_COMMON : to_states(tb.after, queue_);
            transition_texture(out, *tex, resolve_range(tb.range, tex->desc), target);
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
            const bool handoff = bb.src_queue != bb.dst_queue;
            const D3D12_RESOURCE_STATES target =
                handoff && queue_ == bb.src_queue ? D3D12_RESOURCE_STATE_COMMON : to_states(bb.after, queue_);
            if (buf->desc.cross_queue) {
                // Buffers decay to COMMON after ExecuteCommandLists, but NOT
                // between commands in the same list. A promotable logical
                // before-state is valid for a decayed buffer as well. Use the
                // caller's explicit before-state rather than a shared mutable
                // state that parallel graphics/compute recording could race.
                // In particular COPY_DEST -> UAV -> INDIRECT requires real
                // transitions within a single dispatch list.
                const D3D12_RESOURCE_STATES before =
                    handoff && queue_ != bb.src_queue ? D3D12_RESOURCE_STATE_COMMON : to_states(bb.before, queue_);
                if (before != target)
                    out.push_back(make_transition(buf->resource.get(), 0, before, target));
            } else {
                transition_buffer(out, *buf, target);
            }
        }

        if (out.empty())
            return;
        list_->ResourceBarrier(static_cast<UINT>(out.size()), out.data());
        counters_.barriers += out.size();
    }

    void cmd_list::uav_barrier(buffer_handle buffer) {
        uav_barriers({}, std::span(&buffer, 1));
    }

    void cmd_list::uav_barrier(texture_handle texture) {
        uav_barriers(std::span(&texture, 1), {});
    }

    void cmd_list::uav_barriers(std::span<const texture_handle> textures, std::span<const buffer_handle> buffers) {
        auto& batch = barrier_scratch_;
        batch.clear();
        for (auto handle : textures) {
            if (auto* texture = device_.textures_.get(handle))
                batch.push_back(storage_barrier(texture->resource.get()));
            else
                fail("UavBarrier: unknown texture");
        }
        for (auto handle : buffers) {
            if (auto* buffer = device_.buffers_.get(handle))
                batch.push_back(storage_barrier(buffer->resource.get()));
            else
                fail("UavBarrier: unknown buffer");
        }
        if (!batch.empty()) {
            list_->ResourceBarrier(static_cast<UINT>(batch.size()), batch.data());
            counters_.barriers += batch.size();
        }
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
        list_->CopyBufferRegion(d->resource.get(), dst_offset, s->resource.get(), src_offset, size);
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
        for (auto [to, from, bytes] : ranges)
            list_->CopyBufferRegion(d->resource.get(), to, s->resource.get(), from, bytes);
    }

    namespace {
        bool footprint(const texture_rec& t, const buffer_texture_copy& r, D3D12_PLACED_SUBRESOURCE_FOOTPRINT& out,
                       std::string& why) {
            uint32_t pitch = r.buffer_row_pitch ? r.buffer_row_pitch : row_bytes(t.desc.format, r.width);
            if (pitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0) {
                why = "row pitch " + std::to_string(pitch) +
                      " is not a multiple of 256 (caps.limits.copyRowPitchAlignment)";
                return false;
            }
            if (r.buffer_offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0) {
                why = "buffer offset is not a multiple of 512 (caps.limits.copyOffsetAlignment)";
                return false;
            }
            out.Offset = r.buffer_offset;
            out.Footprint.Format = t.view_format != DXGI_FORMAT_UNKNOWN ? t.view_format : t.resource_format;
            out.Footprint.Width = r.width;
            out.Footprint.Height = r.height;
            out.Footprint.Depth = (std::max)(1u, r.depth);
            out.Footprint.RowPitch = pitch;
            return true;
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
        for (const buffer_texture_copy& r : regions) {
            if (device_.use_validator_) {
                device_.validator_.expect_buffer(src, state::copy_src, "CopyBufferToTexture src");
                device_.validator_.expect_texture(dst, {r.mip, 1, r.layer, 1}, state::copy_dst,
                                                  "CopyBufferToTexture dst");
            }
            D3D12_TEXTURE_COPY_LOCATION s{};
            s.pResource = b->resource.get();
            s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            std::string why;
            if (!footprint(*t, r, s.PlacedFootprint, why)) {
                fail("CopyBufferToTexture: " + why);
                continue;
            }
            D3D12_TEXTURE_COPY_LOCATION d{};
            d.pResource = t->resource.get();
            d.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            d.SubresourceIndex = subresource_index(r.mip, r.layer, 0, t->mips, t->layers);
            list_->CopyTextureRegion(&d, r.x, r.y, r.z, &s, nullptr);
        }
    }

    void cmd_list::copy_texture_to_buffer(buffer_handle dst, texture_handle src,
                                          std::span<const buffer_texture_copy> regions) {
        texture_rec* t = device_.textures_.get(src);
        buffer_rec* b = device_.buffers_.get(dst);
        if (!t || !b) {
            fail("CopyTextureToBuffer: unknown resource");
            return;
        }
        for (const buffer_texture_copy& r : regions) {
            if (device_.use_validator_) {
                device_.validator_.expect_buffer(dst, state::copy_dst, "CopyTextureToBuffer dst");
                device_.validator_.expect_texture(src, {r.mip, 1, r.layer, 1}, state::copy_src,
                                                  "CopyTextureToBuffer src");
            }
            D3D12_TEXTURE_COPY_LOCATION d{};
            d.pResource = b->resource.get();
            d.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            std::string why;
            if (!footprint(*t, r, d.PlacedFootprint, why)) {
                fail("CopyTextureToBuffer: " + why);
                continue;
            }
            D3D12_TEXTURE_COPY_LOCATION s{};
            s.pResource = t->resource.get();
            s.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            s.SubresourceIndex = subresource_index(r.mip, r.layer, 0, t->mips, t->layers);
            const D3D12_BOX box{r.x, r.y, r.z, r.x + r.width, r.y + r.height, r.z + (std::max)(1u, r.depth)};
            list_->CopyTextureRegion(&d, 0, 0, 0, &s, &box);
        }
    }

    void cmd_list::copy_texture(texture_handle dst, texture_handle src, std::span<const texture_copy> regions) {
        texture_rec* d = device_.textures_.get(dst);
        texture_rec* s = device_.textures_.get(src);
        if (!d || !s) {
            fail("CopyTexture: unknown texture");
            return;
        }
        for (const texture_copy& r : regions) {
            if (device_.use_validator_) {
                device_.validator_.expect_texture(src, {r.src_mip, 1, r.src_layer, 1}, state::copy_src,
                                                  "CopyTexture src");
                device_.validator_.expect_texture(dst, {r.dst_mip, 1, r.dst_layer, 1}, state::copy_dst,
                                                  "CopyTexture dst");
            }
            D3D12_TEXTURE_COPY_LOCATION dl{};
            dl.pResource = d->resource.get();
            dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dl.SubresourceIndex = subresource_index(r.dst_mip, r.dst_layer, 0, d->mips, d->layers);
            D3D12_TEXTURE_COPY_LOCATION sl{};
            sl.pResource = s->resource.get();
            sl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            sl.SubresourceIndex = subresource_index(r.src_mip, r.src_layer, 0, s->mips, s->layers);
            const D3D12_BOX box{r.src_x, r.src_y, 0, r.src_x + r.width, r.src_y + r.height, 1};
            // A depth copy requires the entire source subresource and a null box.
            const bool whole = s->desc.dim == texture_dim::tex2d && !r.src_x && !r.src_y &&
                               r.width == mip_extent(s->desc.width, r.src_mip) &&
                               r.height == mip_extent(s->desc.height, r.src_mip);
            list_->CopyTextureRegion(&dl, r.dst_x, r.dst_y, 0, &sl, whole ? nullptr : &box);
        }
    }

    void cmd_list::fill_buffer(buffer_handle dst, uint64_t offset, uint64_t size, uint32_t value) {
        buffer_rec* b = device_.buffers_.get(dst);
        if (!b) {
            fail("FillBuffer: unknown buffer");
            return;
        }
        const auto range = detail::fill_range(b->desc.size, offset, size);
        if (!range || in_rendering_ || !has(b->desc.usage, buffer_usage::copy_dst)) {
            fail("FillBuffer: invalid range, usage or rendering pass");
            return;
        }
        size = *range;
        if (!size)
            return;
        if (device_.use_validator_)
            device_.validator_.expect_buffer(dst, state::copy_dst, "FillBuffer dst");

        // Zero counter clears and nonzero fills must not evict each other's
        // immutable staging allocations. Superseded buffers still live until
        // this command list has completed on its native queue.
        auto& pattern = value ? other_fill_ : zero_fill_;
        if (pattern.staging && pattern.value == value && pattern.size >= size) {
            list_->CopyBufferRegion(b->resource.get(), offset, pattern.staging.get(), 0, size);
            return;
        }
        const uint64_t staging_size = (std::max<uint64_t>)(size, 64ull << 10);
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = staging_size;
        rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        D3D12MA::ALLOCATION_DESC ad{};
        ad.HeapType = D3D12_HEAP_TYPE_UPLOAD;
        winrt::com_ptr<ID3D12Resource> res;
        winrt::com_ptr<D3D12MA::Allocation> alloc;
        if (FAILED(device_.allocator_->CreateResource(&ad, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, alloc.put(),
                                                      winrt::guid_of<ID3D12Resource>(), res.put_void()))) {
            fail("FillBuffer: staging allocation failed");
            return;
        }
        void* mapped = nullptr;
        D3D12_RANGE none{0, 0};
        if (FAILED(res->Map(0, &none, &mapped))) {
            fail("FillBuffer: staging map failed");
            return;
        }
        if (!value)
            std::memset(mapped, 0, static_cast<size_t>(staging_size));
        else
            std::fill_n(static_cast<uint32_t*>(mapped), static_cast<size_t>(staging_size / 4), value);
        res->Unmap(0, nullptr);
        list_->CopyBufferRegion(b->resource.get(), offset, res.get(), 0, size);
        if (pattern.staging)
            temps_.emplace_back(std::move(pattern.staging), std::move(pattern.allocation));
        pattern.staging = std::move(res);
        pattern.allocation = std::move(alloc);
        pattern.size = staging_size;
        pattern.value = value;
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
        list_->ResolveSubresource(d->resource.get(), 0, s->resource.get(), 0, d->view_format);
    }

    void cmd_list::begin_rendering(const rendering_desc& desc) {
        if (in_rendering_)
            fail("BeginRendering inside a rendering pass");
        D3D12_CPU_DESCRIPTOR_HANDLE rtvs[max_color_targets]{};
        D3D12_CPU_DESCRIPTOR_HANDLE dsv{};
        bool have_depth = false;
        bool attachment_missing = false;
        pass_broken_ = false;
        target_width_ = target_height_ = 0;
        color_count_ = desc.color_count;
        color_formats_.fill(format::unknown);
        depth_format_ = format::unknown;
        pending_resolves_.clear();

        for (uint32_t i = 0; i < desc.color_count; i++) {
            const color_attachment& a = desc.colors[i];
            texture_rec* t = device_.textures_.get(a.texture);
            if (!t) {
                fail("BeginRendering: unknown colour attachment");
                attachment_missing = true;
                continue;
            }
            if (!has(t->desc.usage, texture_usage::color_target))
                fail("BeginRendering: '" + t->name + "' lacks ColorTarget usage");
            if (device_.use_validator_)
                device_.validator_.expect_texture(a.texture, {a.mip, 1, a.layer, 1}, state::color_target,
                                                  "BeginRendering colour");
            rtvs[i] = device_.render_view(*t, a.mip, a.layer, false);
            if (a.load == load_op::clear)
                list_->ClearRenderTargetView(rtvs[i], a.clear.data(), 0, nullptr);
            else if (a.load == load_op::dont_care && !t->external && !t->simultaneous && !a.resolve &&
                     t->desc.dim == texture_dim::tex2d && t->layers == 1 && t->desc.samples == 1 && t->planes == 1 &&
                     a.layer == 0 && a.mip < t->mips && t->states.get(a.mip) == D3D12_RESOURCE_STATE_RENDER_TARGET) {
                // A full overwrite can discard the selected mip only. Other
                // levels may still hold history sampled by later passes.
                D3D12_DISCARD_REGION region{};
                region.FirstSubresource = a.mip;
                region.NumSubresources = 1;
                list_->DiscardResource(t->resource.get(), &region);
            }
            if (a.resolve)
                pending_resolves_.push_back({a.texture, a.resolve});
            color_formats_[i] = t->desc.format;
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
                attachment_missing = true;
            } else {
                if (!has(t->desc.usage, texture_usage::depth_target))
                    fail("BeginRendering: '" + t->name + "' lacks DepthTarget usage");
                if (device_.use_validator_)
                    device_.validator_.expect_texture(a.texture, {a.mip, 1, a.layer, 1},
                                                      a.read_only ? state::depth_read : state::depth_write,
                                                      "BeginRendering depth");
                dsv = device_.render_view(*t, a.mip, a.layer, true, a.read_only);
                have_depth = true;
                if (!a.read_only && a.load == load_op::clear) {
                    D3D12_CLEAR_FLAGS flags = D3D12_CLEAR_FLAG_DEPTH;
                    if (has_stencil(t->desc.format))
                        flags |= D3D12_CLEAR_FLAG_STENCIL;
                    list_->ClearDepthStencilView(dsv, flags, a.clear_depth, a.clear_stencil, 0, nullptr);
                }
                if (!a.read_only && a.load == load_op::dont_care && !t->external && !t->simultaneous &&
                    t->desc.format == format::d32_float && t->desc.dim == texture_dim::tex2d && t->mips == 1 &&
                    t->layers == 1 && t->desc.samples == 1 && !a.mip && !a.layer &&
                    t->states.is_uniform(D3D12_RESOURCE_STATE_DEPTH_WRITE))
                    list_->DiscardResource(t->resource.get(), nullptr);
                depth_format_ = t->desc.format;
                if (!target_width_) {
                    target_width_ = mip_extent(t->desc.width, a.mip);
                    target_height_ = mip_extent(t->desc.height, a.mip);
                }
            }
        }

        if (attachment_missing) {
            pass_broken_ = true;
            in_rendering_ = true;
            have_pipeline_ = false;
            return;
        }
        list_->OMSetRenderTargets(desc.color_count, rtvs, FALSE, have_depth ? &dsv : nullptr);
        in_rendering_ = true;

        set_viewport({0, 0, static_cast<float>(target_width_), static_cast<float>(target_height_), 0.0f, 1.0f});
        set_scissor({0, 0, target_width_, target_height_});
        have_pipeline_ = false;
        dirty_sets_ = 0;
        for (uint32_t i = 0; i < max_bind_groups; i++)
            if (groups_[i])
                dirty_sets_ |= 1u << i;
        table_dirty_ = dirty_sets_;
        push_dirty_ = push_used_ != 0;
        // OMSetRenderTargets does not change input-assembler buffer views.
    }

    void cmd_list::end_rendering() {
        if (!in_rendering_) {
            fail("EndRendering without BeginRendering");
            return;
        }
        in_rendering_ = false;
        if (pass_broken_) {
            pass_broken_ = false;
            pending_resolves_.clear();
            return;
        }

        for (const resolve_pair& p : pending_resolves_) {
            texture_rec* s = device_.textures_.get(p.src);
            texture_rec* d = device_.textures_.get(p.dst);
            if (!s || !d)
                continue;
            std::vector<D3D12_RESOURCE_BARRIER>& in = barrier_scratch_;
            in.clear();
            transition_texture(in, *s, whole_texture(*s), D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
            const size_t src_barriers = in.size();
            transition_texture(in, *d, whole_texture(*d), D3D12_RESOURCE_STATE_RESOLVE_DEST);
            if (in.empty()) {
                list_->ResolveSubresource(d->resource.get(), 0, s->resource.get(), 0, d->view_format);
                continue;
            }
            list_->ResourceBarrier(static_cast<UINT>(in.size()), in.data());
            list_->ResolveSubresource(d->resource.get(), 0, s->resource.get(), 0, d->view_format);
            // the same barriers reversed put both textures back in the states they were in before
            for (size_t i = 0; i < in.size(); i++) {
                D3D12_RESOURCE_TRANSITION_BARRIER& t = in[i].Transition;
                std::swap(t.StateBefore, t.StateAfter);
                auto& states = (i < src_barriers ? s : d)->states;
                if (t.Subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)
                    states.assign(states.size(), t.StateAfter);
                else
                    states.set(t.Subresource, t.StateAfter);
            }
            list_->ResourceBarrier(static_cast<UINT>(in.size()), in.data());
        }
        pending_resolves_.clear();
    }

    void cmd_list::set_pipeline(pipeline_handle handle) {
        // the same ready pipeline again: nothing to do (no record copy, no reference counting)
        if (have_pipeline_ && !invalid_ && !pass_broken_ && handle == pipeline_handle_ &&
            pipeline_.compute != in_rendering_)
            return;
        pipeline_rec* p = device_.pipelines_.get(handle);
        if (!p) {
            have_pipeline_ = false;
            pipeline_pending_ = false;
            fail("SetPipeline: unknown pipeline");
            return;
        }
        if (pass_broken_)
            return;
        if (p->compute == in_rendering_) {
            have_pipeline_ = false;
            pipeline_pending_ = false;
            fail(p->compute ? "compute pipeline set inside a rendering pass"
                            : "graphics pipeline set outside a rendering pass");
            return;
        }
        ID3D12PipelineState* pso = device_.ready_pipeline(*p);
        if (!pso && !p->graph) {
            // still compiling (or failed): skip draws until the next pipeline rather than stall the frame
            have_pipeline_ = false;
            pipeline_pending_ = true;
            return;
        }
        pipeline_pending_ = false;
        const bool switched_point = pipeline_.compute != p->compute;
        pipeline_.pso = pso;
        if (pipeline_.root != p->root_signature.get()) {
            pipeline_.root = p->root_signature.get();
            pipeline_.params = p->params;
        }
        pipeline_.graph = p->graph.get();
        pipeline_.compute = p->compute;
        pipeline_.topology = p->topology;
        pipeline_.strides = p->strides;
        if (pipeline_.graph) {
            pipeline_.program = p->program;
            pipeline_.backing_range = p->backing_range;
            pipeline_.backing_ready = p->backing_ready.get();
        }
        have_pipeline_ = true;
        pipeline_handle_ = handle;
        if (!invalid_ && pso && native_bindings_.update_pipeline(pso))
            list_->SetPipelineState(pso);
        if (!invalid_ && !p->compute && topology_ != p->topology) {
            list_->IASetPrimitiveTopology(p->topology);
            topology_ = p->topology;
        }
        const bool changed_root = !invalid_ && native_bindings_.update_root(p->compute, p->root_signature.get());
        if (changed_root) {
            if (!heaps_set_ && queue_ != queue_type::copy) {
                ID3D12DescriptorHeap* heaps[2] = {device_.resource_heap_.heap(), device_.sampler_heap_.heap()};
                list_->SetDescriptorHeaps(2, heaps);
                heaps_set_ = true;
            }
            if (p->compute)
                list_->SetComputeRootSignature(p->root_signature.get());
            else
                list_->SetGraphicsRootSignature(p->root_signature.get());
            sent_tables_[p->compute] = {};
            sent_push_[p->compute].reset();
        }
        if (changed_root || switched_point) {
            for (uint32_t i = 0; i < max_bind_groups; i++)
                if (groups_[i])
                    dirty_sets_ |= 1u << i;
            table_dirty_ |= dirty_sets_;
            push_dirty_ = push_used_ != 0;
        }
        // the stride lives in the vertex buffer view: only slots whose stride changed have to be sent again
        if (!p->compute)
            for (uint32_t slots = vertex_mask_ & ~vertex_dirty_; slots; slots &= slots - 1) {
                const auto i = static_cast<uint32_t>(std::countr_zero(slots));
                if (vbuffers_[i].StrideInBytes != p->strides[i])
                    vertex_dirty_ |= 1u << i;
            }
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
        const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(offsets.size()), max_dynamic_offsets);
        if (groups_[set] == group && dynamic_counts_[set] == count &&
            std::equal(offsets.begin(), offsets.begin() + count, dynamic_offsets_[set].begin()))
            return;
        if (groups_[set] != group) {
            bound_tables& t = bound_tables_[set];
            t.table = device_.resource_heap_.gpu(g->table_offset);
            t.samplers = device_.sampler_heap_.gpu(g->sampler_offset);
            t.dynamic_base = g->dynamic_base;
            t.dynamic_count = g->dynamic_count;
            table_dirty_ |= 1u << set;
        }
        groups_[set] = group;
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
        const D3D12_VIEWPORT next = {v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
        if (have_viewport_ && !invalid_ && std::memcmp(&next, &viewport_, sizeof(next)) == 0)
            return;
        viewport_ = next;
        have_viewport_ = true;
        list_->RSSetViewports(1, &viewport_);
    }

    void cmd_list::set_scissor(const rect& r) {
        const D3D12_RECT next = {r.x, r.y, r.x + static_cast<LONG>(r.width), r.y + static_cast<LONG>(r.height)};
        if (have_scissor_ && !invalid_ && std::memcmp(&next, &scissor_, sizeof(next)) == 0)
            return;
        scissor_ = next;
        have_scissor_ = true;
        list_->RSSetScissorRects(1, &scissor_);
    }

    void cmd_list::set_vertex_buffer(uint32_t slot, buffer_handle buffer, uint64_t offset) {
        // Re-binding what is bound (the common case across draws): no lookup or validation when no
        // buffer was destroyed since the binding was checked.
        if (!device_.use_validator_ && slot < max_vertex_streams && buffer && (vertex_mask_ & (1u << slot)) &&
            vhandles_[slot] == buffer && vhandle_offsets_[slot] == offset &&
            vepochs_[slot] == device_.buffer_epoch_.load(std::memory_order_relaxed))
            return;
        buffer_rec* b = device_.buffers_.get(buffer);
        if (!b || slot >= max_vertex_streams ||
            !detail::valid_native_buffer_view(b->desc, offset, buffer_usage::vertex, 1)) {
            fail("SetVertexBuffer: unknown buffer, slot or invalid view range");
            return;
        }
        if (device_.use_validator_)
            device_.validator_.expect_buffer(buffer, state::vertex_buffer, "SetVertexBuffer");
        const D3D12_GPU_VIRTUAL_ADDRESS location = b->address + offset;
        const UINT size = static_cast<UINT>(b->desc.size - offset);
        vhandles_[slot] = buffer;
        vhandle_offsets_[slot] = offset;
        vepochs_[slot] = device_.buffer_epoch_.load(std::memory_order_relaxed);
        if ((vertex_mask_ & (1u << slot)) && vbuffers_[slot].BufferLocation == location &&
            vbuffers_[slot].SizeInBytes == size)
            return;
        vbuffers_[slot].BufferLocation = location;
        vbuffers_[slot].SizeInBytes = size;
        vertex_mask_ |= 1u << slot;
        vertex_dirty_ |= 1u << slot;
    }

    void cmd_list::set_index_buffer(buffer_handle buffer, index_type type, uint64_t offset) {
        if (have_index_ && !invalid_ && !device_.use_validator_ && buffer && ihandle_ == buffer &&
            ihandle_offset_ == offset && ihandle_type_ == type &&
            iepoch_ == device_.buffer_epoch_.load(std::memory_order_relaxed))
            return;
        buffer_rec* b = device_.buffers_.get(buffer);
        if (!b || !detail::valid_native_buffer_view(b->desc, offset, buffer_usage::index,
                                                    type == index_type::u16 ? 2u : 4u)) {
            have_index_ = false;
            fail("SetIndexBuffer: unknown buffer or invalid view range");
            return;
        }
        if (device_.use_validator_)
            device_.validator_.expect_buffer(buffer, state::index_buffer, "SetIndexBuffer");
        ihandle_ = buffer;
        ihandle_offset_ = offset;
        ihandle_type_ = type;
        iepoch_ = device_.buffer_epoch_.load(std::memory_order_relaxed);
        const D3D12_INDEX_BUFFER_VIEW next = {b->address + offset, static_cast<UINT>(b->desc.size - offset),
                                              type == index_type::u16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
        if (have_index_ && !invalid_ && next.BufferLocation == index_view_.BufferLocation &&
            next.SizeInBytes == index_view_.SizeInBytes && next.Format == index_view_.Format)
            return;
        index_view_ = next;
        index_capacity_ = next.SizeInBytes >> (type == index_type::u16 ? 1 : 2);
        have_index_ = true;
        list_->IASetIndexBuffer(&index_view_);
    }

    void cmd_list::set_stencil_reference(uint32_t value) {
        if (have_stencil_ref_ && !invalid_ && stencil_ref_ == value)
            return;
        stencil_ref_ = value;
        have_stencil_ref_ = true;
        list_->OMSetStencilRef(value);
    }

    // Signatures live for the device lifetime. Keep dispatch and draw caches independent.
    ID3D12CommandSignature* cmd_list::signature(bool dispatch, uint32_t stride) {
        if (dispatch) {
            if (!dispatch_signature_)
                dispatch_signature_ = device_.signature(true, 0);
            return dispatch_signature_;
        }
        if (!draw_signature_ || draw_signature_stride_ != stride) {
            draw_signature_ = device_.signature(false, stride);
            draw_signature_stride_ = stride;
        }
        return draw_signature_;
    }

    void cmd_list::invalidate_bound_state() {
        invalid_ = true;
        heaps_set_ = false;
        native_bindings_.reset();
        topology_ = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
        for (uint32_t i = 0; i < max_bind_groups; i++)
            if (groups_[i])
                dirty_sets_ |= 1u << i;
        table_dirty_ |= dirty_sets_;
        push_dirty_ = push_used_ != 0;
        vertex_dirty_ = vertex_mask_;
    }

    void cmd_list::flush_bindings() {
        if (!have_pipeline_)
            return;
        // A barrier may transition resources between binding and dispatch (e.g. GPU culling).
        if (device_.use_validator_) {
            for (uint32_t i = 0; i < max_bind_groups; ++i) {
                if (!(pipeline_.params.set_mask & (1u << i)) || !groups_[i])
                    continue;
                validated_groups_[i].validate(groups_[i], device_.validator_, [&] {
                    const auto* group = device_.bind_groups_.get(groups_[i]);
                    if (!group) {
                        fail("draw or dispatch with a destroyed bind group");
                        return false;
                    }
                    return device_.validator_.expect_all(group->bound, "Draw/Dispatch");
                });
            }
        }
        if (invalid_) {
            invalid_ = false;
            if (pipeline_.pso) {
                list_->SetPipelineState(pipeline_.pso);
                native_bindings_.update_pipeline(pipeline_.pso);
            }
            if (!heaps_set_ && queue_ != queue_type::copy) {
                ID3D12DescriptorHeap* heaps[2] = {device_.resource_heap_.heap(), device_.sampler_heap_.heap()};
                list_->SetDescriptorHeaps(2, heaps);
                heaps_set_ = true;
            }
            if (pipeline_.compute)
                list_->SetComputeRootSignature(pipeline_.root);
            else
                list_->SetGraphicsRootSignature(pipeline_.root);
            native_bindings_.update_root(pipeline_.compute, pipeline_.root);
            sent_tables_ = {};
            for (auto& cache : sent_push_)
                cache.reset();
            if (in_rendering_ && !pipeline_.compute) {
                list_->IASetPrimitiveTopology(pipeline_.topology);
                topology_ = pipeline_.topology;
                if (have_viewport_)
                    list_->RSSetViewports(1, &viewport_);
                if (have_scissor_)
                    list_->RSSetScissorRects(1, &scissor_);
                list_->OMSetStencilRef(stencil_ref_);
                if (have_index_)
                    list_->IASetIndexBuffer(&index_view_);
            }
        }

        if (vertex_dirty_ && !pipeline_.compute) {
            // each run of adjacent dirty slots goes in one call
            detail::for_each_dirty_run(vertex_dirty_, [&](uint32_t first, uint32_t count) {
                for (uint32_t i = first; i < first + count; i++)
                    vbuffers_[i].StrideInBytes = pipeline_.strides[i];
                list_->IASetVertexBuffers(first, count, &vbuffers_[first]);
            });
            vertex_dirty_ = 0;
        }

        if (!dirty_sets_ && !push_dirty_)
            return;
        const root_params& layout = pipeline_.params;
        if (dirty_sets_) {
            for (uint32_t pending = dirty_sets_ & layout.set_mask; pending; pending &= pending - 1) {
                const auto i = static_cast<uint32_t>(std::countr_zero(pending));
                if (!groups_[i]) {
                    fail("draw with a destroyed or missing bind group at set " + std::to_string(i));
                    continue;
                }
                const bound_tables& g = bound_tables_[i];
                // root arguments hold until the root signature is set again, which clears sent_tables_: a table
                // already in its parameter (groups share deduplicated sampler tables) is not sent twice
                sent_tables& sent = sent_tables_[pipeline_.compute][i];
                if ((table_dirty_ & (1u << i)) && layout.table[i] >= 0 && sent.table.ptr != g.table.ptr) {
                    if (pipeline_.compute)
                        list_->SetComputeRootDescriptorTable(layout.table[i], g.table);
                    else
                        list_->SetGraphicsRootDescriptorTable(layout.table[i], g.table);
                    sent.table = g.table;
                }
                if ((table_dirty_ & (1u << i)) && layout.samplers[i] >= 0 && sent.samplers.ptr != g.samplers.ptr) {
                    if (pipeline_.compute)
                        list_->SetComputeRootDescriptorTable(layout.samplers[i], g.samplers);
                    else
                        list_->SetGraphicsRootDescriptorTable(layout.samplers[i], g.samplers);
                    sent.samplers = g.samplers;
                }
                for (uint32_t k = 0; k < dynamic_counts_[i] && k < g.dynamic_count; k++) {
                    const int param = layout.dynamic[i][k];
                    if (param < 0)
                        continue;
                    const D3D12_GPU_VIRTUAL_ADDRESS address = g.dynamic_base[k] + dynamic_offsets_[i][k];
                    const uint32_t bit = 1u << k;
                    if ((sent.dynamic_valid & bit) && sent.dynamic[k] == address)
                        continue;
                    sent.dynamic_valid |= bit;
                    sent.dynamic[k] = address;
                    if (pipeline_.compute)
                        list_->SetComputeRootConstantBufferView(param, address);
                    else
                        list_->SetGraphicsRootConstantBufferView(param, address);
                }
            }
            dirty_sets_ = 0;
            table_dirty_ = 0;
        }
        if (push_dirty_ && layout.push >= 0) {
            const auto changed = sent_push_[pipeline_.compute].update(std::span(push_).first(layout.push_bytes / 4));
            if (changed.count) {
                if (pipeline_.compute)
                    list_->SetComputeRoot32BitConstants(layout.push, changed.count, push_.data() + changed.first,
                                                        changed.first);
                else
                    list_->SetGraphicsRoot32BitConstants(layout.push, changed.count, push_.data() + changed.first,
                                                         changed.first);
            }
            push_dirty_ = false;
        }
    }

    inline void cmd_list::flush_draw_bindings() {
        // Consecutive terrain ranges share all root and IA state. Validation must
        // still observe resource transitions even when no bindings changed.
        if (dirty_sets_ || vertex_dirty_ || push_dirty_ || invalid_ || device_.use_validator_)
            flush_bindings();
    }

    void cmd_list::draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                        uint32_t first_instance) {
        if (pipeline_pending_ || !vertex_count || !instance_count)
            return;
        if (!have_pipeline_ || pipeline_.compute || !in_rendering_) {
            fail("Draw without a graphics pipeline or outside a rendering pass");
            return;
        }
        flush_draw_bindings();
        list_->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
        counters_.draws++;
    }

    void cmd_list::draw_indexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                int32_t vertex_offset, uint32_t first_instance) {
        if (pipeline_pending_ || !index_count || !instance_count)
            return;
        if (!have_pipeline_ || pipeline_.compute || !in_rendering_ || !have_index_) {
            fail("DrawIndexed without a graphics pipeline, index buffer or rendering pass");
            return;
        }
        if (static_cast<uint64_t>(first_index) + index_count > index_capacity_) {
            fail("DrawIndexed: index range exceeds the bound view");
            return;
        }
        flush_draw_bindings();
        list_->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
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
        ID3D12CommandSignature* sig = signature(false, stride);
        if (!sig) {
            fail("DrawIndexedIndirect: command signature creation failed");
            return;
        }
        flush_draw_bindings();
        list_->ExecuteIndirect(sig, max_draws, a->resource.get(), offset, nullptr, 0);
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
        if (count_offset % 4 || !has(c->desc.usage, buffer_usage::indirect) || count_offset > c->desc.size ||
            c->desc.size - count_offset < 4) {
            fail("DrawIndexedIndirectCount: invalid count range");
            return;
        }
        if (device_.use_validator_) {
            device_.validator_.expect_buffer(args, state::indirect_argument, "DrawIndexedIndirectCount args");
            device_.validator_.expect_buffer(count_buffer, state::indirect_argument, "DrawIndexedIndirectCount count");
        }
        ID3D12CommandSignature* sig = signature(false, stride);
        if (!sig) {
            fail("DrawIndexedIndirectCount: command signature creation failed");
            return;
        }
        flush_draw_bindings();
        list_->ExecuteIndirect(sig, max_draws, a->resource.get(), offset, c->resource.get(), count_offset);
        counters_.indirect++;
    }

    void cmd_list::dispatch(uint32_t x, uint32_t y, uint32_t z) {
        if (!x || !y || !z || pipeline_pending_)
            return;
        if (!have_pipeline_ || !pipeline_.compute || pipeline_.graph || in_rendering_) {
            fail("Dispatch without a compute pipeline or inside a rendering pass");
            return;
        }
        flush_bindings();
        list_->Dispatch(x, y, z);
        counters_.dispatches++;
    }

    void cmd_list::dispatch_graph(const void* records, uint32_t count, uint32_t stride) {
        if (!have_pipeline_ || !pipeline_.graph || in_rendering_) {
            fail("DispatchGraph without a work graph or inside a rendering pass");
            return;
        }
        if (!list10_checked_) {
            list10_ = list_.try_as<ID3D12GraphicsCommandList10>();
            list10_checked_ = true;
        }
        ID3D12GraphicsCommandList10* list10 = list10_.get();
        if (!list10) {
            fail("DispatchGraph: the command list has no ID3D12GraphicsCommandList10 (old runtime)");
            return;
        }
        flush_bindings();
        D3D12_SET_PROGRAM_DESC sp{};
        sp.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
        sp.WorkGraph.ProgramIdentifier = pipeline_.program;
        // the backing memory is initialized by the first program set that uses it, later sets keep its state
        const bool first = pipeline_.backing_ready && !pipeline_.backing_ready->exchange(true);
        sp.WorkGraph.Flags = first ? D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE : D3D12_SET_WORK_GRAPH_FLAG_NONE;
        sp.WorkGraph.BackingMemory = pipeline_.backing_range;
        list10->SetProgram(&sp);
        D3D12_DISPATCH_GRAPH_DESC dg{};
        dg.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dg.NodeCPUInput.EntrypointIndex = 0;
        dg.NodeCPUInput.NumRecords = count;
        dg.NodeCPUInput.pRecords = records;
        dg.NodeCPUInput.RecordStrideInBytes = stride;
        list10->DispatchGraph(&dg);
        // SetProgram replaced the native pipeline; do not reuse its root arguments.
        native_bindings_.reset();
        have_pipeline_ = false;
        counters_.dispatches++;
    }

    void cmd_list::dispatch_indirect(buffer_handle args, uint64_t offset) {
        buffer_rec* a = device_.buffers_.get(args);
        if (pipeline_pending_)
            return;
        if (queue_ == queue_type::copy || !a || !detail::valid_dispatch_arguments(a->desc, offset) || !have_pipeline_ || !pipeline_.compute ||
            pipeline_.graph || in_rendering_) {
            fail("DispatchIndirect: invalid argument range or missing compute pipeline");
            return;
        }
        if (device_.use_validator_)
            device_.validator_.expect_buffer(args, state::indirect_argument, "DispatchIndirect args");
        ID3D12CommandSignature* sig = signature(true, 0);
        if (!sig) {
            fail("DispatchIndirect: command signature creation failed");
            return;
        }
        flush_bindings();
        list_->ExecuteIndirect(sig, 1, a->resource.get(), offset, nullptr, 0);
        counters_.dispatches++;
    }

    void cmd_list::write_timestamp(query_set_handle set, uint32_t index) {
        query_rec* q = device_.queries_.get(set);
        if (!q || index >= q->count) {
            fail("WriteTimestamp: bad query set or index");
            return;
        }
        list_->EndQuery(q->heap.get(), D3D12_QUERY_TYPE_TIMESTAMP, index);
    }

    void cmd_list::resolve_queries(query_set_handle set, uint32_t first, uint32_t count, buffer_handle dst,
                                   uint64_t dst_offset) {
        query_rec* q = device_.queries_.get(set);
        buffer_rec* b = device_.buffers_.get(dst);
        if (!q || !b || first + count > q->count) {
            fail("ResolveQueries: bad query set or buffer");
            return;
        }
        list_->ResolveQueryData(q->heap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first, count, b->resource.get(), dst_offset);
    }

    void cmd_list::begin_debug_label(const char* name, uint32_t) {
        open_labels_++;
        list_->BeginEvent(1, name, static_cast<UINT>(std::strlen(name) + 1));
    }

    void cmd_list::end_debug_label() {
        if (--open_labels_ < 0) {
            fail("EndDebugLabel without BeginDebugLabel");
            open_labels_ = 0;
            return;
        }
        list_->EndEvent();
    }
}
