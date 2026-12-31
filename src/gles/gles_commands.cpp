#include <conduit/submission.hpp>
#include "common/command_state.hpp"
#include "common/reusable_scratch.hpp"
#include "common/fill_range.hpp"
#include "common/color_mip_policy.hpp"
#include "common/fill_pattern.hpp"
#include "gles/gles_internal.hpp"
#include "gles/webgl_buffer_policy.hpp"
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>

#ifdef __EMSCRIPTEN__
// WebGL exposes readback via getBufferSubData, not GLES buffer mapping. Only used for explicit
// readback and otherwise-illegal cross-class GPU copies; normal CPU uploads never take this path.
EM_JS(void, conduit_webgl_read_buffer, (int offset, int bytes, void* destination),
      { GLctx.getBufferSubData(0x8F36, offset, HEAPU8, destination >>> 0, bytes); });
#endif

namespace conduit::gles {
    namespace {
        // gl takes offsets into the bound buffer as pointers
        const void* gl_offset(uint64_t offset) {
            return reinterpret_cast<const void*>(static_cast<uintptr_t>(offset)); // NOLINT(performance-no-int-to-ptr)
        }

        enum op : uint16_t {
            op_memory_barrier,
            op_copy_buffer,
            op_buffer_to_texture,
            op_texture_to_buffer,
            op_copy_texture,
            op_generate_mips,
            op_fill_buffer,
            op_resolve_texture,
            op_begin_rendering,
            op_end_rendering,
            op_set_pipeline,
            op_set_bind_group,
            op_push_constants,
            op_viewport,
            op_scissor,
            op_vertex_buffer,
            op_index_buffer,
            op_stencil_reference,
            op_draw,
            op_draw_indexed,
            op_draw_indexed_indirect,
            op_dispatch,
            op_dispatch_indirect,
            op_resolve_queries,
            op_debug_begin,
            op_debug_end,
            op_invalidate,
        };

        struct p_barrier {
            GLbitfield bits;
        };
        struct p_copy_buffer {
            buffer_handle dst, src;
            uint64_t dst_offset, src_offset, size;
        };
        struct p_buffer_texture {
            texture_handle texture;
            buffer_handle buffer;
            uint32_t count;
        };
        struct p_copy_texture {
            texture_handle dst, src;
            uint32_t count;
        };
        struct p_fill {
            buffer_handle dst;
            uint64_t offset, size;
            uint32_t value;
        };
        struct p_resolve {
            texture_handle dst, src;
        };
        struct p_begin {
            rendering_desc desc;
        };
        struct p_pipeline {
            pipeline_handle pipeline;
        };
        struct p_group {
            uint32_t set;
            bind_group_handle group;
            uint32_t count;
        };
        struct p_push {
            uint32_t offset, bytes;
        };
        struct p_vertex {
            uint32_t slot;
            buffer_handle buffer;
            uint64_t offset;
        };
        struct p_index {
            buffer_handle buffer;
            index_type type;
            uint64_t offset;
        };
        struct p_u32 {
            uint32_t value;
        };
        struct p_draw {
            uint32_t vertex_count, instance_count, first_vertex, first_instance;
        };
        struct p_draw_indexed {
            uint32_t index_count, instance_count, first_index;
            int32_t vertex_offset;
            uint32_t first_instance;
        };
        struct p_indirect {
            buffer_handle args;
            uint64_t offset;
            uint32_t max_draws, stride;
        };
        struct p_dispatch {
            uint32_t x, y, z;
        };
        struct p_dispatch_indirect {
            buffer_handle args;
            uint64_t offset;
        };
        struct p_queries {
            buffer_handle dst;
            uint64_t offset;
            uint32_t count;
        };

        GLbitfield barrier_bits(state before, state after) {
            if (!has(before, state::shader_write))
                return 0;
            GLbitfield bits = 0;
            if (has(after, state::vertex_buffer))
                bits |= GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT;
            if (has(after, state::index_buffer))
                bits |= GL_ELEMENT_ARRAY_BARRIER_BIT;
            if (has(after, state::uniform_buffer))
                bits |= GL_UNIFORM_BARRIER_BIT;
            if (has(after, state::indirect_argument))
                bits |= GL_COMMAND_BARRIER_BIT;
            if (has(after, state::shader_read) || has(after, state::shader_write))
                bits |= GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                        GL_SHADER_STORAGE_BARRIER_BIT | GL_UNIFORM_BARRIER_BIT;
            if (has(after, state::copy_src) || has(after, state::copy_dst))
                bits |= GL_BUFFER_UPDATE_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT | GL_PIXEL_BUFFER_BARRIER_BIT;
            if (has(after, state::color_target) || has(after, state::depth_write) || has(after, state::depth_read) ||
                has(after, state::present) || has(after, state::resolve_src) || has(after, state::resolve_dst))
                bits |= GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT;
            return bits ? bits : static_cast<GLbitfield>(GL_ALL_BARRIER_BITS);
        }

        uint16_t float_to_half(float f) {
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            const uint32_t sign = (bits >> 16) & 0x8000u;
            int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
            uint32_t mantissa = bits & 0x7FFFFFu;
            if (((bits >> 23) & 0xFF) == 0xFF)
                return static_cast<uint16_t>(sign | 0x7C00u | (mantissa ? 0x200u : 0u));
            if (exponent >= 31)
                return static_cast<uint16_t>(sign | 0x7C00u);
            if (exponent <= 0) {
                if (exponent < -10)
                    return static_cast<uint16_t>(sign);
                mantissa |= 0x800000u;
                const uint32_t shift = static_cast<uint32_t>(14 - exponent);
                return static_cast<uint16_t>(sign | ((mantissa + (1u << (shift - 1))) >> shift));
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | ((mantissa + 0x1000u) >> 13));
        }
    }

    // ---------------------------------------------------------------- recording

    void cmd_list::begin(queue_type queue) {
        recorded_.reset();
        queue_ = queue;
        last_op_ = UINT16_MAX;
        recording_pass_ = false;
        if (stream_.capacity() == 0)
            stream_ = device_.take_stream();
        stream_.clear();
        counters_ = {};
    }

    void cmd_list::barrier(std::span<const texture_barrier> textures, std::span<const buffer_barrier> buffers) {
        last_op_ = UINT16_MAX;
        counters_.barriers += textures.size() + buffers.size();
        if (!device_.features().compute && !device_.features().storage_images)
            return;
        GLbitfield bits = 0;
        for (const texture_barrier& t : textures)
            bits |= barrier_bits(t.before, t.after);
        for (const buffer_barrier& b : buffers)
            bits |= barrier_bits(b.before, b.after);
        if (bits)
            emit(op_memory_barrier, p_barrier{bits});
    }

    void cmd_list::uav_barrier(buffer_handle) {
        counters_.barriers++;
        if (device_.features().compute)
            emit(op_memory_barrier, p_barrier{static_cast<GLbitfield>(GL_ALL_BARRIER_BITS)});
    }

    void cmd_list::uav_barrier(texture_handle) {
        counters_.barriers++;
        if (device_.features().compute)
            emit(op_memory_barrier, p_barrier{static_cast<GLbitfield>(GL_ALL_BARRIER_BITS)});
    }

    void cmd_list::copy_buffer(buffer_handle dst, uint64_t dst_offset, buffer_handle src, uint64_t src_offset,
                               uint64_t size) {
        if (!size)
            return;
        emit(op_copy_buffer, p_copy_buffer{dst, src, dst_offset, src_offset, size});
    }

    void cmd_list::copy_buffer_to_texture(texture_handle dst, buffer_handle src,
                                          std::span<const buffer_texture_copy> regions) {
        emit(op_buffer_to_texture, p_buffer_texture{dst, src, static_cast<uint32_t>(regions.size())}, regions.data(),
             regions.size_bytes());
    }

    void cmd_list::copy_texture_to_buffer(buffer_handle dst, texture_handle src,
                                          std::span<const buffer_texture_copy> regions) {
        emit(op_texture_to_buffer, p_buffer_texture{src, dst, static_cast<uint32_t>(regions.size())}, regions.data(),
             regions.size_bytes());
    }

    void cmd_list::copy_texture(texture_handle dst, texture_handle src, std::span<const texture_copy> regions) {
        emit(op_copy_texture, p_copy_texture{dst, src, static_cast<uint32_t>(regions.size())}, regions.data(),
             regions.size_bytes());
    }

    bool cmd_list::generate_mips(texture_handle h) {
        const auto* desc = device_.get_desc(h);
        if (!desc || recording_pass_ || queue_ != queue_type::graphics ||
            !detail::can_generate_color_mips(*desc, device_.caps().format_support(desc->format)))
            return false;
        emit(op_generate_mips, h);
        return true;
    }

    void cmd_list::fill_buffer(buffer_handle dst, uint64_t offset, uint64_t size, uint32_t value) {
        emit(op_fill_buffer, p_fill{dst, offset, size, value});
    }

    void cmd_list::resolve_texture(texture_handle dst, texture_handle src) {
        emit(op_resolve_texture, p_resolve{dst, src});
    }

    void cmd_list::begin_rendering(const rendering_desc& desc) {
        recorded_.reset();
        recording_pass_ = true;
        emit(op_begin_rendering, p_begin{desc});
    }

    void cmd_list::end_rendering() {
        recording_pass_ = false;
        recorded_.reset();
        emit_op(op_end_rendering);
    }

    void cmd_list::set_pipeline(pipeline_handle pipeline) {
        if (!recorded_.pipeline(pipeline))
            return;
        counters_.pipeline_binds++;
        emit(op_set_pipeline, p_pipeline{pipeline});
    }

    void cmd_list::set_bind_group(uint32_t set, bind_group_handle group, std::span<const uint32_t> dynamic_offsets) {
        if (!recorded_.group(set, group, dynamic_offsets))
            return;
        counters_.group_binds++;
        emit(op_set_bind_group, p_group{set, group, static_cast<uint32_t>(dynamic_offsets.size())},
             dynamic_offsets.data(), dynamic_offsets.size_bytes());
    }

    void cmd_list::push_constants(const void* data, uint32_t bytes, uint32_t offset) {
        emit(op_push_constants, p_push{offset, bytes}, data, bytes);
    }

    void cmd_list::set_viewport(const viewport& v) {
        emit(op_viewport, v);
    }

    void cmd_list::set_scissor(const rect& r) {
        if (!recorded_.scissor(r))
            return;
        emit(op_scissor, r);
    }

    void cmd_list::set_vertex_buffer(uint32_t slot, buffer_handle buffer, uint64_t offset) {
        if (!recorded_.vertex(slot, buffer, offset))
            return;
        emit(op_vertex_buffer, p_vertex{slot, buffer, offset});
    }

    void cmd_list::set_index_buffer(buffer_handle buffer, index_type type, uint64_t offset) {
        if (!recorded_.index(buffer, type, offset))
            return;
        emit(op_index_buffer, p_index{buffer, type, offset});
    }

    void cmd_list::set_stencil_reference(uint32_t value) {
        emit(op_stencil_reference, p_u32{value});
    }

    void cmd_list::draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                        uint32_t first_instance) {
        counters_.draws++;
        emit(op_draw, p_draw{vertex_count, instance_count, first_vertex, first_instance});
    }

    void cmd_list::draw_indexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                int32_t vertex_offset, uint32_t first_instance) {
        counters_.draws++;
        emit(op_draw_indexed, p_draw_indexed{index_count, instance_count, first_index, vertex_offset, first_instance});
    }

    void cmd_list::draw_indexed_indirect(buffer_handle args, uint64_t offset, uint32_t max_draws, uint32_t stride) {
        if (!max_draws)
            return;
        stride = indexed_draw_stride(stride);
        const auto* desc = device_.get_desc(args);
        if (!desc || !valid_indexed_draw_range(*desc, {args, offset, max_draws, stride}) || stride > INT32_MAX) {
            device_.report_error("DrawIndexedIndirect: invalid range");
            return;
        }
        // Consecutive draw records imply that no state (or barrier/debug boundary) changed.
        if (last_op_ == op_draw_indexed_indirect && device_.options_.merge_adjacent_indirect_draws &&
            device_.features().multi_draw_indirect && stream_.patch_tail<p_indirect>([&](p_indirect& previous) {
                indexed_draw_range run{previous.args, previous.offset, previous.max_draws, previous.stride};
                if (!merge_indexed_draw_ranges(run, {args, offset, max_draws, stride}, INT32_MAX))
                    return false;
                previous.max_draws = run.count;
                return true;
            })) {
            counters_.indirect++;
            return;
        }
        counters_.indirect++;
        emit(op_draw_indexed_indirect, p_indirect{args, offset, max_draws, stride});
    }

    // there is no GPU-side count in OpenGL ES: every slot runs, and the culling shader zeroes the ones it drops
    void cmd_list::draw_indexed_indirect_count(buffer_handle args, uint64_t offset, buffer_handle, uint64_t,
                                               uint32_t max_draws, uint32_t stride) {
        draw_indexed_indirect(args, offset, max_draws, stride);
    }

    void cmd_list::dispatch(uint32_t x, uint32_t y, uint32_t z) {
        counters_.dispatches++;
        emit(op_dispatch, p_dispatch{x, y, z});
    }

    void cmd_list::dispatch_indirect(buffer_handle args, uint64_t offset) {
        counters_.dispatches++;
        emit(op_dispatch_indirect, p_dispatch_indirect{args, offset});
    }

    void cmd_list::write_timestamp(query_set_handle, uint32_t) {}

    void cmd_list::resolve_queries(query_set_handle, uint32_t, uint32_t count, buffer_handle dst, uint64_t dst_offset) {
        // there are no timestamps in OpenGL ES 3.x: the results read as zero
        emit(op_resolve_queries, p_queries{dst, dst_offset, count});
    }

    void cmd_list::begin_debug_label(const char* name, uint32_t) {
        const size_t n = std::strlen(name);
        emit(op_debug_begin, p_u32{static_cast<uint32_t>(n)}, name, n);
    }

    void cmd_list::end_debug_label() {
        emit_op(op_debug_end);
    }

    void cmd_list::invalidate_bound_state() {
        recorded_.reset();
        emit_op(op_invalidate);
    }

    // ---------------------------------------------------------------- device helpers

    void device::forget_buffer(GLuint gl) {
        for (attrib_state& a : cache_.attribs)
            if (a.valid && a.buffer == gl)
                a.valid = false;
        if (cache_.array_buffer == gl)
            cache_.array_buffer = ~0u;
        if (cache_.element_buffer == gl)
            cache_.element_buffer = ~0u;
        if (cache_.copy_read_buffer == gl)
            cache_.copy_read_buffer = ~0u;
        if (cache_.copy_write_buffer == gl)
            cache_.copy_write_buffer = ~0u;
        if (cache_.draw_indirect_buffer == gl)
            cache_.draw_indirect_buffer = ~0u;
        if (cache_.dispatch_indirect_buffer == gl)
            cache_.dispatch_indirect_buffer = ~0u;
        for (range_binding& r : cache_.uniform_ranges)
            if (r.buffer == gl)
                r = range_binding{};
        for (range_binding& r : cache_.storage_ranges)
            if (r.buffer == gl)
                r = range_binding{};
    }

    void device::resync() {
        cache_.reset();
        gl_.glBindVertexArray(vao_);
        gl_.glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        gl_.glPixelStorei(GL_PACK_ALIGNMENT, 1);
    }

    device::push_range device::push_alloc(uint64_t bytes) {
        const uint64_t alignment = std::max<uint64_t>(caps_.limits.uniform_buffer_alignment, 16);
        const auto slot = push_pages_.allocate(bytes, alignment);
        if (slot.page >= push_buffers_.size()) {
            push_buffers_.resize(slot.page + 1);
            gl_.glGenBuffers(1, &push_buffers_[slot.page]);
        }
        const GLuint buffer = push_buffers_[slot.page];
        if (slot.reset_store) {
            // The planner only replaces pages unused by this replay. Earlier
            // queued draws retain their old store through GL buffer orphaning.
            bind_transfer_buffer(GL_COPY_WRITE_BUFFER, buffer);
            gl_.glBufferData(GL_COPY_WRITE_BUFFER, static_cast<GLsizeiptr>(slot.capacity), nullptr, GL_STREAM_DRAW);
        }
        return {buffer, slot.offset};
    }

    const framebuffer* device::framebuffer_for(const std::array<uint64_t, max_color_targets + 1>& key,
                                               const rendering_desc& desc, bool) {
        if (last_framebuffer_ && last_framebuffer_->key == key)
            return last_framebuffer_;
        const auto found = framebuffers_.find(key);
        if (found != framebuffers_.end())
            return last_framebuffer_ = &found->second;

        framebuffer fb;
        fb.key = key;
        gl_.glGenFramebuffers(1, &fb.id);
        bind_framebuffer(GL_FRAMEBUFFER, fb.id);
        const auto attach = [&](GLenum point, const texture& t, uint32_t mip, uint32_t layer) {
            if (t.renderbuffer) {
                gl_.glFramebufferRenderbuffer(GL_FRAMEBUFFER, point, GL_RENDERBUFFER, t.gl);
            } else if (t.target == GL_TEXTURE_2D) {
                gl_.glFramebufferTexture2D(GL_FRAMEBUFFER, point, GL_TEXTURE_2D, t.gl, static_cast<GLint>(mip));
            } else if (t.target == GL_TEXTURE_CUBE_MAP) {
                gl_.glFramebufferTexture2D(GL_FRAMEBUFFER, point, GL_TEXTURE_CUBE_MAP_POSITIVE_X + layer, t.gl,
                                           static_cast<GLint>(mip));
            } else {
                gl_.glFramebufferTextureLayer(GL_FRAMEBUFFER, point, t.gl, static_cast<GLint>(mip),
                                              static_cast<GLint>(layer));
            }
        };
        GLenum buffers[max_color_targets];
        for (uint32_t i = 0; i < desc.color_count; i++) {
            const color_attachment& c = desc.colors[i];
            const texture* t = textures_.get(c.texture);
            if (t)
                attach(GL_COLOR_ATTACHMENT0 + i, *t, c.mip, c.layer);
            buffers[i] = GL_COLOR_ATTACHMENT0 + i;
        }
        fb.color_count = desc.color_count;
        if (desc.color_count) {
            gl_.glDrawBuffers(static_cast<GLsizei>(desc.color_count), buffers);
            gl_.glReadBuffer(GL_COLOR_ATTACHMENT0);
        } else {
            const GLenum none = GL_NONE;
            gl_.glDrawBuffers(1, &none);
            gl_.glReadBuffer(GL_NONE);
        }
        if (const texture* d = textures_.get(desc.depth.texture)) {
            fb.depth_attachment = has_stencil(d->desc.format) ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
            attach(fb.depth_attachment, *d, desc.depth.mip, desc.depth.layer);
        }
        const GLenum status = gl_.glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE)
            report_error("a render pass framebuffer is incomplete (status 0x" + [&] {
                char text[16];
                std::snprintf(text, sizeof(text), "%X", status);
                return std::string(text);
            }() + "): the attachments' formats or sizes do not go together");
        return last_framebuffer_ = &framebuffers_.emplace(key, fb).first->second;
    }

    void device::present_texture(texture_handle handle, gl_surface& surface, present_mode mode) {
        const texture* t = textures_.get(handle);
        if (!t || t->renderbuffer)
            return;
        if (!surface.bind())
            return;
        // FIFO is explicitly synchronized. For a requested immediate or
        // mailbox fallback, attempt an unsynchronized EGL swap on the window
        // surface even if the initial pbuffer capability probe failed.
        // egl_surface::set_interval falls back to 1 when the driver rejects 0.
        surface.set_interval(mode == present_mode::fifo ? 1 : 0);
        uint32_t dw = 0, dh = 0;
        surface.extent(dw, dh);

        use_scissor_test(false);
        bind_framebuffer(GL_READ_FRAMEBUFFER, scratch_read_);
        gl_.glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t->gl, 0);
        gl_.glReadBuffer(GL_COLOR_ATTACHMENT0);
        bind_framebuffer(GL_DRAW_FRAMEBUFFER, 0);
        // the image is stored top row first, the window wants the bottom row first
        const GLint sw = static_cast<GLint>(t->desc.width), sh = static_cast<GLint>(t->desc.height);
        // the window takes the stored bytes as they are, like an OpenGL ES window surface does
        if (features_.desktop)
            gl_.glDisable(0x8DB9 /* GL_FRAMEBUFFER_SRGB */);
        gl_.glBlitFramebuffer(0, 0, sw, sh, 0, static_cast<GLint>(dh), static_cast<GLint>(dw), 0, GL_COLOR_BUFFER_BIT,
                              sw == static_cast<GLint>(dw) && sh == static_cast<GLint>(dh) ? GL_NEAREST : GL_LINEAR);
        if (features_.desktop)
            gl_.glEnable(0x8DB9 /* GL_FRAMEBUFFER_SRGB */);
        gl_.glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
        frame_timer_.swap(gl_, [&] { surface.swap(); });
    }

    // ---------------------------------------------------------------- replay

    namespace {
        class replayer {
        public:
            explicit replayer(device& d) : dev_(d), gl_(d.gl()), cache_(d.cache()) {}

            void run(const detail::command_bytes& stream) {
                size_t at = 0;
                while (at + 8 <= stream.size()) {
                    uint16_t code;
                    uint32_t extra;
                    std::memcpy(&code, stream.data() + at, 2);
                    std::memcpy(&extra, stream.data() + at + 4, 4);
                    at += 8;
                    const uint8_t* payload = stream.data() + at;
                    size_t payload_bytes = 0;
                    dispatch(code, payload, extra, payload_bytes);
                    at += payload_bytes + extra;
                }
                if (in_pass_)
                    end_pass();
            }

        private:
            template <class T> static T read(const uint8_t* p) {
                T v;
                std::memcpy(&v, p, sizeof(T));
                return v;
            }

            template <class T> T take(const uint8_t* p, size_t& bytes) {
                bytes = sizeof(T);
                return read<T>(p);
            }

            void dispatch(uint16_t code, const uint8_t* p, uint32_t extra, size_t& bytes) {
                switch (code) {
                case op_memory_barrier: {
                    const auto a = take<p_barrier>(p, bytes);
                    if (gl_.glMemoryBarrier)
                        gl_.glMemoryBarrier(a.bits);
                    break;
                }
                case op_copy_buffer:
                    copy_buffer(take<p_copy_buffer>(p, bytes));
                    break;
                case op_buffer_to_texture: {
                    const auto a = take<p_buffer_texture>(p, bytes);
                    buffer_to_texture(a, regions_at<buffer_texture_copy>(p + bytes, a.count));
                    break;
                }
                case op_texture_to_buffer: {
                    const auto a = take<p_buffer_texture>(p, bytes);
                    texture_to_buffer(a, regions_at<buffer_texture_copy>(p + bytes, a.count));
                    break;
                }
                case op_copy_texture: {
                    const auto a = take<p_copy_texture>(p, bytes);
                    copy_texture(a, regions_at<texture_copy>(p + bytes, a.count));
                    break;
                }
                case op_generate_mips:
                    generate_mips(take<texture_handle>(p, bytes));
                    break;
                case op_fill_buffer:
                    fill_buffer(take<p_fill>(p, bytes));
                    break;
                case op_resolve_texture: {
                    const auto a = take<p_resolve>(p, bytes);
                    resolve(a.dst, a.src);
                    break;
                }
                case op_begin_rendering:
                    begin_pass(take<p_begin>(p, bytes).desc);
                    break;
                case op_end_rendering:
                    bytes = 1;
                    end_pass();
                    break;
                case op_set_pipeline:
                    set_pipeline(take<p_pipeline>(p, bytes).pipeline);
                    break;
                case op_set_bind_group: {
                    const auto a = take<p_group>(p, bytes);
                    set_group(a, p + bytes);
                    break;
                }
                case op_push_constants: {
                    const auto a = take<p_push>(p, bytes);
                    if (a.offset <= push_.size() && a.bytes <= push_.size() - a.offset && a.bytes &&
                        std::memcmp(push_.data() + a.offset, p + bytes, a.bytes) != 0) {
                        std::memcpy(push_.data() + a.offset, p + bytes, a.bytes);
                        push_dirty_ = true;
                    }
                    break;
                }
                case op_viewport:
                    set_viewport(take<viewport>(p, bytes));
                    break;
                case op_scissor:
                    set_scissor(take<rect>(p, bytes));
                    break;
                case op_vertex_buffer: {
                    const auto a = take<p_vertex>(p, bytes);
                    // the arrays are only specified again when the next draw cannot reach the new offset
                    if (a.slot < vertex_.size()) {
                        vertex_slot& slot = vertex_[a.slot];
                        if (slot.buffer != a.buffer || !slot.resolved)
                            slot.resolved = dev_.buffer_of(a.buffer);
                        slot.buffer = a.buffer;
                        slot.offset = a.offset;
                    }
                    break;
                }
                case op_index_buffer: {
                    const auto a = take<p_index>(p, bytes);
                    if (index_ != a.buffer || !index_resolved_)
                        index_resolved_ = dev_.buffer_of(a.buffer);
                    index_ = a.buffer;
                    index_type_ = a.type;
                    index_offset_ = a.offset;
                    break;
                }
                case op_stencil_reference:
                    stencil_ref_ = take<p_u32>(p, bytes).value;
                    stencil_dirty_ = true;
                    break;
                case op_draw:
                    draw(take<p_draw>(p, bytes));
                    break;
                case op_draw_indexed:
                    draw_indexed(take<p_draw_indexed>(p, bytes));
                    break;
                case op_draw_indexed_indirect:
                    draw_indirect(take<p_indirect>(p, bytes));
                    break;
                case op_dispatch: {
                    const auto a = take<p_dispatch>(p, bytes);
                    if (prepare_dispatch())
                        gl_.glDispatchCompute(a.x, a.y, a.z);
                    break;
                }
                case op_dispatch_indirect: {
                    const auto a = take<p_dispatch_indirect>(p, bytes);
                    const buffer* b = dev_.buffer_of(a.args);
                    if (b && b->gl && prepare_dispatch() && gl_.glDispatchComputeIndirect) {
                        dev_.bind_transfer_buffer(GL_DISPATCH_INDIRECT_BUFFER, b->gl);
                        gl_.glDispatchComputeIndirect(static_cast<GLintptr>(a.offset));
                    }
                    break;
                }
                case op_resolve_queries:
                    resolve_queries(take<p_queries>(p, bytes));
                    break;
                case op_debug_begin: {
                    const auto a = take<p_u32>(p, bytes);
                    if (dev_.features().debug_groups)
                        gl_.glPushDebugGroup(0x824A, 0, static_cast<GLsizei>(a.value),
                                             reinterpret_cast<const char*>(p + bytes));
                    break;
                }
                case op_debug_end:
                    bytes = 1;
                    if (dev_.features().debug_groups)
                        gl_.glPopDebugGroup();
                    break;
                case op_invalidate:
                    bytes = 1;
                    dev_.resync();
                    pipeline_dirty_ = true;
                    attribs_dirty_ = true;
                    sets_dirty_ = full_sets_dirty_ = 0xF;
                    samplers_dirty_ = true;
                    push_dirty_ = true;
                    stencil_dirty_ = true;
                    if (in_pass_)
                        rebind_pass();
                    break;
                default:
                    (void)extra;
                    dev_.report_error("corrupt command stream");
                    bytes = 0;
                    break;
                }
            }

            template <class T> static std::span<const T> regions_at(const uint8_t* p, uint32_t count) {
                // the stream is byte packed: copy so the elements are aligned
                thread_local std::vector<T> scratch;
                scratch.resize(count);
                if (count)
                    std::memcpy(scratch.data(), p, sizeof(T) * count);
                return {scratch.data(), count};
            }

            // ------------------------------------------------ buffers

            void copy_buffer(const p_copy_buffer& a) {
                buffer* d = dev_.buffer_of(a.dst);
                buffer* s = dev_.buffer_of(a.src);
                if (!d || !s)
                    return;
                const uint64_t size = std::min(
                    {a.size, d->size - std::min(a.dst_offset, d->size), s->size - std::min(a.src_offset, s->size)});
                if (!size)
                    return;
                if (!s->shadow.empty() && s->desc.memory != memory_class::readback) {
                    // the shadow is what the application wrote: it needs no flush to be copied
                    if (d->gl) {
                        dev_.bind_transfer_buffer(GL_COPY_WRITE_BUFFER, d->gl);
                        gl_.glBufferSubData(GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(a.dst_offset),
                                            static_cast<GLsizeiptr>(size), s->shadow.data() + a.src_offset);
                    }
                    if (!d->shadow.empty())
                        std::memcpy(d->shadow.data() + a.dst_offset, s->shadow.data() + a.src_offset, size);
                    return;
                }
                if (d->gl && s->gl) {
#ifdef __EMSCRIPTEN__
                    if (!same_webgl_buffer_type(d->desc.usage, s->desc.usage)) {
                        // WebGL forbids copyBufferSubData across index/data types. Read back in
                        // bounded chunks, then upload; ordinary staging copies already use CPU data.
                        static thread_local detail::reusable_scratch<uint8_t> cross_class_scratch;
                        constexpr uint64_t block = 1u << 20;
                        auto temp = cross_class_scratch.acquire(static_cast<size_t>(std::min(size, block)));
                        dev_.bind_transfer_buffer(GL_COPY_READ_BUFFER, s->gl);
                        dev_.bind_transfer_buffer(GL_COPY_WRITE_BUFFER, d->gl);
                        for (uint64_t pos = 0; pos < size; pos += block) {
                            const auto count = static_cast<int>(std::min(block, size - pos));
                            conduit_webgl_read_buffer(static_cast<int>(a.src_offset + pos), count, temp.data());
                            if (gl_.glGetError() != GL_NO_ERROR) {
                                dev_.report_once("WebGL cross-class buffer readback failed");
                                return;
                            }
                            gl_.glBufferSubData(GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(a.dst_offset + pos), count,
                                                temp.data());
                            if (!d->shadow.empty())
                                std::memcpy(d->shadow.data() + a.dst_offset + pos, temp.data(), count);
                        }
                        return;
                    }
#endif
                    dev_.bind_transfer_buffer(GL_COPY_READ_BUFFER, s->gl);
                    dev_.bind_transfer_buffer(GL_COPY_WRITE_BUFFER, d->gl);
                    gl_.glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER,
                                            static_cast<GLintptr>(a.src_offset), static_cast<GLintptr>(a.dst_offset),
                                            static_cast<GLsizeiptr>(size));
                    return;
                }
                if (!d->gl && !d->shadow.empty() && s->gl) {
#ifdef __EMSCRIPTEN__
                    dev_.bind_transfer_buffer(GL_COPY_READ_BUFFER, s->gl);
                    conduit_webgl_read_buffer(static_cast<int>(a.src_offset), static_cast<int>(size),
                                              d->shadow.data() + a.dst_offset);
                    if (gl_.glGetError() != GL_NO_ERROR)
                        dev_.report_once("WebGL buffer readback failed");
                    return;
#endif
                    // gpu to readback memory
                    if (!dev_.features().map_range || !gl_.glMapBufferRange) {
                        dev_.report_once("copying a GPU buffer into a readback buffer needs buffer mapping");
                        return;
                    }
                    dev_.bind_transfer_buffer(GL_COPY_READ_BUFFER, s->gl);
                    void* mapped = gl_.glMapBufferRange(GL_COPY_READ_BUFFER, static_cast<GLintptr>(a.src_offset),
                                                        static_cast<GLsizeiptr>(size), GL_MAP_READ_BIT);
                    if (mapped) {
                        std::memcpy(d->shadow.data() + a.dst_offset, mapped, size);
                        gl_.glUnmapBuffer(GL_COPY_READ_BUFFER);
                    }
                }
            }

            void fill_buffer(const p_fill& a) {
                buffer* b = dev_.buffer_of(a.dst);
                if (!b)
                    return;
                const auto range = detail::fill_range(b->desc.size, a.offset, a.size);
                if (!range || !has(b->desc.usage, buffer_usage::copy_dst)) {
                    dev_.report_error("FillBuffer: invalid range or usage");
                    return;
                }
                const uint64_t offset = a.offset, size = *range;
                if (!size)
                    return;
                static thread_local detail::fill_pattern_cache<> cache;
                const auto pattern = cache.acquire(static_cast<size_t>(size / 4), a.value);
                const auto words = pattern.words;
                if (b->gl) {
                    dev_.bind_transfer_buffer(GL_COPY_WRITE_BUFFER, b->gl);
                    gl_.glBufferSubData(GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(offset),
                                        static_cast<GLsizeiptr>(size), words.data());
                }
                if (!b->shadow.empty())
                    std::memcpy(b->shadow.data() + offset, words.data(), size);
            }

            void resolve_queries(const p_queries& a) {
                buffer* b = dev_.buffer_of(a.dst);
                if (!b)
                    return;
                const uint64_t size =
                    std::min<uint64_t>(static_cast<uint64_t>(a.count) * 8, b->size - std::min(a.offset, b->size));
                if (!size)
                    return;
                static thread_local detail::reusable_scratch<uint8_t> zero_scratch;
                auto zeros = zero_scratch.acquire(static_cast<size_t>(size));
                std::memset(zeros.data(), 0, zeros.size());
                if (b->gl) {
                    dev_.bind_transfer_buffer(GL_COPY_WRITE_BUFFER, b->gl);
                    gl_.glBufferSubData(GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(a.offset),
                                        static_cast<GLsizeiptr>(size), zeros.data());
                }
                if (!b->shadow.empty())
                    std::memset(b->shadow.data() + a.offset, 0, size);
            }

            // ------------------------------------------------ textures

            void set_unpack_row(int pixels) {
                if (cache_.unpack_row == pixels)
                    return;
                cache_.unpack_row = pixels;
                gl_.glPixelStorei(GL_UNPACK_ROW_LENGTH, pixels);
            }

            void set_pack_row(int pixels) {
                if (cache_.pack_row == pixels)
                    return;
                cache_.pack_row = pixels;
                gl_.glPixelStorei(GL_PACK_ROW_LENGTH, pixels);
            }

            void buffer_to_texture(const p_buffer_texture& a, std::span<const buffer_texture_copy> regions) {
                texture* t = dev_.texture_of(a.texture);
                buffer* b = dev_.buffer_of(a.buffer);
                if (!t || !b || t->renderbuffer)
                    return;
                const format_gl& fg = t->fmt;
                const format_info& info = get_format_info(t->desc.format);
                dev_.use_texture(dev_.scratch_unit(), t->target, t->gl);
                for (const buffer_texture_copy& r : regions) {
                    const uint32_t w = r.width ? r.width : mip_extent(t->desc.width, r.mip) - r.x;
                    const uint32_t h = r.height ? r.height : mip_extent(t->desc.height, r.mip) - r.y;
                    const uint32_t depth = std::max(r.depth, 1u);
                    const uint32_t tight = row_bytes(t->desc.format, w);
                    const uint32_t pitch = r.buffer_row_pitch ? r.buffer_row_pitch : tight;
                    const uint32_t rows = row_blocks(t->desc.format, h);
                    const uint64_t needed = static_cast<uint64_t>(pitch) * rows * depth;
                    const uint8_t* source = nullptr;
                    static thread_local detail::reusable_scratch<uint8_t> repack_scratch;
                    detail::reusable_scratch<uint8_t>::lease repacked;
                    bool from_buffer_object = false;
                    if (!b->shadow.empty() && b->desc.memory != memory_class::readback) {
                        if (r.buffer_offset + needed > b->shadow.size() + (pitch - tight)) {
                            dev_.report_error("copy_buffer_to_texture reads past the end of the buffer");
                            continue;
                        }
                        source = b->shadow.data() + r.buffer_offset;
                    } else if (b->gl) {
                        from_buffer_object = true;
                    } else {
                        continue;
                    }

                    // tight rows, byte order fixed up, whenever the data cannot go straight from where it is
                    const bool pitch_ok = fg.compressed ? pitch == tight : (pitch % info.bytes_per_block == 0);
                    if (source && (!pitch_ok || fg.swap_rb)) {
                        repacked = repack_scratch.acquire(static_cast<size_t>(tight) * rows * depth);
                        for (uint32_t z = 0; z < depth; z++)
                            for (uint32_t y = 0; y < rows; y++) {
                                const uint8_t* from = source + (static_cast<size_t>(z) * rows + y) * pitch;
                                uint8_t* to = repacked.data() + (static_cast<size_t>(z) * rows + y) * tight;
                                std::memcpy(to, from, tight);
                                if (fg.swap_rb)
                                    for (uint32_t x = 0; x + 3 < tight; x += 4)
                                        std::swap(to[x], to[x + 2]);
                            }
                        source = repacked.data();
                        set_unpack_row(0);
                    } else if (!fg.compressed) {
                        set_unpack_row(pitch == tight ? 0 : static_cast<int>(pitch / info.bytes_per_block));
                    } else {
                        set_unpack_row(0);
                    }

                    const void* data = source;
                    if (from_buffer_object) {
                        gl_.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b->gl);
                        data = gl_offset(r.buffer_offset);
                    }
                    upload(*t, r, w, h, depth, data, static_cast<GLsizei>(static_cast<size_t>(tight) * rows));
                    if (from_buffer_object)
                        gl_.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
                }
                set_unpack_row(0);
            }

            void upload(const texture& t, const buffer_texture_copy& r, uint32_t w, uint32_t h, uint32_t depth,
                        const void* data, GLsizei slice_bytes) {
                const format_gl& fg = t.fmt;
                const GLint mip = static_cast<GLint>(r.mip);
                switch (t.target) {
                case GL_TEXTURE_2D:
                case GL_TEXTURE_CUBE_MAP: {
                    const GLenum target =
                        t.target == GL_TEXTURE_CUBE_MAP ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + r.layer : GL_TEXTURE_2D;
                    if (fg.compressed)
                        gl_.glCompressedTexSubImage2D(target, mip, static_cast<GLint>(r.x), static_cast<GLint>(r.y),
                                                      static_cast<GLsizei>(w), static_cast<GLsizei>(h), fg.internal,
                                                      slice_bytes, data);
                    else
                        gl_.glTexSubImage2D(target, mip, static_cast<GLint>(r.x), static_cast<GLint>(r.y),
                                            static_cast<GLsizei>(w), static_cast<GLsizei>(h), fg.format, fg.type, data);
                    break;
                }
                default: {
                    const GLint z = t.target == GL_TEXTURE_3D ? static_cast<GLint>(r.z) : static_cast<GLint>(r.layer);
                    if (fg.compressed)
                        gl_.glCompressedTexSubImage3D(t.target, mip, static_cast<GLint>(r.x), static_cast<GLint>(r.y),
                                                      z, static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                                                      static_cast<GLsizei>(depth), fg.internal,
                                                      slice_bytes * static_cast<GLsizei>(depth), data);
                    else
                        gl_.glTexSubImage3D(t.target, mip, static_cast<GLint>(r.x), static_cast<GLint>(r.y), z,
                                            static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                                            static_cast<GLsizei>(depth), fg.format, fg.type, data);
                    break;
                }
                }
            }

            // attaches one subresource of a texture to a scratch framebuffer for reading or writing
            void attach_scratch(bool read, const texture& t, uint32_t mip, uint32_t layer) {
                const GLenum target = read ? GL_READ_FRAMEBUFFER : GL_DRAW_FRAMEBUFFER;
                dev_.bind_framebuffer(target, dev_.scratch_framebuffer(read));
                const bool depth = is_depth_format(t.desc.format);
                const GLenum point =
                    depth ? (has_stencil(t.desc.format) ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT)
                          : GL_COLOR_ATTACHMENT0;
                // clear the attachment points that could be left from an earlier use
                // DEPTH_STENCIL_ATTACHMENT aliases depth and stencil on WebGL. Detach
                // both individually so a previous depth-only copy cannot leave stale state.
                for (const GLenum other : {GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT, GL_STENCIL_ATTACHMENT})
                    gl_.glFramebufferTexture2D(target, other, GL_TEXTURE_2D, 0, 0);
                if (t.renderbuffer)
                    gl_.glFramebufferRenderbuffer(target, point, GL_RENDERBUFFER, t.gl);
                else if (t.target == GL_TEXTURE_2D)
                    gl_.glFramebufferTexture2D(target, point, GL_TEXTURE_2D, t.gl, static_cast<GLint>(mip));
                else if (t.target == GL_TEXTURE_CUBE_MAP)
                    gl_.glFramebufferTexture2D(target, point, GL_TEXTURE_CUBE_MAP_POSITIVE_X + layer, t.gl,
                                               static_cast<GLint>(mip));
                else
                    gl_.glFramebufferTextureLayer(target, point, t.gl, static_cast<GLint>(mip),
                                                  static_cast<GLint>(layer));
                const GLenum buffer = depth ? GL_NONE : GL_COLOR_ATTACHMENT0;
                // A depth-only FBO must not select an absent color attachment. Read
                // and draw selections are framebuffer state, not binding-point state.
                if (read) {
                    gl_.glReadBuffer(buffer);
                    const GLuint saved = cache_.draw_framebuffer;
                    dev_.bind_framebuffer(GL_DRAW_FRAMEBUFFER, dev_.scratch_framebuffer(true));
                    gl_.glDrawBuffers(1, &buffer);
                    if (saved != ~0u)
                        dev_.bind_framebuffer(GL_DRAW_FRAMEBUFFER, saved);
                } else {
                    gl_.glDrawBuffers(1, &buffer);
                    const GLuint saved = cache_.read_framebuffer;
                    dev_.bind_framebuffer(GL_READ_FRAMEBUFFER, dev_.scratch_framebuffer(false));
                    gl_.glReadBuffer(buffer);
                    if (saved != ~0u)
                        dev_.bind_framebuffer(GL_READ_FRAMEBUFFER, saved);
                }
            }

            void detach_scratch() {
                for (const bool read : {true, false}) {
                    const GLenum target = read ? GL_READ_FRAMEBUFFER : GL_DRAW_FRAMEBUFFER;
                    dev_.bind_framebuffer(target, dev_.scratch_framebuffer(read));
                    for (const GLenum point : {GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT, GL_STENCIL_ATTACHMENT})
                        gl_.glFramebufferTexture2D(target, point, GL_TEXTURE_2D, 0, 0);
                }
            }

            void copy_texture(const p_copy_texture& a, std::span<const texture_copy> regions) {
                texture* d = dev_.texture_of(a.dst);
                texture* s = dev_.texture_of(a.src);
                if (!d || !s)
                    return;
                if (d->fmt.compressed || s->fmt.compressed) {
                    dev_.report_once("copy_texture between compressed textures is not available in OpenGL ES");
                    return;
                }
                const bool depth = is_depth_format(s->desc.format);
                for (const texture_copy& r : regions) {
                    const uint32_t w = r.width ? r.width : mip_extent(s->desc.width, r.src_mip) - r.src_x;
                    const uint32_t h = r.height ? r.height : mip_extent(s->desc.height, r.src_mip) - r.src_y;
                    if (dev_.features().copy_image && !s->renderbuffer && !d->renderbuffer) {
                        const auto z_of = [](const texture& t, uint32_t layer) {
                            return t.target == GL_TEXTURE_2D ? 0 : static_cast<GLint>(layer);
                        };
                        gl_.glCopyImageSubData(
                            s->gl, s->target, static_cast<GLint>(r.src_mip), static_cast<GLint>(r.src_x),
                            static_cast<GLint>(r.src_y), z_of(*s, r.src_layer), d->gl, d->target,
                            static_cast<GLint>(r.dst_mip), static_cast<GLint>(r.dst_x), static_cast<GLint>(r.dst_y),
                            z_of(*d, r.dst_layer), static_cast<GLsizei>(w), static_cast<GLsizei>(h), 1);
                        continue;
                    }
                    attach_scratch(true, *s, r.src_mip, r.src_layer);
                    attach_scratch(false, *d, r.dst_mip, r.dst_layer);
                    dev_.use_scissor_test(false);
                    gl_.glBlitFramebuffer(
                        static_cast<GLint>(r.src_x), static_cast<GLint>(r.src_y), static_cast<GLint>(r.src_x + w),
                        static_cast<GLint>(r.src_y + h), static_cast<GLint>(r.dst_x), static_cast<GLint>(r.dst_y),
                        static_cast<GLint>(r.dst_x + w), static_cast<GLint>(r.dst_y + h),
                        depth ? (GL_DEPTH_BUFFER_BIT | (has_stencil(s->desc.format) ? GL_STENCIL_BUFFER_BIT : 0))
                              : GL_COLOR_BUFFER_BIT,
                        GL_NEAREST);
                }
                detach_scratch();
            }

            void generate_mips(texture_handle h) {
                texture* t = dev_.texture_of(h);
                if (!t || t->renderbuffer || in_pass_) {
                    dev_.report_once("generate_mips requires a sampled color texture outside rendering");
                    return;
                }
                dev_.use_texture(dev_.scratch_unit(), t->target, t->gl);
                // Sampled views may temporarily narrow the texture's level range.
                // Generate the full chain, then restore exactly that range.
                if (t->base_level != 0)
                    gl_.glTexParameteri(t->target, GL_TEXTURE_BASE_LEVEL, 0);
                if (t->max_level != t->levels - 1)
                    gl_.glTexParameteri(t->target, GL_TEXTURE_MAX_LEVEL, t->levels - 1);
                gl_.glGenerateMipmap(t->target);
                if (t->base_level != 0)
                    gl_.glTexParameteri(t->target, GL_TEXTURE_BASE_LEVEL, t->base_level);
                if (t->max_level != t->levels - 1)
                    gl_.glTexParameteri(t->target, GL_TEXTURE_MAX_LEVEL, t->max_level);
            }

            void resolve(texture_handle dst, texture_handle src) {
                texture* d = dev_.texture_of(dst);
                texture* s = dev_.texture_of(src);
                if (!d || !s)
                    return;
                resolve_into(*d, *s, 0, 0);
            }

            void resolve_into(const texture& d, const texture& s, uint32_t dst_mip, uint32_t dst_layer) {
                const bool depth = is_depth_format(s.desc.format);
                attach_scratch(true, s, 0, 0);
                attach_scratch(false, d, dst_mip, dst_layer);
                dev_.use_scissor_test(false);
                const GLint w = static_cast<GLint>(s.desc.width), h = static_cast<GLint>(s.desc.height);
                gl_.glBlitFramebuffer(
                    0, 0, w, h, 0, 0, w, h,
                    depth ? (GL_DEPTH_BUFFER_BIT | (has_stencil(s.desc.format) ? GL_STENCIL_BUFFER_BIT : 0))
                          : GL_COLOR_BUFFER_BIT,
                    GL_NEAREST);
                detach_scratch();
            }

            void texture_to_buffer(const p_buffer_texture& a, std::span<const buffer_texture_copy> regions) {
                texture* t = dev_.texture_of(a.texture);
                buffer* b = dev_.buffer_of(a.buffer);
                if (!t || !b || b->shadow.empty())
                    return;
                if (t->renderbuffer || t->fmt.compressed || is_depth_format(t->desc.format)) {
                    dev_.report_once(
                        "reading back multisampled, compressed or depth textures is not available in OpenGL ES");
                    return;
                }
                const format_info& info = get_format_info(t->desc.format);
                const uint32_t channels = std::max<uint32_t>(info.channels, 1);
                enum class family { bytes, floats, ints, none } fam = family::none;
                switch (t->desc.format) {
                case format::r8_unorm:
                case format::rg8_unorm:
                case format::rgba8_unorm:
                case format::rgba8_srgb:
                case format::bgra8_unorm:
                case format::bgra8_srgb:
                    fam = family::bytes;
                    break;
                case format::r16_float:
                case format::rg16_float:
                case format::rgba16_float:
                case format::r32_float:
                case format::rg32_float:
                case format::rgba32_float:
                    fam = family::floats;
                    break;
                case format::r8_uint:
                case format::r16_uint:
                case format::r32_uint:
                case format::rg32_uint:
                case format::rgba32_uint:
                    fam = family::ints;
                    break;
                default:
                    break;
                }
                if (fam == family::none) {
                    dev_.report_once("this texture format cannot be read back in OpenGL ES");
                    return;
                }
                const uint32_t component_bytes = info.bytes_per_block / channels;
                for (const buffer_texture_copy& r : regions) {
                    const uint32_t w = r.width ? r.width : mip_extent(t->desc.width, r.mip) - r.x;
                    const uint32_t h = r.height ? r.height : mip_extent(t->desc.height, r.mip) - r.y;
                    const uint32_t pitch = r.buffer_row_pitch ? r.buffer_row_pitch : w * info.bytes_per_block;
                    attach_scratch(true, *t, r.mip, r.layer);
                    set_pack_row(0);
                    static thread_local detail::reusable_scratch<uint32_t> read_scratch;
                    auto wide = read_scratch.acquire(static_cast<size_t>(w) * h * 4);
                    std::fill_n(wide.data(), wide.size(), 0u);
                    if (fam == family::bytes)
                        gl_.glReadPixels(static_cast<GLint>(r.x), static_cast<GLint>(r.y), static_cast<GLsizei>(w),
                                         static_cast<GLsizei>(h), GL_RGBA, GL_UNSIGNED_BYTE, wide.data());
                    else if (fam == family::floats)
                        gl_.glReadPixels(static_cast<GLint>(r.x), static_cast<GLint>(r.y), static_cast<GLsizei>(w),
                                         static_cast<GLsizei>(h), GL_RGBA, GL_FLOAT, wide.data());
                    else
                        gl_.glReadPixels(static_cast<GLint>(r.x), static_cast<GLint>(r.y), static_cast<GLsizei>(w),
                                         static_cast<GLsizei>(h), GL_RGBA_INTEGER, GL_UNSIGNED_INT, wide.data());
                    for (uint32_t y = 0; y < h; y++) {
                        const uint64_t at = r.buffer_offset + static_cast<uint64_t>(y) * pitch;
                        if (at + static_cast<uint64_t>(w) * info.bytes_per_block > b->shadow.size())
                            break;
                        uint8_t* row = b->shadow.data() + at;
                        for (uint32_t x = 0; x < w; x++) {
                            uint8_t* px = row + static_cast<size_t>(x) * info.bytes_per_block;
                            if (fam == family::bytes) {
                                const uint8_t* src = reinterpret_cast<const uint8_t*>(wide.data()) +
                                                     (static_cast<size_t>(y) * w + x) * 4;
                                uint8_t rgba[4] = {src[0], src[1], src[2], src[3]};
                                if (t->fmt.swap_rb)
                                    std::swap(rgba[0], rgba[2]);
                                std::memcpy(px, rgba, channels);
                                continue;
                            }
                            const uint32_t* src = wide.data() + (static_cast<size_t>(y) * w + x) * 4;
                            for (uint32_t c = 0; c < channels; c++) {
                                if (fam == family::floats) {
                                    float f;
                                    std::memcpy(&f, &src[c], 4);
                                    if (component_bytes == 2) {
                                        const uint16_t half = float_to_half(f);
                                        std::memcpy(px + c * 2, &half, 2);
                                    } else {
                                        std::memcpy(px + c * 4, &f, 4);
                                    }
                                } else if (component_bytes == 1) {
                                    px[c] = static_cast<uint8_t>(src[c]);
                                } else if (component_bytes == 2) {
                                    const uint16_t v = static_cast<uint16_t>(src[c]);
                                    std::memcpy(px + c * 2, &v, 2);
                                } else {
                                    std::memcpy(px + c * 4, &src[c], 4);
                                }
                            }
                        }
                    }
                }
                detach_scratch();
            }

            // ------------------------------------------------ render passes

            static uint64_t attachment_key(const texture& t, uint32_t mip, uint32_t layer) {
                return static_cast<uint64_t>(t.gl) | (t.renderbuffer ? 1ull << 32 : 0) |
                       (static_cast<uint64_t>(mip & 0xFF) << 33) | (static_cast<uint64_t>(layer & 0xFFFF) << 41) |
                       (1ull << 57);
            }

            void begin_pass(const rendering_desc& desc) {
                if (in_pass_)
                    end_pass();
                desc_ = desc;
                in_pass_ = true;
                std::array<uint64_t, max_color_targets + 1> key{};
                pass_width_ = pass_height_ = 0;
                const uint32_t count = std::min(desc.color_count, max_color_targets);
                desc_.color_count = count;
                for (uint32_t i = 0; i < count; i++) {
                    const texture* t = dev_.texture_of(desc.colors[i].texture);
                    if (!t) {
                        dev_.report_error("begin_rendering: a color attachment is gone");
                        in_pass_ = false;
                        return;
                    }
                    key[i] = attachment_key(*t, desc.colors[i].mip, desc.colors[i].layer);
                    if (!pass_width_) {
                        pass_width_ = mip_extent(t->desc.width, desc.colors[i].mip);
                        pass_height_ = mip_extent(t->desc.height, desc.colors[i].mip);
                    }
                }
                if (const texture* d = dev_.texture_of(desc.depth.texture)) {
                    key[max_color_targets] = attachment_key(*d, desc.depth.mip, desc.depth.layer);
                    if (!pass_width_) {
                        pass_width_ = mip_extent(d->desc.width, desc.depth.mip);
                        pass_height_ = mip_extent(d->desc.height, desc.depth.mip);
                    }
                }
                if (!pass_width_) {
                    dev_.report_error("begin_rendering without attachments");
                    in_pass_ = false;
                    return;
                }
                pass_key_ = key;
                const framebuffer* fb = dev_.framebuffer_for(key, desc_, false);
                pass_fbo_ = fb->id;
                dev_.bind_framebuffer(GL_FRAMEBUFFER, pass_fbo_);
                cache_.read_only_depth = desc.depth.read_only;
                read_only_depth_ = desc.depth.read_only;
                pipeline_dirty_ = true;

                clear_and_discard_at_start();

                viewport_ = {0, 0, static_cast<float>(pass_width_), static_cast<float>(pass_height_), 0.0f, 1.0f};
                scissor_ = {0, 0, pass_width_, pass_height_};
                apply_viewport();
                apply_scissor();
            }

            void clear_and_discard_at_start() {
                bool clearing = false;
                GLenum discard[max_color_targets + 1];
                GLsizei discards = 0;
                for (uint32_t i = 0; i < desc_.color_count; i++) {
                    clearing = clearing || desc_.colors[i].load == load_op::clear;
                    if (desc_.colors[i].load == load_op::dont_care)
                        discard[discards++] = GL_COLOR_ATTACHMENT0 + i;
                }
                const texture* depth = dev_.texture_of(desc_.depth.texture);
                const bool depth_clear = depth && desc_.depth.load == load_op::clear;
                clearing = clearing || depth_clear;
                if (depth && desc_.depth.load == load_op::dont_care)
                    discard[discards++] =
                        has_stencil(depth->desc.format) ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
                if (discards)
                    gl_.glInvalidateFramebuffer(GL_FRAMEBUFFER, discards, discard);
                if (!clearing)
                    return;

                // clears honour the scissor test and the write masks: open both up, and note it so the next draw only
                // sets the masks back
                dev_.use_scissor_test(false);
                pipeline_state& c = cache_.state;
                const bool known = cache_.state_valid;
                bool colors_open = known && c.blend_count && c.blend[0].mask == 15;
                if (colors_open && dev_.features().indexed_blend) {
                    colors_open = c.blend_count >= desc_.color_count;
                    for (uint32_t i = 0; i < c.blend_count; i++)
                        colors_open = colors_open && c.blend[i].mask == 15;
                }
                if (!colors_open)
                    gl_.glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                if (!known || !c.depth_write)
                    gl_.glDepthMask(GL_TRUE);
                if (!known || c.stencil_write != 0xFF)
                    gl_.glStencilMaskSeparate(GL_FRONT_AND_BACK, 0xFF);
                for (uint32_t i = 0; i < c.blend_count; i++)
                    c.blend[i].mask = 15;
                c.depth_write = true;
                c.stencil_write = 0xFF;
                for (uint32_t i = 0; i < desc_.color_count; i++) {
                    const color_attachment& c = desc_.colors[i];
                    if (c.load != load_op::clear)
                        continue;
                    const texture* t = dev_.texture_of(c.texture);
                    if (t && t->fmt.integer) {
                        const GLuint v[4] = {static_cast<GLuint>(std::max(c.clear[0], 0.0f)),
                                             static_cast<GLuint>(std::max(c.clear[1], 0.0f)),
                                             static_cast<GLuint>(std::max(c.clear[2], 0.0f)),
                                             static_cast<GLuint>(std::max(c.clear[3], 0.0f))};
                        gl_.glClearBufferuiv(GL_COLOR, static_cast<GLint>(i), v);
                    } else {
                        gl_.glClearBufferfv(GL_COLOR, static_cast<GLint>(i), c.clear.data());
                    }
                }
                if (depth_clear) {
                    if (has_stencil(depth->desc.format))
                        gl_.glClearBufferfi(GL_DEPTH_STENCIL, 0, desc_.depth.clear_depth, desc_.depth.clear_stencil);
                    else
                        gl_.glClearBufferfv(GL_DEPTH, 0, &desc_.depth.clear_depth);
                }
            }

            void rebind_pass() {
                const framebuffer* fb = dev_.framebuffer_for(pass_key_, desc_, false);
                pass_fbo_ = fb->id;
                dev_.bind_framebuffer(GL_FRAMEBUFFER, pass_fbo_);
                apply_viewport();
                apply_scissor();
            }

            void end_pass() {
                if (!in_pass_)
                    return;
                in_pass_ = false;
                GLenum discard[max_color_targets + 1];
                GLsizei discards = 0;
                for (uint32_t i = 0; i < desc_.color_count; i++) {
                    const color_attachment& c = desc_.colors[i];
                    if (const texture* resolve_to = dev_.texture_of(c.resolve)) {
                        if (const texture* from = dev_.texture_of(c.texture)) {
                            dev_.bind_framebuffer(GL_READ_FRAMEBUFFER, pass_fbo_);
                            gl_.glReadBuffer(GL_COLOR_ATTACHMENT0 + i);
                            attach_scratch_draw_only(*resolve_to);
                            dev_.use_scissor_test(false);
                            const GLint w = static_cast<GLint>(from->desc.width),
                                        h = static_cast<GLint>(from->desc.height);
                            gl_.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                            gl_.glReadBuffer(GL_COLOR_ATTACHMENT0);
                        }
                    }
                    if (c.store == store_op::dont_care)
                        discard[discards++] = GL_COLOR_ATTACHMENT0 + i;
                }
                if (const texture* depth = dev_.texture_of(desc_.depth.texture))
                    if (desc_.depth.store == store_op::dont_care)
                        discard[discards++] =
                            has_stencil(depth->desc.format) ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
                if (discards) {
                    dev_.bind_framebuffer(GL_FRAMEBUFFER, pass_fbo_);
                    gl_.glInvalidateFramebuffer(GL_FRAMEBUFFER, discards, discard);
                }
                cache_.read_only_depth = false;
                read_only_depth_ = false;
            }

            void attach_scratch_draw_only(const texture& t) {
                dev_.bind_framebuffer(GL_DRAW_FRAMEBUFFER, dev_.scratch_framebuffer(false));
                if (t.renderbuffer)
                    gl_.glFramebufferRenderbuffer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, t.gl);
                else if (t.target == GL_TEXTURE_2D)
                    gl_.glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.gl, 0);
                else
                    gl_.glFramebufferTextureLayer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t.gl, 0, 0);
                const GLenum buffer = GL_COLOR_ATTACHMENT0;
                gl_.glDrawBuffers(1, &buffer);
            }

            void set_viewport(const viewport& v) {
                viewport_ = v;
                if (in_pass_)
                    apply_viewport();
            }

            void apply_viewport() {
                // the pass renders upside down, so window rows are image rows and the viewport maps straight across
                const float h = std::fabs(viewport_.height);
                const float y = viewport_.height < 0 ? viewport_.y + viewport_.height : viewport_.y;
                const std::array<GLint, 4> r = {static_cast<GLint>(viewport_.x), static_cast<GLint>(y),
                                                static_cast<GLsizei>(viewport_.width), static_cast<GLsizei>(h)};
                if (!cache_.viewport_valid || cache_.viewport_rect != r) {
                    cache_.viewport_rect = r;
                    cache_.viewport_valid = true;
                    gl_.glViewport(r[0], r[1], r[2], r[3]);
                }
                if (cache_.depth_near != viewport_.min_depth || cache_.depth_far != viewport_.max_depth) {
                    cache_.depth_near = viewport_.min_depth;
                    cache_.depth_far = viewport_.max_depth;
                    gl_.glDepthRangef(viewport_.min_depth, viewport_.max_depth);
                }
            }

            void set_scissor(const rect& r) {
                scissor_ = r;
                if (in_pass_)
                    apply_scissor();
            }

            void apply_scissor() {
                dev_.use_scissor_test(true);
                const std::array<GLint, 4> r = {scissor_.x, scissor_.y, static_cast<GLsizei>(scissor_.width),
                                                static_cast<GLsizei>(scissor_.height)};
                if (!cache_.scissor_valid || cache_.scissor_rect != r) {
                    cache_.scissor_rect = r;
                    cache_.scissor_valid = true;
                    gl_.glScissor(r[0], r[1], r[2], r[3]);
                }
            }

            // ------------------------------------------------ pipeline state

            void set_pipeline(pipeline_handle handle) {
                if (pipeline_ && pipeline_handle_ == handle)
                    return;
                const pipeline* p = dev_.pipeline_of(handle);
                if (!p) {
                    dev_.report_error("set_pipeline: the pipeline is gone");
                    pipeline_ = nullptr;
                    layout_ = nullptr;
                    return;
                }
                if (p == pipeline_)
                    return;
                const pipeline* previous = pipeline_;
                pipeline_ = p;
                pipeline_handle_ = handle;
                pipeline_dirty_ = true;
                if (!previous || previous->program != p->program)
                    samplers_dirty_ = true;
                if (!previous || !(previous->layout == p->layout)) {
                    layout_ = dev_.pipeline_layout_of(p->layout);
                    sets_dirty_ = full_sets_dirty_ = 0xF;
                    push_dirty_ = true;
                }
            }

            void apply_state(const pipeline_state& n) {
                gl_cache& c = cache_;
                pipeline_state e = n;
                if (read_only_depth_) {
                    e.depth_write = false;
                    e.stencil_write = 0;
                }
                const bool all = !c.state_valid;
                const pipeline_state& o = c.state;
                if (all || o.cull_face != e.cull_face) {
                    if (!e.cull_face) {
                        gl_.glDisable(GL_CULL_FACE);
                    } else {
                        if (all || !o.cull_face)
                            gl_.glEnable(GL_CULL_FACE);
                        if (c.cull_face != e.cull_face) {
                            gl_.glCullFace(e.cull_face);
                            c.cull_face = e.cull_face;
                        }
                    }
                }
                if (all || o.front_face != e.front_face)
                    gl_.glFrontFace(e.front_face);
                if (all || o.offset != e.offset) {
                    if (e.offset)
                        gl_.glEnable(GL_POLYGON_OFFSET_FILL);
                    else
                        gl_.glDisable(GL_POLYGON_OFFSET_FILL);
                }
                if (e.offset && (all || o.offset_slope != e.offset_slope || o.offset_units != e.offset_units))
                    gl_.glPolygonOffset(e.offset_slope, e.offset_units);
                if (all || o.depth_test != e.depth_test) {
                    if (e.depth_test)
                        gl_.glEnable(GL_DEPTH_TEST);
                    else
                        gl_.glDisable(GL_DEPTH_TEST);
                }
                if (all || o.depth_func != e.depth_func)
                    gl_.glDepthFunc(e.depth_func);
                if (all || o.depth_write != e.depth_write)
                    gl_.glDepthMask(e.depth_write ? GL_TRUE : GL_FALSE);
                if (all || o.stencil_test != e.stencil_test) {
                    if (e.stencil_test)
                        gl_.glEnable(GL_STENCIL_TEST);
                    else
                        gl_.glDisable(GL_STENCIL_TEST);
                }
                if (all || !(o.front == e.front) || !(o.back == e.back) || o.stencil_read != e.stencil_read)
                    stencil_dirty_ = true;
                if (all || !(o.front == e.front)) {
                    gl_.glStencilOpSeparate(GL_FRONT, e.front.fail, e.front.depth_fail, e.front.pass);
                }
                if (all || !(o.back == e.back)) {
                    gl_.glStencilOpSeparate(GL_BACK, e.back.fail, e.back.depth_fail, e.back.pass);
                }
                if (all || o.stencil_write != e.stencil_write)
                    gl_.glStencilMaskSeparate(GL_FRONT_AND_BACK, e.stencil_write);
                if (all || o.alpha_to_coverage != e.alpha_to_coverage) {
                    if (e.alpha_to_coverage)
                        gl_.glEnable(GL_SAMPLE_ALPHA_TO_COVERAGE);
                    else
                        gl_.glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
                }
                apply_blend(all, o, e);
                c.state = e;
                c.state_valid = true;
            }

            void apply_blend(bool all, const pipeline_state& o, const pipeline_state& e) {
                if (!e.blend_count)
                    return;
                if (dev_.features().indexed_blend) {
                    for (uint32_t i = 0; i < e.blend_count; i++) {
                        const blend_gl& n = e.blend[i];
                        const bool known = !all && i < o.blend_count;
                        if (known && o.blend[i] == n)
                            continue;
                        const blend_gl& b = o.blend[i];
                        if (!known || b.enable != n.enable) {
                            if (n.enable)
                                gl_.glEnablei(GL_BLEND, i);
                            else
                                gl_.glDisablei(GL_BLEND, i);
                        }
                        if (!known || b.src_rgb != n.src_rgb || b.dst_rgb != n.dst_rgb || b.src_alpha != n.src_alpha ||
                            b.dst_alpha != n.dst_alpha)
                            gl_.glBlendFuncSeparatei(i, n.src_rgb, n.dst_rgb, n.src_alpha, n.dst_alpha);
                        if (!known || b.op_rgb != n.op_rgb || b.op_alpha != n.op_alpha)
                            gl_.glBlendEquationSeparatei(i, n.op_rgb, n.op_alpha);
                        if (!known || b.mask != n.mask)
                            gl_.glColorMaski(i, n.mask & 1, (n.mask >> 1) & 1, (n.mask >> 2) & 1, (n.mask >> 3) & 1);
                    }
                    return;
                }
                const blend_gl& n = e.blend[0];
                const bool known = !all && o.blend_count;
                const blend_gl& b = o.blend[0];
                if (known && b == n)
                    return;
                if (!known || b.enable != n.enable) {
                    if (n.enable)
                        gl_.glEnable(GL_BLEND);
                    else
                        gl_.glDisable(GL_BLEND);
                }
                if (!known || b.src_rgb != n.src_rgb || b.dst_rgb != n.dst_rgb || b.src_alpha != n.src_alpha ||
                    b.dst_alpha != n.dst_alpha)
                    gl_.glBlendFuncSeparate(n.src_rgb, n.dst_rgb, n.src_alpha, n.dst_alpha);
                if (!known || b.op_rgb != n.op_rgb || b.op_alpha != n.op_alpha)
                    gl_.glBlendEquationSeparate(n.op_rgb, n.op_alpha);
                if (!known || b.mask != n.mask)
                    gl_.glColorMask(n.mask & 1, (n.mask >> 1) & 1, (n.mask >> 2) & 1, (n.mask >> 3) & 1);
            }

            // ------------------------------------------------ descriptors

            void set_group(const p_group& a, const uint8_t* offsets) {
                if (a.set >= max_bind_groups)
                    return;
                bound& b = sets_[a.set];
                const auto update =
                    detail::update_group_offsets(b.group != a.group, b.offsets, b.offset_count, offsets, a.count);
                if (update == detail::group_update::none)
                    return;
                if (update == detail::group_update::full) {
                    samplers_dirty_ = true;
                    b.resolved = dev_.group_of(a.group);
                    b.group = a.group;
                    full_sets_dirty_ |= 1u << a.set;
                }
                sets_dirty_ |= 1u << a.set;
            }

            void bind_buffers(uint32_t set, const pipeline_layout& layout, bool full) {
                const bound& b = sets_[set];
                const bind_group* g = b.resolved;
                if (!g)
                    return;
                const std::vector<layout_slot>& slots = layout.sets[set];
                const auto& bindings = full ? layout.resource_bindings[set] : layout.dynamic_bindings[set];
                for (uint32_t binding : bindings) {
                    const layout_slot& slot = slots[binding];
                    const bind_group_entry* e = g->find(binding);
                    if (!e)
                        continue;
                    switch (slot.type) {
                    case binding_type::uniform_buffer:
                    case binding_type::uniform_buffer_dynamic: {
                        buffer* buf = dev_.buffer_of(e->buffer.buffer);
                        if (!buf || !buf->size)
                            continue;
                        uint64_t offset = e->buffer.offset;
                        if (slot.dynamic_index != ~0u && slot.dynamic_index < b.offset_count)
                            offset += b.offsets[slot.dynamic_index];
                        offset = std::min(offset, buf->size - 16);
                        uint64_t size = e->buffer.size ? e->buffer.size : buf->size - offset;
                        size = std::min(size, buf->size - offset);
                        bind_uniform(slot.index, *buf, offset, size);
                        break;
                    }
                    case binding_type::storage_buffer:
                    case binding_type::storage_buffer_rw: {
                        buffer* buf = dev_.buffer_of(e->buffer.buffer);
                        if (!buf || !buf->gl)
                            continue;
                        const uint64_t offset = std::min(e->buffer.offset, buf->size);
                        const uint64_t size =
                            e->buffer.size ? std::min(e->buffer.size, buf->size - offset) : buf->size - offset;
                        // Avoid redundant GLES calls on consecutive draws using the same SSBO range.
                        // A context resync or buffer deletion invalidates this state cache.
                        const GLintptr at = static_cast<GLintptr>(offset);
                        const GLsizeiptr bytes = static_cast<GLsizeiptr>(size);
                        if (slot.index < cache_.storage_ranges.size()) {
                            range_binding& bound = cache_.storage_ranges[slot.index];
                            if (bound.buffer == buf->gl && bound.offset == at && bound.size == bytes)
                                break;
                            bound = {buf->gl, at, bytes};
                        }
                        gl_.glBindBufferRange(GL_SHADER_STORAGE_BUFFER, slot.index, buf->gl, at, bytes);
                        break;
                    }
                    case binding_type::storage_texture_rw: {
                        texture* t = dev_.texture_of(e->texture.texture);
                        if (!t || t->renderbuffer || !gl_.glBindImageTexture)
                            continue;
                        const bool layered = t->target != GL_TEXTURE_2D;
                        gl_.glBindImageTexture(slot.index, t->gl, static_cast<GLint>(e->texture.range.base_mip),
                                               layered, static_cast<GLint>(e->texture.range.base_layer), GL_READ_WRITE,
                                               t->fmt.internal);
                        break;
                    }
                    default:
                        break;
                    }
                }
            }

            void bind_uniform(uint32_t index, buffer& buf, uint64_t offset, uint64_t size) {
                size = std::max<uint64_t>(size, 16);
                const uint64_t alignment = std::max<uint32_t>(dev_.caps().limits.uniform_buffer_alignment, 1);
                const bool upload_class = !buf.shadow.empty() && buf.desc.memory != memory_class::readback;
                // a buffer the application flushes is brought across by its flushes
                const bool from_shadow = upload_class && !buf.flushed;
                GLuint source = buf.gl;
                GLintptr at = static_cast<GLintptr>(offset);
                if (offset % alignment != 0) {
                    // an offset GL cannot bind at: bind a copy
                    const auto range = dev_.push_alloc(align_up(size, 16));
                    const uint64_t slot = range.offset;
                    dev_.bind_transfer_buffer(GL_COPY_WRITE_BUFFER, range.buffer);
                    if (from_shadow) {
                        gl_.glBufferSubData(GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(slot),
                                            static_cast<GLsizeiptr>(size), buf.shadow.data() + offset);
                    } else {
                        dev_.bind_transfer_buffer(GL_COPY_READ_BUFFER, buf.gl);
                        gl_.glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER,
                                                static_cast<GLintptr>(offset), static_cast<GLintptr>(slot),
                                                static_cast<GLsizeiptr>(size));
                    }
                    source = range.buffer;
                    at = static_cast<GLintptr>(slot);
                } else if (from_shadow) {
                    // what the application wrote is in the shadow: constant data is small, so it goes up every time
                    dev_.bind_transfer_buffer(GL_COPY_WRITE_BUFFER, buf.gl);
                    gl_.glBufferSubData(GL_COPY_WRITE_BUFFER, at, static_cast<GLsizeiptr>(size),
                                        buf.shadow.data() + offset);
                }
                bind_uniform_range(index, source, at, static_cast<GLsizeiptr>(size));
            }

            void bind_uniform_range(uint32_t index, GLuint buffer, GLintptr at, GLsizeiptr size) {
                if (index < cache_.uniform_ranges.size()) {
                    range_binding& r = cache_.uniform_ranges[index];
                    if (r.buffer == buffer && r.offset == at && r.size == size)
                        return;
                    r = {buffer, at, size};
                }
                gl_.glBindBufferRange(GL_UNIFORM_BUFFER, index, buffer, at, size);
            }

            // the preferred sampler object for a texture: GL leaves filtered reads of depth, integer and wide float
            // textures incomplete, so those get the nearest variant
            GLuint sampler_for(const sampler* s, const texture& t) {
                if (!s)
                    return dev_.default_sampler();
                const format_info& info = get_format_info(t.desc.format);
                const bool wide_float =
                    info.floating && !info.depth && info.bytes_per_block / std::max<uint8_t>(info.channels, 1) == 4;
                const bool unfilterable =
                    t.fmt.integer || (info.depth && !s->desc.compare) || (wide_float && !dev_.features().float_linear);
                return unfilterable ? s->gl_nearest : s->gl;
            }

            void bind_samplers() {
                for (const combined_sampler& c : pipeline_->samplers) {
                    const bind_group* g = sets_[c.set].resolved;
                    const bind_group_entry* te = g ? g->find(c.binding) : nullptr;
                    texture* t = te ? dev_.texture_of(te->texture.texture) : nullptr;
                    if (!t || t->renderbuffer) {
                        dev_.sample_texture(c.unit, c.target, 0);
                        continue;
                    }
                    dev_.sample_texture(c.unit, t->target, t->gl);
                    const subresource_range& range = te->texture.range;
                    const int base = static_cast<int>(std::min<uint32_t>(range.base_mip, t->levels - 1));
                    const int last = range.mip_count
                                         ? std::min(base + static_cast<int>(range.mip_count) - 1, t->levels - 1)
                                         : t->levels - 1;
                    if (t->base_level != base || t->max_level != last)
                        // texture parameters go to the active unit's texture
                        dev_.use_texture(c.unit, t->target, t->gl);
                    if (t->base_level != base) {
                        gl_.glTexParameteri(t->target, GL_TEXTURE_BASE_LEVEL, base);
                        t->base_level = base;
                    }
                    if (t->max_level != last) {
                        gl_.glTexParameteri(t->target, GL_TEXTURE_MAX_LEVEL, last);
                        t->max_level = last;
                    }
                    const sampler* s = nullptr;
                    if (!c.dummy_sampler) {
                        const bind_group* sg = sets_[c.sampler_set].resolved;
                        const bind_group_entry* se = sg ? sg->find(c.sampler_binding) : nullptr;
                        s = se ? dev_.sampler_of(se->sampler) : nullptr;
                    }
                    const GLuint object = c.dummy_sampler ? dev_.default_sampler() : sampler_for(s, *t);
                    if (c.unit < cache_.unit_sampler.size() && cache_.unit_sampler[c.unit] != object) {
                        cache_.unit_sampler[c.unit] = object;
                        gl_.glBindSampler(c.unit, object);
                    }
                }
            }

            bool bind_resources() {
                const pipeline_layout* layout = layout_;
                if (!layout)
                    return false;
                if (sets_dirty_) {
                    for (uint32_t s = 0; s < max_bind_groups; s++)
                        if (sets_dirty_ & (1u << s))
                            bind_buffers(s, *layout, (full_sets_dirty_ & (1u << s)) != 0);
                    sets_dirty_ = full_sets_dirty_ = 0;
                }
                if (samplers_dirty_) {
                    bind_samplers();
                    samplers_dirty_ = false;
                }
                if (push_dirty_ && layout->push_slot != ~0u) {
                    const uint32_t bytes = static_cast<uint32_t>(align_up(std::max(layout->push_bytes, 16u), 16));
                    const auto range = dev_.push_alloc(bytes);
                    const uint64_t at = range.offset;
                    dev_.bind_transfer_buffer(GL_COPY_WRITE_BUFFER, range.buffer);
                    gl_.glBufferSubData(GL_COPY_WRITE_BUFFER, static_cast<GLintptr>(at), static_cast<GLsizeiptr>(bytes),
                                        push_.data());
                    bind_uniform_range(layout->push_slot, range.buffer, static_cast<GLintptr>(at),
                                       static_cast<GLsizeiptr>(bytes));
                    push_dirty_ = false;
                }
                return true;
            }

            // ------------------------------------------------ drawing

            void set_pointer(const vertex_attribute_gl& a, GLuint buffer, uint64_t offset, GLsizei stride) {
                if (cache_.array_buffer != buffer) {
                    gl_.glBindBuffer(GL_ARRAY_BUFFER, buffer);
                    cache_.array_buffer = buffer;
                }
                if (a.integer)
                    gl_.glVertexAttribIPointer(a.location, a.size, a.type, stride, gl_offset(offset));
                else
                    gl_.glVertexAttribPointer(a.location, a.size, a.type, a.normalized ? GL_TRUE : GL_FALSE, stride,
                                              gl_offset(offset));
                cache_.attribs[a.location].buffer = buffer;
                cache_.attribs[a.location].offset = offset;
            }

            // where a stream starts. there is no base vertex or base instance before ES 3.2 and its extensions: start
            // the arrays later
            int64_t stream_start(uint32_t s, uint64_t offset, int64_t base_vertex, int64_t base_instance) const {
                const vertex_stream_desc& stream = pipeline_->streams[s];
                const int64_t base = stream.step == vertex_step::instance ? base_instance : base_vertex;
                return static_cast<int64_t>(offset) + base * stream.stride;
            }

            bool arrays_hold_layout() const { return !attribs_dirty_ && pipeline_->vertex_layout == applied_layout_; }

            // specifies only the streams that start somewhere else, when the rest of the arrays stays as it is
            bool move_streams(int64_t base_vertex, int64_t base_instance) {
                if (!arrays_hold_layout())
                    return false;
                std::array<int64_t, max_vertex_streams> start;
                uint32_t moved = 0;
                for (uint32_t mask = pipeline_->stream_mask; mask; mask &= mask - 1) {
                    const auto s = static_cast<uint32_t>(std::countr_zero(mask));
                    const vertex_slot& now = vertex_[s];
                    const vertex_slot& then = applied_vertex_[s];
                    start[s] = stream_start(s, now.offset, base_vertex, base_instance);
                    if (!now.resolved || !now.resolved->gl || start[s] < 0)
                        return false;
                    if (now.buffer != then.buffer ||
                        start[s] != stream_start(s, then.offset, applied_base_vertex_, applied_base_instance_))
                        moved |= 1u << s;
                }
                for (uint32_t i = 0; moved && i < pipeline_->attribute_count; i++) {
                    const vertex_attribute_gl& a = pipeline_->attributes[i];
                    if ((moved & (1u << a.stream)) && a.location < cache_.attribs.size())
                        set_pointer(a, vertex_[a.stream].resolved->gl,
                                    static_cast<uint64_t>(start[a.stream] + a.offset),
                                    static_cast<GLsizei>(pipeline_->streams[a.stream].stride));
                }
                return true;
            }

            void set_arrays(int64_t base_vertex, int64_t base_instance) {
                if (!move_streams(base_vertex, base_instance))
                    attribs_dirty_ = !specify_arrays(base_vertex, base_instance);
                applied_layout_ = pipeline_->vertex_layout;
                applied_vertex_ = vertex_;
                applied_base_vertex_ = base_vertex;
                applied_base_instance_ = base_instance;
            }

            // false when an attribute had to be left out: the next draw may want it
            bool specify_arrays(int64_t base_vertex, int64_t base_instance) {
                gl_cache& c = cache_;
                uint32_t used = 0;
                bool complete = true;
                for (uint32_t i = 0; i < pipeline_->attribute_count; i++) {
                    const vertex_attribute_gl& a = pipeline_->attributes[i];
                    const vertex_slot& slot = vertex_[a.stream];
                    if (a.location >= c.attribs.size())
                        continue;
                    const int64_t offset = stream_start(a.stream, slot.offset, base_vertex, base_instance) + a.offset;
                    if (!slot.resolved || !slot.resolved->gl || offset < 0) {
                        complete = false;
                        continue;
                    }
                    const vertex_stream_desc& stream = pipeline_->streams[a.stream];
                    used |= 1u << a.location;
                    if (!(c.enabled_attribs & (1u << a.location))) {
                        gl_.glEnableVertexAttribArray(a.location);
                        c.enabled_attribs |= 1u << a.location;
                    }
                    attrib_state& s = c.attribs[a.location];
                    const GLuint buffer = slot.resolved->gl;
                    const auto stride = static_cast<GLsizei>(stream.stride);
                    if (!s.valid || s.buffer != buffer || s.offset != static_cast<uint64_t>(offset) ||
                        s.stride != stride || s.size != a.size || s.type != a.type || s.normalized != a.normalized ||
                        s.integer != a.integer) {
                        set_pointer(a, buffer, static_cast<uint64_t>(offset), stride);
                        s.valid = true;
                        s.stride = stride;
                        s.size = a.size;
                        s.type = a.type;
                        s.normalized = a.normalized;
                        s.integer = a.integer;
                    }
                    const GLuint divisor = stream.step == vertex_step::instance ? 1 : 0;
                    if (s.divisor != divisor) {
                        gl_.glVertexAttribDivisor(a.location, divisor);
                        s.divisor = divisor;
                    }
                }
                for (uint32_t stale = c.enabled_attribs & ~used; stale; stale &= stale - 1) {
                    const uint32_t l = static_cast<uint32_t>(std::countr_zero(stale));
                    gl_.glDisableVertexAttribArray(l);
                    c.enabled_attribs &= ~(1u << l);
                }
                return complete;
            }

            // how a draw can reach vertices the arrays were not specified for
            enum class shift_by { none, first_vertex, base_vertex };

            // whether the arrays as last specified serve a draw once its vertices are moved by `shift`: every vertex
            // stream must have moved by the same whole number of vertices, and nothing else may have changed
            bool arrays_reach(int64_t base_vertex, int64_t base_instance, shift_by how, int64_t first,
                              int64_t& shift) const {
                if (!arrays_hold_layout() || base_instance != applied_base_instance_)
                    return false;
                int64_t moved = 0;
                bool any = false;
                for (uint32_t mask = pipeline_->stream_mask; mask; mask &= mask - 1) {
                    const auto s = static_cast<uint32_t>(std::countr_zero(mask));
                    const vertex_slot& now = vertex_[s];
                    const vertex_slot& then = applied_vertex_[s];
                    if (!(now.buffer == then.buffer))
                        return false;
                    const int64_t delta = static_cast<int64_t>(now.offset) - static_cast<int64_t>(then.offset);
                    const int64_t stride = pipeline_->streams[s].stride;
                    if (pipeline_->streams[s].step == vertex_step::instance || stride == 0) {
                        if (delta != 0)
                            return false;
                        continue;
                    }
                    // set_arrays leaves out attributes that would start before the buffer
                    if (static_cast<int64_t>(now.offset) + base_vertex * stride < 0 || delta % stride != 0)
                        return false;
                    if (any && delta / stride != moved)
                        return false;
                    moved = delta / stride;
                    any = true;
                }
                shift = moved + base_vertex - applied_base_vertex_;
                if (shift == 0)
                    return true;
                if (how == shift_by::none)
                    return false;
                return reachable(how, first, shift);
            }

            // a base vertex is kept positive: what GL does with a negative index plus base vertex is not worth relying on
            static bool reachable(shift_by how, int64_t first, int64_t shift) {
                constexpr int64_t most = std::numeric_limits<GLint>::max();
                if (how == shift_by::first_vertex)
                    return first + shift >= 0 && first + shift <= most;
                return how == shift_by::base_vertex && shift >= 0 && shift <= most;
            }

            // the most whole vertices every vertex stream can be moved back by and still start inside its buffer
            int64_t lowest_vertex() const {
                int64_t lowest = std::numeric_limits<int64_t>::max();
                for (uint32_t mask = pipeline_->stream_mask; mask; mask &= mask - 1) {
                    const auto s = static_cast<uint32_t>(std::countr_zero(mask));
                    const uint64_t stride = pipeline_->streams[s].stride;
                    if (pipeline_->streams[s].step == vertex_step::vertex && stride)
                        lowest = std::min(lowest, static_cast<int64_t>(vertex_[s].offset / stride));
                }
                return lowest == std::numeric_limits<int64_t>::max() ? 0 : lowest;
            }

            bool prepare_draw(int64_t base_vertex, int64_t base_instance, shift_by how, int64_t first, int64_t& shift) {
                if (!in_pass_ || !pipeline_ || pipeline_->compute) {
                    dev_.report_once("a draw was recorded outside a render pass or without a graphics pipeline");
                    return false;
                }
                if (pipeline_dirty_) {
                    dev_.use_program(pipeline_->program);
                    if (pipeline_->patch_control_points &&
                        cache_.patch_control_points != pipeline_->patch_control_points) {
                        gl_.glPatchParameteri(GL_PATCH_VERTICES, static_cast<GLint>(pipeline_->patch_control_points));
                        cache_.patch_control_points = pipeline_->patch_control_points;
                    }
                    apply_state(pipeline_->state);
                    pipeline_dirty_ = false;
                    stencil_dirty_ = true;
                }
                if (!bind_resources())
                    return false;
                if (pipeline_->state.stencil_test && stencil_dirty_) {
                    const pipeline_state& s = pipeline_->state;
                    gl_.glStencilFuncSeparate(GL_FRONT, s.front.func, static_cast<GLint>(stencil_ref_), s.stencil_read);
                    gl_.glStencilFuncSeparate(GL_BACK, s.back.func, static_cast<GLint>(stencil_ref_), s.stencil_read);
                    stencil_dirty_ = false;
                }
                if (!arrays_reach(base_vertex, base_instance, how, first, shift)) {
                    // specified from as far back as the buffers allow, later draws that move forward in them reach
                    // their vertices without specifying the arrays again
                    int64_t anchor = base_vertex;
                    if (how != shift_by::none) {
                        anchor = -lowest_vertex();
                        if (!reachable(how, first, base_vertex - anchor))
                            anchor = base_vertex;
                    }
                    set_arrays(anchor, base_instance);
                    shift = base_vertex - anchor;
                }
                return true;
            }

            void draw(const p_draw& a) {
                int64_t shift = 0;
                if (!prepare_draw(0, a.first_instance, shift_by::first_vertex, a.first_vertex, shift))
                    return;
                const GLint first = static_cast<GLint>(a.first_vertex + shift);
                if (a.instance_count == 1)
                    gl_.glDrawArrays(pipeline_->topology, first, static_cast<GLsizei>(a.vertex_count));
                else
                    gl_.glDrawArraysInstanced(pipeline_->topology, first, static_cast<GLsizei>(a.vertex_count),
                                              static_cast<GLsizei>(a.instance_count));
            }

            bool bind_index_buffer() {
                const buffer* b = index_resolved_;
                if (!b || !b->gl) {
                    dev_.report_once("an indexed draw was recorded without an index buffer");
                    return false;
                }
#ifdef __EMSCRIPTEN__
                if (!element_array(b->desc.usage)) {
                    dev_.report_once("WebGL indexed draw requires a dedicated index buffer");
                    return false;
                }
#endif
                if (cache_.element_buffer != b->gl) {
                    gl_.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b->gl);
                    cache_.element_buffer = b->gl;
                }
                return true;
            }

            void draw_indexed(const p_draw_indexed& a) {
                int64_t shift = 0;
                const shift_by how = dev_.features().base_vertex ? shift_by::base_vertex : shift_by::none;
                if (!prepare_draw(a.vertex_offset, a.first_instance, how, 0, shift) || !bind_index_buffer())
                    return;
                const bool wide = index_type_ == index_type::u32;
                const uint64_t offset = index_offset_ + static_cast<uint64_t>(a.first_index) * (wide ? 4 : 2);
                const void* at = gl_offset(offset);
                const GLenum type = wide ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT;
                const auto count = static_cast<GLsizei>(a.index_count);
                const auto instances = static_cast<GLsizei>(a.instance_count);
                if (shift != 0 && a.instance_count == 1)
                    gl_.glDrawElementsBaseVertex(pipeline_->topology, count, type, at, static_cast<GLint>(shift));
                else if (shift != 0)
                    gl_.glDrawElementsInstancedBaseVertex(pipeline_->topology, count, type, at, instances,
                                                          static_cast<GLint>(shift));
                else if (a.instance_count == 1)
                    gl_.glDrawElements(pipeline_->topology, count, type, at);
                else
                    gl_.glDrawElementsInstanced(pipeline_->topology, count, type, at, instances);
            }

            void draw_indirect(const p_indirect& a) {
                if (!dev_.features().indirect || !gl_.glDrawElementsIndirect) {
                    dev_.report_once("indirect draws need OpenGL ES 3.1");
                    return;
                }
                const buffer* args = dev_.buffer_of(a.args);
                int64_t shift = 0;
                if (!args || !args->gl || !prepare_draw(0, 0, shift_by::none, 0, shift) || !bind_index_buffer())
                    return;
                dev_.bind_transfer_buffer(GL_DRAW_INDIRECT_BUFFER, args->gl);
                const GLenum type = index_type_ == index_type::u32 ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT;
                const uint32_t stride = a.stride ? a.stride : sizeof(draw_indexed_indirect_command);
                if (dev_.features().multi_draw_indirect) {
                    uint64_t offset = a.offset;
                    for (uint32_t remaining = a.max_draws; remaining;) {
                        const uint32_t n = std::min(remaining, static_cast<uint32_t>(INT32_MAX));
                        gl_.glMultiDrawElementsIndirect(pipeline_->topology, type, gl_offset(offset),
                                                        static_cast<GLsizei>(n), static_cast<GLsizei>(stride));
                        remaining -= n;
                        if (remaining)
                            offset += static_cast<uint64_t>(n) * stride;
                    }
                    return;
                }
                // one draw per call: core ES has no multi draw indirect
                for (uint32_t i = 0; i < a.max_draws; i++)
                    gl_.glDrawElementsIndirect(pipeline_->topology, type,
                                               gl_offset(a.offset + static_cast<uint64_t>(i) * stride));
            }

            bool prepare_dispatch() {
                if (!pipeline_ || !pipeline_->compute) {
                    dev_.report_once("a dispatch was recorded without a compute pipeline");
                    return false;
                }
                if (pipeline_dirty_) {
                    dev_.use_program(pipeline_->program);
                    pipeline_dirty_ = false;
                }
                return bind_resources();
            }

            struct bound {
                bind_group_handle group;
                const bind_group* resolved = nullptr;
                std::array<uint32_t, max_dynamic_offsets> offsets{};
                uint32_t offset_count = 0;
            };
            struct vertex_slot {
                buffer_handle buffer;
                uint64_t offset = 0;
                const gles::buffer* resolved = nullptr;
            };

            device& dev_;
            const gl_api& gl_;
            gl_cache& cache_;

            // All pointers are scoped to one replay stream. Resource destruction
            // is queued on this same GL worker and cannot run during the stream.
            const pipeline* pipeline_ = nullptr;
            const pipeline_layout* layout_ = nullptr;
            pipeline_handle pipeline_handle_;
            bool pipeline_dirty_ = true;
            std::array<bound, max_bind_groups> sets_{};
            uint32_t sets_dirty_ = 0xF, full_sets_dirty_ = 0xF;
            bool samplers_dirty_ = true;
            std::array<uint8_t, max_push_constant_bytes> push_{};
            bool push_dirty_ = true;
            std::array<vertex_slot, max_vertex_streams> vertex_{};
            // the vertex buffers the arrays were last specified for
            std::array<vertex_slot, max_vertex_streams> applied_vertex_{};
            uint32_t applied_layout_ = 0;
            bool attribs_dirty_ = true;
            int64_t applied_base_vertex_ = 0, applied_base_instance_ = 0;
            buffer_handle index_;
            const buffer* index_resolved_ = nullptr;
            index_type index_type_ = index_type::u32;
            uint64_t index_offset_ = 0;
            uint32_t stencil_ref_ = 0;
            bool stencil_dirty_ = true;
            viewport viewport_;
            rect scissor_;
            bool in_pass_ = false;
            bool read_only_depth_ = false;
            rendering_desc desc_;
            std::array<uint64_t, max_color_targets + 1> pass_key_{};
            GLuint pass_fbo_ = 0;
            uint32_t pass_width_ = 0, pass_height_ = 0;
        };
    }

    void device::replay(const detail::command_bytes& stream) {
        push_pages_.begin_stream();
        replayer r(*this);
        r.run(stream);
    }
}
