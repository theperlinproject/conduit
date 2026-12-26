#include <conduit/submission.hpp>

#include <algorithm>
#include <array>
#include <numeric>

namespace conduit {
    bool buffer_upload_batch::add(const buffer_upload& input) {
        constexpr state allowed = state::copy_src | state::copy_dst | state::vertex_buffer | state::index_buffer |
                                  state::uniform_buffer | state::indirect_argument | state::shader_read |
                                  state::shader_write;
        if (owner_ || pending_ || !input.dst || !input.src || input.dst == input.src || !input.bytes ||
            input.dst_offset % 4 || input.src_offset % 4 || input.bytes % 4 || input.after == state::undefined ||
            (static_cast<uint32_t>(input.after) & ~static_cast<uint32_t>(allowed)) ||
            input.bytes > (std::numeric_limits<uint64_t>::max)() - input.dst_offset ||
            input.bytes > (std::numeric_limits<uint64_t>::max)() - input.src_offset)
            return false;
        // Contiguous ranges from the same staging allocation collapse to one copy command.
        if (!copies_.empty()) {
            auto& last = copies_.back();
            if (input.dst.value < last.dst.value || (input.dst == last.dst && input.dst_offset < last.dst_offset))
                sorted_ = false;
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
        sorted_ = true;
        before_.clear();
        after_.clear();
        order_.clear();
        recorded_copies_ = 0;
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
        const auto less = [](const buffer_upload& x, const buffer_upload& y) {
            return x.dst.value < y.dst.value || (x.dst == y.dst && x.dst_offset < y.dst_offset);
        };
        const bool ordered = sorted_;
        if (!ordered) {
            order_.resize(copies_.size());
            std::iota(order_.begin(), order_.end(), size_t{0});
            std::sort(order_.begin(), order_.end(), [&](size_t a, size_t b) { return less(copies_[a], copies_[b]); });
        }
        const auto at = [&](size_t index) -> const buffer_upload& { return copies_[ordered ? index : order_[index]]; };
        const buffer_upload* previous = nullptr;
        const buffer_desc* dst = nullptr;
        const buffer_desc* src = nullptr;
        for (size_t i = 0; i < copies_.size(); ++i) {
            const auto& copy = at(i);
            // Sorted copies share the destination, and most upload batches
            // also reuse one staging buffer. Validate descriptors once per
            // handle change but still check each individual byte range.
            if (!previous || previous->dst != copy.dst) {
                dst = dev.get_desc(copy.dst);
                if (!dst || dst->memory != memory_class::gpu_only || dst->cross_queue ||
                    !has(dst->usage, buffer_usage::copy_dst))
                    return false;
            }
            if (!previous || previous->src != copy.src) {
                src = dev.get_desc(copy.src);
                if (!src || src->memory != memory_class::upload || !has(src->usage, buffer_usage::copy_src))
                    return false;
            }
            if (copy.dst_offset > dst->size || copy.bytes > dst->size - copy.dst_offset ||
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
        // Validation proves that destinations do not overlap and sources are upload buffers.
        // Merge adjacent ranges even when the caller added them out of order.
        recorded_copies_ = 0;
        // add() already coalesced every adjacent pair in submission order.
        if (ordered) {
            for (const auto& copy : copies_)
                list->copy_buffer(copy.dst, copy.dst_offset, copy.src, copy.src_offset, copy.bytes);
            recorded_copies_ = copies_.size();
        } else {
            buffer_upload run = at(0);
            const auto emit = [&] {
                list->copy_buffer(run.dst, run.dst_offset, run.src, run.src_offset, run.bytes);
                ++recorded_copies_;
            };
            for (size_t k = 1; k < copies_.size(); ++k) {
                const auto& copy = at(k);
                if (run.dst == copy.dst && run.src == copy.src && run.after == copy.after &&
                    run.dst_offset + run.bytes == copy.dst_offset && run.src_offset + run.bytes == copy.src_offset) {
                    run.bytes += copy.bytes;
                } else {
                    emit();
                    run = copy;
                }
            }
            emit();
        }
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
}
