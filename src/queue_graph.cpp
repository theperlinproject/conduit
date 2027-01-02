#include <conduit/queue_graph.hpp>
#include <algorithm>
#include <functional>

namespace conduit {
    static constexpr size_t lane(queue_type queue) noexcept {
        return static_cast<size_t>(queue);
    }

    // Lists and timeline values are validated anew at submission. Compare owned
    // dependency data field by field since callers may edit spans in place.
    bool queue_graph::matches(std::span<const queue_graph_node> nodes) const {
        if (nodes.size() != topology_.size() || nodes.empty() || schedule_.size() != nodes.size())
            return false;
        size_t u = 0, e = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& a = nodes[i];
            const auto& b = topology_[i];
            if (a.queue != b.queue || a.wait_for_swapchain != b.swapchain || a.uses.size() != b.uses ||
                a.after.size() != b.after)
                return false;
            if (b.uses == 2) {
                const auto* uses = a.uses.data();
                const auto* saved = uses_.data() + u;
                if (uses[0].resource != saved[0].resource || uses[1].resource != saved[1].resource ||
                    uses[0].access != saved[0].access || uses[1].access != saved[1].access)
                    return false;
                u += 2;
            } else {
                for (const auto& use : a.uses) {
                    const auto& saved = uses_[u++];
                    if (use.resource != saved.resource || use.access != saved.access)
                        return false;
                }
            }
            for (auto dep : a.after)
                if (dep != edges_[e++])
                    return false;
        }
        return true;
    }

    void queue_graph::remember(std::span<const queue_graph_node> nodes) {
        uses_.clear();
        edges_.clear();
        topology_.reserve(nodes.size());
        for (const auto& n : nodes) {
            uses_.insert(uses_.end(), n.uses.begin(), n.uses.end());
            edges_.insert(edges_.end(), n.after.begin(), n.after.end());
            topology_.push_back({n.uses.size(), n.after.size(), n.queue, n.wait_for_swapchain});
        }
    }

    bool queue_graph::compile(std::span<const queue_graph_node> nodes) {
        // On a single queue FIFO already orders every valid edge. Retain
        // validation while skipping hazard tables and dependency propagation.
        if (nodes.empty() || nodes.front().queue != nodes.back().queue)
            return compile_mixed(nodes);
        const auto reject = [&] {
            topology_.clear();
            schedule_.clear();
            serial_ = false;
            return false;
        };
        const auto q = nodes.front().queue;
        if (lane(q) >= queue_count)
            return reject();
        const auto valid = [](const queue_resource_use& u) {
            return u.resource && (u.access == queue_access::read || u.access == queue_access::write);
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& node = nodes[i];
            if (node.queue != q)
                return compile_mixed(nodes);
            if (node.wait_for_swapchain && q != queue_type::graphics)
                return reject();
            for (size_t dep : node.after)
                if (dep >= i)
                    return reject();
            // A single input and output is the common post-processing case.
            if (node.uses.size() == 2) {
                if (!valid(node.uses[0]) || !valid(node.uses[1]))
                    return reject();
            } else {
                for (const auto& use : node.uses)
                    if (!valid(use))
                        return reject();
            }
        }
        topology_.clear();
        // Only the final step can acquire an external lifetime signal.
        if (serial_ && schedule_.size() == nodes.size()) {
            schedule_.back().signal = false;
            return true;
        }
        serial_ = true;
        queue_graph_step step{};
        step.waits.fill(no_queue_node);
        schedule_.assign(nodes.size(), step);
        return true;
    }

    // Reuse overflow storage on graphs with changing resource IDs. A compile
    // starts a new generation, so stale hazards never cross a frame boundary.
    queue_graph::history& queue_graph::overflow(uint64_t resource) {
        const auto locate = [&](uint64_t key) -> overflow_slot& {
            uint64_t hash = (key ^ (key >> 32)) * 0x9e3779b97f4a7c15ull;
            const size_t mask = overflow_history_.size() - 1;
            size_t i = static_cast<size_t>(hash ^ (hash >> 32)) & mask;
            while (overflow_history_[i].generation == generation_ && overflow_history_[i].key != key)
                i = (i + 1) & mask;
            return overflow_history_[i];
        };
        if (overflow_history_.empty())
            overflow_history_.resize(16);
        auto* slot = &locate(resource);
        if (slot->generation == generation_)
            return slot->state;
        if (occupied_ >= overflow_history_.size() / 2) {
            std::vector<overflow_slot> old(overflow_history_.size() * 2);
            old.swap(overflow_history_);
            for (const auto& entry : old)
                if (entry.generation == generation_)
                    locate(entry.key) = entry;
            slot = &locate(resource);
        }
        ++occupied_;
        *slot = {resource, generation_, {}};
        return slot->state;
    }

    bool queue_graph::compile_mixed(std::span<const queue_graph_node> nodes) {
        serial_ = false;
        if (matches(nodes)) {
            // submit() can add lifetime signals on the final nodes.
            while (promoted_count_)
                schedule_[promoted_[--promoted_count_]].signal = false;
            return true;
        }
        promoted_count_ = 0;
        // Avoid copying every dependency on graphs that keep changing.
        if (!topology_.empty()) {
            topology_.clear();
            retry_ = 32;
        }
        // Common buffer and texture slots stay on the stack. Collisions use the full resource ID.
        struct resource_slot {
            uint64_t key = 0;
            history state;
        };
        std::array<resource_slot, 32> local{};
        occupied_ = 0;
        if (++generation_ == 0) {
            overflow_history_.clear();
            direct_.clear();
            generation_ = 1;
        }
        const auto access_history = [&](uint64_t resource) -> history& {
            const auto index = (resource ^ (resource >> 32)) % local.size();
            auto& slot = local[index];
            if (!slot.key || slot.key == resource) {
                slot.key = resource;
                return slot.state;
            }
            // Allocate only after the first collision in a large graph.
            if (nodes.size() >= 128) {
                if (direct_.empty())
                    direct_.resize(256);
                auto& entry = direct_[(resource ^ (resource >> 32)) & 255u];
                if (entry.generation != generation_)
                    entry = {resource, generation_, {}};
                if (entry.key == resource)
                    return entry.state;
            }
            return overflow(resource);
        };
        const auto fail = [&] {
            schedule_.clear();
            return false;
        };
        schedule_.resize(nodes.size());
        using frontier = std::array<size_t, queue_count>;
        std::array<frontier, queue_count> waited{};

        ancestry_.resize(nodes.size());

        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& node = nodes[i];
            if (lane(node.queue) >= queue_count || (node.wait_for_swapchain && node.queue != queue_type::graphics))
                return fail();
            auto& step = schedule_[i];
            // Gather one-based producer indices. Zero means no hazard,
            // so merging readers is a componentwise maximum. Ignore the
            // local lane once at the end because FIFO already covers it.
            frontier producers{};
            step.signal = false;
            const auto depend = [&](size_t producer) {
                if (producer) {
                    auto& w = producers[lane(nodes[producer - 1].queue)];
                    w = (std::max)(w, producer);
                }
            };
            for (const auto previous : node.after) {
                if (previous >= i)
                    return fail();
                depend(previous + 1);
            }
            for (const auto& use : node.uses) {
                if (!use.resource || (use.access != queue_access::read && use.access != queue_access::write))
                    return fail();
                auto& h = access_history(use.resource);
                depend(h.writer);
                if (use.access == queue_access::write) {
                    for (size_t q = 0; q < queue_count; ++q)
                        producers[q] = (std::max)(producers[q], h.readers[q]);
                    h.readers.fill(0);
                    h.writer = i + 1;
                } else
                    h.readers[lane(node.queue)] = i + 1;
            }
            // Only two foreign lanes are possible. Consume the later producer
            // first so its transitive waits cover any older redundant producer.
            // The frontier stores one-based node indices, zero means no wait.
            static_assert(queue_count == 3);
            const auto self = lane(node.queue);
            auto& inherited = waited[self];
            const auto consume = [&](size_t q, size_t other) {
                if (producers[q] <= inherited[q]) {
                    step.waits[q] = no_queue_node;
                    return;
                }
                const auto dep = producers[q] - 1;
                step.waits[q] = dep;
                schedule_[dep].signal = true;
                // dep is the newest node on its own lane. This node
                // supersedes its local ancestors, leaving one foreign lane.
                inherited[q] = producers[q];
                inherited[other] = (std::max)(inherited[other], ancestry_[dep][other]);
            };
            const size_t a = self == 0 ? 1 : 0, b = self == 2 ? 1 : 2;
            step.waits[self] = no_queue_node;
            if (producers[a] < producers[b]) {
                consume(b, a);
                consume(a, b);
            } else {
                consume(a, b);
                consume(b, a);
            }
            inherited[self] = i + 1;
            ancestry_[i] = inherited;
        }
        if (retry_)
            --retry_;
        else if (nodes.size() >= 4)
            remember(nodes);
        return true;
    }

    bool queue_graph::submit(device& dev, std::span<const queue_graph_node> nodes,
                             std::array<fence_op, queue_count>& timelines) {
        if (!compile(nodes))
            return false;
        const auto& caps = dev.caps().features;
        std::array<size_t, queue_count> last;
        last.fill(no_queue_node);
        command_scratch_.clear();
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& n = nodes[i];
            if (n.lists.empty() || (n.queue == queue_type::compute && !caps.async_compute) ||
                (n.queue == queue_type::copy && !caps.dedicated_copy_queue))
                return false;
            for (auto* list : n.lists)
                if (!list || list->queue() != n.queue)
                    return false;
            if (n.lists.size() == 1)
                command_scratch_.push_back(n.lists.front());
            else
                command_scratch_.insert(command_scratch_.end(), n.lists.begin(), n.lists.end());
            last[lane(n.queue)] = i;
            if (!caps.gpu_queue_waits &&
                std::ranges::any_of(schedule_[i].waits, [](size_t w) { return w != no_queue_node; }))
                return false;
        }
        // A small frame can keep its validated list order for every fused
        // submission. For large lists keep the bounded O(n log n) check.
        const bool ordered = command_scratch_.size() <= 12;
        if (ordered) {
            for (size_t i = 1; i < command_scratch_.size(); ++i)
                for (size_t j = 0; j < i; ++j)
                    if (command_scratch_[i] == command_scratch_[j])
                        return false;
        } else {
            std::sort(command_scratch_.begin(), command_scratch_.end(), std::less<command_list*>{});
            if (std::adjacent_find(command_scratch_.begin(), command_scratch_.end()) != command_scratch_.end())
                return false;
        }
        for (size_t q = 0; q < queue_count; ++q) {
            if (last[q] == no_queue_node || !timelines[q].fence)
                continue;
            for (size_t p = 0; p < q; ++p)
                if (last[p] != no_queue_node && timelines[p].fence == timelines[q].fence)
                    return false;
            if (!schedule_[last[q]].signal) {
                if (!topology_.empty())
                    promoted_[promoted_count_++] = last[q];
                schedule_[last[q]].signal = true;
            }
        }
        auto next = timelines;
        signal_values_.assign(nodes.size(), 0);
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (!schedule_[i].signal)
                continue;
            auto& t = next[lane(nodes[i].queue)];
            if (!t.fence || t.value == UINT64_MAX)
                return false;
            signal_values_[i] = ++t.value;
        }
        size_t cursor = 0;
        // Validation already grew the scratch buffer to fit every merged batch.
        for (size_t i = 0; i < nodes.size();) {
            const auto& first = nodes[i];
            std::array<fence_op, queue_count> waits{};
            size_t count = 0;
            for (size_t q = 0; q < queue_count; ++q) {
                const auto previous = schedule_[i].waits[q];
                if (previous != no_queue_node)
                    waits[count++] = {timelines[q].fence, signal_values_[previous]};
            }
            size_t end = i + 1;
            while (end < nodes.size() && nodes[end].queue == first.queue && !schedule_[end - 1].signal &&
                   (!nodes[end].wait_for_swapchain || first.wait_for_swapchain) &&
                   std::ranges::all_of(schedule_[end].waits, [](size_t w) { return w == no_queue_node; }))
                ++end;
            const auto signal = fence_op{timelines[lane(first.queue)].fence, signal_values_[end - 1]};
            auto lists = first.lists;
            if (ordered) {
                const auto first_list = cursor;
                for (size_t k = i; k < end; ++k)
                    cursor += nodes[k].lists.size();
                lists = std::span<command_list* const>(command_scratch_).subspan(first_list, cursor - first_list);
            } else if (end != i + 1) {
                command_scratch_.clear();
                for (size_t k = i; k < end; ++k)
                    command_scratch_.insert(command_scratch_.end(), nodes[k].lists.begin(), nodes[k].lists.end());
                lists = command_scratch_;
            }
            dev.submit(first.queue, {lists,
                                     {waits.data(), count},
                                     signal.value ? std::span<const fence_op>(&signal, 1) : std::span<const fence_op>{},
                                     first.wait_for_swapchain});
            i = end;
        }
        timelines = next;
        return true;
    }
}
