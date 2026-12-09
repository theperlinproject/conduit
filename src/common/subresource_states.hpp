#pragma once
#include <algorithm>
#include <cassert>
#include <bit>
#include <cstdint>
#include <cstddef>
#include <optional>
#include <vector>

namespace conduit::detail {
    // Texture arrays usually transition as a whole. Keep the common case in
    // one word; materialize the per-subresource table only on divergence.
    template<class State> class subresource_states {
    public:
        void assign(size_t count, State state) {
            count_ = count;
            uniform_ = state;
            differing_ = 0;
            states_.clear();
            differing_bits_.clear();
        }
        size_t size() const { return count_; }
        State get(size_t index) const {
            assert(index < count_);
            return differing_ ? states_[index] : uniform_;
        }
        std::optional<State> uniform() {
            if (!count_) return std::nullopt;
            if (!differing_) return uniform_;
            // A table can become uniform in a state other than its base.
            if (differing_ == count_) {
                const State first = states_[0];
                if (std::all_of(states_.begin(), states_.end(), [first](State s) { return s == first; })) {
                    assign(count_, first);
                    return first;
                }
            }
            return std::nullopt;
        }
        bool is_uniform(State state) const { return !differing_ && uniform_ == state; }

        // Whole-resource transitions back to the common state need barriers
        // for only the divergent subresources. Iterate bits instead of every
        // layer and mip of a large, mostly uniform texture array.
        template<class Visit> void for_each_not(State state, Visit&& visit) const {
            if (!differing_) {
                if (uniform_ != state)
                    for (size_t i = 0; i < count_; ++i) visit(i, uniform_);
            } else if (state == uniform_) {
                for (size_t word = 0; word < differing_bits_.size(); ++word) {
                    uint64_t bits = differing_bits_[word];
                    while (bits) {
                        const size_t i = word * 64 + std::countr_zero(bits);
                        visit(i, states_[i]);
                        bits &= bits - 1;
                    }
                }
            } else {
                for (size_t i = 0; i < count_; ++i)
                    if (states_[i] != state) visit(i, states_[i]);
            }
        }
        void set(size_t index, State state) {
            const State before = get(index);
            if (before == state) return;
            if (count_ == 1) {
                assign(1, state);
                return;
            }
            if (!differing_) {
                states_.assign(count_, uniform_);
                differing_bits_.assign((count_ - 1) / 64 + 1, 0);
            }
            differing_ -= before != uniform_;
            differing_ += state != uniform_;
            states_[index] = state;
            const uint64_t bit = uint64_t{1} << (index % 64);
            auto& word = differing_bits_[index / 64];
            if (state != uniform_) word |= bit;
            else word &= ~bit;
            if (!differing_) {
                states_.clear();
                differing_bits_.clear();
            }
        }
    private:
        size_t count_ = 0;
        size_t differing_ = 0;
        State uniform_{};
        std::vector<State> states_;
        std::vector<uint64_t> differing_bits_;
    };
}
