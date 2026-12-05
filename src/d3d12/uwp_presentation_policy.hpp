#pragma once

#include <array>
#include <cstddef>
#include <conduit/types.hpp>

namespace conduit::d3d12::uwp_presentation {
    struct chain_options {
        bool waitable;
        bool tearing;
        bool discard;
        constexpr bool operator==(const chain_options&) const = default;
    };
    struct candidate_list {
        std::array<chain_options, 8> options{};
        std::size_t count = 0;
    };
    // Retain tearing before optional waitable pacing. Prefer discard within
    // each flag combination, with sequential as a CoreWindow fallback.
    constexpr candidate_list candidates(bool external_pacing, bool supports_tearing) {
        candidate_list result;
        const bool wait = !external_pacing;
        const std::array<chain_options, 4> flags{{
            {wait, supports_tearing, false}, {false, supports_tearing, false},
            {wait, false, false}, {false, false, false}
        }};
        for (const auto& pair : flags) {
            for (bool discard : {true, false}) {
                const chain_options option{pair.waitable, pair.tearing, discard};
                bool duplicate = false;
                for (std::size_t i = 0; i < result.count; ++i)
                    duplicate |= result.options[i] == option;
                if (!duplicate)
                    result.options[result.count++] = option;
            }
        }
        return result;
    }
    // This is display pacing only; device::begin_frame() still fences resource reuse.
    constexpr bool wait_for_display(present_mode mode, bool external_pacing, bool acquired, bool waitable) {
        return mode == present_mode::fifo && !external_pacing && !acquired && waitable;
    }
}
