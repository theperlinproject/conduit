#include "d3d12/uwp_presentation_policy.hpp"
#include <cstdlib>
#include <cstdio>

using namespace conduit;
using namespace conduit::d3d12::uwp_presentation;

static void require(bool condition) {
    if (!condition) {
        std::fprintf(stderr, "UWP presentation policy regression\n");
        std::abort();
    }
}

int main() {
    for (bool external : {false, true}) {
        for (bool supported : {false, true}) {
            const auto list = candidates(external, supported);
            require(list.count == (external ? 1u : 2u) * (supported ? 2u : 1u) * 2u);
            require(list.options[0] == chain_options{!external, supported, true});
            require(list.options[list.count - 1] == chain_options{false, false, false});
            for (std::size_t i = 0; i < list.count; ++i) {
                const auto opt = list.options[i];
                require(!external || !opt.waitable);
                require(supported || !opt.tearing);
                for (std::size_t j = 0; j < i; ++j)
                    require(!(opt == list.options[j]));
                if (supported && !opt.tearing)
                    for (std::size_t j = i; j < list.count; ++j)
                        require(!list.options[j].tearing);
            }
            for (bool acquired : {false, true})
                for (bool has_wait : {false, true}) {
                    require(wait_for_display(present_mode::fifo, external, acquired, has_wait) ==
                            (!external && !acquired && has_wait));
                    require(!wait_for_display(present_mode::immediate, external, acquired, has_wait));
                    require(!wait_for_display(present_mode::mailbox, external, acquired, has_wait));
                }
        }
    }
    std::puts("UWP presentation policy passed");
}
