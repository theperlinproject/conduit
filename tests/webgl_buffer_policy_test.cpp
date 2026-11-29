#include "gles/webgl_buffer_policy.hpp"
#include <cstdio>
#include <cstdlib>
int main() {
    using namespace conduit;
    using namespace conduit::gles;
    for (unsigned x=0; x<128; ++x) {
        const auto a=static_cast<buffer_usage>(x);
        if (element_array(a) != !!(x & 2) ||
            valid_webgl_buffer_usage(a) != (!(x & 2) || !(x & (1|4|8|16))))
            std::abort();
        for (unsigned y=0; y<128; ++y)
            if (same_webgl_buffer_type(a, static_cast<buffer_usage>(y)) != ((x&2)==(y&2)))
                std::abort();
    }
    std::puts("WebGL buffer classes: 128 usage combinations, 16384 transfer combinations passed");
}
