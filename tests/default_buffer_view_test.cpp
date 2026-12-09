#include "common/default_buffer_view.hpp"
#include <cstdio>
#include <initializer_list>
using namespace conduit;
using namespace conduit::detail;
int main() {
    unsigned checks = 0;
    for (auto memory : {memory_class::gpu_only, memory_class::upload, memory_class::readback, memory_class::gpu_mappable})
        for (auto usage : {buffer_usage::none, buffer_usage::storage, buffer_usage::storage | buffer_usage::vertex})
            for (uint32_t stride : {0u, 1u, 4u, 8u, 12u, 16u, 2048u, 2052u})
                for (uint64_t size : {0ull, 1ull, 4ull, 16ull, 37ull, 2048ull, 4096ull, 1ull << 29, 1ull << 40}) {
                    buffer_desc d{}; d.memory = memory; d.usage = usage; d.stride = stride; d.size = size;
                    const uint64_t element = stride ? stride : 4;
                    const bool eligible = memory == memory_class::gpu_only && has(usage, buffer_usage::storage) &&
                        element % 4 == 0 && element <= 2048 && size >= element && size % element == 0 && size / element <= (1ull << 27);
                    if (cacheable_default_buffer(d) != eligible) return 1;
                    for (uint64_t offset : {uint64_t(0), uint64_t(4), size})
                        for (uint64_t length : {uint64_t(0), uint64_t(4), size, size + 1}) {
                            buffer_binding b{}; b.offset = offset; b.size = length;
                            if (default_buffer_view(d, b) != (eligible && offset == 0 && (length == 0 || length == size))) return 2;
                            ++checks;
                        }
                }
    std::printf("%u complete buffer descriptor comparisons passed\n", checks);
}
