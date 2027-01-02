#include <conduit/instance_stream.hpp>
#include <conduit/shader_library.hpp>
#include <array>
#include <vector>
#include <cstdlib>
using namespace conduit;

int main() {
    struct record {
        int ignored;
        std::array<unsigned, 17> data;
        int light;
    };
    std::array<record, 37> records{};
    std::array<std::byte, sizeof(record::data) * 37> dst{};
    for (size_t i = 0; i < records.size(); ++i)
        records[i].data.fill(static_cast<unsigned>(i));
    const std::span<const record> src(records);
    if (stream_instances(std::span(dst).first(dst.size() - 1), src, &record::data) ||
        !stream_instances(dst, src, &record::data))
        return 1;
    for (size_t i = 0; i < src.size(); ++i)
        if (std::memcmp(&src[i].data, dst.data() + i * sizeof(record::data), sizeof(record::data)) != 0)
            return 2;
    struct packed {
        uint32_t value;
    };
    const packed source[] = {{7}, {11}, {19}};
    std::array<std::byte, sizeof(source)> contiguous;
    if (!stream_instances(std::span(contiguous), std::span<const packed>(source), &packed::value) ||
        std::memcmp(contiguous.data(), source, sizeof(source)) != 0)
        return 6;
    std::vector<uint8_t> pack;
    const auto put = [&](unsigned v, int n) {
        for (int j = 0; j < n; ++j)
            pack.push_back(static_cast<uint8_t>(v >> (8 * j)));
    };
    put(0x48534443, 4);
    put(1, 4);
    put(6 + 10 + 3 * (2 + 5 * 9), 4);
    put(1, 4);
    put(0, 2);
    put(1, 4);
    put(1, 2);
    put('a', 1);
    put(0, 4);
    put(0, 2);
    put(3, 1);
    for (int i = 0; i < 3; ++i) {
        put(i, 1);
        put(5, 1);
        for (int j = 0; j < 5; ++j) {
            put(j, 1);
            put(i * 5 + j, 4);
            put(1, 4);
        }
    }
    for (int j = 0; j < 15; ++j)
        put(j, 1);
    shader_library lib;
    if (!lib.load(pack))
        return 3;
    unsigned expected = 0;
    for (auto stage : {shader_stage::vertex, shader_stage::fragment, shader_stage::compute})
        for (int j = 0; j < 5; ++j) {
            auto code = lib.code(lib.programs()[0], stage, static_cast<shader_target>(j));
            if (code.size() != 1 || code.front() != expected++)
                return 4;
        }
    program_info other;
    if (!lib.code(other, shader_stage::vertex, shader_target::spirv).empty())
        return 5;
    if (!lib.code(lib.programs()[0], shader_stage::none, shader_target::spirv).empty() ||
        !lib.code(lib.programs()[0], shader_stage::vertex, shader_target::count).empty())
        return 7;
    // Replace the sole program's uniform count with an impossible value.
    pack[29] = pack[30] = 255;
    if (lib.load(pack) || !lib.programs().empty())
        return 8;
}
