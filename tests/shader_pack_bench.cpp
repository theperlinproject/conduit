// Pass a real packed shader library. Time stage retrieval separately from I/O.
#include <conduit/shader_library.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    std::ifstream input(argv[1], std::ios::binary);
    std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(input), {});
    conduit::shader_library library;
    if (!library.load(bytes) || library.programs().empty())
        return 2;
    using namespace conduit;
    using clock = std::chrono::steady_clock;
    uint64_t total = 0;
    size_t runs = 0;
    std::vector<double> samples;
    for (int sample = 0; sample < 55; ++sample) {
        auto start = clock::now();
        size_t count = 0;
        for (unsigned repeat = 0; repeat < 256; ++repeat)
            for (const auto& p : library.programs())
                for (auto stage : {shader_stage::vertex, shader_stage::fragment})
                    for (auto target :
                         {shader_target::spirv, shader_target::hlsl, shader_target::msl, shader_target::wgsl}) {
                        // Keep the compiler from folding repeated reads of an
                        // unchanged stage table into a single multiplication.
                        std::atomic_signal_fence(std::memory_order_acq_rel);
                        auto code = library.code(p, stage, target);
                        total += code.size();
                        ++count;
                    }
        auto elapsed = clock::now() - start;
        runs += count;
        if (sample >= 5)
            samples.push_back(std::chrono::duration<double, std::nano>(elapsed).count() / count);
    }
    std::sort(samples.begin(), samples.end());
    std::printf("%.3f %zu %zu %llu\n", samples[24], library.programs().size(), runs, (unsigned long long)total);
    return total ? 0 : 3;
}
