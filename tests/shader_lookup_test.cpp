#include <conduit/shader_library.hpp>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace conduit;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::abort(); } } while (false)

namespace {
    template<class T> void append(std::vector<uint8_t>& out, T value) {
        for (size_t i = 0; i < sizeof(T); ++i)
            out.push_back(static_cast<uint8_t>(value >> (i * 8)));
    }
    void name(std::vector<uint8_t>& out, std::string_view value) {
        append<uint16_t>(out, static_cast<uint16_t>(value.size()));
        out.insert(out.end(), value.begin(), value.end());
    }
    std::vector<uint8_t> pack(unsigned count, std::string_view prefix) {
        std::vector<uint8_t> index;
        append<uint16_t>(index, static_cast<uint16_t>(count));
        for (unsigned i = 0; i < count; ++i) {
            // Duplicate names retain the original first-match behavior.
            name(index, std::string(prefix) + "texture" + std::to_string(i % 47));
            append<uint8_t>(index, static_cast<uint8_t>(i));
            append<uint8_t>(index, static_cast<uint8_t>(i % 4));
        }
        append<uint32_t>(index, count);
        for (unsigned i = 0; i < count; ++i) {
            name(index, std::string(prefix) + "program" + std::to_string(i % 71));
            append<uint32_t>(index, i * 16);
            append<uint16_t>(index, 0);
            append<uint8_t>(index, 0);
        }
        std::vector<uint8_t> out;
        append<uint32_t>(out, 0x48534443);
        append<uint32_t>(out, 1);
        append<uint32_t>(out, static_cast<uint32_t>(index.size()));
        append<uint32_t>(out, count);
        out.insert(out.end(), index.begin(), index.end());
        return out;
    }
    void verify(const shader_library& lib, std::string_view prefix, unsigned iterations) {
        std::mt19937 random(19052);
        for (unsigned i = 0; i < iterations; ++i) {
            const auto texture = std::string(prefix) + "texture" + std::to_string(random() % 70);
            const auto program = std::string(prefix) + "program" + std::to_string(random() % 110);
            const auto& slots = lib.texture_slots();
            const auto& programs = lib.programs();
            const auto t = std::ranges::find_if(slots, [&](const auto& s) { return s.name == texture; });
            const auto p = std::ranges::find_if(programs, [&](const auto& s) { return s.name == program; });
            CHECK(lib.find_texture(texture) == (t == slots.end() ? nullptr : &*t));
            CHECK(lib.find(program) == (p == programs.end() ? nullptr : &*p));
        }
    }
}
int main() {
    shader_library lib;
    const auto original = pack(120, "old_");
    const auto replacement = pack(10, "new_");
    CHECK(lib.load(original));
    verify(lib, "old_", 25000);
    auto copy = lib;
    auto moved = std::move(copy);
    verify(moved, "old_", 25000);
    CHECK(lib.load(replacement));
    verify(lib, "new_", 25000);
    verify(moved, "old_", 25000);
    CHECK(!lib.find_texture("old_texture1") && !lib.find("old_program1"));
    CHECK(!lib.load(std::span(original).first(15)));
    CHECK(!lib.find_texture("new_texture1") && !lib.find("new_program1"));
    CHECK(lib.texture_slots().empty() && lib.programs().empty());
    CHECK(lib.load(original));
    verify(lib, "old_", 25000);
    std::puts("shader_lookup_test: 250000 lookup comparisons across copies, moves, reloads and malformed packs");
}
