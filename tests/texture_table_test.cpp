#include <conduit/conduit.hpp>
#include <array>
#include <cstdio>
#include <random>

using namespace conduit;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (false)

int main() {
    auto instance = create_instance(api::none);
    auto dev = instance->create_device({});
    texture_desc desc{};
    desc.format = format::rgba8_unorm;
    std::array<texture_handle, 16> textures;
    for (auto& h : textures)
        h = dev->create_texture(desc);
    sampled_texture_table table;
    CHECK(!table.init(0, textures[0]));
    CHECK(table.init(64, textures[0]));
    CHECK(!table.init(64, textures[0]));
    auto caps = dev->caps();
    caps.features.bindless = true;
    CHECK(sampled_texture_table::supported(caps, 64));
    CHECK(!sampled_texture_table::supported(caps, caps.limits.max_sampled_textures_per_stage + 1));
    caps.features.bindless = false;
    CHECK(!sampled_texture_table::supported(caps, 64));
    caps.features.nonuniform_sampled_textures = true;
    CHECK(sampled_texture_table::supported(caps, 64));
    const auto layoutEntry = table.layout_entry(0, shader_stage::compute);
    const auto layout = dev->create_bind_layout({std::span(&layoutEntry, 1)});
    std::array<sampled_texture_table::id, 64> keys{};
    std::array<texture_handle, 64> expected;
    expected.fill(textures[0]);
    std::mt19937 random(728);
    std::vector<bind_group_entry> snapshot;
    for (unsigned trial = 0; trial < 100000; ++trial) {
        const uint32_t slot = 1 + random() % 63;
        const auto texture = textures[random() % textures.size()];
        if (!keys[slot]) {
            auto id = table.insert(texture);
            if (id) {
                CHECK(id.index && !keys[id.index]);
                keys[id.index] = id;
                expected[id.index] = texture;
            }
        } else if (random() & 1u) {
            CHECK(table.replace(keys[slot], texture));
            expected[slot] = texture;
        } else {
            auto stale = keys[slot];
            CHECK(table.erase(stale) && !table.erase(stale) && !table.replace(stale, texture));
            keys[slot] = {};
            expected[slot] = textures[0];
            CHECK(table.shader_index(stale) == 0);
        }
        if (trial % 19 == 0) {
            snapshot.clear();
            CHECK(table.append_entries(*dev, 0, snapshot));
            CHECK(snapshot.size() == 64);
            if (snapshot.size() == 64)
                for (uint32_t i = 0; i < 64; ++i) {
                    CHECK(snapshot[i].array_index == i && snapshot[i].texture.texture == expected[i]);
                    CHECK(table.shader_index(keys[i]) == (keys[i] ? i : 0));
                }
        }
    }
    snapshot.clear();
    CHECK(table.append_entries(*dev, 0, snapshot));
    auto group = dev->create_bind_group({layout, snapshot});
    CHECK(bool(group));
    // A repeated nonfallback texture still has to be validated after its
    // resource is retired, not just after the table itself is modified.
    sampled_texture_table repeated;
    CHECK(repeated.init(5, textures[0]));
    CHECK(bool(repeated.insert(textures[1])));
    CHECK(bool(repeated.insert(textures[1])));
    CHECK(repeated.append_entries(*dev, 0, snapshot));
    dev->destroy(textures[1]);
    dev->wait_idle();
    const auto repeatedSize = snapshot.size();
    CHECK(!repeated.append_entries(*dev, 0, snapshot) && snapshot.size() == repeatedSize);
    // A dangling texture must not produce a partially populated native table.
    dev->destroy(group);
    dev->destroy(textures[0]);
    dev->wait_idle();
    const auto old = snapshot.size();
    CHECK(!table.append_entries(*dev, 0, snapshot) && snapshot.size() == old);
    dev->destroy(layout);
    for (size_t i = 2; i < textures.size(); ++i)
        dev->destroy(textures[i]);
    dev->wait_idle();
    CHECK(dev->debug_report().empty());
    std::puts("texture_table_test: 100000 slot operations checked");
    return failures ? 1 : 0;
}
