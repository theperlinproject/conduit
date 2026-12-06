#include "webgpu/webgpu_rect_policy.hpp"
#include <cstdio>
#include <limits>
#include <random>
using namespace conduit;
using namespace conduit::webgpu;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #expr); return 1; } } while (false)
int main() {
    rect r{-10,-20,100,100};
    CHECK(clip_scissor(r,80,60)); CHECK(r.x==0 && r.y==0 && r.width==80 && r.height==60);
    r={100,0,40,40}; CHECK(!clip_scissor(r,80,60));
    r={-100,0,20,20}; CHECK(!clip_scissor(r,80,60));
    r={79,59,UINT32_MAX,UINT32_MAX}; CHECK(clip_scissor(r,80,60)); CHECK(r.width==1 && r.height==1);
    viewport v{-10,-20,100,100}; CHECK(clip_viewport(v,80,60)); CHECK(v.x==0 && v.y==0 && v.width==80 && v.height==60);
    v={100,0,40,40}; CHECK(!clip_viewport(v,80,60));
    v={0,0,std::numeric_limits<float>::quiet_NaN(),40}; CHECK(!clip_viewport(v,80,60));
    v={0,0,40,40,0.8f,0.2f}; CHECK(!clip_viewport(v,80,60));
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> pos(-4096,8192), size(0,8192);
    for (int i=0;i<100000;++i) {
        const auto w=static_cast<uint32_t>(size(rng)), h=static_cast<uint32_t>(size(rng));
        r={pos(rng),pos(rng),static_cast<uint32_t>(size(rng)),static_cast<uint32_t>(size(rng))};
        v={float(r.x),float(r.y),float(r.width),float(r.height)};
        bool a=clip_scissor(r,w,h), b=clip_viewport(v,w,h);
        CHECK(a==b);
        if (a) {
            CHECK(r.x>=0 && r.y>=0 && r.width>0 && r.height>0);
            CHECK(uint64_t(r.x)+r.width<=w && uint64_t(r.y)+r.height<=h);
            CHECK(v.x==r.x && v.y==r.y && v.width==r.width && v.height==r.height);
        }
    }
    std::puts("WebGPU rectangle bounds: 100000 randomized cases passed");
}
